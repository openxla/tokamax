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
"""Production-shape benchmarks and crossover sweeps for `small_collectives`."""

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.routing_moe.collective import small_collectives
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_assert
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_inputs
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_util

jax.config.parse_flags_with_absl()


def _make_mesh(num_cores: int) -> sharding.Mesh:
  devices = helper_inputs.mesh_devices(jax.devices()[:num_cores])
  return sharding.Mesh(np.array(devices), ("ep",))


def _make_ar_fn(
    mesh: sharding.Mesh, pspec: sharding.PartitionSpec, form: str | None
):
  def _body(t):
    return small_collectives.small_all_reduce(
        t[0], axis_name=("ep",), form=form
    )[None]

  return jax.shard_map(
      _body, mesh=mesh, in_specs=pspec, out_specs=pspec, check_vma=False
  )


def _make_rs_fn(
    mesh: sharding.Mesh, pspec: sharding.PartitionSpec, form: str | None
):
  def _body(t):
    return small_collectives.small_reduce_scatter(
        t[0], axis_name=("ep",), form=form
    )

  return jax.shard_map(
      _body, mesh=mesh, in_specs=pspec, out_specs=pspec, check_vma=False
  )


def _make_ag_fn(
    mesh: sharding.Mesh,
    in_pspec: sharding.PartitionSpec,
    out_pspec: sharding.PartitionSpec,
    form: str | None,
):
  def _body(t):
    return small_collectives.small_all_gather(t, axis_name=("ep",), form=form)

  return jax.shard_map(
      _body, mesh=mesh, in_specs=in_pspec, out_specs=out_pspec, check_vma=False
  )


class SmallCollectivesProdTest(parameterized.TestCase):

  def setUp(self):
    helper_util.skip_unless_supported(self)
    super().setUp()

  @parameterized.named_parameters(
      dict(
          testcase_name="n8_h2048",
          num_cores=8,
          hidden=2048,
          rows=(1, 4, 8, 16, 24, 32, 64, 128, 256, 512),
      ),
      dict(
          testcase_name="n8_h4096",
          num_cores=8,
          hidden=4096,
          rows=(1, 4, 8, 16, 24, 32, 64, 128, 256, 512),
      ),
      dict(
          testcase_name="n8_h6144",
          num_cores=8,
          hidden=6144,
          rows=(1, 4, 8, 16, 24, 32, 64, 128, 256),
      ),
      dict(
          testcase_name="n4_h2560",
          num_cores=4,
          hidden=2560,
          rows=(1, 4, 8, 16, 32, 64, 128, 256),
      ),
      dict(
          testcase_name="n4_h4096",
          num_cores=4,
          hidden=4096,
          rows=(1, 4, 8, 16, 32, 64, 128, 256),
      ),
      dict(
          testcase_name="n2_h2560",
          num_cores=2,
          hidden=2560,
          rows=(4, 16, 64, 128, 256),
      ),
      dict(
          testcase_name="n2_h3072",
          num_cores=2,
          hidden=3072,
          rows=(4, 16, 64, 128, 256),
      ),
  )
  def test_benchmark_all_reduce_sweep(
      self, num_cores: int, hidden: int, rows: tuple[int, ...]
  ):
    helper_util.skip_unless_supported(self, min_devices=num_cores)
    mesh = _make_mesh(num_cores)
    pspec = sharding.PartitionSpec("ep")
    named = sharding.NamedSharding(mesh, pspec)
    forms = (
        ("oneshot_xor", "hier_halves", "twoshot", "hier_2stage")
        if num_cores == 8
        else ("oneshot_xor", "twoshot")
    )

    for r in rows:
      blocks = jax.random.normal(
          jax.random.key(r), (num_cores, r, hidden), dtype=jnp.float32
      ).astype(jnp.bfloat16)
      x = jax.device_put(blocks, named)

      xla_fn = jax.shard_map(
          lambda t: jax.lax.psum(t[0], axis_name=("ep",))[None],
          mesh=mesh,
          in_specs=pspec,
          out_specs=pspec,
          check_vma=False,
      )
      xla_t = helper_util.Timed.create(xla_fn, x)
      xla_us = xla_t.latency_us()
      ref = jnp.sum(blocks.astype(jnp.float32), axis=0).astype(jnp.bfloat16)

      auto_fn = jax.shard_map(
          lambda t: small_collectives.small_all_reduce(
              t[0], axis_name=("ep",)
          )[None],
          mesh=mesh,
          in_specs=pspec,
          out_specs=pspec,
          check_vma=False,
      )
      auto_t = helper_util.Timed.create(auto_fn, x)
      auto_out = jax.block_until_ready(auto_t.fn(auto_t.args))
      helper_assert.assert_close(auto_out[0], ref, atol=5e-2, rtol=2e-2)
      auto_us = auto_t.latency_us()

      parts = [
          f"AR n={num_cores} r={r:3d} h={hidden:4d} |"
          f" xla={xla_us:6.2f}us | auto={auto_us:6.2f}us"
          f" ({xla_us / auto_us:5.2f}x)"
      ]
      for form in forms:
        if form in ("twoshot", "hier_2stage") and hidden % (num_cores * 128):
          continue
        f_fn = _make_ar_fn(mesh, pspec, form)
        f_us = helper_util.Timed.create(f_fn, x).latency_us()
        parts.append(f"{form}={f_us:6.2f}us")
      logging.info(" | ".join(parts))

  @parameterized.named_parameters(
      dict(
          testcase_name="n8_h2048",
          num_cores=8,
          hidden=2048,
          local_rows=(1, 4, 8, 16, 32, 64, 128),
      ),
      dict(
          testcase_name="n8_h4096",
          num_cores=8,
          hidden=4096,
          local_rows=(1, 4, 8, 16, 32, 64, 128),
      ),
      dict(
          testcase_name="n8_h6144",
          num_cores=8,
          hidden=6144,
          local_rows=(1, 4, 8, 16, 32, 64),
      ),
      dict(
          testcase_name="n4_h2560",
          num_cores=4,
          hidden=2560,
          local_rows=(1, 4, 8, 16, 32, 64, 128),
      ),
      dict(
          testcase_name="n4_h4096",
          num_cores=4,
          hidden=4096,
          local_rows=(1, 4, 8, 16, 32, 64, 128),
      ),
      dict(
          testcase_name="n2_h2560",
          num_cores=2,
          hidden=2560,
          local_rows=(2, 8, 32, 64, 128),
      ),
      dict(
          testcase_name="n2_h3072",
          num_cores=2,
          hidden=3072,
          local_rows=(2, 8, 32, 64, 128),
      ),
  )
  def test_benchmark_reduce_scatter_sweep(
      self, num_cores: int, hidden: int, local_rows: tuple[int, ...]
  ):
    helper_util.skip_unless_supported(self, min_devices=num_cores)
    mesh = _make_mesh(num_cores)
    pspec = sharding.PartitionSpec("ep")
    named = sharding.NamedSharding(mesh, pspec)
    forms = ("flat", "hier") if num_cores == 8 else ("flat",)

    for r in local_rows:
      blocks = jax.random.normal(
          jax.random.key(100 + r),
          (num_cores, num_cores * r, hidden),
          dtype=jnp.float32,
      ).astype(jnp.bfloat16)
      x = jax.device_put(blocks, named)

      xla_fn = jax.shard_map(
          lambda t: jax.lax.psum_scatter(
              t[0], axis_name=("ep",), scatter_dimension=0, tiled=True
          ),
          mesh=mesh,
          in_specs=pspec,
          out_specs=pspec,
          check_vma=False,
      )
      xla_t = helper_util.Timed.create(xla_fn, x)
      xla_us = xla_t.latency_us()
      ref = jnp.sum(blocks.astype(jnp.float32), axis=0).astype(jnp.bfloat16)

      parts = [
          f"RS n={num_cores} lr={r:3d} h={hidden:4d} | xla={xla_us:6.2f}us"
      ]
      for form in forms:
        f_fn = _make_rs_fn(mesh, pspec, form)
        f_t = helper_util.Timed.create(f_fn, x)
        out = jax.block_until_ready(f_t.fn(f_t.args))
        helper_assert.assert_close(out, ref, atol=5e-2, rtol=2e-2)
        f_us = f_t.latency_us()
        parts.append(f"{form}={f_us:6.2f}us ({xla_us / f_us:5.2f}x)")
      logging.info(" | ".join(parts))

  @parameterized.named_parameters(
      dict(
          testcase_name="n8_h2048",
          num_cores=8,
          hidden=2048,
          local_rows=(1, 4, 8, 16, 32, 64, 128),
      ),
      dict(
          testcase_name="n8_h4096",
          num_cores=8,
          hidden=4096,
          local_rows=(1, 4, 8, 16, 32, 64, 128),
      ),
      dict(
          testcase_name="n8_h6144",
          num_cores=8,
          hidden=6144,
          local_rows=(1, 4, 8, 16, 32, 64),
      ),
      dict(
          testcase_name="n4_h2560",
          num_cores=4,
          hidden=2560,
          local_rows=(1, 2, 3, 4, 8, 16, 32, 64),
      ),
      dict(
          testcase_name="n4_h4096",
          num_cores=4,
          hidden=4096,
          local_rows=(1, 4, 8, 16, 32, 64),
      ),
      dict(
          testcase_name="n2_h2560",
          num_cores=2,
          hidden=2560,
          local_rows=(2, 8, 32, 64, 128),
      ),
      dict(
          testcase_name="n2_h3072",
          num_cores=2,
          hidden=3072,
          local_rows=(2, 8, 32, 64, 128),
      ),
  )
  def test_benchmark_all_gather_sweep(
      self, num_cores: int, hidden: int, local_rows: tuple[int, ...]
  ):
    helper_util.skip_unless_supported(self, min_devices=num_cores)
    mesh = _make_mesh(num_cores)
    in_pspec = sharding.PartitionSpec("ep")
    out_pspec = sharding.PartitionSpec()
    named = sharding.NamedSharding(mesh, in_pspec)
    forms = ("flat", "hier") if num_cores == 8 else ("flat",)

    for r in local_rows:
      data = jax.random.normal(
          jax.random.key(200 + r),
          (num_cores * r, hidden),
          dtype=jnp.float32,
      ).astype(jnp.bfloat16)
      x = jax.device_put(data, named)

      xla_fn = jax.shard_map(
          lambda t: jax.lax.all_gather(
              t, axis_name=("ep",), axis=0, tiled=True
          ),
          mesh=mesh,
          in_specs=in_pspec,
          out_specs=out_pspec,
          check_vma=False,
      )
      xla_t = helper_util.Timed.create(xla_fn, x)
      xla_us = xla_t.latency_us()
      ref = jax.block_until_ready(xla_t.fn(xla_t.args))

      parts = [
          f"AG n={num_cores} lr={r:3d} h={hidden:4d} | xla={xla_us:6.2f}us"
      ]
      for form in forms:
        f_fn = _make_ag_fn(mesh, in_pspec, out_pspec, form)
        f_t = helper_util.Timed.create(f_fn, x)
        out = jax.block_until_ready(f_t.fn(f_t.args))
        helper_assert.assert_bit_exact(out, ref)
        f_us = f_t.latency_us()
        parts.append(f"{form}={f_us:6.2f}us ({xla_us / f_us:5.2f}x)")
      logging.info(" | ".join(parts))


if __name__ == "__main__":
  absltest.main()
