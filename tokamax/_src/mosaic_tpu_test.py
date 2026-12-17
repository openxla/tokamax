# Copyright 2026 DeepMind Technologies Limited. All Rights Reserved.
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
"""Tests for Mosaic-TPU utilities."""

from unittest import mock

from absl.testing import absltest
import jax
from jax.extend import backend
from tokamax._src import mosaic_tpu


class MosaicTpuTest(absltest.TestCase):

  def test_has_mosaic_tpu_support(self):
    cpu_device = jax.devices("cpu")[0]
    tpu_v7 = jax.sharding.AbstractDevice(
        device_kind="TPU7x", num_cores=1, platform="tpu"
    )
    tpu_v5 = jax.sharding.AbstractDevice(
        device_kind="TPU v5 lite", num_cores=1, platform="tpu"
    )
    tpu_v4 = jax.sharding.AbstractDevice(
        device_kind="TPU v4", num_cores=2, platform="tpu"
    )
    with mock.patch.object(
        backend, "get_default_device", return_value=cpu_device
    ):
      self.assertFalse(mosaic_tpu.has_mosaic_tpu_support(cpu_device))
      self.assertFalse(mosaic_tpu.has_mosaic_tpu_support(None))
      self.assertTrue(mosaic_tpu.has_mosaic_tpu_support(tpu_v7))
      self.assertTrue(mosaic_tpu.has_mosaic_tpu_support(tpu_v5))
      self.assertFalse(mosaic_tpu.has_mosaic_tpu_support(tpu_v4))

      tpu_v7_none_cores = jax.sharding.AbstractDevice(
          device_kind="TPU7x", num_cores=None, platform="tpu"
      )
      mesh_v7_none_cores = jax.sharding.AbstractMesh(
          (2,),
          ("x",),
          axis_types=(jax.sharding.AxisType.Auto,),
          abstract_device=tpu_v7_none_cores,
      )
      with jax.sharding.use_abstract_mesh(mesh_v7_none_cores):
        self.assertTrue(mosaic_tpu.has_mosaic_tpu_support(tpu_v7_none_cores))

  def test_has_mosaic_tpu_support_under_explicit_abstract_mesh(self):
    cpu_device = jax.devices("cpu")[0]
    tpu_v7 = jax.sharding.AbstractDevice(
        device_kind="TPU7x", num_cores=1, platform="tpu"
    )
    tpu_v7_none_cores = jax.sharding.AbstractDevice(
        device_kind="TPU7x", num_cores=None, platform="tpu"
    )
    tpu_v4 = jax.sharding.AbstractDevice(
        device_kind="TPU v4", num_cores=2, platform="tpu"
    )
    # Default axis_types is AxisType.Explicit.
    explicit_none_mesh = jax.sharding.AbstractMesh((2,), ("x",))
    explicit_v4_mesh = jax.sharding.AbstractMesh(
        (2,), ("x",), abstract_device=tpu_v4
    )
    explicit_v7_none_cores_mesh = jax.sharding.AbstractMesh(
        (2,), ("x",), abstract_device=tpu_v7_none_cores
    )
    with mock.patch.object(
        backend, "get_default_device", return_value=cpu_device
    ):
      with jax.sharding.use_abstract_mesh(explicit_none_mesh):
        self.assertTrue(mosaic_tpu.has_mosaic_tpu_support(tpu_v7))
        self.assertIs(jax.sharding.get_abstract_mesh(), explicit_none_mesh)
      with jax.sharding.use_abstract_mesh(explicit_v4_mesh):
        self.assertTrue(mosaic_tpu.has_mosaic_tpu_support(tpu_v7))
        self.assertIs(jax.sharding.get_abstract_mesh(), explicit_v4_mesh)
      with jax.sharding.use_abstract_mesh(explicit_v7_none_cores_mesh):
        self.assertTrue(mosaic_tpu.has_mosaic_tpu_support(tpu_v7_none_cores))
        self.assertTrue(mosaic_tpu.has_mosaic_tpu_support(None))
        self.assertFalse(mosaic_tpu.has_mosaic_tpu_support(tpu_v4))
        self.assertIs(
            jax.sharding.get_abstract_mesh(), explicit_v7_none_cores_mesh
        )

  def test_adaptive_sublane_size_follows_active_mesh(self):
    tpu_v6_mesh = jax.sharding.AbstractMesh(
        (1,),
        ("x",),
        axis_types=(jax.sharding.AxisType.Auto,),
        abstract_device=jax.sharding.AbstractDevice(
            device_kind="TPU v6 lite", num_cores=1, platform="tpu"
        ),
    )
    tpu_v7_mesh = jax.sharding.AbstractMesh(
        (1,),
        ("x",),
        axis_types=(jax.sharding.AxisType.Auto,),
        abstract_device=jax.sharding.AbstractDevice(
            device_kind="TPU7x", num_cores=1, platform="tpu"
        ),
    )
    with jax.sharding.use_abstract_mesh(tpu_v6_mesh):
      self.assertEqual(mosaic_tpu._adaptive_sublane_size(), 8)
    with jax.sharding.use_abstract_mesh(tpu_v7_mesh):
      self.assertEqual(mosaic_tpu._adaptive_sublane_size(), 16)
    with jax.sharding.use_abstract_mesh(tpu_v6_mesh):
      self.assertEqual(mosaic_tpu._adaptive_sublane_size(), 8)


if __name__ == "__main__":
  absltest.main()
