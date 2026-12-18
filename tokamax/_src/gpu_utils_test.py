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
from unittest import mock

from absl.testing import absltest
import jax
from jax.extend import backend
from tokamax._src import gpu_utils


# Pre-release VR200 drivers report "NVIDIA Graphics Device".
_VR200_DEVICE_KINDS = ("VR200", "VR NVL72", "R200", "NVIDIA Graphics Device")


class GpuUtilsTest(absltest.TestCase):

  def test_triton_support(self):
    is_gpu = jax.default_backend() == "gpu"
    self.assertEqual(gpu_utils.has_triton_support(), is_gpu)

  def test_mosaic_gpu_support(self):
    if jax.default_backend() != "gpu":
      self.assertFalse(gpu_utils.has_mosaic_gpu_support())
      return

    device_kind = jax.devices()[0].device_kind
    expected = any(
        k in device_kind
        for k in ("A100", "H100", "B200", "GB300", *_VR200_DEVICE_KINDS)
    )
    self.assertEqual(gpu_utils.has_mosaic_gpu_support(), expected)

  def test_is_sm80(self):
    self.assertEqual(
        gpu_utils.is_sm80(), "A100" in jax.devices()[0].device_kind
    )

  def test_is_sm90(self):
    self.assertEqual(
        gpu_utils.is_sm90(), "H100" in jax.devices()[0].device_kind
    )

  def test_is_sm100(self):
    device_kind = jax.devices()[0].device_kind
    self.assertEqual(
        gpu_utils.is_sm100(),
        any(k in device_kind for k in ("B200", "GB300", *_VR200_DEVICE_KINDS)),
    )

  def test_is_sm103(self):
    self.assertEqual(
        gpu_utils.is_sm103(), "GB300" in jax.devices()[0].device_kind
    )
    sm100_dev = mock.Mock(platform="gpu", compute_capability="10.0")
    sm103_dev = mock.Mock(platform="gpu", compute_capability="10.3")
    self.assertFalse(gpu_utils.is_sm103(sm100_dev))
    self.assertTrue(gpu_utils.is_sm103(sm103_dev))
    self.assertTrue(gpu_utils.is_sm100(sm103_dev))

  def test_is_sm107(self):
    device_kind = jax.devices()[0].device_kind
    self.assertEqual(
        gpu_utils.is_sm107(),
        any(k in device_kind for k in _VR200_DEVICE_KINDS),
    )
    sm100_dev = mock.Mock(platform="gpu", compute_capability="10.0")
    sm107_dev = mock.Mock(platform="gpu", compute_capability="10.7")
    self.assertFalse(gpu_utils.is_sm107(sm100_dev))
    self.assertTrue(gpu_utils.is_sm107(sm107_dev))
    self.assertTrue(gpu_utils.is_sm100(sm107_dev))

  def test_has_tcgen05_int8_support(self):
    self.assertEqual(
        gpu_utils.has_tcgen05_int8_support(),
        "B200" in jax.devices()[0].device_kind,
    )
    sm100_dev = mock.Mock(platform="gpu", compute_capability="10.0")
    sm103_dev = mock.Mock(platform="gpu", compute_capability="10.3")
    sm107_dev = mock.Mock(platform="gpu", compute_capability="10.7")
    self.assertTrue(gpu_utils.has_tcgen05_int8_support(sm100_dev))
    self.assertFalse(gpu_utils.has_tcgen05_int8_support(sm103_dev))
    self.assertFalse(gpu_utils.has_tcgen05_int8_support(sm107_dev))

  def test_virtual_and_abstract_gpu_devices(self):
    h100_abs = jax.sharding.AbstractDevice(
        device_kind="NVIDIA H100 80GB HBM3", num_cores=None, platform="gpu"
    )
    tpu_abs = jax.sharding.AbstractDevice(
        device_kind="TPU7x", num_cores=1, platform="tpu"
    )
    none_cc_gpu = mock.Mock(
        platform="gpu", compute_capability=None, device_kind="NVIDIA B200"
    )
    none_kind_gpu = mock.Mock(
        platform="gpu", compute_capability=None, device_kind=None
    )
    sm75_gpu = mock.Mock(
        platform="gpu", compute_capability="7.5", device_kind="Tesla T4"
    )
    unrecognized_fp4_gpu = jax.sharding.AbstractDevice(
        device_kind="NVIDIA NextGen FP4", num_cores=None, platform="gpu"
    )

    self.assertTrue(gpu_utils.has_mosaic_gpu_support(h100_abs))
    self.assertTrue(gpu_utils.has_triton_support(h100_abs))
    self.assertTrue(gpu_utils.has_mosaic_gpu_support(none_cc_gpu))
    self.assertTrue(gpu_utils.has_triton_support(none_cc_gpu))
    self.assertTrue(gpu_utils.has_mosaic_gpu_support(none_kind_gpu))
    self.assertTrue(gpu_utils.has_triton_support(none_kind_gpu))
    self.assertFalse(gpu_utils.is_sm100(none_kind_gpu))
    self.assertTrue(gpu_utils.has_mosaic_gpu_support(unrecognized_fp4_gpu))
    self.assertTrue(gpu_utils.has_triton_support(unrecognized_fp4_gpu))
    self.assertFalse(gpu_utils.has_mosaic_gpu_support(sm75_gpu))
    self.assertFalse(gpu_utils.has_triton_support(sm75_gpu))
    self.assertFalse(gpu_utils.has_mosaic_gpu_support(tpu_abs))
    self.assertFalse(gpu_utils.has_triton_support(tpu_abs))

  def test_abstract_device_inherits_matching_default_device_cc(self):
    abs_dev = jax.sharding.AbstractDevice(
        device_kind="NVIDIA CustomGPU", num_cores=None, platform="gpu"
    )
    default_dev = mock.Mock(
        platform="gpu",
        device_kind="NVIDIA CustomGPU",
        compute_capability="10.0",
    )
    with mock.patch.object(
        backend, "get_default_device", return_value=default_dev
    ):
      self.assertTrue(gpu_utils.is_sm100(abs_dev))
      self.assertTrue(gpu_utils.has_tcgen05_int8_support(abs_dev))
      none_kind_gpu = mock.Mock(
          platform="gpu", compute_capability=None, device_kind=None
      )
      self.assertFalse(gpu_utils.is_sm100(none_kind_gpu))


if __name__ == "__main__":
  absltest.main()
