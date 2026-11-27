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
from importlib import resources
import json
import os
from typing import Any, Final, cast

from absl.testing import absltest
from absl.testing import parameterized
import immutabledict
import jax
import jax.numpy as jnp
from tokamax._src import config as config_lib
from tokamax._src.autotuning import arg_spec
from tokamax._src.autotuning import cache
from tokamax._src.ops import op as op_lib
from tokamax._src.ops.attention import base as attention_base
from tokamax._src.ops.causal_conv1d_gated_delta_rule import pallas_mosaic_tpu as gdn_pallas_mosaic_tpu
from tokamax._src.ops.linear_softmax_cross_entropy_loss import base as lce_base
from tokamax._src.ops.linear_softmax_cross_entropy_loss import pallas_mosaic_tpu as lce_pallas_mosaic_tpu
from tokamax._src.ops.normalization import base as normalization_base

try:
  from tokamax._src.ops.attention import triton as attention_triton  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-module-attribute]
  from tokamax._src.ops.attention import triton_vjp as attention_triton_vjp  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-module-attribute]
except ImportError:
  attention_triton = None  # pyrefly: ignore[assignment]
  attention_triton_vjp = None  # pyrefly: ignore[assignment]

try:
  from tokamax._src.ops.normalization import triton  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-module-attribute]
except ImportError:
  triton = None  # pyrefly: ignore[assignment]

_KNOWN_CACHE_FILE_NAMES: Final[tuple[str, ...]] = (
    "nvidia_h100_80gb_hbm3/triton_normalization.json",
    "nvidia_h100_80gb_hbm3/pallas_mosaic_gpu_flash_attention.json",
    "nvidia_h100_80gb_hbm3/pallas_mosaic_gpu_ragged_dot.json",
    "tpu7x/pallas_mosaic_tpu_ragged_dot.json",
)

_CACHE_PATHS: Final[immutabledict.immutabledict[str, str]] = (
    immutabledict.immutabledict({
        "external": "data/autotuning",
    })
)


class CacheTest(parameterized.TestCase):

  @parameterized.parameters(
      ("TPU7x", attention_base.DotProductAttention),
      # Binds every stored GDN key against the current `_fwd` signature, so a
      # renamed or newly added kwarg cannot silently break cache loading.
      (
          "TPU7x",
          gdn_pallas_mosaic_tpu.PallasMosaicTpuCausalConv1dGatedDeltaRule,
      ),
      *(
          ()
          if triton is None
          else (
              ("NVIDIA H100 80GB HBM3", triton.TritonNormalization),
              ("not_a_real_device", triton.TritonNormalization),
          )
      ),
      *(
          ()
          if attention_triton is None
          else (
              ("NVIDIA A100-SXM4-40GB", attention_triton.TritonFlashAttention),
              ("NVIDIA H100 80GB HBM3", attention_triton.TritonFlashAttention),
          )
      ),
      *(
          ()
          if attention_triton_vjp is None
          else (
              (
                  "NVIDIA H100 80GB HBM3",
                  attention_triton_vjp.TritonFlashAttentionVjp,
              ),
          )
      ),
  )
  def test_load_cache(self, device: str, op_cls: Any):
    device_cache = cache.AutotuningCache(op_cls())._load_cache(device)
    self.assertIsInstance(device_cache, dict)
    if device == "not_a_real_device":
      self.assertEmpty(device_cache)
    else:
      self.assertNotEmpty(device_cache)

  def test_validate_json_cache_files(self):
    """Checks that all cache files are valid JSON."""
    tokamax_files = resources.files("tokamax")
    for cache_path in _CACHE_PATHS.values():
      for device_dir in (tokamax_files / cache_path).iterdir():
        for cache_file in device_dir.iterdir():
          with self.subTest(str(cache_file)):
            self.assertTrue(cache_file.is_file())
            self.assertTrue(cache_file.name.endswith(".json"))
            json.loads(cache_file.read_text())

  def test_ignore_cache(self):
    if triton is None:
      self.skipTest("Triton implementation is not available.")
    with config_lib.ignore_autotuning_cache(True):
      self.assertEmpty(
          cache.AutotuningCache(triton.TritonNormalization())._load_cache(
              "NVIDIA H100 80GB HBM3"
          )
      )
    with config_lib.ignore_autotuning_cache(False):
      self.assertNotEmpty(
          cache.AutotuningCache(triton.TritonNormalization())._load_cache(
              "NVIDIA H100 80GB HBM3"
          )
      )

  def test_caches_exist(self):
    """Checks that the cache files exist for some basic cache files."""
    # Add more caches for other devices and operations.
    tokamax_files = resources.files("tokamax")
    for file_name in _KNOWN_CACHE_FILE_NAMES:
      path = tokamax_files / _CACHE_PATHS["external"] / file_name
      self.assertTrue(path.is_file())

  def test_legacy_lce_cache_ignores_default_matmul_precision(self):
    """Legacy LCE cache entries without `precision` bind to DEFAULT_PRECISION."""
    x = cast(jax.Array, jax.ShapeDtypeStruct((1024, 4096), jnp.float32))
    labels = cast(jax.Array, jax.ShapeDtypeStruct((1024,), jnp.int32))
    w = cast(jax.Array, jax.ShapeDtypeStruct((4096, 151936), jnp.bfloat16))
    lse = cast(jax.Array, jax.ShapeDtypeStruct((1024,), jnp.float32))
    scalar = cast(jax.Array, jax.ShapeDtypeStruct((), jnp.float32))

    fwd_op = (
        lce_pallas_mosaic_tpu.PallasMosaicTpuLinearSoftmaxCrossEntropyLoss()
    )
    vjp_op = (
        lce_pallas_mosaic_tpu.PallasMosaicTpuLinearSoftmaxCrossEntropyLossVjp()
    )
    with jax.default_matmul_precision("highest"):
      fwd_cache = cache.AutotuningCache(
          fwd_op, paths=[_CACHE_PATHS["external"]]
      )._load_cache("TPU7x")
      vjp_cache = cache.AutotuningCache(
          vjp_op, paths=[_CACHE_PATHS["external"]]
      )._load_cache("TPU7x")

      fwd_default_key = fwd_op.bind(
          x,
          labels,
          w,
          reduction="mean",
          precision=lce_base.DEFAULT_PRECISION,
          return_residuals=False,
      ).autotuning_cache_key
      fwd_highest_key = fwd_op.bind(
          x,
          labels,
          w,
          reduction="mean",
          precision=None,
          return_residuals=False,
      ).autotuning_cache_key
      self.assertIn(fwd_default_key, fwd_cache)
      self.assertNotIn(fwd_highest_key, fwd_cache)

      vjp_default_key = vjp_op.bind(
          (lse,),
          scalar,
          scalar,
          x,
          labels,
          w,
          reduction="mean",
          precision=lce_base.DEFAULT_PRECISION,
          return_residuals=False,
      ).autotuning_cache_key
      vjp_highest_key = vjp_op.bind(
          (lse,),
          scalar,
          scalar,
          x,
          labels,
          w,
          reduction="mean",
          precision=None,
          return_residuals=False,
      ).autotuning_cache_key
      self.assertIn(vjp_default_key, vjp_cache)
      self.assertNotIn(vjp_highest_key, vjp_cache)


if __name__ == "__main__":
  absltest.main()
