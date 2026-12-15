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
"""Benchmarks for the Pallas Mosaic TPU dense indexer KD loss."""

import json
import os
from typing import Literal, cast

from absl import flags
from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from tokamax._src import benchmarking
from tokamax._src.ops.experimental.indexer_kd import api
from tokamax._src.ops.experimental.indexer_kd import test_base

_TIMING_METHOD = flags.DEFINE_enum(
    "timing_method",
    "hermetic_xprof",
    ("wallclock", "hermetic_xprof", "xprof"),
    "Timing method passed to `benchmarking.benchmark` (`xprof` uploads).",
)
_ITERS = 5


class IndexerKdBenchmarkTest(parameterized.TestCase):
  """TPU benchmarks for `indexer_kd_dense` forward and forward+VJP."""

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("TPU only.")

  def tearDown(self):
    super().tearDown()
    try:
      jax.effects_barrier()
    finally:
      for arr in jax.live_arrays():
        arr.delete()
      jax.clear_caches()

  @parameterized.named_parameters(
      dict(
          testcase_name="t4096_h64_j32_seg1",
          seq_len=4096,
          num_heads=64,
          num_student_heads=32,
          num_segments=1,
      ),
      dict(
          testcase_name="t4096_h128_j64_seg1",
          seq_len=4096,
          num_heads=128,
          num_student_heads=64,
          num_segments=1,
      ),
      dict(
          testcase_name="t8192_h64_j32_seg1",
          seq_len=8192,
          num_heads=64,
          num_student_heads=32,
          num_segments=1,
      ),
      dict(
          testcase_name="t8192_h64_j32_seg4",
          seq_len=8192,
          num_heads=64,
          num_student_heads=32,
          num_segments=4,
      ),
  )
  def test_indexer_kd_dense(
      self, seq_len, num_heads, num_student_heads, num_segments
  ):
    inputs = test_base.make_dense_inputs(
        T=seq_len,
        S=seq_len,
        H=num_heads,
        C=576,
        J=num_student_heads,
        D=128,
        dtype=jnp.bfloat16,
        num_segments=num_segments,
    )
    q_abs = inputs["q_abs"]
    latents = inputs["latents"]
    qi = inputs["qi"]
    w = inputs["w"]
    k = inputs["k"]
    q_seg = inputs.get("q_segment_ids")
    kv_seg = inputs.get("kv_segment_ids")
    method = cast(
        Literal["wallclock", "hermetic_xprof", "xprof"], _TIMING_METHOD.value
    )

    def fwd(xs):
      qa, lat, qi_, w_, k_ = xs
      return api.indexer_kd_dense(
          qa,
          lat,
          qi_,
          w_,
          k_,
          q_segment_ids=q_seg,
          kv_segment_ids=kv_seg,
          fp32_scores=True,
          implementation="mosaic",
      )

    def fwd_bwd(xs):
      qa, lat, qi_, w_, k_ = xs

      def loss(qi_arg, w_arg, k_arg):
        return jnp.sum(
            api.indexer_kd_dense(
                qa,
                lat,
                qi_arg,
                w_arg,
                k_arg,
                q_segment_ids=q_seg,
                kv_segment_ids=kv_seg,
                fp32_scores=True,
                implementation="mosaic",
            )
        )

      return jax.value_and_grad(loss, argnums=(0, 1, 2))(qi_, w_, k_)

    args = (q_abs, latents, qi, w, k)
    fwd_res = benchmarking.benchmark(
        fwd, args, iterations=_ITERS, method=method
    )
    fwd_bwd_res = benchmarking.benchmark(
        fwd_bwd, args, iterations=_ITERS, method=method
    )
    payload = dict(
        device=jax.devices()[0].device_kind,
        seq_len=seq_len,
        num_heads=num_heads,
        num_student_heads=num_student_heads,
        num_segments=num_segments,
        timing_method=method,
        fwd_ms=fwd_res.median_evaluation_time_ms,
        fwd_bwd_ms=fwd_bwd_res.median_evaluation_time_ms,
    )
    xprof_urls = {}
    if url := fwd_res.metadata.get("xprof_url"):
      xprof_urls["fwd"] = url
    if url := fwd_bwd_res.metadata.get("xprof_url"):
      xprof_urls["fwd_bwd"] = url
    if xprof_urls:
      payload["xprof_urls"] = xprof_urls
    line = json.dumps(payload, sort_keys=True)
    print("BENCHMARK", line, flush=True)
    out_dir = os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR")
    if out_dir:
      with open(os.path.join(out_dir, "benchmark.jsonl"), "a") as f:
        f.write(line + "\n")


if __name__ == "__main__":
  absltest.main()
