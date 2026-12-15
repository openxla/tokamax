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
"""Times the training Lightning Indexer kernels with and without tile skips."""

import functools
import json
import os
from typing import Literal, cast

from absl import flags
from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from tokamax._src import benchmarking
from tokamax._src.ops.experimental.lightning_indexer_training import training_reference
from tokamax._src.ops.experimental.lightning_indexer_training import training_scores

_TIMING_METHOD = flags.DEFINE_enum(
    "lightning_indexer_timing_method",
    "wallclock",
    ("wallclock", "hermetic_xprof", "xprof"),
    "Timing method passed to `benchmarking.benchmark` (`xprof` uploads).",
)
_ITERS = 10


def _inputs(seq_len: int, heads: int, num_segments: int):
  kq, kk, kw, kd = jax.random.split(jax.random.key(0), 4)
  q = jax.random.normal(kq, (1, seq_len, heads, 128), jnp.bfloat16)
  k = jax.random.normal(kk, (1, seq_len, 128), jnp.bfloat16)
  w = jax.random.normal(kw, (1, seq_len, heads), jnp.float32)
  ds = jax.random.normal(kd, (1, seq_len, seq_len), jnp.float32)
  q_positions = training_reference.default_q_positions(1, seq_len, seq_len)
  segments = jnp.arange(seq_len, dtype=jnp.int32) * num_segments // seq_len
  segments = segments[None]
  return q, w, k, q_positions, segments, segments, ds


def _run_fwd(xs, *, block_skip: bool):
  return training_scores.scores_fwd(
      *xs,
      causal=True,
      mask_value=float("-inf"),
      block_q=256,
      block_kv=512,
      block_skip=block_skip,
  )


def _run_bwd(xs, *, block_skip: bool):
  return training_scores.scores_bwd(
      *xs,
      causal=True,
      block_q=256,
      block_kv=512,
      block_skip=block_skip,
  )


class TrainingBenchmarkTest(parameterized.TestCase):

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

  @parameterized.product(
      seq_len=(16384, 32768), heads=(32, 64), num_segments=(1, 4)
  )
  def test_time(self, seq_len, heads, num_segments):
    q, w, k, qpos, qseg, kseg, ds = _inputs(seq_len, heads, num_segments)
    method = cast(
        Literal["wallclock", "hermetic_xprof", "xprof"], _TIMING_METHOD.value
    )
    result = dict(
        device=jax.devices()[0].device_kind,
        seq_len=seq_len,
        heads=heads,
        num_segments=num_segments,
        timing_method=method,
    )
    ms: dict[str, float] = {}
    xprof_urls: dict[str, str] = {}
    speedup: dict[str, float] = {}
    fwd_args = (q, w, k, qpos, qseg, kseg)
    bwd_args = (q, w, k, qpos, qseg, kseg, ds)
    for block_skip in (False, True):
      name = "skip" if block_skip else "no_skip"
      fwd_res = benchmarking.benchmark(
          jax.jit(functools.partial(_run_fwd, block_skip=block_skip)),
          fwd_args,
          iterations=_ITERS,
          method=method,
      )
      bwd_res = benchmarking.benchmark(
          jax.jit(functools.partial(_run_bwd, block_skip=block_skip)),
          bwd_args,
          iterations=_ITERS,
          method=method,
      )
      ms[f"{name}_fwd"] = fwd_res.median_evaluation_time_ms
      ms[f"{name}_bwd"] = bwd_res.median_evaluation_time_ms
      ms[f"{name}_fwd_bwd"] = ms[f"{name}_fwd"] + ms[f"{name}_bwd"]
      if fwd_url := fwd_res.metadata.get("xprof_url"):
        xprof_urls[f"{name}_fwd"] = fwd_url
      if bwd_url := bwd_res.metadata.get("xprof_url"):
        xprof_urls[f"{name}_bwd"] = bwd_url
    for part in ("fwd", "bwd", "fwd_bwd"):
      speedup[part] = ms[f"no_skip_{part}"] / ms[f"skip_{part}"]
    payload = dict(result, ms=ms, speedup=speedup)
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
