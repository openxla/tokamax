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
"""Production-shape numerics and benchmarks for output_reduce_unpack."""

import inspect

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import jax
from tokamax._src.ops.experimental.routing_moe.combine import kernel
from tokamax._src.ops.experimental.routing_moe.test.combine import combine_test_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_cases
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_reference
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_util

jax.config.parse_flags_with_absl()


class OutputReduceProdTest(parameterized.TestCase):

  def setUp(self):
    helper_util.skip_unless_supported(self)
    super().setUp()

  @parameterized.product(case=helper_cases.PROD_CASES)
  def test_prod_cases(self, case: helper_cases.Case):
    case_inputs = combine_test_lib.ReduceCase.make_case(case, seed=54321)
    # Unwrap top-level compiler options so it can be re-wrapped in jax.jit.
    xla = helper_util.Timed.create(
        inspect.unwrap(helper_reference.reference_output_reduce_unpack),
        case_inputs.rows_compact,
        case_inputs.topk_weights,
        case_inputs.topk_indices,
        case_inputs.group_offset,
        num_local_experts=case_inputs.num_local_experts,
    )
    timed_kernel = helper_util.Timed.create(
        kernel.output_reduce_unpack,
        case_inputs.rows_compact,
        case_inputs.topk_weights,
        case_inputs.topk_indices,
        case_inputs.group_offset,
        num_local_experts=case_inputs.num_local_experts,
    )
    actual, kernel_us = timed_kernel.profile()
    case_inputs.assert_close(actual)
    logging.info("xla: %.1f us", xla.profile(trace=False)[1])
    logging.info("kernel: %.1f us", kernel_us)


if __name__ == "__main__":
  absltest.main()
