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
"""Input preparation for output_reduce tests."""

import dataclasses
from typing import Self

import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.combine import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import out_format as out_format_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_assert
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_cases
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_inputs
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_reference


@jax.jit
def poison_invalid_rows(
    packed: arg.ActivationWrapper[jax.Array], valid: jax.Array
) -> arg.ActivationWrapper[jax.Array]:
  """Fills rows where `valid` is False with all-1s (NaN) bit patterns."""
  return dataclasses.replace(
      packed, data=helper_inputs.poison_inactive_rows(packed.data, valid)
  )


@dataclasses.dataclass(frozen=True)
class ReduceCase:
  """Inputs of one `output_reduce_unpack` call on the first EP shard.

  Attributes:
    rows: `[num_tokens * top_k, hidden]` gmm2 output rows in `(token, pick)`
      order.
    topk_weights: `[num_tokens, top_k]` routing weights of all shards.
    topk_indices: `[num_tokens, top_k]` expert of each pick.
    num_local_experts: Experts per shard.
    in_dtype: Element dtype of the compact input rows (`bfloat16` or
      `float8_e4m3fn`).
  """

  rows: jax.Array
  topk_weights: jax.Array
  topk_indices: jax.Array
  num_local_experts: int
  in_dtype: jnp.dtype = jnp.bfloat16.dtype

  @property
  def group_offset(self) -> jax.Array:
    """Starting expert index of the first EP shard."""
    return jnp.array([0], dtype=jnp.int32)

  @property
  def local_weights(self) -> jax.Array:
    """`topk_weights` restricted to this shard's picks."""
    return helper_reference.local_pick_weights(
        self.topk_weights, self.topk_indices, 0, self.num_local_experts
    )

  @property
  def in_format(self) -> out_format_lib.ActivationFormat | None:
    """Compact input format for `self.in_dtype`."""
    if self.in_dtype.itemsize == 1:
      return out_format_lib.ActivationFormat(
          dtype=self.in_dtype,
          quant=out_format_lib.LaneStrided(
              block_col_size=out_format_lib.tile_size
          ),
      )
    return None

  @property
  def rows_clean_compact(self) -> arg.ActivationWrapper[jax.Array]:
    """`rows` in the compact layout with no NaN."""
    return helper_reference.reference_input_pack(self.rows, self.in_format)

  @property
  def rows_compact(self) -> arg.ActivationWrapper[jax.Array]:
    """`rows` in the compact layout, NaN where this shard holds no row."""
    valid = self.local_weights.reshape(-1) != 0
    return poison_invalid_rows(self.rows_clean_compact, valid)

  def expected(
      self,
      out_dtype: jax.typing.DTypeLike,
      plan: plan_lib.OutputReducePlan | None = None,
  ) -> jax.Array:
    """Computes the reference weighted top-k sum in `out_dtype`."""
    return helper_reference.reference_output_reduce_unpack(
        self.rows_compact,
        self.topk_weights,
        self.topk_indices,
        self.group_offset,
        self.num_local_experts,
        out_dtype=out_dtype,
        plan=plan,
    )

  def assert_close(
      self,
      actual: jax.Array,
      plan: plan_lib.OutputReducePlan | None = None,
  ) -> None:
    """Asserts that `actual` has no NaNs and matches `expected(actual.dtype)`."""
    assert not bool(jnp.isnan(actual).any())
    helper_assert.assert_bit_exact(actual, self.expected(actual.dtype, plan))

  @classmethod
  def make_case(
      cls,
      case: helper_cases.Case,
      *,
      in_dtype: jax.typing.DTypeLike = jnp.bfloat16,
      seed: int = 1234,
  ) -> Self:
    """Generates random gmm2 rows and the top-k routing of `case`."""
    shape = case.shape
    k_gate, k_rows = jax.random.split(jax.random.key(seed))
    gating_output = helper_inputs.random_gating(
        k_gate,
        case.num_tokens,
        shape.num_experts,
        max_to_mean_load=case.max_to_mean_load,
        dtype=jnp.float32,
    )
    topk_weights, topk_indices = helper_inputs.top_k(
        gating_output, shape.top_k, renormalize=shape.renormalize
    )
    rows = jax.random.normal(
        k_rows, (case.num_rows, shape.hidden_size), jnp.bfloat16
    )
    return cls(
        rows=rows / 10,
        topk_weights=topk_weights,
        topk_indices=topk_indices,
        num_local_experts=case.num_local_experts,
        in_dtype=jnp.dtype(in_dtype),
    )
