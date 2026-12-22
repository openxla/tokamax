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
"""Bit-exact memory, routing, and DMA unit tests for `routing_gmm`.

Uses small integers (`acc_dtype=float32`, `|sum| < 2^24`), power-of-2 scales,
and saturated `silu` so MXU/VPU math is order-independent and bit-exact against
XLA.
"""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import out_format
from tokamax._src.ops.experimental.routing_moe.gmm import kernel
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan
from tokamax._src.ops.experimental.routing_moe.test.gmm import gmm_test_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_assert
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_cases
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_inputs
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_reference
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_util

jax.config.parse_flags_with_absl()

_FP8_OUT_FORMAT = out_format.ActivationFormat(
    dtype=jnp.float8_e4m3fn, quant=out_format.LaneStrided()
)


def _exact_ints(
    key: jax.Array,
    shape: tuple[int, ...],
    dtype: jax.typing.DTypeLike,
    *,
    bound: int = 3,
) -> jax.Array:
  """Returns integers in `[-bound, bound]` for exact `float32` sums."""
  return jax.random.randint(key, shape, -bound, bound + 1, jnp.int32).astype(
      dtype
  )


def _pow2_scales(key: jax.Array, shape: tuple[int, ...]) -> jax.Array:
  """Returns `float32` scales in `{0.5, 1.0, 2.0}` for lossless scaling."""
  exps = jax.random.randint(key, shape, -1, 2, jnp.int32)
  return jnp.ldexp(jnp.ones(shape, jnp.float32), exps)


def _make_routing(
    *,
    num_tokens: int,
    num_experts: int,
    topk: int,
    group_offset: int = 0,
    num_local_experts: int | None = None,
    num_skipped: int = 0,
    padded_ratio: float = 0.0,
    seed: int = 0,
) -> helper_inputs.Routing:
  """Creates deterministic routing metadata."""
  gating = helper_inputs.random_gating(
      jax.random.key(seed), num_tokens, num_experts, dtype=jnp.float32
  )
  _, topk_indices = helper_inputs.top_k(gating, topk)
  if num_skipped > 0:
    topk_indices = topk_indices % (num_experts - num_skipped)
  if padded_ratio > 0.0:
    active = helper_inputs.active_token_mask(
        num_tokens, padded_ratio, prefix=True
    )
    topk_indices = jnp.where(active[:, None], topk_indices, num_experts)
  return helper_inputs.Routing.make_routing(
      topk_indices,
      num_experts,
      group_offset=group_offset,
      num_local_experts=num_local_experts,
  )


class RoutingGmmMemoryUnitTest(parameterized.TestCase):

  def setUp(self):
    helper_util.skip_unless_supported(self)
    super().setUp()

  @parameterized.named_parameters(
      dict(
          testcase_name="direct_no_offset",
          routed_in=False,
          routed_out=False,
          group_offset=None,
          tile_n=None,
      ),
      dict(
          testcase_name="direct_with_offset",
          routed_in=False,
          routed_out=False,
          group_offset=4,
          tile_n=None,
          hidden_size=384,
          out_size=128,
      ),
      dict(
          testcase_name="gather_multi_tile_n",
          routed_in=True,
          routed_out=False,
          group_offset=None,
          tile_n=256,
      ),
      dict(
          testcase_name="scatter_offset_multi_tile_n",
          routed_in=False,
          routed_out=True,
          group_offset=4,
          tile_n=256,
      ),
      dict(
          testcase_name="gather_scatter_prefetched_smem_live_walk",
          routed_in=True,
          routed_out=True,
          group_offset=4,
          tile_n=256,
          prefetched_x=True,
          smem_indices=True,
          live_group_walk=True,
      ),
      dict(
          testcase_name="ragged_tokens_small_tile_m",
          routed_in=True,
          routed_out=True,
          group_offset=None,
          tile_n=256,
          num_tokens=17,
          tile_m=8,
      ),
      dict(
          testcase_name="empty_local_shard",
          routed_in=True,
          routed_out=True,
          group_offset=8,
          tile_n=256,
          num_skipped=8,
      ),
  )
  def test_unquantized_routing_and_dma_bit_exact(
      self,
      routed_in: bool,
      routed_out: bool,
      group_offset: int | None,
      tile_n: int | None,
      num_tokens: int = 64,
      hidden_size: int = 1024,
      out_size: int = 512,
      tile_m: int | None = None,
      num_skipped: int = 0,
      prefetched_x: bool | None = None,
      smem_indices: bool | None = None,
      live_group_walk: bool | None = None,
  ):
    num_experts, topk = 16, 4
    num_local = 8 if group_offset is not None else num_experts
    routing = _make_routing(
        num_tokens=num_tokens,
        num_experts=num_experts,
        topk=topk,
        group_offset=0 if group_offset is None else group_offset,
        num_local_experts=num_local,
        num_skipped=num_skipped,
        seed=1,
    )
    kx, kw, kb = jax.random.split(jax.random.key(2), 3)
    x_raw = _exact_ints(kx, (num_tokens, hidden_size), jnp.bfloat16)
    x_in = x_raw if routed_in else x_raw[routing.gather_indices]
    x_compact = helper_reference.reference_input_pack(x_in)
    w_raw = _exact_ints(kw, (num_local, hidden_size, out_size), jnp.bfloat16)
    bias = _exact_ints(kb, (num_local, 1, out_size), jnp.bfloat16)
    w = arg.SingleWeightWrapper.create(w_raw, bias=bias)

    kwargs = dict(
        gather=routing.gather if routed_in else None,
        scatter=routing.scatter if routed_out else None,
        **routing.kernel_kwargs,
    )
    actual = kernel.routing_gmm(
        x_compact,
        w,
        custom_plan=gmm_plan.RoutingGmmPlan(
            acc_dtype=jnp.float32,
            tile_m=tile_m,
            tile_n=tile_n,
            prefetched_x=prefetched_x,
            smem_indices=smem_indices,
            live_group_walk=live_group_walk,
        ),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = helper_reference.reference_routing_gmm(x_compact, w, **kwargs)  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    self.assertEqual(actual.spec, expected.spec)
    rows = routing.scattered_rows if routed_out else routing.sorted_rows
    if num_skipped == 8 and group_offset == 8:
      self.assertEmpty(rows)
    helper_assert.assert_bit_exact(
        gmm_test_lib.to_large_layout(actual)[rows],
        gmm_test_lib.to_large_layout(expected)[rows],
    )

  @parameterized.named_parameters(
      dict(testcase_name="fused", fuse_up_and_down=True, tile_n=None),
      dict(
          testcase_name="unfused_inter_128",
          fuse_up_and_down=False,
          tile_n=None,
          inter_size=128,
      ),
      dict(
          testcase_name="unfused_multi_tile_n",
          fuse_up_and_down=False,
          tile_n=256,
      ),
  )
  def test_two_projection_saturated_silu_bit_exact(
      self,
      fuse_up_and_down: bool,
      tile_n: int | None,
      inter_size: int = 512,
  ):
    num_tokens, num_experts, topk = 64, 16, 4
    hidden_size = 512
    routing = _make_routing(
        num_tokens=num_tokens, num_experts=num_experts, topk=topk, seed=3
    )
    kx, kw1g, kw1u, kb1, kw2, kb2 = jax.random.split(jax.random.key(4), 6)
    # `w2` requires `fuse_act`. `gate >= 32.0` saturates `sigmoid(gate)` to
    # `1.0` in `float32`, avoiding VPU `exp` ULP differences.
    x_raw = jax.random.randint(
        kx, (num_tokens, hidden_size), 0, 2, jnp.int32
    ).astype(jnp.bfloat16)
    x_compact = helper_reference.reference_input_pack(x_raw)
    w1_gate = jax.random.randint(
        kw1g, (num_experts, hidden_size, inter_size), 0, 2, jnp.int32
    ).astype(jnp.bfloat16)
    w1_up = _exact_ints(
        kw1u, (num_experts, hidden_size, inter_size), jnp.bfloat16, bound=1
    )
    b1_gate = jnp.full((num_experts, 1, inter_size), 32.0, jnp.bfloat16)
    b1_up = _exact_ints(
        kb1, (num_experts, 1, inter_size), jnp.bfloat16, bound=1
    )
    w1_raw = jnp.concatenate([w1_gate, w1_up], axis=-1)
    b1 = jnp.concatenate([b1_gate, b1_up], axis=-1)
    w2_raw = _exact_ints(
        kw2, (num_experts, inter_size, hidden_size), jnp.bfloat16, bound=1
    )
    b2 = _exact_ints(kb2, (num_experts, 1, hidden_size), jnp.bfloat16, bound=2)
    w1 = arg.SingleWeightWrapper.create(w1_raw, bias=b1, fused_gate_up=True)
    w2 = arg.SingleWeightWrapper.create(w2_raw, bias=b2)

    kwargs = dict(
        w2=w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        **routing.kernel_kwargs,
    )
    actual = kernel.routing_gmm(
        x_compact,
        w1,
        custom_plan=gmm_plan.RoutingGmmPlan(
            acc_dtype=jnp.float32,
            tile_n=tile_n,
            fuse_up_and_down=fuse_up_and_down,
        ),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = helper_reference.reference_routing_gmm(x_compact, w1, **kwargs)  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    rows = routing.scattered_rows
    helper_assert.assert_bit_exact(
        gmm_test_lib.to_large_layout(actual)[rows],
        gmm_test_lib.to_large_layout(expected)[rows],
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="weight_only_fp8_subchannel",
          w_dtype=jnp.float8_e4m3fn,
          w_q_block_size=512,
          prequant_x=False,
      ),
      dict(
          testcase_name="weight_only_int8_subchannel",
          w_dtype=jnp.int8,
          w_q_block_size=512,
          prequant_x=False,
      ),
      dict(
          testcase_name="prequant_fp8_subchannel",
          w_dtype=jnp.float8_e4m3fn,
          w_q_block_size=512,
          prequant_x=True,
      ),
      dict(
          testcase_name="prequant_int8_subchannel",
          w_dtype=jnp.int8,
          w_q_block_size=512,
          prequant_x=True,
      ),
  )
  def test_quantized_weights_and_prequant_x_dma_bit_exact(
      self,
      w_dtype: jax.typing.DTypeLike,
      w_q_block_size: int,
      prequant_x: bool,
  ):
    w_dtype = jnp.dtype(w_dtype)
    tpu_info = extended_tpu_info.get_extended_tpu_info()
    if prequant_x and not tpu_info.is_matmul_supported(w_dtype, w_dtype):
      self.skipTest(f"{w_dtype} x {w_dtype} matmul not supported on chip.")

    num_tokens, num_experts, topk = 64, 16, 4
    hidden_size, out_size = 1024, 512
    num_w_blocks = hidden_size // w_q_block_size
    routing = _make_routing(
        num_tokens=num_tokens, num_experts=num_experts, topk=topk, seed=5
    )
    kx, kw, ks, kb = jax.random.split(jax.random.key(6), 4)
    if prequant_x:
      # Fix each 512-col block's absmax to `dtype_max` (or `dtype_max / 2`) so
      # quantization scales are exact powers of 2 (`1.0` or `0.5`).
      dmax = (
          float(jnp.finfo(w_dtype).max)
          if jnp.issubdtype(w_dtype, jnp.floating)
          else float(jnp.iinfo(w_dtype).max)
      )
      x_f32 = _exact_ints(kx, (num_tokens, hidden_size), jnp.float32, bound=2)
      x_f32 = x_f32.at[:, 0].set(dmax).at[:, 512].set(dmax * 0.5)
      x_compact = helper_reference.reference_input_pack(
          x_f32,
          out_format.ActivationFormat(
              dtype=w_dtype, quant=out_format.Subchannel(block_size=512)
          ),
      )
      matmul_dtype = w_dtype
    else:
      x_raw = _exact_ints(kx, (num_tokens, hidden_size), jnp.bfloat16, bound=2)
      x_compact = helper_reference.reference_input_pack(x_raw)
      matmul_dtype = jnp.bfloat16

    w_raw = _exact_ints(
        kw, (num_experts, hidden_size, out_size), w_dtype, bound=2
    )
    if prequant_x:
      # Zero out the scale-anchor columns in `w` so all nonzero dot-product
      # terms stay small integers.
      w_raw = w_raw.at[:, 0, :].set(0).at[:, 512, :].set(0)
    w_scale = _pow2_scales(ks, (num_experts, num_w_blocks, 1, out_size))
    bias = _exact_ints(kb, (num_experts, 1, out_size), jnp.bfloat16, bound=2)
    w = arg.SingleWeightWrapper.create(w_raw, scale=w_scale, bias=bias)

    kwargs = dict(
        gather=routing.gather,
        scatter=routing.scatter,
        **routing.kernel_kwargs,
    )
    actual = kernel.routing_gmm(
        x_compact,
        w,
        custom_plan=gmm_plan.RoutingGmmPlan(
            acc_dtype=jnp.float32,
            matmul_dtype=matmul_dtype,
            tile_n=256,
        ),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = helper_reference.reference_routing_gmm(x_compact, w, **kwargs)  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    rows = routing.scattered_rows
    helper_assert.assert_bit_exact(
        gmm_test_lib.to_large_layout(actual)[rows],
        gmm_test_lib.to_large_layout(expected)[rows],
    )

  def test_padded_poisoned_rows_bit_exact(self):
    num_tokens, num_experts, topk = 64, 16, 4
    hidden_size, out_size = 512, 512
    routing = _make_routing(
        num_tokens=num_tokens,
        num_experts=num_experts,
        topk=topk,
        padded_ratio=0.5,
        seed=7,
    )
    kx, kw = jax.random.split(jax.random.key(8))
    x_raw = _exact_ints(kx, (num_tokens, hidden_size), jnp.bfloat16, bound=2)
    active = helper_inputs.active_token_mask(num_tokens, 0.5, prefix=True)
    x_poisoned = helper_inputs.poison_inactive_rows(x_raw, active)
    w = arg.SingleWeightWrapper.create(
        _exact_ints(kw, (num_experts, hidden_size, out_size), jnp.bfloat16)
    )
    kwargs = dict(
        gather=routing.gather,
        scatter=routing.scatter,
        **routing.kernel_kwargs,
    )
    actual = kernel.routing_gmm(
        helper_reference.reference_input_pack(x_poisoned),
        w,
        custom_plan=gmm_plan.RoutingGmmPlan(acc_dtype=jnp.float32, tile_n=256),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = helper_reference.reference_routing_gmm(
        helper_reference.reference_input_pack(x_raw), w, **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = routing.scattered_rows
    helper_assert.assert_bit_exact(
        gmm_test_lib.to_large_layout(actual)[rows],
        gmm_test_lib.to_large_layout(expected)[rows],
    )

  def test_fp8_lane_strided_out_exact_pow2_scale(self):
    num_tokens, num_experts, topk = 32, 8, 2
    hidden_size, out_size = 512, 512
    routing = _make_routing(
        num_tokens=num_tokens, num_experts=num_experts, topk=topk, seed=9
    )
    kx, kw = jax.random.split(jax.random.key(10))
    # `|x @ w| <= 512 < 896`, so `bias = 896.0` on cols `:128` fixes every
    # lane's absmax to `896.0`, giving exact power-of-2 scale `2.0`.
    x_raw = _exact_ints(kx, (num_tokens, hidden_size), jnp.bfloat16, bound=1)
    w_raw = (
        _exact_ints(
            kw, (num_experts, hidden_size, out_size), jnp.bfloat16, bound=1
        )
        .at[:, :, :128]
        .set(0)
    )
    bias = (
        jnp.zeros((num_experts, 1, out_size), jnp.bfloat16)
        .at[:, :, :128]
        .set(896.0)
    )
    w = arg.SingleWeightWrapper.create(w_raw, bias=bias)
    x_compact = helper_reference.reference_input_pack(x_raw)
    kwargs = dict(
        gather=routing.gather,
        scatter=routing.scatter,
        out_format=_FP8_OUT_FORMAT,
        **routing.kernel_kwargs,
    )
    actual = kernel.routing_gmm(
        x_compact,
        w,
        custom_plan=gmm_plan.RoutingGmmPlan(acc_dtype=jnp.float32),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = helper_reference.reference_routing_gmm(x_compact, w, **kwargs)  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    rows = np.asarray(routing.scattered_rows)
    helper_assert.assert_bit_exact(
        np.asarray(actual.data)[rows], np.asarray(expected.data)[rows]
    )

  @parameterized.named_parameters(
      ("ep2_all_active", False),
      ("ep2_empty_shard", True),
  )
  def test_remote_scatter_matches_xla_bit_exact(self, skip_last_shard: bool):
    sharding = helper_cases.MoESharding(ep=2)
    helper_util.skip_unless_supported(self, min_devices=sharding.num_cores)
    num_tokens, num_experts, topk = 64, 16, 4
    hidden_size, out_size = 512, 256
    mesh = helper_inputs.make_mesh(sharding)
    routing = _make_routing(
        num_tokens=num_tokens,
        num_experts=num_experts,
        topk=topk,
        num_skipped=num_experts // sharding.ep if skip_last_shard else 0,
        seed=11,
    )
    kx, kw = jax.random.split(jax.random.key(12))
    x_sorted = _exact_ints(
        kx, (num_tokens * topk, hidden_size), jnp.bfloat16, bound=2
    )
    x_compact = helper_reference.reference_input_pack(x_sorted)
    w_raw = _exact_ints(
        kw, (num_experts, hidden_size, out_size), jnp.bfloat16, bound=2
    )
    actual = gmm_test_lib.sharded_gmm_unpermute(
        x_compact,
        w_raw,
        routing.group_sizes,
        routing.sorted_to_flat,
        mesh=mesh,
        remote_scatter=True,
        custom_plan=gmm_plan.RoutingGmmPlan(acc_dtype=jnp.float32),
    )
    expected = helper_reference.reference_routing_gmm(
        x_compact,
        arg.SingleWeightWrapper.create(w_raw),
        routing.group_sizes,
        scatter=routing.scatter,
    ).data
    helper_assert.assert_bit_exact(actual, expected)


if __name__ == "__main__":
  absltest.main()
