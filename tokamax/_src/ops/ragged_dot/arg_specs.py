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
"""Ragged dot benchmark argument specifications."""

import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.autotuning import arg_spec
from tokamax._src.ops.ragged_dot import base


QArray = base.QArray
AsQArray = base.AsQArray


SPEC_SHAPES = {
    'compute_bound': (
        8,
        4096,
        4096,
        4096,
        jnp.bfloat16,
        jnp.bfloat16,
        [4096] + [0] * 7,
        '',
        ('primary', 'ci_tests'),
    ),
    'memory_bound': (
        8,
        8,
        4096,
        4096,
        jnp.bfloat16,
        jnp.bfloat16,
        [1] * 8,
        '',
        ('primary', 'ci_tests'),
    ),
    # FIXME: Use correct dtypes.
    '8x7b': (
        8,
        8192,
        14336,
        4096,
        jnp.bfloat16,
        jnp.bfloat16,
        None,
        'mixtral',
        ('primary', 'ci_tests'),
    ),
}


def _uniform_weight_group_sizes(
    m: int, num_groups: int, seed: int = 0
) -> tuple[int, ...]:
  # Similar to `gmm_v2.util.get_group_sizes`, the sizes are
  # much more skewed than those of `base.generate_group_sizes`.
  rng = np.random.default_rng(seed)
  weights = rng.uniform(size=num_groups - 1).astype(np.float32)
  weights /= weights.sum()
  sizes = np.floor(weights * m).astype(np.int32)
  return tuple(map(int, np.append(sizes, m - sizes.sum())))


def _make_spec(
    name,
    num_groups,
    m,
    n,
    k,
    lhs_dtype,
    rhs_dtype,
    group_sizes=None,
    project='',
    tags=(),
    excluded_platforms=(),
) -> arg_spec.ArgSpec:
  """Make an argument spec for a ragged dot operation."""
  lhs = jax.ShapeDtypeStruct((m, k), lhs_dtype)
  rhs = jax.ShapeDtypeStruct((num_groups, k, n), rhs_dtype)
  if group_sizes is None:
    group_sizes = base.GroupSizes(
        jax.ShapeDtypeStruct((num_groups,), dtype=jnp.int32), m
    )
  else:
    assert len(group_sizes) == num_groups
    group_sizes = base.GroupSizes(
        jax.ShapeDtypeStruct((num_groups,), dtype=jnp.int32), tuple(group_sizes)
    )

  args = dict(lhs=lhs, rhs=rhs, group_sizes=group_sizes)
  return arg_spec.ArgSpec(
      name=name,
      args=args,
      project=project,
      tags=tags,
      excluded_platforms=excluded_platforms,
  )


def _make_maxtext_spec(
    name_prefix, num_groups, *, m, n, k, tags=(),
) -> arg_spec.ArgSpec:
  return _make_spec(
      name=f'{name_prefix}-{m}x{k}_{num_groups}x{k}x{n}',
      num_groups=num_groups,
      m=m,
      n=n,
      k=k,
      lhs_dtype=jnp.bfloat16,
      rhs_dtype=jnp.bfloat16,
      project='maxtext',
      tags=tags,
      # MaxText ragged dot shapes are TPU workloads; skip them on GPU.
      excluded_platforms=('gpu',),
  )


def _make_maxtext_gmm_v2_spec(
    name: str,
    *,
    num_groups: int,
    m: int,
    n: int,
    k: int,
    block_size: int = 256,
    quantized: bool = True,
    project: str = 'maxtext',
    tags: tuple[arg_spec.Tag, ...] = ('primary',),
) -> arg_spec.ArgSpec:
  """Make a GMM v2 spec based on MaxText shapes."""
  lhs = jax.ShapeDtypeStruct((m, k), jnp.bfloat16)
  if quantized:
    args = dict(
        lhs=AsQArray(
            lhs,  # pyrefly: ignore[bad-argument-type]
            jnp.float8_e4m3fn,
            calibration_method='fixed,-224,224',
        ),
        rhs=QArray(
            qvalue=jax.ShapeDtypeStruct((num_groups, k, n), jnp.float8_e4m3fn),  # pyrefly: ignore[bad-argument-type]
            # Here the scale is 3-D, as produced by qwix.
            # `gmm_v2_perf_test` passes the kernel a 4-D scale with an explicit
            # jnp.expand_dims so its measurement does not include this expansion
            scale=jax.ShapeDtypeStruct(  # pyrefly: ignore[bad-argument-type]
                (num_groups, k // block_size, n), jnp.float32
            ),
        ),
        # Same distribution as `gmm_v2_perf_test`.
        group_sizes=base.GroupSizes(
            jax.ShapeDtypeStruct((num_groups,), dtype=jnp.int32),
            _uniform_weight_group_sizes(m, num_groups),
        ),
        zero_initialize=True,
        preferred_element_type=jnp.bfloat16,
    )
  else:
    rhs = jax.ShapeDtypeStruct((num_groups, k, n), jnp.bfloat16)
    args = dict(
        lhs=lhs,
        rhs=rhs,
        group_sizes=base.GroupSizes(
            jax.ShapeDtypeStruct((num_groups,), dtype=jnp.int32), m
        ),
        zero_initialize=True,
        preferred_element_type=jnp.bfloat16,
    )
  return arg_spec.ArgSpec(
      name=name,
      args=args,
      project=project,
      tags=tags,
      # MaxText ragged dot shapes are TPU workloads; skip them on GPU.
      excluded_platforms=('gpu',),
  )


def _make_fp8_gmm_v2_spec(
    name: str,
    *,
    num_groups: int,
    m: int,
    k: int,
    n: int,
    quantize_lhs: bool,
    equal_groups: bool,
    block_size: int = 256,
    fuse_act: str | None = None,
    project: str,
    tags: tuple[arg_spec.Tag, ...] = ('forward_only',),
) -> arg_spec.ArgSpec:
  """Makes a GMM v2 spec with fp8 weights.

  Args:
    name: Spec name.
    num_groups: Number of local experts.
    m: Number of routed rows.
    k: Contracting dimension.
    n: Output dimension, including both halves of a fused activation.
    quantize_lhs: Whether the kernel quantizes the activations to fp8 (W8A8).
      Otherwise the activations stay bf16 (W8A16).
    equal_groups: Whether all groups have `m // num_groups` rows. Otherwise the
      group sizes are random, as in the other specs (`generate_group_sizes`).
    block_size: Sub-channel block size of the weight scales along `k`.
    fuse_act: Optional fused gate-up activation.
    project: Project name.
    tags: Spec tags.

  Returns:
    The arg spec.
  """
  lhs = jax.ShapeDtypeStruct((m, k), jnp.bfloat16)
  args = dict(
      lhs=AsQArray(lhs, jnp.float8_e4m3fn) if quantize_lhs else lhs,  # pyrefly: ignore[bad-argument-type]
      rhs=QArray(
          qvalue=jax.ShapeDtypeStruct((num_groups, k, n), jnp.float8_e4m3fn),  # pyrefly: ignore[bad-argument-type]
          scale=jax.ShapeDtypeStruct(  # pyrefly: ignore[bad-argument-type]
              (num_groups, k // block_size, n), jnp.bfloat16
          ),
      ),
      group_sizes=base.GroupSizes(
          jax.ShapeDtypeStruct((num_groups,), dtype=jnp.int32),
          tuple([m // num_groups] * num_groups) if equal_groups else m,
      ),
      zero_initialize=True,
      fuse_gateup_activation=fuse_act,
      preferred_element_type=jnp.bfloat16,
  )
  return arg_spec.ArgSpec(name=name, args=args, project=project, tags=tags)


def _make_ullm_gmm_v2_spec(
    name: str,
    *,
    m: int,
    k: int,
    n: int,
    weight_dtype: jnp.dtype,
    block_size: int,
    fuse_act: str | None = None,
    num_groups: int = 64,
    num_global_groups: int | None = None,
    group_offset: int | None = None,
    scale_dtype: jnp.dtype = jnp.bfloat16,  # pyrefly: ignore[bad-function-definition]
    project: str = 'ullm',
    tags: tuple[arg_spec.Tag, ...] = ('primary', 'forward_only'),
) -> arg_spec.ArgSpec:
  """Make a ULLM MoE GMM v2 spec.

  With `num_global_groups` and `group_offset`, `group_sizes` covers all experts
  but only the `num_groups` local experts from `group_offset` are computed.
  """
  num_q_blocks = k // block_size
  if num_global_groups is None:
    num_global_groups = num_groups
  group_sizes = base.GroupSizes(
      jax.ShapeDtypeStruct((num_global_groups,), dtype=jnp.int32),
      tuple([m // num_global_groups] * num_global_groups),
  )
  extra_args = {}
  if group_offset is not None:
    extra_args['group_offset'] = np.array([group_offset], np.int32)
  args = dict(
      lhs=AsQArray(
          jax.ShapeDtypeStruct((m, k), jnp.bfloat16), jnp.float8_e4m3fn  # pyrefly: ignore[bad-argument-type]
      ),
      rhs=QArray(
          qvalue=jax.ShapeDtypeStruct((num_groups, k, n), weight_dtype),  # pyrefly: ignore[bad-argument-type]
          # Here the scale is 3-D, as produced by qwix.
          # `gmm_v2_perf_test` passes the kernel a 4-D scale with an explicit
          # jnp.expand_dims so its measurement does not include this expansion.
          scale=jax.ShapeDtypeStruct(  # pyrefly: ignore[bad-argument-type]
              (num_groups, num_q_blocks, n), scale_dtype
          ),
      ),
      group_sizes=group_sizes,
      zero_initialize=False,
      fuse_gateup_activation=fuse_act,
      preferred_element_type=jnp.bfloat16,
      **extra_args,
  )
  return arg_spec.ArgSpec(
      name=name,
      args=args,
      project=project,
      tags=tags,
  )


ARG_SPECS = (
    (
        _make_maxtext_spec(
            'deepseek-v3', 256, m=131072, n=1024, k=7168, tags=('primary',)
        ),
        _make_maxtext_spec(
            'deepseek-v3', 256, m=131072, n=7168, k=1024, tags=('primary',)
        ),
        _make_maxtext_spec(
            'deepseek-v3', 256, m=131072, n=512, k=7168, tags=('primary',)
        ),
        _make_maxtext_spec(
            'deepseek-v3', 256, m=131072, n=7168, k=512, tags=('primary',)
        ),
        _make_maxtext_spec(
            'deepseek-v3', 256, m=262144, n=512, k=7168, tags=('primary',)
        ),
        _make_maxtext_spec(
            'deepseek-v3', 256, m=262144, n=7168, k=256, tags=('primary',)
        ),
        _make_maxtext_spec(
            'deepseek-v3', 256, m=262144, n=7168, k=1024, tags=('primary',)
        ),
        _make_maxtext_spec(
            'deepseek-v3', 256, m=262144, n=1024, k=7168, tags=('primary',)
        ),
        _make_maxtext_spec(
            'deepseek-v3', 256, m=262144, n=2048, k=7168, tags=('primary',)
        ),
        _make_maxtext_spec('gpt-oss', 128, m=327680, n=2880, k=2880),
        _make_maxtext_spec('gpt-oss', 128, m=393216, n=768, k=2048),
        _make_maxtext_spec('gpt-oss', 128, m=393216, n=2048, k=768),
        _make_maxtext_spec('gpt-oss', 128, m=524288, n=1536, k=4096),
        _make_maxtext_spec('gpt-oss', 128, m=524288, n=4096, k=1536),
        _make_maxtext_spec('gpt-oss', 256, m=524288, n=2048, k=7168),
        _make_maxtext_spec('gpt-oss', 128, m=262144, n=1536, k=4096),
        _make_maxtext_spec('gpt-oss', 128, m=262144, n=4096, k=1536),
        _make_maxtext_spec('gpt-oss', 128, m=131072, n=2048, k=7168),
        _make_maxtext_spec('gpt-oss', 128, m=131072, n=768, k=2048),
        _make_maxtext_spec('gpt-oss', 128, m=131072, n=1536, k=4096),
        _make_maxtext_spec('gpt-oss', 128, m=131072, n=4096, k=1536),
        _make_maxtext_spec('gpt-oss', 256, m=131072, n=2048, k=7168),
        _make_maxtext_spec('gpt-oss', 256, m=65536, n=2048, k=7168),
        _make_maxtext_spec('gpt-oss', 256, m=131072, n=512, k=7168),
        _make_maxtext_spec('gpt-oss', 256, m=131072, n=7168, k=512),
        _make_maxtext_spec('gpt-oss', 256, m=262144, n=7168, k=512),
        _make_maxtext_spec('gpt-oss', 256, m=262144, n=512, k=7168),
        _make_maxtext_spec('gpt-oss', 256, m=262144, n=7168, k=256),
        _make_maxtext_spec('gpt-oss', 256, m=262144, n=7168, k=1024),
        _make_maxtext_spec('gpt-oss', 256, m=262144, n=1024, k=7168),
    )
    + tuple(_make_spec(name, *args) for name, args in SPEC_SHAPES.items())
    + (
        _make_maxtext_gmm_v2_spec(
            'gmm_v2_maxtext_262144x7168_256x7168x1024',
            num_groups=256,
            m=262144,
            n=1024,
            k=7168,
            block_size=256,
            quantized=True,
        ),
        # drhs (tgmm) of the spec above, with an fp8 gradient.
        arg_spec.ArgSpec(
            name='tgmm_v2_maxtext_262144x7168_256x7168x1024',
            args=dict(
                lhs=jax.ShapeDtypeStruct((262144, 7168), jnp.float8_e4m3fn),
                rhs=QArray(
                    qvalue=jax.ShapeDtypeStruct((262144, 1024), jnp.float8_e5m2),  # pyrefly: ignore[bad-argument-type]
                    scale=jax.ShapeDtypeStruct((1, 1024), jnp.float32),  # pyrefly: ignore[bad-argument-type]
                ),
                # Same distribution as `gmm_v2_perf_test`.
                group_sizes=base.GroupSizes(
                    jax.ShapeDtypeStruct((256,), dtype=jnp.int32),
                    _uniform_weight_group_sizes(262144, 256),
                ),
                ragged_dot_dimension_numbers=base.RAGGED_CONTRACTING_DOT_DIM_NUMS,
                preferred_element_type=jnp.bfloat16,
            ),
            project='maxtext',
            # `forward_only` stops the autotuning pipeline from deriving VJP
            # specs from this spec, which is already a backward op.
            tags=('primary', 'forward_only'),
            excluded_platforms=('gpu',),
        ),
        _make_ullm_gmm_v2_spec(
            'gmm_v2_ullm_fp8_prefill_gate_up',
            m=81920,
            k=4096,
            n=2 * 1024,
            fuse_act='silu',
            weight_dtype=jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
            block_size=4096,
            num_global_groups=512,
            group_offset=256,
            scale_dtype=jnp.float32,  # pyrefly: ignore[bad-argument-type]
        ),
        _make_ullm_gmm_v2_spec(
            'gmm_v2_ullm_fp8_prefill_down',
            m=81920,
            k=1024,
            n=4096,
            fuse_act=None,
            weight_dtype=jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
            block_size=1024,
            num_global_groups=512,
            group_offset=256,
            scale_dtype=jnp.float32,  # pyrefly: ignore[bad-argument-type]
        ),
        _make_ullm_gmm_v2_spec(
            'gmm_v2_ullm_fp8_decode_gate_up',
            m=1280,
            k=4096,
            n=2 * 1024,
            fuse_act='silu',
            weight_dtype=jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
            block_size=4096,
            num_global_groups=512,
            group_offset=256,
            scale_dtype=jnp.float32,  # pyrefly: ignore[bad-argument-type]
        ),
        _make_ullm_gmm_v2_spec(
            'gmm_v2_ullm_fp8_decode_down',
            m=1280,
            k=1024,
            n=4096,
            fuse_act=None,
            weight_dtype=jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
            block_size=1024,
            num_global_groups=512,
            group_offset=256,
            scale_dtype=jnp.float32,  # pyrefly: ignore[bad-argument-type]
        ),
        _make_ullm_gmm_v2_spec(
            'gmm_v2_ullm_fp4_prefill_gate_up',
            m=81920,
            k=4096,
            n=2 * 1024,
            fuse_act='silu',
            weight_dtype=jnp.float4_e2m1fn,  # pyrefly: ignore[bad-argument-type]
            block_size=64,
            num_global_groups=512,
            group_offset=256,
            scale_dtype=jnp.float32,  # pyrefly: ignore[bad-argument-type]
        ),
        _make_ullm_gmm_v2_spec(
            'gmm_v2_ullm_fp4_prefill_down',
            m=81920,
            k=1024,
            n=4096,
            fuse_act=None,
            weight_dtype=jnp.float4_e2m1fn,  # pyrefly: ignore[bad-argument-type]
            block_size=64,
            num_global_groups=512,
            group_offset=256,
            scale_dtype=jnp.float32,  # pyrefly: ignore[bad-argument-type]
        ),
        _make_ullm_gmm_v2_spec(
            'gmm_v2_ullm_fp4_decode_gate_up',
            m=1280,
            k=4096,
            n=2 * 1024,
            fuse_act='silu',
            weight_dtype=jnp.float4_e2m1fn,  # pyrefly: ignore[bad-argument-type]
            block_size=64,
            num_global_groups=512,
            group_offset=256,
            scale_dtype=jnp.float32,  # pyrefly: ignore[bad-argument-type]
        ),
        _make_ullm_gmm_v2_spec(
            'gmm_v2_ullm_fp4_decode_down',
            m=1280,
            k=1024,
            n=4096,
            fuse_act=None,
            weight_dtype=jnp.float4_e2m1fn,  # pyrefly: ignore[bad-argument-type]
            block_size=64,
            num_global_groups=512,
            group_offset=256,
            scale_dtype=jnp.float32,  # pyrefly: ignore[bad-argument-type]
        ),
        # Qwen 3.5 MoE GMM v2 benchmark shapes:
        _make_ullm_gmm_v2_spec(
            'qwen_3_5_decode_conc4_gate_up',
            num_groups=64,  # 512 / EP=8
            m=320,  # 32 tokens * topk 10
            k=4096,
            n=2 * 1024,
            fuse_act='silu',
            weight_dtype=jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
            block_size=4096,
            project='qwen3_5',
        ),
        _make_ullm_gmm_v2_spec(
            'qwen_3_5_decode_conc4_down',
            num_groups=64,  # 512 / EP=8
            m=320,
            k=1024,
            n=4096,
            fuse_act=None,
            weight_dtype=jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
            block_size=1024,
            project='qwen3_5',
        ),
        _make_ullm_gmm_v2_spec(
            'qwen_3_5_decode_conc8_gate_up',
            num_groups=64,  # 512 / EP=8
            m=640,  # 64 tokens * topk 10
            k=4096,
            n=2 * 1024,
            fuse_act='silu',
            weight_dtype=jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
            block_size=4096,
            project='qwen3_5',
        ),
        _make_ullm_gmm_v2_spec(
            'qwen_3_5_decode_conc8_down',
            num_groups=64,  # 512 / EP=8
            m=640,
            k=1024,
            n=4096,
            fuse_act=None,
            weight_dtype=jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
            block_size=1024,
            project='qwen3_5',
        ),
        _make_ullm_gmm_v2_spec(
            'qwen_3_5_decode_conc16_gate_up',
            num_groups=64,  # 512 / EP=8
            m=1280,  # 128 tokens * topk 10
            k=4096,
            n=2 * 1024,
            fuse_act='silu',
            weight_dtype=jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
            block_size=4096,
            project='qwen3_5',
        ),
        _make_ullm_gmm_v2_spec(
            'qwen_3_5_decode_conc16_down',
            num_groups=64,  # 512 / EP=8
            m=1280,
            k=1024,
            n=4096,
            fuse_act=None,
            weight_dtype=jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
            block_size=1024,
            project='qwen3_5',
        ),
        _make_ullm_gmm_v2_spec(
            'qwen_3_5_decode_conc32_gate_up',
            num_groups=64,  # 512 / EP=8
            m=2560,  # 256 tokens * topk 10 (conc 32, conc 256)
            k=4096,
            n=2 * 1024,
            fuse_act='silu',
            weight_dtype=jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
            block_size=4096,
            project='qwen3_5',
        ),
        _make_ullm_gmm_v2_spec(
            'qwen_3_5_decode_conc32_down',
            num_groups=64,  # 512 / EP=8
            m=2560,
            k=1024,
            n=4096,
            fuse_act=None,
            weight_dtype=jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
            block_size=1024,
            project='qwen3_5',
        ),
        _make_ullm_gmm_v2_spec(
            'qwen_3_5_decode_conc64_gate_up',
            num_groups=64,  # 512 / EP=8
            m=5120,  # 512 tokens * topk 10
            k=4096,
            n=2 * 1024,
            fuse_act='silu',
            weight_dtype=jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
            block_size=4096,
            project='qwen3_5',
        ),
        _make_ullm_gmm_v2_spec(
            'qwen_3_5_decode_conc64_down',
            num_groups=64,  # 512 / EP=8
            m=5120,
            k=1024,
            n=4096,
            fuse_act=None,
            weight_dtype=jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
            block_size=1024,
            project='qwen3_5',
        ),
        _make_ullm_gmm_v2_spec(
            'qwen_3_5_decode_conc128_gate_up',
            num_groups=64,  # 512 / EP=8
            m=10240,  # 1024 tokens * topk 10
            k=4096,
            n=2 * 1024,
            fuse_act='silu',
            weight_dtype=jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
            block_size=4096,
            project='qwen3_5',
        ),
        _make_ullm_gmm_v2_spec(
            'qwen_3_5_decode_conc128_down',
            num_groups=64,  # 512 / EP=8
            m=10240,
            k=1024,
            n=4096,
            fuse_act=None,
            weight_dtype=jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
            block_size=1024,
            project='qwen3_5',
        ),
        _make_ullm_gmm_v2_spec(
            'qwen_3_5_prefill_gate_up',  # 8192 tokens * topk 10 (conc 4, 16, 32, 64, 128, 256)
            num_groups=64,  # 512 / EP=8
            m=81920,
            k=4096,
            n=2 * 1024,
            fuse_act='silu',
            weight_dtype=jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
            block_size=4096,
            project='qwen3_5',
        ),
        _make_ullm_gmm_v2_spec(
            'qwen_3_5_prefill_down',
            num_groups=64,  # 512 / EP=8
            m=81920,
            k=1024,
            n=4096,
            fuse_act=None,
            weight_dtype=jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
            block_size=1024,
            project='qwen3_5',
        ),
        _make_ullm_gmm_v2_spec(
            'qwen_3_5_prefill_conc8_gate_up',
            num_groups=64,  # 512 / EP=8
            m=163840,  # 16384 tokens * topk 10 (conc 8)
            k=4096,
            n=2 * 1024,
            fuse_act='silu',
            weight_dtype=jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
            block_size=4096,
            project='qwen3_5',
        ),
        _make_ullm_gmm_v2_spec(
            'qwen_3_5_prefill_conc8_down',
            num_groups=64,  # 512 / EP=8
            m=163840,
            k=1024,
            n=4096,
            fuse_act=None,
            weight_dtype=jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
            block_size=1024,
            project='qwen3_5',
        ),
        # Qwen 3.8 MoE 512 experts EP=32:
        # Decode (m=1536 tokens across 16 local experts)
        _make_ullm_gmm_v2_spec(
            'qwen_3_8_decode_gate_up',
            num_groups=16,
            m=1536,
            k=8192,
            n=4096,  # N=Ngate+Nup=2048+2048=4096
            fuse_act='silu',
            weight_dtype=jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
            block_size=8192,
            project='qwen3_8',
        ),
        _make_ullm_gmm_v2_spec(
            'qwen_3_8_decode_down',
            num_groups=16,
            m=1536,
            k=2048,
            n=8192,
            fuse_act=None,
            weight_dtype=jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
            block_size=2048,
            project='qwen3_8',
        ),
        # Prefill (m=16384 tokens across 16 local experts)
        _make_ullm_gmm_v2_spec(
            'qwen_3_8_prefill_gate_up',
            num_groups=16,
            m=16384,
            k=8192,
            n=4096,  # N=Ngate+Nup=2048+2048=4096
            fuse_act='silu',
            weight_dtype=jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
            block_size=8192,
            project='qwen3_8',
        ),
        _make_ullm_gmm_v2_spec(
            'qwen_3_8_prefill_down',
            num_groups=16,
            m=16384,
            k=2048,
            n=8192,
            fuse_act=None,
            weight_dtype=jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
            block_size=2048,
            project='qwen3_8',
        ),
    )
    # Qwen 3.8 NVFP4 (512 experts, top-10, block_size=256, f32 scales) across
    # EP8 (64 local experts), EP16 (32 local experts), and EP32 (16 local
    # experts).
    + tuple(
        _make_ullm_gmm_v2_spec(
            f'qwen_3_8_fp4_ep{ep}_m{m}_{proj}',
            num_groups=512 // ep,
            m=m,
            k=k,
            n=n,
            fuse_act=fuse_act,
            weight_dtype=jnp.float4_e2m1fn,  # pyrefly: ignore[bad-argument-type]
            block_size=256,
            scale_dtype=jnp.float32,  # pyrefly: ignore[bad-argument-type]
            project='qwen3_8',
            tags=('primary', 'forward_only'),
        )
        for ep, m in (
            (8, 640),
            (8, 1280),
            (8, 1920),
            (8, 20480),
            (8, 48640),
            (8, 71680),
            (8, 81920),
            (16, 1280),
            (16, 5120),
            (16, 81920),
            (32, 160),
            (32, 640),
            (32, 81920),
        )
        for proj, k, n, fuse_act in (
            ('gate_up', 8192, 4096, 'silu'),
            ('down', 2048, 8192, None),
        )
    )
    # FP8-weight prefill shapes, with equal and random group sizes. With the
    # default tiling, these reach 4 buckets on chips with large VMEM, where the
    # unrolled kernel can exceed instruction memory.
    + tuple(
        _make_fp8_gmm_v2_spec(
            f'{model}_{proj}_m{m}_{"w8a8" if quantize_lhs else "w8a16"}'
            f'_{"equal" if equal_groups else "random"}',
            num_groups=num_groups,
            m=m,
            k=k,
            n=n,
            quantize_lhs=quantize_lhs,
            equal_groups=equal_groups,
            block_size=block_size,
            fuse_act=fuse_act,
            project=project,
        )
        for model, proj, num_groups, m, k, n, block_size, fuse_act, project in (
            # DeepSeek-V3: 256 experts, top-8, 65,536 tokens.
            (
                'dsv3',
                'gate_up',
                256,
                524288,
                7168,
                2 * 2048,
                256,
                'silu',
                'deepseek3',
            ),
            ('dsv3', 'down', 256, 524288, 2048, 7168, 256, None, 'deepseek3'),
            # DeepSeek-V4: 24 local experts (384 / EP=16), top-6, 16,384
            # tokens per device.
            (
                'dsv4',
                'gate_up',
                24,
                98304,
                7168,
                2 * 3072,
                512,
                'silu',
                'deepseek4',
            ),
            ('dsv4', 'down', 24, 98304, 3072, 7168, 512, None, 'deepseek4'),
            # Qwen3.8: 16 experts per TensorCore, prefill (16 x 8,192 tokens).
            (
                'qwen3_8',
                'gate_up',
                16,
                40960,
                8192,
                2 * 2048,
                256,
                'silu',
                'qwen3_8',
            ),
            (
                'qwen3_8',
                'gate_up',
                16,
                131072,
                8192,
                2 * 2048,
                256,
                'silu',
                'qwen3_8',
            ),
            ('qwen3_8', 'down', 16, 131072, 2048, 8192, 256, None, 'qwen3_8'),
        )
        for quantize_lhs in (False, True)
        for equal_groups in (True, False)
    )
)
