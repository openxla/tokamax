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
"""Shared test and XProf benchmarking utilities for Pallas TPU sorting kernels.

Provides deterministic input generators (including signed-zero `-0.0` / `+0.0`
duplicate mixes, block duplicates, periodic strides, and IEEE-754/`int32`
boundary values), on-device multi-billion-element verification, VMEM-staged HLO
assertions, and hardware XProf timing helpers used across sorting test suites.
"""

from collections.abc import Callable, Sequence
import datetime
import functools
import re
from typing import Any

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src import benchmarking as tokamax_benchmarking
from tokamax._src.ops.experimental.sorting import vmem_utils

SIZES_UP_TO_8K = (128, 256, 512, 1024, 2048, 4096, 8192)

SIZES_UP_TO_1M = (
    128,
    256,
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    65536,
    262144,
    1048576,
)

SIZES_UP_TO_64M = (
    128,
    256,
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    65536,
    262144,
    1048576,
    4194304,
    8388608,
    16777216,
    33554432,
    67108864,
)

ADVERSARIAL_PATTERNS = (
    "sorted",
    "reverse_sorted",
    "all_equal",
    "few_distinct",
    "block_duplicates",
    "periodic_8192",
    "extremes",
)


def is_tpu() -> bool:
  """Returns True when the default JAX backend is TPU."""
  return jax.default_backend() == "tpu"


def size_test_cases(sizes: Sequence[int]) -> Sequence[tuple[str, int]]:
  """Builds `parameterized.named_parameters` tuples `(name, base_size)`."""
  return [(f"n_{s}", s) for s in sizes]


def make_random_input(
    shape: tuple[int, ...],
    dtype: jax.typing.DTypeLike = jnp.float32,
    seed: int = 42,
) -> jax.Array:
  """Generates a deterministic random floating or signed-integer array."""
  key = jax.random.PRNGKey(seed)
  if jnp.issubdtype(dtype, jnp.floating):
    return jax.random.normal(key, shape, dtype=dtype)
  return jax.random.randint(
      key, shape, minval=-10000, maxval=10000, dtype=dtype
  )


def make_duplicate_input(
    shape: tuple[int, ...],
    dtype: jax.typing.DTypeLike = jnp.float32,
    seed: int = 12345,
) -> jax.Array:
  """Mixes ~60% random keys with duplicates (incl. `-0.0`/`+0.0` or ints)."""
  key = jax.random.PRNGKey(seed)
  k_rand, k_dup, k_mix = jax.random.split(key, 3)
  if jnp.issubdtype(dtype, jnp.floating):
    rand_vals = jax.random.normal(k_rand, shape, dtype=dtype)
    palette = jnp.asarray(
        np.array(
            [-2.5, -1.0, -0.0, 0.0, -0.0, 0.0, 1.0, 3.5], dtype=np.float32
        ),
        dtype=dtype,
    )
  else:
    rand_vals = jax.random.randint(
        k_rand, shape, minval=-10000, maxval=10000, dtype=dtype
    )
    palette = jnp.asarray(
        np.array([-10, -3, 0, 0, 3, 7], dtype=np.int32), dtype=dtype
    )
  dup_idx = jax.random.randint(k_dup, shape, minval=0, maxval=palette.shape[0])
  dup_vals = palette[dup_idx]
  use_random = jax.random.randint(k_mix, shape, minval=0, maxval=100) < 60
  return jnp.where(use_random, rand_vals, dup_vals)


def make_adversarial_input(
    n: int,
    pattern: str,
    dtype: jax.typing.DTypeLike = jnp.float32,
    seed: int = 101,
) -> jax.Array:
  """Generates adversarial 1D input distributions for sorting verification.

  Args:
    n: Number of elements in the 1D array.
    pattern: Distribution name in `ADVERSARIAL_PATTERNS`.
    dtype: Floating (e.g., `float32`, `bfloat16`) or signed integer dtype.
    seed: Deterministic PRNG seed.

  Returns:
    1D `jax.Array` on device.
  """
  j_dtype = jnp.dtype(dtype)
  is_float = jnp.issubdtype(j_dtype, jnp.floating)
  key = jax.random.PRNGKey(seed)

  if pattern == "sorted":
    base = make_random_input((n,), dtype=j_dtype, seed=seed)
    return jax.lax.sort(base, dimension=-1, is_stable=False)
  if pattern == "reverse_sorted":
    base = make_random_input((n,), dtype=j_dtype, seed=seed)
    return jax.lax.sort(base, dimension=-1, is_stable=False)[::-1]
  if pattern == "all_equal":
    val = jnp.float32(-3.25) if is_float else jnp.int32(42)
    return jnp.full((n,), val, dtype=j_dtype)
  if pattern == "few_distinct":
    if is_float:
      palette = jnp.asarray(
          np.array([-4.0, -0.0, 0.0, 4.0], dtype=np.float32), dtype=j_dtype
      )
    else:
      palette = jnp.asarray(
          np.array([-7, 0, 1, 7], dtype=np.int32), dtype=j_dtype
      )
    idx = jax.random.randint(key, (n,), minval=0, maxval=4)
    return palette[idx]
  if pattern == "block_duplicates":
    half = n // 2
    z = jnp.zeros((half,), dtype=j_dtype)
    o = jnp.ones((n - half,), dtype=j_dtype)
    return jnp.concatenate([z, o], axis=0)
  if pattern == "periodic_8192":
    idx = jnp.arange(n, dtype=jnp.int32)
    in_spike = (idx % jnp.int32(8192)) < jnp.int32(128)
    if is_float:
      bg = jax.random.uniform(
          key, (n,), dtype=j_dtype, minval=10.0, maxval=99.0
      )
      return jnp.where(in_spike, jnp.asarray(0.0, dtype=j_dtype), bg)
    bg = jax.random.randint(key, (n,), minval=10, maxval=9999, dtype=j_dtype)
    return jnp.where(in_spike, jnp.asarray(0, dtype=j_dtype), bg)
  if pattern == "extremes":
    if is_float:
      neg_nan = jax.lax.bitcast_convert_type(
          jnp.uint32(0xFFC00000), jnp.float32
      )
      neg_zero = jax.lax.bitcast_convert_type(
          jnp.uint32(0x80000000), jnp.float32
      )
      palette = jnp.stack([
          jnp.float32(-jnp.inf),
          jnp.float32(-1e30),
          jnp.float32(-1.0),
          neg_zero,
          jnp.float32(0.0),
          jnp.float32(1.0),
          jnp.float32(1e30),
          jnp.float32(jnp.inf),
          jnp.float32(jnp.nan),
          neg_nan,
      ]).astype(j_dtype)
    else:
      iinfo = jnp.iinfo(j_dtype)
      palette = jnp.asarray(
          np.array(
              [iinfo.min, iinfo.min + 1, -1, 0, 1, iinfo.max - 1, iinfo.max],
              dtype=np.dtype(j_dtype),
          ),
          dtype=j_dtype,
      )
    idx = jax.random.randint(key, (n,), minval=0, maxval=palette.shape[0])
    return palette[idx]
  raise ValueError(f"Unknown adversarial pattern: {pattern}")


def make_special_float_input(
    shape: int | Sequence[int],
    dtype: jax.typing.DTypeLike = jnp.float32,
    seed: int = 313,
) -> jax.Array:
  """Generates floats mixing subnormals, `±0.0`, `±inf`, and exotic NaNs."""
  shape_tuple = (shape,) if isinstance(shape, int) else tuple(shape)
  j_dtype = jnp.dtype(dtype)
  if j_dtype == jnp.float32:
    raw_palette = np.array(
        [
            0xFF800000,  # -inf
            0xBF800000,  # -1.0
            0x80800000,  # -min_normal
            0x807FFFFF,  # -max_subnormal
            0x80400000,  # -subnormal (mid)
            0x80000001,  # -min_subnormal
            0x00000000,  # +0.0 (intentionally before -0.0)
            0x80000000,  # -0.0
            0x00000001,  # +min_subnormal
            0x00400000,  # +subnormal (mid)
            0x007FFFFF,  # +max_subnormal
            0x00800000,  # +min_normal
            0x3F800000,  # +1.0
            0x7F800000,  # +inf
            0x7FFFFFFF,  # quiet NaN colliding with PAD_I32
            0x7F800001,  # +sNaN (signaling NaN)
            0xFF800001,  # -sNaN (negative signaling NaN)
            0xFFC00000,  # -qNaN (canonical)
            0x7FC00001,  # +qNaN (custom payload)
            0xFFC01234,  # -qNaN (custom payload)
            0x7FC00000,  # +qNaN (canonical)
        ],
        dtype=np.uint32,
    )
    palette = jax.lax.bitcast_convert_type(jnp.asarray(raw_palette), j_dtype)
  elif j_dtype == jnp.bfloat16:
    raw_palette = np.array(
        [
            0xFF80,  # -inf
            0xBF80,  # -1.0
            0x8080,  # -min_normal
            0x807F,  # -max_subnormal
            0x8040,  # -subnormal
            0x8001,  # -min_subnormal
            0x0000,  # +0.0
            0x8000,  # -0.0
            0x0001,  # +min_subnormal
            0x0040,  # +subnormal
            0x007F,  # +max_subnormal
            0x0080,  # +min_normal
            0x3F80,  # +1.0
            0x7F80,  # +inf
            0x7FFF,  # quiet NaN all-1s payload
            0x7F81,  # +sNaN (signaling NaN)
            0xFF81,  # -sNaN (negative signaling NaN)
            0xFFC0,  # -qNaN
            0x7FC1,  # +qNaN custom payload
            0xFFC5,  # -qNaN custom payload
            0x7FC0,  # +qNaN canonical
        ],
        dtype=np.uint16,
    )
    palette = jnp.asarray(raw_palette)
    idx = jax.random.randint(
        jax.random.PRNGKey(seed), shape_tuple, minval=0, maxval=palette.shape[0]
    )
    return vmem_utils.u16_to_bf16_bits(palette[idx])
  else:
    raise ValueError(f"Unsupported float dtype: {j_dtype}")
  idx = jax.random.randint(
      jax.random.PRNGKey(seed), shape_tuple, minval=0, maxval=palette.shape[0]
  )
  return palette[idx]


def _raw_bits_and_sortable_u32_np(
    x: jax.Array | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
  """Returns raw integer bits and independent unsigned sortable keys on host."""
  j_dtype = jnp.dtype(x.dtype)
  # Read raw bits via host `np.asarray(...).view(...)` rather than device
  # `bitcast_convert_type`, which lets XLA flush `bfloat16` subnormals.
  if j_dtype == jnp.float32:
    raw = np.asarray(x).view(np.uint32)
    u32 = raw
  elif j_dtype == jnp.bfloat16:
    raw = np.asarray(x).view(np.uint16)
    u32 = raw.astype(np.uint32) << np.uint32(16)
  elif j_dtype == jnp.int32:
    raw = np.asarray(x, dtype=np.int32)
    keys = raw.view(np.uint32) ^ np.uint32(0x80000000)
    return raw, keys
  else:
    raise ValueError(f"Unsupported dtype for numpy_exact_sort: {j_dtype}")

  abs_u = u32 & np.uint32(0x7FFFFFFF)
  canon = np.where(abs_u > np.uint32(0x7F800000), np.uint32(0x7FC00000), u32)
  canon = np.where(canon == np.uint32(0x80000000), np.uint32(0), canon)
  is_neg = (canon & np.uint32(0x80000000)) != np.uint32(0)
  keys = np.where(is_neg, ~canon, canon ^ np.uint32(0x80000000))
  return raw, keys


def numpy_exact_argsort(
    x: jax.Array | np.ndarray,
    *,
    dimension: int = -1,
) -> np.ndarray:
  """Pure host-side integer stable argsort immune to DAZ and sNaN quieting."""
  _, keys = _raw_bits_and_sortable_u32_np(x)
  return np.argsort(keys, axis=dimension, kind="stable")


def numpy_exact_sort(
    x: jax.Array | np.ndarray,
    *,
    dimension: int = -1,
) -> jax.Array:
  """Pure host-side integer stable sort independent of `exact_fallback_sort`."""
  raw, keys = _raw_bits_and_sortable_u32_np(x)
  order = np.argsort(keys, axis=dimension, kind="stable")
  sorted_raw = np.take_along_axis(raw, order, axis=dimension)
  j_dtype = jnp.dtype(x.dtype)
  if j_dtype in (jnp.float32, jnp.bfloat16):
    return jnp.asarray(sorted_raw.view(j_dtype))
  return jnp.asarray(sorted_raw, dtype=j_dtype)


def reference_exact_sort(
    x: jax.Array,
    *,
    dimension: int = -1,
    is_stable: bool = False,
) -> jax.Array:
  """IEEE-754 exact reference sort (immune to TPU float-compare DAZ)."""
  return vmem_utils.exact_fallback_sort(
      x, dimension=dimension, is_stable=is_stable
  )


def assert_sorted_matches_xla(
    actual: jax.Array,
    expected: jax.Array,
    *,
    is_stable: bool,
) -> None:
  """Asserts `actual` matches `expected` (exact bit order if stable float)."""
  if actual.shape != expected.shape:
    raise AssertionError(
        f"Shape mismatch: actual {actual.shape} != expected {expected.shape}"
    )
  if actual.dtype != expected.dtype:
    raise AssertionError(
        f"Dtype mismatch: actual {actual.dtype} != expected {expected.dtype}"
    )
  act_np = np.asarray(actual)
  exp_np = np.asarray(expected)
  if is_stable and jnp.issubdtype(actual.dtype, jnp.floating):
    uint_map = {2: np.uint16, 4: np.uint32, 8: np.uint64}
    uint_dtype = uint_map[act_np.dtype.itemsize]
    np.testing.assert_array_equal(
        act_np.view(uint_dtype), exp_np.view(uint_dtype)
    )
  else:
    np.testing.assert_array_equal(act_np, exp_np)


def assert_unstable_vjp_matches(
    x: jax.Array,
    dx_ours: jax.Array,
    dx_ref: jax.Array,
) -> None:
  """Asserts unstable VJP gradients match within every equal-key group.

  DAZ-free and NaN-safe for `float32`, `bfloat16`, and integer dtypes.

  Args:
    x: Forward input array used to group equal keys.
    dx_ours: Candidate VJP gradient matching `x`.
    dx_ref: Reference VJP gradient matching `x`.
  """
  if dx_ours.shape != dx_ref.shape or dx_ours.dtype != dx_ref.dtype:
    raise AssertionError(
        f"Gradient shape/dtype mismatch: actual {dx_ours.shape}/{dx_ours.dtype}"
        f" != expected {dx_ref.shape}/{dx_ref.dtype}"
    )
  if x.size == 0:
    return
  j_dtype = jnp.dtype(x.dtype)
  if j_dtype == jnp.bfloat16:
    keys = vmem_utils.to_signed_sortable_i32(
        vmem_utils.bf16_to_f32_bits(x),
        jnp.float32,
        canonicalize_neg_zero=True,
        is_pad=False,
    )
    dx_o_k = vmem_utils.to_signed_sortable_i32(
        vmem_utils.bf16_to_f32_bits(dx_ours), jnp.float32, is_pad=False
    )
    dx_r_k = vmem_utils.to_signed_sortable_i32(
        vmem_utils.bf16_to_f32_bits(dx_ref), jnp.float32, is_pad=False
    )
  elif j_dtype == jnp.float32:
    keys = vmem_utils.to_signed_sortable_i32(
        x, jnp.float32, canonicalize_neg_zero=True, is_pad=False
    )
    dx_o_k = vmem_utils.to_signed_sortable_i32(
        dx_ours, jnp.float32, is_pad=False
    )
    dx_r_k = vmem_utils.to_signed_sortable_i32(
        dx_ref, jnp.float32, is_pad=False
    )
  else:
    keys, dx_o_k, dx_r_k = x, dx_ours, dx_ref
  _, g_ours = jax.lax.sort([keys, dx_o_k], dimension=-1, num_keys=2)
  _, g_ref = jax.lax.sort([keys, dx_r_k], dimension=-1, num_keys=2)
  mismatches = int(jnp.sum((g_ours != g_ref).astype(jnp.uint32)))
  if mismatches != 0:
    raise AssertionError(
        f"Unstable VJP per-key-group mismatch: {mismatches} mismatches."
    )


# Matches every XProf device op except the HBM<->VMEM staging wrappers so
# VMEM-to-VMEM timings capture all in-VMEM work (e.g., XLA `iota` + `sort`,
# Pallas VMEM pad/unpad, kernels, and `cond`) while excluding HBM DMAs.
VMEM_EXCLUDE_STAGING_REGEX = (
    r"^(?!(?:ROOT\s+)?%?vmem_stage_(?:in|out)\b)"
    r"(?!.*/vmem_stage_(?:in|out)(?:\b|$))"
)
VMEM_STAGING_ONLY_REGEX = (
    r"(?:^(?:ROOT\s+)?%?vmem_stage_(?:in|out)\b|/vmem_stage_(?:in|out)(?:\b|$))"
)


def _validate_vmem_stage_array(x: jax.Array, fn_name: str) -> None:
  """Validates TPU backend and Mosaic tile alignment for VMEM staging."""
  if not is_tpu():
    raise RuntimeError(f"{fn_name} requires a TPU backend.")
  if (
      x.ndim == 1
      and x.shape[0] > 0
      and x.shape[0] % vmem_utils.VREG_LANES == 0
  ):
    return
  if (
      x.ndim == 2
      and x.shape[0] > 0
      and x.shape[0] % vmem_utils.VREG_SUBLANES == 0
      and x.shape[1] == vmem_utils.VREG_LANES
  ):
    return
  raise ValueError(
      f"{fn_name} expects 1D (N % 128 == 0) or 2D (8*K, 128) TPU array, got"
      f" shape {x.shape}."
  )


def _sync_copy_kernel(in_ref: Any, out_ref: Any) -> None:
  """Copies `in_ref` to `out_ref` via synchronous TPU DMA."""
  pltpu.sync_copy(in_ref, out_ref)


def _sync_copy_first_kernel(
    in_ref: Any, unused_aux_ref: Any, out_ref: Any
) -> None:
  """Copies `in_ref` to `out_ref` while keeping `unused_aux_ref` in VMEM."""
  del unused_aux_ref
  pltpu.sync_copy(in_ref, out_ref)


def stage_to_vmem(x: jax.Array) -> jax.Array:
  """Copies HBM TPU array `x` into a VMEM-resident buffer."""
  _validate_vmem_stage_array(x, "stage_to_vmem")
  x_hbm = pltpu.with_memory_space_constraint(x, pltpu.HBM)
  return pl.pallas_call(
      _sync_copy_kernel,
      out_shape=pltpu.VMEM(x.shape, x.dtype),
      in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
      out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
      name="vmem_stage_in",
  )(x_hbm)


def stage_from_vmem(x: jax.Array) -> jax.Array:
  """Copies VMEM-resident TPU array `x` back to HBM."""
  _validate_vmem_stage_array(x, "stage_from_vmem")
  x_vmem = pltpu.with_memory_space_constraint(x, pltpu.VMEM)
  return pl.pallas_call(
      _sync_copy_kernel,
      out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
      in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
      out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
      name="vmem_stage_out",
  )(x_vmem)


def stage_from_vmem_drop_aux(y: jax.Array, aux: jax.Array) -> jax.Array:
  """Copies VMEM `y` to HBM while keeping unused `aux` in VMEM."""
  _validate_vmem_stage_array(y, "stage_from_vmem_drop_aux")
  _validate_vmem_stage_array(aux, "stage_from_vmem_drop_aux")
  y_vmem = pltpu.with_memory_space_constraint(y, pltpu.VMEM)
  aux_vmem = pltpu.with_memory_space_constraint(aux, pltpu.VMEM)
  return pl.pallas_call(
      _sync_copy_first_kernel,
      out_shape=jax.ShapeDtypeStruct(y.shape, y.dtype),
      in_specs=[
          pl.BlockSpec(memory_space=pltpu.VMEM),
          pl.BlockSpec(memory_space=pltpu.VMEM),
      ],
      out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
      name="vmem_stage_out",
  )(y_vmem, aux_vmem)


def _assert_vmem_staged_hlo(compiled_fn: Any, fn_name: str) -> None:
  """Asserts compiled ENTRY HLO executes `fn_name` strictly in VMEM."""
  hlo = compiled_fn.as_text() or ""
  entry_idx = hlo.find("ENTRY ")
  if entry_idx == -1:
    raise AssertionError(f"[{fn_name}] Missing ENTRY block in compiled HLO.")
  entry_hlo = hlo[entry_idx:]
  stage_in_match = re.search(
      r"%vmem_stage_in\S*\s*=\s*[^\n]*\{[^}]*(S\([1-9]\d*\))", entry_hlo
  )
  if stage_in_match is None:
    raise AssertionError(
        f"[{fn_name}] vmem_stage_in did not produce an on-chip VMEM buffer:\n"
        f"{entry_hlo}"
    )
  vmem_space = stage_in_match.group(1)
  if "copy-start(" in entry_hlo:
    raise AssertionError(
        f"[{fn_name}] Unexpected HBM copy-start in VMEM-staged ENTRY HLO:\n"
        f"{entry_hlo}"
    )

  def _assert_all_layouts_in_vmem(op_line: str, op_token: str) -> None:
    eq_pos = op_line.find("=")
    op_pos = op_line.find(op_token, eq_pos + 1)
    lhs_type = op_line[eq_pos + 1 : op_pos]
    layouts = re.findall(r"\{[^}]*\}", lhs_type)
    if not layouts or any(vmem_space not in lay for lay in layouts):
      raise AssertionError(
          f"[{fn_name}] Output of {op_token} spilled out of VMEM:\n"
          f"{op_line}\nFull ENTRY:\n{entry_hlo}"
      )

  if fn_name == "jax_lax_sort_vmem":
    sort_match = re.search(r"[^\n]*=\s*[^\n]*\bsort\([^\n]*", entry_hlo)
    if sort_match is None:
      raise AssertionError(
          f"[{fn_name}] Missing XLA sort in ENTRY HLO:\n{entry_hlo}"
      )
    sort_line = sort_match.group(0)
    _assert_all_layouts_in_vmem(sort_line, "sort(")
    if "%vmem_stage_in" not in sort_line:
      raise AssertionError(
          f"[{fn_name}] XLA sort does not consume %vmem_stage_in directly:\n"
          f"{entry_hlo}"
      )
  else:
    found_kernel = False
    for line in entry_hlo.splitlines():
      if "custom-call(" not in line:
        continue
      if re.search(r"^\s*(?:ROOT\s+)?%vmem_stage_(?:in|out)\b", line):
        continue
      found_kernel = True
      _assert_all_layouts_in_vmem(line, "custom-call(")
    if not found_kernel:
      raise AssertionError(
          f"[{fn_name}] Missing Pallas custom-call in ENTRY HLO:\n{entry_hlo}"
      )


def measure_xprof_median_us(
    compiled_fn: Callable[[jax.Array], jax.Array],
    x: jax.Array,
    event_filter_regex: str | None = None,
    iterations: int = 1,
) -> float:
  """Returns the median XProf device duration (in us) across `iterations`.

  Amortizes profiler overhead on smaller arrays by repeating each session
  `50` / `20` / `3` / `1` times for `<= 16K` / `<= 64K` / `<= 1M` / `> 1M`.

  Args:
    compiled_fn: Lowered and AOT-compiled single-argument JAX callable.
    x: Device array passed to `compiled_fn`.
    event_filter_regex: Optional regex filtering XProf device events, or `None`
      to sum total device op time across the profiled step.
    iterations: Number of profiling sessions over which to take the median.
  """
  jax.block_until_ready(compiled_fn(x))
  if x.size <= 16384:
    inner_reps = 50
  elif x.size <= 65536:
    inner_reps = 20
  else:
    inner_reps = 3 if x.size <= vmem_utils.VMEM_MAX_ELEMS else 1
  durations_us = []
  for _ in range(iterations):
    with tokamax_benchmarking.XprofProfileSession(
        event_filter_regex=event_filter_regex,
        use_jax_profiler=True,
    ) as session:
      for _ in range(inner_reps):
        jax.block_until_ready(compiled_fn(x))
    durations_us.append(
        float(session.total_op_time / datetime.timedelta(microseconds=1))
        / inner_reps
    )
  return float(np.median(durations_us))


def measure_xprof_once_with_output(
    compiled_fn: Callable[[jax.Array], jax.Array],
    x: jax.Array,
    event_filter_regex: str | None = None,
) -> tuple[jax.Array, float]:
  """Warms up, then profiles one run and returns `(output, duration_us)`."""
  jax.block_until_ready(compiled_fn(x))
  with tokamax_benchmarking.XprofProfileSession(
      event_filter_regex=event_filter_regex,
      use_jax_profiler=True,
  ) as session:
    out = compiled_fn(x)
    jax.block_until_ready(out)
  duration_us = float(
      session.total_op_time / datetime.timedelta(microseconds=1)
  )
  return out, duration_us


def print_benchmark_line(
    fn_name: str,
    base_size: int,
    sampled_n: int,
    dtype: jax.typing.DTypeLike,
    is_stable: bool,
    duration_us: float,
    *,
    memory_space: str = "HBM",
) -> None:
  """Prints a standardized, machine-parsable benchmark line to stdout."""
  print(
      f"[{fn_name}] size={base_size:10d} (actual_n={sampled_n:10d}) |"
      f" dtype={jnp.dtype(dtype).name:7s} | stable={str(is_stable):5s} |"
      f" mem={memory_space:4s} | {duration_us:9.3f} us",
      flush=True,
  )


def verify_and_benchmark_vmem_sort(
    sort_fn: Callable[..., jax.Array],
    base_size: int,
    *,
    dimension: int = -1,
    dtype: jax.typing.DTypeLike = jnp.float32,
    is_stable: bool = False,
    iterations: int = 1,
    seed: int = 42,
    benchmark_baseline: bool = False,
    **kwargs: Any,
) -> float:
  """Verifies and benchmarks `sort_fn` strictly VMEM-to-VMEM vs. VMEM XLA.

  Stages inputs into TPU VMEM via `stage_to_vmem`, executes `sort_fn` directly
  on the VMEM-resident tensor, stages outputs back via `stage_from_vmem`,
  asserts via compiled HLO that no HBM roundtrip occurs inside the sort region,
  and measures XProf device time excluding only the two staging DMAs. When
  `benchmark_baseline=True`, benchmarks `jax.lax.sort` through the same VMEM
  staging harness (keeping stable sort's auxiliary `iota` output in VMEM so XLA
  pays zero HBM spill).

  Args:
    sort_fn: VMEM sorting callable under test.
    base_size: 1D input length (must be a positive multiple of 128).
    dimension: Axis along which to sort.
    dtype: Input array element dtype.
    is_stable: Whether to benchmark and verify stable sorting.
    iterations: Number of XProf profiling sessions for median timing.
    seed: Deterministic RNG seed for input generation.
    benchmark_baseline: If True, also benchmarks VMEM-staged `jax.lax.sort`.
    **kwargs: Extra keyword arguments forwarded to `sort_fn`.

  Returns:
    Median VMEM-to-VMEM XProf device duration in microseconds.
  """
  n = base_size
  x = (
      make_duplicate_input((n,), dtype=dtype, seed=seed + base_size)
      if is_stable
      else make_random_input((n,), dtype=dtype, seed=seed + base_size)
  )
  jitted_fn = jax.jit(
      lambda arr: stage_from_vmem(
          sort_fn(
              stage_to_vmem(arr),
              dimension=dimension,
              is_stable=is_stable,
              **kwargs,
          )
      )
  )
  fn_name = getattr(sort_fn, "__name__", "sort_fn")
  compiled = jitted_fn.lower(x).compile()
  _assert_vmem_staged_hlo(compiled, fn_name)
  actual = compiled(x)
  # `make_random_input` / `make_duplicate_input` emit no subnormals or exotic
  # NaNs, so `jax.lax.sort` is an exact reference here.
  expected = jax.lax.sort(x, dimension=dimension, is_stable=is_stable)
  if n > 65536:
    mismatches = int(
        count_mismatches_on_device(actual, expected, check_bits=is_stable)
    )
    if mismatches != 0:
      raise AssertionError(f"[{fn_name}] Found {mismatches} mismatches.")
  else:
    assert_sorted_matches_xla(actual, expected, is_stable=is_stable)

  duration_us = measure_xprof_median_us(
      compiled,
      x,
      event_filter_regex=VMEM_EXCLUDE_STAGING_REGEX,
      iterations=iterations,
  )
  print_benchmark_line(
      fn_name, base_size, n, dtype, is_stable, duration_us, memory_space="VMEM"
  )

  if benchmark_baseline:
    if is_stable:

      def _xla_vmem_impl(arr: jax.Array) -> jax.Array:
        x_vmem = stage_to_vmem(arr)
        # Explicit `[x, iota]` tie-breaking with `is_stable=False` matches
        # stable 1-key sort on normal floats + `±0.0` while keeping `iota` in
        # VMEM via `stage_from_vmem_drop_aux`.
        iota = jax.lax.broadcasted_iota(jnp.int32, x_vmem.shape, 0)
        sorted_x, sorted_iota = jax.lax.sort(
            [x_vmem, iota],
            dimension=dimension,
            is_stable=False,
            num_keys=2,
        )
        return stage_from_vmem_drop_aux(sorted_x, sorted_iota)

    else:

      def _xla_vmem_impl(arr: jax.Array) -> jax.Array:
        return stage_from_vmem(
            jax.lax.sort(
                stage_to_vmem(arr),
                dimension=dimension,
                is_stable=False,
            )
        )

    compiled_xla = jax.jit(_xla_vmem_impl).lower(x).compile()
    _assert_vmem_staged_hlo(compiled_xla, "jax_lax_sort_vmem")
    xla_vmem_out = compiled_xla(x)
    if n > 65536:
      xla_mismatches = int(
          count_mismatches_on_device(
              xla_vmem_out, expected, check_bits=is_stable
          )
      )
      if xla_mismatches != 0:
        raise AssertionError(
            f"[jax_lax_sort_vmem] Found {xla_mismatches} mismatches."
        )
    else:
      assert_sorted_matches_xla(xla_vmem_out, expected, is_stable=is_stable)
    xla_duration_us = measure_xprof_median_us(
        compiled_xla,
        x,
        event_filter_regex=VMEM_EXCLUDE_STAGING_REGEX,
        iterations=iterations,
    )
    print_benchmark_line(
        "jax_lax_sort_vmem",
        base_size,
        n,
        dtype,
        is_stable,
        xla_duration_us,
        memory_space="VMEM",
    )

  return duration_us


def verify_and_benchmark_sort(
    sort_fn: Callable[..., jax.Array],
    base_size: int,
    *,
    dimension: int = -1,
    dtype: jax.typing.DTypeLike = jnp.float32,
    is_stable: bool = False,
    op_regex: str | None = None,
    iterations: int = 1,
    seed: int = 42,
    benchmark_baseline: bool = False,
    **kwargs: Any,
) -> float:
  """Verifies sorting accuracy vs. XLA and returns median XProf time in us.

  Args:
    sort_fn: Sorting callable under test.
    base_size: 1D input length.
    dimension: Axis along which to sort.
    dtype: Input array element dtype.
    is_stable: Whether to benchmark and verify stable sorting.
    op_regex: Optional XProf event filter applied to `sort_fn` only (the
      `benchmark_baseline` XLA run always measures total device time).
    iterations: Number of XProf profiling sessions for median timing.
    seed: Deterministic RNG seed for input generation.
    benchmark_baseline: If True, also benchmarks HBM-to-HBM `jax.lax.sort`.
    **kwargs: Extra keyword arguments forwarded to `sort_fn`.

  Returns:
    Median XProf device duration for `sort_fn` in microseconds.
  """
  n = base_size
  x = (
      make_duplicate_input((n,), dtype=dtype, seed=seed + base_size)
      if is_stable
      else make_random_input((n,), dtype=dtype, seed=seed + base_size)
  )
  jitted_fn = jax.jit(
      lambda arr: sort_fn(
          arr, dimension=dimension, is_stable=is_stable, **kwargs
      )
  )
  compiled = jitted_fn.lower(x).compile()
  actual = compiled(x)
  xla_fn = jax.jit(
      lambda arr: jax.lax.sort(arr, dimension=dimension, is_stable=is_stable)
  )
  compiled_xla = xla_fn.lower(x).compile()
  expected = compiled_xla(x)
  fn_name = getattr(sort_fn, "__name__", "sort_fn")
  if n > 65536:
    mismatches = int(
        count_mismatches_on_device(actual, expected, check_bits=is_stable)
    )
    if mismatches != 0:
      raise AssertionError(f"[{fn_name}] Found {mismatches} mismatches.")
  else:
    assert_sorted_matches_xla(actual, expected, is_stable=is_stable)

  duration_us = measure_xprof_median_us(
      compiled, x, event_filter_regex=op_regex, iterations=iterations
  )
  print_benchmark_line(fn_name, base_size, n, dtype, is_stable, duration_us)

  if benchmark_baseline:
    xla_duration_us = measure_xprof_median_us(
        compiled_xla, x, event_filter_regex=None, iterations=iterations
    )
    print_benchmark_line(
        "jax_lax_sort",
        base_size,
        n,
        dtype,
        is_stable,
        xla_duration_us,
    )

  return duration_us


@functools.partial(jax.jit, static_argnames=("check_bits",))
def count_mismatches_on_device(
    actual: jax.Array,
    expected: jax.Array,
    check_bits: bool,
) -> jax.Array:
  """Counts element or bit-level mismatches on TPU HBM without host transfer."""
  if actual.shape != expected.shape:
    raise ValueError(
        f"Shape mismatch: actual {actual.shape} != expected {expected.shape}"
    )
  if actual.dtype != expected.dtype:
    raise ValueError(
        f"Dtype mismatch: actual {actual.dtype} != expected {expected.dtype}"
    )
  if jnp.issubdtype(actual.dtype, jnp.floating):
    uint_map = {2: jnp.uint16, 4: jnp.uint32, 8: jnp.uint64}
    uint_dtype = uint_map[actual.dtype.itemsize]
    if actual.dtype == jnp.bfloat16:
      a_bits = vmem_utils.bf16_to_u16_bits(actual)
      e_bits = vmem_utils.bf16_to_u16_bits(expected)
    else:
      a_bits = jax.lax.bitcast_convert_type(actual, uint_dtype)
      e_bits = jax.lax.bitcast_convert_type(expected, uint_dtype)
    if check_bits:
      return jnp.sum((a_bits != e_bits).astype(jnp.uint32))
    # Compare integer bits (canonicalizing only `-0.0 -> +0.0` and NaNs) so TPU
    # float-compare DAZ cannot mask subnormal corruption on unstable checks.
    if actual.dtype == jnp.bfloat16:
      sign_mask, exp_mask, canon_nan = (
          jnp.uint16(0x8000),
          jnp.uint16(0x7F80),
          jnp.uint16(0x7FC0),
      )
    elif actual.dtype == jnp.float16:
      sign_mask, exp_mask, canon_nan = (
          jnp.uint16(0x8000),
          jnp.uint16(0x7C00),
          jnp.uint16(0x7E00),
      )
    elif actual.dtype == jnp.float32:
      sign_mask, exp_mask, canon_nan = (
          jnp.uint32(0x80000000),
          jnp.uint32(0x7F800000),
          jnp.uint32(0x7FC00000),
      )
    else:
      sign_mask, exp_mask, canon_nan = (
          jnp.uint64(0x8000000000000000),
          jnp.uint64(0x7FF0000000000000),
          jnp.uint64(0x7FF8000000000000),
      )
    abs_mask = ~sign_mask
    zero = jnp.asarray(0, dtype=uint_dtype)
    a_canon = jnp.where(
        (a_bits & abs_mask) > exp_mask,
        canon_nan,
        jnp.where(a_bits == sign_mask, zero, a_bits),
    )
    e_canon = jnp.where(
        (e_bits & abs_mask) > exp_mask,
        canon_nan,
        jnp.where(e_bits == sign_mask, zero, e_bits),
    )
    return jnp.sum((a_canon != e_canon).astype(jnp.uint32))
  return jnp.sum((actual != expected).astype(jnp.uint32))


def _hash_multiset_u32(u32: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Computes two order-independent 32-bit word hashes for multiset checks."""
  h1 = (u32 * jnp.uint32(0x9E3779B9)) ^ jax.lax.shift_right_logical(
      u32, jnp.uint32(16)
  )
  h2 = (
      (u32 ^ jnp.uint32(0x85EBCA6B)) * jnp.uint32(0xC2B2AE35)
  ) ^ jax.lax.shift_right_logical(u32, jnp.uint32(13))
  return h1, h2


@functools.partial(jax.jit, static_argnames=("is_stable", "check_order"))
def _stream_checksum_and_inversions_pallas(
    arr_1d: jax.Array,
    is_stable: bool,
    check_order: bool,
) -> tuple[jax.Array, jax.Array]:
  """Streams `arr_1d` via Pallas DMA to avoid 32-bit `4 GiB` XLA slice wrap."""
  if arr_1d.ndim != 1 or arr_1d.size % 1024 != 0:
    raise ValueError(
        "_stream_checksum_and_inversions_pallas expects 1D array with length"
        f" divisible by 1024, got shape {arr_1d.shape}."
    )
  orig_dtype = jnp.dtype(arr_1d.dtype)
  arr_2d = arr_1d.reshape((-1, 128))
  total_rows = arr_2d.shape[0]
  total_pages = total_rows // 8
  chunk_pages = 64
  chunk_rows = chunk_pages * 8
  num_full_chunks = total_pages // chunk_pages
  rem_pages = total_pages - num_full_chunks * chunk_pages

  def _kernel(in_hbm_ref, out_vmem_ref, vmem_buf_ref, dma_sem):
    rows = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    cols = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
    prev_cols = jnp.maximum(cols - jnp.int32(1), jnp.int32(0))
    col127_idx = jnp.full((8, 128), 127, dtype=jnp.int32)
    perm_down1 = (rows + jnp.int32(7)) & jnp.int32(7)

    def _page_body(p_i, state):
      acc1, acc2, inv_vreg, prev_last = state
      blk = vmem_buf_ref[pl.ds(p_i * 8, 8), :]
      u32 = jax.lax.bitcast_convert_type(blk, jnp.uint32)
      h1, h2 = _hash_multiset_u32(u32)
      acc1 = acc1 + h1
      acc2 = acc2 + h2
      if check_order:
        k_blk = vmem_utils.to_signed_sortable_i32(
            blk, orig_dtype, canonicalize_neg_zero=not is_stable
        )
        if is_stable and orig_dtype == jnp.float32:
          # `make_stateless_10b_input` places `+0.0` in the first half and
          # `-0.0` in the second half; swap keys `0` and `-1` so `+0.0` MUST
          # precede `-0.0` while unstable sort (which puts `-0.0` first) fails.
          k_blk = jnp.where(
              k_blk == jnp.int32(-1),
              jnp.int32(0),
              jnp.where(k_blk == jnp.int32(0), jnp.int32(-1), k_blk),
          )
        k_left = jnp.take_along_axis(
            k_blk, prev_cols, axis=1, mode="promise_in_bounds"
        )
        col127 = jnp.take_along_axis(
            k_blk, col127_idx, axis=1, mode="promise_in_bounds"
        )
        prev_row_last = jnp.take_along_axis(
            col127, perm_down1, axis=0, mode="promise_in_bounds"
        )
        pred = jnp.where(
            cols > jnp.int32(0),
            k_left,
            jnp.where(rows > jnp.int32(0), prev_row_last, prev_last),
        )
        inv_vreg = inv_vreg + (k_blk < pred).astype(jnp.int32)
        prev_last = vmem_utils.bcast_row_8x128(col127, 7)
      return (acc1, acc2, inv_vreg, prev_last)

    def _chunk_body(c_idx, state):
      pltpu.async_copy(
          in_hbm_ref.at[pl.ds(c_idx * jnp.int32(chunk_rows), chunk_rows), :],
          vmem_buf_ref.at[pl.ds(0, chunk_rows), :],
          dma_sem,
      ).wait()
      return jax.lax.fori_loop(0, chunk_pages, _page_body, state)

    init_state = (
        jnp.zeros((8, 128), dtype=jnp.uint32),
        jnp.zeros((8, 128), dtype=jnp.uint32),
        jnp.zeros((8, 128), dtype=jnp.int32),
        jnp.full((8, 128), -0x80000000, dtype=jnp.int32),
    )
    state = jax.lax.fori_loop(0, num_full_chunks, _chunk_body, init_state)
    if rem_pages > 0:
      rem_rows = rem_pages * 8
      pltpu.async_copy(
          in_hbm_ref.at[
              pl.ds(jnp.int32(num_full_chunks * chunk_rows), rem_rows), :
          ],
          vmem_buf_ref.at[pl.ds(0, rem_rows), :],
          dma_sem,
      ).wait()
      state = jax.lax.fori_loop(0, rem_pages, _page_body, state)

    acc1, acc2, inv_vreg, _ = state
    out_vmem_ref[0:8, :] = acc1
    out_vmem_ref[8:16, :] = acc2
    out_vmem_ref[16:24, :] = jax.lax.bitcast_convert_type(inv_vreg, jnp.uint32)

  stats_vmem = pl.pallas_call(
      _kernel,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
          scratch_shapes=[
              pltpu.VMEM((chunk_rows, 128), orig_dtype),
              pltpu.SemaphoreType.DMA,
          ],
      ),
      out_shape=jax.ShapeDtypeStruct((24, 128), jnp.uint32),
      name="verify_large_stream_pallas",
  )(arr_2d)
  s1 = jnp.sum(stats_vmem[0:8, :], dtype=jnp.uint32)
  s2 = jnp.sum(stats_vmem[8:16, :], dtype=jnp.uint32)
  inv_u32 = jnp.sum(stats_vmem[16:24, :], dtype=jnp.uint32)
  return inv_u32, jnp.stack([s1, s2])


def compute_large_checksum_on_device(arr_1d: jax.Array) -> jax.Array:
  """Computes a probabilistic 64-bit (`2 x uint32`) multiset checksum in HBM.

  Args:
    arr_1d: 1D `float32` or `int32` array whose length is a multiple of 1,024.

  Returns:
    Shape `(2,)` `uint32` array holding the split 64-bit multiset checksum.
  """
  _, checksum = _stream_checksum_and_inversions_pallas(
      arr_1d, is_stable=False, check_order=False
  )
  return checksum


def verify_large_sorted_on_device(
    actual_1d: jax.Array, is_stable: bool
) -> tuple[jax.Array, jax.Array]:
  """Counts inversions and computes a 64-bit multiset checksum via Pallas DMA.

  When `is_stable=True` on `float32`, asserts all `+0.0` precede all `-0.0`,
  matching the signed-zero layout generated by `make_stateless_10b_input`
  (do not use `is_stable=True` with arbitrary `float32` inputs).

  Args:
    actual_1d: 1D `float32` or `int32` array with length divisible by 1,024.
    is_stable: Whether to enforce `+0.0`-before-`-0.0` stability on `float32`.

  Returns:
    Tuple `(inversion_count_u32, checksum_2xu32)`.
  """
  return _stream_checksum_and_inversions_pallas(
      actual_1d, is_stable=is_stable, check_order=True
  )


@functools.partial(jax.jit, static_argnames=("num_rows", "is_stable"))
def make_stateless_10b_input(num_rows: int, is_stable: bool) -> jax.Array:
  """Generates `num_rows * 128` `float32` elements directly in TPU HBM.

  Uses a stateless hash (used for `1B`–`10B` tests without host memory). When
  `is_stable=True`, places `+0.0` in the first half and `-0.0` in the second
  half to pair with `verify_large_sorted_on_device(..., is_stable=True)`.
  """
  r = jax.lax.broadcasted_iota(jnp.uint32, (num_rows, 128), 0)
  c = jax.lax.broadcasted_iota(jnp.uint32, (num_rows, 128), 1)
  h = (
      (r * jnp.uint32(0x9E3779B9))
      ^ (c * jnp.uint32(0x85EBCA6B))
      ^ jnp.uint32(0x20261006)
  )
  h = (h ^ (h >> jnp.uint32(16))) * jnp.uint32(0x85EBCA6B)
  h = (h ^ (h >> jnp.uint32(13))) * jnp.uint32(0xC2B2AE35)
  h = h ^ (h >> jnp.uint32(16))
  # Scale signed `int32` by `4.0 / 2^31` (`2^-29`) uniformly into `[-4.0, 4.0)`.
  r_vals = jax.lax.bitcast_convert_type(h, jnp.int32).astype(
      jnp.float32
  ) * jnp.float32(1.86264515e-9)
  if is_stable:
    h2 = (h * jnp.uint32(0x27D4EB2D)) ^ jnp.uint32(0x165667B1)
    h2 = (h2 ^ (h2 >> jnp.uint32(15))) * jnp.uint32(0x85EBCA6B)
    sel = h2 & jnp.uint32(7)
    neg_zero = jax.lax.bitcast_convert_type(jnp.uint32(0x80000000), jnp.float32)
    zero_val = jnp.where(
        r < jnp.uint32(num_rows // 2), jnp.float32(0.0), neg_zero
    )
    r_vals = jnp.where(r_vals == jnp.float32(0.0), zero_val, r_vals)
    dup_val = jnp.where(
        sel == jnp.uint32(0),
        jnp.float32(-2.5),
        jnp.where(
            sel == jnp.uint32(1),
            jnp.float32(-1.0),
            jnp.where(
                sel <= jnp.uint32(5),
                zero_val,
                jnp.where(
                    sel == jnp.uint32(6),
                    jnp.float32(1.0),
                    jnp.float32(3.5),
                ),
            ),
        ),
    )
    use_rand = ((h2 >> jnp.uint32(8)) & jnp.uint32(0xFF)) < jnp.uint32(153)
    out_2d = jnp.where(use_rand, r_vals, dup_val)
  else:
    out_2d = r_vals
  return out_2d.reshape(-1)
