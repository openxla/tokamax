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
"""Shared mesh, input, and assertion helpers for collective tests."""

import math
from typing import Any

import jax
from jax import sharding
from jax.experimental import mesh_utils
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import spec as spec_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_assert
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_cases


def make_aot_mesh(
    topology_name: str,
    mesh_shape: tuple[int, ...] | None = None,
    axis_names: tuple[str, ...] = (helper_cases.EP_AXIS,),
    *,
    auto_axis: bool = False,
) -> sharding.Mesh:
  """Builds a JAX mesh from a named TPU AOT topology description."""
  topo = topologies.get_topology_desc(topology_name, platform="tpu")
  shape = (len(topo.devices),) if mesh_shape is None else mesh_shape
  devices = topo.devices[: math.prod(shape)]
  device_mesh = mesh_utils.create_device_mesh(shape, devices)
  if auto_axis:
    return sharding.Mesh(
        device_mesh, axis_names, (sharding.AxisType.Auto,) * len(axis_names)
    )
  return sharding.Mesh(device_mesh, axis_names=axis_names)


def make_ep_mesh(ep: int) -> sharding.Mesh:
  """Builds a 1D expert-parallel mesh over the first ep live devices."""
  return sharding.Mesh(
      np.asarray(jax.devices()[:ep]), axis_names=(helper_cases.EP_AXIS,)
  )


def make_local_spec(
    local_batch: int,
    dim_size: int,
    dtype: jax.typing.DTypeLike = jnp.bfloat16,
) -> spec_lib.ActivationSpec:
  """Builds a compact per-shard activation spec with inline FP8 scales."""
  dtype_obj = jnp.dtype(dtype)
  quant = None
  if dtype_obj == jnp.float8_e4m3fn:
    quant = spec_lib.SubchannelQuantSpec(
        block_size=dim_size,
        is_replicated_scale=True,
        scale_dtype=jnp.dtype(jnp.float32),
    )
  return spec_lib.ActivationSpec(
      row_size=local_batch, col_size=dim_size, dtype=dtype_obj, quant=quant
  )


def make_global_compact(
    key: jax.Array,
    *,
    ep: int,
    local_spec: spec_lib.ActivationSpec,
) -> jax.Array:
  """Builds random global compact data for ep shards of local_spec."""
  global_shape = (
      ep * local_spec.row_size,
      *local_spec.physical_compact_shape[1:],
  )
  return jax.random.normal(key, global_shape, dtype=jnp.float32).astype(
      local_spec.dtype
  )


def make_phased_sync_refs(
    phased_sync: arg.PhasedActivationSync[jax.Array],
    tc_mesh: pltpu.TensorCoreMesh,
) -> arg.PhasedActivationSync[Any]:
  """Wraps phased receive and remote semaphores as TensorCore refs."""
  return jax.tree.map(
      lambda s: jax.new_ref(s, memory_space=pltpu.SEMAPHORE @ tc_mesh),
      phased_sync,
  )


def assert_routed_rows_bit_exact(
    per_shard: jax.Array | np.ndarray,
    expected_global: jax.Array | np.ndarray,
    topk_indices: jax.Array | np.ndarray,
    *,
    num_local_experts: int,
) -> None:
  """Asserts every shard's routed rows match expected_global bit-for-bit."""
  actual_np = np.asarray(per_shard)
  expected_np = np.asarray(expected_global)
  idx_np = np.asarray(topk_indices)
  if actual_np.shape[1:] != expected_np.shape:
    raise AssertionError(
        f"Expected per-shard shape (*, {expected_np.shape}),"
        f" got {actual_np.shape}."
    )
  for shard in range(actual_np.shape[0]):
    lo = shard * num_local_experts
    routed = np.any((idx_np >= lo) & (idx_np < lo + num_local_experts), axis=-1)
    if np.any(routed):
      helper_assert.assert_bit_exact(
          actual_np[shard, routed], expected_np[routed]
      )
