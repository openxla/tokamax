# Copyright 2026 DeepMind Technologies Limited. All Rights Reserved.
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
"""Abstract device context helpers for AOT TPU lowering."""

from collections.abc import Collection
import contextlib
from typing import Any

import jax
from jax.extend import backend


@contextlib.contextmanager
def abstract_device_context(
    devices: Collection[Any], *, allow_explicit_mesh_override: bool = False
):
  """Sets an abstract TPU device context when lowering for virtual TPUs."""
  chips = {(d.platform, d.device_kind) for d in devices}
  if len(chips) != 1:
    yield
    return
  platform, device_kind = next(iter(chips))
  if platform != "tpu":
    yield
    return
  core_counts = {
      nc
      for d in devices
      if isinstance((nc := getattr(d, "num_cores", None)), int)
  }
  if len(core_counts) > 1:
    yield
    return
  num_cores = next(iter(core_counts)) if core_counts else None

  cur_mesh = jax.sharding.get_abstract_mesh()
  # Never swap `cur_mesh` during tracing when it is non-empty with Explicit
  # axes, because `AbstractMesh` compares by identity and newly created arrays
  # would mismatch. Read-only capability checks opt in via
  # `allow_explicit_mesh_override=True`.
  if (
      not allow_explicit_mesh_override
      and not cur_mesh.empty
      and jax.sharding.AxisType.Explicit in cur_mesh.axis_types
  ):
    yield
    return

  cur_dev = cur_mesh.abstract_device
  active_dev = cur_dev if cur_dev is not None else backend.get_default_device()
  active_cores = getattr(active_dev, "num_cores", None)
  if (
      active_dev.platform == "tpu"
      and active_dev.device_kind == device_kind
      and isinstance(active_cores, int)
      and (num_cores is None or active_cores == num_cores)
  ):
    yield
    return

  # `get_tpu_info()` requires an integer `num_cores`. Defaulting to 1
  # reports split-chip mode (`is_megacore=False`) for Megacore TPUs
  # (`TPU v4`/`TPU v5p`).
  abstract_device = jax.sharding.AbstractDevice(
      device_kind=device_kind,
      num_cores=num_cores if num_cores is not None else 1,
      platform="tpu",
  )
  with jax.sharding.use_abstract_mesh(
      cur_mesh.update(abstract_device=abstract_device)
  ):
    yield
