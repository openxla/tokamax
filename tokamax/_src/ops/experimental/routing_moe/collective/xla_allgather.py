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
"""XLA all-gather for compact-layout MoE input activations."""

import dataclasses

import jax
from jax.experimental import xla_metadata
from tokamax._src.ops.experimental.routing_moe.collective import config as config_lib
from tokamax._src.ops.experimental.routing_moe.common import arg


def all_gather_activation(
    x_compact: arg.ActivationWrapper[jax.Array],
    *,
    cfg: config_lib.InputCollectiveConfig,
) -> arg.ActivationWrapper[jax.Array]:
  """All-gathers activations with zero-cost compact <-> large layout conversion."""
  x_shape = x_compact.data.shape
  # XLA all-gather operates on large layout. Because large layout with a
  # trailing dimension of 128 has the same physical element order as compact
  # layout, reshaping between the two is a zero-cost bitcast.
  with xla_metadata.set_xla_metadata(**cfg.xla_allgather_scheduler_metadata):
    x_large = jax.lax.all_gather(
        x_compact.data.reshape(-1, x_shape[-1]),
        axis_name=cfg.spec.reduction_axis,
        axis=0,
        tiled=True,
    )
  x_new = x_large.reshape(-1, *x_shape[1:])
  spec_new = dataclasses.replace(x_compact.spec, row_size=x_new.shape[0])
  return arg.ActivationWrapper(data=x_new, scale=None, spec=spec_new)
