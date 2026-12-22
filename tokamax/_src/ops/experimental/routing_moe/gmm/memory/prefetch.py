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
"""Async initial expert-weight prefetch helper for the routing GMM kernel."""

import dataclasses
import functools
from typing import Any

import jax
from jax.experimental import hijax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from tokamax._src.ops.experimental.routing_moe.gmm import config
from tokamax._src.ops.experimental.routing_moe.gmm import metadata
from tokamax._src.ops.experimental.routing_moe.gmm.memory import data_ref
from tokamax._src.ops.experimental.routing_moe.gmm.memory import sram_io


def _weight_prefetch_out_types(
    w: data_ref.WeightRef[Any],
    w2: data_ref.WeightRef[Any] | None,
    cfg: config.RoutingGmmConfig,
) -> tuple[
    tuple[data_ref.WeightRef[Any], data_ref.WeightRef[Any] | None],
    tuple[data_ref.WeightRef[Any], data_ref.WeightRef[Any] | None],
]:
  """Returns `(vmem_types, sem_types)` PyTrees for external weight prefetch."""
  brefs = sram_io.create_weight_brefs(
      w, w2, metadata.MetadataRef.create_smem_types(cfg), cfg
  )
  is_bref = lambda x: isinstance(x, pltpu.BufferedRef)
  vmem_types = jax.tree.map(lambda b: b.window_ref, brefs, is_leaf=is_bref)
  sem_types = jax.tree.map(lambda b: b.sem_recvs, brefs, is_leaf=is_bref)
  return vmem_types, sem_types


def _prefetch_weights_kernel(
    metadata_ref: metadata.MetadataRef[hijax.TransformedRef],
    w_hbm_ref: data_ref.WeightRef[hijax.TransformedRef],
    w2_hbm_ref: data_ref.WeightRef[hijax.TransformedRef] | None,
    w_vmem_refs: tuple[Any, Any],
    w_sem_refs: tuple[Any, Any],
    *,
    cfg: config.RoutingGmmConfig,
) -> None:
  """Starts async HBM->VMEM DMAs for step 0 expert weights into slot 0."""

  @pl.when(metadata_ref.num_gm[0] > 0)
  def _prefetch() -> None:
    w_brefs = sram_io.create_weight_brefs(
        w_hbm_ref, w2_hbm_ref, metadata_ref, cfg
    )
    w_hbm_t, w2_hbm_t = sram_io.transform_weights_for_pipeline(
        w_hbm_ref, w2_hbm_ref, cfg
    )

    def _start_copy(
        bref: Any, hbm_ref: Any, vmem_ref: Any, sem_ref: Any
    ) -> None:
      if bref is None:
        return
      bref = dataclasses.replace(
          bref, window_ref=vmem_ref, sem_recvs=sem_ref
      ).initialize_slots()
      bref.copy_in(hbm_ref, (0, 0, 0, 0))

    jax.tree.map(
        _start_copy,
        w_brefs,
        (w_hbm_t, w2_hbm_t),
        w_vmem_refs,
        w_sem_refs,
        is_leaf=lambda x: x is None or isinstance(x, pltpu.BufferedRef),
    )


def prefetch_weights(
    metadata_ref: metadata.MetadataRef[jax.Array],
    w: data_ref.WeightRef[jax.Array],
    w2: data_ref.WeightRef[jax.Array] | None,
    *,
    cfg: config.RoutingGmmConfig,
) -> tuple[Any, Any]:
  """Launches step-0 weight DMAs and returns mutable VMEM and semaphore refs."""
  w2_arg = w2 if cfg.plan.prefetch_w2 else None
  vmem_types, sem_types = _weight_prefetch_out_types(w, w2_arg, cfg)
  # Cap scoped VMEM to one VREG tile per SMEM input so live VMEM buffers stay
  # resident across this helper (matches compute_metadata).
  vreg_bytes = cfg.tpu_info.num_sublanes * cfg.tpu_info.sublane_bytes
  vmem_limit_bytes = len(jax.tree.leaves(metadata_ref)) * vreg_bytes
  w_vmem, w_sem = pl.kernel(
      functools.partial(_prefetch_weights_kernel, cfg=cfg),
      mesh=pltpu.TensorCoreMesh(
          axis_name="core", num_cores=cfg.tpu_info.num_cores
      ),
      out_type=(vmem_types, sem_types),
      compiler_params=pltpu.CompilerParams(
          vmem_limit_bytes=vmem_limit_bytes,
          disable_bounds_checks=True,
      ),
      name=cfg.prefetch_w_kernel_name,
  )(metadata_ref, w, w2_arg)
  w_vmem_refs = jax.tree.map(
      lambda a: jax.new_ref(a, memory_space=pltpu.VMEM), w_vmem
  )
  w_sem_refs = jax.tree.map(
      lambda s: jax.new_ref(s, memory_space=pltpu.SEMAPHORE), w_sem
  )
  return w_vmem_refs, w_sem_refs
