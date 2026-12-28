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
"""Cold-path entry points and hot-path ratchet for control-flow AST checks."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import dataclasses
from typing import Any

from tokamax._src.ops.experimental.routing_moe.collective import config as collective_config
from tokamax._src.ops.experimental.routing_moe.collective import plan as collective_plan
from tokamax._src.ops.experimental.routing_moe.collective import spec as collective_spec
from tokamax._src.ops.experimental.routing_moe.collective.sc import config as sc_config
from tokamax._src.ops.experimental.routing_moe.combine import config as combine_config
from tokamax._src.ops.experimental.routing_moe.combine import plan as combine_plan
from tokamax._src.ops.experimental.routing_moe.combine import spec as combine_spec
from tokamax._src.ops.experimental.routing_moe.common import arg as common_arg
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import out_format
from tokamax._src.ops.experimental.routing_moe.common import spec as common_spec
from tokamax._src.ops.experimental.routing_moe.gmm import config as gmm_config
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan
from tokamax._src.ops.experimental.routing_moe.gmm import spec as gmm_spec
from tokamax._src.ops.experimental.routing_moe.layer import config as layer_config
from tokamax._src.ops.experimental.routing_moe.layer import plan as layer_plan
from tokamax._src.ops.experimental.routing_moe.layer import spec as layer_spec
from tokamax._src.ops.experimental.routing_moe.pack import config as pack_config
from tokamax._src.ops.experimental.routing_moe.pack import plan as pack_plan
from tokamax._src.ops.experimental.routing_moe.pack import spec as pack_spec
from tokamax._src.ops.experimental.routing_moe.sort import config as sort_config
from tokamax._src.ops.experimental.routing_moe.sort import plan as sort_plan
from tokamax._src.ops.experimental.routing_moe.sort import spec as sort_spec


@dataclasses.dataclass(frozen=True, kw_only=True)
class ColdEntries:
  """Cold-path construction boundaries for one submodule and its children.

  Each node's package is derived from the defining modules of its non-`None`
  entries, so omitting a role inherits the enclosing node's entry. Root nodes
  must supply all three roles because they have no enclosing node to inherit
  from.

  Attributes:
    spec: Entry point defined in `spec.py`, or `None` to inherit.
    plan: Entry point defined in `plan.py`, or `None` to inherit.
    config: Entry point defined in `config.py`, or `None` to inherit.
    children: Nested submodules whose nearest registered ancestor is this node.
  """

  spec: Callable[..., Any] | None = None
  plan: Callable[..., Any] | None = None
  config: Callable[..., Any] | None = None
  children: tuple[ColdEntries, ...] = ()


# Frozen-dataclass entries also seed `__post_init__` and `@property`s, and
# exclusively cold helpers and frozen dataclasses are promoted automatically.
# Packages without `spec`, `plan`, or `config` are hot-only and stay unlisted.
COLD_ENTRIES: tuple[ColdEntries, ...] = (
    ColdEntries(
        spec=collective_spec.InputCollectiveSpec.create,
        plan=collective_plan.ResolvedInputCollectivePlan.create,
        config=collective_config.InputCollectiveConfig.create,
        children=(ColdEntries(config=sc_config.ScAll2AllConfig.create),),
    ),
    ColdEntries(
        spec=combine_spec.OutputReduceSpec.__init__,
        plan=combine_plan.ResolvedOutputReducePlan.create,
        config=combine_config.Config.create,
    ),
    ColdEntries(
        spec=gmm_spec.RoutingGmmSpec.__init__,
        plan=gmm_plan.ResolvedGmmPlan.create,
        config=gmm_config.RoutingGmmConfig.create,
    ),
    ColdEntries(
        spec=layer_spec.RoutingMoESpec.create,
        plan=layer_plan.ResolvedMoEPlan.create,
        config=layer_config.RoutingMoEConfig.__init__,
    ),
    ColdEntries(
        spec=pack_spec.InputPackSpec.create,
        plan=pack_plan.ResolvedInputPackPlan.create,
        config=pack_config.InputPackConfig.create,
    ),
    ColdEntries(
        spec=sort_spec.RoutingSortSpec.create,
        plan=sort_plan.ResolvedRoutingSortPlan.create,
        config=sort_config.RoutingSortConfig.create,
    ),
)

# Shared cold-path entries in `common`, exempt from the `spec`/`plan`/`config`
# tree contract.
SHARED_COLD_ENTRIES: tuple[Callable[..., Any], ...] = (
    # Arg.
    common_arg.ActivationWrapper.__init__,
    common_arg.RoutingWrapper.create,
    common_arg.SingleWeightWrapper.create,
    # Spec.
    common_spec.ActivationSpec.__init__,
    # Format.
    out_format.ResolvedActivationFormat.create,
    # Hardware info.
    extended_tpu_info.ExtendedTpuInfo.from_chip,
    extended_tpu_info.get_extended_tpu_info,
    # Optional TPU probe for routing_sort's CPU XLA fallback.
    extended_tpu_info.get_active_tpu_info,
    # Import-time decorators.
    dataclass_util.defaults_for,
    dataclass_util.require_no_default,
    dataclass_util.require_none_default,
    dataclass_util.resolves_from,
)

# Two-way ratchet keyed by `(rel_path, qualname, category)` so counts survive
# line-number shifts and regressions cannot hide behind fixes. `HOT_WONT_FIX`
# holds reviewed exceptions and `HOT_DEBT` holds items to fix (kept disjoint).
HOT_WONT_FIX: Mapping[tuple[str, str, str], int] = {
    # Pure byte-width lookup returning the matching unsigned dtype.
    ("common/layout_util.py", "get_uint_dtype", "match_not_exhaustive"): 1,
    ("common/layout_util.py", "get_uint_dtype", "match_pattern"): 3,
    # Selects packing from static dtypes so op configs stay layout-agnostic.
    (
        "common/layout_util.py",
        "store_large_to_compact",
        "bool_op_compare_var",
    ): 1,
    ("common/layout_util.py", "store_large_to_compact", "if_compare"): 1,
    ("common/layout_util.py", "store_large_to_compact", "if_compare_var"): 1,
    ("common/layout_util.py", "store_large_to_compact", "if_raise"): 1,
    # `memory_space` is `Ref`-only, and `ValueError` is not stripped by `-O`.
    ("common/phased_sync.py", "wait_phase", "if_raise"): 1,
    # JAX/NumPy split `finfo` and `iinfo` into separate helpers.
    ("common/quant_util.py", "dtype_max", "if_call"): 1,
}

HOT_DEBT: Mapping[tuple[str, str, str], int] = {
    # Planned: replace stringly-typed activation and scoring dispatch.
    ("gmm/compute.py", "apply_act_fn", "if_compare"): 1,
    ("gmm/compute.py", "apply_act_fn", "match_guard_call"): 1,
    ("gmm/compute.py", "apply_act_fn", "match_not_exhaustive"): 1,
    ("gmm/compute.py", "apply_act_fn", "match_pattern"): 5,
    ("layer/monolithic.py", "apply_scoring_fn", "match_not_exhaustive"): 1,
    ("layer/monolithic.py", "apply_scoring_fn", "match_pattern"): 2,
    # Planned: offload input validation raises into spec.py or config.py.
    ("combine/kernel.py", "output_reduce_unpack", "if_raise"): 4,
    ("gmm/kernel.py", "routing_gmm", "if_raise"): 2,
    ("layer/modular.py", "routing_moe", "if_raise"): 3,
    ("pack/kernel.py", "input_pack", "if_raise"): 1,
    # Known external workaround (strip-mine stride).
    (
        "gmm/pipeline.py",
        "_deferred_stash_vmem_to_out_vmem._preprocess",
        "if_compare",
    ): 1,
}
