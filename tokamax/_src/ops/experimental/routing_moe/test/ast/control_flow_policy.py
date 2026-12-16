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

from collections.abc import Callable, Mapping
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

# Construction boundaries invoked by hot code or external callers. Each class
# entry seeds that entry, `__post_init__`, and all `@property`s on a frozen
# dataclass. Helpers and frozen dataclasses whose callers or constructors are
# exclusively cold are promoted to cold automatically.
COLD_ENTRIES: tuple[Callable[..., Any], ...] = (
    # Arg.
    common_arg.ActivationWrapper.__init__,
    common_arg.RoutingWrapper.create,
    common_arg.SingleWeightWrapper.create,
    # Spec.
    collective_spec.InputCollectiveSpec.create,
    combine_spec.OutputReduceSpec.__init__,
    common_spec.ActivationSpec.__init__,
    gmm_spec.RoutingGmmSpec.__init__,
    layer_spec.RoutingMoESpec.create,
    pack_spec.InputPackSpec.create,
    # New `sort` subpackage cold boundary, matching sibling subpackages.
    sort_spec.RoutingSortSpec.create,
    # Plan.
    collective_plan.ResolvedInputCollectivePlan.create,
    combine_plan.ResolvedOutputReducePlan.create,
    gmm_plan.ResolvedGmmPlan.create,
    layer_plan.ResolvedMoEPlan.create,
    pack_plan.ResolvedInputPackPlan.create,
    # New `sort` subpackage cold boundary, matching sibling subpackages.
    sort_plan.ResolvedRoutingSortPlan.create,
    # Config.
    collective_config.InputCollectiveConfig.create,
    combine_config.Config.create,
    gmm_config.RoutingGmmConfig.create,
    layer_config.RoutingMoEConfig.__init__,
    pack_config.InputPackConfig.create,
    sc_config.ScAll2AllConfig.create,
    # New `sort` subpackage cold boundary, matching sibling subpackages.
    sort_config.RoutingSortConfig.create,
    # Format.
    out_format.ResolvedActivationFormat.create,
    # Hardware info.
    extended_tpu_info.ExtendedTpuInfo.from_chip,
    extended_tpu_info.get_extended_tpu_info,
    # Optional TPU probe for routing_sort's CPU XLA fallback.
    sort_plan.get_active_tpu_info,
    # Import-time decorators.
    dataclass_util.defaults_for,
    dataclass_util.require_no_default,
    dataclass_util.require_none_default,
    dataclass_util.resolves_from,
)

# Two-way ratchet keyed by `(rel_path, qualname, category)` so counts survive
# line-number shifts while preventing regressions in one function from hiding
# behind fixes in another. Lower or remove entries as violations are fixed.
HOT_BASELINE: Mapping[tuple[str, str, str], int] = {
    # Simple: lift structural, dtype, or capability checks to config or assert.
    ("collective/kernel.py", "collect_inputs", "if_compare"): 1,
    ("combine/kernel.py", "_unpack_quant_scale", "if_compare"): 1,
    ("combine/kernel.py", "_unpack_quantized_row", "if_compare"): 1,
    ("combine/kernel.py", "output_reduce_unpack", "if_compare"): 1,
    ("common/layout_util.py", "get_uint_dtype", "match_not_exhaustive"): 1,
    ("common/layout_util.py", "get_uint_dtype", "match_pattern"): 3,
    ("common/layout_util.py", "load_compact_to_large", "if_compare"): 1,
    ("common/layout_util.py", "split_along_lane", "if_compare"): 1,
    (
        "common/layout_util.py",
        "store_large_to_compact",
        "bool_op_compare_var",
    ): 1,
    ("common/layout_util.py", "store_large_to_compact", "if_compare"): 1,
    ("common/layout_util.py", "store_large_to_compact", "if_compare_var"): 1,
    ("common/layout_util.py", "store_large_to_compact", "if_raise"): 1,
    (
        "common/layout_util.py",
        "to_bank_conflict_aware_stride",
        "if_other",
    ): 1,
    (
        "common/layout_util.py",
        "to_bank_conflict_aware_stride._is_power_of_two",
        "bool_op_compare_var",
    ): 1,
    ("common/phased_sync.py", "wait_phase", "if_raise"): 1,
    ("common/quant_util.py", "compute_scale", "match_not_exhaustive"): 1,
    ("common/quant_util.py", "dtype_max", "if_call"): 1,
    ("gmm/compute.py", "_quantized_block_matmul", "cold_method_call"): 1,
    ("gmm/compute.py", "_quantized_block_matmul", "if_call"): 1,
    ("gmm/compute.py", "_quantized_block_matmul", "if_compare"): 1,
    ("gmm/compute.py", "_quantized_matmul", "if_call"): 1,
    ("gmm/compute.py", "_quantized_matmul", "if_compare"): 1,
    ("gmm/memory/sram_io.py", "PipelineAllocs.create", "if_compare"): 1,
    ("gmm/memory/sram_io.py", "PipelineIndexMaps.scale_index", "if_compare"): 1,
    (
        "gmm/memory/sram_io.py",
        "RemoteBranchlessBufferedRef.epilogue.send_remote_signal",
        "if_compare",
    ): 1,
    ("gmm/metadata.py", "MetadataRef.resolve", "if_compare"): 1,
    ("gmm/metadata.py", "_walk_all_groups", "if_compare"): 1,
    ("gmm/metadata.py", "_walk_live_groups", "if_compare"): 1,
    ("layer/modular.py", "_prepare_inputs", "if_call"): 1,
    ("pack/kernel.py", "_input_pack_kernel.num_dma_rows", "if_compare"): 1,
    ("pack/kernel.py", "_kernel_metadata.to_json", "if_call"): 2,
    # Simple: replace binary enum checks with a config bool or exhaustive match.
    ("gmm/compute.py", "matmul", "if_compare"): 1,
    ("gmm/kernel.py", "routing_gmm", "if_compare_var"): 1,
    ("gmm/memory/reg_io.py", "_upcast_subchannel_scale", "if_compare"): 1,
    # Simple: end closed enum or union matches with `typing.assert_never`.
    ("collective/kernel.py", "collect_inputs", "match_not_exhaustive"): 1,
    ("gmm/compute.py", "matmul", "match_not_exhaustive"): 1,
    ("gmm/memory/reg_io.py", "load_weight", "match_not_exhaustive"): 1,
    ("gmm/memory/reg_io.py", "load_weight_bias", "match_not_exhaustive"): 1,
    (
        "gmm/memory/reg_io.py",
        "load_weight_global_scale",
        "match_not_exhaustive",
    ): 1,
    ("gmm/memory/reg_io.py", "load_weight_scale", "match_not_exhaustive"): 1,
    (
        "gmm/memory/sram_io.py",
        "PipelineBlockSpecs.get_scale_spec",
        "match_not_exhaustive",
    ): 1,
    ("layer/modular.py", "_routing_moe_local", "match_not_exhaustive"): 1,
    # Planned: move `delay_copy_out` to plan.py and `k2` schedule to config.
    (
        "gmm/pipeline.py",
        "_inner_pipeline.bucket_fn",
        "assign_compare_literal",
    ): 1,
    (
        "gmm/pipeline.py",
        "_inner_pipeline.bucket_fn",
        "match_guard_compare_var",
    ): 2,
    ("gmm/pipeline.py", "_inner_pipeline.bucket_fn", "match_not_exhaustive"): 1,
    ("gmm/pipeline.py", "_inner_pipeline.bucket_fn", "match_pattern"): 3,
    (
        "gmm/pipeline.py",
        "_inner_pipeline.bucket_fn.bucket_fn_first",
        "bool_op_compare_var",
    ): 1,
    (
        "gmm/pipeline.py",
        "_inner_pipeline.bucket_fn.bucket_fn_last",
        "bool_op_compare_var",
    ): 1,
    # Planned: replace stringly-typed activation and scoring dispatch.
    ("gmm/compute.py", "apply_act_fn", "if_compare"): 1,
    ("gmm/compute.py", "apply_act_fn", "match_guard_call"): 1,
    ("gmm/compute.py", "apply_act_fn", "match_not_exhaustive"): 1,
    ("gmm/compute.py", "apply_act_fn", "match_pattern"): 5,
    ("layer/monolithic.py", "apply_scoring_fn", "match_not_exhaustive"): 1,
    ("layer/monolithic.py", "apply_scoring_fn", "match_pattern"): 2,
    # Planned: offload input validation raises into spec.py or config.py.
    ("combine/kernel.py", "output_reduce_unpack", "if_raise"): 4,
    ("gmm/compute.py", "matmul", "if_raise"): 2,
    ("gmm/kernel.py", "routing_gmm", "if_raise"): 2,
    (
        "gmm/memory/sram_io.py",
        "PipelineBlockSpecs.get_scale_spec",
        "if_raise",
    ): 1,
    ("gmm/metadata.py", "_prepare_metadata_inputs", "if_raise"): 1,
    ("layer/modular.py", "routing_moe", "if_raise"): 3,
    ("pack/kernel.py", "input_pack", "if_raise"): 1,
    # Planned: replace sign-encoded offset and `pl.pad_ref` pre-pad workaround.
    ("gmm/memory/sram_io.py", "IndexBufferedRef.wait_in", "if_compare"): 1,
    ("pack/kernel.py", "input_pack", "if_compare"): 1,
    # Known external workarounds (XLA scalar HBM pin, strip-mine stride).
    (
        "collective/tc/async_allgather.py",
        "all_gather_tensors",
        "minmax_literal",
    ): 1,
    (
        "gmm/pipeline.py",
        "_deferred_stash_vmem_to_out_vmem._preprocess",
        "if_compare",
    ): 1,
}
