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
"""Pallas Mosaic TPU kernels for gated-residual hyper-connections."""

# pylint: disable=g-importing-member,g-multiple-import,useless-import-alias
from tokamax._src.ops.experimental.gated_residual.gated_residual import (
    GatedResidualWeights as GatedResidualWeights,
    gated_residual_combine_pallas as gated_residual_combine_pallas,
    gated_residual_mix_pallas as gated_residual_mix_pallas,
)
from tokamax._src.ops.experimental.gated_residual.reference import (
    gated_residual_combine_jax as gated_residual_combine_jax,
    gated_residual_mix_jax as gated_residual_mix_jax,
)

# pylint: enable=g-importing-member,g-multiple-import,useless-import-alias

__all__ = (
    "GatedResidualWeights",
    "gated_residual_combine_jax",
    "gated_residual_combine_pallas",
    "gated_residual_mix_jax",
    "gated_residual_mix_pallas",
)
