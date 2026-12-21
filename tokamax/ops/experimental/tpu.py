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
"""Tokamax experimental TPU operation implementations and configurations."""

# pylint: disable=g-importing-member,useless-import-alias
from tokamax._src.ops.experimental.fused_fp8_matmul.pallas_mosaic_tpu import Config as FusedFp8MatmulConfig
from tokamax._src.ops.experimental.fused_fp8_matmul.pallas_mosaic_tpu import PallasMosaicTpuFusedFp8Matmul as FusedFp8Matmul
from tokamax._src.ops.experimental.fused_moe.pallas_mosaic_tpu import Config as FusedMoeConfig
from tokamax._src.ops.experimental.fused_moe.pallas_mosaic_tpu import PallasMosaicTpuFusedMoe as FusedMoe
from tokamax._src.ops.experimental.indexer_kd.pallas_mosaic_tpu import DenseConfig as IndexerKdDenseConfig
from tokamax._src.ops.experimental.indexer_kd.pallas_mosaic_tpu import PallasMosaicTpuIndexerKdDense as IndexerKdDense
from tokamax._src.ops.experimental.jagged_hstu.pallas_mosaic_tpu import Config as JaggedHstuAttentionConfig
from tokamax._src.ops.experimental.jagged_hstu.pallas_mosaic_tpu import PallasMosaicTpuJaggedHstuAttention as JaggedHstuAttention
from tokamax._src.ops.experimental.lightning_indexer_training.training_pallas_mosaic_tpu import Config as LightningIndexerScoresConfig
from tokamax._src.ops.experimental.lightning_indexer_training.training_pallas_mosaic_tpu import PallasMosaicTpuLightningIndexerScores as LightningIndexerScores
from tokamax._src.ops.experimental.mhc_lite.api import mhc_lite_post as mhc_lite_post
from tokamax._src.ops.experimental.mhc_lite.api import mhc_lite_pre as mhc_lite_pre
from tokamax._src.ops.experimental.mhc_lite.common import MhcKernelConfig as MhcLiteKernelConfig
from tokamax._src.ops.experimental.mhc_lite.common import MhcWeights as MhcLiteWeights
from tokamax._src.ops.experimental.mla.pallas_mosaic_tpu import Config as MultiHeadLatentAttentionConfig
from tokamax._src.ops.experimental.mla.pallas_mosaic_tpu import PallasTpuMultiHeadLatentAttention as MultiHeadLatentAttention
from tokamax._src.ops.experimental.mla_swa.pallas_mosaic_tpu import Config as MlaSwaConfig
from tokamax._src.ops.experimental.mla_swa.pallas_mosaic_tpu import PallasTpuMlaSwa as MlaSwa
from tokamax._src.ops.experimental.muir.pallas_mosaic_tpu import Config as MuirAttentionConfig
from tokamax._src.ops.experimental.muir.pallas_mosaic_tpu import PallasMosaicTpuMuirAttention as MuirAttention
from tokamax._src.ops.experimental.routing_moe.adaptor.pallas_mosaic_tpu import Config as RoutingMoeConfig
from tokamax._src.ops.experimental.routing_moe.adaptor.pallas_mosaic_tpu import PallasMosaicTpuRoutingMoe as RoutingMoe

# pylint: enable=g-importing-member,useless-import-alias

__all__ = (
    "FusedFp8Matmul",
    "FusedFp8MatmulConfig",
    "FusedMoe",
    "FusedMoeConfig",
    "IndexerKdDense",
    "IndexerKdDenseConfig",
    "JaggedHstuAttention",
    "JaggedHstuAttentionConfig",
    "LightningIndexerScores",
    "LightningIndexerScoresConfig",
    "MhcLiteKernelConfig",
    "MhcLiteWeights",
    "MlaSwa",
    "MlaSwaConfig",
    "MuirAttention",
    "MuirAttentionConfig",
    "MultiHeadLatentAttention",
    "MultiHeadLatentAttentionConfig",
    "RoutingMoe",
    "RoutingMoeConfig",
    "mhc_lite_post",
    "mhc_lite_pre",
)
