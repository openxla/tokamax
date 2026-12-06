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
"""Pipelined variable-length Flash Attention v2 experimental operator."""

from tokamax._src.ops.experimental.flash_attention_v2.api import (
    IMPLEMENTATIONS,
    Implementation,
    flash_attention_v2,
)
from tokamax._src.ops.experimental.flash_attention_v2.base import FlashAttentionV2

__all__ = (
    "FlashAttentionV2",
    "IMPLEMENTATIONS",
    "Implementation",
    "flash_attention_v2",
)
