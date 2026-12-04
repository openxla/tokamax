# Copyright 2026 The SGLang-JAX Authors.
# Modifications Copyright 2026 The Tokamax Authors.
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

"""TPU v7x Q-block pipelined varlen Flash Attention v2 (from sglang-jax#1800)."""

from .api import flash_attention
from .config import AttentionOptions, TuningConfig, select_tuning

__all__ = ["AttentionOptions", "TuningConfig", "flash_attention", "select_tuning"]
