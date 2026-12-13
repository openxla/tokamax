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

"""TPU v7x Q-block pipelined varlen Flash Attention v2.

Ported from sgl-project/sglang-jax#1800.
Changes from the upstream source:
- ``kernel.py``: allocates 32 (``MXU_ACC_SLOTS``) typed ``pltpu.ACC(mxu)``
  accumulator refs per MXU instead of 64 raw MRB address slots, and narrows
  accumulator/RHS register types for JAX 0.12 strict type-checking.
- ``config.py``: validates ``kv_lookahead`` before comparing ``kv_ring_buffers``
  against it in ``TuningConfig.__post_init__``, defines ``MXU_ACC_SLOTS``, and
  reserves ``NATIVE_FOLDS2_VMEM_MARGIN_BYTES`` (8 MiB) for ``folds == 2`` native
  IO so 16-head ``128 < head_dim <= 256`` rings stay within v7x VMEM.
- ``api.py``: makes ``tuning`` required in the private ``_flash_attention`` and
  ``_flash_attention_native`` entrypoints, passes the ``folds == 2`` VMEM budget
  margin in ``_flash_attention_native``, and adds
  ``is_supported_by_flash_attention_v2`` so callers share the kernel envelope.
"""

from .api import flash_attention, is_supported_by_flash_attention_v2
from .config import AttentionOptions, TuningConfig, select_tuning

__all__ = [
    "AttentionOptions",
    "TuningConfig",
    "flash_attention",
    "is_supported_by_flash_attention_v2",
    "select_tuning",
]
