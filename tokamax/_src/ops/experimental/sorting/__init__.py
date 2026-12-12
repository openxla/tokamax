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
"""Tokamax experimental sorting operators and public API."""

from tokamax._src.ops.experimental.sorting.api import sort
from tokamax._src.ops.experimental.sorting.base import Sort

__all__ = [
    "Sort",
    "sort",
]

try:
  from tokamax._src.ops.experimental.sorting.pallas_mosaic_tpu import PallasMosaicTpuHbmSort  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]  # Optional TPU backend.
  from tokamax._src.ops.experimental.sorting.pallas_mosaic_tpu import PallasMosaicTpuVmemSort  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]  # Optional TPU backend.

  __all__.extend(["PallasMosaicTpuHbmSort", "PallasMosaicTpuVmemSort"])
except ImportError:
  pass
