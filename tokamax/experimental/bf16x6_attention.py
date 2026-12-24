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
"""Experimental Hopper attention using up to six BF16 products per contraction."""

from tokamax._src.ops.experimental.bf16x6_attention.api import (
  attention as attention,
)
from tokamax._src.ops.experimental.bf16x6_attention.api import (
  backward as backward,
)
from tokamax._src.ops.experimental.bf16x6_attention.api import (
  forward as forward,
)
from tokamax._src.ops.experimental.bf16x6_attention.policy import (
  Config as Config,
)
from tokamax._src.ops.experimental.bf16x6_attention.policy import (
  Pipeline as Pipeline,
)
