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
"""Test-only Torch Tokamax utility functions."""

import immutabledict
import jax
from jax import numpy as jnp
import numpy as np
import torch


_TORCH_TO_JAX_VIA_F32 = immutabledict.immutabledict({
    torch.bfloat16: jnp.bfloat16,
    torch.float8_e4m3fn: jnp.float8_e4m3fn,
})
_JAX_TO_TORCH_VIA_F32 = immutabledict.immutabledict({
    jnp.dtype(jax_dtype): torch_dtype
    for torch_dtype, jax_dtype in _TORCH_TO_JAX_VIA_F32.items()
})


def torch_to_jax(tensor: torch.Tensor) -> jax.Array:
  """Converts a PyTorch tensor to a JAX array via CPU copy (for test use only)."""
  if (jax_dtype := _TORCH_TO_JAX_VIA_F32.get(tensor.dtype)) is not None:
    return jnp.asarray(
        tensor.detach().cpu().to(torch.float32).numpy(), dtype=jax_dtype
    )
  return jnp.asarray(tensor.detach().cpu().numpy())


def jax_to_torch(array: jax.Array, device: str = "tpu") -> torch.Tensor:
  """Converts a JAX array to a PyTorch tensor on `device` via CPU copy (for test use only)."""
  if (torch_dtype := _JAX_TO_TORCH_VIA_F32.get(array.dtype)) is not None:
    return torch.as_tensor(
        np.asarray(array, dtype=np.float32),
        dtype=torch_dtype,
        device=device,
    )
  return torch.as_tensor(np.asarray(array), device=device)
