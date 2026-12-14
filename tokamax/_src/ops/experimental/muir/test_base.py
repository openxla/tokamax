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
"""Shared numerical parity test suite for Muir attention implementations."""

from collections.abc import Callable
import dataclasses
from typing import Any

from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.muir import reference

# Default normalization epsilon and operand scales for well-conditioned tests.
DEFAULT_NORM_EPS = 1e-6
# Strict contractive erasure bound (< 2.0) leaving bfloat16 rounding headroom.
_CONTRACTIVE_ERASURE_MAX = 1.95
_QUERY_GAIN_SCALE = 1.2
_VALUE_SCALE = 0.5
_INIT_STATE_SCALE = 0.25
_RMS_SCALE_STD = 0.1


def assert_rel_close(
    actual: jax.Array,
    ref: jax.Array,
    *,
    rtol: float,
    name: str = "",
) -> None:
  """Asserts ``max|actual - ref| / max(max|ref|, 1e-8) <= rtol``.

  Uses global relative infinity norm rather than elementwise
  ``np.testing.assert_allclose`` because low-precision (bfloat16 / split-bf16)
  kernel noise scales with tensor magnitude, which causes spurious elementwise
  relative failures on near-zero entries.
  """
  a = np.asarray(actual, dtype=np.float32)
  b = np.asarray(ref, dtype=np.float32)
  assert np.all(np.isfinite(a)), f"{name}: non-finite actual values"
  assert np.all(np.isfinite(b)), f"{name}: non-finite reference values"
  denom = max(float(np.max(np.abs(b))), 1e-8)
  rel_err = float(np.max(np.abs(a - b))) / denom
  assert rel_err <= rtol, (
      f"{name}: rel_err={rel_err:.3e} > rtol={rtol:.3e} "
      f"(max|diff|={float(np.max(np.abs(a - b))):.3e}, max|ref|={denom:.3e})"
  )


@dataclasses.dataclass
class MuirInputs:
  """Container for premerged Muir test inputs."""

  q_hat: jax.Array
  k: jax.Array
  k_hat: jax.Array
  v_hat: jax.Array
  log_alpha: jax.Array
  init_state: jax.Array | None = None
  rms_scale: jax.Array | None = None
  out_gate: jax.Array | None = None

  def to_diff_dict(self) -> dict[str, jax.Array]:
    """Returns a dict of all non-None arrays for differentiation."""
    out: dict[str, jax.Array] = {
        "q_hat": self.q_hat,
        "k": self.k,
        "k_hat": self.k_hat,
        "v_hat": self.v_hat,
        "log_alpha": self.log_alpha,
    }
    if self.init_state is not None:
      out["init_state"] = self.init_state
    if self.rms_scale is not None:
      out["rms_scale"] = self.rms_scale
    if self.out_gate is not None:
      out["out_gate"] = self.out_gate
    return out


def make_muir_inputs(
    seed: int,
    batch: int,
    num_heads: int,
    seq_len: int,
    d_k: int,
    d_v: int,
    dtype: jax.typing.DTypeLike,
    *,
    head_major: bool = True,
    with_init_state: bool = False,
    with_epilogue: bool = False,
    with_rms_scale: bool | None = None,
    with_out_gate: bool | None = None,
    rms_2d: bool = False,
    log_alpha_scale: float = 0.5,
    norm_eps: float = DEFAULT_NORM_EPS,
    distinct_k_hat: bool = False,
) -> MuirInputs:
  """Constructs well-conditioned premerged Muir operands.

  Args:
    seed: PRNG seed integer.
    batch: Batch size.
    num_heads: Number of attention heads.
    seq_len: Sequence length.
    d_k: Key/query head dimension.
    d_v: Value/output head dimension.
    dtype: Target floating-point dtype for sequence operands.
    head_major: If ``True``, use ``[B, H, T, D]`` layout; else ``[B, T, H, D]``.
    with_init_state: Whether to populate ``init_state`` (``None`` if ``False``).
    with_epilogue: Default toggle for ``rms_scale`` and ``out_gate``.
    with_rms_scale: Override for ``rms_scale``; ``None`` uses ``with_epilogue``.
    with_out_gate: Override for ``out_gate``; ``None`` uses ``with_epilogue``.
    rms_2d: If ``True``, use ``[H, V]`` ``rms_scale``; else ``[V]``.
    log_alpha_scale: Multiplier for generated negative ``log_alpha`` values.
    norm_eps: Normalization epsilon for unit-norm queries/keys.
    distinct_k_hat: If ``True``, sample ``k_hat`` independently from ``k``.

  Returns:
    Populated ``MuirInputs`` instance.
  """
  k1, k2, k3, k4, k5, k6, k7, k8, k9 = jax.random.split(
      jax.random.PRNGKey(seed), 9
  )
  shape_k = (
      (batch, num_heads, seq_len, d_k)
      if head_major
      else (batch, seq_len, num_heads, d_k)
  )
  shape_v = (
      (batch, num_heads, seq_len, d_v)
      if head_major
      else (batch, seq_len, num_heads, d_v)
  )

  q_raw = jax.random.normal(k1, shape_k, dtype=jnp.float32)
  k_raw = jax.random.normal(k2, shape_k, dtype=jnp.float32)
  q_norm = q_raw * jax.lax.rsqrt(
      jnp.sum(jnp.square(q_raw), axis=-1, keepdims=True) + norm_eps
  )
  k_norm = k_raw * jax.lax.rsqrt(
      jnp.sum(jnp.square(k_raw), axis=-1, keepdims=True) + norm_eps
  )
  beta = _CONTRACTIVE_ERASURE_MAX * jax.nn.sigmoid(
      jax.random.normal(k3, shape_k, dtype=jnp.float32)
  )
  sqrt_beta = jnp.sqrt(beta)
  k_arr = (k_norm * sqrt_beta).astype(dtype)
  if distinct_k_hat:
    kh_raw = jax.random.normal(k9, shape_k, dtype=jnp.float32)
    kh_norm = kh_raw * jax.lax.rsqrt(
        jnp.sum(jnp.square(kh_raw), axis=-1, keepdims=True) + norm_eps
    )
    k_hat_arr = (kh_norm * sqrt_beta).astype(dtype)
  else:
    k_hat_arr = k_arr
  q_hat = (q_norm * _QUERY_GAIN_SCALE).astype(dtype)
  v_hat = (
      jax.random.normal(k4, shape_v, dtype=jnp.float32) * _VALUE_SCALE
  ).astype(dtype)
  log_alpha = (
      -jax.nn.softplus(jax.random.normal(k5, shape_k, dtype=jnp.float32))
      * log_alpha_scale
  )

  init_state = (
      jax.random.normal(k6, (batch, num_heads, d_k, d_v), dtype=jnp.float32)
      * _INIT_STATE_SCALE
      if with_init_state
      else None
  )
  use_rms = with_epilogue if with_rms_scale is None else with_rms_scale
  use_gate = with_epilogue if with_out_gate is None else with_out_gate
  if use_rms:
    rms_shape = (num_heads, d_v) if rms_2d else (d_v,)
    rms_scale = 1.0 + _RMS_SCALE_STD * jax.random.normal(
        k7, rms_shape, dtype=jnp.float32
    )
  else:
    rms_scale = None
  if use_gate:
    out_gate = (
        jax.random.normal(k8, shape_v, dtype=jnp.float32) * _VALUE_SCALE
    ).astype(dtype)
  else:
    out_gate = None

  return MuirInputs(
      q_hat=q_hat,
      k=k_arr,
      k_hat=k_hat_arr,
      v_hat=v_hat,
      log_alpha=log_alpha,
      init_state=init_state,
      rms_scale=rms_scale,
      out_gate=out_gate,
  )


def run_value_and_grad(
    fn: Callable[..., tuple[jax.Array, jax.Array | None]],
    inputs: MuirInputs,
    ct_out: jax.Array,
    ct_sf: jax.Array | None,
    *,
    head_major: bool = True,
    output_final_state: bool = True,
    **kwargs: Any,
) -> tuple[jax.Array, jax.Array | None, dict[str, jax.Array]]:
  """Runs JIT-compiled forward and random-cotangent linear-loss VJP.

  Uses a linear random-cotangent objective ``<out, ct_out> + <sf, ct_sf>`` so
  both implementations receive identical exact backward cotangents, isolating
  VJP accuracy rather than mixing forward error into the cotangent as a squared
  loss would.
  """
  diff_vals = inputs.to_diff_dict()

  def _loss(params: dict[str, jax.Array]):
    out, sf = fn(
        params["q_hat"],
        params["k"],
        params["k_hat"],
        params["v_hat"],
        params["log_alpha"],
        init_state=params.get("init_state"),
        output_final_state=output_final_state,
        rms_scale=params.get("rms_scale"),
        out_gate=params.get("out_gate"),
        head_major=head_major,
        **kwargs,
    )
    loss = jnp.sum(out.astype(jnp.float32) * ct_out)
    if sf is not None and ct_sf is not None:
      loss = loss + jnp.sum(sf.astype(jnp.float32) * ct_sf)
    return loss, (out, sf)

  (_, (out, sf)), grads = jax.jit(jax.value_and_grad(_loss, has_aux=True))(
      diff_vals
  )
  return out, sf, grads


class MuirAttentionTestBase(parameterized.TestCase):
  """Shared parity tests against ``reference.muir_sequential``."""

  op_fn: Callable[..., tuple[jax.Array, jax.Array | None]]
  default_chunk_size: int = 128

  def _check_parity(
      self,
      *,
      batch: int,
      num_heads: int,
      seq_len: int,
      d_k: int,
      d_v: int,
      dtype: jax.typing.DTypeLike,
      chunk_size: int | None = None,
      head_major: bool = True,
      with_init_state: bool = True,
      with_epilogue: bool = True,
      with_rms_scale: bool | None = None,
      with_out_gate: bool | None = None,
      rms_2d: bool = True,
      distinct_k_hat: bool = False,
      seed: int = 0,
      rtol_f32: float = 5e-5,
      rtol_bf16: float = 3e-2,
      op_kwargs: dict[str, Any] | None = None,
  ) -> None:
    inputs = make_muir_inputs(
        seed,
        batch,
        num_heads,
        seq_len,
        d_k,
        d_v,
        dtype,
        head_major=head_major,
        with_init_state=with_init_state,
        with_epilogue=with_epilogue,
        with_rms_scale=with_rms_scale,
        with_out_gate=with_out_gate,
        rms_2d=rms_2d,
        distinct_k_hat=distinct_k_hat,
    )
    # Random backward cotangents (kept separate from forward MuirInputs).
    ck1, ck2 = jax.random.split(jax.random.PRNGKey(seed + 100), 2)
    ct_out = jax.random.normal(ck1, inputs.v_hat.shape, dtype=jnp.float32)
    ct_sf = jax.random.normal(
        ck2, (batch, num_heads, d_k, d_v), dtype=jnp.float32
    )

    ref_out, ref_sf, ref_grads = run_value_and_grad(
        reference.muir_sequential,
        inputs,
        ct_out,
        ct_sf,
        head_major=head_major,
        output_final_state=True,
    )
    kwargs = {"chunk_size": chunk_size or self.default_chunk_size}
    if op_kwargs:
      kwargs.update(op_kwargs)
    out, sf, grads = run_value_and_grad(
        self.op_fn,
        inputs,
        ct_out,
        ct_sf,
        head_major=head_major,
        output_final_state=True,
        **kwargs,
    )
    tol = rtol_f32 if dtype == jnp.float32 else rtol_bf16
    assert_rel_close(out, ref_out, rtol=tol, name="out")
    assert sf is not None and ref_sf is not None
    assert_rel_close(sf, ref_sf, rtol=tol, name="s_final")
    for name in ref_grads:
      assert_rel_close(grads[name], ref_grads[name], rtol=tol, name=f"d_{name}")

  @parameterized.named_parameters(
      dict(
          testcase_name="f32_head_major_epilogue_2d",
          dtype=jnp.float32,
          head_major=True,
          with_epilogue=True,
          rms_2d=True,
      ),
      dict(
          testcase_name="bf16_head_major_epilogue_1d",
          dtype=jnp.bfloat16,
          head_major=True,
          with_epilogue=True,
          rms_2d=False,
      ),
      dict(
          testcase_name="f32_token_major_no_epilogue",
          dtype=jnp.float32,
          head_major=False,
          with_epilogue=False,
          rms_2d=False,
      ),
      dict(
          testcase_name="bf16_token_major_epilogue_2d",
          dtype=jnp.bfloat16,
          head_major=False,
          with_epilogue=True,
          rms_2d=True,
      ),
      dict(
          testcase_name="f32_head_major_rms_only",
          dtype=jnp.float32,
          head_major=True,
          with_epilogue=False,
          rms_2d=True,
          with_rms_scale=True,
          with_out_gate=False,
      ),
      dict(
          testcase_name="bf16_head_major_gate_only",
          dtype=jnp.bfloat16,
          head_major=True,
          with_epilogue=False,
          rms_2d=False,
          with_rms_scale=False,
          with_out_gate=True,
      ),
  )
  def test_forward_backward_parity(
      self,
      dtype: jax.typing.DTypeLike,
      head_major: bool,
      with_epilogue: bool,
      rms_2d: bool,
      with_rms_scale: bool | None = None,
      with_out_gate: bool | None = None,
  ):
    self._check_parity(
        batch=1,
        num_heads=2,
        seq_len=self.default_chunk_size * 2,
        d_k=32,
        d_v=32,
        dtype=dtype,
        head_major=head_major,
        with_init_state=True,
        with_epilogue=with_epilogue,
        with_rms_scale=with_rms_scale,
        with_out_gate=with_out_gate,
        rms_2d=rms_2d,
    )

  def test_distinct_k_and_k_hat(self):
    """Checks parity when write keys k and erase keys k_hat differ."""
    self._check_parity(
        batch=1,
        num_heads=2,
        seq_len=self.default_chunk_size,
        d_k=16,
        d_v=16,
        dtype=jnp.float32,
        with_init_state=True,
        with_epilogue=False,
        rms_2d=False,
        distinct_k_hat=True,
        seed=5,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="f32_head_major",
          dtype=jnp.float32,
          head_major=True,
      ),
      dict(
          testcase_name="bf16_token_major",
          dtype=jnp.bfloat16,
          head_major=False,
      ),
  )
  def test_unaligned_seq_len_and_rect_dims(
      self,
      dtype: jax.typing.DTypeLike,
      head_major: bool,
  ):
    self._check_parity(
        batch=1,
        num_heads=2,
        seq_len=self.default_chunk_size + 17,
        d_k=24,
        d_v=40,
        dtype=dtype,
        head_major=head_major,
        with_init_state=False,
        with_epilogue=True,
        rms_2d=True,
        seed=7,
    )

  def test_empty_sequence(self):
    inputs = make_muir_inputs(
        seed=3,
        batch=1,
        num_heads=2,
        seq_len=0,
        d_k=16,
        d_v=16,
        dtype=jnp.float32,
        with_init_state=True,
    )
    out, sf = self.op_fn(
        inputs.q_hat,
        inputs.k,
        inputs.k_hat,
        inputs.v_hat,
        inputs.log_alpha,
        init_state=inputs.init_state,
        output_final_state=True,
        chunk_size=self.default_chunk_size,
    )
    self.assertEqual(out.shape, (1, 2, 0, 16))
    assert sf is not None and inputs.init_state is not None
    assert_rel_close(sf, inputs.init_state, rtol=1e-6, name="empty_sf")

    out_no_sf, sf_none = self.op_fn(
        inputs.q_hat,
        inputs.k,
        inputs.k_hat,
        inputs.v_hat,
        inputs.log_alpha,
        init_state=inputs.init_state,
        output_final_state=False,
        chunk_size=self.default_chunk_size,
    )
    self.assertEqual(out_no_sf.shape, (1, 2, 0, 16))
    self.assertIsNone(sf_none)

  def test_log_alpha_zero_gradient_parity(self):
    """Verifies left-sided derivative at log_alpha == 0 matches sequential."""
    inputs = make_muir_inputs(
        seed=11,
        batch=1,
        num_heads=1,
        seq_len=self.default_chunk_size,
        d_k=16,
        d_v=16,
        dtype=jnp.float32,
        with_init_state=True,
    )
    inputs.log_alpha = jnp.zeros_like(inputs.log_alpha)
    ck1, ck2 = jax.random.split(jax.random.PRNGKey(111), 2)
    ct_out = jax.random.normal(ck1, inputs.v_hat.shape, dtype=jnp.float32)
    ct_sf = jax.random.normal(ck2, (1, 1, 16, 16), dtype=jnp.float32)

    ref_out, ref_sf, ref_grads = run_value_and_grad(
        reference.muir_sequential, inputs, ct_out, ct_sf
    )
    out, sf, grads = run_value_and_grad(
        self.op_fn, inputs, ct_out, ct_sf, chunk_size=self.default_chunk_size
    )
    assert_rel_close(out, ref_out, rtol=5e-5, name="zero_la_out")
    assert sf is not None and ref_sf is not None
    assert_rel_close(sf, ref_sf, rtol=5e-5, name="zero_la_sf")
    assert_rel_close(
        grads["log_alpha"],
        ref_grads["log_alpha"],
        rtol=5e-5,
        name="zero_la_dlog_alpha",
    )

  def test_extreme_decay_forward_and_gradients(self):
    """Checks forward and backward parity under extreme -150.0 decays."""
    inputs = make_muir_inputs(
        seed=19,
        batch=1,
        num_heads=1,
        seq_len=self.default_chunk_size,
        d_k=16,
        d_v=16,
        dtype=jnp.float32,
        with_init_state=True,
    )
    t_idx = jnp.arange(self.default_chunk_size)[None, None, :, None]
    d_idx = jnp.arange(16)[None, None, None, :]
    # Mix fast scratchpad (-150.0) and moderate decay channels.
    inputs.log_alpha = jnp.where(
        (d_idx < 4) & ((t_idx % 8) == 0), -150.0, inputs.log_alpha
    )
    ck1, ck2 = jax.random.split(jax.random.PRNGKey(119), 2)
    ct_out = jax.random.normal(ck1, inputs.v_hat.shape, dtype=jnp.float32)
    ct_sf = jax.random.normal(ck2, (1, 1, 16, 16), dtype=jnp.float32)

    ref_out, ref_sf, ref_grads = run_value_and_grad(
        reference.muir_sequential, inputs, ct_out, ct_sf
    )
    out, sf, grads = run_value_and_grad(
        self.op_fn, inputs, ct_out, ct_sf, chunk_size=self.default_chunk_size
    )
    assert_rel_close(out, ref_out, rtol=5e-4, name="extreme_out")
    assert sf is not None and ref_sf is not None
    assert_rel_close(sf, ref_sf, rtol=5e-4, name="extreme_sf")
    for name in ref_grads:
      assert_rel_close(
          grads[name], ref_grads[name], rtol=5e-4, name=f"extreme_d_{name}"
      )

  def test_log_alpha_neg_inf_and_positive_clamping(self):
    """Verifies -inf and positive log_alpha give finite outputs and grads."""
    inputs = make_muir_inputs(
        seed=23,
        batch=1,
        num_heads=1,
        seq_len=self.default_chunk_size,
        d_k=16,
        d_v=16,
        dtype=jnp.float32,
        with_init_state=True,
    )
    t_idx = jnp.arange(self.default_chunk_size)[None, None, :, None]
    log_a = jnp.where(t_idx == 10, -jnp.inf, inputs.log_alpha)
    log_a = jnp.where(t_idx == 20, 1.5, log_a)
    inputs.log_alpha = log_a
    ck1, ck2 = jax.random.split(jax.random.PRNGKey(123), 2)
    ct_out = jax.random.normal(ck1, inputs.v_hat.shape, dtype=jnp.float32)
    ct_sf = jax.random.normal(ck2, (1, 1, 16, 16), dtype=jnp.float32)

    ref_out, ref_sf, ref_grads = run_value_and_grad(
        reference.muir_sequential, inputs, ct_out, ct_sf
    )
    out, sf, grads = run_value_and_grad(
        self.op_fn, inputs, ct_out, ct_sf, chunk_size=self.default_chunk_size
    )
    assert_rel_close(out, ref_out, rtol=5e-4, name="clamp_out")
    assert sf is not None and ref_sf is not None
    assert_rel_close(sf, ref_sf, rtol=5e-4, name="clamp_sf")
    for name in ref_grads:
      assert_rel_close(
          grads[name], ref_grads[name], rtol=5e-4, name=f"clamp_d_{name}"
      )

  def test_bf16_long_retention_precision(self):
    """Verifies bf16 state retention does not snap near-1 decays to 1.0."""
    seq_len = 8192
    d_k = 16
    d_v = 16
    zeros = jnp.zeros((1, 1, seq_len, d_k), dtype=jnp.bfloat16)
    zeros_v = jnp.zeros((1, 1, seq_len, d_v), dtype=jnp.bfloat16)
    log_alpha = jnp.full((1, 1, seq_len, d_k), -2e-6, dtype=jnp.float32)
    s0 = jnp.ones((1, 1, d_k, d_v), dtype=jnp.float32)
    _, sf = self.op_fn(
        zeros,
        zeros,
        zeros,
        zeros_v,
        log_alpha,
        init_state=s0,
        output_final_state=True,
        chunk_size=256,
    )
    expected = jnp.exp(jnp.sum(log_alpha, axis=2))[..., None] * s0
    assert sf is not None
    # exp(8192 * -2e-6) ~= 0.98375; bf16 per-chunk retention would round to 1.0.
    assert_rel_close(sf, expected, rtol=1e-3, name="bf16_long_retention_sf")
