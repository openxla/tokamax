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

import functools

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.causal_conv1d_gated_delta_rule import compute_conv1d
from tokamax._src.ops.causal_conv1d_gated_delta_rule import compute_gdn
from tokamax._src.ops.causal_conv1d_gated_delta_rule import compute_kda
from tokamax._src.ops.causal_conv1d_gated_delta_rule import config
from tokamax._src.ops.causal_conv1d_gated_delta_rule import memory_ref
from tokamax._src.ops.causal_conv1d_gated_delta_rule import metadata
from tokamax._src.ops.causal_conv1d_gated_delta_rule import tiling
from tokamax._src.ops.causal_conv1d_gated_delta_rule import vmem_ldst


def inner_kernel(
    step: pltpu.PipelineStep,
    # Inputs.
    qkv_slot_ref: jax.Ref,  # [seq, chunk, 1, dim_size]
    b_slot_ref: jax.Ref,  # [seq, chunk, 1, num_v_heads]
    a_slot_ref: jax.Ref,  # [seq, chunk, 1, num_v_heads]
    conv_state_in_slot_ref: jax.Ref,  # [seq, 1, prev_kernel_size, 1, dim_size]
    recurrent_in_slot_ref: jax.Ref,  # [seq, 1, num_v_heads, kq_head, v_head]
    # Outputs.
    out_slot_ref: jax.Array,  # [seq, chunk, num_v_heads, v_head]
    conv_state_out_slot_ref: jax.Ref,  # [seq, window, prev_kernel_size, 1, dim]
    recurrent_out_slot_ref: jax.Ref,  # [seq, window, num_v_heads, kq, v]
    # Scratches.
    metadata_ref: memory_ref.MetadataRef,
    weights_ref: memory_ref.WeightRefs,
    carry_conv_scratch_ref: jax.Ref | None,
    carry_recurrent_scratch_ref: jax.Ref | None,
    *,
    cfg: config.GDNConfig,
    p_id: jax.Array | None = None,
) -> None:
  """Orchestrates computation of Conv1D and GDN for a single tile.

  This kernel acts as a facade adhering to strict separation of concerns. It
  operates VMEM reference without knowledge on DMA logic. Furthermore, the
  kernel invokes vmem_ldst to pre-processes data needed for compute and
  invokes compute_conv1d and compute_gdn for actual compute.

  Args:
    step: Current pipeline step.
    qkv_slot_ref: qkv VMEM ref that stores data loaded from HBM.
    b_slot_ref: b VMEM ref that stores data loaded from HBM.
    a_slot_ref: a VMEM ref that stores data loaded from HBM.
    conv_state_in_slot_ref: Convolution state VMEM ref loaded from HBM.
    recurrent_in_slot_ref: Recurrent state VMEM ref loaded from HBM.
    out_slot_ref: Output VMEM ref that will be used for VMEM to HBM write.
    conv_state_out_slot_ref: Convolution state VMEM ref written to HBM.
    recurrent_out_slot_ref: Recurrent state VMEM ref written to HBM.
    metadata_ref: Metadata reference containing grid and sequence mappings.
    weights_ref: Weight references for Conv1D and GDN in VMEM.
    carry_conv_scratch_ref: Optional VMEM scratch reference for inter-tile
      convolution carry.
    carry_recurrent_scratch_ref: Optional VMEM scratch reference for inter-tile
      recurrent state carry.
    cfg: GDN configuration object.
    p_id: Optional explicit tile index. Communication-fused outer kernels pass
      their global compute-tile index because their surrounding pipeline owns
      the Pallas program id.
  """

  if p_id is None:
    p_id = step.index[0]

  # Prepare states.
  real_sizes, prev_conv, prev_recurrent = vmem_ldst.load_and_select_states(
      metadata_ref=metadata_ref,
      p_id=p_id,
      conv_state_in_slot_ref=conv_state_in_slot_ref,
      recurrent_in_slot_ref=recurrent_in_slot_ref,
      carry_conv_scratch_ref=carry_conv_scratch_ref,
      carry_recurrent_scratch_ref=carry_recurrent_scratch_ref,
      cfg=cfg,
  )

  # Step 1: Conv1D.
  # NOTE: Conv1D requires performing sliding window where inputs are slided
  # across rows. If typical 2D layout was used, multiple rows are stored in a
  # single register which necessitate costly shuffling for every sliding.
  # Therefore, it is extremely important to leverage compact layout that
  # ensures 1 register only stores data from 1 row.
  qkv_in_compact = qkv_slot_ref[...].astype(jnp.float32)
  qkv_in_compact = jnp.concat([prev_conv, qkv_in_compact], axis=1)

  # Prepare conv1d weights.
  conv_weight = weights_ref.conv.weight[...].astype(jnp.float32)
  conv_bias = None
  if weights_ref.conv.bias is not None:
    conv_bias = weights_ref.conv.bias[...].astype(jnp.float32)

  qkv_out_compact, new_conv_state = compute_conv1d.causal_conv1d(
      real_sizes=real_sizes,
      lhs=qkv_in_compact,
      conv_weight=conv_weight,
      conv_bias=conv_bias,
      cfg=cfg,
  )

  conv_state_out_slot_ref[...] = new_conv_state.astype(
      conv_state_out_slot_ref.dtype
  )
  if carry_conv_scratch_ref is not None:
    # The next tile resumes from the state after this tile's last token,
    # which is the final checkpoint.
    carry_conv_scratch_ref[...] = new_conv_state[:, -1]

  # Apply activation function.
  qkv_out_compact = jax.nn.silu(qkv_out_compact)
  if cfg.is_kda and cfg.window_size > 1:
    # The one-token decode kernel stores the post-SiLU activation in the model
    # activation dtype before promoting it for the recurrent math. Preserve that
    # numerical contract for a fused verify window; otherwise its target logits
    # can drift solely because the KDA window keeps this intermediate in fp32.
    qkv_out_compact = qkv_out_compact.astype(cfg.dtypes.act_out).astype(
        jnp.float32
    )

  # Step 2: GDN.

  # Prepare gdn weights.
  if cfg.is_kda:
    # KDA reshapes these per (head, channel) rather than padding out to
    # a lane multiple over heads.
    a_log = weights_ref.gdn.a_log[...]
    dt_bias = weights_ref.gdn.dt_bias[...]
  else:
    padding_size = cfg.aligned_num_v_heads - cfg.num_v_heads
    a_log = jnp.pad(weights_ref.gdn.a_log[...], ((0, padding_size)))
    dt_bias = jnp.pad(weights_ref.gdn.dt_bias[...], ((0, padding_size)))

  # NOTE: Ideally, we want to move this branching logic into gdn.py. However,
  # load_activation_as_compact and load_activation_as_large leverages vmem ldst.
  # Passing refs into gdn.py breaks strict separation of concerns.
  if cfg.use_recurrent:
    recurrent_fn = (
        compute_kda.recurrent_kda if cfg.is_kda else compute_gdn.recurrent_gdn
    )
    q_compact, k_compact, v_compact, b_compact, a_compact = (
        vmem_ldst.load_activation_as_compact(
            qkv_vreg=qkv_out_compact,
            qkv_vmem_ref=qkv_slot_ref,
            b_vmem_ref=b_slot_ref,
            a_vmem_ref=a_slot_ref,
            cfgs=cfg,
        )
    )

    out, new_recurrent_state = recurrent_fn(
        q_compact=q_compact,
        k_compact=k_compact,
        v_compact=v_compact,
        b_compact=b_compact,
        a_compact=a_compact,
        state_prev=prev_recurrent,
        a_log=a_log,
        dt_bias=dt_bias,
        cfg=cfg,
        real_sizes=real_sizes,
    )

  else:
    if cfg.is_kda:
      chunked_fn = compute_kda.chunked_kda
    else:
      chunked_fn = functools.partial(
          compute_gdn.chunked_gdn,
          roll_fn=pltpu.roll,
          num_sublanes=pltpu.get_tpu_info().num_sublanes,
      )
    q_large, k_large, v_large, b_large, a_large = (
        vmem_ldst.load_activation_as_large(
            qkv_vreg=qkv_out_compact,
            qkv_vmem_ref=qkv_slot_ref,
            b_vmem_ref=b_slot_ref,
            a_vmem_ref=a_slot_ref,
            cfgs=cfg,
        )
    )

    out, new_recurrent_state = chunked_fn(
        q_large=q_large,
        k_large=k_large,
        v_large=v_large,
        b_large=b_large,
        a_large=a_large,
        state_prev=prev_recurrent,
        a_log=a_log,
        dt_bias=dt_bias,
        cfg=cfg,
        real_sizes=real_sizes,
    )

  # Store output and recurrent to vmem.
  out_slot_ref[...] = out.astype(out_slot_ref.dtype)
  # Round to the state dtype, then pack into the uint32 window.
  recurrent_out_slot_ref[...] = pltpu.bitcast(
      new_recurrent_state.astype(cfg.dtypes.recurrent_state), jnp.uint32
  )

  if carry_recurrent_scratch_ref is not None:
    carry_recurrent_scratch_ref[...] = new_recurrent_state[:, -1]


def outer_kernel(
    # Inputs.
    metadata_ref: memory_ref.MetadataRef,
    qkv_ref: jax.Array,
    b_ref: jax.Array,
    a_ref: jax.Array,
    states_ref: jax.Array | tuple[jax.Array, jax.Array],
    _: jax.Array,
    weights_ref: memory_ref.WeightRefs,
    # Outputs.
    out_ref: jax.Array,
    states_out_ref: jax.Array | tuple[jax.Array, jax.Array],
    # Scratches.
    carry_conv_scratch_ref: jax.Array | None,
    carry_recurrent_scratch_ref: jax.Array | None,
    *,
    cfg: config.GDNConfig,
) -> None:
  """Setup memory allocations and emit pipeline for running inner_kernel."""

  (
      qkv_alloc,
      b_alloc,
      a_alloc,
      conv_in_alloc,
      recurrent_in_alloc,
      out_alloc,
      conv_out_alloc,
      recurrent_out_alloc,
  ) = memory_ref.create_allocs(
      metadata_ref=metadata_ref,
      qkv_ref=qkv_ref,
      b_ref=b_ref,
      a_ref=a_ref,
      out_ref=out_ref,
      cfg=cfg,
  )

  num_tiles = metadata_ref.num_tiles[...]

  pipeline_func = pltpu.emit_pipeline(
      body=functools.partial(
          inner_kernel,
          cfg=cfg,
      ),
      grid=(num_tiles,),
      in_specs=(
          qkv_alloc.spec,
          b_alloc.spec,
          a_alloc.spec,
          conv_in_alloc.spec,
          recurrent_in_alloc.spec,
      ),
      out_specs=(
          out_alloc.spec,
          conv_out_alloc.spec,
          recurrent_out_alloc.spec,
      ),
      _explicit_indices=True,
  )

  if isinstance(states_ref, tuple) and isinstance(states_out_ref, tuple):
    conv_state_ref, recurrent_state_ref = states_ref
    conv_state_out_ref, recurrent_state_out_ref = states_out_ref
  else:
    conv_state_ref = recurrent_state_ref = states_ref
    conv_state_out_ref = recurrent_state_out_ref = states_out_ref

  @pl.with_scoped(
      allocations=(
          qkv_alloc,
          b_alloc,
          a_alloc,
          conv_in_alloc,
          recurrent_in_alloc,
          out_alloc,
          conv_out_alloc,
          recurrent_out_alloc,
      ),
  )
  def _run(allocations):
    pipeline_func(
        qkv_ref,
        b_ref,
        a_ref,
        conv_state_ref,
        recurrent_state_ref,
        out_ref,
        conv_state_out_ref,
        recurrent_state_out_ref,
        scratches=(
            metadata_ref,
            weights_ref,
            carry_conv_scratch_ref,
            carry_recurrent_scratch_ref,
        ),
        allocations=allocations,
    )

  _run()


@jax.jit(
    donate_argnames=("states",),
    static_argnames=(
        "n_kq",
        "n_v",
        "d_k",
        "d_v",
        "kernel_size",
        "num_spec_tokens",
        "decode_tile_size",
        "mixed_tile_size",
        "max_mixed_tile_size",
        "zero_initialize_out",
        "compute_precision",
        "recurrent_dtype",
        "conv_dtype",
        "attention_mode",
        "gate_lower_bound",
        "kernel_act_dtype",
        "kernel_conv_weight_dtype",
    ),
)
def fused_conv1d_gdn(
    qkv: jax.Array,  # [batch_size, n_kq * d_k * 2 + n_v * d_v = dim_size]
    b: jax.Array,  # [batch_size, n_v]
    a: jax.Array,  # [batch_size, n_v]; [batch_size, n_v * d_k] for KDA
    states: (
        jax.Array | tuple[jax.Array, jax.Array]
    ),  # [num_blocks, total_granules, 1, num_lanes * packing] or
    # ([num_seqs + 1, kernel_size - 1, dim_size], [num_seqs + 1, nv, dk, dv])
    conv_weight: jax.Array,  # [kernel_size - 1, dim_size]
    conv_bias: jax.Array | None,  # [dim_size]
    a_log: jax.Array,  # [n_v]
    dt_bias: jax.Array,  # [n_v] for GDN, [n_v, d_k] for KDA
    query_start_loc: jax.Array,  # [num_seqs + 1]
    state_indices: jax.Array,  # [num_seqs]
    distribution: jax.Array,  # [3]
    seq_lens: jax.Array,  # [num_seqs]
    read_state_indices: jax.Array | None = None,  # [num_seqs]
    read_offsets: jax.Array | None = None,  # [num_seqs]
    ckpt_indices: jax.Array | None = None,  # [num_seqs, num_spec_tokens + 1]
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    attention_mode: config.AttentionMode = config.AttentionMode.GDN,
    gate_lower_bound: float | None = None,
    num_spec_tokens: int = 0,
    zero_initialize_out: bool = True,
    compute_precision: jnp.dtype = jnp.float32.dtype,
    recurrent_dtype: jnp.dtype | None = None,
    conv_dtype: jnp.dtype | None = None,
    kernel_act_dtype: jnp.dtype = jnp.float32.dtype,
    kernel_conv_weight_dtype: jnp.dtype = jnp.float32.dtype,
    decode_tile_size: int | None = None,
    mixed_tile_size: int | None = None,
    max_mixed_tile_size: int | None = None,
) -> tuple[jax.Array | tuple[jax.Array, jax.Array], jax.Array]:
  """Perform conv1d and gdn in a single fused kernel.

  Args:
    qkv: Mixed query, key, value input tensor of shape [batch_size, dim_size],
      where `dim_size = n_kq * d_k * 2 + n_v * d_v`.
    b: b tensor (for beta) of shape [batch_size, n_v].
    a: a tensor (for g) of shape [batch_size, n_v].
    states: Either a unified state pool tensor of shape [num_blocks,
      total_granules, 1, num_lanes * packing] containing both recurrent and
      convolution states, or a tuple `(conv_state, recurrent_state)` of shape
      `([num_seqs + 1, kernel_size - 1, dim_size], [num_seqs + 1, n_v, d_k,
      d_v])`.
    conv_weight: Convolution weight tensor of shape [kernel_size - 1, dim_size].
    conv_bias: Optional convolution bias tensor of shape [dim_size].
    a_log: a_log tensor of shape [n_v].
    dt_bias: dt_bias tensor of shape [n_v]; [n_v, d_k] under KDA, whose gate is
      per-channel. Kept 2D rather than flattened because the KDA path reshapes
      it to broadcast over (head, channel), and Mosaic rejects that shape cast
      from a flat vector ("infer-vector-layout: unsupported shape cast").
    query_start_loc: Start locations of sequences of shape [num_seqs + 1].
    state_indices: Indices mapping sequences to state cache slots of shape
      [num_seqs]. With speculative decoding these are the *base* slots of
      per-request groups of `num_spec_tokens + 1` consecutive slots.
    distribution: Tensor of shape [3] int32 — [decode_end, prefill_end,
      mixed_end]. With `num_spec_tokens > 0`, the first segment holds
      speculative verify windows of up to `num_spec_tokens + 1` tokens rather
      than 1-token decodes.
    seq_lens: Sequence lengths for each sequence of shape [num_seqs].
    read_state_indices: Optional tensor of shape [num_seqs] mapping sequences to
      the state slot to read initial state from. Equal to `state_indices` when
      prefix caching is off. Mamba prefix caching ("align" mode) resumes from
      the cached state block of the previous block boundary. Defaults to
      `state_indices`.
    read_offsets: Optional [num_seqs] int32 — per-sequence state read offset
      (num_accepted - 1 from the last verify step). Windowed sequences read
      their initial state from `read_state_indices[s] + read_offsets[s]` (or
      `ckpt_indices[s, read_offsets[s]]`) and write one checkpoint per window
      position to `state_indices[s] + t` (or `ckpt_indices[s, t]`). Required
      when `num_spec_tokens > 0`.
    ckpt_indices: Optional [num_seqs, num_spec_tokens + 1] int32 — per-sequence,
      per-checkpoint state slot indices. When None, checkpoints are addressed as
      contiguous offsets from `read_state_indices` / `state_indices`.
    n_kq: Number of key/query heads.
    n_v: Number of value heads.
    d_k: Key/query dimension.
    d_v: Value dimension.
    kernel_size: Convolution kernel size.
    attention_mode: `GDN` for the per-head scalar gate, `KDA` for the
      per-channel one. Selects which compute path runs.
    gate_lower_bound: KDA only, and must be negative. `None` gives the unbounded
      gate `-exp(A_log) * softplus(g + dt_bias)` (Kimi-Linear-48B); a negative
      float gives the bounded `gate_lower_bound * sigmoid(exp(A_log) * (g +
      dt_bias))`. The two are different functions of the same weights, so a
      mismatch with the model's KDA config silently changes the decay.
    num_spec_tokens: Number of speculative draft tokens (0 gives the plain
      1-token-per-sequence decode path).
    zero_initialize_out: Whether to zero-initialize the output buffer before
      executing non-batched sequences.
    compute_precision: Computation precision dtype.
    recurrent_dtype: Recurrent state dtype when `states` is a unified pool.
    conv_dtype: Convolution state dtype when `states` is a unified pool.
    kernel_act_dtype: Dtype qkv, b and a are cast to before the kernel.
    kernel_conv_weight_dtype: Dtype conv_weight and conv_bias are cast to before
      the kernel.
    decode_tile_size: Tile size along sequence dimension for decode sequences.
    mixed_tile_size: Tile size along token/chunk dimension for prefill/mixed
      sequences.

  Returns:
    new_states: Updated unified state pool or `(new_conv_state,
      new_recurrent_state)` tuple.
    out: Fused output tensor.
  """
  is_shared = isinstance(states, jax.Array)
  if is_shared:
    assert conv_dtype is not None
    assert recurrent_dtype is not None
    state_packing = 4 // states.dtype.itemsize
    assert states.shape[-2] == state_packing
  else:
    conv_dtype = states[0].dtype
    recurrent_dtype = states[1].dtype

  if conv_dtype != jnp.float32:
    raise NotImplementedError(f"Unsupported conv_dtype: {conv_dtype}")
  if recurrent_dtype not in (jnp.float32, jnp.bfloat16):
    raise NotImplementedError(f"Unsupported recurrent_dtype: {recurrent_dtype}")

  # TODO: Support bf16
  act_in_dtype = qkv.dtype
  act_out_dtype = qkv.dtype
  assert a.dtype == b.dtype == qkv.dtype == act_in_dtype

  if jnp.dtype(kernel_act_dtype) != jnp.float32:
    raise ValueError(
        "kernel_act_dtype must be float32; got "
        f"{jnp.dtype(kernel_act_dtype).name}."
    )

  qkv = qkv.astype(kernel_act_dtype)
  b = b.astype(kernel_act_dtype)
  a = a.astype(kernel_act_dtype)

  # Step 1: Validate inputs.
  is_kda = attention_mode == config.AttentionMode.KDA
  if gate_lower_bound is not None:
    if not is_kda:
      raise ValueError(
          "gate_lower_bound only applies to KDA; got "
          f"attention_mode={attention_mode}."
      )
    # The chunked solve needs every causal exponent g_r - g_t to stay
    # non-positive, which `gate_lower_bound * sigmoid(.)` only satisfies
    # for a negative bound.
    if gate_lower_bound >= 0:
      raise ValueError(
          "gate_lower_bound must be negative (it bounds a log-decay); "
          f"got {gate_lower_bound}. A non-negative bound makes the gate "
          "increase along the chunk, which this kernel does not support."
      )

  num_seqs = state_indices.size
  batch_size, dim = qkv.shape
  assert conv_weight.shape == (dim, 1, kernel_size)
  if conv_bias is not None:
    assert conv_bias.shape == (dim,)
  assert query_start_loc.shape == (num_seqs + 1,)
  assert state_indices.shape == (num_seqs,)
  assert distribution.shape == (3,)
  if num_spec_tokens > 0:
    assert (
        read_offsets is not None
    ), "read_offsets is required when num_spec_tokens > 0"
  if read_offsets is None:
    read_offsets = jnp.zeros((num_seqs,), dtype=jnp.int32)
  assert read_offsets.shape == (num_seqs,)
  read_offsets = read_offsets.astype(jnp.int32)
  if read_state_indices is None:
    read_state_indices = state_indices
  assert read_state_indices.shape == (num_seqs,)
  read_state_indices = read_state_indices.astype(state_indices.dtype)
  if ckpt_indices is not None:
    assert ckpt_indices.shape == (num_seqs, num_spec_tokens + 1)
    ckpt_indices = ckpt_indices.astype(jnp.int32)

  # Step 2: Compute tile sizes and pad/reshape activations.
  num_lanes = pltpu.get_tpu_info().num_lanes
  packing = 4 // act_in_dtype.itemsize
  padded_batch_size = pl.cdiv(batch_size, packing) * packing
  conv_state_dim_size = dim
  window_size = num_spec_tokens + 1
  decode_vmem_limit_bytes = config.GDNConfig.get_vmem_limit_bytes(window_size)
  mixed_vmem_limit_bytes = config.GDNConfig.get_vmem_limit_bytes()
  decode_tile_size, mixed_tile_size = tiling.get_tile_sizes(
      batch_size=batch_size,
      num_seqs=num_seqs,
      padded_batch_size=padded_batch_size,
      n_kq=n_kq,
      n_v=n_v,
      d_k=d_k,
      d_v=d_v,
      kernel_size=kernel_size,
      conv_state_dim_size=conv_state_dim_size,
      act_out_dtype=act_out_dtype,
      recurrent_state_dtype=recurrent_dtype,
      num_lanes=num_lanes,
      decode_vmem_limit_bytes=decode_vmem_limit_bytes,
      mixed_vmem_limit_bytes=mixed_vmem_limit_bytes,
      window_size=window_size,
      decode_tile_size=decode_tile_size,
      mixed_tile_size=mixed_tile_size,
      attention_mode=attention_mode,
      max_mixed_tile_size=max_mixed_tile_size,
  )

  aligned_num_v_heads = tiling.align_to(n_v, num_lanes)

  batch_padding_size = padded_batch_size - batch_size
  num_v_padding_size = aligned_num_v_heads - n_v
  # KDA's gate carries d_k channels per value head, so it pads out to a
  # lane multiple of n_v * d_k rather than of n_v.
  gate_dim = n_v * d_k if is_kda else n_v
  gate_padding_size = tiling.align_to(gate_dim, num_lanes) - gate_dim
  qkv = jnp.pad(qkv, ((0, batch_padding_size), (0, 0)))
  b = jnp.pad(b, ((0, batch_padding_size), (0, num_v_padding_size)))
  a = jnp.pad(a, ((0, batch_padding_size), (0, gate_padding_size)))

  qkv = qkv.reshape(padded_batch_size, 1, -1)
  b = b.reshape(padded_batch_size, 1, -1)
  a = a.reshape(padded_batch_size, 1, -1)

  # Step 3: States and weights pre-processing.
  # To eliminate runtime cost, this logic can be moved into model loading
  conv_state_shape = None
  recurrent_state_shape = None
  if not is_shared:
    conv_state, recurrent_state = states
    conv_state_shape = conv_state.shape
    conv_state = conv_state.reshape(-1, kernel_size - 1, 1, dim)
    if jnp.dtype(recurrent_dtype) == jnp.bfloat16:
      # Pack d_k pairs into a size-2 2nd-minor axis so HBM uses (2, 128) tiling
      # and granule_view's uint32 bitcast lands on a (1, 128) tile.
      recurrent_state_shape = recurrent_state.shape
      recurrent_state = recurrent_state.reshape(-1, n_v * (d_k // 2), 2, d_v)
    states = (conv_state, recurrent_state)
  conv_weight = conv_weight.swapaxes(0, 2).astype(kernel_conv_weight_dtype)
  if conv_bias is not None:
    conv_bias = conv_bias.astype(kernel_conv_weight_dtype)

  # Step 4: Wrap inputs for the kernel.
  conv_weights = memory_ref.ConvWeightsRef(weight=conv_weight, bias=conv_bias)
  gdn_weights = memory_ref.GDNWeightsRef(a_log=a_log, dt_bias=dt_bias)
  weights = memory_ref.WeightRefs(conv=conv_weights, gdn=gdn_weights)

  # Step 5: Create specs.
  smem_spec = pl.BlockSpec(memory_space=pltpu.SMEM)
  vmem_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
  hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
  weights_spec = jax.tree.map(lambda _: vmem_spec, weights)

  def make_cfg(mode: config.GDNMode) -> tuple[config.GDNConfig, int]:
    if mode == config.GDNMode.PER_SEQ:
      tile_size = mixed_tile_size
      # Prefill / mixed sequences keep a single state checkpoint.
      window_size = 1
      vmem_limit_bytes = mixed_vmem_limit_bytes
    else:
      tile_size = decode_tile_size
      window_size = num_spec_tokens + 1
      vmem_limit_bytes = decode_vmem_limit_bytes

    cfg = config.GDNConfig(
        mode=mode,
        batch_size=padded_batch_size,
        kernel_size=kernel_size,
        tile_size=tile_size,
        window_size=window_size,
        is_shared=is_shared,
        dim_size=dim,
        num_kq_heads=n_kq,
        num_v_heads=n_v,
        kq_head_dim=d_k,
        v_head_dim=d_v,
        attention_mode=attention_mode,
        gate_lower_bound=gate_lower_bound,
        dtypes=config.Dtypes(
            act_in=qkv.dtype,
            act_out=act_out_dtype,
            compute=compute_precision,
            recurrent_state=recurrent_dtype,
            conv_state=conv_dtype,
        ),
    )
    return cfg, vmem_limit_bytes

  # Step 6: Hoist phase metadata preprocessing outside `lax.switch` so XLA
  # HloCSE deduplicates it across layers while skipping inactive phases.
  has_batched = distribution[0] > 0
  has_per_seq = distribution[-1] > distribution[0]
  batched_cfg, batched_vmem_limit_bytes = make_cfg(config.GDNMode.BATCHED)
  per_seq_cfg, per_seq_vmem_limit_bytes = make_cfg(config.GDNMode.PER_SEQ)

  def _compute_batched_metadata() -> memory_ref.MetadataRef:
    return metadata.compute_batched_seq_metadata(
        cfg=batched_cfg,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        state_indices=state_indices,
        read_offsets=read_offsets,
        end_seq=distribution[0],
        read_indices=read_state_indices,
        ckpt_indices=ckpt_indices,
    )

  def _compute_per_seq_metadata() -> memory_ref.MetadataRef:
    return metadata.compute_per_seq_metadata(
        cfg=per_seq_cfg,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        state_indices=state_indices,
        start_seq=distribution[0],
        end_seq=distribution[-1],
        read_indices=read_state_indices,
        read_offsets=read_offsets,
        ckpt_indices=ckpt_indices,
    )

  batched_meta_struct = jax.eval_shape(_compute_batched_metadata)
  per_seq_meta_struct = jax.eval_shape(_compute_per_seq_metadata)
  batched_metadata = jax.lax.cond(
      has_batched,
      _compute_batched_metadata,
      lambda: jax.tree.map(jnp.zeros_like, batched_meta_struct),
  )
  per_seq_metadata = jax.lax.cond(
      has_per_seq,
      _compute_per_seq_metadata,
      lambda: jax.tree.map(jnp.zeros_like, per_seq_meta_struct),
  )

  def call_kernel(
      in_states: jax.Array | tuple[jax.Array, jax.Array],
      in_act: jax.Array | None,
      mode: config.GDNMode,
      *,
      zero_init: bool,
  ) -> tuple[jax.Array, jax.Array | tuple[jax.Array, jax.Array]]:
    if mode == config.GDNMode.PER_SEQ:
      cfg = per_seq_cfg
      vmem_limit_bytes = per_seq_vmem_limit_bytes
      metadata_obj = per_seq_metadata
    else:
      cfg = batched_cfg
      vmem_limit_bytes = batched_vmem_limit_bytes
      metadata_obj = batched_metadata

    metadata_spec = jax.tree.map(lambda _: smem_spec, metadata_obj)
    states_spec = jax.tree.map(lambda _: hbm_spec, in_states)

    # Step 7: Handle case where write needs to be done in existing out.
    in_out_spec = None
    out_shape = cfg.get_out_shape()
    if is_shared:
      input_output_aliases = {len(metadata_obj) + 3: 1}
      in_act_idx = len(metadata_obj) + 4
    else:
      input_output_aliases = {
          len(metadata_obj) + 3: 1,
          len(metadata_obj) + 4: 2,
      }
      in_act_idx = len(metadata_obj) + 5

    if in_act is None and zero_init:
      in_act = jnp.zeros_like(out_shape)
    if in_act is not None:
      out_shape = in_act
      in_out_spec = hbm_spec
      input_output_aliases[in_act_idx] = 0

    return pl.pallas_call(
        functools.partial(outer_kernel, cfg=cfg),
        out_shape=(out_shape, in_states),
        in_specs=(
            metadata_spec,
            hbm_spec,
            hbm_spec,
            hbm_spec,
            states_spec,
            in_out_spec,
            weights_spec,
        ),
        out_specs=(hbm_spec, states_spec),
        scratch_shapes=cfg.get_scratch_shape_dict(),
        input_output_aliases=input_output_aliases,
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        name=cfg.get_kernel_name(),
        metadata=cfg.get_metadata(),  # pyrefly: ignore[bad-argument-type]
    )(
        metadata_obj,
        qkv,
        b,
        a,
        in_states,
        in_act,
        weights,
    )

  # Dispatch only active phases while threading `states` as the explicit
  # `lax.switch` operand so buffer donation aliases `states` with zero copies.
  clamped_end = jnp.clip(distribution[2], 0, num_seqs)
  active_tokens = query_start_loc[clamped_end]
  full_batch = (
      (distribution[0] >= 0)
      & (query_start_loc[0] == 0)
      & (active_tokens == batch_size)
  )
  out_shape_struct = jax.ShapeDtypeStruct(
      (padded_batch_size, n_v, d_v),
      act_out_dtype,
  )

  def _run_empty(in_states):
    return jnp.zeros_like(out_shape_struct), in_states

  def _run_both(in_states):
    out_act, mid_states = call_kernel(
        in_states,
        None,
        config.GDNMode.BATCHED,
        zero_init=zero_initialize_out,
    )
    return call_kernel(
        mid_states, out_act, config.GDNMode.PER_SEQ, zero_init=False
    )

  if zero_initialize_out:
    branch_idx = jnp.where(
        has_batched,
        jnp.where(has_per_seq, 5, jnp.where(full_batch, 1, 2)),
        jnp.where(has_per_seq, jnp.where(full_batch, 3, 4), 0),
    )
    branches = (
        _run_empty,
        lambda in_states: call_kernel(
            in_states, None, config.GDNMode.BATCHED, zero_init=False
        ),
        lambda in_states: call_kernel(
            in_states, None, config.GDNMode.BATCHED, zero_init=True
        ),
        lambda in_states: call_kernel(
            in_states, None, config.GDNMode.PER_SEQ, zero_init=False
        ),
        lambda in_states: call_kernel(
            in_states, None, config.GDNMode.PER_SEQ, zero_init=True
        ),
        _run_both,
    )
  else:
    branch_idx = jnp.where(
        has_batched,
        jnp.where(has_per_seq, 3, 1),
        jnp.where(has_per_seq, 2, 0),
    )
    branches = (
        _run_empty,
        lambda in_states: call_kernel(
            in_states, None, config.GDNMode.BATCHED, zero_init=False
        ),
        lambda in_states: call_kernel(
            in_states, None, config.GDNMode.PER_SEQ, zero_init=False
        ),
        _run_both,
    )

  out_act, out_states = jax.lax.switch(branch_idx, branches, states)

  out_act = out_act.reshape(padded_batch_size, -1)[:batch_size]
  if not is_shared:
    assert isinstance(out_states, tuple)
    out_conv_state, out_recurrent_state = out_states
    out_conv_state = out_conv_state.reshape(conv_state_shape)
    if recurrent_state_shape is not None:
      out_recurrent_state = out_recurrent_state.reshape(recurrent_state_shape)
    out_states = (out_conv_state, out_recurrent_state)

  return out_states, out_act
