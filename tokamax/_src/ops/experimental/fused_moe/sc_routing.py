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
"""SparseCore Pallas kernels for fused_moe routing and combine glue."""

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
import jax.numpy as jnp
import numpy as np

_SC_MAX_CHUNK = 512


def supports_hbm4b_sc() -> bool:
  """Returns whether the active TPU supports HBM4B SparseCore DMA streams."""
  try:
    tpu_info = pltpu.get_tpu_info()
  except Exception:  # pylint: disable=broad-exception-caught
    # No TPU backend (e.g. CPU), so no SparseCore either.
    return False
  sc_info = tpu_info.sparse_core
  if sc_info is None:
    return False
  # TPU v8i shares 1 SC across 2 TCs and lacks HBM4B indirect stream.
  # TPU v8t has 2 SCs/chip (16 subcores each) and full HBM4B
  # support.
  if tpu_info.generation == 8 and sc_info.num_cores < 2:
    return False
  return tpu_info.generation >= 7


def _align_up(n: int, a: int) -> int:
  return ((n + a - 1) // a) * a


def _sc_chunk_and_steps(total: int, total_subcores: int, num_lanes: int):
  """Picks a lane-aligned VMEM chunk size and even split across subcores."""
  per_subcore = max(1, (total + total_subcores - 1) // total_subcores)
  chunk = min(_SC_MAX_CHUNK, _align_up(per_subcore, num_lanes))
  padded = _align_up(total, total_subcores * chunk)
  steps = padded // (total_subcores * chunk)
  return chunk, padded, steps


def _sc_tok_chunk_and_steps(
    n_tok: int, topk: int, total_subcores: int, num_lanes: int
):
  """Picks a lane-aligned token chunk so `tok_chunk * topk` is also lane-aligned."""
  max_groups = max(1, min(2, _SC_MAX_CHUNK // (num_lanes * max(1, topk))))
  max_tok_chunk = max_groups * num_lanes
  per_subcore = max(1, (n_tok + total_subcores - 1) // total_subcores)
  tok_chunk = min(max_tok_chunk, _align_up(per_subcore, num_lanes))
  n_tok_pad = _align_up(n_tok, total_subcores * tok_chunk)
  steps = n_tok_pad // (total_subcores * tok_chunk)
  return tok_chunk, n_tok_pad, steps


def _subcore_id(sc_info):
  """This vector subcore's linear index across all SparseCores."""
  return (
      lax.axis_index("core") * sc_info.num_subcores
      + lax.axis_index("subcore")
  )


def _vector_subcore_mesh():
  sc_info = pltpu.get_tpu_info().sparse_core
  assert sc_info is not None
  return plsc.VectorSubcoreMesh(
      core_axis_name="core",
      subcore_axis_name="subcore",
      num_cores=sc_info.num_cores,
      num_subcores=sc_info.num_subcores,
  ), sc_info


def sc_gather_scales(arrival_scales: jax.Array, scl: jax.Array) -> jax.Array:
  """Gathers per-row scales on SparseCore using 1D HBM4B indirect DMAs."""
  mesh, sc_info = _vector_subcore_mesh()
  total_subcores = sc_info.num_cores * sc_info.num_subcores
  out_shape = scl.shape
  flat_scales = arrival_scales.reshape(-1).astype(jnp.float32)
  flat_idx = scl.reshape(-1).astype(jnp.int32)
  n = flat_idx.size
  chunk, n_pad, steps = _sc_chunk_and_steps(
      n, total_subcores, sc_info.num_lanes
  )
  if n_pad != n:
    flat_idx = jnp.pad(flat_idx, (0, n_pad - n), constant_values=0)

  scales_ref = jax.new_ref(flat_scales, memory_space=pltpu.HBM)
  idx_ref = jax.new_ref(flat_idx, memory_space=pltpu.HBM)

  @pl.kernel(
      out_type=jax.ShapeDtypeStruct((n_pad,), jnp.float32),
      mesh=mesh,
      scratch_types=(
          pltpu.VMEM((chunk,), jnp.int32),
          pltpu.VMEM((chunk,), jnp.float32),
          pltpu.SemaphoreType.DMA((1,)),
      ),
      compiler_params=pltpu.CompilerParams(
          use_tc_tiling_on_sc=False,
          disable_bounds_checks=True,
      ),
      name="sc_gather_arrival_scales",
  )
  def gather_kernel(out_ref, idx_vmem, val_vmem, sems):
    sem = sems.at[0]
    sc_id = _subcore_id(sc_info)

    @pl.loop(0, steps)
    def _(step):
      base = (sc_id * steps + step) * chunk
      pltpu.async_copy(idx_ref.at[pl.ds(base, chunk)], idx_vmem, sem).wait()
      pltpu.async_copy(scales_ref.at[idx_vmem], val_vmem, sem).wait()
      pltpu.async_copy(val_vmem, out_ref.at[pl.ds(base, chunk)], sem).wait()

  return gather_kernel()[:n].reshape(out_shape)


def sc_build_slab_tables(
    slab_row: jax.Array,
    token_of_pair: jax.Array | None,
    scale_bits: jax.Array | None,
    *,
    token_len: int,
    scale_len: int | None,
    tok_pad_tail: int = 0,
    gather_lo: int | None = None,
    gather_hi: int | None = None,
    n_tok: int | None = None,
    topk: int | None = None,
) -> tuple[jax.Array, jax.Array | None]:
  """Builds token and optional scale slab tables on SparseCore with DMA filtering.

  When ``token_of_pair`` is ``None``, ``n_tok`` and ``topk`` must be provided;
  the kernel generates token indices in VMEM and, if ``scale_bits`` is set,
  gathers per-token scales directly from ``scale_bits`` of shape ``(n_tok,)``
  to avoid materializing ``[n_tok * topk]`` temporaries in HBM.

  Args:
    slab_row: [P] i32 slab row of each routed pair; rows >= ``token_len`` are
      off this shard and are skipped.
    token_of_pair: [P] i32 token number of each pair, or None to generate
      ``pair // topk`` in the kernel.
    scale_bits: activation row-scale bits, [P] i32 (or [n_tok] i32 when
      ``token_of_pair`` is None), or None for unquantized activations.
    token_len: length of the token table before ``tok_pad_tail``.
    scale_len: length of the scale table; required with ``scale_bits``.
    tok_pad_tail: zero rows appended to the token table.
    gather_lo: lower clip bound for token numbers, or None for no clip.
    gather_hi: upper clip bound for token numbers, or None for no clip.
    n_tok: number of tokens; required when ``token_of_pair`` is None.
    topk: routed pairs per token; required when ``token_of_pair`` is None.

  Returns:
    (token_table [token_len + tok_pad_tail] i32, scale_table [scale_len] i32
    or None). Rows no on-shard pair maps to are 0.
  """
  mesh, sc_info = _vector_subcore_mesh()
  total_subcores = sc_info.num_cores * sc_info.num_subcores
  p = slab_row.shape[0]
  in_kernel_tok = token_of_pair is None

  if in_kernel_tok:
    if n_tok is None or topk is None:
      raise ValueError(
          "n_tok and topk are required when token_of_pair is None."
      )
    num_lanes = sc_info.num_lanes
    tok_chunk, n_tok_pad, steps = _sc_tok_chunk_and_steps(
        n_tok, topk, total_subcores, num_lanes
    )
    k_groups = tok_chunk // num_lanes
    chunk = tok_chunk * topk
    p_pad = n_tok_pad * topk
    rel_tok = np.repeat(np.arange(tok_chunk, dtype=np.int32), topk)
  else:
    num_lanes = sc_info.num_lanes
    chunk, p_pad, steps = _sc_chunk_and_steps(p, total_subcores, num_lanes)
    tok_chunk = 0
    k_groups = 0
    rel_tok = None

  if p_pad != p:
    slab_row = jnp.pad(slab_row, (0, p_pad - p), constant_values=token_len)
    if not in_kernel_tok:
      token_of_pair = jnp.pad(token_of_pair, (0, p_pad - p), constant_values=0)
      if scale_bits is not None:
        scale_bits = jnp.pad(scale_bits, (0, p_pad - p), constant_values=0)
  if in_kernel_tok and scale_bits is not None and n_tok_pad != n_tok:
    scale_bits = jnp.pad(scale_bits, (0, n_tok_pad - n_tok), constant_values=0)

  tok_out_len = token_len + tok_pad_tail
  tok_out = jnp.zeros((tok_out_len,), jnp.int32)
  sr_ref = jax.new_ref(slab_row, memory_space=pltpu.HBM)
  tok_out_ref = jax.new_ref(tok_out, memory_space=pltpu.HBM)
  tv_ref = (
      None
      if in_kernel_tok
      else jax.new_ref(token_of_pair, memory_space=pltpu.HBM)
  )
  rel_tok_ref = (
      jax.new_ref(jnp.asarray(rel_tok), memory_space=pltpu.HBM)
      if in_kernel_tok
      else None
  )

  scratch = [
      pltpu.VMEM((chunk,), jnp.int32),  # idx_vmem
      pltpu.VMEM((chunk,), jnp.int32),  # tv_vmem
  ]
  if in_kernel_tok:
    scratch.append(pltpu.VMEM((chunk,), jnp.int32))  # rel_vmem
  if scale_bits is not None:
    assert scale_len is not None
    sc_out = jnp.zeros((scale_len,), jnp.int32)
    sb_ref = jax.new_ref(scale_bits, memory_space=pltpu.HBM)
    sc_out_ref = jax.new_ref(sc_out, memory_space=pltpu.HBM)
    scratch.append(pltpu.VMEM((chunk,), jnp.int32))  # sb_vmem
    if in_kernel_tok:
      scratch.append(pltpu.VMEM((tok_chunk,), jnp.int32))  # sb_tok_vmem
  else:
    sb_ref = None
    sc_out_ref = None
  scratch.append(pltpu.SemaphoreType.DMA((3,)))

  def _clip_tv(tv):
    if gather_lo is not None and gather_hi is not None:
      return jnp.clip(tv, jnp.int32(gather_lo), jnp.int32(gather_hi))
    return tv

  kernel_name = (
      "sc_build_slab_tables_quant"
      if scale_bits is not None
      else "sc_build_slab_tables_unquant"
  )

  @pl.kernel(
      mesh=mesh,
      scratch_types=tuple(scratch),
      compiler_params=pltpu.CompilerParams(
          use_tc_tiling_on_sc=False,
          disable_bounds_checks=True,
      ),
      name=kernel_name,
  )
  def scatter_kernel(*refs):
    idx_vmem, tv_vmem, *mid, sems = refs
    mid_it = iter(mid)
    rel_vmem = next(mid_it) if in_kernel_tok else None
    sb_vmem = next(mid_it) if sb_ref is not None else None
    sb_tok_vmem = (
        next(mid_it) if (in_kernel_tok and sb_ref is not None) else None
    )
    sem0, sem1, sem2 = sems.at[0], sems.at[1], sems.at[2]
    sc_id = _subcore_id(sc_info)
    if rel_vmem is not None:
      pltpu.async_copy(rel_tok_ref, rel_vmem, sem0).wait()

    @pl.loop(0, steps)
    def _(step):
      lin = sc_id * steps + step
      pair_base = lin * chunk
      r0 = pltpu.make_async_copy(
          sr_ref.at[pl.ds(pair_base, chunk)], idx_vmem, sem0
      )
      r0.start()
      if in_kernel_tok:
        tok_base = lin * tok_chunk
        if sb_ref is not None:
          r2 = pltpu.make_async_copy(
              sb_ref.at[pl.ds(tok_base, tok_chunk)], sb_tok_vmem, sem2
          )
          r2.start()
        else:
          r2 = None
        tv_raw = tok_base + rel_vmem[...]
        tv_vmem[...] = jnp.clip(tv_raw, jnp.int32(0), jnp.int32(n_tok - 1))
        r1 = None
      else:
        r1 = pltpu.make_async_copy(
            tv_ref.at[pl.ds(pair_base, chunk)], tv_vmem, sem1
        )
        r1.start()
        if sb_ref is not None:
          r2 = pltpu.make_async_copy(
              sb_ref.at[pl.ds(pair_base, chunk)], sb_vmem, sem2
          )
          r2.start()
        else:
          r2 = None

      r0.wait()
      sr = idx_vmem[...]
      idx_vmem[...] = jnp.where(sr < token_len, sr, jnp.int32(-1))
      if r1 is not None:
        r1.wait()
      if gather_lo is not None and gather_hi is not None and (
          not in_kernel_tok or gather_lo != 0 or gather_hi != n_tok - 1
      ):
        tv_vmem[...] = _clip_tv(tv_vmem[...])

      if sb_ref is not None:
        r2.wait()
        if in_kernel_tok:
          for g in range(k_groups):
            sb_vec = sb_tok_vmem.at[pl.ds(g * num_lanes, num_lanes)][...]
            g_tok_off = g * num_lanes
            for j in range(topk):
              off = (g * topk + j) * num_lanes
              idx_slice = rel_vmem.at[pl.ds(off, num_lanes)][...]
              if g_tok_off:
                idx_slice = idx_slice - jnp.int32(g_tok_off)
              sb_vmem.at[pl.ds(off, num_lanes)][...] = sb_vec[idx_slice]
        filtered = plsc.Indices(idx_vmem, ignored_value=-1)
        c1 = pltpu.make_async_copy(tv_vmem, tok_out_ref.at[filtered], sem0)
        c2 = pltpu.make_async_copy(sb_vmem, sc_out_ref.at[filtered], sem1)
        c1.start()
        c2.start()
        c1.wait()
        c2.wait()
      else:
        pltpu.async_copy(
            tv_vmem,
            tok_out_ref.at[plsc.Indices(idx_vmem, ignored_value=-1)],
            sem0,
        ).wait()

  scatter_kernel()
  return jax.freeze(tok_out_ref), (
      None if sc_out_ref is None else jax.freeze(sc_out_ref)
  )


def can_sc_route_slab_rows(block: int) -> bool:
  """Returns whether SparseCore can offload slab-row ranking for ``block``."""
  if not supports_hbm4b_sc():
    return False
  sc_info = pltpu.get_tpu_info().sparse_core
  assert sc_info is not None
  return block >= sc_info.num_lanes and block % sc_info.num_lanes == 0


def sc_lookup_pair_tables(
    blocks: jax.Array,
    table_a: jax.Array,
    table_b: jax.Array,
    add_rank: jax.Array,
    *,
    block: int,
    e_total: int,
) -> tuple[jax.Array, jax.Array]:
  """Gathers ``table_{a,b}[b, blocks[b, i]] + add_rank[b, i]`` on SparseCore."""
  if block <= 0 or (block & (block - 1)) != 0:
    raise ValueError(f"block={block} must be a positive power of two")
  block_shift = jnp.int32(block.bit_length() - 1)
  b_count = blocks.shape[0]
  n_pairs = blocks.size
  mesh, sc_info = _vector_subcore_mesh()
  num_lanes = sc_info.num_lanes
  total_subcores = sc_info.num_cores * sc_info.num_subcores
  chunk, n_pad, steps = _sc_chunk_and_steps(n_pairs, total_subcores, num_lanes)

  flat_eb = blocks.reshape(-1).astype(jnp.int32)
  flat_rk = add_rank.reshape(-1).astype(jnp.int32)
  if n_pad != n_pairs:
    flat_eb = jnp.pad(flat_eb, (0, n_pad - n_pairs), constant_values=0)
    flat_rk = jnp.pad(flat_rk, (0, n_pad - n_pairs), constant_values=0)

  flat_ta = table_a.reshape(-1).astype(jnp.int32)
  flat_tb = table_b.reshape(-1).astype(jnp.int32)

  eb_ref = jax.new_ref(flat_eb, memory_space=pltpu.HBM)
  rk_ref = jax.new_ref(flat_rk, memory_space=pltpu.HBM)
  ta_ref = jax.new_ref(flat_ta, memory_space=pltpu.HBM)
  tb_ref = jax.new_ref(flat_tb, memory_space=pltpu.HBM)

  @pl.kernel(
      out_type=(
          jax.ShapeDtypeStruct((n_pad,), jnp.int32),
          jax.ShapeDtypeStruct((n_pad,), jnp.int32),
      ),
      mesh=mesh,
      scratch_types=(
          pltpu.VMEM((chunk,), jnp.int32),
          pltpu.VMEM((chunk,), jnp.int32),
          pltpu.VMEM((chunk,), jnp.int32),
          pltpu.VMEM((chunk,), jnp.int32),
          pltpu.VMEM((chunk,), jnp.int32),
          pltpu.SemaphoreType.DMA((3,)),
      ),
      compiler_params=pltpu.CompilerParams(
          use_tc_tiling_on_sc=False,
          disable_bounds_checks=True,
      ),
      name="sc_lookup_pair_tables",
  )
  def lookup_kernel(
      oa_ref,
      ob_ref,
      eb_vmem,
      rk_vmem,
      idx_vmem,
      pa_vmem,
      pb_vmem,
      sems,
  ):
    sem0, sem1, sem2 = sems.at[0], sems.at[1], sems.at[2]
    sc_id = _subcore_id(sc_info)
    lane_off = jnp.arange(num_lanes, dtype=jnp.int32)

    @pl.loop(0, steps)
    def _(step):
      base = (sc_id * steps + step) * chunk
      r0 = pltpu.make_async_copy(eb_ref.at[pl.ds(base, chunk)], eb_vmem, sem0)
      r1 = pltpu.make_async_copy(rk_ref.at[pl.ds(base, chunk)], rk_vmem, sem1)
      r0.start()
      r1.start()
      r0.wait()
      for c_off in range(0, chunk, num_lanes):
        sl = pl.ds(c_off, num_lanes)
        b_vec = jnp.minimum(
            jnp.right_shift(base + jnp.int32(c_off) + lane_off, block_shift),
            jnp.int32(b_count - 1),
        )
        eb_clamped = jnp.clip(
            eb_vmem.at[sl][...], jnp.int32(0), jnp.int32(e_total - 1)
        )
        idx_vmem.at[sl][...] = b_vec * jnp.int32(e_total) + eb_clamped
      g0 = pltpu.make_async_copy(ta_ref.at[idx_vmem], pa_vmem, sem0)
      g1 = pltpu.make_async_copy(tb_ref.at[idx_vmem], pb_vmem, sem2)
      g0.start()
      g1.start()
      r1.wait()
      g0.wait()
      pa_vmem[...] = pa_vmem[...] + rk_vmem[...]
      w0 = pltpu.make_async_copy(pa_vmem, oa_ref.at[pl.ds(base, chunk)], sem0)
      w0.start()
      g1.wait()
      pb_vmem[...] = pb_vmem[...] + rk_vmem[...]
      w1 = pltpu.make_async_copy(pb_vmem, ob_ref.at[pl.ds(base, chunk)], sem1)
      w1.start()
      w0.wait()
      w1.wait()

  out_a, out_b = lookup_kernel()  # pylint: disable=unpacking-non-sequence
  return out_a[:n_pairs], out_b[:n_pairs]


def _pick_block_tile(n_blocks: int, total_subcores: int) -> int:
  for t in (8, 4, 2):
    if n_blocks >= t * total_subcores:
      return t
  return 1


def sc_local_block_hist(
    expert_blocks: jax.Array, first: jax.Array, *, g_local: int
) -> jax.Array:
  """Counts pairs per ``(block, local_expert)`` for experts ``[first, first + g_local)``."""
  n_blocks, block = expert_blocks.shape
  mesh, sc_info = _vector_subcore_mesh()
  num_lanes = sc_info.num_lanes
  if block < num_lanes or block % num_lanes != 0:
    raise ValueError(
        f"block={block} must be a positive multiple of num_lanes={num_lanes}"
    )
  total_subcores = sc_info.num_cores * sc_info.num_subcores
  b_tile = _pick_block_tile(n_blocks, total_subcores)
  n_blocks_pad = _align_up(n_blocks, total_subcores * b_tile)
  steps = n_blocks_pad // (total_subcores * b_tile)
  g_pad = _align_up(g_local, num_lanes)

  eb_in = expert_blocks.astype(jnp.int32)
  if n_blocks_pad != n_blocks:
    eb_in = jnp.pad(
        eb_in, ((0, n_blocks_pad - n_blocks), (0, 0)), constant_values=-1
    )
  eb_flat = eb_in.reshape(-1)
  first_arr = jnp.full((num_lanes,), jnp.asarray(first, jnp.int32), jnp.int32)

  eb_ref = jax.new_ref(eb_flat, memory_space=pltpu.HBM)
  first_ref = jax.new_ref(first_arr, memory_space=pltpu.HBM)

  @pl.kernel(
      out_type=jax.ShapeDtypeStruct((n_blocks_pad * g_pad,), jnp.int32),
      mesh=mesh,
      scratch_types=(
          pltpu.VMEM((b_tile * block,), jnp.int32),
          pltpu.VMEM((b_tile * g_pad,), jnp.int32),
          pltpu.VMEM((num_lanes,), jnp.int32),
          pltpu.SemaphoreType.DMA((1,)),
      ),
      compiler_params=pltpu.CompilerParams(
          use_tc_tiling_on_sc=False,
          disable_bounds_checks=True,
      ),
      name="sc_local_block_hist",
  )
  def hist_kernel(hist_out_ref, eb_vmem, hist_vmem, first_vmem, sems):
    sem = sems.at[0]
    sc_id = _subcore_id(sc_info)
    pltpu.async_copy(first_ref, first_vmem, sem).wait()
    first_vec = first_vmem[...]

    @pl.loop(0, steps)
    def _(step):
      lin_blk = (sc_id * steps + step) * b_tile
      pltpu.async_copy(
          eb_ref.at[pl.ds(lin_blk * block, b_tile * block)], eb_vmem, sem
      ).wait()

      for h_off in range(0, b_tile * g_pad, num_lanes):
        hist_vmem.at[pl.ds(h_off, num_lanes)][...] = jnp.zeros(
            (num_lanes,), jnp.int32
        )

      @pl.loop(0, b_tile)
      def _(t):
        blk_off = t * block
        hist_off = jnp.int32(t * g_pad)
        for c_off in range(0, block, num_lanes):
          sl = pl.ds(pl.multiple_of(blk_off + c_off, num_lanes), num_lanes)
          e = eb_vmem.at[sl][...]
          rel = e - first_vec
          on_me = (rel >= 0) & (rel < g_local)
          safe_rel = jnp.where(on_me, rel, 0) + hist_off
          in_cnt, last_mask = plsc.scan_count(safe_rel, mask=on_me)
          plsc.addupdate_scatter(
              hist_vmem, [safe_rel], in_cnt, mask=on_me & last_mask
          )

      pltpu.async_copy(
          hist_vmem,
          hist_out_ref.at[pl.ds(lin_blk * g_pad, b_tile * g_pad)],
          sem,
      ).wait()

  out = hist_kernel().reshape(n_blocks_pad, g_pad)
  return out[:n_blocks, :g_local]


def sc_slab_rows_from_block_base(
    expert_blocks: jax.Array,
    block_base: jax.Array,
    first: jax.Array,
    *,
    g_local: int,
    sentinel: int,
    b_tile: int | None = None,
    use_pl_loop: bool = True,
) -> jax.Array:
  """Resolves per-pair shard slab rows from per-block bases on SparseCore."""
  n_blocks, block = expert_blocks.shape
  mesh, sc_info = _vector_subcore_mesh()
  num_lanes = sc_info.num_lanes
  if block < num_lanes or block % num_lanes != 0:
    raise ValueError(
        f"block={block} must be a positive multiple of num_lanes={num_lanes}"
    )
  total_subcores = sc_info.num_cores * sc_info.num_subcores
  if b_tile is None:
    b_tile = _pick_block_tile(n_blocks, total_subcores)
  n_blocks_pad = _align_up(n_blocks, total_subcores * b_tile)
  steps = n_blocks_pad // (total_subcores * b_tile)
  g_pad = _align_up(g_local, num_lanes)

  eb_in = expert_blocks.astype(jnp.int32)
  bb_in = block_base.astype(jnp.int32)
  if n_blocks_pad != n_blocks or g_pad != g_local:
    if n_blocks_pad != n_blocks:
      eb_in = jnp.pad(
          eb_in, ((0, n_blocks_pad - n_blocks), (0, 0)), constant_values=-1
      )
    bb_in = jnp.pad(
        bb_in,
        ((0, n_blocks_pad - n_blocks), (0, g_pad - g_local)),
        constant_values=0,
    )

  eb_flat = eb_in.reshape(-1)
  bb_flat = bb_in.reshape(-1)
  first_arr = jnp.full((num_lanes,), jnp.asarray(first, jnp.int32), jnp.int32)
  sent_arr = jnp.full((num_lanes,), jnp.int32(sentinel), jnp.int32)

  eb_ref = jax.new_ref(eb_flat, memory_space=pltpu.HBM)
  bb_ref = jax.new_ref(bb_flat, memory_space=pltpu.HBM)
  first_ref = jax.new_ref(first_arr, memory_space=pltpu.HBM)
  sent_ref = jax.new_ref(sent_arr, memory_space=pltpu.HBM)

  @pl.kernel(
      out_type=jax.ShapeDtypeStruct((n_blocks_pad * block,), jnp.int32),
      mesh=mesh,
      scratch_types=(
          pltpu.VMEM((b_tile * block,), jnp.int32),
          pltpu.VMEM((b_tile * g_pad,), jnp.int32),
          pltpu.VMEM((b_tile * block,), jnp.int32),
          pltpu.VMEM((num_lanes,), jnp.int32),
          pltpu.VMEM((num_lanes,), jnp.int32),
          pltpu.SemaphoreType.DMA((2,)),
      ),
      compiler_params=pltpu.CompilerParams(
          use_tc_tiling_on_sc=False,
          disable_bounds_checks=True,
      ),
      name="sc_slab_rows_from_block_base",
  )
  def slab_rows_kernel(
      row_out_ref, eb_vmem, bb_vmem, out_vmem, first_vmem, sent_vmem, sems
  ):
    sem0, sem1 = sems.at[0], sems.at[1]
    sc_id = _subcore_id(sc_info)
    c0 = pltpu.make_async_copy(first_ref, first_vmem, sem0)
    c1 = pltpu.make_async_copy(sent_ref, sent_vmem, sem1)
    c0.start()
    c1.start()
    c0.wait()
    c1.wait()
    first_vec = first_vmem[...]
    sent_vec = sent_vmem[...]

    @pl.loop(0, steps)
    def _(step):
      lin_blk = (sc_id * steps + step) * b_tile
      r0 = pltpu.make_async_copy(
          eb_ref.at[pl.ds(lin_blk * block, b_tile * block)], eb_vmem, sem0
      )
      r1 = pltpu.make_async_copy(
          bb_ref.at[pl.ds(lin_blk * g_pad, b_tile * g_pad)], bb_vmem, sem1
      )
      r0.start()
      r1.start()
      r0.wait()
      r1.wait()

      def _process_one_block(t):
        blk_off = t * block
        base_off = jnp.int32(t * g_pad)
        for c_off in range(0, block, num_lanes):
          sl_off = (
              pl.multiple_of(blk_off + c_off, num_lanes)
              if use_pl_loop
              else blk_off + c_off
          )
          sl = pl.ds(sl_off, num_lanes)
          e = eb_vmem.at[sl][...]
          rel = e - first_vec
          on_me = (rel >= 0) & (rel < g_local)
          safe_rel = jnp.where(on_me, rel, 0) + base_off
          in_cnt, last_mask = plsc.scan_count(safe_rel, mask=on_me)
          base_row = plsc.load_gather(bb_vmem, [safe_rel], mask=on_me)
          out_vmem.at[sl][...] = jnp.where(
              on_me, base_row + in_cnt - 1, sent_vec
          )
          if c_off + num_lanes < block:
            plsc.addupdate_scatter(
                bb_vmem, [safe_rel], in_cnt, mask=on_me & last_mask
            )

      if use_pl_loop:
        pl.loop(0, b_tile)(_process_one_block)
      else:
        for t in range(b_tile):
          _process_one_block(t)

      pltpu.async_copy(
          out_vmem,
          row_out_ref.at[pl.ds(lin_blk * block, b_tile * block)],
          sem0,
      ).wait()

  return slab_rows_kernel()[: n_blocks * block]
