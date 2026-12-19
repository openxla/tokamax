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
"""CPU-only AOT compilation and validation tests for input_pack."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
from jax.experimental import topologies
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import layout_util
from tokamax._src.ops.experimental.routing_moe.common import out_format as out_format_lib
from tokamax._src.ops.experimental.routing_moe.common import spec as spec_lib
from tokamax._src.ops.experimental.routing_moe.pack import config as pack_config
from tokamax._src.ops.experimental.routing_moe.pack import kernel
from tokamax._src.ops.experimental.routing_moe.pack import plan as pack_plan
from tokamax._src.ops.experimental.routing_moe.pack import spec as pack_spec_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_hlo

jax.config.parse_flags_with_absl()


def _tpu_device(topology_name: str = "tpu7x=1x1x1") -> jax.Device:
  """Returns a single abstract TPU device for AOT lowering."""
  return topologies.get_topology_desc(topology_name, platform="tpu").devices[0]


def _tpu_shape_dtype_struct(
    shape: tuple[int, ...],
    dtype: jax.typing.DTypeLike,
    device: jax.Device,
) -> jax.ShapeDtypeStruct:
  """Returns a `ShapeDtypeStruct` placed on `device`."""
  return jax.ShapeDtypeStruct(
      shape, dtype, sharding=sharding.SingleDeviceSharding(device)
  )


def _resolve_config(
    batch_size: int,
    dim_size: int,
    in_dtype: jax.typing.DTypeLike,
    out_format: out_format_lib.ActivationFormat | None,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> pack_config.InputPackConfig:
  resolved_format = out_format_lib.ResolvedActivationFormat.create(
      out_format,
      default_dtype=in_dtype,
      default_quant=out_format_lib.ResolvedSubchannel(
          block_size=out_format_lib.tile_size
      ),
  )
  pack_spec = pack_spec_lib.InputPackSpec.create(
      batch_size=batch_size,
      dim_size=dim_size,
      in_dtype=in_dtype,
      out_format=resolved_format,
  )
  resolved_plan = pack_plan.ResolvedInputPackPlan.create(
      None, spec=pack_spec, tpu_info=tpu_info
  )
  return pack_config.InputPackConfig.create(
      spec=pack_spec, plan=resolved_plan, tpu_info=tpu_info
  )


class InputPackAotTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    backend = jax.default_backend()
    if backend not in ("cpu", "tpu"):
      self.skipTest(
          f"TPU AOT compilation is not supported on {backend} backend."
      )

  @parameterized.product(
      batch_size=[100, 257, 768, 1000, 1024],
      dtype=[jnp.bfloat16, jnp.float32, jnp.int8, jnp.float8_e4m3fn],
  )
  def test_input_pack_has_no_extra_hbm_copies(
      self, batch_size: int, dtype: jax.typing.DTypeLike
  ):
    helper_hlo.skip_unless_supported(self)
    # With the input in XLA's default layout (e.g. a jit parameter), the
    # compiled module should only contain the Pallas kernel, without
    # pad/slice/copy ops that would move the input or output through HBM an
    # extra time.
    device = _tpu_device()
    x = _tpu_shape_dtype_struct((batch_size, 1024), dtype, device)
    mesh = sharding.Mesh([device], ("x",))
    with jax.set_mesh(mesh):
      compiled = (
          jax.jit(lambda arr: kernel.input_pack(arr).data).lower(x).compile()
      )
    modules = helper_hlo.hlo_modules(compiled)
    opcodes = {inst.opcode.name for inst, _ in helper_hlo.instructions(modules)}
    for op in ("kPad", "kSlice", "kCopy", "kCopyStart"):
      self.assertNotIn(
          op, opcodes, msg=f"Unexpected `{op}` in:\n{compiled.as_text()}"
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="bf16_4096_tpu7x",
          batch_size=1024,
          dim_size=4096,
          in_dtype=jnp.bfloat16,
          quantize=False,
          topology_name="tpu7x=1x1x1",
      ),
      dict(
          testcase_name="f32_large_dim_16384_tpu7x",
          batch_size=1024,
          dim_size=16384,
          in_dtype=jnp.float32,
          quantize=False,
          topology_name="tpu7x=1x1x1",
      ),
      dict(
          testcase_name="quantized_bf16_to_fp8_tpu7x",
          batch_size=1024,
          dim_size=4096,
          in_dtype=jnp.bfloat16,
          quantize=True,
          topology_name="tpu7x=1x1x1",
      ),
      dict(
          testcase_name="bf16_4096_tpu8t",
          batch_size=1024,
          dim_size=4096,
          in_dtype=jnp.bfloat16,
          quantize=False,
          topology_name="tpu8t=1x1x1",
      ),
  )
  def test_aot_vmem_estimate_matches_compiled_usage(
      self,
      batch_size: int,
      dim_size: int,
      in_dtype: jax.typing.DTypeLike,
      quantize: bool,
      topology_name: str,
  ):
    helper_hlo.skip_unless_supported(self)
    try:
      device = _tpu_device(topology_name)
    except jax.errors.JaxRuntimeError as e:
      if "Invalid TPU external name" not in str(e):
        raise
      self.skipTest(f"{topology_name} is not supported by this TPU runtime.")

    out_format = None
    if quantize:
      out_format = out_format_lib.ActivationFormat(
          dtype=jnp.float8_e4m3fn, quant=out_format_lib.auto_quant
      )

    x = _tpu_shape_dtype_struct((batch_size, dim_size), in_dtype, device)
    mesh = sharding.Mesh([device], ("x",))
    with jax.set_mesh(mesh):
      cfg = _resolve_config(
          batch_size,
          dim_size,
          in_dtype,
          out_format,
          extended_tpu_info.get_extended_tpu_info(),
      )
      compiled = (
          jax.jit(lambda arr: kernel.input_pack(arr, out_format).data)
          .lower(x)
          .compile()
      )

    vmem_bytes_tuple = helper_hlo.extract_tpu_custom_call_vmem_bytes(
        helper_hlo.hlo_modules(compiled)
    )
    self.assertLen(vmem_bytes_tuple, 1)
    hlo_name, measured_bytes = vmem_bytes_tuple[0]
    self.assertStartsWith(hlo_name, cfg.kernel_name)
    estimated_bytes = pack_plan.scratch_vmem_bytes(
        cfg.spec,
        tile_rows=cfg.plan.tile_rows,
        num_buffers=cfg.plan.num_buffers,
        tpu_info=cfg.tpu_info,
    )
    self.assertBetween(
        estimated_bytes,
        measured_bytes * 0.85,
        measured_bytes * 1.15,
        msg=f"{cfg.kernel_name}: est={estimated_bytes} meas={measured_bytes}",
    )
    self.assertLessEqual(measured_bytes, cfg.plan.vmem_limit_bytes)

  def test_input_pack_rejects_unaligned_quant_block_size(self):
    device = _tpu_device()
    x = _tpu_shape_dtype_struct((32, 1024), jnp.bfloat16, device)
    out_format = out_format_lib.ActivationFormat(
        dtype=jnp.float8_e4m3fn,
        quant=out_format_lib.Subchannel(block_size=64),
    )
    with jax.set_mesh(sharding.Mesh([device], ("x",))):
      with self.assertRaisesRegex(NotImplementedError, "multiple of num_lanes"):
        kernel.input_pack.lower(x, out_format)

  def test_activation_spec_sub_row_quant_col_size(self):
    packing = layout_util.get_packing(jnp.dtype(jnp.float8_e4m3fn))
    # Subchannel allows non-dividing block sizes and packs 128 scales per chunk.
    single_chunk = spec_lib.ActivationSpec(
        row_size=16,
        col_size=2048,
        dtype=jnp.dtype(jnp.float8_e4m3fn),
        quant=spec_lib.SubchannelQuantSpec(
            block_size=300,
            is_replicated_scale=False,
            scale_dtype=jnp.dtype(jnp.float32),
        ),
    )
    self.assertEqual(single_chunk.quant_col_size, 128 * packing)

    two_chunks = spec_lib.ActivationSpec(
        row_size=16,
        col_size=2048,
        dtype=jnp.dtype(jnp.float8_e4m3fn),
        quant=spec_lib.SubchannelQuantSpec(
            block_size=12,
            is_replicated_scale=False,
            scale_dtype=jnp.dtype(jnp.float32),
        ),
    )
    self.assertEqual(two_chunks.quant_col_size, 2 * 128 * packing)

    # Lane-strided sub-row quantization embeds one scale chunk per block.
    lane_strided = spec_lib.ActivationSpec(
        row_size=16,
        col_size=2048,
        dtype=jnp.dtype(jnp.float8_e4m3fn),
        quant=spec_lib.LaneStridedQuantSpec(block_col_size=512),
    )
    self.assertEqual(lane_strided.quant_col_size, 4 * 128 * packing)
    self.assertEqual(lane_strided.num_scale_chunks, 4)

    with self.assertRaisesRegex(ValueError, "compact chunk width"):
      spec_lib.ActivationSpec(
          row_size=16,
          col_size=2048,
          dtype=jnp.dtype(jnp.float8_e4m3fn),
          quant=spec_lib.LaneStridedQuantSpec(block_col_size=256),
      )

  def test_input_pack_invalid_shapes_raise_value_error(self):
    device = _tpu_device()
    with jax.set_mesh(sharding.Mesh([device], ("x",))):
      with self.assertRaisesRegex(ValueError, "Expected 2D input"):
        kernel.input_pack.lower(
            _tpu_shape_dtype_struct((16, 16, 256), jnp.bfloat16, device)
        )
      with self.assertRaisesRegex(
          ValueError, "must be divisible by num_lanes"
      ):
        kernel.input_pack.lower(
            _tpu_shape_dtype_struct((32, 64), jnp.bfloat16, device)
        )
      with self.assertRaisesRegex(
          ValueError, "must be a positive multiple of sublane_size"
      ):
        kernel.input_pack.lower(
            _tpu_shape_dtype_struct((64, 1024), jnp.bfloat16, device),
            plan=pack_plan.InputPackPlan(tile_rows=10),
        )
      with self.assertRaisesRegex(ValueError, "num_buffers.*must be positive"):
        kernel.input_pack.lower(
            _tpu_shape_dtype_struct((64, 1024), jnp.bfloat16, device),
            plan=pack_plan.InputPackPlan(num_buffers=0),
        )


if __name__ == "__main__":
  absltest.main()
