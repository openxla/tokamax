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
import dataclasses
from typing import Any

from absl.testing import absltest
import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_hlo


@dataclasses.dataclass(frozen=True)
class _FakeOpcode:
  name: str


@dataclasses.dataclass(frozen=True)
class _FakeInstruction:
  name: str
  opcode: _FakeOpcode
  text: str = ""

  def to_string(self) -> str:
    return self.text


class _FakeComputation:

  def __init__(self, insts: list[_FakeInstruction], root: _FakeInstruction):
    self._insts = insts
    self._root = root

  def instructions(self) -> list[_FakeInstruction]:
    return self._insts

  def root_instruction(self) -> _FakeInstruction:
    return self._root


class _FakeModule:

  def __init__(self, comps: list[_FakeComputation]):
    self._comps = comps

  def computations(self) -> list[_FakeComputation]:
    return self._comps


class _StubCompiled:

  def runtime_executable(self) -> Any:
    return None


def _module_with_insts(*insts: _FakeInstruction) -> _FakeModule:
  return _FakeModule([_FakeComputation(list(insts), insts[-1])])


class HelperHloUnitTest(absltest.TestCase):

  def test_hlo_modules_and_instructions(self):
    helper_hlo.skip_unless_supported(self)
    compiled = (
        jax.jit(lambda x: x + 1).lower(jax.ShapeDtypeStruct((4,), jnp.float32))
    ).compile()
    modules = helper_hlo.hlo_modules(compiled)
    self.assertLen(modules, 1)
    entries = helper_hlo.instructions(modules)
    opcodes = {inst.opcode.name for inst, _ in entries}
    roots = [inst for inst, is_root in entries if is_root]
    self.assertIn("kAdd", opcodes)
    self.assertNotEmpty(roots)

  def test_hlo_modules_raises_on_none(self):
    stub: Any = _StubCompiled()
    with self.assertRaisesRegex(ValueError, "Expected compiled runtime"):
      helper_hlo.hlo_modules(stub)

  def test_output_shape(self):
    inst = _FakeInstruction(
        name="x",
        opcode=_FakeOpcode("kGetTupleElement"),
        text=(
            "%x = bf16[8,1,2,128]{3,2,1,0:T(2,128)S(1)}"
            " get-tuple-element(%m), index=4"
        ),
    )
    self.assertEqual(
        helper_hlo.output_shape(inst), "bf16[8,1,2,128]{3,2,1,0:T(2,128)S(1)}"
    )

  def test_extract_tpu_custom_call_vmem_bytes(self):
    copy = _FakeInstruction(
        name="copy.0",
        opcode=_FakeOpcode("kCopy"),
        text='backend_config={"used_scoped_memory_configs":[{"memory_space":"1","size":"999"}]}',
    )
    call_1 = _FakeInstruction(
        name="routing_gmm.1",
        opcode=_FakeOpcode("kCustomCall"),
        text=(
            'custom_call_target="tpu_custom_call", '
            'backend_config={"used_scoped_memory_configs":'
            '[{"memory_space":"0","size":"4096"},'
            '{"memory_space":"1","size":"1048576"}]}'
        ),
    )
    call_2 = _FakeInstruction(
        name="routing_gmm.2",
        opcode=_FakeOpcode("kCustomCall"),
        text=(
            'custom_call_target="tpu_custom_call", '
            'backend_config={"used_scoped_memory_configs":'
            '[{"memory_space":"1","size":"4096"},'
            '{"memory_space":"1","size":"8192"}]}'
        ),
    )
    call_no_vmem = _FakeInstruction(
        name="routing_gmm.3",
        opcode=_FakeOpcode("kCustomCall"),
        text=(
            'custom_call_target="tpu_custom_call", '
            'backend_config={"used_scoped_memory_configs":'
            '[{"memory_space":"0","size":"4096"}]}'
        ),
    )
    self.assertEqual(
        helper_hlo.extract_tpu_custom_call_vmem_bytes(
            [_module_with_insts(copy, call_1, call_2, call_no_vmem)]
        ),
        [
            ("routing_gmm.1", 1048576),
            ("routing_gmm.2", 12288),
            ("routing_gmm.3", 0),
        ],
    )

  def test_extract_tpu_custom_call_vmem_bytes_empty_and_missing(self):
    param = _FakeInstruction(name="p0", opcode=_FakeOpcode("kParameter"))
    self.assertEqual(
        helper_hlo.extract_tpu_custom_call_vmem_bytes(
            [_module_with_insts(param)]
        ),
        [],
    )

    missing_cfg = _FakeInstruction(
        name="a",
        opcode=_FakeOpcode("kCustomCall"),
        text='custom_call_target="tpu_custom_call"',
    )
    with self.assertRaisesRegex(ValueError, "Missing used_scoped_memory"):
      helper_hlo.extract_tpu_custom_call_vmem_bytes(
          [_module_with_insts(missing_cfg)]
      )


if __name__ == "__main__":
  absltest.main()
