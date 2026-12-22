# Copyright (C) Unitary Foundation
#
# This source code is licensed under the GPL license (v3) found in the
# LICENSE file in the root directory of this source tree.

"""Tests for string programs passed directly to ``Executor``."""

from collections.abc import Sequence

import cirq
import pytest

from mitiq.executor.executor import Executor

QASM_PROGRAM = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\nh q[0];'


def _qasm_program(as_qasm_type: bool) -> str:
    if not as_qasm_type:
        return QASM_PROGRAM

    pytest.importorskip("openqasm3.ast")
    from mitiq.typing import QasmStringType

    return QasmStringType(QASM_PROGRAM)


def _executor(seen: list[object], batched: bool):
    if batched:

        def execute(circuits: Sequence[object]) -> list[float]:
            seen.extend(circuits)
            return [1.0] * len(circuits)

    else:

        def execute(circuit: object) -> float:
            seen.append(circuit)
            return 1.0

    return execute


@pytest.mark.parametrize("as_qasm_type", [False, True], ids=["str", "qasm"])
@pytest.mark.parametrize("batched", [False, True], ids=["serial", "batched"])
def test_run_treats_single_qasm_string_as_one_program(
    as_qasm_type: bool, batched: bool
) -> None:
    program = _qasm_program(as_qasm_type)
    seen: list[object] = []

    executor = Executor(_executor(seen, batched))

    assert executor.run(program) == [1.0]
    assert executor.run([program]) == [1.0]
    assert seen == [program, program]
    assert executor.executed_circuits == [program, program]


@pytest.mark.parametrize("as_qasm_type", [False, True], ids=["str", "qasm"])
@pytest.mark.parametrize("batched", [False, True], ids=["serial", "batched"])
def test_evaluate_accepts_single_qasm_string(
    as_qasm_type: bool, batched: bool
) -> None:
    program = _qasm_program(as_qasm_type)
    seen: list[object] = []

    executor = Executor(_executor(seen, batched))

    assert executor.evaluate(program) == [1.0]
    assert seen == [program]


@pytest.mark.parametrize("batched", [False, True], ids=["serial", "batched"])
def test_run_keeps_program_sequences_as_sequences(batched: bool) -> None:
    programs = [QASM_PROGRAM, QASM_PROGRAM + "\n"]
    seen: list[object] = []

    executor = Executor(_executor(seen, batched))

    assert executor.run(programs) == [1.0, 1.0]
    assert seen == programs
    assert executor.executed_circuits == programs


@pytest.mark.parametrize("batched", [False, True], ids=["serial", "batched"])
def test_run_accepts_single_nonstring_circuit(batched: bool) -> None:
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    seen: list[object] = []

    executor = Executor(_executor(seen, batched))

    assert executor.run(circuit) == [1.0]
    assert seen == [circuit]
    assert executor.executed_circuits == [circuit]


@pytest.mark.parametrize("as_qasm_type", [False, True], ids=["str", "qasm"])
@pytest.mark.parametrize("batched", [False, True], ids=["serial", "batched"])
def test_run_deduplicates_qasm_programs_without_splitting(
    as_qasm_type: bool, batched: bool
) -> None:
    program = _qasm_program(as_qasm_type)
    seen: list[object] = []

    executor = Executor(_executor(seen, batched))

    assert executor.run(program, force_run_all=False) == [1.0]
    assert seen == [program]
    assert executor.executed_circuits == [program]

    seen.clear()
    executor = Executor(_executor(seen, batched))

    assert executor.run([program, program], force_run_all=False) == [1.0, 1.0]
    assert seen == [program]
    assert executor.executed_circuits == [program]
