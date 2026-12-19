# Copyright (C) Unitary Foundation
#
# This source code is licensed under the GPL license (v3) found in the
# LICENSE file in the root directory of this source tree.

"""Test executor reuse after one-shot readout error mitigation."""

import cirq
import numpy as np
import pytest

from mitiq import Executor, MeasurementResult, Observable, PauliString
from mitiq.raw import execute as raw_execute
from mitiq.rem import execute_with_rem, mitigate_executor

circuit = cirq.Circuit(cirq.I(cirq.LineQubit(0)))
z = Observable(PauliString("Z"))
flip = np.array([[0.0, 1.0], [1.0, 0.0]])


def serial(circuit: cirq.Circuit) -> MeasurementResult:
    return MeasurementResult(["0"])


def batch(circuits: list[cirq.Circuit]) -> list[MeasurementResult]:
    return [serial(c) for c in circuits]


@pytest.mark.parametrize("backend", [serial, batch])
def test_one_shot_rem_keeps_following_calls_raw(backend):
    executor = Executor(backend)

    assert raw_execute(circuit, executor, z) == 1
    assert (
        execute_with_rem(circuit, executor, z, inverse_confusion_matrix=flip)
        == -1
    )
    assert raw_execute(circuit, executor, z) == 1

    assert executor.calls_to_executor == 3
    assert [r.get_counts() for r in executor.quantum_results] == [{"0": 1}] * 3


def test_one_shot_rem_restores_persistent_rem():
    executor = Executor(serial)
    mitigate_executor(executor, inverse_confusion_matrix=flip)

    assert executor.evaluate(circuit, z) == [-1]
    assert (
        execute_with_rem(
            circuit, executor, z, inverse_confusion_matrix=np.eye(2)
        )
        == 1
    )
    assert executor.evaluate(circuit, z) == [-1]

    with pytest.raises(ValueError, match="shape"):
        execute_with_rem(
            circuit, executor, z, inverse_confusion_matrix=np.eye(4)
        )
    assert executor.evaluate(circuit, z) == [-1]
