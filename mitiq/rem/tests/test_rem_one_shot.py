# Copyright (C) Unitary Foundation
#
# This source code is licensed under the GPL license (v3) found in the
# LICENSE file in the root directory of this source tree.

import cirq
import numpy as np
import pytest

from mitiq import Executor, MeasurementResult, Observable, PauliString
from mitiq.raw import execute as raw_execute
from mitiq.rem import (
    execute_with_rem,
    generate_inverse_confusion_matrix,
    mitigate_executor,
)

q = cirq.LineQubit(0)
one = cirq.Circuit(cirq.X(q))
zero = cirq.Circuit(cirq.I(q))
z = Observable(PauliString("Z"))
flip = np.array([[0.0, 1.0], [1.0, 0.0]])


def _with_readout_errors(circuit, n_flipped):
    bits = cirq.Simulator(seed=42).run(circuit, repetitions=8)
    measured = next(iter(bits.measurements.values())).copy()
    measured[:n_flipped] ^= 1
    return MeasurementResult(measured.tolist())


@pytest.mark.parametrize("batched", [False, True], ids=["serial", "batched"])
def test_one_shot_rem_keeps_following_calls_raw(batched):
    def serial(circuit) -> MeasurementResult:
        return _with_readout_errors(circuit, n_flipped=2)

    def batch(circuits) -> list[MeasurementResult]:
        return [serial(circuit) for circuit in circuits]

    backend = batch if batched else serial
    executor = Executor(backend, max_batch_size=1)
    retained_evaluate = executor.evaluate
    inverse = generate_inverse_confusion_matrix(1, p0=0.25, p1=0.25)

    assert "_post_run" not in vars(executor)
    assert retained_evaluate(one, z) == [-0.5]
    assert (
        execute_with_rem(one, executor, z, inverse_confusion_matrix=inverse)
        == -1
    )
    assert "_post_run" not in vars(executor)
    assert retained_evaluate(one, z) == [-0.5]
    assert raw_execute(zero, executor, z) == 0.5
    assert executor.calls_to_executor == len(executor.executed_circuits) == 4
    assert [result.get_counts() for result in executor.quantum_results] == [
        {"0": 2, "1": 6},
        {"0": 2, "1": 6},
        {"0": 2, "1": 6},
        {"0": 6, "1": 2},
    ]

    assert (
        execute_with_rem(one, backend, z, inverse_confusion_matrix=inverse)
        == -1
    )
    assert raw_execute(one, backend, z) == -0.5


def test_one_shot_rem_does_not_overwrite_persistent_rem_even_on_error():
    def serial(circuit) -> MeasurementResult:
        return _with_readout_errors(circuit, n_flipped=8)

    executor = Executor(serial)
    assert (
        mitigate_executor(executor, inverse_confusion_matrix=flip) is executor
    )
    retained_evaluate = executor.evaluate
    previous_hook = vars(executor)["_post_run"]

    assert retained_evaluate(one, z) == [-1]
    assert (
        execute_with_rem(one, executor, z, inverse_confusion_matrix=np.eye(2))
        == 1
    )
    assert vars(executor)["_post_run"] is previous_hook
    assert retained_evaluate(one, z) == [-1]

    with pytest.raises(ValueError, match=r"shape \(2, 2\)"):
        execute_with_rem(one, executor, z, inverse_confusion_matrix=np.eye(4))
    assert vars(executor)["_post_run"] is previous_hook
    assert retained_evaluate(one, z) == [-1]
    assert executor.calls_to_executor == len(executor.executed_circuits) == 5
    assert all(
        result.get_counts() == {"0": 8} for result in executor.quantum_results
    )


@pytest.mark.parametrize("use_super", [True, False], ids=["super", "custom"])
def test_one_shot_rem_keeps_executor_subclass_behavior(use_super):
    def serial(circuit) -> MeasurementResult:
        return _with_readout_errors(circuit, n_flipped=8)

    class CustomExecutor(Executor):
        evaluate_calls = 0
        run_calls = 0
        post_run_calls = 0

        def evaluate(self, circuit, observable):
            self.evaluate_calls += 1
            extra_run = self.run([circuit + cirq.Circuit(cirq.measure(q))])
            self.last_extra_counts = extra_run[0].get_counts()
            return super().evaluate(circuit, observable)

        def run(self, circuits, force_run_all=True, **kwargs):
            self.run_calls += 1
            if use_super:
                return super().run(circuits, force_run_all, **kwargs)
            start = len(self.quantum_results)
            for circuit in circuits:
                self._call_executor(circuit, **kwargs)
            return self._post_run(self.quantum_results[start:])

        def _post_run(self, results):
            self.post_run_calls += 1
            return results

    executor = CustomExecutor(serial)
    assert (
        execute_with_rem(one, executor, z, inverse_confusion_matrix=flip) == -1
    )
    assert executor.last_extra_counts == {"1": 8}
    assert executor.evaluate(one, z) == [1]
    assert executor.last_extra_counts == {"0": 8}
    assert executor.evaluate_calls == 2
    assert executor.run_calls == 4
    assert executor.post_run_calls == 2
    assert "_post_run" not in vars(executor)


def test_one_shot_rem_preserves_an_explicit_hook_replacement():
    replacement = []

    def serial(circuit) -> MeasurementResult:
        if not replacement:
            mitigate_executor(executor, inverse_confusion_matrix=np.eye(2))
            replacement.append(executor._post_run)
        return _with_readout_errors(circuit, n_flipped=8)

    executor = Executor(serial)
    assert (
        execute_with_rem(one, executor, z, inverse_confusion_matrix=flip) == 1
    )
    assert executor._post_run is replacement[0]
    assert executor.evaluate(one, z) == [1]
