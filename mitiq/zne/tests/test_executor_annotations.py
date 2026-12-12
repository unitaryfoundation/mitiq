# Copyright (C) Unitary Foundation
#
# This source code is licensed under the GPL license (v3) found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import get_type_hints

import cirq
import numpy as np
import pytest

from mitiq import Executor, MeasurementResult, Observable, PauliString
from mitiq.zne import RichardsonFactory, mitigate_executor, zne_decorator


def _density(circuit: cirq.Circuit) -> np.ndarray:
    """Simulate a circuit with no noise and return its density matrix."""
    return (
        cirq.DensityMatrixSimulator(dtype=np.complex128)
        .simulate(circuit)
        .final_density_matrix
    )


def _density_batch(circuits: list[cirq.Circuit]) -> list[np.ndarray]:
    return [_density(circuit) for circuit in circuits]


def _shots(circuit: cirq.Circuit) -> MeasurementResult:
    result = cirq.Simulator(seed=13).run(circuit, repetitions=1001)
    return MeasurementResult(next(iter(result.measurements.values())).tolist())


def _shots_batch(circuits: list[cirq.Circuit]) -> list[MeasurementResult]:
    return [_shots(circuit) for circuit in circuits]


def _scalar(circuit: cirq.Circuit) -> float:
    rho = _density(circuit)
    return float((rho[0, 0] - rho[1, 1]).real)


def _scalar_batch(circuits: list[cirq.Circuit]) -> list[float]:
    return [_scalar(circuit) for circuit in circuits]


@pytest.mark.parametrize("use_decorator", [False, True])
@pytest.mark.parametrize(
    "raw_executor, batched, needs_observable",
    [
        (_density, False, True),
        (_density_batch, True, True),
        (_shots, False, True),
        (_shots_batch, True, True),
        (_scalar, False, False),
        (_scalar_batch, True, False),
    ],
)
def test_zne_wrapper_composes_with_executor(
    raw_executor, batched, needs_observable, use_decorator
):
    qubit = cirq.LineQubit(0)
    circuits = [
        cirq.Circuit(cirq.ry(angle / 6)(qubit) for _ in range(6))
        for angle in (np.pi / 3, 2 * np.pi / 3)
    ]
    observable = Observable(PauliString("Z")) if needs_observable else None
    factory = RichardsonFactory([1.0, 3.0])
    annotations = raw_executor.__annotations__
    original = annotations.copy()

    if use_decorator:
        wrapper = zne_decorator(observable, factory=factory)(raw_executor)
    else:
        wrapper = mitigate_executor(raw_executor, observable, factory=factory)

    # The underlying simulator's type and wrapper metadata stay intact.
    assert raw_executor.__annotations__ is annotations
    assert raw_executor.__annotations__ == original
    assert wrapper.__name__ == raw_executor.__name__
    assert wrapper.__doc__ == raw_executor.__doc__
    assert wrapper.__wrapped__ is raw_executor

    # The return type reflects the values ZNE actually produces. A second
    # observable is not needed when an Executor consumes those scalar values.
    runner = Executor(wrapper)
    assert runner.can_batch == batched
    wrapped_values = (
        wrapper(circuits) if batched else [wrapper(c) for c in circuits]
    )
    actual = runner.evaluate(circuits)
    assert actual == pytest.approx(wrapped_values)
    assert actual == pytest.approx([0.5, -0.5], abs=0.1)
    assert get_type_hints(wrapper)["return"] == (
        list[float] if batched else float
    )
