# Copyright (C) Unitary Foundation
#
# This source code is licensed under the GPL license (v3) found in the
# LICENSE file in the root directory of this source tree.

"""Test classical shadow estimation process."""

from numbers import Number

import cirq
import pytest

import mitiq
from mitiq import MeasurementResult
from mitiq.experimental.shadows.shadows import (
    classical_post_processing,
    pauli_twirling_calibrate,
    shadow_quantum_processing,
)
from mitiq.interface.mitiq_cirq.cirq_utils import (
    sample_bitstrings as cirq_sample_bitstrings,
)

# define a fully entangled state
num_qubits: int = 2
qubits = cirq.LineQubit.range(num_qubits)
circuit = cirq.Circuit([cirq.H(q) for q in qubits])
circuit.append(cirq.CNOT(qubits[0], qubits[1]))
observables = [mitiq.PauliString("X", support=(i,)) for i in range(num_qubits)]


def executor(
    circuit: cirq.Circuit,
) -> MeasurementResult:
    return cirq_sample_bitstrings(
        circuit,
        noise_level=(0,),
        shots=1,
        sampler=cirq.Simulator(),
    )


def test_pauli_twirling_calibrate():
    # Call the function with valid inputs
    result = pauli_twirling_calibrate(
        qubits=qubits, executor=executor, num_total_measurements_calibration=2
    )

    # Check that the dictionary contains the correct number of entries
    assert len(result) <= 2**num_qubits

    for value in result.values():
        assert isinstance(value, Number)

    # Call shadow_quantum_processing to get shadow_outcomes
    shadow_outcomes = (["11", "00"], ["ZZ", "XX"])

    # Call the function with valid inputs
    result = pauli_twirling_calibrate(
        zero_state_shadow_outcomes=shadow_outcomes,
        num_total_measurements_calibration=2,
    )

    # Check that the dictionary contains the correct number of entries
    assert len(result) <= 2**num_qubits

    for value in result.values():
        assert isinstance(value, Number)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (
            {"executor": executor, "num_total_measurements_calibration": 2},
            "qubits must be specified when "
            "zero_state_shadow_outcomes is None.",
        ),
        (
            {"qubits": qubits, "num_total_measurements_calibration": 2},
            "executor must be specified when "
            "zero_state_shadow_outcomes is None.",
        ),
        (
            {
                "qubits": qubits,
                "executor": executor,
                "num_total_measurements_calibration": None,
            },
            "num_total_measurements_calibration must be specified when "
            "zero_state_shadow_outcomes is None.",
        ),
    ],
)
def test_pauli_twirling_calibrate_missing_arguments(kwargs, message):
    """Tests the error messages for missing arguments are well formed."""
    with pytest.raises(TypeError, match=message):
        pauli_twirling_calibrate(**kwargs)


def test_shadow_quantum_processing_return_type():
    result = shadow_quantum_processing(
        circuit, executor, num_total_measurements_shadow=10
    )

    assert isinstance(result, tuple)

    assert len(result) == 2
    assert isinstance(result[0], list)
    assert isinstance(result[1], list)


@pytest.mark.parametrize(
    "fidelities",
    [
        {"00": 1, "01": 1 / 3, "10": 1 / 3},
        {"00": 1, "01": 1 / 3, "10": 1 / 3, "111": 1 / 9},
        {},
    ],
    ids=["locality-one", "wrong-mask", "empty"],
)
def test_reconstruction_requires_all_support_masks(fidelities):
    with pytest.raises(ValueError, match="locality=2"):
        classical_post_processing(
            (["00"], ["ZZ"]),
            calibration_results=fidelities,
            state_reconstruction=True,
        )


def test_classical_post_processing():
    # Call shadow_quantum_processing to get shadow_outcomes
    shadow_outcomes = (["11", "00"], ["ZZ", "XX"])

    # Call pauli_twirling_calibrate to get calibration_results
    calibration_results = {"00": 1, "01": 1 / 3, "10": 1 / 3, "11": 1 / 9}

    # Call the function with valid inputs and state_reconstruction=True
    result = classical_post_processing(
        shadow_outcomes, state_reconstruction=True
    )

    assert isinstance(result, dict)
    assert "reconstructed_state" in result

    # Call the function with valid inputs and observables provided
    result = classical_post_processing(
        shadow_outcomes, observables=observables
    )
    result_cal = classical_post_processing(
        shadow_outcomes,
        calibration_results=calibration_results,
        observables=observables,
        k_shadows=1,
    )
    # Check that the result is a dictionary
    assert isinstance(result, dict)
    assert result_cal == result

    # Check that the dictionary contains the expected keys
    for obs in observables:
        assert str(obs) in result
        assert isinstance(result[str(obs)], float)


def _make_seeded_executor(seed: int = 1):
    simulator = cirq.Simulator(seed=seed)

    def _execute(circ: cirq.Circuit) -> MeasurementResult:
        result = simulator.run(circ, repetitions=1)
        key = next(iter(result.measurements))
        return MeasurementResult(result.measurements[key].tolist())

    return _execute


@pytest.mark.parametrize("qubit_indices", [(0, 1), (1, 2), (0, 2), (5, 2)])
def test_classical_shadows_single_qubit_z_invariance(qubit_indices):
    """Relabeling LineQubits does not change single-qubit <Z> estimates."""
    q_a, q_b = (
        cirq.LineQubit(qubit_indices[0]),
        cirq.LineQubit(qubit_indices[1]),
    )
    circ = cirq.Circuit(cirq.X(q_a), cirq.I(q_b))
    obs_a = mitiq.PauliString("Z", support=(qubit_indices[0],))
    obs_b = mitiq.PauliString("Z", support=(qubit_indices[1],))

    outcomes = shadow_quantum_processing(
        circ,
        _make_seeded_executor(seed=1),
        num_total_measurements_shadow=600,
        random_seed=2,
    )
    est_a = classical_post_processing(outcomes, observables=[obs_a])[
        str(obs_a)
    ]
    assert pytest.approx(-1.0, abs=0.25) == est_a

    est_b = classical_post_processing(outcomes, observables=[obs_b])[
        str(obs_b)
    ]
    assert pytest.approx(1.0, abs=0.25) == est_b


@pytest.mark.parametrize("qubit_indices", [(0, 1), (1, 2), (0, 2), (3, 7)])
def test_classical_shadows_two_qubit_zz_invariance(qubit_indices):
    """Relabeling LineQubits does not change two-qubit <ZZ> estimates."""
    q_a, q_b = (
        cirq.LineQubit(qubit_indices[0]),
        cirq.LineQubit(qubit_indices[1]),
    )
    circ = cirq.Circuit(cirq.X(q_a), cirq.I(q_b))
    obs = mitiq.PauliString("ZZ", support=qubit_indices)

    outcomes = shadow_quantum_processing(
        circ,
        _make_seeded_executor(seed=1),
        num_total_measurements_shadow=600,
        random_seed=2,
    )
    estimates = classical_post_processing(outcomes, observables=[obs])

    assert pytest.approx(-1.0, abs=0.25) == estimates[str(obs)]


def test_classical_shadows_explicit_reordered_qubits():
    """Explicit non-sorted qubits order in shadow_quantum_processing aligns
    with PauliString supports (including unsorted supports)."""
    q1, q2 = cirq.LineQubit(1), cirq.LineQubit(2)
    circ = cirq.Circuit(cirq.H(q1), cirq.X(q2))

    obs_x1 = mitiq.PauliString("X", support=(1,))
    obs_z2 = mitiq.PauliString("Z", support=(2,))
    obs_x1z2 = mitiq.PauliString("XZ", support=(1, 2))
    obs_x1z2_unsorted = mitiq.PauliString("ZX", support=(2, 1))
    obs_z1x2 = mitiq.PauliString("ZX", support=(1, 2))

    outcomes = shadow_quantum_processing(
        circ,
        _make_seeded_executor(seed=3),
        num_total_measurements_shadow=1200,
        random_seed=4,
        qubits=[q2, q1],
    )
    estimates = classical_post_processing(
        outcomes,
        observables=[obs_x1, obs_z2, obs_x1z2, obs_x1z2_unsorted, obs_z1x2],
    )

    assert pytest.approx(1.0, abs=0.25) == estimates[str(obs_x1)]
    assert pytest.approx(-1.0, abs=0.25) == estimates[str(obs_z2)]
    assert pytest.approx(-1.0, abs=0.35) == estimates[str(obs_x1z2)]
    assert pytest.approx(-1.0, abs=0.35) == estimates[str(obs_x1z2_unsorted)]
    assert pytest.approx(0.0, abs=0.35) == estimates[str(obs_z1x2)]


def test_classical_shadows_subset_qubits_rejects_unmeasured_observable():
    """Measuring a subset of qubits maps measured qubits accurately and
    rejects observables acting on unmeasured qubits."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    circ = cirq.Circuit(cirq.I(q0), cirq.X(q1), cirq.I(q2))

    outcomes = shadow_quantum_processing(
        circ,
        _make_seeded_executor(seed=1),
        num_total_measurements_shadow=600,
        random_seed=2,
        qubits=[q1, q2],
    )
    estimates = classical_post_processing(
        outcomes,
        observables=[
            mitiq.PauliString("Z", support=(1,)),
            mitiq.PauliString("Z", support=(2,)),
        ],
    )
    assert pytest.approx(-1.0, abs=0.25) == estimates["Z(q(1))"]
    assert pytest.approx(1.0, abs=0.25) == estimates["Z(q(2))"]

    with pytest.raises(ValueError, match="not among the measured qubits"):
        classical_post_processing(
            outcomes,
            observables=[mitiq.PauliString("Z", support=(0,))],
        )


@pytest.mark.parametrize(
    "explicit_qubits",
    [[cirq.LineQubit(1), cirq.LineQubit(2)], [1, 2]],
    ids=["line-qubits", "int-labels"],
)
def test_classical_post_processing_plain_tuple_with_qubits(explicit_qubits):
    """Plain (bitstrings, pauli_strings) tuples work with explicit qubits."""
    q1, q2 = cirq.LineQubit(1), cirq.LineQubit(2)
    circ = cirq.Circuit(cirq.X(q1), cirq.I(q2))
    bitstrings, bases = shadow_quantum_processing(
        circ,
        _make_seeded_executor(seed=1),
        num_total_measurements_shadow=600,
        random_seed=2,
    )
    plain_outcomes = (bitstrings, bases)
    obs_z1 = mitiq.PauliString("Z", support=(1,))
    obs_zz = mitiq.PauliString("ZZ", support=(1, 2))

    estimates = classical_post_processing(
        plain_outcomes,
        observables=[obs_z1, obs_zz],
        qubits=explicit_qubits,
    )

    assert pytest.approx(-1.0, abs=0.25) == estimates[str(obs_z1)]
    assert pytest.approx(-1.0, abs=0.25) == estimates[str(obs_zz)]


@pytest.mark.parametrize(
    "non_line_qubits",
    [
        (cirq.GridQubit(0, 1), cirq.GridQubit(1, 0)),
        (cirq.NamedQubit("a"), cirq.NamedQubit("b")),
    ],
    ids=["grid-qubits", "named-qubits"],
)
def test_classical_shadows_grid_and_named_qubits(non_line_qubits):
    """Non-LineQubit circuits use positional 0..N-1 PauliString supports."""
    q_a, q_b = non_line_qubits
    circ = cirq.Circuit(cirq.X(q_a), cirq.I(q_b))
    outcomes = shadow_quantum_processing(
        circ,
        _make_seeded_executor(seed=1),
        num_total_measurements_shadow=600,
        random_seed=2,
    )
    estimates = classical_post_processing(
        outcomes,
        observables=[
            mitiq.PauliString("Z", support=(0,)),
            mitiq.PauliString("Z", support=(1,)),
            mitiq.PauliString("ZZ", support=(0, 1)),
        ],
    )
    assert pytest.approx(-1.0, abs=0.25) == estimates["Z(q(0))"]
    assert pytest.approx(1.0, abs=0.25) == estimates["Z(q(1))"]
    assert pytest.approx(-1.0, abs=0.25) == estimates["Z(q(0))*Z(q(1))"]


def test_classical_shadows_calibrated_non_contiguous_qubits():
    """Calibrated post-processing uses column-mapped fidelity masks for
    non-contiguous LineQubits and enforces locality checks."""
    q1, q2 = cirq.LineQubit(1), cirq.LineQubit(2)
    circ = cirq.Circuit(cirq.X(q1), cirq.I(q2))
    outcomes = shadow_quantum_processing(
        circ,
        _make_seeded_executor(seed=1),
        num_total_measurements_shadow=600,
        random_seed=2,
    )
    ideal_fidelities = {
        "00": 1.0,
        "10": 1 / 3,
        "01": 1 / 3,
        "11": 1 / 9,
    }
    obs_z1 = mitiq.PauliString("Z", support=(1,))
    obs_zz = mitiq.PauliString("ZZ", support=(1, 2))

    uncalibrated = classical_post_processing(
        outcomes, observables=[obs_z1, obs_zz]
    )
    calibrated = classical_post_processing(
        outcomes,
        calibration_results=ideal_fidelities,
        observables=[obs_z1, obs_zz],
    )
    assert calibrated[str(obs_z1)] == pytest.approx(uncalibrated[str(obs_z1)])
    assert calibrated[str(obs_zz)] == pytest.approx(uncalibrated[str(obs_zz)])

    locality_one_fidelities = {"00": 1.0, "10": 1 / 3, "01": 1 / 3}
    with pytest.raises(ValueError, match="locality >= 2"):
        classical_post_processing(
            outcomes,
            calibration_results=locality_one_fidelities,
            observables=[obs_zz],
        )
