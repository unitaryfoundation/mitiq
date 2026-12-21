# Copyright (C) Unitary Foundation
#
# This source code is licensed under the GPL license (v3) found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for Pennylane <-> Cirq conversions."""

import cirq
import numpy as np
import pennylane as qml
import pytest

from mitiq import pt, zne
from mitiq.interface.conversions import append_cirq_circuit_to_qprogram
from mitiq.interface.mitiq_pennylane import (
    UnsupportedQuantumTapeError,
    from_pennylane,
    to_pennylane,
)
from mitiq.utils import _equal


def test_from_pennylane():
    with qml.tape.QuantumTape() as tape:
        qml.CNOT(wires=[0, 1])

    circuit = from_pennylane(tape)
    correct = cirq.Circuit(cirq.CNOT(*cirq.LineQubit.range(2)))

    assert _equal(circuit, correct, require_qubit_equality=False)


def test_from_pennylane_strips_gphase():
    """Regression test: gphase gates emitted by PennyLane >= 0.44 should be
    stripped before passing QASM to Cirq, which doesn't support them."""

    # SX decomposition includes gphase
    with qml.tape.QuantumTape() as tape:
        qml.SX(wires=0)

    # Confirm the QASM contains gphase before conversion.
    (expanded,), _ = qml.transforms.decompose(tape)
    qasm = qml.to_openqasm(
        expanded,
        rotations=False,
        wires=sorted(expanded.wires),
        measure_all=False,
    )
    assert "gphase" in qasm

    # Confirm from_pennylane succeeds and the resulting circuit has no gphase.
    circuit = from_pennylane(tape)
    q = cirq.NamedQubit("q_0")
    expected = cirq.Circuit(
        cirq.rz(np.pi / 2)(q),
        cirq.ry(np.pi / 2)(q),
        cirq.rz(-np.pi / 2)(q),
    )
    assert circuit == expected


def test_from_pennylane_unsupported_tapes():
    with qml.tape.QuantumTape() as tape:
        qml.CZ(wires=[0, "a"])

    with pytest.raises(UnsupportedQuantumTapeError, match="could not sort"):
        from_pennylane(tape)


def test_no_variance():
    with qml.tape.QuantumTape() as tape:
        qml.CNOT(wires=[0, 1])
        qml.expval(qml.PauliZ(0))

    with pytest.raises(
        UnsupportedQuantumTapeError,
        match="Measurements are not supported on the input tape.",
    ):
        from_pennylane(tape)


@pytest.mark.parametrize("random_state", range(10))
def test_to_from_pennylane(random_state):
    circuit = cirq.testing.random_circuit(
        qubits=4, n_moments=2, op_density=1, random_state=random_state
    )

    converted = from_pennylane(to_pennylane(circuit))
    # Gates (e.g. iSWAP) aren't guaranteed to be preserved. Check unitary
    # instead of circuit equality.
    cirq.testing.assert_allclose_up_to_global_phase(
        cirq.unitary(converted), cirq.unitary(circuit), atol=1e-7
    )


def test_to_from_pennylane_cnot_same_gates():
    qreg = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.CNOT(*qreg))
    converted = from_pennylane(to_pennylane(circuit))
    assert _equal(circuit, converted, require_qubit_equality=False)


def test_to_from_pennylane_identity():
    q = cirq.LineQubit(0)
    # Empty circuit
    circuit = cirq.Circuit()
    converted = from_pennylane(to_pennylane(circuit))
    assert _equal(circuit, converted, require_qubit_equality=False)
    circuit = cirq.Circuit(cirq.I(q))
    # Identity gate
    converted = from_pennylane(to_pennylane(circuit))
    # TODO: test circuit equality after Identity operation will be added
    # to PennyLane (https://github.com/PennyLaneAI/pennylane/issues/1632)
    assert np.allclose(cirq.unitary(circuit), cirq.unitary(converted))


def test_non_consecutive_wires_error():
    with qml.tape.QuantumTape() as tape:
        qml.CNOT(wires=[0, 2])
    with pytest.raises(
        UnsupportedQuantumTapeError,
        match="contiguously pack",
    ):
        from_pennylane(tape)


def test_integration():
    gates = [
        qml.PauliX(wires=0),
        qml.PauliY(wires=0),
        qml.PauliZ(wires=0),
        qml.S(wires=0),
        qml.T(wires=0),
        qml.RX(0.4, wires=0),
        qml.RY(0.4, wires=0),
        qml.RZ(0.4, wires=0),
        qml.Hadamard(wires=0),
        qml.Rot(0.4, 0.5, 0.6, wires=1),
        qml.CRot(0.4, 0.5, 0.6, wires=(0, 1)),
        qml.Toffoli(wires=(0, 1, 2)),
        qml.SWAP(wires=(0, 1)),
        qml.CSWAP(wires=(0, 1, 2)),
        qml.U1(0.4, wires=0),
        qml.U2(0.4, 0.5, wires=0),
        qml.U3(0.4, 0.5, 0.6, wires=0),
        qml.CRX(0.4, wires=(0, 1)),
        qml.CRY(0.4, wires=(0, 1)),
        qml.CRZ(0.4, wires=(0, 1)),
    ]

    layers = 3
    np.random.seed(1967)
    gates_per_layers = [np.random.permutation(gates) for _ in range(layers)]

    with qml.tape.QuantumTape() as tape:
        np.random.seed(1967)
        for gates in gates_per_layers:
            for gate in gates:
                qml.apply(gate)

    base_circ = from_pennylane(tape)
    tape_recovered = to_pennylane(base_circ)
    circ_recovered = from_pennylane(tape_recovered)
    u_1 = cirq.unitary(base_circ)
    u_2 = cirq.unitary(circ_recovered)
    cirq.testing.assert_allclose_up_to_global_phase(u_1, u_2, atol=0)


@pytest.mark.parametrize("transform", ["fold", "twirl"])
def test_mitigation_preserves_reported_pennylane_wire(transform):
    tape = qml.tape.QuantumTape([qml.X(1), qml.Barrier(wires=[0, 1])])

    if transform == "fold":
        result = zne.scaling.fold_global(tape, 3.0)
        count = 3
    else:
        (result,) = pt.generate_pauli_twirl_variants(tape, num_circuits=1)
        count = 1

    physical_ops = [op for op in result.operations if op.name != "Barrier"]
    assert physical_ops == [qml.X(1)] * count
    assert tape.operations == [qml.X(1), qml.Barrier(wires=[0, 1])]
    assert sorted(result.wires) == [0, 1]
    device = qml.device("default.qubit", wires=[0, 1])
    measured = qml.tape.QuantumTape(
        result.operations,
        [qml.expval(qml.Z(0)), qml.expval(qml.Z(1))],
    )
    np.testing.assert_allclose(qml.execute((measured,), device)[0], [1, -1])


@pytest.mark.parametrize("transform", ["round_trip", "fold", "twirl"])
def test_pennylane_wire_gaps_preserve_control_target_and_unitary(transform):
    tape = qml.tape.QuantumTape(
        [
            qml.Barrier(wires=[4, 3, 2, 1, 0], only_visual=True),
            qml.X(4),
            qml.RY(0.31, 2),
            qml.CNOT(wires=[4, 2]),
            qml.CZ(wires=[2, 0]),
            qml.H(0),
            qml.Barrier(wires=[1, 3]),
        ]
    )
    if transform == "round_trip":
        results = [to_pennylane(from_pennylane(tape).copy())]
    elif transform == "fold":
        results = [zne.scaling.fold_global(tape, 3.0)]
    else:
        results = pt.generate_pauli_twirl_variants(tape, num_circuits=4)

    def unitary(program):
        return qml.matrix(program, wire_order=range(5))

    for result in results:
        assert sorted(result.wires) == list(range(5))
        assert set(from_pennylane(result).all_qubits()) == {
            cirq.NamedQubit(f"q_{i}") for i in (0, 2, 4)
        }
        assert all(
            list(op.wires) == [4, 2]
            for op in result.operations
            if op.name == "CNOT"
        )
        cirq.testing.assert_allclose_up_to_global_phase(
            unitary(result), unitary(tape), atol=1e-7
        )


def test_plain_cirq_named_qubit_still_converts_to_dense_pennylane_wire():
    circuit = cirq.Circuit(cirq.X(cirq.NamedQubit("q_42")))
    assert to_pennylane(circuit).operations == [qml.X(0)]


def test_pennylane_sparse_large_wire_addresses_keep_gate_order():
    tape = qml.tape.QuantumTape(
        [
            qml.X(37),
            qml.CNOT(wires=[37, 2]),
            qml.Barrier(wires=range(41)),
        ]
    )
    result = zne.scaling.fold_global(tape, 3.0)
    assert [
        list(op.wires) for op in result.operations if op.name == "CNOT"
    ] == [
        [37, 2],
        [37, 2],
        [37, 2],
    ]
    assert sorted(result.wires) == list(range(38))


@pytest.mark.parametrize(
    ("ops", "expected"),
    [
        (
            [qml.X(0), qml.Y(1), qml.Barrier(wires=[0, 1])],
            [qml.X(0), qml.Y(1)],
        ),
        ([qml.X(0), qml.Barrier(wires=[0, 1])], [qml.X(0)]),
        ([qml.Barrier(wires=[0, 1])], []),
        ([], []),
    ],
)
def test_pennylane_wire_layout_without_active_gaps_is_unchanged(ops, expected):
    tape = qml.tape.QuantumTape(ops)
    assert zne.scaling.fold_global(tape, 1.0).operations == expected
    (twirled,) = pt.generate_pauli_twirl_variants(tape, num_circuits=1)
    assert twirled.operations == expected


def test_pennylane_sparse_fold_return_mitiq_has_no_idle_identity():
    tape = qml.tape.QuantumTape([qml.X(1), qml.Barrier(wires=[0, 1])])
    folded = zne.scaling.fold_global(tape, 1.0, return_mitiq=True)
    assert folded == cirq.Circuit(cirq.X(cirq.NamedQubit("q_1")))


@pytest.mark.parametrize("extra", [cirq.LineQubit(0), cirq.NamedQubit("aux")])
def test_pennylane_sparse_layout_with_added_cirq_qubit(extra):
    tape = qml.tape.QuantumTape([qml.X(2), qml.Barrier(wires=[0, 1, 2, 3])])
    result = append_cirq_circuit_to_qprogram(tape, cirq.Circuit(cirq.Y(extra)))
    assert [op for op in result.operations if op.name == "PauliX"] == [
        qml.X(2)
    ]
    assert [op for op in result.operations if op.name == "PauliY"] == [
        qml.Y(4)
    ]
    (placeholder,) = [op for op in result.operations if op.name == "Barrier"]
    assert placeholder.only_visual
    assert sorted(placeholder.wires) == [0, 1, 3]
