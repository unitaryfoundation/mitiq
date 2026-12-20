# Copyright (C) Unitary Foundation
#
# This source code is licensed under the GPL license (v3) found in the
# LICENSE file in the root directory of this source tree.

import cirq_ionq.ionq_native_gates as cirq_ionq_ops
import numpy as np
import pytest
from braket.circuits import Circuit as BKCircuit
from braket.circuits import Instruction
from braket.circuits import gates as braket_gates
from braket.circuits.compiler_directives import (
    EndVerbatimBox,
    StartVerbatimBox,
)
from cirq import Circuit, GridQubit, LineQubit, ops, protocols, testing

from mitiq.interface.mitiq_braket.conversions import (
    _translate_one_qubit_cirq_operation_to_braket_instruction,
    from_braket,
    to_braket,
)
from mitiq.utils import _equal
from mitiq.zne.scaling import fold_gates_at_random, fold_global


@pytest.mark.parametrize(
    "qreg", (LineQubit.range(2), [LineQubit(1), LineQubit(6)])
)
def test_to_from_braket_bell_circuit(qreg):
    cirq_circuit = Circuit(ops.H(qreg[0]), ops.CNOT(*qreg))
    test_circuit = from_braket(to_braket(cirq_circuit))
    assert _equal(test_circuit, cirq_circuit, require_qubit_equality=True)


def test_from_braket_non_parameterized_single_qubit_gates():
    braket_circuit = BKCircuit()
    instructions = [
        Instruction(braket_gates.I(), target=0),
        Instruction(braket_gates.X(), target=1),
        Instruction(braket_gates.Y(), target=2),
        Instruction(braket_gates.Z(), target=3),
        Instruction(braket_gates.H(), target=0),
        Instruction(braket_gates.S(), target=1),
        Instruction(braket_gates.Si(), target=2),
        Instruction(braket_gates.T(), target=3),
        Instruction(braket_gates.Ti(), target=0),
        Instruction(braket_gates.V(), target=1),
        Instruction(braket_gates.Vi(), target=2),
    ]
    for instr in instructions:
        braket_circuit.add_instruction(instr)
    cirq_circuit = from_braket(braket_circuit)

    for i, op in enumerate(cirq_circuit.all_operations()):
        assert np.allclose(
            instructions[i].operator.to_matrix(), protocols.unitary(op)
        )

    qreg = LineQubit.range(4)
    expected_cirq_circuit = Circuit(
        ops.I(qreg[0]),
        ops.X(qreg[1]),
        ops.Y(qreg[2]),
        ops.Z(qreg[3]),
        ops.H(qreg[0]),
        ops.S(qreg[1]),
        ops.S(qreg[2]) ** -1,
        ops.T(qreg[3]),
        ops.T(qreg[0]) ** -1,
        ops.X(qreg[1]) ** 0.5,
        ops.X(qreg[2]) ** -0.5,
    )
    assert _equal(cirq_circuit, expected_cirq_circuit)


@pytest.mark.parametrize("qubit_index", (0, 3))
def test_from_braket_parameterized_single_qubit_gates(qubit_index):
    braket_circuit = BKCircuit()
    pgates = [
        braket_gates.Rx,
        braket_gates.Ry,
        braket_gates.Rz,
        braket_gates.PhaseShift,
        braket_gates.GPi,
        braket_gates.GPi2,
    ]
    angles = np.random.RandomState(11).random(len(pgates))
    instructions = [
        Instruction(rot(a), target=qubit_index)
        for rot, a in zip(pgates, angles)
    ]
    for instr in instructions:
        braket_circuit.add_instruction(instr)
    cirq_circuit = from_braket(braket_circuit)

    for i, op in enumerate(cirq_circuit.all_operations()):
        assert np.allclose(
            instructions[i].operator.to_matrix(), protocols.unitary(op)
        )

    qubit = LineQubit(qubit_index)
    expected_cirq_circuit = Circuit(
        ops.rx(angles[0]).on(qubit),
        ops.ry(angles[1]).on(qubit),
        ops.rz(angles[2]).on(qubit),
        ops.Z.on(qubit) ** (angles[3] / np.pi),
        cirq_ionq_ops.GPIGate(phi=angles[4] / (2 * np.pi)).on(qubit),
        cirq_ionq_ops.GPI2Gate(phi=angles[5] / (2 * np.pi)).on(qubit),
    )
    assert _equal(
        cirq_circuit, expected_cirq_circuit, require_qubit_equality=True
    )


@pytest.mark.parametrize("qubit_index", (0, 3))
def test_from_braket_single_qubit_two_parameter_gates(qubit_index):
    braket_circuit = BKCircuit()
    pgates = [
        braket_gates.PRx,
    ]

    angles = np.random.RandomState(11).random((len(pgates), 2))
    instructions = [
        Instruction(rot(a[0], a[1]), target=qubit_index)
        for rot, a in zip(pgates, angles)
    ]
    for instr in instructions:
        braket_circuit.add_instruction(instr)
    cirq_circuit = from_braket(braket_circuit)

    for i, op in enumerate(cirq_circuit.all_operations()):
        assert np.allclose(
            instructions[i].operator.to_matrix(), protocols.unitary(op)
        )

    qubit = LineQubit(qubit_index)
    expected_cirq_circuit = Circuit(
        ops.PhasedXPowGate(
            phase_exponent=angles[0][1] / np.pi,
            exponent=angles[0][0] / np.pi,
            global_shift=-0.5,
        ).on(qubit)
    )
    assert _equal(
        cirq_circuit, expected_cirq_circuit, require_qubit_equality=True
    )


def test_from_braket_non_parameterized_two_qubit_gates():
    braket_circuit = BKCircuit()
    instructions = [
        Instruction(braket_gates.CNot(), target=[2, 3]),
        Instruction(braket_gates.Swap(), target=[3, 4]),
        Instruction(braket_gates.ISwap(), target=[2, 3]),
        Instruction(braket_gates.CZ(), target=(3, 4)),
        Instruction(braket_gates.CY(), target=(2, 3)),
    ]
    for instr in instructions:
        braket_circuit.add_instruction(instr)
    cirq_circuit = from_braket(braket_circuit)

    qreg = LineQubit.range(2, 5)
    expected_cirq_circuit = Circuit(
        ops.CNOT(*qreg[:2]),
        ops.SWAP(*qreg[1:]),
        ops.ISWAP(*qreg[:2]),
        ops.CZ(*qreg[1:]),
        ops.ControlledGate(ops.Y).on(*qreg[:2]),
    )
    assert np.allclose(
        protocols.unitary(cirq_circuit),
        protocols.unitary(expected_cirq_circuit),
    )


def test_from_braket_parameterized_two_qubit_gates():
    pgates = [
        braket_gates.CPhaseShift,
        braket_gates.CPhaseShift00,
        braket_gates.CPhaseShift01,
        braket_gates.CPhaseShift10,
        braket_gates.PSwap,
        braket_gates.XX,
        braket_gates.YY,
        braket_gates.ZZ,
        braket_gates.XY,
    ]
    angles = np.random.RandomState(2).random(len(pgates))
    instructions = [
        Instruction(rot(a), target=[0, 1]) for rot, a in zip(pgates, angles)
    ]

    cirq_circuits = list()
    for instr in instructions:
        braket_circuit = BKCircuit()
        braket_circuit.add_instruction(instr)
        cirq_circuits.append(from_braket(braket_circuit))

    for instr, cirq_circuit in zip(instructions, cirq_circuits):
        assert np.allclose(instr.operator.to_matrix(), cirq_circuit.unitary())


def test_from_braket_parameterized_two_qubit_three_parameters_gates():
    pgates = [
        braket_gates.MS,
    ]
    angles = np.random.RandomState(2).random((len(pgates), 3))
    instructions = [
        Instruction(rot(a[0], a[1], a[2]), target=[0, 1])
        for rot, a in zip(pgates, angles)
    ]

    cirq_circuits = list()
    for instr in instructions:
        braket_circuit = BKCircuit()
        braket_circuit.add_instruction(instr)
        cirq_circuits.append(from_braket(braket_circuit))

    for instr, cirq_circuit in zip(instructions, cirq_circuits):
        assert np.allclose(instr.operator.to_matrix(), cirq_circuit.unitary())


def test_from_braket_three_qubit_gates():
    braket_circuit = BKCircuit()
    instructions = [
        Instruction(braket_gates.CCNot(), target=[1, 2, 3]),
        Instruction(braket_gates.CSwap(), target=[1, 2, 3]),
    ]
    for instr in instructions:
        braket_circuit.add_instruction(instr)
    cirq_circuit = from_braket(braket_circuit)

    qreg = LineQubit.range(1, 4)
    expected_cirq_circuit = Circuit(ops.TOFFOLI(*qreg), ops.FREDKIN(*qreg))
    assert np.allclose(
        protocols.unitary(cirq_circuit),
        protocols.unitary(expected_cirq_circuit),
    )


def _rotation_of_pi_over_7(num_qubits):
    matrix = np.identity(2**num_qubits)
    matrix[0:2, 0:2] = [
        [np.cos(np.pi / 7), np.sin(np.pi / 7)],
        [-np.sin(np.pi / 7), np.cos(np.pi / 7)],
    ]
    return matrix


def test_from_braket_raises_on_unsupported_gates():
    for num_qubits in range(1, 5):
        braket_circuit = BKCircuit()
        instr = Instruction(
            braket_gates.Unitary(_rotation_of_pi_over_7(num_qubits)),
            target=list(range(num_qubits)),
        )
        braket_circuit.add_instruction(instr)
        with pytest.raises(ValueError):
            from_braket(braket_circuit)


def test_to_braket_raises_on_unsupported_gates():
    for num_qubits in range(3, 5):
        qubits = [LineQubit(int(qubit)) for qubit in range(num_qubits)]
        op = ops.MatrixGate(_rotation_of_pi_over_7(num_qubits)).on(*qubits)
        circuit = Circuit(op)
        with pytest.raises(ValueError):
            to_braket(circuit)


def test_to_from_braket_common_one_qubit_gates():
    """These gates should stay the same (i.e., not get decomposed) when
    converting Cirq -> Braket -> Cirq.
    """
    rots = [ops.rx, ops.ry, ops.rz]
    angles = [1 / 5, 3 / 5, -4 / 5]
    qubit = LineQubit(0)
    cirq_circuit = Circuit(
        # Paulis.
        ops.X(qubit),
        ops.Y(qubit),
        ops.Z(qubit),
        # Single-qubit rotations.
        [rot(angle).on(qubit) for rot, angle in zip(rots, angles)],
        # Rz alter egos.
        ops.T(qubit),
        ops.T(qubit) ** -1,
        ops.S(qubit),
        ops.S(qubit) ** -1,
        # Rx alter egos.
        ops.X(qubit) ** 0.5,
        ops.X(qubit) ** -0.5,
    )

    test_circuit = from_braket(to_braket(cirq_circuit))
    assert _equal(test_circuit, cirq_circuit, require_qubit_equality=True)


@pytest.mark.parametrize(
    "uncommon_gate",
    [
        ops.HPowGate(exponent=-1 / 14),
        cirq_ionq_ops.GPIGate(phi=1 / 14),
        cirq_ionq_ops.GPI2Gate(phi=1 / 14),
    ],
)
def test_to_from_braket_uncommon_one_qubit_gates(uncommon_gate):
    """These gates get decomposed when converting Cirq -> Braket -> Cirq, but
    the unitaries should be equal up to global phase.
    """
    cirq_circuit = Circuit(uncommon_gate.on(LineQubit(0)))
    test_circuit = from_braket(to_braket(cirq_circuit))
    testing.assert_allclose_up_to_global_phase(
        protocols.unitary(test_circuit),
        protocols.unitary(cirq_circuit),
        atol=1e-7,
    )


@pytest.mark.parametrize(
    "common_gate",
    [
        ops.CNOT,
        ops.CZ,
        ops.ISWAP,
        ops.XXPowGate(exponent=-0.2),
        ops.YYPowGate(exponent=0.3),
        ops.ZZPowGate(exponent=-0.1),
    ],
)
def test_to_from_braket_common_two_qubit_gates(common_gate):
    """These gates should stay the same (i.e., not get decomposed) when
    converting Cirq -> Braket -> Cirq.
    """
    cirq_circuit = Circuit(common_gate.on(*LineQubit.range(2)))
    test_circuit = from_braket(to_braket(cirq_circuit))
    testing.assert_allclose_up_to_global_phase(
        protocols.unitary(test_circuit),
        protocols.unitary(cirq_circuit),
        atol=1e-7,
    )

    # Cirq AAPowGate has a different global phase than braket AA which gets
    # lost in translation. Here, AA = XX, YY, or ZZ.
    if not isinstance(
        common_gate, (ops.XXPowGate, ops.YYPowGate, ops.ZZPowGate)
    ):
        assert _equal(test_circuit, cirq_circuit, require_qubit_equality=True)


@pytest.mark.parametrize(
    "uncommon_gate",
    [
        ops.CNotPowGate(exponent=-1 / 17),
        ops.CZPowGate(exponent=2 / 7),
        cirq_ionq_ops.MSGate(phi0=1 / 7, phi1=2 / 7),
        cirq_ionq_ops.MSGate(phi0=1 / 7, phi1=2 / 7, theta=1 / 6),
    ],
)
def test_to_from_braket_uncommon_two_qubit_gates(uncommon_gate):
    """These gates get decomposed when converting Cirq -> Braket -> Cirq, but
    the unitaries should be equal up to global phase.
    """
    cirq_circuit = Circuit(uncommon_gate.on(*LineQubit.range(2)))
    test_circuit = from_braket(to_braket(cirq_circuit))

    testing.assert_allclose_up_to_global_phase(
        protocols.unitary(test_circuit),
        protocols.unitary(cirq_circuit),
        atol=1e-7,
    )


@pytest.mark.parametrize(
    "common_gate",
    [
        ops.TOFFOLI,
        ops.FREDKIN,
    ],
)
def test_to_from_braket_common_three_qubit_gates(common_gate):
    """These gates should stay the same (i.e., not get decomposed) when
    converting Cirq -> Braket -> Cirq.
    """
    cirq_circuit = Circuit(common_gate.on(*LineQubit.range(3)))
    test_circuit = from_braket(to_braket(cirq_circuit))
    testing.assert_allclose_up_to_global_phase(
        protocols.unitary(test_circuit),
        protocols.unitary(cirq_circuit),
        atol=1e-7,
    )

    assert _equal(test_circuit, cirq_circuit, require_qubit_equality=True)


def test_to_braket_drops_measurement_gates_with_a_warning():
    """Measurement gates have no Braket equivalent and are removed.

    Braket circuits measure implicitly, so ``to_braket`` drops Cirq
    measurement gates. That silently changes the circuit, so it warns —
    this pins both halves of that contract, and that the surrounding
    gates survive.
    """
    qreg = LineQubit.range(2)
    cirq_circuit = Circuit(
        ops.H(qreg[0]),
        ops.CNOT(*qreg),
        ops.measure(*qreg, key="m"),
    )

    with pytest.warns(UserWarning, match="Measurement gate removed"):
        braket_circuit = to_braket(cirq_circuit)

    assert [instr.operator.name for instr in braket_circuit.instructions] == [
        "H",
        "CNot",
    ]


def test_to_braket_identity_gate():
    """``cirq.I`` maps to Braket's ``I``, not dropped or decomposed."""
    braket_circuit = to_braket(Circuit(ops.I(LineQubit(0))))

    assert [instr.operator.name for instr in braket_circuit.instructions] == [
        "I"
    ]


@pytest.mark.parametrize(
    "cirq_gate, braket_name",
    [
        (ops.SWAP, "Swap"),
        (ops.ISWAP, "ISwap"),
    ],
)
def test_to_braket_swap_gates_are_not_decomposed(cirq_gate, braket_name):
    """SWAP and ISWAP have direct Braket equivalents.

    Both are reachable only at exponent 1, so a partial swap must not
    take this path — that case is checked in the same test to make sure
    the exponent guard is doing something.
    """
    qreg = LineQubit.range(2)

    braket_circuit = to_braket(Circuit(cirq_gate.on(*qreg)))
    assert [instr.operator.name for instr in braket_circuit.instructions] == [
        braket_name
    ]

    partial = to_braket(Circuit(cirq_gate.on(*qreg) ** 0.5))
    assert [instr.operator.name for instr in partial.instructions] != [
        braket_name
    ]


def test_translate_matrix_without_target_raises():
    """A bare matrix carries no qubit, so ``target`` is required."""
    with pytest.raises(ValueError, match="must be specified"):
        _translate_one_qubit_cirq_operation_to_braket_instruction(
            np.eye(2), target=None
        )


@pytest.mark.parametrize(
    "qubits",
    [
        LineQubit.range(3),
        [LineQubit(10), LineQubit(11), LineQubit(12)],
        ops.NamedQubit.range(3, prefix="q"),
        list(GridQubit.rect(1, 3)),
    ],
)
def test_to_braket_accepts_any_qubit_type(qubits):
    """Braket indexes qubits by integer, so non-LineQubits are relabelled.

    ``to_braket`` read ``op.qubits[0].x`` directly, which only exists on
    ``LineQubit``: a ``NamedQubit`` or ``GridQubit`` circuit raised
    ``AttributeError: 'NamedQubit' object has no attribute 'x'``. Circuits
    from ``cirq.testing.random_circuit`` use ``NamedQubit``, so they could
    not be converted at all.
    """
    cirq_circuit = Circuit(
        ops.H(qubits[0]),
        ops.CNOT(qubits[0], qubits[1]),
        ops.X(qubits[2]),
    )

    test_circuit = from_braket(to_braket(cirq_circuit))

    testing.assert_allclose_up_to_global_phase(
        protocols.unitary(test_circuit),
        protocols.unitary(cirq_circuit),
        atol=1e-7,
    )


def test_to_braket_preserves_line_qubit_indices():
    """Relabelling must not renumber a circuit that is already LineQubits.

    ``test_to_from_braket_non_zero_qubit`` depends on the indices being
    carried through, so the relabelling has to be a no-op for LineQubits
    even when they do not start at zero.
    """
    qubits = [LineQubit(10), LineQubit(11), LineQubit(12)]
    cirq_circuit = Circuit(
        ops.X(qubits[0]),
        ops.CNOT(qubits[0], qubits[1]),
        ops.CZ(qubits[1], qubits[2]),
    )

    braket_circuit = to_braket(cirq_circuit)

    targets = sorted(
        {int(t) for instr in braket_circuit.instructions for t in instr.target}
    )
    assert targets == [10, 11, 12]


def test_to_braket_random_circuit():
    """``cirq.testing.random_circuit`` output converts.

    It builds circuits on ``NamedQubit``, which is what surfaced the
    missing relabelling.
    """
    cirq_circuit = testing.random_circuit(
        3, n_moments=6, op_density=0.8, random_state=5
    )

    test_circuit = from_braket(to_braket(cirq_circuit))

    testing.assert_allclose_up_to_global_phase(
        protocols.unitary(test_circuit),
        protocols.unitary(cirq_circuit),
        atol=1e-7,
    )


def test_to_braket_mixed_qubit_types_preserves_line_qubit_indices():
    """A non-LineQubit alongside LineQubits must not renumber them.

    Relabelling every qubit in sorted order would send an operation on
    ``LineQubit(10)`` to Braket target 0 or 1, silently changing which
    physical qubit it addresses. Only the non-LineQubits are assigned, and
    they take the lowest index no LineQubit already occupies.
    """
    line, other = LineQubit(10), ops.NamedQubit("aux")
    cirq_circuit = Circuit(ops.X(line), ops.CNOT(line, other))

    braket_circuit = to_braket(cirq_circuit)

    targets = sorted(
        {int(t) for instr in braket_circuit.instructions for t in instr.target}
    )
    assert targets == [0, 10]


def test_to_braket_measurement_only_qubit_does_not_renumber():
    """A non-LineQubit that appears only in a measurement is harmless.

    Measurements are dropped by the translator, so a circuit whose gates
    are all on LineQubits must keep its indices even when a measurement
    mentions another qubit type.
    """
    cirq_circuit = Circuit(
        ops.X(LineQubit(10)),
        ops.CNOT(LineQubit(10), LineQubit(11)),
        ops.measure(ops.NamedQubit("aux"), key="m"),
    )

    with pytest.warns(UserWarning, match="Measurement gate removed"):
        braket_circuit = to_braket(cirq_circuit)

    targets = sorted(
        {int(t) for instr in braket_circuit.instructions for t in instr.target}
    )
    assert targets == [10, 11]


def test_to_braket_assigned_index_avoids_existing_line_qubits():
    """An assigned index never collides with a LineQubit already present."""
    cirq_circuit = Circuit(
        ops.X(LineQubit(0)),
        ops.CNOT(LineQubit(0), ops.NamedQubit("aux")),
    )

    braket_circuit = to_braket(cirq_circuit)

    targets = sorted(
        {int(t) for instr in braket_circuit.instructions for t in instr.target}
    )
    assert targets == [0, 1]


@pytest.mark.parametrize("theta", [1 / 8, -1 / 6])
def test_to_braket_preserves_ionq_zz(theta):
    gate = cirq_ionq_ops.ZZGate(theta=theta)
    circuit = Circuit(gate.on(LineQubit(5), LineQubit(2)))

    (instruction,) = to_braket(circuit).instructions

    assert list(instruction.target) == [5, 2]
    assert isinstance(instruction.operator, braket_gates.ZZ)
    assert instruction.operator.angle == pytest.approx(2 * np.pi * theta)
    np.testing.assert_allclose(
        instruction.operator.to_matrix(), protocols.unitary(gate)
    )


def test_verbatim_boxes_preserve_boundaries_and_targets():
    circuit = (
        BKCircuit()
        .x(1)
        .add_verbatim_box(BKCircuit().zz(5, 2, 0.4))
        .y(3)
        .add_verbatim_box(BKCircuit().gpi(2, 0.6))
        .z(1)
    )
    converted = from_braket(circuit)
    assert to_braket(converted) == circuit

    shifted = converted.transform_qubits(lambda q: q + 1)
    expected = (
        BKCircuit()
        .x(2)
        .add_verbatim_box(BKCircuit().zz(6, 3, 0.4))
        .y(4)
        .add_verbatim_box(BKCircuit().gpi(3, 0.6))
        .z(2)
    )
    assert to_braket(shifted) == expected


@pytest.mark.parametrize("fold", [fold_global, fold_gates_at_random])
def test_fold_verbatim_box(fold):
    body = BKCircuit().gpi(5, 0.5).zz(5, 2, 0.7).gpi2(2, 0.3)
    circuit = BKCircuit().add_verbatim_box(body)
    expected = (
        BKCircuit()
        .add_verbatim_box(body)
        .add_verbatim_box(body.adjoint())
        .add_verbatim_box(body)
    )
    folded = fold(circuit, 3)
    assert folded == expected
    np.testing.assert_allclose(
        protocols.unitary(from_braket(folded)), body.to_unitary(), atol=1e-8
    )


@pytest.mark.parametrize(
    "directives",
    [
        [StartVerbatimBox()],
        [EndVerbatimBox()],
        [StartVerbatimBox(), EndVerbatimBox()],
        [StartVerbatimBox(), StartVerbatimBox()],
    ],
)
def test_reject_malformed_verbatim_box(directives):
    circuit = BKCircuit([Instruction(d) for d in directives])
    with pytest.raises(ValueError, match="verbatim box"):
        from_braket(circuit)


def test_reject_unsupported_verbatim_modifier():
    circuit = BKCircuit().add_verbatim_box(BKCircuit().x(0, control=1))
    with pytest.raises(ValueError, match="Unable to convert"):
        from_braket(circuit)


def test_verbatim_box_powers():
    circuit = BKCircuit().add_verbatim_box(BKCircuit().zz(0, 1, 0.5))
    (op,) = from_braket(circuit).all_operations()
    assert op**1 == op
    with pytest.raises(TypeError):
        op**0.5
