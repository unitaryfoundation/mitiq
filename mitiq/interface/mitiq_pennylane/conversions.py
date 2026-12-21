# Copyright (C) Unitary Foundation
#
# This source code is licensed under the GPL license (v3) found in the
# LICENSE file in the root directory of this source tree.

"""Functions to convert between Mitiq's internal circuit representation and
Pennylane's circuit representation.
"""

from itertools import count

import pennylane as qml
from cirq import Circuit, NamedQubit, Qid
from pennylane import from_qasm as pennylane_from_qasm
from pennylane.tape import QuantumTape
from pennylane.wires import Wires
from pennylane_qiskit.qiskit_device import QISKIT_OPERATION_MAP

from mitiq.interface.conversions import _PennyLaneCircuit
from mitiq.interface.mitiq_qiskit import from_qasm as cirq_from_qasm
from mitiq.interface.mitiq_qiskit import to_qasm

SUPPORTED_PL = set(QISKIT_OPERATION_MAP.keys())
UNSUPPORTED = {"CRX", "CRY", "CRZ", "S", "T"}
SUPPORTED = SUPPORTED_PL - UNSUPPORTED


class UnsupportedQuantumTapeError(Exception):
    pass


def from_pennylane(tape: QuantumTape) -> Circuit:
    """Returns a Mitiq circuit equivalent to the input QuantumTape.

    Args:
        tape: Pennylane QuantumTape to convert to a Mitiq circuit.

    Returns:
        Mitiq circuit representation equivalent to the input QuantumTape.
    """
    try:
        wires = sorted(tape.wires)
    except TypeError:
        raise UnsupportedQuantumTapeError(
            f"The wires of the tape must be sortable, but could not sort "
            f"{tape.wires}."
        )

    for i in range(len(wires)):
        if wires[i] != i:
            raise UnsupportedQuantumTapeError(
                "The wire labels of the tape must contiguously pack 0 "
                "to n-1, for n wires."
            )

    if len(tape.measurements) > 0:
        raise UnsupportedQuantumTapeError(
            "Measurements are not supported on the input tape. "
            "They should be subsequently added by the executor."
        )

    (tape,), _ = qml.transforms.decompose(
        tape, stopping_condition=lambda obj: obj.name in SUPPORTED
    )
    qasm = qml.to_openqasm(
        tape,
        rotations=False,
        wires=wires,
        measure_all=False,
    )

    # Strip global phase gates (gphase) — they are unobservable and not
    # supported by cirq's QASM parser.
    # TODO: remove this once gphase is supported by cirq
    qasm = "\n".join(
        line for line in qasm.splitlines() if not line.startswith("gphase")
    )

    circuit = cirq_from_qasm(qasm)
    active = circuit.all_qubits()
    # The QASM parser drops barrier-only wires. Store the original layout
    # only if dense renumbering would change a surviving wire label.
    if any(NamedQubit(f"q_{i}") not in active for i in range(len(active))):
        return _PennyLaneCircuit(circuit, len(wires))
    return circuit


def to_pennylane(circuit: Circuit) -> QuantumTape:
    """Returns a QuantumTape equivalent to the input Mitiq circuit.

    Args:
        circuit: Mitiq circuit to convert to a Pennylane QuantumTape.

    Returns:
        QuantumTape object equivalent to the input Mitiq circuit.
    """
    qfunc = pennylane_from_qasm(to_qasm(circuit))
    qubits = circuit.all_qubits()
    wires = list(range(len(qubits)))
    missing = []
    if isinstance(circuit, _PennyLaneCircuit):
        labels: dict[Qid, int] = {
            NamedQubit(f"q_{i}"): i for i in range(circuit.wire_count)
        }
        extra_wires = count(circuit.wire_count)
        # Cirq emits the QASM operands in sorted qubit order.
        wires = [
            labels[q] if q in labels else next(extra_wires)
            for q in sorted(qubits)
        ]
        missing = sorted(set(range(max(wires, default=-1))) - set(wires))

    with QuantumTape() as tape:
        qfunc(wires=Wires(wires))
        if missing:
            # A second mitigation pass can import this tape without adding
            # physical identity operations on its idle wires.
            qml.Barrier(wires=missing, only_visual=True)

    return tape
