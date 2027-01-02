# Copyright (C) Unitary Foundation
# Portions of this code have been adapted from PennyLane's tutorial
# on Classical Shadows.
# Original authors: PennyLane developers: Brian Doolittle, Roeland Wiersema
# Tutorial link: https://pennylane.ai/qml/demos/tutorial_classical_shadows
#
# This source code is licensed under the GPL license (v3) found in the
# LICENSE file in the root directory of this source tree.
"""Classical post-processing process of classical shadows."""

from collections import defaultdict
from collections.abc import Sequence
from functools import reduce
from itertools import compress
from operator import mul
from statistics import median
from typing import Any

import cirq
import numpy as np
import numpy.typing as npt

import mitiq
from mitiq.experimental.shadows.shadows_utils import (
    _ShadowOutcomes,
    batch_calibration_data,
    create_string,
    valid_bitstrings,
)
from mitiq.utils import (
    matrix_kronecker_product,
    operator_from_ptm_vector,
    operator_ptm_vector_rep,
)

# Local unitaries to measure Pauli operators in the Z basis
PAULI_MAP = {
    "X": cirq.unitary(cirq.H),
    "Y": cirq.unitary(cirq.H) @ cirq.unitary(cirq.S).conj(),
    "Z": cirq.unitary(cirq.I),
}

ZERO_STATE = np.array([[1, 0], [0, 0]])
ONE_STATE = np.array([[0, 0], [0, 1]])


def get_single_shot_pauli_fidelity(
    bitstring: str, paulistring: str, locality: int | None = None
) -> dict[str, float]:
    r"""
    Calculate Pauli fidelity :math:`f_b` for a single shot measurement of the
    calibration circuit for b= bit_string.

    In the notation of arXiv:2011.09636, this function estimates the
    coefficient :math:`f_b`, which characterizes the (noisy) classical
    shadow channel.

    The locality is realized on the assumption that the noisy
    channel :math:`\Lambda` is local
    :math:`\Lambda \equiv \bigotimes_i^n\Lambda_i`.

    Args:
        bitstring: The bitstring corresponding to a computational basis state.
            E.g., '01...0':math:`:=|0\rangle|1\rangle...|0\rangle`.
        paulistring: The local Pauli measurement performed on each qubit.
            e.g.'XY...Z' means perform local X-basis measurement on the
            1st qubit, local Y-basis measurement the 2nd qubit, local Z-basis
            measurement the last qubit in the circuit.
        locality: The locality of the operator, whose expectation value is
            going to be estimated by the classical shadow. E.g., if the
            operator is the Ising model Hamiltonian with nearest neighbor
            interactions, then locality = 2.

    Returns:
        A dictionary of Pauli fidelity bit_string: :math:`\{{f}_b\}`.
        If the locality is :math:`w < n`, then derive the output's keys from
        the bit_string. Ensure that the number of 1s in the keys is less
        than or equal to w. The corresponding Pauli fidelity is the product of
        local Pauli fidelity where the associated locus in the keys are '1'.
    """
    pauli_fidelity = {"Z0": 1.0, "Z1": -1.0}
    local_fidelities = [
        pauli_fidelity.get(p + b, 0.0) for b, p in zip(bitstring, paulistring)
    ]
    num_qubits = len(bitstring)
    bitstrings = valid_bitstrings(num_qubits, max_hamming_weight=locality)
    fidelities = {}
    for bitstring in bitstrings:
        subset_fidelities = compress(local_fidelities, map(int, bitstring))
        fidelities[bitstring] = reduce(mul, subset_fidelities, 1.0)

    return fidelities


def get_pauli_fidelities(
    calibration_outcomes: tuple[list[str], list[str]],
    num_batches: int,
    locality: int | None = None,
) -> dict[str, complex]:
    r"""
    Calculate Pauli fidelities for the calibration circuit. In the notation of
    arXiv:2011.09636, this function estimates the coefficients
    :math:`f_b`, which characterize the (noisy) classical shadow channel
    :math:`\mathcal{M}=\sum_b f_b \Pi_b`.

    Args:
        calibration_outcomes: The `random_pauli_measurement` outcomes for
            the state :math:`|0^n\rangle`.
        num_batches: The number of batches in the median of means estimator.
        locality: The locality of the operator, whose expectation value is
            going to be estimated by the classical shadow. E.g., if the
            operator is the Ising model Hamiltonian with nearest neighbor
            interactions, then locality = 2.

    Returns:
        A :math:`2^n`-dimensional dictionary of Pauli fidelities
        :math:`f_b` for :math:`b = \{0,1\}^{n}`
    """
    means = defaultdict(list)
    for bitstrings, paulistrings in batch_calibration_data(
        calibration_outcomes, num_batches
    ):
        all_fidelities = defaultdict(list)
        for bitstring, paulistring in zip(bitstrings, paulistrings):
            fidelities = get_single_shot_pauli_fidelity(
                bitstring, paulistring, locality=locality
            )
            for b, f in fidelities.items():
                all_fidelities[b].append(f)

        for bitstring, fids in all_fidelities.items():
            means[bitstring].append(sum(fids) / len(fids))

    return {
        bitstring: median(averages) for bitstring, averages in means.items()
    }


def classical_snapshot(
    bitstring: str,
    paulistring: str,
    fidelities: dict[str, float] | None = None,
) -> npt.NDArray[Any]:
    r"""
    Implement a single snapshot state reconstruction
    with calibration of the noisy quantum channel.

    Args:
        bitstring: The bitstring corresponding to the measurement outcome.
        paulistring: String of the applied Pauli measurement on each qubit.
        fidelities: The estimated Pauli fidelities to use for calibration if
            available.

    Returns:
        Reconstructed classical snapshot as a :math:`2^n \times 2^n` matrix.

    Raises:
        ValueError: If the calibration omits any qubit support mask.
    """
    # the calibrated inverse channel is diagonal in the PTM rep., so the
    # per-qubit factors are computed there and converted back to matrices
    I_ptm = operator_ptm_vector_rep(np.eye(2) / np.sqrt(2))
    pi_zero = np.outer(I_ptm, I_ptm)
    pi_one = np.eye(4) - pi_zero
    pi_zero = np.diag(pi_zero)
    pi_one = np.diag(pi_one)

    if isinstance(fidelities, dict):
        num_qubits = len(bitstring)
        if len(fidelities) != 2**num_qubits or any(
            len(mask) != num_qubits or not set(mask) <= {"0", "1"}
            for mask in fidelities
        ):
            raise ValueError(
                "Full state reconstruction requires a Pauli fidelity for "
                "every qubit support mask. Re-run pauli_twirling_calibrate "
                f"with locality={num_qubits}."
            )
        elements = []
        for bits, fidelity in fidelities.items():
            local_rhos = []
            for b1, b2, pauli in zip(bits, bitstring, paulistring):
                # get pi for each qubit based on calibration measurement
                pi = pi_zero if b1 == "0" else pi_one
                # get state for each qubit based on shadow measurement
                state = ZERO_STATE if b2 == "0" else ONE_STATE
                # get U for each qubit based on shadow measurement
                U = PAULI_MAP[pauli]
                local_ptm_vector = pi * operator_ptm_vector_rep(
                    U.conj().T @ state @ U
                )
                local_rhos.append(operator_from_ptm_vector(local_ptm_vector))
            elements.append(
                1 / fidelity * matrix_kronecker_product(local_rhos)
            )
        rho_snapshot = np.sum(elements, axis=0)
    else:
        local_rhos = []
        for bit, pauli in zip(bitstring, paulistring):
            state = ZERO_STATE if bit == "0" else ONE_STATE
            U = PAULI_MAP[pauli]
            # apply inverse of the quantum channel,get PTM vector rep
            local_rho = 3.0 * (U.conj().T @ state @ U) - cirq.unitary(cirq.I)
            local_rhos.append(local_rho)

        rho_snapshot = matrix_kronecker_product(local_rhos)
    return rho_snapshot


def shadow_state_reconstruction(
    shadow_measurement_outcomes: tuple[list[str], list[str]],
    fidelities: dict[str, float] | None = None,
) -> npt.NDArray[Any]:
    """Reconstruct a state approximation as an average over all snapshots.

    Args:
        shadow_measurement_outcomes: Measurement result and the basis
            performing the measurement obtained from `random_pauli_measurement`
            for classical shadow protocol.
        fidelities: The estimated Pauli fidelities to use for calibration if
            available.
    Returns:
        The state reconstructed from the classical shadow protocol as a
        :math:`2^n \times 2^n` density matrix.
    """
    bitstrings, paulistrings = shadow_measurement_outcomes

    return np.mean(
        [
            classical_snapshot(bitstring, paulistring, fidelities)
            for bitstring, paulistring in zip(bitstrings, paulistrings)
        ],
        axis=0,
    )


def _is_qubit_index(qubit: cirq.Qid | int) -> bool:
    return isinstance(qubit, cirq.LineQubit) or (
        isinstance(qubit, (int, np.integer))
        and not isinstance(qubit, (bool, np.bool_))
    )


def _resolve_pauli_qubit_positions(
    pauli: mitiq.PauliString,
    num_qubits: int,
    qubits: Sequence[cirq.Qid | int] | None,
) -> list[int]:
    """Map the sorted support of ``pauli`` to bitstring column positions.

    Args:
        pauli: Single Mitiq Pauli observable.
        num_qubits: Number of qubits (length of each bitstring).
        qubits: Ordered qubits corresponding to each bitstring column. When
            ``None``, columns are assumed to be ``0, ..., num_qubits - 1``.
            When all entries are ``cirq.LineQubit`` or ``int``, ``pauli``'s
            support labels are matched to their column positions; when all
            entries are other ``cirq.Qid`` types (e.g. ``GridQubit`` or
            ``NamedQubit``), positional indices ``0, ..., num_qubits - 1``
            are used.

    Returns:
        Column indices corresponding to ``sorted(pauli.support())``.

    Raises:
        ValueError: If ``qubits`` has an invalid length, contains duplicates
            or booleans, mixes ``LineQubit``/``int`` labels with other
            ``cirq.Qid`` types, or does not cover ``pauli.support()``.
    """
    if qubits is None:
        qubit_index_to_col = {i: i for i in range(num_qubits)}
    else:
        if len(qubits) != num_qubits:
            raise ValueError(
                f"Expected {num_qubits} qubits to match measurement outcome "
                f"length, got {len(qubits)}."
            )
        if not all(
            isinstance(q, cirq.Qid)
            or (
                isinstance(q, (int, np.integer))
                and not isinstance(q, (bool, np.bool_))
            )
            for q in qubits
        ):
            raise ValueError(
                "Each entry in `qubits` must be a `cirq.Qid` or `int`."
            )

        index_flags = [_is_qubit_index(q) for q in qubits]
        if all(index_flags):
            labels: list[int] = []
            for q in qubits:
                if isinstance(q, cirq.LineQubit):
                    labels.append(q.x)
                elif isinstance(q, (int, np.integer)):
                    labels.append(int(q))
            if len(set(labels)) != len(labels):
                raise ValueError("Duplicate qubits found in `qubits`.")
            qubit_index_to_col = {
                label: col for col, label in enumerate(labels)
            }
        elif not any(index_flags):
            if len(set(qubits)) != len(qubits):
                raise ValueError("Duplicate qubits found in `qubits`.")
            qubit_index_to_col = {i: i for i in range(num_qubits)}
        else:
            raise ValueError(
                "Cannot mix `LineQubit` or `int` labels with other "
                "`cirq.Qid` types in `qubits`."
            )

    support = sorted(pauli.support())
    missing = [q for q in support if q not in qubit_index_to_col]
    if missing:
        measured_labels = list(qubit_index_to_col.keys())
        raise ValueError(
            f"Observable {pauli} acts on qubit(s) {missing}, which are not "
            f"among the measured qubits {measured_labels}."
        )

    return [qubit_index_to_col[q] for q in support]


def expectation_estimation_shadow(
    measurement_outcomes: tuple[list[str], list[str]],
    pauli: mitiq.PauliString,
    num_batches: int,
    fidelities: dict[str, float] | None = None,
    qubits: Sequence[cirq.Qid | int] | None = None,
) -> float:
    """Calculate the expectation value of an observable from classical shadows.
    Use median of means to ameliorate the effects of outliers.

    Args:
        measurement_outcomes: A shadow tuple obtained from
            ``random_pauli_measurement``.
        pauli: Single mitiq observable consisting of Pauli operators.
        num_batches: Number of batches to process measurement outcomes in.
        fidelities: The estimated Pauli fidelities to use for calibration if
            available.
        qubits: Optional ordered sequence of qubits (``cirq.Qid`` or ``int``)
            corresponding to the column positions of ``measurement_outcomes``.
            If ``None``, uses the qubit ordering recorded by
            ``random_pauli_measurement`` when available, or defaults to
            ``0, ..., n - 1``.

    Returns:
        Float corresponding to the estimate of the observable expectation
        value.

    Raises:
        ValueError: If ``qubits`` is inconsistent with the measurement
            outcomes, if ``pauli`` acts on qubits not present in the
            measurement outcomes, or if ``fidelities`` contains no entry for
            the support of ``pauli`` (i.e. the observable acts on more qubits
            than the ``locality`` used during calibration).
    """
    bitstrings, paulistrings = measurement_outcomes
    num_qubits = len(bitstrings[0])

    resolved_qubits: Sequence[cirq.Qid | int] | None = qubits
    if resolved_qubits is None and isinstance(
        measurement_outcomes, _ShadowOutcomes
    ):
        resolved_qubits = measurement_outcomes.qubits

    qubit_positions = _resolve_pauli_qubit_positions(
        pauli, num_qubits, resolved_qubits
    )
    if fidelities:
        b = create_string(num_qubits, qubit_positions)
        if b not in fidelities:
            raise ValueError(
                f"Observable {pauli.spec} acts on {len(qubit_positions)} "
                "qubits, but no Pauli fidelity was estimated for its support. "
                "Re-run `pauli_twirling_calibrate` with "
                f"`locality >= {len(qubit_positions)}`."
            )
    filtered_bitstrings = [
        "".join([bitstring[pos] for pos in qubit_positions])
        for bitstring in bitstrings
    ]
    filtered_paulis = [
        "".join([paulistring[pos] for pos in qubit_positions])
        for paulistring in paulistrings
    ]
    filtered_data = (filtered_bitstrings, filtered_paulis)

    means = []
    for bits, paulis in batch_calibration_data(filtered_data, num_batches):
        matching_indices = [i for i, p in enumerate(paulis) if p == pauli.spec]
        if matching_indices:
            matching_bits = (bits[i] for i in matching_indices)
            product = sum((-1) ** bit.count("1") for bit in matching_bits)

            if fidelities:
                product /= fidelities[b]
            else:
                product *= 3 ** len(qubit_positions)

        else:
            product = 0.0

        means.append(product / len(bits))

    return np.real(np.median(means) * pauli.coeff)
