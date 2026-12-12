# Copyright (C) Unitary Foundation
#
# This source code is licensed under the GPL license (v3) found in the
# LICENSE file in the root directory of this source tree.

import copy
from collections import defaultdict
from collections.abc import Callable, Iterable
from math import fsum
from typing import cast

import cirq
import numpy as np
import numpy.typing as npt

from mitiq import QPROGRAM, MeasurementResult, QuantumResult
from mitiq.observable.pauli import PauliString, PauliStringCollection
from mitiq.typing import Numeric


class Observable:
    """A quantum observable typically used to compute its mitigated expectation
    value.

    Args:
        paulis: PauliStrings used to define the observable.
    """

    def __init__(self, *paulis: PauliString) -> None:
        self._paulis = _combine_duplicate_pauli_strings(paulis)
        self._groups: list[PauliStringCollection]
        self._ngroups: int
        self.partition()

    @staticmethod
    def from_pauli_string_collections(
        *pauli_string_collections: PauliStringCollection,
    ) -> "Observable":
        """Creates an ``Observable`` from one or more ``PauliStringCollection``
            instances.

        Args:
            pauli_string_collections: One or more collections of Pauli strings
                used to define the observable.

        Returns:
            An ``Observable`` containing the given Pauli string collections.
        """
        obs = Observable()
        obs._groups = list(pauli_string_collections)
        obs._ngroups = len(pauli_string_collections)
        obs._paulis = [
            pauli
            for pauli_string_collection in pauli_string_collections
            for pauli in pauli_string_collection.elements
        ]
        return obs

    @property
    def nterms(self) -> int:
        return len(self._paulis)

    def _qubits(self) -> set[cirq.Qid]:
        """Returns all qubits acted on by the Observable."""
        return {q for pauli in self._paulis for q in pauli._pauli.qubits}

    @property
    def paulis(self) -> list[PauliString]:
        return self._paulis

    @property
    def qubit_indices(self) -> list[int]:
        return [cast(cirq.LineQubit, q).x for q in sorted(self._qubits())]

    @property
    def nqubits(self) -> int:
        return len(self.qubit_indices)

    def __mul__(
        self, other: "Observable | PauliString | Numeric"
    ) -> "Observable":
        if isinstance(other, (PauliString, int, float, complex)):
            return Observable(*[pauli * other for pauli in self._paulis])
        elif isinstance(other, Observable):
            return Observable(
                *[
                    pauli * other_pauli
                    for pauli in self._paulis
                    for other_pauli in other._paulis
                ]
            )
        return NotImplemented

    def __rmul__(self, other: "PauliString | Numeric") -> "Observable":
        if isinstance(other, (PauliString, int, float, complex)):
            return Observable(*[other * pauli for pauli in self._paulis])
        return NotImplemented

    @property
    def groups(self) -> list[PauliStringCollection]:
        return self._groups

    @property
    def ngroups(self) -> int:
        return self._ngroups

    def partition(self, seed: int | None = None) -> None:
        """Partitions the observable's Pauli strings into commuting groups.

        This method groups the ``PauliStringCollection`` instances such that
        each group consists of mutually commuting operators, which can be
        measured together in a quantum circuit.

        Note:
            This method randomizes the way in which the list of
            paulis is partitioned.

        Args:
            seed: An optional seed for shuffling to ensure deterministic
                behavior when partitioning.
        """
        rng = np.random.RandomState(seed)

        psets: list[PauliStringCollection] = []
        paulis = copy.deepcopy(self._paulis)
        rng.shuffle(paulis)  # type: ignore

        while paulis:
            pauli = paulis.pop()
            added = False
            for i, pset in enumerate(psets):
                if pset.can_add(pauli):
                    pset.add(pauli)
                    added = True
                    break

            if not added:
                psets.append(PauliStringCollection(pauli))

        self._groups = psets
        self._ngroups = len(self._groups)

    def measure_in(self, circuit: QPROGRAM) -> list[QPROGRAM]:
        """Given a quantum circuit, this method returns a list of circuits
        where each circuit corresponds to a different group of commuting Pauli
        strings, which allows measurement in the appropriate basis.

        Args:
            circuit: The quantum circuit in which the observable should be
            measured.

        Returns:
            A list of quantum circuits with the appropriate measurement
            settings for each group of Pauli strings.
        """
        return [pset.measure_in(circuit) for pset in self._groups]

    def matrix(
        self,
        qubit_indices: list[int] | None = None,
    ) -> npt.NDArray[np.complex64]:
        """Returns the (potentially very large) matrix of the ``Observable``.

        Args:
            qubit_indices: Optional list of qubit indices specifying the order
            of qubits in the matrix representation. If None, the default
            ordering from `self.qubit_indices` is used.

        Returns:
            A ``NumPy`` array representing the matrix form of the observable.
        """
        if qubit_indices is None:
            qubit_indices = self.qubit_indices
        n = len(qubit_indices)

        obs_matrix = np.zeros(shape=(2**n, 2**n), dtype=np.complex64)
        for pauli in self._paulis:
            obs_matrix += pauli.matrix(qubit_indices_to_include=qubit_indices)

        return obs_matrix

    def expectation(
        self, circuit: QPROGRAM, execute: Callable[[QPROGRAM], QuantumResult]
    ) -> complex:
        """Computes the expectation value of the observable.

        This method executes the given quantum circuit and estimates the
        expectation value of the observable based on the measurement results.

        Args:
            circuit: The quantum circuit to be executed.
            execute: A function that takes a quantum circuit as input and
            returns a QuantumResult containing measurement outcomes.

        Returns:
            The expectation value of the observable.
        """
        from mitiq.executor import Executor  # Avoid circular import.

        return Executor(execute).evaluate(circuit, observable=self)[0]

    def _expectation_from_measurements(
        self, measurements: list[MeasurementResult]
    ) -> complex:
        return sum(
            pset._expectation_from_measurements(bitstrings)
            for (pset, bitstrings) in zip(self._groups, measurements)
        )

    def _expectation_from_density_matrix(
        self, density_matrix: npt.NDArray[np.complex64]
    ) -> complex:
        observable_matrix = self.matrix()

        if density_matrix.shape != observable_matrix.shape:
            nqubits = int(np.log2(density_matrix.shape[0]))
            density_matrix = cirq.partial_trace(
                np.reshape(density_matrix, [2, 2] * nqubits),
                keep_indices=self.qubit_indices,
            ).reshape(observable_matrix.shape)

        return np.real_if_close(
            np.trace(density_matrix @ observable_matrix)
        ).item()

    def __str__(self) -> str:
        return " + ".join(map(str, self._paulis))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, (Observable, PauliString)):
            return NotImplemented

        # Preserve custom matrix implementations, outside Pauli comparison.
        base = Observable if isinstance(other, Observable) else PauliString
        if (
            type(self).matrix is not Observable.matrix
            or type(other).matrix is not base.matrix
        ):
            left_matrix, right_matrix = self.matrix(), other.matrix()
            return left_matrix.shape == right_matrix.shape and np.allclose(
                left_matrix, right_matrix
            )

        other_paulis = (
            other._paulis if isinstance(other, Observable) else [other]
        )
        left = _comparison_coefficients(self._paulis)
        right = _comparison_coefficients(other_paulis)
        if left is None or right is None:
            return False
        if left == right:
            return True

        difference = {
            pauli: delta
            for pauli in left.keys() | right.keys()
            if (delta := left.get(pauli, 0j) - right.get(pauli, 0j)) != 0
        }
        if not all(np.isfinite(delta) for delta in difference.values()):
            return False

        qubits = {q for pauli in left for q in pauli.support()}
        if qubits != {q for pauli in right for q in pauli.support()}:
            return _small_pauli_difference(difference)

        order = sorted(qubits)
        # Form A - B before materializing matrices, so a small difference
        # cannot vanish amid large terms shared by both operands.
        entry_error = np.abs(_comparison_matrix(difference, order))
        scale = np.abs(_comparison_matrix(right, order))
        return bool(
            np.all(
                np.isfinite(entry_error)
                & np.isfinite(scale)
                & (entry_error <= 1e-8 + 1e-5 * scale)
            )
        )


def _comparison_coefficients(
    paulis: Iterable[PauliString],
) -> dict[PauliString, complex] | None:
    # Collections need not combine duplicate terms before comparison.
    groups: defaultdict[PauliString, list[complex]] = defaultdict(list)
    for pauli in paulis:
        groups[pauli.with_coeff(1)].append(pauli.coeff)
    coefficients = {}
    for pauli, values in groups.items():
        try:
            coeff = complex(
                fsum(c.real for c in values), fsum(c.imag for c in values)
            )
        except (ValueError, OverflowError):
            return None
        if not np.isfinite(coeff):
            return None
        if coeff != 0:
            coefficients[pauli] = coeff
    return coefficients


def _comparison_matrix(
    coefficients: dict[PauliString, complex], order: list[int]
) -> npt.NDArray[np.complex128]:
    n = 2 ** len(order)
    matrix = np.zeros((n, n), dtype=np.complex128)
    # Both operands use the same physical basis and a stable term order.
    ordered_paulis = sorted(
        coefficients, key=lambda p: (sorted(p.support()), p.spec)
    )
    for pauli in ordered_paulis:
        matrix += coefficients[pauli] * pauli.matrix(order)
    return matrix


def _small_pauli_difference(difference: dict[PauliString, complex]) -> bool:
    # Different flip sets occupy disjoint matrix entries. Certify absolute
    # closeness without constructing a matrix over the union of supports.
    bounds: defaultdict[frozenset[cirq.Qid], complex] = defaultdict(complex)
    for pauli, delta in difference.items():
        flips = frozenset(
            q for q, gate in pauli._pauli.items() if gate in (cirq.X, cirq.Y)
        )
        if sum(gate == cirq.Y for gate in pauli._pauli.values()) % 2:
            delta *= 1j
        bounds[flips] += complex(abs(delta.real), abs(delta.imag))
    # Check the nonnegative components first: taking abs() of a large
    # finite complex bound can overflow before it can be rejected.
    atol = 1e-8
    return all(
        bound.real <= atol and bound.imag <= atol and abs(bound) <= atol
        for bound in bounds.values()
    )


def _combine_duplicate_pauli_strings(
    paulis: Iterable[PauliString],
) -> list[PauliString]:
    """Combines duplicate PauliStrings by adding their coefficients.
    Discards paulis with zero coefficients.

    Returns: deduped list of PauliStrings.
    """
    pauli_string_coefficients: defaultdict[PauliString, complex] = defaultdict(
        complex
    )
    for pauli_string in paulis:
        cache_key = pauli_string.with_coeff(1)
        pauli_string_coefficients[cache_key] += pauli_string.coeff
    return [
        pauli_string.with_coeff(coeff)
        for (pauli_string, coeff) in pauli_string_coefficients.items()
        if not np.isclose(coeff, 0.0)
    ]
