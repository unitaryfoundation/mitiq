# Copyright (C) Unitary Foundation
# Portions of this code have been adapted from PennyLane's tutorial
# on Classical Shadows.
# Original authors: PennyLane developers: Brian Doolittle, Roeland Wiersema
# Tutorial link: https://pennylane.ai/qml/demos/tutorial_classical_shadows
#
# This source code is licensed under the GPL license (v3) found in the
# LICENSE file in the root directory of this source tree.

"""Defines utility functions for classical shadows protocol."""

from collections.abc import Generator, Sequence

import cirq
import numpy as np
import numpy.typing as npt

import mitiq


class _ShadowOutcomes(tuple[list[str], list[str]]):
    """2-tuple ``(bitstrings, pauli_strings)`` carrying measured qubit order.

    Behaves identically to a plain ``tuple[list[str], list[str]]`` while
    retaining the ordered ``qubits`` associated with each bitstring column so
    post-processing can map :class:`~mitiq.PauliString` supports onto the
    corresponding columns even when qubits are non-contiguous or reordered.
    """

    qubits: tuple[cirq.Qid, ...] | None

    def __new__(
        cls,
        bitstrings: list[str],
        pauli_strings: list[str],
        qubits: Sequence[cirq.Qid] | None = None,
    ) -> "_ShadowOutcomes":
        obj = super().__new__(cls, (bitstrings, pauli_strings))
        obj.qubits = tuple(qubits) if qubits is not None else None
        return obj

    def __reduce__(
        self,
    ) -> tuple[
        type["_ShadowOutcomes"],
        tuple[list[str], list[str], tuple[cirq.Qid, ...] | None],
    ]:
        return (type(self), (self[0], self[1], self.qubits))


def create_string(str_len: int, loc_list: list[int]) -> str:
    """
    This function returns a string of length ``str_len`` with 1s at the
    locations specified by ``loc_list`` and 0s elsewhere.

    Args:
        str_len: The length of the string.
        loc_list: A list of integers indices specifying the locations of 1s in
            the string.
    Returns:
        A bitstring constructed as above.

    Example:
        A basic example::

            create_string(5, [1, 3])
            >>> "01010"
    """
    return "".join(
        map(lambda i: "1" if i in set(loc_list) else "0", range(str_len))
    )


def valid_bitstrings(
    num_qubits: int, max_hamming_weight: int | None = None
) -> list[str]:
    """Return all bitstrings on ``num_qubits`` bits up to a Hamming weight.

    Args:
        num_qubits: The number of bits in each bitstring.
        max_hamming_weight: If provided, only bitstrings whose Hamming weight
            (number of 1s) is at most this value are returned. Must be >= 1.

    Returns:
        A lexicographically ordered list of all valid bitstrings on
        ``num_qubits`` bits, optionally filtered to a maximum Hamming weight.

    Raises:
        ValueError: If ``max_hamming_weight`` is provided and less than 1.
    """
    if max_hamming_weight and max_hamming_weight < 1:
        raise ValueError(
            "max_hamming_weight must be greater than 0. "
            f"Got {max_hamming_weight}."
        )

    if not max_hamming_weight or max_hamming_weight >= num_qubits:
        return [bin(i)[2:].zfill(num_qubits) for i in range(2**num_qubits)]

    bitstrings = []
    mask = 0
    stop = 1 << num_qubits
    while mask < stop:
        bitstrings.append(bin(mask)[2:].zfill(num_qubits))
        if mask.bit_count() + 1 > max_hamming_weight:
            # Smaller increments would add ones below the lowest set bit.
            # Carry through that bit to reach the next valid mask.
            mask += mask & -mask
        else:
            mask += 1
    return bitstrings


def fidelity(
    sigma: npt.NDArray[np.complex64], rho: npt.NDArray[np.complex64]
) -> float:
    """
    Calculate the fidelity between two states.

    Delegates to :func:`cirq.fidelity`, which uses the squared convention: the
    fidelity of a state with itself is 1, and the fidelity between a pure state
    :math:`|\\psi\\rangle` and a density matrix is
    :math:`\\langle\\psi|\\rho|\\psi\\rangle`.

    Args:
        sigma: A state in terms of square matrix or vector.
        rho: A state in terms square matrix or vector.

    Returns:
        Scalar corresponding to the fidelity.
    """
    if sigma.ndim not in (1, 2) or rho.ndim not in (1, 2):
        raise ValueError("Invalid input dimensions")

    # Validation stays off because calibrated shadow reconstructions are
    # unnormalized PTM vectors rather than states. The explicit ``qid_shape``
    # lets Cirq tell a density matrix apart from a state tensor.
    return float(
        cirq.fidelity(
            sigma,
            rho,
            qid_shape=(sigma.shape[0],),
            validate=False,
        )
    )


def batch_calibration_data(
    data: tuple[list[str], list[str]], num_batches: int
) -> Generator[tuple[list[str], list[str]], None, None]:
    """Split calibration data into ``num_batches`` equal-sized chunks.

    Args:
        data: The random Pauli measurement outcomes.
        num_batches: Number of batches to split the data into.

    Yields:
        Tuples of bit strings and pauli strings.
    """
    bits, paulis = data
    batch_size = len(bits) // num_batches
    for i in range(num_batches):
        start = i * batch_size
        yield (
            bits[start : start + batch_size],
            paulis[start : start + batch_size],
        )


def n_measurements_tomography_bound(epsilon: float, num_qubits: int) -> int:
    """
    This function returns the minimum number of classical shadows required
    for state reconstruction for achieving the desired accuracy.

    Args:
        epsilon: The error on the estimator.
        num_qubits: The number of qubits in the system.

    Returns:
        An integer that gives the number of snapshots required to satisfy the
        shadow bound.
    """
    return int(34 * (4**num_qubits) * epsilon ** (-2))


def local_clifford_shadow_norm(obs: mitiq.PauliString) -> float:
    """
    Calculate shadow norm of an operator with random unitary sampled from local
    Clifford group.

    Args:
        obs: A self-adjoint operator, i.e. mitiq.PauliString with real
            coefficient.
    Returns:
        Shadow norm when unitary ensemble is local Clifford group.
    """
    opt = obs.matrix()
    norm = (
        np.linalg.norm(
            opt - np.trace(opt) / 2 ** int(np.log2(opt.shape[0])),
            ord=np.inf,
        )
        ** 2
    )
    return float(norm)


def n_measurements_opts_expectation_bound(
    error: float,
    observables: list[mitiq.PauliString],
    failure_rate: float,
) -> tuple[int, int]:
    """
    This function returns the minimum number of classical shadows required and
    the number of groups "k" into which we need to split the shadows for
    achieving the desired accuracy and failure rate in operator expectation
    value estimation.

    Args:
        error: The error on the estimator.
        observables: List of mitiq.PauliString corresponding to the
            observables we intend to measure.
        failure_rate: Rate of failure for the bound to hold.

    Returns:
        Integers quantifying the number of snapshots required to satisfy
        the shadow bound and the chunk size required to attain the specified
        failure rate.
    """
    M = len(observables)
    K = 2 * np.log(2 * M / failure_rate)

    N = 34 * max(local_clifford_shadow_norm(o) for o in observables) / error**2
    return int(np.ceil(N * K)), int(K)
