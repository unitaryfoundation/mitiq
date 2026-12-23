# Copyright (C) Unitary Foundation
#
# This source code is licensed under the GPL license (v3) found in the
# LICENSE file in the root directory of this source tree.

"""Defines utilities for efficiently running collections of circuits generated
by error mitigation techniques to compute expectation values."""

import inspect
import typing
import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, cast, get_args, get_origin

import numpy as np
import numpy.typing as npt
from cirq import FrozenCircuit

from mitiq import QPROGRAM, MeasurementResult, QuantumResult
from mitiq.interface import convert_to_mitiq
from mitiq.observable.observable import Observable
from mitiq.observable.pauli import PauliString

_BATCHED_ORIGINS = frozenset({list, tuple, Iterable, Sequence})
_FullOutput = tuple[float, dict[str, Any]]


def _set_mitigated_return_type(
    wrapper: Callable[..., Any],
    *,
    can_batch: bool,
    full_output: bool = False,
) -> None:
    """Advertise the mitigated result without changing the backend's hints."""
    # functools.wraps shares the backend's annotations with the wrapper.
    annotations = wrapper.__annotations__.copy()
    if full_output:
        annotations["return"] = list[_FullOutput] if can_batch else _FullOutput
    else:
        annotations["return"] = list[float] if can_batch else float
    wrapper.__annotations__ = annotations


@dataclass(frozen=True)
class _CircuitKey:
    """Hash by the Cirq conversion, but also compare Qiskit circuits
    directly because conversion can lose classical register structure.
    """

    frozen: FrozenCircuit
    original: QPROGRAM | None = field(hash=False)


def _classify_return_type(
    return_type: Any,
) -> tuple[Literal["float", "density_matrix", "measurement"] | None, bool]:
    """Classify an executor's return-type annotation.

    Returns ``(category, is_batched)``. ``category`` is ``'float'``,
    ``'density_matrix'``, ``'measurement'``, or ``None`` for
    annotated-but-unrecognized types. ``is_batched`` is ``True`` when the
    annotation is a collection (e.g. ``list[np.ndarray]``).

    Untyped executors (``return_type is None``) default to ``'float'``.
    All ndarray variants (``np.ndarray``, ``npt.NDArray[Any]``,
    ``npt.NDArray[np.complex64]``, etc.) map to ``'density_matrix'``.
    """
    if return_type is None:
        return "float", False

    # A value and its metadata describe one circuit, not a batch.
    if return_type == _FullOutput:
        return None, False

    origin = get_origin(return_type)
    if origin in _BATCHED_ORIGINS:
        args = get_args(return_type)
        element: Any = args[0] if args else None
        is_batched = True
    else:
        element = return_type
        is_batched = False

    if element is float:
        return "float", is_batched
    elif element is MeasurementResult:
        return "measurement", is_batched
    elif element is not None and (
        element is np.ndarray or get_origin(element) is np.ndarray
    ):
        return "density_matrix", is_batched
    else:
        return None, is_batched


class Executor:
    """Tool for efficiently scheduling/executing quantum programs and storing
    the results.

    Args:
        executor: A function which inputs a program and outputs a
            ``mitiq.QuantumResult``, or inputs a sequence of programs and
            outputs a sequence of ``mitiq.QuantumResult`` s.
        max_batch_size: Maximum number of programs that can be sent in a
            single batch (if the executor is batched).
    """

    def __init__(
        self,
        executor: Callable[[QPROGRAM | Sequence[QPROGRAM]], Any],
        max_batch_size: int = 75,
    ) -> None:
        self._executor = executor

        # Resolve the executor's return-type annotation. ``get_type_hints``
        # evaluates stringized (PEP 563) annotations back into concrete types,
        # so executors defined in modules using
        # ``from __future__ import annotations`` are still detected correctly.
        # It evaluates *all* annotations, so it raises ``NameError`` when any
        # of them is an unresolvable forward reference (e.g. a name imported
        # only under ``typing.TYPE_CHECKING``) and ``TypeError`` on some
        # callables it cannot introspect. In those cases fall back to the raw
        # (possibly stringized) annotations, preserving the previous behavior.
        try:
            executor_annotation = typing.get_type_hints(executor)
        except (NameError, TypeError):
            executor_annotation = inspect.getfullargspec(executor).annotations
        self._executor_return_type = executor_annotation.get("return")
        self._result_category, self._is_batched = _classify_return_type(
            self._executor_return_type
        )
        self._max_batch_size = max_batch_size

        self._executed_circuits: list[QPROGRAM] = []
        self._quantum_results: list[QuantumResult] = []

        self._calls_to_executor: int = 0

    @property
    def can_batch(self) -> bool:
        """Returns True if the executor is recognized as a "batched executor",
        else False.

        A batched executor returns a collection of results. Common return
        annotations include:

        * ``Iterable[QuantumResult]``
        * ``List[QuantumResult]``/``list[QuantumResult]``
        * ``Sequence[QuantumResult]``
        * ``Tuple[QuantumResult]``/``tuple[QuantumResult]``

        A ``(value, metadata)`` pair from ``full_output=True`` represents
        one circuit. Use :meth:`run` to retrieve these pairs or disable
        ``full_output`` to use :meth:`evaluate`.

        Batched executors can *run several quantum programs in a single call*.

        Returns:
            True if the executor is detected as batched, else False.
        """
        return self._is_batched

    @property
    def executed_circuits(self) -> list[QPROGRAM]:
        return self._executed_circuits

    @property
    def quantum_results(self) -> list[QuantumResult]:
        return self._quantum_results

    @property
    def calls_to_executor(self) -> int:
        return self._calls_to_executor

    def evaluate(
        self,
        circuits: QPROGRAM | list[QPROGRAM],
        observable: Observable | None = None,
        force_run_all: bool = True,
        **kwargs: Any,
    ) -> list[float]:
        """Returns the expectation value Tr[ρ O] for each circuit in
        ``circuits`` where O is the observable provided or implicitly defined
        by the ``executor``. (The observable is implicitly defined when the
        ``executor`` returns float(s).)

        All executed circuits are stored in ``self.executed_circuits``, and all
        quantum results are stored in ``self.quantum_results``.

        Args:
            circuits: A single circuit or list of circuits.
            observable: Observable O in the expression Tr[ρ O]. If None,
                the ``executor`` must return a float (which corresponds to
                Tr[ρ O] for a specific, fixed observable O).
            force_run_all: If True, force every circuit in the input sequence
                to be executed (if some are identical). Else, detects identical
                circuits and runs a minimal set.

        Returns:
            List of real valued expectation values.
        """
        if not isinstance(circuits, list):
            circuits = [circuits]

        warn_non_hermitian = False
        if observable:
            if isinstance(observable, PauliString):
                if observable.coeff.imag > 0.0001:
                    warn_non_hermitian = True
            elif isinstance(observable, Observable):
                if any(
                    pauli.coeff.imag > 0.0001 for pauli in observable._paulis
                ):
                    warn_non_hermitian = True
        if warn_non_hermitian:
            warnings.warn(
                "Expected observable to be hermitian. Continue with caution."
            )

        # Reject unsupported result types before running any circuits.
        if self._result_category is None:
            message = (
                f"Could not parse executed results from executor with type "
                f"{self._executor_return_type}."
            )
            if self._executor_return_type in (_FullOutput, list[_FullOutput]):
                message += (
                    " Use ``Executor.run`` to get the values with their "
                    "metadata, or set ``full_output=False``."
                )
            raise ValueError(message)

        # Check executor and observable compatibility.
        if self._result_category == "float" and observable is not None:
            if self._executor_return_type is not None:
                raise ValueError(
                    "When using an executor which returns a float-like "
                    "result, measurements should be added before the circuit "
                    "is executed instead of with an observable."
                )
            else:
                raise ValueError(
                    "When using an observable, the return type of the "
                    "executor must be specified using typehinting."
                )
        elif observable is None:
            if self._result_category == "density_matrix":
                raise ValueError(
                    "When using a density matrix result, an observable "
                    "is required."
                )
            elif self._result_category == "measurement":
                raise ValueError(
                    "When using a measurement, or bitstring, like result, an "
                    "observable is required."
                )

        # Get all required circuits to run.
        if observable is not None and self._result_category == "measurement":
            result_step = observable.ngroups
            if result_step == 0:
                return [0.0] * len(circuits)
            all_circuits = [
                circuit_with_measurements
                for circuit in circuits
                for circuit_with_measurements in observable.measure_in(circuit)
            ]
        else:
            all_circuits = circuits
            result_step = 1

        # Run all required circuits.
        all_results = self.run(all_circuits, force_run_all, **kwargs)

        # Parse the results.
        if self._result_category == "float":
            results = np.real_if_close(
                cast(Sequence[float], all_results)
            ).tolist()

        elif self._result_category == "density_matrix":
            observable = cast(Observable, observable)
            all_results = cast(list[npt.NDArray[np.complex64]], all_results)
            results = [
                observable._expectation_from_density_matrix(density_matrix)
                for density_matrix in all_results
            ]

        else:
            observable = cast(Observable, observable)
            all_results = cast(list[MeasurementResult], all_results)
            results = [
                observable._expectation_from_measurements(
                    all_results[i : i + result_step]
                )
                for i in range(0, len(all_results), result_step)
            ]

        return results

    def run(
        self,
        circuits: QPROGRAM | Sequence[QPROGRAM],
        force_run_all: bool = True,
        **kwargs: Any,
    ) -> Sequence[QuantumResult]:
        """Runs all input circuits using the least number of possible calls to
        the executor.

        Args:
            circuits: Circuit or sequence thereof to execute with the executor.
            force_run_all: If True, force every circuit in the input sequence
                to be executed (if some are identical). Else, detects identical
                circuits and runs a minimal set.
        """
        if not isinstance(circuits, Sequence):
            circuits = [circuits]

        start_result_index = len(self._quantum_results)

        if force_run_all:
            to_run = circuits
        else:
            # Use Cirq only for deduplication. A round trip can lose data
            # such as wire labels, so execute the first original circuit.
            unique: dict[_CircuitKey, int] = {}
            indices = []
            to_run = []
            for circuit in circuits:
                converted, frontend = convert_to_mitiq(circuit)
                key = _CircuitKey(
                    converted.freeze(),
                    circuit if frontend == "qiskit" else None,
                )
                index = unique.setdefault(key, len(to_run))
                if index == len(to_run):
                    to_run.append(circuit)
                indices.append(index)

        if not self.can_batch:
            for circuit in to_run:
                self._call_executor(circuit, **kwargs)

        else:
            stop = len(to_run)
            step = self._max_batch_size
            for i in range(int(np.ceil(stop / step))):
                batch = to_run[i * step : (i + 1) * step]
                self._call_executor(batch, **kwargs)

        results = self._quantum_results[start_result_index:]

        if not force_run_all:
            results = [results[i] for i in indices]

        return self._post_run(results)

    def _post_run(
        self, results: Sequence[QuantumResult]
    ) -> Sequence[QuantumResult]:
        """Post-processes the measurement results.
        For example, this method can be overridden by a
        readout error mitigation function.
        """
        return results

    def _call_executor(
        self, to_run: QPROGRAM | Sequence[QPROGRAM], **kwargs: Any
    ) -> None:
        """Calls the executor on the input circuit(s) to run. Stores the
        executed circuits in ``self._executed_circuits`` and the quantum
        results in ``self._quantum_results``.

        Args:
            to_run: Circuit(s) to run.
        """
        result = self._executor(to_run, **kwargs)
        self._calls_to_executor += 1

        if self.can_batch:
            self._quantum_results.extend(result)
            self._executed_circuits.extend(to_run)
        else:
            self._quantum_results.append(result)
            self._executed_circuits.append(to_run)
