# Copyright (C) Unitary Foundation
#
# This source code is licensed under the GPL license (v3) found in the
# LICENSE file in the root directory of this source tree.

import cirq
import numpy as np
import pytest

from mitiq import Observable, PauliString
from mitiq.observable.pauli import PauliStringCollection


def grouped(*terms):
    return Observable.from_pauli_string_collections(
        *(PauliStringCollection(term) for term in terms)
    )


@pytest.mark.parametrize("extra_canceled_wire", [False, True])
def test_mixed_comparison_uses_physical_labels(extra_canceled_wire):
    xz = PauliString("XZ", support=(0, 1))
    zx = PauliString("XZ", support=(1, 0))
    reversed_xz = PauliString("ZX", support=(1, 0))
    z5 = PauliString("Z", support=(5,))
    extra = (z5, -1 * z5) if extra_canceled_wire else ()
    base = grouped(xz, *extra)
    near = grouped(xz.with_coeff(1 + 1e-7), *extra)

    # Actual expectation references, independent of the equality operation.
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.H(q0), cirq.I(q1))

    def execute(circuit: cirq.Circuit) -> np.ndarray:
        return cirq.final_density_matrix(circuit)

    assert Observable(xz).expectation(circuit, execute) == pytest.approx(1)
    assert Observable(zx).expectation(circuit, execute) == pytest.approx(0)
    assert base != zx
    assert near == reversed_xz


@pytest.mark.parametrize("large", [1e16, 2**25])
def test_grouped_duplicates_do_not_switch_numeric_models(large):
    x = PauliString("X", support=(14,))
    z = PauliString("Z", support=(14,))
    source = grouped(*(x.with_coeff(c) for c in (large, 1, -large)))
    value_from_matrix = source.matrix()[0, 1].real.item()
    # The quantized legacy matrix can still lose the residual or produce
    # one far larger than it. Equality is now independent of that artifact.
    assert not np.isclose(value_from_matrix, 1)
    assert source == Observable(x)
    assert source == Observable(x.with_coeff(1 + 1e-15))
    assert source != Observable(x.with_coeff(value_from_matrix))
    assert source != grouped(z, -1 * z)


def test_small_residual_is_not_compared_using_float32_rounding():
    x = PauliString("X", support=(9,))
    source = grouped(*(x.with_coeff(c) for c in (1, 1e-7, -1)))
    artifact = Observable(x.with_coeff(2**-23))
    assert np.array_equal(source.matrix(), artifact.matrix())
    assert source == Observable(x.with_coeff(1e-7))
    assert source == Observable(x.with_coeff(1e-7 + 1e-16))
    assert source != artifact


def test_distinct_terms_also_use_a_deterministic_comparison_order():
    identity = PauliString("I", coeff=1e16)
    z0 = PauliString("Z", coeff=-1e16, support=(0,))
    z1 = PauliString("Z", support=(1,))
    left = grouped(identity, z1, z0)
    reordered = grouped(identity, z0, z1)
    near = grouped(identity, z0, z1.with_coeff(1 + 1e-7))
    assert left == reordered
    assert left == near
    assert reordered == near


def test_canceled_wire_cannot_switch_equality_tolerance():
    x = PauliString("X", support=(0,))
    z = PauliString("Z", support=(9,))
    source = grouped(x, *(z.with_coeff(c) for c in (1, 1e-7, -1, -1e-7)))
    almost_x = x.with_coeff(1.0 + 1e-7)
    near = Observable(almost_x)
    near_with_raw_extra_wire = grouped(almost_x, z, -1 * z)
    assert near == near_with_raw_extra_wire
    assert source == near
    assert source == near_with_raw_extra_wire


def test_ordinary_matrix_entry_tolerance_is_preserved():
    z = PauliString("Z", coeff=1 + 2j, support=(5,))
    left = Observable(z, PauliString("I", coeff=1e-5))
    near = Observable(z, PauliString("I", coeff=1.1e-5))
    far = Observable(z, PauliString("I", coeff=1e-2))
    assert not np.isclose(1e-5, 1.1e-5)
    assert left == near
    assert left != far


def test_different_supports_have_consistent_conservative_tolerance():
    identity = PauliString("I")
    z = PauliString("Z", support=(0,))
    plain = Observable(identity)
    with_raw_extra_wire = grouped(identity, z.with_coeff(0))
    different = Observable(identity, z.with_coeff(1e-6))
    assert np.allclose(plain.matrix([0]), different.matrix([0]))
    assert plain == with_raw_extra_wire
    assert plain != different
    assert with_raw_extra_wire != different


def test_tiny_complex_cross_support_difference_can_be_certified():
    x = PauliString("X", coeff=7e-9j, support=(11,))
    y = PauliString("Y", coeff=7e-9, support=(11,))
    z = PauliString("Z", coeff=7e-9, support=(11,))
    empty = Observable()
    assert grouped(x, z) == empty
    assert grouped(x, y) != empty


def test_nonoverlapping_sparse_support_is_not_relabelled(monkeypatch):
    wires = tuple(i * 1000 for i in range(40))
    left = Observable(PauliString("Z" * len(wires), support=wires))
    right = Observable(
        PauliString("Z" * len(wires), support=tuple(i + 1 for i in wires))
    )

    def no_dense(*args, **kwargs):
        pytest.fail("comparison should not allocate a wide matrix")

    monkeypatch.setattr(Observable, "matrix", no_dense)
    monkeypatch.setattr(PauliString, "matrix", no_dense)
    assert left != right


def test_canceled_wide_raw_support_only_compares_retained_terms(monkeypatch):
    z = PauliString("Z", support=(0,))
    wide = PauliString("Z" * 35, support=range(1, 36))
    left = grouped(z, wide, -1 * wide)
    right = grouped(z.with_coeff(1 + 1e-7), wide, -1 * wide)
    original_observable = Observable.matrix
    original_pauli = PauliString.matrix

    def observable_matrix(self, order=None):
        assert len(self.qubit_indices if order is None else order) <= 1
        return original_observable(self, order)

    def pauli_matrix(self, order=None):
        assert len(self.support() if order is None else order) <= 1
        return original_pauli(self, order)

    monkeypatch.setattr(Observable, "matrix", observable_matrix)
    monkeypatch.setattr(PauliString, "matrix", pauli_matrix)
    assert left == right


def test_zero_identity_and_different_nonzero_support_sizes():
    zero = Observable()
    i = PauliString("I", support=(100,))
    assert Observable(i) == i
    assert zero == grouped(i, -1 * i)
    assert Observable(PauliString("Z")) != Observable(PauliString("ZZ"))
    assert Observable(PauliString("Z")) != object()


def test_subclass_matrix_override_is_not_replaced_by_canonical_terms():
    class TwiceZ(Observable):
        def matrix(self, qubit_indices=None):
            return 2 * super().matrix(qubit_indices)

    z = PauliString("Z")
    assert TwiceZ(z) != Observable(z)
    assert TwiceZ(z) == Observable(z.with_coeff(2))
    assert TwiceZ(z) != Observable(PauliString("ZZ"))


def test_small_difference_survives_large_paired_terms():
    scale = 2**54
    common = (
        PauliString("I", coeff=scale),
        PauliString("Z", coeff=-scale, support=(1,)),
        PauliString("X", coeff=0.25, support=(0,)),
    )
    left = grouped(*common, PauliString("Z", support=(0,)))
    right = grouped(*common)
    assert not np.allclose(left.matrix(), right.matrix())
    assert left != right
    assert right != left


def test_subclass_with_paulis_accessor_uses_inherited_matrix_terms():
    class ReportedPaulis(Observable):
        @property
        def paulis(self):
            return [PauliString("X", support=(7,))]

    z = PauliString("Z", support=(7,))
    left = ReportedPaulis(z)
    assert left == left
    assert left == Observable(z)
    assert Observable(z) == left


def test_overflowed_coefficient_difference_is_not_equal():
    z = PauliString("Z", coeff=1e308)
    left = Observable(z)
    right = Observable(-1 * z)
    assert left != right


def test_large_finite_complex_cross_support_comparison_does_not_raise():
    # Isolate equality from legacy near-zero checks in construction.
    large = grouped(PauliString("Z", coeff=1.6e308 + 1.6e308j, support=(4,)))
    assert large != Observable()
    assert large != Observable(PauliString("Z", support=(5,)))
