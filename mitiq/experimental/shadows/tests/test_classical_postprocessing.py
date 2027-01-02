# Copyright (C) Unitary Foundation
#
# This source code is licensed under the GPL license (v3) found in the
# LICENSE file in the root directory of this source tree.

"""Tests for classical post-processing functions for classical shadows."""

import cirq
import numpy as np
import pytest

import mitiq
from mitiq.experimental.shadows.classical_postprocessing import (
    classical_snapshot,
    expectation_estimation_shadow,
    get_pauli_fidelities,
    get_single_shot_pauli_fidelity,
    shadow_state_reconstruction,
)
from mitiq.experimental.shadows.shadows_utils import _ShadowOutcomes


def test_get_single_shot_pauli_fidelity():
    b_list = "01"
    u_list = "XY"
    expected_result = {"00": 1.0, "01": 0.0, "10": 0.0, "11": 0.0}
    assert get_single_shot_pauli_fidelity(b_list, u_list) == expected_result
    b_list = "01101"
    u_list = "XYZYZ"
    assert get_single_shot_pauli_fidelity(b_list, u_list) == {
        "00000": 1.0,
        "10000": 0.0,
        "01000": 0.0,
        "00100": -1.0,
        "00010": 0.0,
        "00001": -1.0,
        "11000": 0.0,
        "10100": 0.0,
        "10010": 0.0,
        "10001": 0.0,
        "01100": 0.0,
        "01010": 0.0,
        "01001": 0.0,
        "00110": 0.0,
        "00101": 1.0,
        "00011": 0.0,
        "11100": 0.0,
        "11010": 0.0,
        "11001": 0.0,
        "10110": 0.0,
        "10101": 0.0,
        "10011": 0.0,
        "01110": 0.0,
        "01101": 0.0,
        "01011": 0.0,
        "00111": 0.0,
        "11110": 0.0,
        "11101": 0.0,
        "11011": 0.0,
        "10111": 0.0,
        "01111": 0.0,
        "11111": 0.0,
    }


def test_get_single_shot_pauli_fidelity_with_locality():
    b_list = "11101"
    u_list = "XYZYZ"
    assert get_single_shot_pauli_fidelity(b_list, u_list, locality=2) == {
        "00000": 1.0,
        "10000": 0.0,
        "01000": 0.0,
        "00100": -1.0,
        "00010": 0.0,
        "00001": -1.0,
        "11000": 0.0,
        "10100": 0.0,
        "10010": 0.0,
        "10001": 0.0,
        "01100": 0.0,
        "01010": 0.0,
        "01001": 0.0,
        "00110": 0.0,
        "00101": 1.0,
        "00011": 0.0,
    }


def test_get_pauli_fidelity():
    calibration_measurement_outcomes = (
        ["00", "01", "10", "11"],
        ["XX", "YY", "ZZ", "XY"],
    )
    k_calibration = 2
    expected_result = {"00": 1, "10": -0.25, "01": 0.25, "11": -0.25}
    result = get_pauli_fidelities(
        calibration_measurement_outcomes, k_calibration
    )
    assert result == expected_result


def test_classical_snapshot_cal():
    b_list_shadow = "01"
    u_list_shadow = "XY"
    f_est = {"00": 1, "01": 1 / 3, "10": 1 / 3, "11": 1 / 9}
    expected_result = np.array(
        [
            [0.25 + 0.0j, 0.0 + 0.75j, 0.75 + 0.0j, 0.0 + 2.25j],
            [0.0 - 0.75j, 0.25 + 0.0j, 0.0 - 2.25j, 0.75 + 0.0j],
            [0.75 + 0.0j, 0.0 + 2.25j, 0.25 + 0.0j, 0.0 + 0.75j],
            [0.0 - 2.25j, 0.75 + 0.0j, 0.0 - 0.75j, 0.25 + 0.0j],
        ]
    )
    np.testing.assert_array_almost_equal(
        classical_snapshot(b_list_shadow, u_list_shadow, f_est),
        expected_result,
    )


def test_classical_snapshot():
    b_list = "01"
    u_list = "XY"
    expected_result = np.array(
        [
            [0.25, 0.75j, 0.75, 2.25j],
            [-0.75j, 0.25, -2.25j, 0.75],
            [0.75, 2.25j, 0.25, 0.75j],
            [-2.25j, 0.75, -0.75j, 0.25],
        ]
    )
    result = classical_snapshot(b_list, u_list, False)
    np.testing.assert_allclose(result, expected_result)


def test_shadow_state_reconstruction():
    bitstrings = ["010", "001", "000"]
    paulistrings = ["XYZ", "ZYX", "YXZ"]
    measurement_outcomes = (bitstrings, paulistrings)

    expected_state = np.array(
        [
            [0.5, -0.5, 0.5, 1.5j, 0.5 - 0.5j, 0, 0, 0],
            [-0.5, 0, 1.5j, -0.25 - 0.75j, 0, -0.25 + 0.25j, 0, 0],
            [0.5, -1.5j, 0.5, -0.5, -3.0j, 0, 0.5 - 0.5j, 0],
            [-1.5j, -0.25 + 0.75j, -0.5, 0, 0, 1.5j, 0, -0.25 + 0.25j],
            [0.5 + 0.5j, 0, 3.0j, 0, 0.25, 0.25, 0.5 + 0.75j, -0.75j],
            [0, -0.25 - 0.25j, 0, -1.5j, 0.25, -0.25, -0.75j, -0.25],
            [0, 0, 0.5 + 0.5j, 0, 0.5 - 0.75j, 0.75j, 0.25, 0.25],
            [0, 0, 0, -0.25 - 0.25j, 0.75j, -0.25, 0.25, -0.25],
        ]
    )

    state = shadow_state_reconstruction(measurement_outcomes)
    np.testing.assert_almost_equal(state, expected_state)


def test_shadow_state_reconstruction_cal():
    bitstrings, paulistrings = ["01", "01"], ["XY", "XY"]
    measurement_outcomes = (bitstrings, paulistrings)
    fidelities = {"00": 1, "01": 1 / 3, "10": 1 / 3, "11": 1 / 9}

    expected_state = np.array(
        [
            [0.25, 0.75j, 0.75, 2.25j],
            [-0.75j, 0.25, -2.25j, 0.75],
            [0.75, 2.25j, 0.25, 0.75j],
            [-2.25j, 0.75, -0.75j, 0.25],
        ]
    )
    state = shadow_state_reconstruction(measurement_outcomes, fidelities)
    assert state.shape == (4, 4)
    np.testing.assert_almost_equal(np.trace(state), 1.0)
    np.testing.assert_almost_equal(state, expected_state)


def test_expectation_estimation_shadow():
    measurement_outcomes = ["0101", "0110"], ["ZZXX", "ZZXX"]
    pauli = mitiq.PauliString("ZZ")
    batch_size = 1
    expected_result = -9

    result = expectation_estimation_shadow(
        measurement_outcomes, pauli, batch_size
    )
    assert np.isclose(result, expected_result)


def test_expectation_estimation_shadow_cal():
    bitstrings = ["0101", "0110"]
    paulistrings = ["YXZZ", "XXXX"]
    fidelities = {
        "0000": 1,
        "0001": 1 / 3,
        "0010": 1 / 3,
        "0100": 1 / 3,
        "1000": 1 / 3,
        "0011": 1 / 9,
        "0110": 1 / 9,
        "1100": 1 / 9,
        "0101": 1 / 9,
        "1010": 1 / 9,
        "1001": 1 / 9,
        "0111": 1 / 27,
        "1110": 1 / 27,
        "1011": 1 / 27,
        "1101": 1 / 27,
        "1111": 1 / 81,
    }

    measurement_outcomes = bitstrings, paulistrings
    pauli = mitiq.PauliString("YXZZ")
    batch_size = 1
    expected_result = 81 / 2

    result = expectation_estimation_shadow(
        measurement_outcomes, pauli, batch_size, fidelities
    )
    assert np.isclose(result, expected_result)


def test_expectation_estimation_shadow_cal_locality_mismatch():
    """An observable whose weight exceeds the calibrated locality has no
    fidelity entry for its support and must raise instead of silently
    returning 0."""
    bitstrings = ["0101", "0110"]
    paulistrings = ["YXZZ", "XXXX"]
    # fidelities from a locality=1 calibration on 4 qubits
    fidelities = {
        "0000": 1,
        "0001": 1 / 3,
        "0010": 1 / 3,
        "0100": 1 / 3,
        "1000": 1 / 3,
    }

    measurement_outcomes = bitstrings, paulistrings
    pauli = mitiq.PauliString("YX")

    with pytest.raises(ValueError, match="locality >= 2"):
        expectation_estimation_shadow(
            measurement_outcomes, pauli, num_batches=1, fidelities=fidelities
        )


def test_expectation_estimation_shadow_no_indices():
    """
    Test expectation estimation for a shadow with no matching indices.
    The result should be 0 as there are no matching
    """
    pauli = mitiq.PauliString("XYZ")
    measurement_outcomes = ["101", "010", "101"], ["ZXY", "YZX", "ZZY"]
    batch_size = 1

    result = expectation_estimation_shadow(
        measurement_outcomes, pauli, batch_size
    )

    assert result == 0


@pytest.mark.parametrize(
    "qubits",
    [
        [cirq.LineQubit(1), cirq.LineQubit(2)],
        [1, 2],
    ],
    ids=["line-qubits", "int-labels"],
)
def test_expectation_estimation_shadow_with_non_contiguous_qubits(qubits):
    """Explicit qubit labels map PauliString supports to bitstring columns
    for both uncalibrated and calibrated estimation."""
    # Column 0 = qubit 1 (bit '1', Z -> -1),
    # column 1 = qubit 2 (bit '0', Z -> +1).
    measurement_outcomes = (["10", "10"], ["ZZ", "ZZ"])

    est_z1 = expectation_estimation_shadow(
        measurement_outcomes,
        mitiq.PauliString("Z", support=(1,)),
        num_batches=1,
        qubits=qubits,
    )
    est_z2 = expectation_estimation_shadow(
        measurement_outcomes,
        mitiq.PauliString("Z", support=(2,)),
        num_batches=1,
        qubits=qubits,
    )
    est_zz = expectation_estimation_shadow(
        measurement_outcomes,
        mitiq.PauliString("ZZ", support=(1, 2)),
        num_batches=1,
        qubits=qubits,
    )
    assert np.isclose(est_z1, -3.0)
    assert np.isclose(est_z2, 3.0)
    assert np.isclose(est_zz, -9.0)

    # Distinct per-column fidelities verify column 0 ('10') vs column 1 ('01').
    fidelities = {"00": 1.0, "10": 0.5, "01": 0.25, "11": 0.125}
    cal_z1 = expectation_estimation_shadow(
        measurement_outcomes,
        mitiq.PauliString("Z", support=(1,)),
        num_batches=1,
        fidelities=fidelities,
        qubits=qubits,
    )
    cal_z2 = expectation_estimation_shadow(
        measurement_outcomes,
        mitiq.PauliString("Z", support=(2,)),
        num_batches=1,
        fidelities=fidelities,
        qubits=qubits,
    )
    cal_zz = expectation_estimation_shadow(
        measurement_outcomes,
        mitiq.PauliString("ZZ", support=(1, 2)),
        num_batches=1,
        fidelities=fidelities,
        qubits=qubits,
    )
    assert np.isclose(cal_z1, -2.0)
    assert np.isclose(cal_z2, 4.0)
    assert np.isclose(cal_zz, -8.0)


def test_expectation_estimation_shadow_reordered_qubits_and_identity():
    """Reversed qubit ordering aligns both bases and per-column fidelities."""
    # Column 0 = qubit 5 (X basis, bit 0), column 1 = qubit 2 (Z basis, bit 1)
    measurement_outcomes = (["01"], ["XZ"])
    qubits = [cirq.LineQubit(5), cirq.LineQubit(2)]
    fidelities = {"00": 1.0, "10": 0.5, "01": 0.25, "11": 0.125}

    # Z(q(2)) * X(q(5)) has sorted support [2, 5] and spec "ZX"
    obs_zx = mitiq.PauliString("ZX", support=(2, 5))
    obs_xz_unsorted = mitiq.PauliString("XZ", support=(5, 2))
    obs_wrong = mitiq.PauliString("XZ", support=(2, 5))
    obs_id = mitiq.PauliString("II", support=(2, 5), coeff=2.5)

    assert np.isclose(
        expectation_estimation_shadow(
            measurement_outcomes, obs_zx, 1, qubits=qubits
        ),
        -9.0,
    )
    assert np.isclose(
        expectation_estimation_shadow(
            measurement_outcomes, obs_xz_unsorted, 1, qubits=qubits
        ),
        -9.0,
    )
    assert np.isclose(
        expectation_estimation_shadow(
            measurement_outcomes, obs_wrong, 1, qubits=qubits
        ),
        0.0,
    )
    # Single-qubit Z on q(2) maps to column 1 -> fidelity key "01" (0.25)
    assert np.isclose(
        expectation_estimation_shadow(
            measurement_outcomes,
            mitiq.PauliString("Z", support=(2,)),
            1,
            fidelities=fidelities,
            qubits=qubits,
        ),
        -4.0,
    )
    assert np.isclose(
        expectation_estimation_shadow(
            measurement_outcomes, obs_id, 1, qubits=qubits
        ),
        2.5,
    )


@pytest.mark.parametrize(
    "qubits, pauli, match",
    [
        (
            [cirq.LineQubit(1)],
            mitiq.PauliString("Z", support=(1,)),
            "Expected 2 qubits",
        ),
        (
            [cirq.LineQubit(1), cirq.LineQubit(1)],
            mitiq.PauliString("Z", support=(1,)),
            "Duplicate qubits",
        ),
        (
            [cirq.LineQubit(1), 1],
            mitiq.PauliString("Z", support=(1,)),
            "Duplicate qubits",
        ),
        (
            [cirq.LineQubit(1), cirq.NamedQubit("a")],
            mitiq.PauliString("Z", support=(1,)),
            "Cannot mix",
        ),
        (
            [False, True],
            mitiq.PauliString("Z", support=(0,)),
            "must be a `cirq.Qid` or `int`",
        ),
        (
            ["q0", "q1"],
            mitiq.PauliString("Z", support=(0,)),
            "must be a `cirq.Qid` or `int`",
        ),
        (
            [cirq.LineQubit(1), cirq.LineQubit(2)],
            mitiq.PauliString("Z", support=(0,)),
            "not among the measured qubits",
        ),
        (
            None,
            mitiq.PauliString("Z", support=(2,)),
            "not among the measured qubits",
        ),
        (
            None,
            mitiq.PauliString("Z", support=(-1,)),
            "not among the measured qubits",
        ),
    ],
)
def test_expectation_estimation_shadow_qubit_validation(qubits, pauli, match):
    measurement_outcomes = (["01"], ["ZZ"])
    with pytest.raises(ValueError, match=match):
        expectation_estimation_shadow(
            measurement_outcomes, pauli, num_batches=1, qubits=qubits
        )


def test_expectation_estimation_shadow_explicit_qubits_override_metadata():
    """Explicit qubits argument overrides _ShadowOutcomes.qubits metadata."""
    outcomes = _ShadowOutcomes(
        ["10"],
        ["ZZ"],
        qubits=[cirq.LineQubit(1), cirq.LineQubit(2)],
    )
    # Without override, q(1) is column 0 ('1' -> -3.0).
    assert np.isclose(
        expectation_estimation_shadow(
            outcomes, mitiq.PauliString("Z", support=(1,)), num_batches=1
        ),
        -3.0,
    )
    # With explicit override [q(2), q(1)], q(1) is column 1 ('0' -> +3.0).
    assert np.isclose(
        expectation_estimation_shadow(
            outcomes,
            mitiq.PauliString("Z", support=(1,)),
            num_batches=1,
            qubits=[cirq.LineQubit(2), cirq.LineQubit(1)],
        ),
        3.0,
    )
