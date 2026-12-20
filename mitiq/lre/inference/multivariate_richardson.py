# Copyright (C) Unitary Foundation
#
# This source code is licensed under the GPL license (v3) found in the
# LICENSE file in the root directory of this source tree.

"""Functions for multivariate richardson extrapolation as defined in
:cite:`Russo_2024_LRE`.
"""

from collections import Counter
from fractions import Fraction
from itertools import combinations_with_replacement
from operator import index
from typing import Any

import numpy as np
import numpy.typing as npt
from cirq import Circuit

from mitiq.interface import accept_any_qprogram_as_input
from mitiq.lre.multivariate_scaling.layerwise_folding import (
    _folding_patterns,
    _get_chunks,
    get_scale_factor_vectors,
)


def _full_monomial_basis_term_exponents(
    num_layers: int, degree: int
) -> list[tuple[int, ...]]:
    """Finds exponents of monomial terms required to create the sample matrix
    as defined in Section IIB of :cite:`Russo_2024_LRE`.

    $Mj(λ_i, d)$ is the basis of monomial terms for $l$-layers in the input
    circuit up to a specific degree $d$. The linear combination defines our
    polynomial of interest. In general, the number of monomial terms for a
    variable $l$ up to degree $d$  can be determined through the Stars and
    Bars method.

    We assume the terms in the monomial basis are arranged in a graded
    lexicographic order such that the terms with the highest total degree are
    considered to be the largest and the remaining terms are arranged in
    lexicographic order.

    For `degree=2, num_layers=2`, the monomial terms basis are
    ${1, x_1, x_2, x_1**2, x_1x_2, x_2**2}$ i.e. the function returns the
    exponents of x_1, x_2 as
    `[(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]`.
    """
    if degree < 0:
        return []
    if num_layers == 0:
        return [()]

    exponents: list[tuple[int, ...]] = []
    # Enumerate layers in reverse, then reverse each degree block to
    # preserve the original ordering by (sum(term), term[::-1]).
    reversed_layers = range(num_layers - 1, -1, -1)
    for total_degree in range(degree + 1):
        degree_terms: list[tuple[int, ...]] = []
        for indices in combinations_with_replacement(
            reversed_layers, total_degree
        ):
            term = [0] * num_layers
            for idx in indices:
                term[idx] += 1
            degree_terms.append(tuple(term))
        exponents.extend(reversed(degree_terms))

    return exponents


@accept_any_qprogram_as_input
def sample_matrix(
    input_circuit: Circuit,
    degree: int,
    fold_multiplier: int,
    num_chunks: int | None = None,
) -> npt.NDArray[Any]:
    r"""
    Defines the square sample matrix required for multivariate extrapolation as
    defined in :cite:`Russo_2024_LRE`.

    The number of monomial terms should be equal to the
    number of scale factor vectors such that the monomial terms define the rows
    and the scale factor vectors define the columns.

    Args:
        input_circuit: Quantum circuit to be scaled.
        degree: Degree of the multivariate polynomial.
        fold_multiplier: Scaling gap required by unitary folding.
        num_chunks: The number of equally-sized circuit chunks. Noise
            scaling is applied to each chunk independently. Ranges from 1
            (all gates in one chunk, similar to ZNE) to the
            number of circuit layers (default, each layer is a separate chunk).

    Returns:
        Matrix of the evaluated monomial basis terms from the scale factor
            vectors.

    Raises:
        ValueError:
            When the degree for the multinomial is not greater than or
                equal to 1; when the fold multiplier to scale the circuit is
                greater than/equal to 1; when the number of chunks for a
                large circuit is 0 or when the number of chunks in a circuit is
                greater than the number of layers in the input circuit.

    """
    if degree < 1:
        raise ValueError(
            "Multinomial degree must be greater than or equal to 1."
        )
    if fold_multiplier < 1:
        raise ValueError("Fold multiplier must be greater than or equal to 1.")

    scale_factor_vectors = get_scale_factor_vectors(
        input_circuit, degree, fold_multiplier, num_chunks
    )
    num_layers = len(scale_factor_vectors[0])

    # Evaluate the monomial terms using the values in the scale factor vectors
    # and insert in the sample matrix
    # each row is specific to each scale factor vector
    # each column is a term in the monomial basis
    variable_exp = _full_monomial_basis_term_exponents(num_layers, degree)
    sample_matrix = np.empty((len(variable_exp), len(variable_exp)))

    for i, scale_factors in enumerate(scale_factor_vectors):
        for j, exponent in enumerate(variable_exp):
            evaluated_terms = []
            for base, exp in zip(scale_factors, exponent):
                # raise scale factor value by the exponent dict value
                evaluated_terms.append(base**exp)
            sample_matrix[i, j] = np.prod(evaluated_terms)

    # verify the matrix is square
    mat_row, mat_cols = sample_matrix.shape
    assert mat_row == mat_cols

    return sample_matrix


@accept_any_qprogram_as_input
def multivariate_richardson_coefficients(
    input_circuit: Circuit,
    degree: int,
    fold_multiplier: int,
    num_chunks: int | None = None,
) -> list[float]:
    r"""
    Compute the LRE weights of :cite:`Russo_2024_LRE` on a simplex.

    For L chunks, degree d and step h = 2 * fold_multiplier, the nodes
    are 1 + h * alpha for nonnegative multi-indices with |alpha| <= d.
    Put x = (scale - 1) / h and x_0 = d - sum(x). The simplex cardinal
    polynomial at alpha is the product of binom(x_i, alpha_i), including
    alpha_0 = d - |alpha|. At any other node some coordinate is too
    small, so that product vanishes. At its own node it equals one.

    At zero scale, x_0 = d + L/h and all other x_i = -1/h. Evaluate
    these products as rationals and round once per returned coefficient.
    The resulting floats can still suffer cancellation in the final
    dot product.

    Args:
        input_circuit: Circuit to be scaled.
        degree: Degree of the multivariate polynomial.
        fold_multiplier: Scaling gap required by unitary folding.
        num_chunks: The number of equally-sized circuit chunks. Noise
            scaling is applied to each chunk independently. Ranges from 1
            (all gates in one chunk, similar to ZNE) to the number of circuit
            layers (default, each layer is a separate chunk).

    Returns:
        Weights in the same order as the scaled circuits.

    Raises:
        OverflowError: If a weight is too large for a float.
    """
    if degree < 1:
        raise ValueError(
            "Multinomial degree must be greater than or equal to 1."
        )
    if fold_multiplier < 1:
        raise ValueError("Fold multiplier must be greater than or equal to 1.")

    num_layers = len(_get_chunks(input_circuit, num_chunks))
    degree = index(degree)
    if isinstance(fold_multiplier, np.generic):
        fold_multiplier = fold_multiplier.item()
    inverse_step = Fraction(1, 2) / Fraction(fold_multiplier)

    def binomials(x: Fraction) -> list[Fraction]:
        values = [Fraction(1)]
        for k in range(degree):
            values.append(values[-1] * (x - k) / (k + 1))
        return values

    slack = binomials(degree + num_layers * inverse_step)
    layer = binomials(-inverse_step)
    coefficients: list[float] = []
    for pattern in _folding_patterns(num_layers, degree):
        weight = slack[degree - len(pattern)]
        for count in Counter(pattern).values():
            weight *= layer[count]
        try:
            coefficients.append(float(weight))
        except OverflowError as exc:
            raise OverflowError(
                "LRE coefficient exceeds float range. Reduce the degree."
            ) from exc
    return coefficients
