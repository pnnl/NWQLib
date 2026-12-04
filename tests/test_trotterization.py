"""Trotterization error-budget tests.

Anchors the step-count selection to the [CSTWZ] commutator-scaling bounds
(Childs, Su, Tran, Wiebe, and Zhu, PRX 11, 011020 (2021),
doi:10.1103/PhysRevX.11.011020, arXiv:1912.08854).
In the PRX numbering these are first-order Prop. 9 / Eq. (120), second-order
Prop. 10 / Eq. (121), and the Sec. V B smallest-r rule. The arXiv:1912.08854v3
preprint numbers them Prop. 15 / Eq. (145), Prop. 16 / Eq. (152) and
Sec. 5.2. Every commutator sum is recomputed here with an independent dense
numpy pass, and every ceil argument's distance to the nearest integer is
stated so the anchors sit away from flip points.
"""

from __future__ import annotations

import importlib
import math
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product

import numpy as np
import pytest
from qiskit.quantum_info import Operator, SparsePauliOp
from scipy.linalg import expm

from nwqlib._limits import ResourceLimitError
from nwqlib.subroutines.trotterization import (
    build_trotter_evolution_circuit,
    dense_trotter_bound_coefficient,
    evaluate_trotter_bound,
    select_trotter_step_count,
    trotter_bound_coefficient,
)
from nwqlib.subroutines.trotterization import error_budget


def _anchor_two_qubit() -> SparsePauliOp:
    """Three summands, pairwise non-commuting with the ZZ head term."""

    return SparsePauliOp.from_list([("ZZ", 0.75), ("XI", 0.60), ("IX", 0.40)])


def _anchor_three_qubit() -> SparsePauliOp:
    """Transverse-field Ising chain on three qubits (two ZZ bonds, field 0.8)."""

    return SparsePauliOp.from_list(
        [("ZZI", 1.0), ("IZZ", 1.0), ("XII", 0.8), ("IXI", 0.8), ("IIX", 0.8)]
    )


# Binary64 roundoff for these anchors and seeded draws (L <= 6, d <= 8).
# Let h_i = |c_i| and tau_i = sum_{j>i}|c_j|. Define B = sum h_i*tau_i
# at order 1, or sum(h_i*tau_i**2/3 + h_i**2*tau_i/6) at order 2.
# These inputs have B/W_exact < 5. With u = 2**-53 and gamma_n = n*u/(1-n*u),
# dense construction, ||M v||/||v||, and scalar sums give
# dense <= D + gamma_256*B (gamma index <= 28*d + 3*L + 10 <= 252).
# D is the exact dense sum and D <= W_exact. trotter_bound_coefficient
# returns an outward upper bound W_up >= W_exact, rounded upward, for either
# bound variant (the relaxed one is larger still). Comparison rounding requires
# less than 1.43e-13, so 1e-12 leaves margin. This assumes finite normal
# arithmetic and a finite nonzero SVD vector. On the tight two-qubit anchor,
# losing the order-1 factor 2 drops W by 50%, and halving the C12 or C24
# contribution drops W by 36.36% or 13.64%, respectively. Revisit the scale
# ratio B/W_exact when the fixtures or their generation change
# (docs/ENGINEERING_CONSTANTS.md).
_DENSE_TAIL_SUM_REL_TOL = 1.0e-12


def _term_matrices(hamiltonian: SparsePauliOp) -> list[np.ndarray]:
    matrices = []
    for label, coefficient in hamiltonian.to_list():
        matrix = np.asarray(SparsePauliOp.from_list([(label, coefficient)]).to_matrix())
        # The roundoff derivation of _DENSE_TAIL_SUM_REL_TOL assumes exact term
        # matrices, every nonzero entry the coefficient times 1, -1, i or -i.
        entries = matrix[matrix != 0]
        assert np.all((entries.real == 0) | (entries.imag == 0))
        assert np.all(np.abs(entries) == abs(coefficient))
        matrices.append(matrix)
    return matrices


def _spectral_norm_from_below(matrix: np.ndarray) -> float:
    """||M v||_2 / ||v||_2 for the top right singular vector v of M.

    For any nonzero v, ||M v|| <= ||M||_2 ||v||, so an inaccurate SVD vector
    cannot raise the exact quotient above the norm of the matrix passed in; it
    can lower it. The bound is one-sided. The matrix passed in is the rounded
    commutator, and its construction error still relates it to the exact
    commutator. The matrix-vector product and the two vector norms round the
    quotient itself (_DENSE_TAIL_SUM_REL_TOL covers both).
    """

    vector = np.linalg.svd(matrix)[2][0].conj()
    return float(np.linalg.norm(matrix @ vector) / np.linalg.norm(vector))


def _prop9_commutator_sum(matrices: list[np.ndarray]) -> float:
    """Independent Eq. (120) sum: sum_g1 ||sum_{g2>g1} [H_g2, H_g1]||."""

    total = 0.0
    for gamma1, head in enumerate(matrices):
        accumulated = np.zeros_like(head)
        for tail_term in matrices[gamma1 + 1 :]:
            accumulated += tail_term @ head - head @ tail_term
        total += _spectral_norm_from_below(accumulated)
    return total


def _prop10_commutator_sums(matrices: list[np.ndarray]) -> tuple[float, float]:
    """Independent Eq. (121) sums (C12, C24) with T_g1 = sum_{g2>g1} H_g2."""

    c12 = 0.0
    c24 = 0.0
    for gamma1, head in enumerate(matrices):
        tail = np.zeros_like(head)
        for tail_term in matrices[gamma1 + 1 :]:
            tail += tail_term
        inner_t = tail @ head - head @ tail
        c12 += _spectral_norm_from_below(tail @ inner_t - inner_t @ tail)
        inner_h = head @ tail - tail @ head
        c24 += _spectral_norm_from_below(head @ inner_h - inner_h @ head)
    return c12, c24


def _dense_product_formula(
    matrices: list[np.ndarray], time: float, steps: int, order: int
) -> np.ndarray:
    """Dense scipy-expm realization of S_order(time / steps)**steps.

    Uses the [CSTWZ] product conventions the bounds are stated for: S_1
    applies H_1 first (gamma = 1 is the rightmost factor), and S_2 is the
    forward-then-reverse half-step palindrome of Prop. 10.
    """

    dim = matrices[0].shape[0]
    step_time = time / steps
    if order == 1:
        step = np.eye(dim, dtype=complex)
        for matrix in matrices:
            step = expm(-1j * step_time * matrix) @ step
    else:
        forward = np.eye(dim, dtype=complex)
        for matrix in matrices:
            forward = expm(-1j * (step_time / 2.0) * matrix) @ forward
        backward = np.eye(dim, dtype=complex)
        for matrix in reversed(matrices):
            backward = expm(-1j * (step_time / 2.0) * matrix) @ backward
        step = backward @ forward
    return np.linalg.matrix_power(step, steps)


# Anchor tuples: (hamiltonian builder, time, budget, expected r at order 1,
# expected r at order 2). Ceil arguments and their distances to the nearest
# integer (all >= 0.045, so double rounding noise around 1e-13 in argument
# units cannot flip a count):
#   two-qubit, t=1.3, eps=0.1:  order 1 arg = 12.6750 (distance 0.325),
#                               order 2 arg =  2.7481 (distance 0.252)
#   three-qubit, t=0.9, eps=0.05: order 1 arg = 51.8400 (distance 0.160),
#                                 order 2 arg =  6.0454 (distance 0.045)
_ANCHORS = [
    (_anchor_two_qubit, 1.3, 0.1, 13, 3),
    (_anchor_three_qubit, 0.9, 0.05, 52, 7),
]


@pytest.mark.parametrize("builder, time, budget, expected_r1, expected_r2", _ANCHORS)
def test_step_count_paper_arithmetic_anchors(
    builder, time: float, budget: float, expected_r1: int, expected_r2: int
) -> None:
    """Selection reproduces the Prop. 9/10 + Sec. V B ceil arithmetic."""

    hamiltonian = builder()
    matrices = _term_matrices(hamiltonian)
    dense_c1 = _prop9_commutator_sum(matrices)
    dense_c12, dense_c24 = _prop10_commutator_sums(matrices)

    selections = []
    for order, expected_r in ((1, expected_r1), (2, expected_r2)):
        selection = select_trotter_step_count(
            hamiltonian, time=time, error_budget=budget, order=order
        )
        selections.append(selection)
        coefficient = trotter_bound_coefficient(hamiltonian, order=order)
        argument = time**2 * coefficient / budget if order == 1 else math.sqrt(
            time**3 * coefficient / budget
        )
        assert np.isfinite(coefficient) and coefficient > 0.0
        assert selection.step_count == max(1, math.ceil(argument)) == expected_r
        dense_coefficient = (
            dense_c1 / 2.0
            if order == 1
            else dense_c12 / 12.0 + dense_c24 / 24.0
        )
        # The Pauli-triangle W bounds the dense tail sum from above, and W_up
        # bounds W. For both orders of the two-qubit anchor and order 1 of the
        # three-qubit anchor the dense sum and W are equal in exact arithmetic
        # (0.75, 0.34375 and 3.2), so the comparison allows the relative
        # roundoff _DENSE_TAIL_SUM_REL_TOL of the dense computation, far below
        # the change from any lost factor in W. The relaxed expression is at
        # least W at order 2.
        assert coefficient >= dense_coefficient * (1.0 - _DENSE_TAIL_SUM_REL_TOL)
        if order == 2:
            relaxed = trotter_bound_coefficient(hamiltonian, order=2, bound_variant="relaxed_prefix")
            assert relaxed >= dense_coefficient * (1.0 - _DENSE_TAIL_SUM_REL_TOL)
        # bound_value is the certified total r * bound(t / r), within the budget, and one step fewer exceeds it.
        assert selection.bound_value <= budget
        assert evaluate_trotter_bound(hamiltonian, time=time, steps=expected_r - 1, order=order) > budget

    first, second = selections
    assert first.synthesis_method == "lie_trotter"
    assert second.synthesis_method == "suzuki_trotter"


@pytest.mark.parametrize("builder, time, budget, expected_r1, expected_r2", _ANCHORS[:1])
@pytest.mark.parametrize("order", [1, 2])
def test_built_circuit_matches_dense_product_formula(
    builder, time: float, budget: float, expected_r1: int, expected_r2: int, order: int
) -> None:
    """The delegated circuit realizes exactly the bounded product formula.

    Machine-precision identity class (atol <= 1e-12): both sides are the
    same dense arithmetic — Pauli-rotation matrices versus scipy expm of
    the same summands — on two qubits; the observed gap is <= 5e-15.
    ``decompose()`` first: Operator() on the raw PauliEvolutionGate takes
    the gate's exact-exponential matrix, not the synthesized formula.

    An independent exact-exponential comparison also checks Props. 9–10
    certificate soundness on the two-qubit anchor: actual <= selection.bound_value <= budget.
    """

    hamiltonian = builder()
    selection = select_trotter_step_count(
        hamiltonian, time=time, error_budget=budget, order=order
    )
    circuit = build_trotter_evolution_circuit(hamiltonian, selection)
    synthesized = Operator(circuit.decompose()).data
    manual = _dense_product_formula(
        _term_matrices(hamiltonian), time, selection.step_count, order
    )
    assert np.max(np.abs(synthesized - manual)) <= 1.0e-12
    # Independent exact evolution also tests the certificate, not only synthesis identity.
    exact = expm(-1j * time * hamiltonian.to_matrix())
    actual = float(np.linalg.norm(synthesized - exact, 2))
    assert actual <= selection.bound_value <= budget


def test_commuting_hamiltonian_has_zero_bound_and_exact_circuit() -> None:
    """All-Z summands commute: every Eq. (120)/(121) commutator vanishes.

    The sums are exactly zero in floating point (products of exact Pauli
    entries), one step suffices, and the single-step circuit equals the
    dense evolution at machine precision (identity class, atol <= 1e-12).
    """

    hamiltonian = SparsePauliOp.from_list([("ZI", 0.5), ("IZ", 0.3), ("ZZ", 0.2)])
    assert evaluate_trotter_bound(hamiltonian, time=0.7, steps=1, order=1) == 0.0
    assert evaluate_trotter_bound(hamiltonian, time=0.7, steps=1, order=2) == 0.0
    selection = select_trotter_step_count(
        hamiltonian, time=0.7, error_budget=1.0e-6, order=1
    )
    assert selection.step_count == 1
    assert selection.bound_value == 0.0
    circuit = build_trotter_evolution_circuit(hamiltonian, selection)
    exact = expm(-1j * 0.7 * hamiltonian.to_matrix())
    assert np.max(np.abs(Operator(circuit.decompose()).data - exact)) <= 1.0e-12


@pytest.mark.parametrize("order", [4, 6])
def test_higher_order_selection_bounds_and_builds_the_suzuki_product(order):
    operator = SparsePauliOp.from_list([("X", 0.5), ("Z", -0.25)])
    time, budget = 1.25, 0.01
    # Expand only these small oracles. Each Strang stage has total absolute
    # generator norm 3/4 times its duration in the five-fold Suzuki recursion.
    with localcontext() as ctx:
        ctx.prec = 70
        stages = [Decimal(1)]
        for p in range(4, order + 1, 2):
            u = 1 / (4 - Decimal(4) ** (Decimal(1) / (p - 1)))
            stages = [s * factor for factor in (u, u, 1 - 4*u, u, u) for s in stages]
        mass = Decimal("0.75")
        path = mass * sum(map(abs, stages))
        degree = order + 1
        exact_coefficient = (mass**degree + path**degree) / math.factorial(degree)
        reported = Decimal.from_float(trotter_bound_coefficient(operator, order=order, bound_variant="suzuki_norm"))
        # At these orders at most two factors (4+x)/(4-x), x<2, are rounded
        # through their roots. Each root rises by at most one binary64 ulp at
        # one, and the relative sensitivity to an absolute change in x is <1.
        assert exact_coefficient <= reported <= exact_coefficient * (1 + 4*degree*Decimal(2)**-52)
        one_step_bound = exact_coefficient * Decimal.from_float(time)**degree

    options = {"order": order, "bound_variant": "suzuki_norm"}
    selection = select_trotter_step_count(operator, time=time, error_budget=budget, **options)
    r = selection.step_count
    assert one_step_bound / r**order <= Decimal.from_float(budget) < one_step_bound / (r - 1)**order
    assert evaluate_trotter_bound(operator, time=time, steps=r, **options) == selection.bound_value
    # The recorded upward-rounded bound at r is the first binary64 budget
    # that admits r. An allowance just below it requires another repetition.
    for limit, count in ((selection.bound_value, r), (math.nextafter(selection.bound_value, 0), r + 1)):
        assert select_trotter_step_count(operator, time=time, error_budget=limit, **options).step_count == count
    assert selection.to_dict()["bound_method"] == "taylor_remainder"
    assert selection.bound_variant == "suzuki_norm"

    matrices = _term_matrices(operator)
    step = np.eye(2, dtype=complex)
    for duration in stages:
        step = _dense_product_formula(matrices, float(duration) * time / r, 1, 2) @ step
    approximate = Operator(build_trotter_evolution_circuit(operator, selection).decompose()).data
    # Fewer than 400 one-qubit rotations give roundoff below this threshold;
    # changing order or dropping the negative middle stage changes the action.
    np.testing.assert_allclose(approximate, np.linalg.matrix_power(step, r), rtol=0, atol=1e-12)
    actual_error = np.linalg.norm(approximate - expm(-1j*time*sum(matrices)), ord=2)
    assert actual_error <= selection.bound_value <= budget


@pytest.mark.parametrize("a_terms,b_terms", [
    ([("Z", 0.125)], [("X", 1.0)]),
    ([("X", 1.0)], [("Z", 0.125)]),
    ([("XYI", 0.75), ("IIY", -0.5), ("XYY", -0.125)], [("ZZI", -0.5), ("IIZ", 0.25), ("IZZ", 0.125)]),
])
def test_fourth_order_two_blocks_dominate_the_published_commutator_sum(a_terms, b_terms):
    # Childs et al., arXiv:1912.08854v3, Eqs. (305) and (319).
    # A is the outer half step. The first two cases distinguish exchanging the blocks.
    a, b = (SparsePauliOp.from_list(terms).to_matrix() for terms in (a_terms, b_terms))
    weighted_norms = []
    numerators = [47, 57, 46, 74, 97, 97, 173, 284]
    for letters, numerator in zip(product((a, b), repeat=3), numerators, strict=True):
        term = b @ a - a @ b
        for generator in reversed(letters):
            term = generator @ term - term @ generator
        weighted_norms.append(numerator * _spectral_norm_from_below(term) / 10000)

    operator = SparsePauliOp.from_list(a_terms + b_terms)
    coefficient = trotter_bound_coefficient(operator, order=4, bound_variant="two_block")
    # Dyadic matrix entries are exact through degree five for these small inputs.
    # The site-based upper bound is strictly above the spectral sum in each case.
    assert 0 < math.fsum(weighted_norms) < coefficient
    assert coefficient == trotter_bound_coefficient(operator, order=4)


def test_two_block_step_budget_on_the_three_site_chain():
    operator = _anchor_three_qubit()
    t, eps = 0.9, 1e-6
    selection = select_trotter_step_count(operator, time=t, error_budget=eps, order=4)
    # For A = ZZI + IZZ and B = 0.8*(XII+IXI+IIX), the site-overlap bound on
    # [B,A] is 2 * 4 * 0.8. The largest incident masses are 2 for A
    # at the middle site and 1.6 for B across one ZZ bond. Inserting
    # these in Eq. (319), using [A,[B,[B,A]]] = [B,[A,[B,A]]],
    # gives W = 28.58057728 before binary64 rounding of the inputs.
    assert selection.step_count == 65
    assert selection.bound_variant == "two_block"
    assert selection.bound_method == "pauli_triangle"
    assert selection.pair_commutation_checks == selection.nested_commutation_checks == 0
    assert evaluate_trotter_bound(operator, time=t, steps=64, order=4) > eps
    assert selection.bound_value == evaluate_trotter_bound(operator, time=t, steps=65, order=4) <= eps
    assert select_trotter_step_count(operator, time=t, error_budget=eps, order=4,
                                     bound_variant="suzuki_norm").step_count > selection.step_count


def test_fourth_order_two_block_eligibility_uses_the_supplied_order_and_nonzero_terms():
    commuting = SparsePauliOp.from_list([("ZI", 1), ("XX", 0), ("IZ", -0.5), ("ZZ", 0.25)])
    selection = select_trotter_step_count(commuting, time=1, error_budget=1e-12, order=4)
    assert (selection.step_count, selection.bound_value) == (1, 0)

    # Collecting the Z terms into one qubit-wise commuting block would change the formula.
    alternating = SparsePauliOp.from_list([("ZI", 1), ("XI", 0.5), ("ZZ", -0.25)])
    default = select_trotter_step_count(alternating, time=1, error_budget=0.01, order=4)
    assert default.bound_variant == "suzuki_norm"
    assert default.bound_value == evaluate_trotter_bound(alternating, time=1, steps=default.step_count,
                                                        order=4, bound_variant="suzuki_norm")
    with pytest.raises(ValueError, match="contiguous"):
        trotter_bound_coefficient(alternating, order=4, bound_variant="two_block")
    with pytest.raises(ValueError, match="order 6"):
        trotter_bound_coefficient(commuting, order=6, bound_variant="two_block")


@pytest.mark.parametrize("limit", [{"max_work": 325}, {"max_bytes": 2560}])
def test_fourth_order_under_a_limit_that_fits_only_the_term_norm_bound(limit):
    # Five terms on three qubits need 16*5*(3+1)+5 work units and
    # 128*5*(3+1) bytes for the norm-only route.
    operator = _anchor_three_qubit()
    args = dict(time=0.9, error_budget=1e-6, order=4, **limit)
    auto = select_trotter_step_count(operator, **args)
    norm = select_trotter_step_count(operator, bound_variant="suzuki_norm", **args)
    assert auto.bound_variant == "suzuki_norm"
    assert (auto.step_count, auto.bound_value) == (norm.step_count, norm.bound_value)
    with pytest.raises(ResourceLimitError, match="two_block"):
        select_trotter_step_count(operator, bound_variant="two_block", **args)


@pytest.mark.parametrize("order,time,budget,scale", [
    (1, 1.0, 0.125, 1.0),
    (2, 1.0, 0.03125, 1.0),
    (1, 1.0e15, 0.7, 1.0),
])
def test_step_selection_is_minimal_for_the_supplied_upper_coefficient(order, time, budget, scale) -> None:
    # For X and Z with coefficient c the Pauli triangle is W = c**2 at order 1 (C1 = 2 c**2) and W = c**3/2 at
    # order 2 (C12 = C24 = 4 c**3), an exact rational of the binary64 inputs. The recorded upper coefficient
    # W_up must dominate it (outward evaluation, error_budget.coefficient_up), and the step count must be
    # minimal for W_up: exact comparisons of B = W_up t**(order + 1) test admissibility and minimality at
    # integer and square boundaries and for a step count above 2**50, and the published bound is the least
    # binary64 number at or above B/r**order.
    c, t = Fraction(scale), Fraction(time)
    operator = SparsePauliOp.from_list([("X", scale), ("Z", scale)])
    upper = error_budget._bound_coefficient_evaluation(operator, order=order).coefficient
    assert upper >= (c * c if order == 1 else c**3 / 2)
    exact = upper * t ** (order + 1)
    selection = select_trotter_step_count(operator, time=time, error_budget=budget, order=order)
    steps = selection.step_count
    assert exact / steps**order <= Fraction(budget)
    assert steps == 1 or exact / (steps - 1) ** order > Fraction(budget)
    assert Fraction(math.nextafter(selection.bound_value, -math.inf)) < exact / steps**order <= Fraction(
        selection.bound_value)
    assert 0.0 < selection.bound_value <= budget
    assert selection.bound_value == evaluate_trotter_bound(operator, time=time, steps=steps, order=order)


def test_machine_precision_imaginary_residues_are_accepted() -> None:
    """Numerically Hermitian operators pass the coefficient gate.

    Library-native routes (from_operator on exactly Hermitian matrices)
    leave ~1e-17j residues; the gate uses the same 1e-12 tolerance as the
    delegated native rotation path, so these inputs are accepted and a
    genuinely complex coefficient is still rejected.
    """

    dressed = SparsePauliOp(
        ["ZZ", "XI"], coeffs=np.array([0.5 + 1.0e-17j, 0.25 - 5.0e-18j])
    )
    bound = evaluate_trotter_bound(dressed, time=0.5, steps=1, order=1)
    assert np.isfinite(bound) and bound > 0.0
    complex_op = SparsePauliOp(["ZZ", "XI"], coeffs=np.array([0.5 + 0.1j, 0.25]))
    with pytest.raises(ValueError, match="must be real"):
        evaluate_trotter_bound(complex_op, time=0.5, steps=1, order=1)


@pytest.mark.parametrize("order", [1, 2])
def test_pauli_triangle_bound_dominates_dense_tail_sum_on_random_inputs(order: int) -> None:
    rng = np.random.default_rng(7301 + order)
    labels = ("XI", "YI", "ZI", "IX", "IY", "IZ", "XX", "XY", "XZ", "YY", "YZ", "ZZ")
    for _ in range(20):
        selected = rng.choice(labels, size=6, replace=False)
        coefficients = rng.normal(size=6)
        hamiltonian = SparsePauliOp.from_list(list(zip(selected, coefficients, strict=True)))
        matrices = _term_matrices(hamiltonian)
        if order == 1:
            dense = _prop9_commutator_sum(matrices) / 2.0
        else:
            c12, c24 = _prop10_commutator_sums(matrices)
            dense = c12 / 12.0 + c24 / 24.0
        # A draw without tail cancellation makes the two equal in exact
        # arithmetic, so the relative roundoff _DENSE_TAIL_SUM_REL_TOL is allowed.
        for variant in ("exact_census", "relaxed_prefix"):
            upper = trotter_bound_coefficient(hamiltonian, order=order, bound_variant=variant)
            assert upper >= dense * (1.0 - _DENSE_TAIL_SUM_REL_TOL)


@pytest.mark.parametrize(
    "order, terms",
    [
        (
            1,
            [
                ("IZ", 0.016657300576047057),
                ("IY", 0.20573134494682813),
                ("XI", -0.7835948765056134),
                ("ZZ", 1.2264980292859606),
                ("XZ", 0.9432005776780167),
                ("XY", -0.12182388148769023),
            ],
        ),
        (
            2,
            [
                ("YX", -1.302179506862318),
                ("XX", 0.12784040316728537),
                ("XZ", -0.3162425923435822),
                ("XI", -0.016801157504288795),
                ("ZZ", -0.85304392757358),
            ],
        ),
    ],
)
def test_tail_sum_cancellation_makes_structural_bound_strictly_looser(
    order: int, terms: list[tuple[str, float]]
) -> None:
    hamiltonian = SparsePauliOp.from_list(terms)
    structural = trotter_bound_coefficient(hamiltonian, order=order)
    matrices = _term_matrices(hamiltonian)
    if order == 1:
        dense = _prop9_commutator_sum(matrices) / 2.0
    else:
        c12, c24 = _prop10_commutator_sums(matrices)
        dense = c12 / 12.0 + c24 / 24.0
    assert dense_trotter_bound_coefficient(hamiltonian, order=order) == pytest.approx(dense, rel=2e-13, abs=0)
    assert structural > dense


@pytest.mark.parametrize("order,step_count", [(2, 7), (4, 5)])
def test_production_bound_uses_no_dense_operator_or_spectral_norm(monkeypatch, order, step_count) -> None:
    error_budget_module = importlib.import_module(
        "nwqlib.subroutines.trotterization.error_budget"
    )
    def fail(*_args, **_kwargs):
        raise AssertionError("dense validation owner reached")

    monkeypatch.setattr(SparsePauliOp, "to_matrix", fail)
    monkeypatch.setattr(error_budget_module, "_spectral_norm", fail)
    selection = select_trotter_step_count(
        _anchor_three_qubit(), time=0.9, error_budget=0.05, order=order
    )
    assert selection.step_count == step_count
    assert selection.bound_method == "pauli_triangle"
    assert selection.bound_value_status == "structural_upper_bound"


def test_two_term_pauli_laws_zero_coefficients_and_identity_contract() -> None:
    anticommuting = SparsePauliOp.from_list([("X", 0.5), ("Z", -0.25)])
    # C1 = 2 (1/2)(1/4) gives W = 1/8. C12 = 4 (1/4)(1/4)(1/2) (the k = j triple) and
    # C24 = 4 (1/2)**2 (1/4) give W = 1/96 + 1/96 = 1/48. The outward W_up dominates each, and a lost
    # factor of the order-1 sum or of the nested C12 term (1/8 -> 1/16, 1/48 -> 1/64) falls below.
    assert Fraction(trotter_bound_coefficient(anticommuting, order=1)) >= Fraction(1, 8)
    for variant in ("exact_census", "relaxed_prefix"):
        second = trotter_bound_coefficient(anticommuting, order=2, bound_variant=variant)
        assert Fraction(second) >= Fraction(1, 48)
    with_zero = SparsePauliOp.from_list([("X", 0.5), ("Z", 0.0)])
    assert trotter_bound_coefficient(with_zero, order=1) == 0.0
    assert trotter_bound_coefficient(with_zero, order=2) == 0.0
    one_term = select_trotter_step_count(with_zero, time=1, error_budget=1e-12, order=4)
    assert (one_term.step_count, one_term.bound_value) == (1, 0.0)
    with pytest.raises(ValueError, match="identity term"):
        trotter_bound_coefficient(SparsePauliOp.from_list([("I", 0.0)]), order=1)


def _anticommute(left: str, right: str) -> bool:
    """Independent label test: an odd number of positions with two different non-identity symbols."""
    return sum(a != "I" and b != "I" and a != b for a, b in zip(left, right, strict=True)) % 2 == 1


def _exact_triangle(terms, order):
    """Exact rational Pauli-triangle W, relaxed W_2,rel and the pair/nested test counts.

    W_1 = sum_A a_i a_j and W_2 = sum_T a_i a_j a_k / 3 + sum_A a_i^2 a_j / 6, with A the anticommuting
    i < j and T the (i, j, k) with (i, j) in A, k > i (k = j included) and P_k anticommuting with P_i P_j,
    which by bilinearity is anticommutation with exactly one of P_i, P_j. W_2,rel caps its nested mass
    by min(S_i, D_i+D_j-a_i), with S_i the suffix and D_v all anticommuting-neighbor magnitudes
    (error_budget module comment and coefficient_up). Neighbor parity is evaluated from characters.
    """
    labels = [label for label, _ in terms]
    a = [abs(Fraction(value)) for _, value in terms]
    p = len(a)
    degree = [sum((a[k] for k in range(p) if _anticommute(labels[v], labels[k])), Fraction(0))
              for v in range(p)]
    first = relaxed = second = Fraction(0)
    pair_tests = nested_tests = 0
    for i in range(p):
        for j in range(i + 1, p):
            pair_tests += 1
            if not _anticommute(labels[i], labels[j]):
                continue
            first += a[i] * a[j]
            second += a[i] ** 2 * a[j] / 6
            cap = min(sum(a[i + 1:], Fraction(0)), degree[i] + degree[j] - a[i])
            relaxed += a[i] ** 2 * a[j] / 6 + a[i] * a[j] * cap / 3
            for k in range(i + 1, p):
                nested_tests += 1
                if _anticommute(labels[k], labels[i]) != _anticommute(labels[k], labels[j]):
                    second += a[i] * a[j] * a[k] / 3
    return (first if order == 1 else second), relaxed, pair_tests, nested_tests


def _labels(rng, width, count):
    return ["".join(rng.choice(list("IXYZ"), size=width)) for _ in range(count)]


@pytest.mark.parametrize("width", [2, 65])
def test_outward_census_dominates_the_exact_rational_triangle(width) -> None:
    """W_up >= the exact rational W for each variant, with the same pair/nested test events."""
    rng = np.random.default_rng(4100 + width)
    draws = []
    for _ in range(4):
        labels = [label for label in _labels(rng, width, 7) if set(label) != {"I"}]
        coefficients = list(rng.uniform(-1.0, 1.0, size=len(labels)))
        draws.append(list(zip(labels, coefficients, strict=True)))
    # A duplicate term, an exact zero and a 1e-300 coefficient beside unit-scale ones.
    base = draws[0]
    draws.append(base + [base[0], (base[1][0], 0.0), (base[2][0], 1.0e-300)])
    # XI and ZI anticommute; six later IZ commute with both. coefficient_up's degree cap
    # has U_01=1, giving W_rel=1/3+1/6=1/2, versus suffix W=7/3+1/6=5/2.
    cap_terms = [(label + "I" * (width - 2), 1.0) for label in ("XI", "ZI") + ("IZ",) * 6]
    draws.append(cap_terms)
    # Every magnitude tiny, so every monomial is far below the binary64 range.
    draws.append([(label, 1.0e-300 * value) for label, value in base])
    for terms in draws:
        operator = SparsePauliOp.from_list(terms)
        for order in (1, 2):
            exact, relaxed, pair_tests, nested_tests = _exact_triangle(terms, order)
            evaluation = error_budget._bound_coefficient_evaluation(operator, order=order)
            assert evaluation.coefficient >= exact
            assert evaluation.pair_commutation_checks == pair_tests
            assert evaluation.nested_commutation_checks == (nested_tests if order == 2 else 0)
            assert Fraction(trotter_bound_coefficient(operator, order=order)) >= exact
            if order == 2:
                loose = error_budget._bound_coefficient_evaluation(
                    operator, order=2, bound_variant="relaxed_prefix"
                )
                assert relaxed >= exact and loose.coefficient >= relaxed
                assert loose.nested_commutation_checks == 0
                if terms is cap_terms:
                    assert loose.coefficient < Fraction(5, 2)


def _random_operator(count, width, seed):
    rng = np.random.default_rng(seed)
    labels = set()
    while len(labels) < count:
        label = "".join(rng.choice(list("IXYZ"), size=width))
        if set(label) != {"I"}:
            labels.add(label)
    return SparsePauliOp.from_list(
        list(zip(sorted(labels), rng.uniform(-1.0, 1.0, size=count), strict=True))
    )


def test_census_choice_uses_counts_not_memory_and_refusals_state_the_need(monkeypatch) -> None:
    """"auto" compares w*N(A) with the threshold, inclusively, and the limits only refuse.

    The threshold is moved to this operator's own structural count, so the boundary is exercised without
    a billion tests. A memory limit that admits the exact census leaves its value and expression unchanged.
    A smaller one refuses the exact census, chosen or requested, and names the bytes of the relaxed one.
    An explicit work limit is checked before the pair scan and names the relaxed work after it. The
    120 distinct commuting Z strings on 7 qubits have no anticommuting pair, so no nested tile exists,
    the estimate is 288 * 120 = 34,560 bytes, and W_up = 0 is computed under max_bytes=145,000.
    """
    operator = _random_operator(60, 8, 20260929)
    labels = [label for label, _ in error_budget._validated_terms(operator)]
    census = error_budget.census_structure(labels, 8, 2)
    words = census.word_tests
    assert census.variant == "exact_census" and words == census.nested_tests > 0
    assert words == sum(len(row) * (59 - i) for i, row in enumerate(census.rows))
    for threshold, variant in ((words, "exact_census"), (words - 1, "relaxed_prefix")):
        monkeypatch.setattr(error_budget, "EXACT_CENSUS_WORD_TESTS", threshold)
        chosen = error_budget._bound_coefficient_evaluation(operator, order=2)
        assert (chosen.bound_variant, chosen.nested_word_tests) == (variant, words)
        assert chosen.nested_commutation_checks == (words if variant == "exact_census" else 0)
        assert error_budget._bound_coefficient_evaluation(operator, order=1).bound_variant == "exact_census"
    monkeypatch.undo()
    tile = max(min(32, len(row)) * (59 - i) for i, row in enumerate(census.rows))
    assert census.nested_tile == tile > 0
    exact_bytes = error_budget.census_bytes(60, 8, census.pairs, order=2, variant="exact_census", tile=tile)
    relaxed_bytes = error_budget.census_bytes(60, 8, census.pairs, order=2, variant="relaxed_prefix")
    assert relaxed_bytes < exact_bytes
    free = error_budget._bound_coefficient_evaluation(operator, order=2)
    tight = error_budget._bound_coefficient_evaluation(operator, order=2, max_bytes=exact_bytes)
    assert (tight.coefficient, tight.bound_variant) == (free.coefficient, "exact_census")
    for requested in ("auto", "exact_census"):
        with pytest.raises(ResourceLimitError, match=f"relaxed_prefix' needs about {relaxed_bytes} bytes"):
            trotter_bound_coefficient(operator, order=2, bound_variant=requested, max_bytes=exact_bytes - 1)
    relaxed = error_budget._bound_coefficient_evaluation(
        operator, order=2, bound_variant="relaxed_prefix", max_bytes=exact_bytes - 1)
    # Each outward value bounds its own exact expression, and the relaxed expression dominates the full
    # one exactly. The two rounded values are not compared with each other.
    exact_w, relaxed_w, _, _ = _exact_triangle(list(error_budget._validated_terms(operator)), 2)
    assert relaxed.bound_variant == "relaxed_prefix" and relaxed.coefficient >= relaxed_w >= exact_w
    assert free.coefficient >= exact_w
    with pytest.raises(ValueError, match="pair scan needs work=.*above max_work=1000$"):
        trotter_bound_coefficient(operator, order=2, max_work=1000)
    pair_scan = 16 * 60 * 9 + 60 * 8 + 60 * 59 // 2
    with pytest.raises(ValueError, match="exact_census. needs work=.*relaxed_prefix' needs work="):
        trotter_bound_coefficient(operator, order=2, max_work=pair_scan + 1)
    commuting = SparsePauliOp([format(i, "07b").translate(str.maketrans("01", "IZ")) for i in range(1, 121)],
                              np.ones(120))
    assert error_budget.census_bytes(120, 7, 0, order=2, variant="exact_census") == (288 + 3 * 7) * 120
    assert trotter_bound_coefficient(commuting, order=2, max_bytes=145_000) == 0.0


def test_auto_census_counts_each_weighting() -> None:
    """"auto" compares N(A)*max(w, K) with the threshold, so K weightings cost K*N(A) beside w*N(A).

    N(A) is counted from the labels: two Pauli strings anticommute when an odd number of positions hold
    two distinct non-identity letters. One weighting keeps the w*N(A) choice. The largest cohort that
    stays exact is the threshold divided by N(A), and one more weighting takes the relaxation while the
    word tests stay w*N(A). An explicit request ignores the count. On the 1000-term table of the
    threshold's calibration, N(A) = 80,918,050 gives 1,294,688,800 for 16 weightings and 1,375,606,850
    for 17.
    """
    labels = ["XYZ", "ZZI", "YIX", "IXY", "XXX", "ZYI", "IZZ", "YXI"]
    p = len(labels)

    def anticommute(a, b):
        return sum(x != "I" and y != "I" and x != y for x, y in zip(a, b, strict=True)) % 2 == 1

    n = sum(p - i - 1 for i in range(p) for j in range(i + 1, p) if anticommute(labels[i], labels[j]))
    assert n > 0
    one = error_budget.census_structure(labels, 3, 2)
    assert (one.nested_tests, one.word_tests, one.selection_count, one.variant) == (n, n, n, "exact_census")
    k = error_budget.EXACT_CENSUS_WORD_TESTS // n
    cohort = error_budget.census_structure(labels, 3, 2, weightings=k)
    assert (cohort.selection_count, cohort.variant) == (n * k, "exact_census")
    larger = error_budget.census_structure(labels, 3, 2, weightings=k + 1)
    assert (larger.variant, larger.word_tests, larger.selection_count) == ("relaxed_prefix", n, n * (k + 1))
    assert error_budget.census_structure(labels, 3, 2, "exact_census", weightings=k + 1).variant == "exact_census"
    assert error_budget.census_structure(labels, 3, 1, weightings=k + 1).variant == "exact_census"
    calibration = 80_918_050
    assert [error_budget.choose_variant(2, "auto", calibration * k) for k in (16, 17)] == [
        "exact_census", "relaxed_prefix"]


def test_node_weightings_share_one_census_and_zero_magnitudes_remove_terms() -> None:
    """Rows of magnitudes contract against one structure, and a zero removes its term exactly.

    Each row's bound dominates the exact rational triangle of the terms it keeps, in their order, on a
    width of 70 qubits (two mask words), and equals the single-row contraction.
    """
    rng = np.random.default_rng(7070)
    labels = [label for label in _labels(rng, 70, 9) if set(label) != {"I"}]
    magnitudes = np.abs(rng.uniform(-1.0, 1.0, size=(3, len(labels))))
    magnitudes[1, 0] = magnitudes[2, -1] = magnitudes[2, 3] = 0.0
    census = error_budget.census_structure(labels, 70, 2, "exact_census")
    for variant in ("exact_census", "relaxed_prefix"):
        shared = error_budget.coefficient_up(magnitudes, census.rows, order=2, variant=variant,
                                             x=census.x, z=census.z)
        for row, bound in zip(magnitudes, shared, strict=True):
            kept = [(label, value) for label, value in zip(labels, row, strict=True) if value]
            exact, relaxed, _, _ = _exact_triangle(kept, 2)
            assert bound >= (exact if variant == "exact_census" else relaxed)
            alone = error_budget.coefficient_up(row, census.rows, order=2, variant=variant,
                                                x=census.x, z=census.z)
            assert bound == alone


@pytest.mark.parametrize("values", ([1.0, 2.0**-53, 2.0**-53], [2.0**-41, 2.0**-100], [2.0**-1074, 2.0**-1074, 0.0]))
def test_nonnegative_sums_lie_within_two_steps_above_the_exact_sum(values):
    # The exact rational sum S and its nearest binary64 value give the
    # interval [S, next(next(RN(S)))], in every order of the addends, for the
    # dropped Pauli mass and the imaginary-time coefficient sum alike.
    from itertools import permutations
    from nwqlib.subroutines.qsp.imaginary_time import _upward_sum
    from nwqlib.subroutines.trotterization.error_budget import upper_dropped_mass

    exact = sum(map(Fraction, values))
    top = math.nextafter(math.nextafter(float(exact), math.inf), math.inf)
    masses = {upper_dropped_mass(order) for order in permutations(values)}
    sums = {_upward_sum(np.array(order)) for order in permutations(values)}
    assert len(masses) == 1
    assert all(exact <= Fraction(value) <= Fraction(top) for value in masses | sums)


def test_nonnegative_sums_keep_one_term_exact_and_refuse_nonfinite_input():
    from nwqlib.subroutines.qsp.imaginary_time import _upward_sum
    from nwqlib.subroutines.trotterization.error_budget import upper_dropped_mass

    for total in (upper_dropped_mass([5e-13]), _upward_sum(np.array([5e-13]))):
        assert total == 5e-13
    for total in (upper_dropped_mass([0.0, -0.0]), _upward_sum(np.array([0.0, -0.0]))):
        assert total == 0.0 and math.copysign(1.0, total) == 1.0
    largest = np.finfo(float).max
    for values in ([largest, largest], [math.nan, 1.0], [math.inf, 1.0]):
        with pytest.raises(ValueError):
            upper_dropped_mass(values)
        with pytest.raises(ValueError):
            _upward_sum(np.array(values))
    with pytest.raises(ValueError):
        _upward_sum(np.array([1.0, -0.0, -2.0**-1074]))


def _schubert_mendl_coefficient(terms, order):
    """Evaluate the s = 1 commutator coefficient of Schubert and Mendl, arXiv:2306.10603v2, Theorem 1, Eq. (9).

    (1/(p+1)!) sum_{j>=2} sum_{q_2+...+q_j=p, q_j>0} binom(p; q) ||ad_{A_2}^{q_2} ... ad_{A_j}^{q_j} B_j||
    for the unmerged stages A_k = s_k c_{g(k)} P_{g(k)}, A_1 acting first and B_j = sum_{l<j} A_l. The
    multinomial sum is formed as truncated noncommutative word polynomials in the term indices:
    T_j = prod_{i=2..j} sum_r |s_i|**r g(i)**r / r!, read left to right as outer to inner, and the
    length-p part of T_j - T_{j-1} holds exactly the q with q_j > 0. Each word's coefficient times p!
    multiplies the spectral norm of its nested commutator of the signed c P matrices on the signed
    prefix B_j; contributions are never cancelled against each other. The durations come from
    _lchs_suzuki_reference.suzuki_stage_weights. Test oracle for small m and p only.
    """
    from _lchs_suzuki_reference import pauli_matrix, suzuki_stage_weights

    matrices = [value * pauli_matrix(label) for label, value in terms]
    stages = suzuki_stage_weights(len(terms), order)
    previous = {(): 1.0}
    prefix = np.zeros_like(matrices[0]) + stages[0][1] * matrices[stages[0][0]]
    total = 0.0
    for index, duration in stages[1:]:
        current = dict(previous)
        for word, weight in previous.items():
            for power in range(1, order - len(word) + 1):
                key = word + (index,) * power
                current[key] = current.get(key, 0.0) + weight * abs(duration) ** power / math.factorial(power)
        for word, weight in current.items():
            if len(word) == order and weight != previous.get(word, 0.0):
                nested = prefix
                for outer in reversed(word):
                    nested = matrices[outer] @ nested - nested @ matrices[outer]
                total += math.factorial(order) * (weight - previous.get(word, 0.0)) * np.linalg.norm(nested, 2)
        prefix = prefix + duration * matrices[index]
        previous = current
    return total / math.factorial(order + 1)


@pytest.mark.parametrize("terms,order", [
    ([("X", 1.0), ("Z", 1.0)], 1), ([("X", 1.0), ("Z", 1.0)], 2),
    ([("X", 1.0), ("Z", 0.5)], 4), ([("Z", 0.5), ("X", -1.0)], 4), ([("X", 1.0), ("Z", 0.5)], 6),
    ([("XI", 0.5), ("YZ", -0.75), ("IZ", 0.25), ("ZX", 0.5)], 4),
    ([("X", 1.0), ("Z", 0.5), ("X", -1.0)], 4),
    ([("XX", 1.0), ("YY", 0.5)], 4),
])
def test_connected_tree_coefficient_dominates_the_published_commutator_sum(terms, order):
    """W_SM <= W_tree for the supplied order, on two-term, three-block, repeated-label and commuting inputs.

    For unscaled X, Z the published sum is 1 at order 1 and 7/6 at order 2 (Lie: ||[Z, X]||/2; Strang:
    (2 + 1 + 4)/6), and the tree coefficients are lambda*D = 2 and 2*lambda*D**2 = 4. The repeated X, Z, -X
    word has a nonzero product error although its terms sum to Z. XX and YY commute, so W_SM is zero, while
    the per-site estimate of their neighbor mass is positive and only gives a valid upper bound. The norms
    are of small matrices with dyadic entries; 1e-12 covers their binary64 evaluation.
    """
    oracle = _schubert_mendl_coefficient(terms, order)
    tree = error_budget.connected_tree_coefficient(terms, order)
    if terms == [("X", 1.0), ("Z", 1.0)]:
        assert oracle == pytest.approx({1: 1.0, 2: 7 / 6}[order], rel=1e-12)
        assert tree == {1: 2, 2: 4}[order]
    assert oracle <= float(tree) * (1 + 1e-12)
    if terms == [("XX", 1.0), ("YY", 0.5)]:
        assert oracle == 0.0 < tree


def _chain(length, *, even_odd=False):
    """Ordered Z_i X_{i+1} terms on length + 1 sites, ascending or with even i first, then odd i."""
    order = sorted(range(length), key=lambda i: (i % 2, i)) if even_odd else range(length)
    labels = []
    for i in order:
        label = ["I"] * (length + 1)
        label[length - i], label[length - 1 - i] = "Z", "X"
        labels.append(("".join(label), 1.0))
    return SparsePauliOp.from_list(labels)


@pytest.mark.parametrize("order", [4, 6])
def test_connected_tree_bound_reduces_steps_on_the_forty_term_chain(order):
    """On the ordered 40-term Z_i X_{i+1} chain, the tree bound beats the norm bound by the analytic ratio.

    lambda = 40 and the site scan gives D = 2 exactly, so W_tree/W_norm =
    V**(p+1)/(1+V**(p+1)) * 2**p (p+1)**(p-1) (2/40)**p, below 1/80 at p = 4 and 0.016807 at p = 6, with the
    same upward V_p in both. The count is the least r with W*t**(p+1)/r**p <= epsilon, so r - 1 fails it.
    Every adjacent pair anticommutes, so the ascending chain has 40 qubit-wise commuting blocks and no
    two-block bound; reordering even sites before odd ones gives two blocks, a different product.
    """
    chain = _chain(40)
    time, budget = 1.0, 1e-3
    norm = Fraction(trotter_bound_coefficient(chain, order=order, bound_variant="suzuki_norm"))
    tree = error_budget.connected_tree_coefficient([(label, 1.0) for label in chain.paulis.to_labels()], order)
    variation = error_budget._suzuki_variation_upper(order) ** (order + 1)
    ratio = variation / (1 + variation) * 2**order * (order + 1) ** (order - 1) * Fraction(1, 20) ** order
    assert tree / (norm if order == 2 else error_budget._suzuki_norm_coefficient(
        [(label, 1.0) for label in chain.paulis.to_labels()], order)) == ratio
    assert float(ratio) < {4: 1 / 80, 6: 0.016807}[order]
    auto = select_trotter_step_count(chain, time=time, error_budget=budget, order=order)
    previous = select_trotter_step_count(chain, time=time, error_budget=budget, order=order, bound_variant="suzuki_norm")
    assert auto.bound_variant == "connected_tree" and auto.bound_method == "connected_commutator_tree"
    assert auto.step_count < previous.step_count
    r = auto.step_count
    assert tree * Fraction(time) ** (order + 1) / r**order <= Fraction(budget)
    assert r == 1 or tree * Fraction(time) ** (order + 1) / (r - 1) ** order > Fraction(budget)
    assert auto.bound_value == evaluate_trotter_bound(chain, time=time, steps=r, order=order,
                                                      bound_variant="connected_tree")
    with pytest.raises(ValueError, match="contiguous"):
        trotter_bound_coefficient(chain, order=4, bound_variant="two_block")
    if order == 4:
        reordered = select_trotter_step_count(_chain(40, even_odd=True), time=time, error_budget=budget, order=4)
        assert reordered.bound_variant == "two_block"


def test_auto_keeps_the_cheaper_bound_on_dense_conflicts_and_feasible_estimates_under_limits():
    """Auto takes the norm bound when every pair conflicts, and the explicit-limit rule keeps earlier admissions.

    X, Y, Z on one qubit give lambda = 3 and D = 2, so the tree coefficient exceeds the norm one. On the
    40-term chain a work limit that fits the norm pass (16*40*42 + 40 units) but not the tree pass leaves
    auto with the norm bound, as before the tree bound existed, and an explicit tree request reports the
    work of the norm bound. The same default call with an explicit large memory limit selects the same bound.
    """
    triple = SparsePauliOp.from_list([("X", 1.0), ("Y", 1.0), ("Z", 1.0)])
    selection = select_trotter_step_count(triple, time=1.0, error_budget=1e-3, order=4)
    assert selection.bound_variant == "suzuki_norm"
    chain = _chain(40)
    norm_work = 16 * 40 * 42 + 40
    args = dict(time=1.0, error_budget=1e-3, order=6)
    limited = select_trotter_step_count(chain, max_work=norm_work, **args)
    norm = select_trotter_step_count(chain, bound_variant="suzuki_norm", **args)
    assert (limited.bound_variant, limited.step_count) == ("suzuki_norm", norm.step_count)
    with pytest.raises(ResourceLimitError, match=f"bound_variant='suzuki_norm', needs work={norm_work}"):
        select_trotter_step_count(chain, max_work=norm_work, bound_variant="connected_tree", **args)
    default = select_trotter_step_count(chain, **args)
    assert select_trotter_step_count(chain, max_bytes=10**9, **args).to_dict() == default.to_dict()
