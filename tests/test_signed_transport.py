"""Signed inter-step transport bound: enclosure, cancellation, decisions and admission.

Independent references are dense products of SciPy exponentials with stage
weights in 50-digit arithmetic (``_lchs_suzuki_reference``) and
``scipy.linalg.expm`` of the summed operator, on at most three qubits.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.linalg
from qiskit.quantum_info import SparsePauliOp

from _lchs_suzuki_reference import ordered_suzuki_reference
from nwqlib.subroutines.trotterization import (
    select_signed_transport_steps,
    select_trotter_step_count,
    signed_transport_bound,
)

_ISING = [("ZZI", 1.0), ("IZZ", 1.0), ("XII", 0.8), ("IXI", 0.8), ("IIX", 0.8)]


def _true_error(terms, time, steps, order):
    operator = SparsePauliOp.from_list(terms).to_matrix()
    product = ordered_suzuki_reference(terms, final_time=time, reps=steps, order=order)
    return np.linalg.norm(product - scipy.linalg.expm(-1j * time * operator), 2)


@pytest.mark.parametrize("terms,order,time,steps", [
    ([("X", 0.3), ("Z", 0.2)], 1, 0.5, 3),
    ([("X", 0.6), ("Y", 0.4), ("Z", -0.5)], 1, 1.0, 3),
    ([("XZ", 0.6), ("YI", 0.4), ("ZY", -0.5)], 2, 1.5, 2),
    ([("X", 0.75), ("Y", 1.0)], 2, 2.0, 4),
    ([("X", 0.5), ("Z", -0.25)], 4, 1.25, 3),
    ([("ZZ", 1.0), ("XI", 0.8), ("IX", -0.8)], 4, 0.9, 5),
    ([("XI", 0.5), ("YZ", 0.3), ("ZY", -0.4)], 6, 1.0, 2),
])
def test_signed_transport_encloses_the_true_error(terms, order, time, steps):
    """The returned interval contains the spectral error of the independently formed product.

    The dense error is evaluated in binary64 on matrices of entries of order one, so 1e-14 covers its rounding.
    """
    bound = signed_transport_bound(SparsePauliOp.from_list(terms), time=time, steps=steps, order=order)
    actual = _true_error(terms, time, steps, order)
    assert bound.status == "enclosed"
    assert bound.lower - 1e-14 <= actual <= bound.decision_upper + 1e-14
    assert actual <= min(bound.upper, bound.unsigned_upper) + 1e-14


def test_rotating_pair_shows_cancellation_and_a_short_time_shows_none():
    """H = (3/4)X + Y: across a half period the transported Strang defect keeps only its part along H.

    The leading defect is v = (-a b**2/3, a**2 b/6, 0) h**3 in Pauli-vector form. At t = pi/omega,
    omega = 5/4, conjugation by U**j turns its perpendicular part through a full turn over r steps, so the
    signed sum keeps |v . n|/|v| of r|v|, about 0.28, plus corrections of order h. At t = 0.05 the steps
    turn it by at most 2*omega*t = 0.125 rad, so the signed sum is at least cos(0.125) > 0.99 of the unsigned
    one: the tight enclosure may still prove that small gain, but the gain stays below one percent.
    """
    terms = [("X", 0.75), ("Y", 1.0)]
    operator = SparsePauliOp.from_list(terms)
    turning = signed_transport_bound(operator, time=math.pi / 1.25, steps=12, order=2, degree=20)
    assert turning.cancellation_proved
    assert 0.2 < turning.linear_upper / turning.unsigned_linear_lower < 0.4
    assert turning.lower <= _true_error(terms, math.pi / 1.25, 12, 2) <= turning.upper
    still = signed_transport_bound(operator, time=0.05, steps=4, order=2)
    assert still.linear_lower >= 0.99 * still.unsigned_linear_upper


def test_ising_chain_is_certified_at_fourteen_steps_where_the_monomial_bound_needs_sixty_five():
    """At t = 0.9, budget 1e-6 and order 4, the signed bound decides each tested count from its own enclosure.

    An independent dyadic certificate of this ordered chain places the error at 13 steps in
    [1.2694e-6, 1.3302e-6] and at 14 in [9.4365e-7, 9.8885e-7]. With degree 12 the transport enclosure
    excludes 13 and admits 14, while 3 is undetermined because the degree-12 Taylor tail at h = 0.3 is wide.
    The selection therefore names 14 without claiming minimality. The released fourth-order two-block
    bound needs 65 repetitions for the same budget.
    """
    operator = SparsePauliOp.from_list(_ISING)
    selection = select_signed_transport_steps(operator, time=0.9, error_budget=1e-6, candidates=(3, 13, 14),
                                              order=4, degree=12)
    decisions = [bound.decision for bound in selection.bounds]
    assert decisions == ["undetermined", "excluded", "sufficient"]
    assert selection.step_count == 14 and not selection.minimal_over_tested and not selection.minimal
    at_14 = selection.bounds[2]
    assert 9.4364e-7 < at_14.lower <= at_14.upper < 9.8885e-7
    assert at_14.cancellation_proved and at_14.unsigned_upper > 1e-6
    assert select_trotter_step_count(operator, time=0.9, error_budget=1e-6, order=4).step_count == 65


def test_limits_stop_at_the_actual_product_and_keep_the_consumed_work():
    """A limit stops at the sparse product that would exceed it, with the work, support and stage consumed.

    For .75X + Y, order 1, degree 5, Gram power 2, t = .5 and r = 3, the unlimited bound uses 143 coefficient
    products. Both entry points return a record, never an exception: at 32 the series stops after 29 products,
    at 142 the final norm stops after 142, and 143 encloses. On the open four-site Ising chain at order 2,
    degree 3, Gram power 1, t = .2 and r = 2, a limit equal to the unlimited work, 7576 products, encloses
    with a largest support of 128 labels, all 2**7 that the generator rank allows, counted before cancellation.
    A byte limit of 30 live labels stops in the series before any polynomial holds a 31st label.
    """
    pair = SparsePauliOp.from_list([("X", 0.75), ("Y", 1.0)])
    settings = {"time": 0.5, "order": 1, "degree": 5, "gram_power": 2}
    assert signed_transport_bound(pair, steps=3, **settings).work == 143
    for limit, work, stage in ((32, 29, "series"), (142, 142, "transported norm"), (143, 143, None)):
        bound = signed_transport_bound(pair, steps=3, max_work=limit, **settings)
        (selected, later) = select_signed_transport_steps(pair, error_budget=1e-3, candidates=(3, 5), max_work=limit,
                                                          **settings).bounds
        for record in (bound, selected):
            assert (record.work, record.limit_stage) == (work, stage)
            assert record.status == ("enclosed" if stage is None else "resource_limited")
            assert record.max_support == (2 if stage == "series" else 4)
        assert later.status == "resource_limited"
        assert later.limit_stage is None or limit == 143
    chain = SparsePauliOp.from_list([("IIZZ", 1.0), ("IZZI", 1.0), ("ZZII", 1.0), ("IIIX", 0.8), ("IIXI", 0.8),
                                     ("IXII", 0.8), ("XIII", 0.8)])
    settings = {"time": 0.2, "steps": 2, "order": 2, "degree": 3, "gram_power": 1}
    free = signed_transport_bound(chain, **settings)
    assert (free.work, free.max_support, free.generator_rank) == (7576, 128, 7)
    assert signed_transport_bound(chain, max_work=7576, **settings).upper == free.upper
    stopped = signed_transport_bound(chain, max_work=7575, **settings)
    assert stopped.status == "resource_limited" and stopped.upper is None and 0 < stopped.work <= 7575
    small = signed_transport_bound(chain, max_bytes=30 * (3 * 4 + 12) * 256, **settings)
    assert small.limit_stage == "series" and small.max_support == 30 and "max_bytes" in small.reason


@pytest.mark.parametrize("order", [2, 4])
def test_lchs_refinement_uses_the_signed_bound_on_saved_nodes_and_steps(order):
    """Fixed-step refinement with pf_bound='signed_transport' bounds every node's actual error and can only tighten.

    For the one-qubit generator k*L + H with L = I/2 + Z/5 - Y/10 and H = 3X/10 on the integer grid
    k = 0, 1, -2, -1, each record's product-formula value must exceed the spectral distance between the
    node's independently formed product at the saved steps and its exact evolution, and the signed record
    is the smaller of two valid upper bounds, so the refined total cannot exceed the commutator one.
    """
    from _lchs_suzuki_reference import pauli_matrix
    from nwqlib import LinearDynamics, plan, solve
    from nwqlib.algorithms.lchs import LCHS, LCHSRefinement, Trotter
    from nwqlib.algorithms.lchs.provider_config import ProviderConfig
    from nwqlib.algorithms.lchs.time_independent_terms import _fixed_trotter_certificate_records, stored_pf_nodes

    l_part = 0.5 * pauli_matrix("I") + 0.2 * pauli_matrix("Z") - 0.1 * pauli_matrix("Y")
    h_part = 0.3 * pauli_matrix("X")
    time, steps = 2.5, 3
    grid = ProviderConfig(implementation="signed_binary_uniform", parameters={"num_qubits": 2, "lsb_position": 0})
    method = LCHS(ham_evo=Trotter(steps=steps, order=order), k_quadrature=grid, approx_tol=0.1)
    result = solve(plan(LinearDynamics(A=l_part + 1j * h_part, initial_state=[1.0, 0.0], time=time), method=method,
                        execution="classical"))
    nodes = stored_pf_nodes(result.plan._native["native_data"])
    k_values = (0.0, 1.0, -2.0, -1.0)
    records = {}
    for bound in ("commutator", "signed_transport"):
        (records[bound],) = _fixed_trotter_certificate_records(nodes=nodes, applications=((time, (steps,) * 4),),
                                                               method=method, pf_bound=bound)
    for k_value, commutator, signed in zip(k_values, records["commutator"], records["signed_transport"], strict=True):
        terms = [(label, value) for label, value in (("X", 0.3), ("Y", -0.1 * k_value), ("Z", 0.2 * k_value)) if value]
        actual = _true_error(terms, time, steps, order) if len(terms) > 1 else 0.0
        assert actual <= signed.pf_bound_value <= commutator.pf_bound_value
    assert any(record.bound_variant == "signed_transport" for record in records["signed_transport"])
    _, plain = result.verify(checks=LCHSRefinement(components=("fixed_pf",)))
    _, signed = result.verify(checks=LCHSRefinement(components=("fixed_pf",), pf_bound="signed_transport"))
    assert 0 < signed[0].fact.value.value <= plain[0].fact.value.value


def test_signed_refinement_with_dense_validation_checks_the_commutator_bound():
    """Dense validation checks the commutator bound, which a smaller signed bound of the same error may replace.

    For A = Y + 0.75iX (nodes k*Y + 0.75X), t = pi/1.25, order 2 and 12 saved steps, the signed transport
    bound is below the dense commutator bound of the k = 1 node. Both are upper bounds on the same ideal error,
    so the dense check applies to the commutator bound before the signed one replaces it.
    """
    from _lchs_suzuki_reference import pauli_matrix
    from nwqlib import LinearDynamics, plan, solve
    from nwqlib.algorithms.lchs import LCHS, LCHSRefinement, Trotter
    from nwqlib.algorithms.lchs.provider_config import ProviderConfig

    grid = ProviderConfig(implementation="signed_binary_uniform", parameters={"num_qubits": 2, "lsb_position": 0})
    method = LCHS(ham_evo=Trotter(steps=12, order=2), k_quadrature=grid, approx_tol=0.1)
    problem = LinearDynamics(A=pauli_matrix("Y") + 0.75j * pauli_matrix("X"), initial_state=[1.0, 0.0],
                             time=math.pi / 1.25)
    result = solve(plan(problem, method=method, execution="classical"))
    _, plain = result.verify(checks=LCHSRefinement(components=("fixed_pf",), dense_validation=True))
    _, signed = result.verify(checks=LCHSRefinement(components=("fixed_pf",), dense_validation=True,
                                                    pf_bound="signed_transport"))
    assert 0 < signed[0].fact.value.value < plain[0].fact.value.value


def test_repetition_counts_must_be_exact_positive_integers():
    """A float count such as 1.9 is refused rather than truncated to r = 1, and NumPy integers are accepted."""
    operator = SparsePauliOp.from_list([("X", 0.75), ("Y", 1.0)])
    settings = {"time": 0.5, "order": 1, "degree": 5, "gram_power": 2}
    for candidates in ([1.9], [True], [0], []):
        with pytest.raises(ValueError):
            select_signed_transport_steps(operator, error_budget=1e-3, candidates=candidates, **settings)
    with pytest.raises(ValueError):
        signed_transport_bound(operator, steps=2.0, **settings)
    for degree in (4.9, "5", True):
        with pytest.raises(ValueError, match="degree"):
            signed_transport_bound(operator, steps=3, **(settings | {"degree": degree}))
    for budget in (0, -1, np.inf, np.nan):
        with pytest.raises(ValueError, match="error budget"):
            signed_transport_bound(operator, steps=3, error_budget=budget, max_work=1, **settings)
    selection = select_signed_transport_steps(operator, error_budget=1e-3, candidates=[np.int64(3)], **settings)
    assert selection.bounds[0].step_count == 3 and type(selection.bounds[0].step_count) is int


def _receipt_values(receipt):
    application = receipt.applications[0]
    arguments = {binding.parameter: getattr(binding.value, "value", binding.value) for binding in application.arguments}
    facts = {fact.fact.quantity: (fact.fact.value.value if fact.fact.value is not None else fact.fact.reason)
             for fact in application.facts}
    return arguments, facts


def test_signed_refinement_reports_the_winning_bound_its_limits_and_the_same_evidence_after_saving(tmp_path):
    """The receipt names the bound that decided each node, keeps the commutator evidence at a limit, and reloads.

    For A = 0.01Y + iX (nodes X + 0.01kY), t = 2*pi/sqrt(1.0001), order 1 and 2 saved steps, the step-norm sum
    of the local model is below the transported signed enclosure of the three nonzero-k nodes, so each record
    gives that value with variant "step_norm_sum", as the standalone bound decides (up to the rounding of the
    node coefficients that planning stores). For A = Y + 0.75iX at
    t = pi/1.25 and 12 steps with Taylor degree 30, max_bytes=80000 leaves the signed evaluator fewer labels than
    three nodes need: trotter_synthesis then equals the commutator refinement and the signed synthesis is unknown
    with the stop. A saved and reloaded Result gives the same receipt values as the original.
    """
    from _lchs_suzuki_reference import pauli_matrix
    from nwqlib import LinearDynamics, load_result, plan, solve
    from nwqlib.algorithms.lchs import LCHS, LCHSRefinement, Trotter
    from nwqlib.algorithms.lchs.provider_config import ProviderConfig
    from nwqlib.algorithms.lchs.time_independent_terms import _fixed_trotter_certificate_records, stored_pf_nodes

    grid = ProviderConfig(implementation="signed_binary_uniform", parameters={"num_qubits": 2, "lsb_position": 0})
    time = 2 * math.pi / math.sqrt(1.0001)
    method = LCHS(ham_evo=Trotter(steps=2, order=1), k_quadrature=grid, approx_tol=0.1)
    result = solve(plan(LinearDynamics(A=0.01 * pauli_matrix("Y") + 1j * pauli_matrix("X"), initial_state=[1.0, 0.0],
                                       time=time), method=method, execution="classical"))
    (records,) = _fixed_trotter_certificate_records(nodes=stored_pf_nodes(result.plan._native["native_data"]),
                                                    applications=((time, (2,) * 4),), method=method,
                                                    pf_bound="signed_transport")
    for k_value, record in zip((0.0, 1.0, -2.0, -1.0), records, strict=True):
        if k_value:
            alone = signed_transport_bound(SparsePauliOp.from_list([("X", 1.0), ("Y", 0.01 * k_value)]), time=time,
                                           steps=2, order=1)
            assert alone.decision_upper_source == "step_norm_sum" and alone.decision_upper < alone.upper
            assert record.bound_variant == "step_norm_sum"
            assert record.pf_bound_value == pytest.approx(alone.decision_upper, rel=1e-12)
    arguments, _ = _receipt_values(result.verify(checks=LCHSRefinement(components=("fixed_pf",),
                                                                        pf_bound="signed_transport"))[0])
    assert (arguments["step_norm_sum_selected"], arguments["signed_transport_selected"]) == (3, 0)

    method = LCHS(ham_evo=Trotter(steps=12, order=2), k_quadrature=grid, approx_tol=0.1)
    result = solve(plan(LinearDynamics(A=pauli_matrix("Y") + 0.75j * pauli_matrix("X"), initial_state=[1.0, 0.0],
                                       time=math.pi / 1.25), method=method, execution="classical"))
    _, plain = _receipt_values(result.verify(checks=LCHSRefinement(components=("fixed_pf",)))[0])
    capped = LCHSRefinement(components=("fixed_pf",), pf_bound="signed_transport", transport_degree=30,
                            max_bytes=80_000)
    arguments, facts = _receipt_values(result.verify(checks=capped)[0])
    assert facts["trotter_synthesis"] == plain["trotter_synthesis"]
    assert "stopped at a limit" in facts["refinement.signed_transport_synthesis"]
    assert arguments["signed_transport_resource_limited"] == 3 and arguments["signed_transport_work"] > 0
    assert arguments["known_peak_bytes"] > arguments["signed_transport_peak_bytes"] > 0
    full = LCHSRefinement(components=("fixed_pf",), pf_bound="signed_transport")
    fresh = _receipt_values(result.verify(checks=full)[0])
    assert fresh[1]["refinement.signed_transport_synthesis"] == fresh[1]["trotter_synthesis"]
    assert _receipt_values(load_result(result.save(tmp_path / "saved")).verify(checks=full)[0]) == fresh
