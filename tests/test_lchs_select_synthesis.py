"""Independent equivalence gates for homogeneous LCHS SELECT synthesis."""

from __future__ import annotations


import numpy as np
import pytest
import scipy.linalg
from qiskit.quantum_info import Operator

from conftest import lchs_dense_quadrature, lchs_quadrature_options
from _lchs_suzuki_reference import pauli_matrix, sorted_pauli_suzuki_2_reference
from nwqlib.algorithms.lchs.provider_config import ProviderConfig
from nwqlib.algorithms.lchs import LCHS, DenseExact, Trotter, TrotterErrorBudgeted
from nwqlib.algorithms.lchs.select_synthesis import (
    build_multiplexed_product_formula_select,
)
from nwqlib.algorithms.lchs.time_independent_terms import (
    generate_lchs_product_formula_select_plan,
)


def test_budgeted_plan_zeroes_inactive_repetitions() -> None:
    """Unequal branch step counts require zero angles only after that branch has finished its
    active repetitions.
    """
    rng = np.random.default_rng(17)
    basis, _ = np.linalg.qr(rng.standard_normal((4, 4)) + 1.0j * rng.standard_normal((4, 4)))
    l_part = basis @ np.diag([0.05, 0.11, 0.19, 0.29]) @ basis.conj().T
    h_base = rng.standard_normal((4, 4)) + 1.0j * rng.standard_normal((4, 4))
    h_part = 0.1 * (h_base + h_base.conj().T) / 2.0
    h_part *= 10.0
    options = LCHS(
        lchs_kernel=ProviderConfig(implementation="near_optimal_eq7", parameters={"beta": 0.8}),
        approx_tol=0.2,
        k_quadrature=ProviderConfig(
            implementation="composite_gauss", parameters={"truncation_multiplier": 1.0}
        ),
        ham_evo="trotter_error_budgeted",
    )
    quadrature, *parts = lchs_dense_quadrature(l_part + 1.0j * h_part, 2.0, options)
    data = generate_lchs_product_formula_select_plan(
        quadrature=quadrature,
        parts=tuple(parts),
        final_time=2.0,
        method=options,
    )
    plan = data.plan
    assert len(set(plan.branch_step_counts)) > 1
    schedule_size = len(plan.occurrence_schedule)
    repetition = 0
    for block, multiplicity in enumerate(plan.occurrence_block_repetitions):
        tables = plan.occurrence_angle_tables.array[
            block * schedule_size : (block + 1) * schedule_size
        ]
        for branch, steps in enumerate(plan.branch_step_counts):
            if repetition >= steps:
                assert all(table[branch] == 0.0 for table in tables)
            else:
                assert repetition + multiplicity <= steps
        repetition += multiplicity
    assert repetition == max(plan.branch_step_counts)


def test_generated_angle_tables_match_independent_suzuki_products() -> None:
    """Compare each address block with an independently ordered Suzuki product including its
    coefficient phase.

    The second case adds 2**40*I to H. On its dyadic grid, with the shifted
    L = [[.25, .25], [.25, .25]], the identity phase -T*(2**40 + k/4) is an
    exact binary64 number, which NumPy's exp reduces against pi itself. The
    complex near_optimal_eq7 coefficient phases survive only when they are
    joined to the reduced identity phase: added to the unreduced angle they
    round at its spacing of about 1e-4, and reducing that angle with the
    rounded 2*pi is off by about 3e-5.

    Its node cutoff is 1e-12*2**40, about 1.1 (combine_aligned), so the term
    k*X/4 of L is removed at every node of this grid. The reference omits that
    term, and Duhamel's T*|k|/4 bounds the distance from the product that keeps it.
    """
    cases = (
        (np.array([[0.4, 0.05], [0.05, 0.5]], dtype=complex), 0.8, LCHS(
            **{("approx_tol" if key=="epsilon" else key):value
               for key,value in lchs_quadrature_options().items()},
            ham_evo=Trotter(steps=2)), 0.0),
        (np.array([[0.5, 0.25], [0.25, 0.5]])+1j*2.0**40*np.eye(2), 0.75, LCHS(
            lchs_kernel=ProviderConfig(implementation="near_optimal_eq7"),
            k_quadrature=ProviderConfig(implementation="signed_binary_uniform",
                                        parameters={"num_qubits": 2, "lsb_position": -2}),
            ham_evo=Trotter(steps=2)), 0.25),
    )
    for matrix, final_time, options, removed_x in cases:
        quadrature, l_part, h_part = lchs_dense_quadrature(matrix, final_time, options)
        data = generate_lchs_product_formula_select_plan(
            quadrature=quadrature,
            parts=(l_part, h_part),
            final_time=final_time,
            method=options,
        )
        realized = np.asarray(
            Operator(
                build_multiplexed_product_formula_select(
                    data.plan,
                    num_system_qubits=1,
                )
            ).data
        )
        address_qubits = data.plan.padded_node_count.bit_length() - 1
        for branch, (k_value, coefficient) in enumerate(
            zip(quadrature.k_nodes, data.coefficients, strict=True)
        ):
            indices = [branch, branch + (1 << address_qubits)]
            block = realized[np.ix_(indices, indices)]
            references = [
                sorted_pauli_suzuki_2_reference(
                    part,
                    h_part,
                    k_value=float(k_value),
                    final_time=final_time,
                    reps=options.ham_evo.steps,
                )
                for part in (l_part - removed_x * pauli_matrix("X"), l_part)
            ]
            expected, kept_all = (np.exp(1.0j * np.angle(coefficient)) * reference for reference in references)
            assert np.max(np.abs(block - expected)) <= 1.0e-11
            assert np.linalg.norm(block - kept_all, 2) <= final_time * abs(k_value) * removed_x + 2.0e-11


def test_budgeted_first_order_steps_follow_independent_prop9_bound() -> None:
    """Budgeted Lie-1 LCHS takes each node's smallest r with W*T**2/r <= 0.1*tolerance.

    CSTWZ (Phys. Rev. X 11, 011020 (2021), doi:10.1103/PhysRevX.11.011020)
    Prop. 9, Eq. (120), bounds one Lie
    step by (t**2/2)*sum_g1 ||sum_{g2>g1} [H_g2, H_g1]||. The selector bounds
    each tail norm by the triangle inequality, with ||[c P, c' Q]|| = 2|c c'|
    for anticommuting Pauli strings, so the error of r steps of total time T
    is bounded by W*T**2/r, with W the sum of |c c'| over anticommuting pairs
    (the r-step rule of CSTWZ doi:10.1103/PhysRevX.11.011020, Sec. V B). W is
    recomputed here
    from trace-projected coefficients and matrix anticommutators, without the
    library's Pauli decomposition or symplectic masks.
    """
    from fractions import Fraction
    from itertools import combinations, product
    from math import ceil

    from _lchs_suzuki_reference import sorted_pauli_lie_1_reference
    from nwqlib import LinearDynamics, plan, solve

    # Dyadic Pauli coefficients and the integer k nodes (0, 1, -2, -1) of
    # signed_binary_uniform with lsb_position=0 make every trace projection
    # exact, so no pruning charge enters and each step count is an exact
    # ceiling.
    l_part = pauli_matrix("II") + 0.25 * pauli_matrix("ZZ") + 0.125 * pauli_matrix("XI")
    h_part = 0.5 * pauli_matrix("YX") + 0.25 * pauli_matrix("IZ") - 0.375 * pauli_matrix("ZI")
    tolerance, time = 0.1, 0.5
    initial = np.array([1.0, 0.5j, -0.25, 0.5])
    problem = LinearDynamics(A=l_part + 1.0j * h_part, initial_state=initial, time=time)
    method = LCHS(
        ham_evo=TrotterErrorBudgeted(order=1),
        approx_tol=tolerance,
        k_quadrature=ProviderConfig(
            implementation="signed_binary_uniform",
            parameters={"num_qubits": 2, "lsb_position": 0},
        ),
    )
    chosen = plan(problem, method=method, execution="quantum")
    data = chosen._native["native_data"]
    select, summary = data.select_data.plan, data.select_data.quadrature
    assert chosen.reconstruction.psd_shift == 0.0
    assert tuple(data.quadrature.k_nodes) == (0.0, 1.0, -2.0, -1.0)
    assert select.formula_order == summary["trotter_formula_order"] == 1
    # The per-node allowance is LCHS_TROTTER_EPSILON_FRACTION = 0.1 times the tolerance.
    budget = Fraction(0.1 * tolerance)
    labels = ["".join(letters) for letters in product("IXYZ", repeat=2)][1:]
    expected_steps = []
    for k_value, record in zip(
        data.quadrature.k_nodes, summary["trotter_node_records"], strict=True
    ):
        generator = h_part + k_value * l_part
        terms = [
            (pauli_matrix(label), np.trace(pauli_matrix(label) @ generator).real / 4)
            for label in labels
        ]
        terms = [(matrix, value) for matrix, value in terms if value != 0.0]
        weight = sum(
            (
                Fraction(abs(left)) * Fraction(abs(right))
                for (p, left), (q, right) in combinations(terms, 2)
                if np.array_equal(p @ q, -(q @ p))
            ),
            Fraction(0),
        )
        steps = max(1, ceil(weight * Fraction(time) ** 2 / budget))
        expected_steps.append(steps)
        structural = float(weight * Fraction(time) ** 2 / steps)
        assert record["pruned_l1_mass"] == 0.0 and record["step_count"] == steps
        assert record["pf_bound_value"] == pytest.approx(structural, rel=4 * np.finfo(float).eps)
        assert structural <= 0.1 * tolerance
        # Eq. (120) with dense tail sums in the applied (sorted-label) order
        # is at most the structural value, and the actual Lie product obeys
        # it. 1e-12 absorbs binary64 evaluation of both sides.
        tail_norms = 0.0
        for index, (p, value) in enumerate(terms):
            tail = sum((c * m for m, c in terms[index + 1 :]), np.zeros((4, 4), complex))
            tail_norms += np.linalg.norm(tail @ (value * p) - (value * p) @ tail, 2)
        dense = tail_norms * time**2 / (2 * steps)
        lie = sorted_pauli_lie_1_reference(
            l_part, h_part, k_value=k_value, final_time=time, reps=steps
        )
        exact = scipy.linalg.expm(-1.0j * time * generator)
        assert np.linalg.norm(lie - exact, 2) <= dense + 1.0e-12
        assert dense <= structural + 1.0e-12
    assert select.branch_step_counts == tuple(expected_steps)
    assert len(set(expected_steps)) > 1

    # The multiplexed SELECT applies each branch's own Lie-1 step count.
    address_qubits = select.padded_node_count.bit_length() - 1
    realized = np.asarray(
        Operator(build_multiplexed_product_formula_select(select, num_system_qubits=2)).data
    )
    expected_solution = np.zeros(4, dtype=complex)
    for branch, (k_value, coefficient) in enumerate(
        zip(data.quadrature.k_nodes, data.select_data.coefficients, strict=True)
    ):
        lie = sorted_pauli_lie_1_reference(
            l_part, h_part, k_value=k_value, final_time=time, reps=expected_steps[branch]
        )
        indices = [branch + (basis << address_qubits) for basis in range(4)]
        np.testing.assert_allclose(
            realized[np.ix_(indices, indices)],
            np.exp(1.0j * np.angle(coefficient)) * lie,
            atol=1.0e-11,
            rtol=0.0,
        )
        expected_solution += coefficient * (lie @ initial)

    # Classical execution selects the same steps and applies the same products.
    host = plan(problem, method=method, execution="classical")
    host_steps = tuple(
        node["record"].step_count for node in host._native["native_data"].host_actions["applications"][0]["positions"]
    )
    assert host_steps == tuple(expected_steps)
    np.testing.assert_allclose(solve(host).solution, expected_solution, atol=1.0e-12, rtol=0.0)


def test_dense_select_slot_cap_refuses_at_planning_before_native_construction(monkeypatch) -> None:
    """More padded SELECT slots than DenseExact.max_select_slots is refused, not raised or built."""
    from nwqlib import LinearDynamics, plan
    from nwqlib.blocks import lowering

    def forbidden(*args, **kwargs):
        pytest.fail("slot-cap planning lowered a native circuit")

    monkeypatch.setattr(lowering, "_lower_qiskit", forbidden)
    options = {("approx_tol" if key == "epsilon" else key): value
               for key, value in lchs_quadrature_options().items()}
    # A fixed two-bit k grid isolates slot-cap admission from quadrature search.
    options["k_quadrature"] = ProviderConfig(implementation="signed_binary_uniform",
        parameters={"num_qubits": 2, "lsb_position": 0})
    # Four declared grid nodes require exactly four SELECT slots.
    problem = LinearDynamics(A=[[0.4, 0.15], [0.05, 0.25]], initial_state=[1.0, 0.0], time=0.1)
    with pytest.raises(ValueError, match=r"4 branches, 4 padded SELECT slots .*DenseExact.max_select_slots=3"):
        plan(problem, method=LCHS(**options, ham_evo=DenseExact(max_select_slots=3)))
    assert plan(problem, method=LCHS(**options, ham_evo=DenseExact(max_select_slots=4))).execution == "quantum"


def _gauss_calls(monkeypatch):
    """Record each construction of the composite Gauss rule at its owner."""
    from nwqlib.algorithms.lchs import providers
    calls, original = [], providers.composite_gauss_grid

    def counted(**kwargs):
        calls.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(providers, "composite_gauss_grid", counted)
    return calls


_SLOT_PROBLEM = dict(A=[[0.4, 0.15], [0.05, 0.25]], initial_state=[1.0, 0.0], time=0.1)
_DENSE = dict(ham_evo="dense_exact")


def _padded(count):
    return 2**int(np.ceil(np.log2(count)))


def test_composite_gauss_slot_cap_refuses_before_the_rule_is_built(monkeypatch) -> None:
    """A rule with M nodes needs at least the power of two P >= M slots, so a limit below P refuses without building it.

    M and P come from an admitted Plan. M <= limit < P is the padded case, where the node count alone fits. Equality is
    legal and selects the same rule. The final check compares the same P (`parameters.select_parameters`).
    """
    from nwqlib import LinearDynamics, plan
    calls = _gauss_calls(monkeypatch)
    problem = LinearDynamics(**_SLOT_PROBLEM)
    full = plan(problem, method=LCHS(**_DENSE))
    nodes, slots = full.reconstruction.physical_branches, full.reconstruction.padded_branches
    assert slots == _padded(nodes) and nodes < slots and len(calls) == 1
    calls.clear()
    for limit in (slots-1, nodes, 1):
        with pytest.raises(ValueError, match=rf"DenseExact.max_select_slots={limit}\.") as refusal:
            plan(problem, method=LCHS(ham_evo=DenseExact(max_select_slots=limit)))
        assert calls == []
        assert f"at least {nodes} branches and {slots} padded SELECT slots" in str(refusal.value)
    # Following the refusal's remedy, a limit of P, leads past it.
    equal = plan(problem, method=LCHS(ham_evo=DenseExact(max_select_slots=slots)))
    assert len(calls) == 1 and equal.reconstruction.content_id == full.reconstruction.content_id


@pytest.mark.parametrize(("execution", "options"), [
    ("classical", dict(ham_evo=DenseExact(max_select_slots=1))),
])
def test_slot_cap_leaves_routes_without_a_dense_select_register(monkeypatch, execution, options) -> None:
    """Classical evaluation synthesizes no controlled dense exponential per slot, so the limit does not apply."""
    from nwqlib import LinearDynamics, plan
    calls = _gauss_calls(monkeypatch)
    chosen = plan(LinearDynamics(**_SLOT_PROBLEM), method=LCHS(**options), execution=execution)
    assert len(calls) == 1 and chosen.reconstruction.physical_branches > 1


def test_coefficient_table_request_has_no_slot_limit(monkeypatch) -> None:
    """The same long-time problem is refused as a dense SELECT and returned as a coefficient table beyond the default limit.

    `LCHS()` reaches the early refusal through its default backend `"auto"`, which resolves to dense_exact for a dense A.
    """
    from nwqlib import LinearDynamics, plan
    from nwqlib.algorithms.lchs import resolve_lchs_coefficient_plan
    calls = _gauss_calls(monkeypatch)
    problem = LinearDynamics(**{**_SLOT_PROBLEM, "time": 1000.0})
    with pytest.raises(ValueError, match="DenseExact.max_select_slots=4096"):
        plan(problem, method=LCHS())
    assert calls == []
    assert len(resolve_lchs_coefficient_plan(problem).coefficients) > 4096 and len(calls) == 1


def test_source_layouts_keep_the_exact_final_slot_check(monkeypatch) -> None:
    """The early bound is one application's M slots, because a source layout can hold fewer applications than planned.

    Two applications hold 2*M slots, so a limit between P(M) and the final count builds the rule and is refused by the
    final check with its exact counts. A source-only layout holds M slots, and so does a layout in which omission removes
    the source application (Initial 2**220, source 2**-1000 at T = 2**-990, as in
    `test_selected_grid_applies_the_source_slots_that_planning_kept`). In both, the limit P(M) stays legal, so a bound
    multiplied by the provisional application count would refuse a Plan that runs.
    """
    from math import ldexp
    from nwqlib import LinearDynamics, plan
    calls = _gauss_calls(monkeypatch)
    both = LinearDynamics(**_SLOT_PROBLEM, source=[0.2, -0.1])
    full = plan(both, method=LCHS(**_DENSE, duhamel_nodes=1))
    nodes, branches, slots = len(full._native["native_data"].quadrature.k_nodes), full.reconstruction.physical_branches, full.reconstruction.padded_branches
    assert branches == 2*nodes and slots == _padded(branches) > _padded(nodes)
    calls.clear()
    with pytest.raises(ValueError, match=rf"{branches} branches, {slots} padded SELECT slots and \d+ total qubits; "
                                         rf"DenseExact.max_select_slots={slots-1}\."):
        plan(both, method=LCHS(ham_evo=DenseExact(max_select_slots=slots-1), duhamel_nodes=1))
    assert len(calls) == 1
    calls.clear()
    with pytest.raises(ValueError, match="DenseExact.max_select_slots") as refusal:
        plan(both, method=LCHS(ham_evo=DenseExact(max_select_slots=_padded(nodes)-1), duhamel_nodes=1))
    assert calls == []
    assert f"at least {nodes} branches" in str(refusal.value)
    source_only = LinearDynamics(**{**_SLOT_PROBLEM, "initial_state": [0.0, 0.0]}, source=[0.2, -0.1])
    alone = plan(source_only, method=LCHS(ham_evo=DenseExact(max_select_slots=_padded(nodes)), duhamel_nodes=1))
    assert alone.reconstruction.physical_branches == nodes
    dropped = dict(A=np.diag([.25, .5]), initial_state=[ldexp(1., 220), 0.], source=[0., ldexp(1., -1000)], time=ldexp(1., -990))
    options = dict(**_DENSE, duhamel_nodes=1, source_drop=1e-200)
    kept = plan(LinearDynamics(**dropped), method=LCHS(**options))
    layout = kept._native["native_data"].source_layout
    size = len(kept._native["native_data"].quadrature.k_nodes)
    assert len(layout.applications) == 1 and layout.dropped_bound.mantissa > 0 and len(layout.phases) == size
    assert _padded(2*size) > _padded(size)
    limited = plan(LinearDynamics(**dropped), method=LCHS(**(options | dict(ham_evo=DenseExact(max_select_slots=_padded(size))))))
    assert limited.reconstruction.padded_branches == _padded(size)
    calls.clear()
    with pytest.raises(ValueError, match="DenseExact.max_select_slots"):
        plan(LinearDynamics(**dropped), method=LCHS(**(options | dict(ham_evo=DenseExact(max_select_slots=_padded(size)-1)))))
    assert calls == []


# Homogeneous: 8 branches, P = 8 and a = 3 at D = 2, so the intake of
# prepare_lcu_gate_data is 16*P*(a+1) = 512 work units. The construction work
# of the dense branches is larger, 49032 units for their exponentials, their
# array operations and Qiskit's control of each branch's U gate by the three
# address bits (parameters.construction_work). With a source and one Duhamel
# node: 16 branches, P = 16 and a = 4, so 1280 and 125448.
_DENSE_INTAKE_CASES = ((None, 500, 512), ([0.2, -0.1], 1000, 1280))


def _dense_intake_plan(source, limit):
    from nwqlib import LinearDynamics, plan
    grid = ProviderConfig(implementation="signed_binary_uniform", parameters={"num_qubits": 3, "lsb_position": -1})
    problem = LinearDynamics(A=[[0.4, 0.15], [0.05, 0.25]], initial_state=[1.0, 0.0], time=0.1, source=source)
    return problem, plan(problem, method=LCHS(ham_evo="dense_exact", k_quadrature=grid,
                                              duhamel_nodes=1, max_select_work=limit))


@pytest.mark.parametrize(("source", "below", "intake"), _DENSE_INTAKE_CASES)
def test_planning_refuses_a_branch_select_that_the_lcu_intake_refuses(source, below, intake) -> None:
    """Planning applies the LCU intake that native construction applies to the branch-controlled SELECT.

    A Plan whose limit lies below the intake law must be refused at planning
    by the intake, not only at construction. At the intake law the intake
    admits the Plan, and the larger work of the dense branch exponentials
    refuses it. With the default limit the Plan is admitted and its SELECT
    is built.
    """
    from types import SimpleNamespace
    from nwqlib.algorithms.lchs.native import construct_select

    with pytest.raises(ValueError, match="LCU coefficient intake exceeds max_work"):
        _dense_intake_plan(source, below)
    with pytest.raises(ValueError, match=r"native construction needs \d+ work units of max_select_work, \d+ to build it"):
        _dense_intake_plan(source, intake)
    problem, selected = _dense_intake_plan(source, 100_000_000)
    construct_select(SimpleNamespace(_payload=(selected._native["native_data"], problem.elapsed_time)), (), None)


def test_select_helper_records_and_refuses_its_own_work_limit() -> None:
    """The direct helper records the same work with or without its limit and states that limit when it refuses.

    The one-qubit plan counts 266 units for the Pauli decomposition and
    5416 for the angle tables, 5682 in total. Its Method sets no limit, so
    the refusal one unit short names the helper's own value.
    """
    method = LCHS(ham_evo="trotter", approx_tol=0.2)
    quadrature, *parts = lchs_dense_quadrature(np.array([[0.5, 0.125j], [0.125j, 1.0]]), 0.1, method)
    args = dict(quadrature=quadrature, parts=tuple(parts), final_time=0.1, method=method)
    records = []
    for limit in ({}, {"max_select_work": None}, {"max_select_work": 5682}):
        records.append({})
        generate_lchs_product_formula_select_plan(**args, **limit, work_ledger=records[-1])
    assert records == [{"work": 5682}] * 3
    with pytest.raises(ValueError, match=r"angle-table selection needs 5416 units of max_select_work, above the "
                                         r"5415 left after 266 already charged; this stage needs max_select_work "
                                         r"to be at least 5682 \(now 5681\)"):
        generate_lchs_product_formula_select_plan(**args, max_select_work=5681)


def test_select_construction_checks_its_circuit_bytes_before_the_first_repetition(monkeypatch) -> None:
    """A Plan with ten million product-formula steps is planned, and its SELECT is refused before any repetition.

    One system qubit, four address rows and the explicit multiplexor give
    three occurrences per step. The size formula counts the instructions
    of the built multiplexed SELECT exactly for two and three steps, and
    bounds those of the structured SELECT of the same affine table. With
    10**7 steps the
    Plan is admitted under max_bytes=1,000,000, and lowering refuses the
    SELECT circuit at its byte check, before the first repeated rotation.
    """
    from nwqlib import LinearDynamics, NormSquared, plan
    from nwqlib.algorithms.lchs import select_synthesis
    from nwqlib.blocks.lowering import lower_qiskit

    grid = ProviderConfig(implementation="signed_binary_uniform", parameters={"num_qubits": 2, "lsb_position": -1})
    problem = LinearDynamics(A=np.array([[.4 + .2j, .1], [.1, .4 - .2j]]), initial_state=[1., 0.], time=.1)

    def selected(steps, implementation="multiplexor"):
        return plan(problem, method=LCHS(ham_evo=Trotter(steps=steps), k_quadrature=grid,
                                         lcu_select=implementation, max_bytes=1_000_000),
                    output=NormSquared(), execution="quantum", seed=13)

    for steps in (2, 3):
        select_plan = selected(steps)._native["native_data"].select_data.plan
        built = build_multiplexed_product_formula_select(select_plan, num_system_qubits=1)
        assert select_synthesis.product_formula_select_size(select_plan, implementation="multiplexor")[0] == len(
            built.data)
        select_plan = selected(steps, "structured")._native["native_data"].select_data.plan
        structured = select_synthesis.build_structured_product_formula_select(select_plan, num_system_qubits=1)
        assert select_synthesis.product_formula_select_size(select_plan, implementation="structured")[0] >= len(
            structured.data)

    def repeated(*args, **kwargs):
        pytest.fail("a SELECT repetition was appended")
    monkeypatch.setattr(select_synthesis, "_append_multiplexed_pauli_rotation", repeated)
    huge = selected(10_000_000)
    assert sum(huge._native["native_data"].select_data.plan.occurrence_block_repetitions) == 10_000_000
    _, construction = huge.resolve(huge.experiments[0].name)._selected_construction(huge)
    chosen = {selection.content_id for selection in construction.selections}
    with pytest.raises(ValueError, match="product-formula SELECT circuit needs about"):
        lower_qiskit(construction, blocks=tuple(block for block in huge.blocks if block.record.content_id in chosen))


def test_branch_controlled_select_checks_its_bytes_before_qiskit_expands_a_branch(monkeypatch) -> None:
    """A ten-million-step branch-controlled SELECT is refused before any branch is built or expanded.

    Qiskit's control unrolls each whole branch, so the controlled
    definitions of a built two-qubit SELECT with four address rows hold
    exactly the counted instructions for two and three steps of both
    orders. With 10**7 steps on one system qubit the Plan is admitted under
    max_bytes=1,000,000, and lowering refuses the SELECT at its byte check
    before any branch circuit is built or any Pauli evolution is expanded.
    """
    from types import SimpleNamespace

    from qiskit.circuit.library import PauliEvolutionGate

    from nwqlib import LinearDynamics, NormSquared, plan
    from nwqlib.algorithms.lchs import select_synthesis
    from nwqlib.algorithms.lchs.native import construct_select
    from nwqlib.blocks.lowering import lower_qiskit

    grid = ProviderConfig(implementation="signed_binary_uniform", parameters={"num_qubits": 2, "lsb_position": -1})
    m = np.random.default_rng(3).normal(size=(4, 4)) + 1j * np.random.default_rng(4).normal(size=(4, 4))
    two = LinearDynamics(A=m @ m.conj().T / 8 + .3j * (m + m.conj().T) / 2, initial_state=[1., 0., 0., 0.], time=.1)
    one = LinearDynamics(A=np.array([[.4 + .2j, .1], [.1, .4 - .2j]]), initial_state=[1., 0.], time=.1)

    def selected(problem, steps, order=2, **limits):
        return plan(problem, method=LCHS(ham_evo=Trotter(steps=steps, order=order),
                                         k_quadrature=grid, lcu_select="branch_controlled", **limits),
                    output=NormSquared(), execution="quantum", seed=13)

    for order in (1, 2):
        for steps in (2, 3):
            data = selected(two, steps, order)._native["native_data"]
            built = construct_select(SimpleNamespace(_payload=(data, two.elapsed_time)), (), None)
            emitted = sum(len(instruction.operation._definition.data) for instruction in built.data)
            assert select_synthesis.branch_controlled_select_size(data.select_data.plan, slots=4)[0] == emitted

    huge = selected(one, 10_000_000, max_bytes=1_000_000)
    assert max(huge._native["native_data"].select_data.plan.branch_step_counts) == 10_000_000

    def expanded(*args, **kwargs):
        pytest.fail("a branch was built or a Pauli evolution was expanded")
    monkeypatch.setattr(select_synthesis, "_build_product_formula_branch", expanded)
    monkeypatch.setattr(PauliEvolutionGate, "_define", expanded)
    _, construction = huge.resolve(huge.experiments[0].name)._selected_construction(huge)
    chosen = {selection.content_id for selection in construction.selections}
    with pytest.raises(ValueError, match="branch-controlled product-formula SELECT needs about"):
        lower_qiskit(construction, blocks=tuple(block for block in huge.blocks if block.record.content_id in chosen))


# One-qubit generator k*L + H with L = 0.5*I + 0.2*Z - 0.1*Y and H = 0.3*X:
# three mutually anticommuting labels X, Y, Z in lexical order, a nonzero
# node-dependent identity 0.5*k, and at the node k = 0 only X survives.
_THREE_TERM_L = 0.5 * pauli_matrix("I") + 0.2 * pauli_matrix("Z") - 0.1 * pauli_matrix("Y")
_THREE_TERM_H = 0.3 * pauli_matrix("X")


def _node_terms(k_value):
    terms = [("X", 0.3), ("Y", -0.1 * k_value), ("Z", 0.2 * k_value)]
    return [(label, value) for label, value in terms if value != 0.0]


@pytest.mark.parametrize(("order", "steps"), ((4, 2), (6, 2), (8, 1)))
def test_order_p_paths_apply_one_independent_suzuki_product(order, steps) -> None:
    """Every LCHS route applies the same signed order-p Suzuki product of a node, with its identity phase.

    The reference multiplies SciPy exponentials of the Pauli matrices with
    stage weights from the recursion of arXiv:1912.08854v3, Eq. (14), formed
    in 50-digit arithmetic (``_lchs_suzuki_reference.suzuki_stage_weights``),
    neither from Qiskit nor from the library's schedule. The node k = 0
    keeps only X, so its union-word Y and Z rotations are zero, and the
    identity phase exp(-i*T*0.5*k) differs between nodes. The comparisons
    are of unitaries with entries of order one formed from at most
    (2*3 - 1)*125 rotations, so 1e-11 leaves room for binary64 rounding.
    """
    from qiskit.quantum_info import SparsePauliOp
    from _lchs_suzuki_reference import ordered_suzuki_reference
    from nwqlib import LinearDynamics, plan, solve
    from nwqlib.algorithms.lchs.sampled_native import pair_select_plan
    from nwqlib.algorithms.lchs.select_synthesis import _build_product_formula_branch
    from nwqlib.subroutines.trotterization import build_trotter_evolution_circuit, select_trotter_step_count

    time, initial = 0.9, np.array([1.0, 0.0])
    problem = LinearDynamics(A=_THREE_TERM_L + 1.0j * _THREE_TERM_H, initial_state=initial, time=time)
    grid = ProviderConfig(implementation="signed_binary_uniform", parameters={"num_qubits": 2, "lsb_position": 0})
    method = LCHS(ham_evo=Trotter(steps=steps, order=order), approx_tol=0.1, k_quadrature=grid)
    chosen = plan(problem, method=method, execution="quantum")
    assert chosen.reconstruction.psd_shift == 0.0
    data = chosen._native["native_data"]
    select = data.select_data.plan
    assert select.formula_order == order and tuple(data.quadrature.k_nodes) == (0.0, 1.0, -2.0, -1.0)
    realized = np.asarray(Operator(build_multiplexed_product_formula_select(select, num_system_qubits=1)).data)
    expected_solution = np.zeros(2, dtype=complex)
    for branch, (k_value, coefficient) in enumerate(
            zip(data.quadrature.k_nodes, data.select_data.coefficients, strict=True)):
        reference = ordered_suzuki_reference(_node_terms(k_value), identity=0.5 * k_value, final_time=time,
                                             reps=steps, order=order)
        block = realized[np.ix_([branch, branch + 4], [branch, branch + 4])]
        np.testing.assert_allclose(block, np.exp(1.0j * np.angle(coefficient)) * reference, atol=1e-11, rtol=0)
        # The branch-controlled SELECT builds this branch and adds the identity phase.
        branch_circuit = _build_product_formula_branch(select, branch, num_system_qubits=1)
        np.testing.assert_allclose(np.exp(1.0j * select.identity_phases[branch]) * Operator(branch_circuit.decompose()).data,
                                   reference, atol=1e-11, rtol=0)
        expected_solution += coefficient * (reference @ initial)
    host = plan(problem, method=method, execution="classical")
    np.testing.assert_allclose(solve(host).solution, expected_solution, atol=1e-12, rtol=0)

    # Both branches of a sampled pair: (k, t) = (1, T) and (-2, T/2).
    pair = pair_select_plan({"I": 0.5, "Z": 0.2, "Y": -0.1}, {"X": 0.3}, times=(time, time / 2), nodes=(1.0, -2.0),
                            steps=steps, order=order, implementation="multiplexor")
    blocks = np.asarray(Operator(build_multiplexed_product_formula_select(pair, num_system_qubits=1)).data)
    for slot, (k_value, elapsed) in enumerate(((1.0, time), (-2.0, time / 2))):
        reference = ordered_suzuki_reference(_node_terms(k_value), identity=0.5 * k_value, final_time=elapsed,
                                             reps=steps, order=order)
        np.testing.assert_allclose(blocks[np.ix_([slot, slot + 2], [slot, slot + 2])], reference, atol=1e-11, rtol=0)

    # The standalone circuit applies the supplied term order. Its evolution
    # gate is decomposed first: the matrix of an undecomposed
    # PauliEvolutionGate is the exact exponential, not its synthesis.
    operator = SparsePauliOp.from_list([("Z", 0.25), ("X", 0.3), ("Y", -0.2)])
    selection = select_trotter_step_count(operator, time=time, error_budget=1e-3, order=order)
    reference = ordered_suzuki_reference([("Z", 0.25), ("X", 0.3), ("Y", -0.2)], final_time=time,
                                         reps=selection.step_count, order=order)
    standalone = build_trotter_evolution_circuit(operator, selection).decompose()
    np.testing.assert_allclose(Operator(standalone).data, reference, atol=1e-11, rtol=0)


@pytest.mark.parametrize("order", (4, 6))
def test_sampled_pair_word_error_falls_as_the_order_when_steps_double(order) -> None:
    """Halving the step divides the ideal error of the planned word by about 2**order, not the Strang 4.

    At fixed total time t the order-p error is C*t**(p+1)/r**p plus terms
    smaller by a factor of order t/r, so doubling r from 2 to 4 divides it
    by about 2**p. A word that ran a second-order step would give about 4.
    The interval (2**(p-1), 2**(p+1)) separates the two and allows for the
    next term. At t = 6 the order-6 error at r = 4 is about 1e-7, well
    above the binary64 rounding of the comparison.
    """
    from nwqlib.algorithms.lchs.sampled_native import pair_select_plan

    time, k_value = 6.0, -2.0
    generator = k_value * _THREE_TERM_L + _THREE_TERM_H
    exact = scipy.linalg.expm(-1.0j * time * generator)
    errors = []
    for steps in (2, 4):
        pair = pair_select_plan({"I": 0.5, "Z": 0.2, "Y": -0.1}, {"X": 0.3}, times=(time, time), nodes=(k_value, 0.0),
                                steps=steps, order=order, implementation="multiplexor")
        block = np.asarray(Operator(build_multiplexed_product_formula_select(pair, num_system_qubits=1)).data)
        errors.append(np.linalg.norm(block[np.ix_([0, 2], [0, 2])] - exact, 2))
    assert 2 ** (order - 1) < errors[0] / errors[1] < 2 ** (order + 1)


def _independent_suzuki_bounds(terms, order):
    """Return the norm and connected-tree coefficients of ordered terms, from Pauli matrices and 50-digit weights.

    V_p is the absolute stage duration of one term in a unit step, the sum of
    |weight| over its occurrences in ``suzuki_stage_weights``. The norm bound
    is (1 + V_p**(p+1))*lambda**(p+1)/(p+1)! and the connected-tree bound
    2**p*(p+1)**(p-1)*V_p**(p+1)*lambda*D**p/(p+1)!, with D the largest
    anticommuting-neighbor mass, found here from matrix anticommutators.
    """
    from math import factorial
    import mpmath
    from _lchs_suzuki_reference import suzuki_stage_weights

    mpmath.mp.dps = 50
    if sum(value != 0 for _, value in terms) <= 1:
        return 0.0, 0.0
    variation = sum(abs(mpmath.mpf(weight)) for index, weight in suzuki_stage_weights(len(terms), order) if index == 0)
    mass = sum(abs(value) for _, value in terms)
    neighbors = max(sum(abs(other) for second, other in terms
                        if np.array_equal(pauli_matrix(first) @ pauli_matrix(second),
                                          -pauli_matrix(second) @ pauli_matrix(first)))
                    for first, _ in terms)
    n = order + 1
    norm = (1 + variation**n) * mpmath.mpf(mass) ** n / factorial(n)
    tree = 2**order * n ** (order - 1) * variation**n * mass * mpmath.mpf(neighbors) ** order / factorial(n)
    return float(norm), float(tree)


@pytest.mark.parametrize("order", (4, 6))
def test_budgeted_order_p_selects_from_its_bounds_and_keeps_them_through_save_and_refinement(order, tmp_path) -> None:
    """Budgeted order-p LCHS takes each node's smallest certified bound, independently of capacity, and keeps it.

    Each node's step count is the smallest r with W*T**(p+1)/r**p at most
    0.1*approx_tol, for the smaller of the two coefficients that
    ``_independent_suzuki_bounds`` recomputes. The three labels of the
    one-qubit generator anticommute pairwise, so no two-block split exists.
    The production coefficients use an upward V_p, so they are at least the
    independent ones and within a relative 1e-12 of them. The same steps
    must result with an explicit memory limit, classical execution, and a
    saved and reloaded Plan, whose fixed-step refinement is unchanged.
    """
    from math import ceil
    from nwqlib import LinearDynamics, load_result, plan, solve
    from nwqlib._choice_archive import ArchiveFiles, load_plan, save_plan
    from nwqlib.algorithms.lchs import LCHSRefinement

    time, tolerance = 0.9, 0.1
    problem = LinearDynamics(A=_THREE_TERM_L + 1.0j * _THREE_TERM_H, initial_state=[1.0, 0.0], time=time)
    grid = ProviderConfig(implementation="signed_binary_uniform", parameters={"num_qubits": 2, "lsb_position": 0})
    method = LCHS(ham_evo=TrotterErrorBudgeted(order=order), approx_tol=tolerance, k_quadrature=grid)
    chosen = plan(problem, method=method, execution="quantum")
    data = chosen._native["native_data"]
    records = data.select_data.quadrature["trotter_node_records"]
    expected = []
    for k_value, record in zip(data.quadrature.k_nodes, records, strict=True):
        norm, tree = _independent_suzuki_bounds(_node_terms(k_value), order)
        coefficient, variant = min((norm, "suzuki_norm"), (tree, "connected_tree"))
        steps = max(1, ceil((coefficient * time ** (order + 1) / (0.1 * tolerance)) ** (1 / order)))
        expected.append(steps)
        assert record["step_count"] == steps
        if coefficient:
            assert record["bound_variant"] == variant
            assert record["bound_method"] == {"suzuki_norm": "taylor_remainder",
                                              "connected_tree": "connected_commutator_tree"}[variant]
            assert record["pf_bound_value"] == pytest.approx(coefficient * time ** (order + 1) / steps**order,
                                                             rel=1e-12, abs=0)
    assert data.select_data.plan.branch_step_counts == tuple(expected) and len(set(expected)) > 1
    limited = plan(problem, method=method.revise(max_bytes=10**10), execution="quantum")
    assert limited._native["native_data"].select_data.plan.branch_step_counts == tuple(expected)

    host = plan(problem, method=method, execution="classical")
    positions = host._native["native_data"].host_actions["applications"][0]["positions"]
    assert tuple(position["record"].step_count for position in positions) == tuple(expected)
    result = solve(host)
    _, refined = result.verify(checks=LCHSRefinement(components=("fixed_pf",)))
    with pytest.raises(ValueError, match="dense_validation checks the order-1 and order-2"):
        result.verify(checks=LCHSRefinement(components=("fixed_pf",), dense_validation=True))
    restored = load_result(result.save(tmp_path / "result"))
    _, again = restored.verify(checks=LCHSRefinement(components=("fixed_pf",)))
    assert again[0].fact.value.value == refined[0].fact.value.value > 0

    loaded = load_plan(save_plan(chosen, ArchiveFiles(tmp_path, 10**8)), ArchiveFiles(tmp_path, 10**8))
    saved_select = loaded._native["native_data"].select_data.plan
    original = data.select_data.plan
    assert saved_select.formula_order == order and saved_select.occurrence_schedule == original.occurrence_schedule
    assert np.array_equal(saved_select.occurrence_angle_tables.array, original.occurrence_angle_tables.array)
    assert saved_select.branch_step_counts == original.branch_step_counts


def test_order_eight_step_is_refused_before_its_word_is_expanded(monkeypatch) -> None:
    """A step whose word cannot fit is refused from its closed-form length, before any occurrence is formed.

    A generic four-qubit A has all 255 nonidentity labels, so one order-8
    step has (2*255 - 1)*5**3 = 63,625 occurrences. Their template is
    admitted at 128 bytes each and one angle-table block at 8*63,625*4
    bytes, about 10 MB, so a 4 MB limit refuses it while the earlier
    planning stages of this small A fit. The order-8 word is never
    expanded on refusal, and a sufficient limit plans the same input.
    """
    from nwqlib import LinearDynamics, plan
    from nwqlib._limits import ResourceLimitError
    from nwqlib.subroutines.trotterization import _schedule

    rng = np.random.default_rng(5)
    base = rng.standard_normal((16, 16)) + 1.0j * rng.standard_normal((16, 16))
    l_part = base @ base.conj().T / 16 + 0.1 * np.eye(16)
    h_part = (base + base.conj().T) / 8
    problem = LinearDynamics(A=l_part + 1.0j * h_part, initial_state=np.eye(16)[0], time=0.1)
    grid = ProviderConfig(implementation="signed_binary_uniform", parameters={"num_qubits": 2, "lsb_position": -2})
    calls = []
    expand = _schedule.occurrence_weights
    monkeypatch.setattr(_schedule, "occurrence_weights", lambda *args: calls.append(args) or expand(*args))
    method = LCHS(ham_evo=Trotter(steps=1, order=8), k_quadrature=grid, max_bytes=4_000_000)
    with pytest.raises(ResourceLimitError, match=r"occurrence word \(63625 occurrences per step\)"):
        plan(problem, method=method, execution="quantum")
    assert calls == []
    chosen = plan(problem, method=method.revise(max_bytes=None), execution="quantum")
    assert calls == [(255, 8)]
    assert len(chosen._native["native_data"].select_data.plan.occurrence_schedule) == 63_625


def test_sampled_plain_word_work_is_admitted_before_the_word_is_formed(monkeypatch) -> None:
    """A sampled pair word whose planning and construction exceed max_select_work is refused before it exists.

    For H = X + Z, time 1, order 8, one step and one row, the word has (2*2 - 1)*5**3 = 375 occurrences. The
    multiplexor plan forms it once (375 units), one row's tables and law (3*375 + 1 row) and the word's
    positions and row counts from the same word (375 + 1), and building the row appends 375 occurrences of at
    most 6q + 2 = 8 units plus 2q + 2*copies + 4 = 8, so 14 census units give 14 + 1877 + 3008 = 4899. The
    limit 4899 plans with the word formed once and records select_work 1891; 4898 is refused with no
    occurrence formed.
    """
    from nwqlib import LinearDynamics, QuadraticForm, plan
    from nwqlib._limits import ResourceLimitError
    from nwqlib.algorithms.lchs import SampledPairs
    from nwqlib.operators import ingest_pauli
    from nwqlib.subroutines.trotterization import _schedule

    problem = LinearDynamics(A=ingest_pauli((("X", 1j), ("Z", 1j)), num_qubits=1), initial_state=[1.0, 0.0], time=1.0)
    output = QuadraticForm(observable=ingest_pauli((("Z", 1.0),), num_qubits=1))
    calls = []
    expand = _schedule.occurrence_weights
    monkeypatch.setattr(_schedule, "occurrence_weights", lambda *args: calls.append(args) or expand(*args))

    def method(limit):
        return LCHS(ham_evo=Trotter(order=8, steps=1), estimator=SampledPairs(repeats=1, step_buckets=1),
                    max_select_work=limit)

    with pytest.raises(ResourceLimitError, match="needs 4899 work units"):
        plan(problem, method=method(4898), output=output, shots=1, seed=2)
    assert calls == []
    chosen = plan(problem, method=method(4899), output=output, shots=1, seed=2)
    assert len(calls) == 1
    assert chosen.reconstruction.select_work == 1891
    block = next(item for item in chosen.construction.selections if item.signature.name == "lchs_pair")
    assert block.construction_work == 3008


@pytest.mark.parametrize("order", (1, 2, 4))
def test_fixed_step_record_names_the_formula_of_its_order(order) -> None:
    """The coherent fixed-step summary names the product formula that the SELECT applies, at every order."""
    from nwqlib import LinearDynamics, plan

    problem = LinearDynamics(A=_THREE_TERM_L + 1.0j * _THREE_TERM_H, initial_state=[1.0, 0.0], time=0.9)
    grid = ProviderConfig(implementation="signed_binary_uniform", parameters={"num_qubits": 2, "lsb_position": 0})
    chosen = plan(problem, method=LCHS(ham_evo=Trotter(steps=1, order=order), k_quadrature=grid), execution="quantum")
    data = chosen._native["native_data"].select_data
    assert data.plan.formula_order == order
    assert data.quadrature["trotter_formula"] == ("lie_1_sorted_pauli_product" if order == 1
                                                  else f"suzuki_{order}_sorted_pauli_product")
