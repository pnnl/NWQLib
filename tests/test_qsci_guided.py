"""Hamiltonian-guided exchange probabilities, shot accounting and measured-orbital provenance."""

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from nwqlib import ActiveSpaceProblem, load_result, plan as select, solve
from nwqlib.algorithms import QSCI
from nwqlib.algorithms.qsci.quartets import circuit_of
from nwqlib.operators import ingest_fermion


def test_conditional_single_exchanges_from_a_double_excitation():
    # A pair hop excites spatial orbital 0 to 2. Only in that determinant can
    # the spectator in orbital 2 enable hops from 1 to 3 or 4 of either spin.
    rows = [(-0.4, ((2, 1), (7, 1), (5, 0), (0, 0))),
            (-0.4, ((0, 1), (5, 1), (7, 0), (2, 0)))]
    for spin, spectator, scale in ((0, 7, 2), (5, 2, 1)):
        for target, v in ((3, 0.3), (4, 0.1)):
            for a, i in ((spin + target, spin + 1), (spin + 1, spin + target)):
                rows.append((v * scale, ((a, 1), (spectator, 1), (spectator, 0), (i, 0))))
    p = ActiveSpaceProblem(H=ingest_fermion(rows, num_modes=10), alpha_modes=tuple(range(5)),
                           beta_modes=tuple(range(5, 10)), n_alpha=2, n_beta=2,
                           spin_orbitals="restricted", orbital_basis="input", unit="Ha")
    reference = (0, 1, 5, 6)
    method = QSCI(reference=reference, optimize_orbitals=False)
    plan = select(p, method=method, shots=7)
    assert plan.problem is p and plan.method is method
    bare, window, first, second = (prep.operations for prep in plan.reconstruction.guided_preparations)
    assert sum(plan._point_shots(e) for e in plan.experiments) == 7
    assert min(plan._point_shots(e) for e in plan.experiments) >= 1
    assert window[:len(bare)] == first[:len(bare)] == second[:len(bare)] == bare
    assert all(row[0] == "xx_plus_yy" and row[2] == pytest.approx(np.pi / 3) for row in window[len(bare):])
    assert len(window) > len(bare)
    # The two weights in each matching are in ratio 4:1 from the squared
    # couplings. Normalizing the odds to sum to one gives p = 4/9 and 1/6.
    for ops, target in ((first, 3), (second, 4)):
        exchanges = ops[len(bare):]
        assert [(gate, bits) for gate, bits, _ in exchanges] == [
            ("xx_plus_yy", (1, target)), ("xx_plus_yy", (6, target + 5))]
        state = Statevector.from_instruction(circuit_of(ops, 10)).probabilities()
        labels = np.arange(len(state))
        for dest, prob in ((target, 4 / 9), (target + 5, 1 / 6)):
            assert state[(labels & (1 << dest)) != 0].sum() == pytest.approx(prob, abs=1e-13)
        for bitstring in np.flatnonzero(state > 1e-14):
            assert (int(bitstring) & 31).bit_count() == (int(bitstring) >> 5).bit_count() == 2

    with pytest.raises(ValueError, match="same occupied"):
        select(p, method=QSCI(reference=(0, 1, 5, 7), optimize_orbitals=False), shots=4)


def test_guided_exchange_combines_signed_spectators_and_both_gap_signs():
    rows = []

    def hopping(coupling, term):
        adjoint = tuple((mode, 1 - action) for mode, action in reversed(term))
        rows.extend([(coupling, term), (coupling, adjoint)])

    for spin in (0, 6):
        for orbital, energy in ((3, -0.75), (4, 0.75)):
            k = spin + orbital
            rows.append((energy, ((k, 1), (k, 0))))
        hopping(1., ((spin + 5, 1), (spin + 2, 0)))
    for source, target in ((0, 3), (1, 4)):
        hopping(1., ((target, 1), (6 + target, 1), (6 + source, 0), (source, 0)))
    # In the first term q=s, in the second p=r. One anticommutation gives
    # +1 hopping in each case, conditional on its spectator being occupied.
    hopping(-1., ((5, 1), (3, 1), (2, 0), (3, 0)))
    hopping(-1., ((10, 1), (11, 1), (10, 0), (8, 0)))
    problem = ActiveSpaceProblem(H=ingest_fermion(rows, num_modes=12), alpha_modes=tuple(range(6)),
                                 beta_modes=tuple(range(6, 12)), n_alpha=3, n_beta=3,
                                 spin_orbitals="restricted", orbital_basis="model orbitals", unit="Ha")
    plan = select(problem, method=QSCI(reference=(0, 1, 2, 6, 7, 8), optimize_orbitals=False), shots=4)

    # The two reference/double Hamiltonians [[0,1],[1,±1.5]] give lower-state
    # double populations 4/5 and 1/5. Their (alpha,beta) hoppings are (2,1)
    # and (1,2), giving weights 17/5 and 8/5. With total weight 5 the two
    # transfer probabilities w/(5+w) are 17/42 and 8/33.
    first_matching = plan.reconstruction.guided_preparations[2].operations
    probabilities = {wires: np.sin(angle / 2)**2 for gate, wires, angle in first_matching if gate == "xx_plus_yy"}
    assert probabilities == pytest.approx({(2, 5): 17 / 42, (8, 11): 8 / 33}, rel=0, abs=1e-14)


def test_ground_energy_and_measured_basis_survive_save_load(tmp_path):
    # Each spin has one electron in the same two-level one-body Hamiltonian.
    # Relaxing the occupied orbital gives the lower eigenstate for both spins.
    h = np.array([[-1.0, 0.3], [0.3, 0.5]])
    rows = [(h[i, j], ((s+i, 1), (s+j, 0))) for s in (0, 2) for i, j in np.ndindex(h.shape)]
    p = ActiveSpaceProblem(H=ingest_fermion(rows, num_modes=4), alpha_modes=(0, 1), beta_modes=(2, 3),
                           n_alpha=1, n_beta=1, spin_orbitals="restricted", orbital_basis="input", unit="Ha")
    method = QSCI(reference=(0, 2))
    live = solve(p, method=method, shots=7, seed=4, progress=False)
    assert live.plan.problem is p and live.plan.method is method
    result = load_result(live.save(tmp_path / "guided"))
    rec = result.plan.reconstruction
    measured = rec.measurement_problem
    assert result.plan.problem.content_id == p.content_id and result.plan.method == method
    np.testing.assert_array_equal(result.plan.problem.H.fermion_terms().coefficients, p.H.fermion_terms().coefficients)
    assert result.acquisition.orbital_basis == measured.orbital_basis != p.orbital_basis
    assert rec.guided_preparations == live.plan.reconstruction.guided_preparations
    u = np.asarray(rec.spatial_rotation)
    exact = np.linalg.eigvalsh(h)[0]
    assert u[:, 0] @ h @ u[:, 0] == pytest.approx(exact, abs=1e-12, rel=0)
    assert result.eigenvalue == pytest.approx(2 * exact, abs=1e-12, rel=0)
    replay = QSCI(reference=(0, 2)).analyze_counts(measured, acquisition=result.acquisition)
    assert replay.enrichment == result.enrichment == result.analyze().enrichment
    assert replay.eigenvalue == result.eigenvalue and result.enrichment is not None
    np.testing.assert_array_equal(replay.coefficients, result.coefficients)
    assert all(event.shots == 0 for event in replay.data.trace.events)
    with pytest.raises(ValueError, match="orbital basis"):
        method.analyze_counts(result.plan.problem, acquisition=result.acquisition)
    supplied = QSCI.from_preparations(rec.guided_preparations, reference=(0, 2))
    custom = solve(measured, method=supplied, shots=2, seed=4, progress=False)
    assert custom.plan.shots == 2 and [s.shots for s in custom.acquisition.strata] == [2] * 4
    assert custom.acquisition.orbital_basis == result.acquisition.orbital_basis
    assert custom.eigenvalue == pytest.approx(2 * exact, abs=1e-12, rel=0)
    assert sum(int(dict(s.provenance)["requested_shots"]) for s in result.acquisition.strata) == 7
    assert result.pools.sector_shots == result.pools.returned_shots == 7
