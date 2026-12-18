"""Public QSCI workflow: Problem boundary, imported and live counts, the two candidate rules, archives.

Expected energies come from closed forms of two-state problems, independent of
the selection and projection code.
"""

import subprocess
import sys
from itertools import combinations
from typing import ClassVar

import numpy as np
import pytest
from qiskit import QuantumCircuit

import nwqlib
from nwqlib import ActiveSpaceProblem, compare, estimate, load_result, solve
from nwqlib.algorithms import ADAPT, QCELS, QFD, ApplicabilityError, Lanczos, QSCI, ResourceLimitError
from nwqlib.algorithms.qsci import (CountStratum, LogicalPreparation, QSCIResult, SpinStrings, occupation_counts,
                                    quartet_preparations, run_counts)
from nwqlib.core.analysis import Result
from nwqlib.algorithms.qsci.integrals import read_uhf_fcidump, uhf_rows
from nwqlib.algorithms.qsci.kernels import action_bytes, reference_projection_bytes
from nwqlib.algorithms.qsci.quartets import circuit_of
from nwqlib.execution import Run, prepare_experiment, submit_experiment
from nwqlib.operators import ingest_fermion, ingest_pauli
from nwqlib.problems import ingest_occupation, ingest_product

T, U = -1.0, 2.0


def _hubbard(scale=1.0, extra=(), **fields):
    """Two-site Hubbard model, alpha modes (0, 1), beta modes (2, 3), one electron of each spin.

    In the determinants |a0 b0>, |a0 b1>, |a1 b0>, |a1 b1> (canonical labels
    5, 9, 6, 10) H is U on the doubly occupied sites and couples them through
    single hops t, so its lowest eigenvalue is (U - sqrt(U**2 + 16 t**2)) / 2.
    """
    rows = []
    for spin in (0, 2):
        rows += [(T, ((spin, 1), (spin + 1, 0))), (T, ((spin + 1, 1), (spin, 0)))]
    rows += [(U, ((0, 1), (2, 1), (2, 0), (0, 0))), (U, ((1, 1), (3, 1), (3, 0), (1, 0))), *extra]
    return ActiveSpaceProblem(**{**dict(
        H=ingest_fermion([(scale * c, ops) for c, ops in rows], num_modes=4), alpha_modes=(0, 1), beta_modes=(2, 3), n_alpha=1, n_beta=1,
        spin_orbitals="restricted", orbital_basis="two sites", unit="Hartree"), **fields})


EXACT = (U - np.sqrt(U * U + 16 * T * T)) / 2
# Bit strings print classical bit 0 rightmost: "0101" occupies modes 0 and 2.
COUNTS = {"0101": 40, "1010": 30, "0110": 10, "1001": 15, "0011": 5}


def _counts(modes=(0, 1, 2, 3), table=COUNTS, basis="two sites"):
    return occupation_counts([CountStratum(setting="s0", modes=modes, shots=100)], [table], orbital_basis=basis)


def _fresh(code, *paths):
    child = subprocess.run([sys.executable, "-c", code, *map(str, paths)], text=True, capture_output=True)
    assert child.returncode == 0, child.stdout + child.stderr
    return child.stdout


def test_problem_normal_orders_its_strings_and_refuses_non_hermitian_or_spin_changing_input():
    # H = C + e (1 - a0 a0^dagger) = C + e n0, written with an anti-normal-ordered
    # string. Its one-determinant sector |a0 b0> has energy C + e at cap 1.
    c, e = -1.25, 0.5
    rows = [(c + e, ()), (-e, ((0, 0), (0, 1)))]
    problem = ActiveSpaceProblem(H=ingest_fermion(rows, num_modes=2), alpha_modes=(0,), beta_modes=(1,),
                                 n_alpha=1, n_beta=1, spin_orbitals="restricted", orbital_basis="one site",
                                 unit="Hartree")
    counts = occupation_counts([CountStratum(setting="s", modes=(0, 1))], [{"11": 3, "01": 1}],
                               orbital_basis="one site")
    method = QSCI(reference=(0, 1), caps=(1,))
    with pytest.raises(ApplicabilityError, match='assembly="strings"'):
        method.revise(assembly="residue").analyze_counts(problem, acquisition=counts)
    result = method.analyze_counts(problem, acquisition=counts)
    assert result.eigenvalue == c + e and result.determinants == [3]  # exact binary arithmetic
    assert (result.pools.returned_shots, result.pools.sector_shots) == (4, 3)

    hop = 0.3 + 0.2j
    base = dict(alpha_modes=(0, 1), beta_modes=(2, 3), n_alpha=1, n_beta=1, spin_orbitals="restricted",
                orbital_basis="b")
    for rows in ([(hop, ((0, 1), (1, 0)))],  # a hop without its adjoint
                 [(1.0, ((0, 1), (2, 0))), (1.0, ((2, 1), (0, 0)))]):  # moves an electron between spins
        with pytest.raises(ValueError):
            ActiveSpaceProblem(H=ingest_fermion(rows, num_modes=4), **base)


def test_counts_select_the_exact_two_site_energy_and_reopen_in_a_fresh_process(tmp_path):
    problem = _hubbard()
    counts = _counts()
    result = QSCI(reference=(0, 2), caps=(1, 2, 4), candidates="measured", solver="nested").analyze_counts(
        problem, acquisition=counts)
    # Cap 1 keeps the reference |a0 b0>, whose energy is U.
    assert result.curve[0].dimension == 1 and result.curve[0].energy == pytest.approx(U, abs=1e-14)
    # The four sector determinants span the sector; 1e-12 covers the 4x4 eigensolve rounding.
    assert result.eigenvalue == pytest.approx(EXACT, abs=1e-12)
    assert result.determinants == [5, 6, 9, 10] and result.membership.tolist() == [0, 0, 0, 0]
    # In the symmetric combinations of the doubly occupied (labels 5, 10) and singly
    # occupied (6, 9) determinants, H is [[U, 2t], [2t, 0]], so the ground vector has
    # magnitudes x on 5 and 10 and y on 6 and 9 with y/x = (E - U)/(2t). Signs depend
    # on the determinant phase, so only magnitudes are compared.
    ratio = (EXACT - U) / (2 * T)
    expected = np.abs(np.array([1, ratio, ratio, 1]) / np.linalg.norm([1, ratio, ratio, 1]))
    np.testing.assert_allclose(np.abs(result.coefficients), expected, rtol=0, atol=1e-12)
    assert result.settings[0].sector_shots == 95 and result.data.trace.events[0].shots == 0

    path = result.save(tmp_path / "imported")
    out = _fresh("""
import sys
from nwqlib import load_result
result = load_result(sys.argv[1])
again = result.analyze()
print(repr(result.eigenvalue), result.determinants, again.eigenvalue == result.eigenvalue,
      result.acquisition.reference.identity)
""", path)
    assert out.split() == [repr(result.eigenvalue), "[5,", "6,", "9,", "10]", "True", counts.reference.identity]


def test_live_counts_export_and_a_second_rule_reuse_them_without_new_measurements(tmp_path):
    # Alpha orbitals 0 and 1 on modes 1 and 0, beta orbitals 0 and 1 on modes 3 and 2: the same H, with
    # canonical labels that differ from the raw outcomes.
    problem = _hubbard(alpha_modes=(1, 0), beta_modes=(3, 2))
    library = ingest_occupation((1, 0, 1, 0), num_qubits=4)  # X on modes 0 and 2
    caller = QuantumCircuit(4)  # modes 1 and 2, or modes 1 and 3, with probability 1/2 each
    caller.x(1)
    caller.h(2)
    caller.cx(2, 3)
    caller.x(3)
    method = QSCI.from_preparations((library, caller), reference=(0, 2), caps=(1, 2, 4))
    live = solve(problem, method=method, shots=64, seed=11)
    acquisition = live.acquisition
    assert [s.preparation for s in acquisition.strata] == [p.reference.identity for p in method.preparations]
    assert [acquisition.shots(i) for i in range(2)] == [64, 64]
    assert dict(acquisition.strata[0].provenance)["target"] == "aer_counts"
    # Classical bit k reports mode k: the library state returns raw outcome 0b0101 (modes 0 and 2), which is
    # alpha orbital 1 and beta orbital 1, canonical label 0b1010 = 10. The caller's modes {1, 3} and {1, 2}
    # are labels 5 and 9. A reversed bit map would put the library's 64 shots on label 5.
    words, counts = acquisition.outcomes(0)
    assert (words.tolist(), counts.tolist()) == ([[5]], [64])
    returned = dict(zip(live.determinants, live.returned_counts.tolist()))
    assert returned[10] == 64 and returned[5] + returned[9] == 64 and set(returned) == {5, 6, 9, 10}

    same = QSCI(reference=(0, 2), caps=(1, 2, 4)).analyze_counts(problem, acquisition=acquisition)
    fields = ("eigenvalue", "dimension", "curve", "pools", "spin_partners", "stop_reason", "enrichment")
    assert live.enrichment is not None and live.measured_space is not None
    assert all(getattr(same, name) == getattr(live, name) for name in fields)
    arrays = ("determinant_words", "coefficients", "membership")
    assert all(np.array_equal(getattr(same, name), getattr(live, name)) for name in arrays)
    assert same.plan.content_id != live.plan.content_id

    other = method.revise(candidates="measured", spin_partners="off").analyze_counts(
        problem, acquisition=acquisition)
    assert other.plan.content_id not in (same.plan.content_id, live.plan.content_id)
    for result in (same, other):
        assert all(event.execution == "host_kernel" and event.shots == 0 for event in result.data.trace.events)
    assert len(live.data.trace.events) == 2

    path = live.save(tmp_path / "live")
    reopened = load_result(path)
    assert reopened.analyze().eigenvalue == live.eigenvalue and reopened.determinants == live.determinants
    assert np.array_equal(reopened.coefficients, live.coefficients)
    assert np.array_equal(reopened.returned_counts, live.returned_counts)
    out = _fresh("""
import sys
from nwqlib import load_result
result = load_result(sys.argv[1])
print(repr(result.eigenvalue), len(result.acquisition.strata), result.acquisition.shots(1), len(result.determinants),
      dict(zip(result.determinants, result.returned_counts.tolist()))[10])
""", path)
    assert out.split() == [repr(live.eigenvalue), "2", "64", str(live.dimension), "64"]


class _Energy(Result):
    """A Result class of a Method author's own, which subclasses only the public Result."""

    eigenvalue: float


class _EnergyQSCI(QSCI):
    """A QSCI subclass that returns only the eigenvalue, in the Result class above."""

    result_type: ClassVar[type] = _Energy

    def analyze(self, plan, data, *, settings):
        found = super().analyze(plan, data, settings=settings)
        return _Energy(**{name: getattr(found, name) for name in _Energy.model_fields})


class _Study(QSCIResult):
    """A QSCIResult with a label of the author's own."""

    label: str = "near"


class _StudyQSCI(QSCI):
    """A QSCI subclass that copies the public fields of its Result into the labeled class above."""

    result_type: ClassVar[type] = _Study

    def analyze(self, plan, data, *, settings):
        found = super().analyze(plan, data, settings=settings)
        return _Study(**{name: getattr(found, name) for name in QSCIResult.model_fields})


@pytest.mark.parametrize("method_type", [_EnergyQSCI, _StudyQSCI])
def test_a_result_class_of_the_authors_own_comes_from_one_analysis_of_the_measured_counts(method_type, tmp_path,
                                                                                         monkeypatch):
    """A subclass's own Result is published, reopened and, when it keeps the arrays, printed, saved and reanalyzed.

    The two preparations of the two-site Hubbard model above return all four determinants of the sector, so the
    eigenvalue is the closed form EXACT (1e-12 covers the 4x4 eigensolve). The Run records the reduction of the
    counts before the subclass's analyze runs once, so neither the Run nor the publication reads a field that
    the subclass's Result does not have. Reopening the Run measures nothing again.
    """
    analyses = []

    def counted(self, plan, data, *, settings, analyze=QSCI.analyze):
        analyses.append(type(self))
        return analyze(self, plan, data, settings=settings)

    monkeypatch.setattr(QSCI, "analyze", counted)
    library = ingest_occupation((1, 0, 1, 0), num_qubits=4)
    caller = QuantumCircuit(4)  # modes 1 and 2, or modes 1 and 3, with probability 1/2 each
    caller.x(1)
    caller.h(2)
    caller.cx(2, 3)
    caller.x(3)
    method = method_type.from_preparations((library, caller), reference=(0, 2), caps=(1, 2, 4))
    plan = nwqlib.plan(_hubbard(), method=method, shots=64, seed=11)
    with Run(plan, directory=tmp_path / "run", progress=False) as run:
        result = run.wait()
    assert type(result) is method_type.result_type and analyses == [method_type]
    assert result.eigenvalue == pytest.approx(EXACT, abs=1e-12)
    with nwqlib.load_run(tmp_path / "run", method=method_type, progress=False) as reopened:
        assert type(reopened.result) is method_type.result_type
        assert reopened.result.eigenvalue == result.eigenvalue and len(reopened.trace.events) == 2
    if method_type is _StudyQSCI:
        assert result.label == "near" and str(result)
        assert result.determinants == [5, 6, 9, 10] and np.linalg.norm(result.coefficients) == pytest.approx(1)
        loaded = load_result(result.save(tmp_path / "result"), method=method_type)
        assert type(loaded) is _Study and loaded.determinants == result.determinants
        assert np.array_equal(loaded.coefficients, result.coefficients)
        assert loaded.analyze().eigenvalue == result.eigenvalue


def test_counts_collected_out_of_plan_order_export_in_plan_order_with_their_own_acquisitions(tmp_path):
    # Setting 0 prepares |a0 b0> (label 5) and setting 1 |a1 b0> (label 6). Both are submitted, collected in
    # reverse order, and the Run is closed and reopened.
    problem = _hubbard()
    states = (ingest_occupation((1, 0, 1, 0), num_qubits=4), ingest_occupation((0, 1, 1, 0), num_qubits=4))
    method = QSCI.from_preparations(states, reference=(0, 2), caps=(1, 2), candidates="measured")
    plan = nwqlib.plan(problem, method=method, shots=4, seed=5)
    with Run(plan, directory=tmp_path / "run", progress=False) as run:
        chunks = [submit_experiment(prepare_experiment(plan.resolve(e.name), run=run), run=run)
                  for e in plan.experiments]
        with pytest.raises(ValueError, match="primary=True") as incomplete:
            run_counts(run)
        assert all(chunk.attempt in str(incomplete.value) for chunk in chunks)
        for chunk in reversed(chunks):
            run.collect(chunk)
    with nwqlib.load_run(tmp_path / "run", progress=False) as run:
        observed = {chunk.experiment: chunk for chunk in run.data.observations.chunks}
        assert list(observed) == ["setting_1", "setting_0"]
        counts = run_counts(run)
        submissions = len(run.trace.submissions)
    assert [stratum.setting for stratum in counts.strata] == ["setting_0", "setting_1"]
    assert [(counts.outcomes(i)[0].tolist(), counts.shots(i)) for i in range(2)] == [([[5]], 4), ([[6]], 4)]
    for stratum in counts.strata:
        info, chunk = dict(stratum.provenance), observed[stratum.setting]
        assert (info["job"], info["chunk"], info["attempt"], info["prepared"]) == (
            chunk.job, str(chunk.chunk), str(chunk.attempt), chunk.prepared_id)
    for rule in (method, method.revise(candidates="spin_strings")):
        result = rule.analyze_counts(problem, acquisition=counts)
        assert result.acquisition.reference == counts.reference
        assert sum(event.shots for event in result.data.trace.events) == 0
    assert submissions == 2


@pytest.mark.parametrize("skew", [0.0, 7e-10])
def test_spin_string_enrichment_matches_contracted_complex_matrix_and_reopens(skew, tmp_path):
    # In the one-alpha, one-beta sector, a†_a a†_b a_d a_c is |ab><cd|.
    modes = [(0, 2), (1, 2), (0, 3), (1, 3)]
    lower = np.array([[0, 0, 0, 0], [.4j, 0, 0, 0], [.5, -.33j, 0, 0],
                      [.41 + .23j, -.7, .15j, 0]], dtype=complex)
    H = lower + lower.conj().T + np.diag([0., .8, .63, .74])
    H[0, 2] += 1j * skew
    rows = [(H[i, j], ((a, 1), (b, 1), (d, 0), (c, 0)))
            for i, (a, b) in enumerate(modes) for j, (c, d) in enumerate(modes) if H[i, j]]
    problem = _hubbard(H=ingest_fermion(rows, num_modes=4), hermitian_tol=1e-9)
    counts = _counts(table={"0101": 70, "1010": 30})
    method = QSCI(reference=(0, 2), caps=(2,), candidates="measured", spin_partners="off")
    measured = method.analyze_counts(problem, acquisition=counts)
    result = method.revise(candidates="spin_strings").analyze_counts(problem, acquisition=counts)
    assert measured.determinants == [5, 10] and result.determinants == [5, 6, 9, 10]
    # Keep the independent ground vector on {5, 10} and the two coordinate vectors on {6, 9}.
    U = np.eye(4, dtype=complex)[:, [0, 1, 2]]
    U[[0, 3], 0] = np.linalg.eigh(H[np.ix_([0, 3], [0, 3])])[1][:, 0]
    energies, vectors = np.linalg.eigh(U.conj().T @ ((H + H.conj().T) / 2) @ U)
    expected = U @ vectors[:, 0]
    assert result.eigenvalue == pytest.approx(energies[0], rel=0, abs=2e-14)
    assert abs(np.vdot(expected, result.coefficients)) == pytest.approx(1., abs=2e-14, rel=0)
    residual = np.linalg.norm(H @ result.coefficients - result.eigenvalue * result.coefficients)
    assert result.enrichment.residual == pytest.approx(residual, abs=2e-14, rel=0)
    assert result.enrichment.added == 2 and result.enrichment.measured_energy == measured.eigenvalue
    assert result.measured_space == measured.measured_space
    assert result.returned_counts.tolist() == [70, 0, 0, 30]
    assert result.origins.tolist() == [17, 8, 8, 1]
    assert result.stop_reason == "frontier_enriched" and result.string_applications <= result.plan.reconstruction.string_applications
    assert all(event.shots == 0 for event in result.data.trace.events)
    reopened = load_result(result.save(tmp_path / "enriched"))
    assert reopened.enrichment == reopened.analyze().enrichment == result.enrichment
    np.testing.assert_array_equal(reopened.coefficients, result.coefficients)


def test_unrestricted_frontier_adds_unseen_spin_strings_from_the_same_core(tmp_path):
    problem = _hubbard()
    circuit = QuantumCircuit(4)
    circuit.x([0, 2])
    method = QSCI.from_preparations((circuit,), reference=(0, 2), caps=(2,), candidates="unrestricted_frontier")
    live = solve(problem, method=method, shots=4, seed=11)
    counts = live.acquisition
    product = method.revise(candidates="spin_strings").analyze_counts(problem, acquisition=counts)
    assert product.determinants == [5] and product.eigenvalue == U
    assert live.measured_space == product.measured_space and live.enrichment.measured_energy == U
    # From |a0 b0>, one hop reaches |a1 b0> or |a0 b1>. Their symmetric combination couples by sqrt(2)*T.
    expected = (U - np.hypot(U, 2 * np.sqrt(2) * T)) / 2
    assert live.eigenvalue == pytest.approx(expected, abs=1e-12, rel=0)
    assert live.determinants == [5, 6, 9] and live.membership.tolist() == [0, 4, 4]
    assert live.origins.tolist() == [17, 32, 32] and live.origin_counts["hamiltonian_frontier"] == 2
    assert live.pools.eligible == 4 and live.pools.alpha_strings is live.pools.beta_strings is None
    assert live.returned_counts.tolist() == [4, 0, 0]
    assert live.string_applications <= live.plan.reconstruction.string_applications
    archived = load_result(live.save(tmp_path / "unrestricted"))
    assert archived.analyze().eigenvalue == live.eigenvalue and archived.origin_counts == live.origin_counts
    with pytest.raises(ValueError, match="requires.*measured_space"):
        method.revise(solver="nested")


def test_measured_space_uses_the_requested_cap_for_both_core_and_frontier():
    # Each double excitation couples only to the reference, with amplitude -1 Ha.
    # For k such determinants their normalized sum couples with amplitude -sqrt(k)
    # and all orthogonal combinations have zero energy.
    m = 24
    rows = []
    reference = 1 | (1 << m)
    counts = {reference: 1}
    for a in range(1, m):
        for b in range(m + 1, 2 * m):
            rows.append((-1.0, ((a, 1), (b, 1), (m, 0), (0, 0))))
            rows.append((-1.0, ((0, 1), (m, 1), (b, 0), (a, 0))))
            counts[(1 << a) | (1 << b)] = 1
    problem = ActiveSpaceProblem(H=ingest_fermion(rows, num_modes=2 * m), alpha_modes=tuple(range(m)),
                                 beta_modes=tuple(range(m, 2 * m)), n_alpha=1, n_beta=1,
                                 spin_orbitals="restricted", orbital_basis="pairs", unit="Hartree")
    setting = CountStratum(setting="pairs", modes=tuple(range(2 * m)))
    method = QSCI(reference=(0, m), caps=(520,), assembly="residue", candidates="unrestricted_frontier")
    for histogram, core, added in [({reference: 1}, 1, 520), (counts, 520, 0)]:
        acquisition = occupation_counts([setting], [histogram], orbital_basis=problem.orbital_basis)
        result = method.analyze_counts(problem, acquisition=acquisition)
        assert (result.measured_space.core_dimension, result.enrichment.added) == (core, added)
        assert result.plan.reconstruction.max_dimension >= max(core, added + 1)
        # Dense eigensolve roundoff scales with the dimension and the spectral norm.
        k = added or len(counts) - 1
        tol = (k + 1) * np.finfo(float).eps * np.sqrt(k)
        assert result.eigenvalue == pytest.approx(-np.sqrt(k), rel=0, abs=tol)


def test_recovered_frontier_preserves_measured_solution_when_all_products_were_measured():
    problem, counts = _hubbard(), _counts()
    rule = SpinStrings(halves="recovered", prior=((.5, .5), (.5, .5)), seed=1)
    method = QSCI(reference=(0, 2), candidates="measured", caps=(2,))
    original = method.analyze_counts(problem, acquisition=counts)
    result = method.revise(candidates=rule).analyze_counts(problem, acquisition=counts)
    assert result.enrichment.added == 0 and result.recovery.seed == 1
    assert result.enrichment.measured_stop_reason == original.stop_reason == result.stop_reason
    assert result.eigenvalue == original.eigenvalue and result.enrichment.residual == original.measured_space.residual
    np.testing.assert_array_equal(result.coefficients, original.coefficients)
    with pytest.raises(ValueError, match="measurement orbitals.*optimize_orbitals=False"):
        nwqlib.plan(problem, method=QSCI(reference=(0, 2), candidates=rule), shots=4)


def test_guided_default_enriches_the_same_counts_as_the_measured_option():
    problem = _hubbard()
    counts = _counts(table={"0101": 70, "1010": 30})
    default = nwqlib.plan(problem, method=QSCI(reference=(0, 2), optimize_orbitals=False), shots=100)
    measured = nwqlib.plan(problem, method=default.method.revise(candidates="measured"), shots=100)
    assert default.reconstruction.guided_preparations == measured.reconstruction.guided_preparations
    before = measured.method.analyze_counts(problem, acquisition=counts)
    after = default.method.analyze_counts(problem, acquisition=counts)
    # Both observed determinants have energy U and no mutual hopping.
    # The reference couples to the symmetric pair of split-site products with amplitude sqrt(2)*t.
    expected = (U - np.hypot(U, 2 * np.sqrt(2) * T)) / 2
    assert before.enrichment is None and before.eigenvalue == U
    assert after.eigenvalue == pytest.approx(expected, abs=1e-12, rel=0)
    assert after.enrichment.added == 2 and after.enrichment.measured_energy == before.eigenvalue


def test_one_hubbard_hop_can_leave_the_last_cap_unfilled(tmp_path):
    # A single hop reaches just the two split-site states. A second hop
    # reaches the other doubly occupied site and completes the four-state sector.
    method = QSCI(reference=(0, 2), solver="nested", candidates="spin_strings", caps=(4,))
    one = method.analyze_counts(_hubbard(), acquisition=_counts())
    assert (one.dimension, one.stop_reason) == (3, "schedule_completed")
    two = method.revise(caps=(3, 4)).analyze_counts(_hubbard(), acquisition=_counts())
    assert (two.dimension, two.stop_reason) == (4, "caps_reached")
    assert two.eigenvalue == pytest.approx(EXACT, rel=0, abs=1e-12)
    reopened = load_result(one.save(tmp_path / "one"))
    assert reopened.analyze().stop_reason == one.stop_reason


def test_unrestricted_frontier_requires_an_energy_conversion():
    method = QSCI(reference=(0, 2), candidates="unrestricted_frontier")
    problem = _hubbard(unit="custom energy", scale=27.)
    with pytest.raises(ApplicabilityError, match="hartree_in_unit") as error:
        method.analyze_counts(problem, acquisition=_counts())
    assert 'solver="nested"' not in str(error.value)
    result = method.revise(hartree_in_unit=27.).analyze_counts(problem, acquisition=_counts())
    assert result.eigenvalue / 27. == pytest.approx(EXACT, rel=0, abs=1e-12)


def test_measured_space_reports_the_corrected_vector_and_keeps_the_core_apart():
    # Core cap 1 is the reference alone (energy U); the correction searches all
    # four measured determinants, so its Rayleigh quotient lies in [EXACT, U) when
    # the first direction lowers the energy, and the core stays U.
    result = QSCI(reference=(0, 2), caps=(1,), candidates="measured").analyze_counts(
        _hubbard(), acquisition=_counts())
    space = result.measured_space
    assert space.core_energy == pytest.approx(U, abs=1e-14) and result.curve[-1].energy == space.core_energy
    assert EXACT - 1e-12 <= result.eigenvalue < U and space.admitted == 4
    assert result.core_determinants == [5] and space.core_dimension == 1 and result.dimension == space.support
    # The status of the reported vector is the correction's; the core keeps its own.
    assert space.core_stop_reason == "caps_reached"
    assert result.stop_reason in ("residual_below_cutoff", "four_rounds", "no_independent_direction")
    np.testing.assert_allclose(np.linalg.norm(result.coefficients), 1, rtol=0, atol=1e-12)


def test_a_permuted_bit_map_gives_the_same_result_and_another_basis_is_refused():
    method = QSCI(reference=(0, 2), caps=(1, 2, 4))
    direct = method.analyze_counts(_hubbard(), acquisition=_counts())
    # Classical bit k reports mode modes[k]; reversing both the map and every key
    # describes the same occupations.
    reversed_counts = {key[::-1]: value for key, value in COUNTS.items()}
    permuted = method.analyze_counts(_hubbard(), acquisition=_counts(modes=(3, 2, 1, 0), table=reversed_counts))
    assert permuted.eigenvalue == direct.eigenvalue and permuted.determinants == direct.determinants
    with pytest.raises(ValueError, match="orbital basis"):
        method.analyze_counts(_hubbard(), acquisition=_counts(basis="another basis"))


def test_labels_wider_than_one_word_keep_their_high_bit(tmp_path):
    # 36 alpha and 36 beta modes; the beta electron hops between modes 36 and 71
    # (canonical bits 36 and 71): H = t(b0^dag b35 + h.c.) + d n_71, so the two
    # determinants give (d - sqrt(d**2 + 4 t**2)) / 2.
    t, d = -0.5, 1.0
    rows = [(t, ((71, 1), (36, 0))), (t, ((36, 1), (71, 0))), (d, ((71, 1), (71, 0)))]
    problem = ActiveSpaceProblem(H=ingest_fermion(rows, num_modes=72), alpha_modes=tuple(range(36)),
                                 beta_modes=tuple(range(36, 72)), n_alpha=1, n_beta=1,
                                 spin_orbitals="restricted", orbital_basis="wide", unit="Hartree")
    low, high = (1 << 0) | (1 << 36), (1 << 0) | (1 << 71)
    counts = occupation_counts([CountStratum(setting="s", modes=tuple(range(72)))], [{low: 5, high: 2}],
                               orbital_basis="wide")
    method = QSCI(reference=(0, 36), caps=(1, 2), spin_partners="off")
    with pytest.raises(ApplicabilityError, match='assembly="strings"'):
        method.revise(assembly="residue").analyze_counts(problem, acquisition=counts)
    result = method.analyze_counts(problem, acquisition=counts)
    assert result.determinants == [low, high] and result.determinant_words.shape == (2, 2)
    assert result.eigenvalue == pytest.approx((d - np.sqrt(d * d + 4 * t * t)) / 2, abs=1e-14)
    assert load_result(result.save(tmp_path / "wide")).determinants == [low, high]


def test_residue_assembly_reopens_with_the_same_counts_and_energy(tmp_path):
    method = QSCI(reference=(0, 2), caps=(1,), candidates="unrestricted_frontier", assembly="residue")
    counts = _counts()
    result = method.analyze_counts(_hubbard(), acquisition=counts)
    restored = load_result(result.save(tmp_path / "residue"))
    assert restored.plan.method.assembly == restored.measured_space.assembly == "residue"
    assert restored.acquisition.reference == counts.reference
    assert restored.analyze().eigenvalue == pytest.approx(EXACT, abs=1e-12, rel=0)


def test_spin_partners_and_the_measured_space_stop_follow_the_value_of_one_hartree():
    unrestricted = _hubbard(spin_orbitals="unrestricted")
    with pytest.raises(ApplicabilityError, match="indexed independently"):
        QSCI(reference=(0, 2), caps=(2,), spin_partners="on").analyze_counts(unrestricted, acquisition=_counts())
    result = QSCI(reference=(0, 2), caps=(2,)).analyze_counts(unrestricted, acquisition=_counts())
    assert (result.spin_partners.requested, result.spin_partners.realized) == ("if_verified", "off")
    assert result.spin_partners.reason and result.pools.spin_partners == 0
    # The Hubbard H is exactly unchanged by exchanging the spins, so partners need no hartree value.
    nested = QSCI(reference=(0, 2), caps=(2,), candidates="measured", solver="nested")
    exact = nested.revise(spin_partners="on").analyze_counts(_hubbard(unit=None), acquisition=_counts())
    assert (exact.spin_partners.realized, exact.spin_partners.skew, exact.spin_partners.tolerance) == ("on", 0, None)
    # An alpha-only term of 1e-12 breaks the exchange symmetry below 1e-9 hartree: without the value of
    # one hartree only exact invariance counts, with it the allowance 1e-9 * u admits the partners.
    skewed = _hubbard(unit="custom energy", extra=[(1e-12, ((0, 1), (0, 0)))])
    with pytest.raises(ApplicabilityError, match="hartree_in_unit"):
        nested.revise(spin_partners="on").analyze_counts(skewed, acquisition=_counts())
    unknown = nested.analyze_counts(skewed, acquisition=_counts())
    assert unknown.spin_partners.realized == "off" and unknown.spin_partners.skew == pytest.approx(1e-12, abs=1e-24)
    stated = nested.revise(hartree_in_unit=1.0).analyze_counts(skewed, acquisition=_counts())
    assert stated.spin_partners.realized == "on" and stated.spin_partners.tolerance == 1e-9
    with pytest.raises(ApplicabilityError, match="hartree_in_unit"):
        QSCI(reference=(0, 2), caps=(1,), solver="measured_space").analyze_counts(_hubbard(unit=None),
                                                                                acquisition=_counts())
    with pytest.raises(ValueError, match="hartree_in_unit"):
        QSCI(reference=(0, 2), caps=(2,), hartree_in_unit=27.0).analyze_counts(_hubbard(), acquisition=_counts())
    # H = n of alpha orbital 0 changes by 1 hartree under the exchange: the explicit request is
    # refused when the Plan is made, before any shot, while "if_verified" plans and decides later.
    alpha_only = _hubbard(H=ingest_fermion([(1.0, ((0, 1), (0, 0)))], num_modes=4))
    occupation = ingest_occupation((1, 0, 1, 0), num_qubits=4)
    with pytest.raises(ApplicabilityError, match="above 1e-09"):
        nwqlib.plan(alpha_only, method=QSCI.from_preparations((occupation,), reference=(0, 2), caps=(1,),
                                                             spin_partners="on"), shots=8)
    assert nwqlib.plan(alpha_only, method=QSCI.from_preparations((occupation,), reference=(0, 2), caps=(1,)), shots=8)


def test_spin_partners_follow_the_operator_and_not_the_order_its_strings_are_written_in():
    # The on-site term U n_a n_b of the guide's dimer, written in integral order a+_a a+_b a_b a_a, in the guide's
    # order a+_a a_a a+_b a_b, and through the contraction a_a a+_a = 1 - n_a as n_b - a_a a+_a a+_b a_b. All three
    # are one operator. Its counts hold |a0 b0> (label 5) and |a1 b0> (6), and the partner of 6 is |a0 b1> (9). In
    # the basis {5, 6, 9} H has diagonal (U, 0, 0) and couples 5 to 6 and to 9 by one hop each, so the symmetric
    # combination of 6 and 9 gives the lowest eigenvalue U/2 - sqrt(U**2/4 + 2) = 1 - sqrt(3) Ha at U = 2. Without
    # the partner, {5, 6} gives 1 - sqrt(2) Ha.
    hops = [(T, ((s, 1), (s + 1, 0))) for s in (0, 2)] + [(T, ((s + 1, 1), (s, 0))) for s in (0, 2)]
    spellings = {"integral": [(U, ((a, 1), (b, 1), (b, 0), (a, 0))) for a, b in ((0, 2), (1, 3))],
                 "guide": [(U, ((a, 1), (a, 0), (b, 1), (b, 0))) for a, b in ((0, 2), (1, 3))],
                 "contraction": [row for a, b in ((0, 2), (1, 3))
                                 for row in ((U, ((b, 1), (b, 0))), (-U, ((a, 0), (a, 1), (b, 1), (b, 0))))]}
    dimer = _counts(table={"0101": 60, "0110": 40}, basis="dimer")
    measured = QSCI(reference=(0, 2), caps=(1, 2, 4), candidates="measured", solver="nested")
    for name, onsite in spellings.items():
        problem = _hubbard(H=ingest_fermion(hops + onsite, num_modes=4), orbital_basis="dimer")
        result = measured.analyze_counts(problem, acquisition=dimer)
        assert result.eigenvalue == pytest.approx(1 - np.sqrt(3), abs=1e-12), name
        assert result.determinants == [5, 6, 9] and (result.spin_partners.realized, result.spin_partners.skew) == (
            "on", 0), name
        # Exact invariance needs no value of one hartree, and "off" keeps the measured determinants alone.
        bare = problem.revise(unit=None)
        assert measured.revise(spin_partners="on").analyze_counts(
            bare, acquisition=dimer).determinants == [5, 6, 9]
        off = measured.revise(spin_partners="off").analyze_counts(bare, acquisition=dimer)
        assert off.determinants == [5, 6] and off.eigenvalue == pytest.approx(1 - np.sqrt(2), abs=1e-12)
    # The exchange pairs alpha_modes[k] with beta_modes[k]. Energy e on both spin orbitals of site 0, with
    # e (1 - a_2 a+_2) for the beta one, is unchanged when beta_modes = (2, 3) pairs mode 0 with 2, and changes by e
    # when beta_modes = (3, 2) pairs mode 0 with 3.
    e = 0.25
    site = [(e, ((0, 1), (0, 0))), (e, ()), (-e, ((2, 0), (2, 1)))]
    for beta_modes, skew, realized in (((2, 3), 0, "on"), ((3, 2), e, "off")):
        check = QSCI(reference=(0, 2), caps=(2,)).analyze_counts(_hubbard(extra=site, beta_modes=beta_modes),
                                                                 acquisition=_counts()).spin_partners
        assert (check.skew, check.realized) == (skew, realized)
    # An alpha-only term d n_0 changes one coefficient by d in either spelling, d n_0 or d (1 - a_0 a+_0). One ulp
    # below and at the allowance of 1e-9 hartree partners are added, one ulp above it they are not and an explicit
    # request is refused, and without the value of one hartree an explicit request is refused.
    for d, realized in ((np.nextafter(1e-9, 0.0), "on"), (1e-9, "on"), (np.nextafter(1e-9, 1.0), "off")):
        for extra in ([(d, ((0, 1), (0, 0)))], [(d, ()), (-d, ((0, 0), (0, 1)))]):
            check = QSCI(reference=(0, 2), caps=(2,)).analyze_counts(_hubbard(extra=extra),
                                                                     acquisition=_counts()).spin_partners
            assert (check.skew, check.tolerance, check.realized) == (d, 1e-9, realized)
            if realized == "off":
                with pytest.raises(ApplicabilityError, match="above 1e-09"):
                    measured.revise(spin_partners="on").analyze_counts(_hubbard(extra=extra), acquisition=_counts())
            with pytest.raises(ApplicabilityError, match="hartree_in_unit"):
                measured.revise(spin_partners="on").analyze_counts(
                    _hubbard(extra=extra, unit=None), acquisition=_counts())


def test_scaling_h_and_the_hartree_value_together_scales_every_energy_and_keeps_the_selection():
    # Under H' = aH with u' = a u every energy, gap and residual scales by a, so the two-state ranking,
    # the hartree-stated allowances and the correction's stop are the same decisions.
    a = 27.0
    method = QSCI(reference=(0, 2), caps=(1,), candidates="measured")
    base = method.analyze_counts(_hubbard(), acquisition=_counts())
    scaled = method.revise(hartree_in_unit=a).analyze_counts(_hubbard(scale=a, unit="custom energy"),
                                                            acquisition=_counts())
    # rel 1e-12 covers rounding of the scaled eigensolves of matrices of size at most 4.
    assert scaled.eigenvalue == pytest.approx(a * base.eigenvalue, rel=1e-12, abs=0)
    assert scaled.measured_space.core_energy == pytest.approx(a * base.measured_space.core_energy, rel=1e-12, abs=0)
    assert scaled.determinants == base.determinants
    assert (scaled.stop_reason, scaled.measured_space.rounds) == (base.stop_reason, base.measured_space.rounds)
    assert scaled.plan.reconstruction.hartree == a and base.plan.reconstruction.hartree == 1.0


def test_plan_counts_known_preparation_gates_and_other_eigen_methods_are_inapplicable():
    problem = _hubbard()
    occupation = ingest_occupation((1, 0, 1, 0), num_qubits=4)
    caller = QuantumCircuit(4)
    caller.x([0, 2])
    occupation_method = QSCI.from_preparations((occupation,), reference=(0, 2))
    caller_method = QSCI.from_preparations((caller,), reference=(0, 2))
    known = estimate(nwqlib.plan(problem, method=occupation_method, shots=100))
    unknown = estimate(nwqlib.plan(problem, method=caller_method, shots=100))
    # Two X gates per shot on the library occupation state; a caller's circuit has no cost rule.
    assert known.quantity("single_qubit").fact.value.numerator == 2 * 100
    assert unknown.quantity("single_qubit").fact.availability == "unknown"
    assert known.quantity("shots").fact.value.numerator == unknown.quantity("shots").fact.value.numerator == 100
    gates = LogicalPreparation(label="layers", operations=(("x", (0,), None), ("x", (1,), None),
                               ("cx", (0, 2), None), ("xx_plus_yy", (1, 3), 0.2), ("cp", (2, 3), 0.3)))
    layered = nwqlib.plan(problem, method=QSCI.from_preparations((gates,), reference=(0, 2)), shots=7)
    depth = circuit_of(gates.operations, 4).depth()
    assert depth == 3
    reported = estimate(layered).quantity("logical_depth")
    assert reported.fact.value.numerator == 7 * (depth + 1)
    block_depth = next(law for law in layered.construction.selections[0].resource_laws
                       if law.metric == "logical_depth")
    assert (block_depth.value, block_depth.interpretation) == (depth, "exact")
    others = (Lanczos(), ADAPT(initial_state=[1, 1], pool=(ingest_pauli((("Y", 1j),), num_qubits=1),)),
              QFD(initial_state=ingest_product([[2**-0.5, 2**-0.5]]), time_step=0.5, powers=(0, 1)), QCELS())
    rows = compare(problem, methods=(caller_method, *others), shots=100)
    # Each eigen Method refuses the ActiveSpaceProblem before reading its fields and names QSCI.
    assert rows.rows[0].plan is not None
    assert all(row.plan is None and "use QSCI for an ActiveSpaceProblem" in row.reason for row in rows.rows[1:])
    # QFD names QSCI first even when the execution mode is also wrong.
    with pytest.raises(ApplicabilityError, match="use QSCI for an ActiveSpaceProblem"):
        nwqlib.plan(problem, method=others[2], execution="classical")


def test_a_excitation_group_preparation_records_its_gates_and_survives_save_and_load(tmp_path):
    # Pair hopping -0.5 couples |a0 b0> (label 5) and |a1 b1> (label 10), whose own energies are zero.
    # One group holds the single coupled double excitation with p = 1/2: X on the two reference modes,
    # then one RY and three CX, and its two determinants give the exact energy -0.5.
    rows = [(-0.5, ((1, 1), (3, 1), (2, 0), (0, 0))), (-0.5, ((0, 1), (2, 1), (3, 0), (1, 0)))]
    problem = ActiveSpaceProblem(H=ingest_fermion(rows, num_modes=4), alpha_modes=(0, 1), beta_modes=(2, 3),
                                 n_alpha=1, n_beta=1, spin_orbitals="restricted", orbital_basis="pair",
                                 unit="Hartree")
    (group,) = quartet_preparations(problem, reference=(0, 2), groups=1)
    assert group.logical_counts == {"x": 2, "ry": 1, "cx": 3}
    method = QSCI.from_preparations((group, group), reference=(0, 2), caps=(2,))
    live = solve(problem, method=method, shots=64, seed=2)
    assert dict(live.plan.reconstruction.settings[1].logical_counts) == {"x": 2, "ry": 1, "cx": 3}
    # The estimate counts the listed gates of both settings: 3 one-qubit gates and 3 CX in each of 2 x 64 shots.
    counted = estimate(live.plan)
    assert [counted.quantity(name).fact.value.numerator for name in ("single_qubit", "cx", "two_qubit")] == [384] * 3
    # Each of the two determinants has probability 1/2, so missing one in 128 shots has probability 2**-127.
    assert live.pools.measured_distinct == 2 and live.eigenvalue == pytest.approx(-0.5, abs=1e-14)
    reopened = load_result(live.save(tmp_path / "group"))
    assert reopened.plan.method.preparations == (group, group) and reopened.analyze().eigenvalue == live.eigenvalue
    # A two-qubit gate acts on two different qubits, which the gate list shows before any setting is measured.
    for gate, angle in (("cx", None), ("cp", 0.3), ("xx_plus_yy", 0.3)):
        with pytest.raises(ValueError, match="two different bits"):
            LogicalPreparation(label="trial", operations=((gate, (1, 1), angle),))


@pytest.mark.parametrize("alpha, beta, reference, holes, particles, mixed", [
    # The reported spin exchange f = (a0, b1) -> x = (a1, b0) in blocked and interleaved mode orders. Exchange
    # mixing of each spin's two orbitals then sends the native trial state back to f with probability 1/2 and 1/8.
    ((0, 1), (2, 3), (0, 3), (0, 3), (1, 2), 0.5),
    ((0, 2), (1, 3), (0, 3), (0, 3), (2, 1), 0.125),
    # Occupied spectator: alpha orbital 2 on mode 3 lies between the active modes 2 and 4. With it the native signs
    # give s(x) s(f) = -1; the four active modes alone would give +1.
    ((0, 1, 3), (2, 4, 5), (0, 3, 4), (0, 4), (1, 2), None),
])
def test_a_excitation_group_takes_the_sign_of_the_native_coupling_in_any_mode_order(alpha, beta, reference, holes,
                                                                                  particles, mixed):
    # H = 0.5 (T + T^dagger) with T = a+_xa a+_xb a_fb a_fa and no diagonal term. The prepared amplitude ratio
    # c_x / c_f must be -sign(H_xf) for the determinants in ascending modes of H, the qubit basis, which gives the
    # two-state energy -|H_xf| = -0.5 at p = 1/2. The reference matrix element is the Jordan-Wigner action of H,
    # mode j on qubit j.
    from qiskit.circuit.library import XXPlusYYGate
    from qiskit.quantum_info import Statevector

    string = ((particles[0], 1), (particles[1], 1), (holes[1], 0), (holes[0], 0))
    rows = [(0.5, string), (0.5, tuple((mode, 1 - create) for mode, create in reversed(string)))]
    q = len(alpha) + len(beta)
    problem = ActiveSpaceProblem(H=ingest_fermion(rows, num_modes=q), alpha_modes=alpha, beta_modes=beta,
                                 n_alpha=sum(mode in alpha for mode in reference),
                                 n_beta=sum(mode in beta for mode in reference), spin_orbitals="unrestricted",
                                 orbital_basis="sites", unit="Hartree")
    (group,) = quartet_preparations(problem, reference=reference, groups=1)
    state = Statevector(circuit_of(group.operations, q, wires=[*alpha, *beta])).data
    f = sum(1 << mode for mode in reference)
    x = f ^ sum(1 << mode for mode in holes + particles)
    jw = problem.H.fermion_terms().to_pauli(mapping="jw")
    coupling = jw.matvec(np.eye(1 << q)[f].astype(complex))[x].real
    assert abs(coupling) == pytest.approx(0.5, abs=1e-15)
    assert (state[x] / state[f]).real == pytest.approx(-np.sign(coupling), abs=1e-12)
    assert np.vdot(state, jw.matvec(state)).real == pytest.approx(-0.5, abs=1e-12)
    if mixed is not None:
        mixing = QuantumCircuit(q)
        for modes in (alpha, beta):
            mixing.append(XXPlusYYGate(np.pi / 3), list(modes))
        assert Statevector(state).evolve(mixing).probabilities()[f] == pytest.approx(mixed, abs=1e-12)


def test_an_fcidump_header_written_in_each_layout_gives_its_hamiltonian_and_electron_sector(tmp_path):
    # One spatial orbital with one electron of each spin: its only determinant has the energy
    # h_alpha + h_beta + E_core = -1.0 - 0.5 + 0.25 = -1.25 Ha. PySCF's layout ends the namelist with &END or /,
    # and a header can also give one field per line. A ! comment, here a whole line naming another MS2 and a
    # trailing one holding a slash, is not part of the header's fields or its terminator.
    path = tmp_path / "FCIDUMP"
    records = "-1.0 1 1 0 0\n-0.5 2 2 0 0\n0.25 0 0 0 0\n"
    counts = occupation_counts([CountStratum(setting="s", modes=(0, 1))], [{3: 8}], orbital_basis="one orbital")
    for header in (" &FCI NORB=1,NELEC=2,\n  ! MS2=5 in another file\n  MS2=0,\n"
                   "  ORBSYM=1, ! alpha/beta spin orbitals are interleaved\n  ISYM=1,\n &END\n",
                   " &FCI NORB=1,NELEC=2,MS2=0,\n  ORBSYM=1,\n  ISYM=1,\n /\n",
                   "&FCI\n NORB = 1,\n NELEC = 2,\n MS2 = 0\n/\n"):
        path.write_text(header + records)
        read = read_uhf_fcidump(path)
        assert (read.h_alpha.tolist(), read.h_beta.tolist(), read.ecore, read.nelec) == ([[-1.0]], [[-0.5]], .25, (1, 1))
        problem = ActiveSpaceProblem(H=ingest_fermion(uhf_rows(read), num_modes=2), alpha_modes=(0,), beta_modes=(1,),
                                     n_alpha=1, n_beta=1, spin_orbitals="unrestricted", orbital_basis="one orbital",
                                     unit="Hartree")
        assert QSCI(reference=(0, 1), caps=(1,)).analyze_counts(problem, acquisition=counts).eigenvalue == -1.25
    # A header with no records is the zero Hamiltonian.
    path.write_text("&FCI NORB=1,NELEC=2,MS2=0 /\n")
    read = read_uhf_fcidump(path)
    assert not (read.h_alpha.any() or read.h_beta.any() or read.aa.any() or read.ecore) and read.nelec == (1, 1)
    # NELEC = N_alpha + N_beta and MS2 = N_alpha - N_beta. H = -sum n_p gives -1 Ha per electron: NELEC=3, MS2=1
    # is (2, 1) at -3 Ha, MS2=-1 exchanges the spins, and MS2=0 has no integer solution.
    records = "".join(f"-1.0 {i} {i} 0 0\n" for i in range(1, 5))
    for ms2, nelec in ((1, (2, 1)), (-1, (1, 2))):
        path.write_text(f"&FCI NORB=2,NELEC=3,MS2={ms2},\n&END\n" + records)
        assert read_uhf_fcidump(path).nelec == nelec
    problem = ActiveSpaceProblem(H=ingest_fermion(uhf_rows(read_uhf_fcidump(path)), num_modes=4), alpha_modes=(0, 1),
                                 beta_modes=(2, 3), n_alpha=1, n_beta=2, spin_orbitals="unrestricted",
                                 orbital_basis="two orbitals", unit="Hartree")
    sector = occupation_counts([CountStratum(setting="s", modes=(0, 1, 2, 3))], [{0b1101: 8}],
                               orbital_basis="two orbitals")
    assert QSCI(reference=(0, 2, 3), caps=(1,)).analyze_counts(problem, acquisition=sector).eigenvalue == -3.0
    # A field assigned more than once takes its last value, as in a Fortran namelist read: NELEC=2 and then NELEC=4
    # on the next line, with a signed MS2 and a NELEC inside a comment, is the full shell of the single assignment
    # NELEC=4, at -4 Ha.
    path.write_text("&FCI NORB=2,NELEC=2,MS2=0, ! NELEC=3\n NELEC=4, MS2=+0\n&END\n" + records)
    repeated = read_uhf_fcidump(path)
    path.write_text("&FCI NORB=2,NELEC=4,MS2=0,\n&END\n" + records)
    assert repeated.nelec == read_uhf_fcidump(path).nelec == (2, 2)
    problem = ActiveSpaceProblem(H=ingest_fermion(uhf_rows(repeated), num_modes=4), alpha_modes=(0, 1),
                                 beta_modes=(2, 3), n_alpha=2, n_beta=2, spin_orbitals="unrestricted",
                                 orbital_basis="two orbitals", unit="Hartree")
    shell = occupation_counts([CountStratum(setting="s", modes=(0, 1, 2, 3))], [{0b1111: 8}],
                              orbital_basis="two orbitals")
    assert QSCI(reference=(0, 1, 2, 3), caps=(1,)).analyze_counts(problem, acquisition=shell).eigenvalue == -4.0
    for text, message in (("&FCI NORB=2,NELEC=3,MS2=0,\n&END\n", "no integer populations"),
                          ("&FCI NORB=1,NELEC=2.5,MS2=0 /\n", "NELEC as an integer"),
                          ("&FCI NORB=1,NELEC=2.5,NELEC=2,MS2=0 /\n", "NELEC as an integer"),
                          ("NORB=1,NELEC=2,MS2=0 /\n", "&FCI"),
                          ("&FCI NORB=1,NELEC=2,MS2=0,\n" + records, "ends without")):
        path.write_text(text)
        with pytest.raises(ValueError, match=message):
            read_uhf_fcidump(path)


def test_an_fcidump_orbital_energy_record_is_skipped_and_a_record_of_another_form_is_refused(tmp_path):
    # One beta electron in two orbitals with h_beta = diag(-1.25, 0) Ha has the ground energy -1.25 Ha in the
    # subspace of both determinants. A record i 0 0 0 is the energy of spin orbital i, which NECI's reader takes as a
    # Hartree-Fock eigenvalue, not a term of H. With it for the beta orbital (index 2) or the alpha orbital (index 1),
    # every array, the core energy and the projected energy equal those of the file without it. Coupling 0.75
    # between the beta orbitals would move the energy to (-1.25 - sqrt(1.25^2 + 4*0.75^2))/2 = -1.6013 Ha.
    path = tmp_path / "FCIDUMP"
    counts = occupation_counts([CountStratum(setting="s", modes=(0, 1, 2, 3))], [{0b0100: 5, 0b1000: 3}],
                               orbital_basis="two orbitals")
    reads = []
    for orbital_energy in ("", "0.75 2 0 0 0\n", "0.75 1 0 0 0\n"):
        path.write_text("&FCI NORB=2, NELEC=1, MS2=-1 /\n-1.25 2 2 0 0\n" + orbital_energy + "0 0 0 0 0\n")
        read = read_uhf_fcidump(path)
        problem = ActiveSpaceProblem(H=ingest_fermion(uhf_rows(read), num_modes=4), alpha_modes=(0, 1),
                                     beta_modes=(2, 3), n_alpha=0, n_beta=1, spin_orbitals="unrestricted",
                                     orbital_basis="two orbitals", unit="Hartree")
        energy = QSCI(reference=(2,), caps=(2,)).analyze_counts(problem, acquisition=counts).eigenvalue
        reads.append(([getattr(read, name).tolist() for name in ("h_alpha", "h_beta", "aa", "ab", "bb")],
                      read.ecore, read.nelec, energy))
    assert reads[0][0][1] == [[-1.25, 0.0], [0.0, 0.0]] and reads[0][3] == pytest.approx(-1.25, abs=1e-12)
    assert reads[1] == reads[0] and reads[2] == reads[0]
    # Zero names no orbital and an orbital index runs from 1 to 2*NORB = 4. Any other pattern of zeros, such as a
    # leading zero or three orbital indices, and an index outside that range are refused with the record's indices.
    for record, message in (("0 2 0 0", "none of the forms"), ("1 2 3 0", "none of the forms"),
                            ("5 0 0 0", "outside 1 to 2\\*NORB = 4"), ("1 1 -1 -1", "outside 1 to 2\\*NORB = 4")):
        path.write_text(f"&FCI NORB=2, NELEC=1, MS2=-1 /\n0.5 {record}\n")
        with pytest.raises(ValueError, match=rf"record \({record.replace(' ', ',')}\) .*{message}"):
            read_uhf_fcidump(path)


def test_a_candidate_that_no_setting_returned_is_absent_and_a_short_count_total_is_refused():
    # Two settings: s0 returns |a0 b0> (label 5) and |a1 b0> (6), s1 returns 5 and |a1 b1> (10).
    # No setting returned |a0 b1> (9), which an ideal device would have produced.
    strata = [CountStratum(setting=name, modes=(0, 1, 2, 3), shots=50) for name in ("s0", "s1")]
    counts = occupation_counts(strata, [{"0101": 40, "0110": 10}, {"0101": 20, "1010": 30}],
                               orbital_basis="two sites")
    # The caps grow the basis from the reference, so 10 enters through its coupling to 6.
    method = QSCI(reference=(0, 2), caps=(1, 2, 4), candidates="measured", solver="nested")
    unpaired = method.revise(spin_partners="off").analyze_counts(_hubbard(), acquisition=counts)
    # On {5, 6, 10}, (5 - 10)/sqrt(2) decouples at U and (5 + 10)/sqrt(2) couples to 6 through sqrt(2) t,
    # so the lowest eigenvalue is (U - sqrt(U**2 + 8 t**2)) / 2.
    assert unpaired.determinants == [5, 6, 10]
    assert unpaired.eigenvalue == pytest.approx((U - np.sqrt(U * U + 8 * T * T)) / 2, abs=1e-12)
    assert [(row.setting, row.shots, row.distinct) for row in unpaired.settings] == [("s0", 50, 2), ("s1", 50, 2)]
    # Spin-exchange symmetry admits 9 as the partner of the returned 6 on the same counts.
    paired = method.analyze_counts(_hubbard(), acquisition=counts)
    assert paired.determinants == [5, 6, 9, 10] and paired.membership.tolist() == [0, 0, 1, 0]
    assert paired.eigenvalue == pytest.approx(EXACT, abs=1e-12)
    # Counts that do not add up to the shots of their setting are a transport or bookkeeping error.
    with pytest.raises(ValueError, match="add up"):
        occupation_counts(strata[:1], [{"0101": 40, "0110": 9}], orbital_basis="two sites")


def test_the_cap_ceiling_is_a_forecast_and_the_work_bound_counts_every_string_application():
    # H = sum_p n_p on six sites with three electrons of each spin has no off-diagonal string, so the
    # frontier of the reference is empty: R = 1 and E = 6 whatever the cap. Every one of the 400 sector
    # determinants was returned once, so the forecast reaches cap 400 and about 3.8 MB of projected
    # matrix, while the reached sizes fit in 1 MB.
    m = 6
    problem = ActiveSpaceProblem(H=ingest_fermion([(1.0, ((p, 1), (p, 0))) for p in range(2 * m)], num_modes=2 * m),
                                 alpha_modes=tuple(range(m)), beta_modes=tuple(range(m, 2 * m)), n_alpha=3, n_beta=3,
                                 spin_orbitals="restricted", orbital_basis="sites", unit="Hartree")
    halves = [sum(1 << k for k in trio) for trio in combinations(range(m), 3)]
    table = {a | (b << m): 1 for a in halves for b in halves}
    counts = occupation_counts([CountStratum(setting="all", modes=tuple(range(2 * m)), shots=400)], [table],
                               orbital_basis="sites")
    method = QSCI(reference=(0, 1, 2, 6, 7, 8), caps=(400,), max_bytes=1_000_000,
                  candidates="measured", solver="nested")
    result = method.analyze_counts(problem, acquisition=counts)
    assert (result.eigenvalue, result.dimension, result.stop_reason) == (6.0, 1, "frontier_exhausted")
    assert result.plan.reconstruction.max_dimension == 400 and result.plan.reconstruction.workspace_bytes > 1_000_000

    # Two-site model, K = 6 strings, all four determinants returned. Caps (1, 2, 4) apply the strings to
    # the reference (1), then at cap 2 to the frontier sources (1) and the projection (2), at cap 4 to
    # 2 and 4: 10 sources, 60 applications. With core cap 1, residue assembly counts only the six
    # strings of the reference projection. Strings assembly adds 4 * 6 applications on the measured set.
    measured = QSCI(reference=(0, 2), candidates="measured")
    nested = measured.revise(caps=(1, 2, 4), solver="nested").analyze_counts(_hubbard(), acquisition=_counts())
    space = measured.revise(caps=(1,), assembly="residue").analyze_counts(_hubbard(), acquisition=_counts())
    strings = measured.revise(caps=(1,)).analyze_counts(_hubbard(), acquisition=_counts())
    assert space.measured_space.assembly == space.plan.method.assembly == "residue"
    assert strings.measured_space.assembly == strings.plan.method.assembly == "strings"
    for result, applications in ((nested, 60), (space, 6), (strings, 30)):
        (kernel,) = result.plan.construction.kernels
        (law,) = kernel.resource_laws
        assert kernel.invocation_work == law.value == applications and law.interpretation == "upper_bound"
        assert result.plan.reconstruction.string_applications == result.string_applications == applications
        assert sum(event.shots for event in result.data.trace.events) == 0


def test_unequal_alpha_and_beta_mode_counts_are_refused_before_a_shot():
    # The Problem may hold two alpha and one beta orbital; QSCI pairs alpha k with beta k.
    problem = ActiveSpaceProblem(H=ingest_fermion([(0.75, ())], num_modes=3), alpha_modes=(0, 1), beta_modes=(2,),
                                 n_alpha=1, n_beta=1, spin_orbitals="unrestricted", orbital_basis="spin orbitals")
    method = QSCI.from_preparations((ingest_occupation((1, 0, 1), num_qubits=3),), reference=(0, 2),
                                    caps=(1,), spin_partners="off")
    with pytest.raises(ApplicabilityError, match="as many alpha as beta"):
        nwqlib.plan(problem, method=method, shots=8)


def test_a_setting_that_returned_nothing_or_a_zero_h_leaves_the_reference_alone(tmp_path):
    # H = 0.75: the only determinant with a defined energy and no measurement is the reference.
    problem = _hubbard(H=ingest_fermion([(0.75, ())], num_modes=4))
    empty = occupation_counts([CountStratum(setting="empty", modes=(0, 1, 2, 3))], [{5: 0}], orbital_basis="two sites")
    result = QSCI(reference=(0, 2), caps=(1,), spin_partners="off").analyze_counts(problem, acquisition=empty)
    assert (result.determinants, result.eigenvalue, result.membership.tolist()) == ([5], 0.75, [3])
    assert (result.origins.tolist(), result.returned_counts.tolist(), result.pools.returned_shots) == ([16], [0], 0)
    assert [(row.shots, row.distinct) for row in result.settings] == [(0, 0)]
    assert sum(event.shots for event in result.data.trace.events) == 0
    # Declared shots that the returned counts do not reach remain a data error.
    with pytest.raises(ValueError, match="add up"):
        occupation_counts([CountStratum(setting="short", modes=(0, 1, 2, 3), shots=5)], [{5: 0}],
                          orbital_basis="two sites")
    # Shifting the energy origin by -0.75 leaves H = 0 with no string, so both routes forecast zero string
    # applications and the reference energy is 0; the unshifted H is the control.
    zero = _hubbard(H=ingest_fermion([(0.75, ()), (-0.75, ())], num_modes=4))
    assert len(zero.H.fermion_terms()) == 0
    method = QSCI.from_preparations((ingest_occupation((1, 0, 1, 0), num_qubits=4),), reference=(0, 2),
                                    caps=(1, 4), spin_partners="off")
    assert nwqlib.plan(zero, method=method, shots=3).reconstruction.string_applications == 0
    counts = occupation_counts([CountStratum(setting="s", modes=(0, 1, 2, 3))], [{5: 3}], orbital_basis="two sites")
    shifted, control = (method.analyze_counts(h, acquisition=counts) for h in (zero, problem))
    assert (shifted.eigenvalue, shifted.determinants, control.eigenvalue, control.determinants) == (0.0, [5], 0.75, [5])
    assert shifted.plan.reconstruction.string_applications == shifted.string_applications == 0
    assert control.plan.reconstruction.string_applications > 0
    out = _fresh("""
import sys
from nwqlib import load_result
result = load_result(sys.argv[1])
print(result.eigenvalue, result.string_applications, result.plan.reconstruction.string_applications,
      result.determinants, sum(event.shots for event in result.data.trace.events))
""", shifted.save(tmp_path / "zero"))
    assert out.split() == ["0.0", "0", "0", "[5]", "0"]


def test_every_origin_of_a_determinant_is_kept_through_a_fresh_process(tmp_path):
    # Only hops: each spin is a two-site hop with lowest eigenvalue -1, so the four-determinant sector gives -2.
    # The counts return |a0 b0> (label 5, the reference) 8 times and the invalid alpha-only outcome 2 four
    # times. The recovery with beta prior (0, 1) corrects 2 to |a1 b1> (10); 6 and 9 are only products of
    # the retained halves.
    rows = [(-1.0, ((i, 1), (j, 0))) for i, j in ((0, 1), (1, 0), (2, 3), (3, 2))]
    problem = _hubbard(H=ingest_fermion(rows, num_modes=4))
    counts = occupation_counts([CountStratum(setting="s", modes=(0, 1, 2, 3))], [{5: 8, 2: 4}],
                               orbital_basis="two sites")
    rule = SpinStrings(halves="recovered", prior=((0.5, 0.5), (0.0, 1.0)), seed=132)
    result = QSCI(reference=(0, 2), caps=(1, 3, 4), spin_partners="off", candidates=rule, solver="nested").analyze_counts(
        problem, acquisition=counts)
    assert result.determinants == [5, 6, 9, 10] and result.eigenvalue == pytest.approx(-2.0, abs=1e-12)
    assert result.membership.tolist() == [0, 2, 2, 2]
    # 5: returned and reference (1 + 16); 6, 9: recombined (8); 10: recovered (4).
    assert result.origins.tolist() == [17, 8, 8, 4] and result.returned_counts.tolist() == [8, 0, 0, 0]
    expected = dict(measured=1, spin_partner=0, recovered=1, recombined=2, reference=1)
    assert result.origin_counts == expected
    # The recovery keeps each returned row once with its normalized count: 2 (4 of 12 shots) became 10.
    labels, weights = result.recovered_outcomes
    assert dict(zip(labels, weights.tolist())) == pytest.approx({10: 1 / 3, 5: 2 / 3}, rel=1e-15)
    assert result.recovery.algorithm == "nwqlib.algorithms.qsci.recovery 1"
    out = _fresh("""
import sys
from nwqlib import load_result
result = load_result(sys.argv[1])
again = result.analyze()
print(result.origins.tolist(), result.returned_counts.tolist(), again.origins.tolist(),
      sum(event.shots for event in again.data.trace.events), result.recovered_outcomes[0])
""", result.save(tmp_path / "origins"))
    assert out.split() == ["[17,", "8,", "8,", "4]", "[8,", "0,", "0,", "0]", "[17,", "8,", "8,", "4]", "0", "[5,", "10]"]


def test_the_counts_of_a_run_whose_analysis_failed_after_the_shots_are_reanalyzed_without_new_shots(tmp_path):
    # Six-site Hubbard chain, three electrons of each spin, measured from the uniform superposition.
    m = 6
    rows = [(-1.0, ((spin + i + a, 1), (spin + i + 1 - a, 0))) for spin in (0, m) for i in range(m - 1) for a in (0, 1)]
    rows += [(4.0, ((i, 1), (m + i, 1), (m + i, 0), (i, 0))) for i in range(m)]
    problem = ActiveSpaceProblem(H=ingest_fermion(rows, num_modes=2 * m), alpha_modes=tuple(range(m)),
                                 beta_modes=tuple(range(m, 2 * m)), n_alpha=3, n_beta=3, spin_orbitals="restricted",
                                 orbital_basis="sites", unit="Hartree")
    uniform = QuantumCircuit(2 * m)
    uniform.h(range(2 * m))
    terms = problem.H.fermion_terms()
    # Planning checks the action of H and the projection of the reference before any shot.
    method = QSCI.from_preparations((uniform,), reference=(0, 1, 2, 6, 7, 8), candidates="measured",
                                    solver="nested", caps=(1, 4, 16, 32, 64, 128, 256))
    with pytest.raises(ResourceLimitError, match="action"):
        nwqlib.plan(problem, method=method.revise(max_bytes=action_bytes(terms) - 1), shots=4000)
    # 20 kB holds those two and the circuit. The counts carry the selection past 29 determinants,
    # whose projected matrix alone holds 3 * 8 * 29**2 > 20,000 bytes.
    budget = 20_000
    assert max(action_bytes(terms), reference_projection_bytes(terms)) < budget < 3 * 8 * 29 ** 2
    plan = nwqlib.plan(problem, method=method.revise(max_bytes=budget), shots=4000, seed=3)
    prepared = nwqlib.prepare(plan, directory=tmp_path / "run")
    with pytest.raises(ValueError, match="incomplete"):
        run_counts(prepared.run)
    with pytest.raises(ResourceLimitError):
        nwqlib.submit(prepared)
    prepared.run.close()
    with nwqlib.load_run(tmp_path / "run") as run:
        assert run.result is None and [event.shots for event in run.trace.events] == [4000]
        counts, run_id = run_counts(run), run.trace.run_id
    (stratum,) = counts.strata
    info = dict(stratum.provenance)
    assert counts.shots(0) == 4000 and (info["run"], info["requested_shots"]) == (run_id, "4000")
    assert {"attempt", "job", "chunk", "prepared", "target"} <= set(info)
    again = method.analyze_counts(problem, acquisition=counts)
    assert again.dimension >= 29 and sum(event.shots for event in again.data.trace.events) == 0
    assert np.array_equal(again.acquisition.outcomes(0)[1], counts.outcomes(0)[1])


def test_each_chosen_table_of_a_setting_measured_twice_names_its_own_counts_and_analysis(tmp_path):
    """The counts are exported once the first table is chosen, then again after choosing a second table.

    Each export is named by the Run and the attempt chosen for each setting,
    so the two analyses have different Plans even though the Run, Method and
    seed are the same, and each Result belongs to its own Plan only.
    """
    problem = _hubbard()
    state = QuantumCircuit(4)  # mostly |a0 b0>, with a small weight on other determinants
    state.ry(0.28, 1)
    state.cx(1, 0)
    state.x(0)
    state.cry(1.57, 1, 3)
    state.cx(3, 2)
    state.x(2)
    method = QSCI.from_preparations((state,), reference=(0, 2), caps=(1, 2, 3), spin_partners="off",
                                    candidates="measured", solver="nested")
    plan = nwqlib.plan(problem, method=method, shots=64, seed=2026)
    point = plan.resolve(plan.experiments[0].name)
    with Run(plan, directory=tmp_path / "run", progress=False) as run:
        first_table = submit_experiment(prepare_experiment(point, run=run), run=run)
        run.collect(first_table)
        first = run_counts(run)
        assert run_counts(run).reference == first.reference
        second_table = submit_experiment(prepare_experiment(point, run=run), run=run)
        with pytest.raises(ValueError, match="primary=True"):
            run_counts(run)
        run.collect(second_table, primary=True)
        second = run_counts(run)
        final = run.wait()
        assert run.trace.jobs == 2
    assert [dict(c.strata[0].provenance)["attempt"] for c in (first, second)] == [first_table.attempt,
                                                                                    second_table.attempt]
    assert first.reference != second.reference == final.acquisition.reference
    analyses = [method.analyze_counts(problem, acquisition=counts) for counts in (first, second)]
    assert analyses[0].plan.content_id != analyses[1].plan.content_id
    for result, other in (analyses, analyses[::-1]):
        with pytest.raises(ValueError, match="Plan"):
            result.validate_plan(other.plan)
    with nwqlib.load_run(tmp_path / "run", progress=False) as run:
        assert run_counts(run).reference == second.reference


def test_compare_keeps_supplied_preparations_for_complex_hopping():
    # One alpha electron hops with amplitudes ±i, giving energies ±1 Ha.
    # The beta electron occupies mode 2 in both supplied preparations.
    rows = [(1j, ((0, 1), (1, 0))), (-1j, ((1, 1), (0, 0)))]
    problem = ActiveSpaceProblem(H=ingest_fermion(rows, num_modes=4), alpha_modes=(0, 1), beta_modes=(2, 3),
                                 n_alpha=1, n_beta=1, spin_orbitals="restricted", orbital_basis="two sites", unit="Ha")
    preparations = []
    for alpha in (0, 1):
        circuit = QuantumCircuit(4)
        circuit.x([alpha, 2])
        preparations.append(circuit)
    guided = QSCI(reference=(0, 2))
    supplied = QSCI.from_preparations(preparations, reference=(0, 2))
    unavailable, available = compare(problem, methods=(guided, supplied), shots=4, seed=5).rows
    assert unavailable.plan is None and unavailable.reason and not unavailable.resource_limited
    assert available.plan is not None
    result = solve(available, progress=False)
    assert result.eigenvalue == pytest.approx(-1., abs=1e-13, rel=0)
    assert result.pools.sector_shots == result.pools.returned_shots == 8
