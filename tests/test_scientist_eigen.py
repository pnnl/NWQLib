"""Independent two-qubit eigenvalue witnesses on the selected public Method path."""

import math

import nwqlib
import numpy as np
import pytest
from nwqlib.core.planning import Plan, RandomStreams
from nwqlib.problems.records import Eigenproblem
from nwqlib.algorithms.lanczos import Lanczos, SensitivitySampling
from nwqlib.algorithms.gcim.fixed_basis import FixedGCIM
from nwqlib._prepared_execution import Run


def test_explicit_trial_subspace_uses_the_original_coordinates_and_excludes_full_spectrum_methods():
    from nwqlib.algorithms import ApplicabilityError, RFE
    from nwqlib.algorithms.gcim import FixedGCIMBasis
    from nwqlib.problems import state_input

    v = [2., 1., 0.]
    basis = FixedGCIMBasis(preparations=(state_input(v).preparation,))
    problem = Eigenproblem(A=np.diag([0., 1., 2.]), subspace=basis.reference)
    for mode in ("classical", "quantum"):
        result = nwqlib.solve(problem, method=FixedGCIM(basis=(v,)), execution=mode, seed=7)
        assert result.eigenvalue == pytest.approx(1/5)
        for method in (FixedGCIM(basis=([1., 0., 0.],)), RFE(initial_state=v)):
            with pytest.raises(ApplicabilityError, match="subspace"):
                nwqlib.plan(problem, method=method, execution=mode, seed=7)


def execute(problem, method, mode="quantum", shots=None):
    plan = method.plan(
        problem, output=problem.default_output(), execution=mode, shots=shots, rng=RandomStreams(4)
    )
    assert type(plan) is Plan and plan.problem is problem and plan.method is method
    assert sum(int(register.width) for register in plan.construction.program.registers) <= 13
    run = Run(plan)
    method.prepare(plan, run=run)
    result = method.execute(plan, run=run)
    return result, run


def test_same_target_different_initialization():
    p = Eigenproblem(A=[[1, 1], [1, 1]])
    for method in (
        Lanczos(initial_state=[1, 0], krylov_dimension=2),
        FixedGCIM(basis=([1, 1], [1, -1])),
    ):
        result, run = execute(p, method, "quantum")
        assert result.eigenvalue == pytest.approx(0, abs=1e-12, rel=0)
        assert not all(e.execution == "host_kernel" for e in run.trace.events)
        again = result.analyze(overlap_cutoff=1e-9)
        assert again.data is result.data and again.plan is result.plan
        assert again.eigenvalue == pytest.approx(result.eigenvalue, abs=1e-12, rel=0)
        assert len(run.trace.events) == len(result.data.trace.events)


def test_original_dimension_padding_and_raw_chebyshev_gram():
    problem = Eigenproblem(A=np.diag([0.0, 1.0, 2.0]))
    result, _ = execute(problem, Lanczos(initial_state=[1, 1, 1], krylov_dimension=3), "classical")
    assert result.eigenvalue == pytest.approx(0, abs=2e-12, rel=0)
    assert result.overlap[1][1] != pytest.approx(1, abs=1e-8, rel=0)
    assert result.plan.problem.dimension == 3
    with pytest.raises(ValueError, match="original problem dimension"):
        Lanczos(krylov_dimension=4).plan(
            problem,
            output=problem.default_output(),
            execution="quantum",
            shots=None,
            rng=RandomStreams(1),
        )


def test_sensitivity_actual_population_and_no_reacquisition(monkeypatch):
    method = Lanczos(
        initial_state=[1, 0],
        krylov_dimension=2,
        sampling=SensitivitySampling(total_shots=100, pilot_fraction=0.2),
    )
    result, run = execute(Eigenproblem(A=[[1, 1], [1, 1]]), method)
    assert len(run.trace.events) == 4
    assert sum(event.shots for event in run.trace.events) == 100
    assert len(result.contribution_ids) == 2
    old_state = run.rng.snapshot()
    again = method.execute(result.plan, run=run)
    assert run.rng.snapshot() == old_state and len(run.trace.events) == 4
    assert result.eigenvalue is not None
    assert again.eigenvalue == result.eigenvalue
    assert run.wait() is result
    assert result.cutoff_source == "empirical_gram_rms"
    strict = result.analyze(cutoff_policy="confidence", overlap_fail_prob=.1)
    rec = result.plan.reconstruction
    counts = [stat.shots for degree, stat in strict.statistics if degree < 2*rec.krylov_dimension-1]
    expected = 2*rec.krylov_dimension*np.sqrt(2*np.log(2*len(counts)/.1)/min(counts))
    assert strict.cutoff == pytest.approx(expected, rel=2e-15)
    assert strict.analysis_failure_probability == .1 and strict.cutoff_source == "hoeffding_gram_bound"
    # The guide's default regularization max(1e-12, noise_multiplier*RMS) at a changed multiplier.
    looser = result.analyze(noise_multiplier=3.)
    assert looser.analysis_noise_multiplier == 3. and looser.cutoff_source == "empirical_gram_rms"
    assert looser.cutoff == max(1e-12, 3.*result.empirical_gram_noise_frobenius_rms)
    with pytest.raises(ValueError, match="accepts overlap_cutoff, cutoff_policy, noise_multiplier and overlap_fail_prob"):
        result.analyze(overlap_cutoff_policy="confidence")
    # A NumPy real cutoff keeps its exact binary32 value, None keeps the policy's choice, and a boolean is
    # refused before the analysis reads any data. A copy made with revise has no Plan to reanalyze.
    assert result.analyze(overlap_cutoff=np.float32(.1)).analysis_cutoff == float(np.float32(.1)) != .1
    # The summary shows the cutoff that a completed solve applied, chosen by the policy or set by the caller.
    # The confidence cutoff here leaves no solve, so that summary names no cutoff.
    for analyzed in (result, result.analyze(overlap_cutoff=.1)):
        assert f"Overlap cutoff {analyzed._scalar_text(analyzed.cutoff)} ({analyzed.cutoff_source})" in str(analyzed)
    assert strict.failure and strict.kept_rank is None and "Overlap cutoff" not in str(strict)
    # SensitivitySampling plans quantum counts from total_shots. The guide's classical comparison drops it.
    problem = Eigenproblem(A=[[1, 1], [1, 1]])
    with pytest.raises(ValueError, match=r"execution='classical'.*method\.revise\(sampling=None\)"):
        nwqlib.plan(problem, method=method, execution="classical", seed=7)
    with pytest.raises(ValueError, match="conflicts with shots"):
        nwqlib.plan(problem, method=method, shots=8, seed=7)
    assert nwqlib.plan(problem, method=method.revise(sampling=None), execution="classical", seed=7).shots is None
    assert result.analyze(overlap_cutoff=None).cutoff == result.cutoff
    with monkeypatch.context() as patch, pytest.raises(ValueError, match="overlap_cutoff must be a finite real number"):
        patch.setattr(type(method), "statistics", lambda *a, **k: pytest.fail("a refused cutoff read data"))
        result.analyze(overlap_cutoff=True)
    with pytest.raises(ValueError, match=r"result\.revise\(\.\.\.\).*Call analyze on the Result that solve"):
        result.revise().analyze()
    assert run.rng.snapshot() == old_state and len(run.trace.events) == 4
    from nwqlib.algorithms.lanczos import numerical
    monkeypatch.setattr(numerical, "_projected_matrices",
                        lambda *a, **k: pytest.fail("cutoff validation rebuilt a matrix"))
    strict.validate_plan(result.plan)
    with pytest.raises(ValueError, match="cutoff"):
        strict.revise(cutoff=strict.cutoff*1.01).validate_plan(result.plan)


def test_saved_sampled_lanczos_result_reanalyzes_with_its_shot_counts(tmp_path):
    """A reloaded sampled Result gives the original Ritz values under changed cutoff criteria.

    The confidence cutoff 2 m sqrt(2 log(2 r/delta)/n_min) (Hoeffding, see
    the Lanczos guide) reads the shot counts of the r = 2m - 2 = 2 sampled Gram
    moments, so it reveals counts lost or changed by saving.
    """
    import nwqlib
    from nwqlib.operators import ingest_pauli

    problem = Eigenproblem(A=ingest_pauli((("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)), num_qubits=2))
    result = nwqlib.solve(nwqlib.plan(problem, method=Lanczos(initial_state=[1, 0, 0, 0], krylov_dimension=2),
                                      shots=4096, seed=7))
    loaded = nwqlib.load_result(result.save(tmp_path / "sampled"))
    counts = [stat.shots for degree, stat in loaded.statistics if degree < 3]
    assert counts == [4096, 4096]
    delta = 0.05
    for criterion in (dict(cutoff_policy="confidence", overlap_fail_prob=delta),
                      dict(overlap_cutoff=1e-9), dict()):
        original, reopened = result.analyze(**criterion), loaded.analyze(**criterion)
        assert (reopened.eigenvalue, reopened.kept_rank, reopened.cutoff) == (
            original.eigenvalue, original.kept_rank, original.cutoff)
    strict = loaded.analyze(cutoff_policy="confidence", overlap_fail_prob=delta)
    # Machine precision: the same closed form evaluated in binary64.
    assert strict.cutoff == pytest.approx(2*2*np.sqrt(2*np.log(2*2/delta)/4096), rel=2e-15)


# Projected analysis bytes of numerical.reconstruct at krylov_dimension m=2.
ANALYSIS_BYTES = 512 * 2 * 2 + 128 * 2


def test_lanczos_plan_admits_projected_analysis_before_acquisition():
    """The projected analysis runs after every moment is acquired, but its bytes depend only on m.

    One byte below them stops plan(), so no Run and no acquisition exist. At
    the bound the analysis admission passes and planning stops at the fixed
    65,536-byte allowance of the Pauli census or the Gershgorin frame
    (ENGINEERING_CONSTANTS "Chebyshev Lanczos defaults" and "Eigen input
    conversion and classical preparation"), so the run completes under the
    default byte limit.
    """
    problem = Eigenproblem(A=[[1, 1], [1, 1]])

    def plan_method(max_bytes):
        method = Lanczos(initial_state=[1, 0], krylov_dimension=2, max_bytes=max_bytes)
        return method.plan(
            problem, output=problem.default_output(), execution="quantum", shots=None, rng=RandomStreams(4)
        )

    with pytest.raises(ValueError, match=f"Lanczos projected analysis needs about {ANALYSIS_BYTES} bytes"):
        plan_method(ANALYSIS_BYTES - 1)
    with pytest.raises(ValueError, match="Lanczos Pauli census|Gershgorin frame workspace"):
        plan_method(ANALYSIS_BYTES)
    result, run = execute(problem, Lanczos(initial_state=[1, 0], krylov_dimension=2), "quantum", None)
    assert result.eigenvalue is not None
    assert len(run.trace.events) == len(result.plan.experiments)


def test_classical_recurrence_is_checked_once_at_planning():
    """A classical Lanczos Plan is refused at planning when its recurrence exceeds a limit, and runs at the limit.

    For H = Z_0 + 0.5 X_1 + 0.25 Z_0 Z_1 on 12 qubits from |0...0> with
    three Krylov directions, the bytes and products of the reference and the
    Chebyshev recurrence on 4,096 amplitudes are known before any Run and
    exceed the other planning checks. Half the bytes or half the products
    refuses the Plan, and Plans at exactly those limits run. From |0...0>
    the trial space holds |0...0> and qubit 1 flipped, where H is
    [[1.25, 0.5], [0.5, 0.75]], so the projected value is 1 - sqrt(0.3125).
    """
    from nwqlib.operators import ingest_pauli
    from nwqlib.problems import ingest_occupation

    n = 12
    terms = (("I" * (n - 1) + "Z", 1.0), ("I" * (n - 2) + "XI", 0.5), ("I" * (n - 2) + "ZZ", 0.25))
    problem = Eigenproblem(A=ingest_pauli(terms, num_qubits=n))

    def plan(**limits):
        method = Lanczos(initial_state=ingest_occupation("0" * n, num_qubits=n), krylov_dimension=3, **limits)
        return method.plan(problem, output=problem.default_output(), execution="classical", shots=None,
                           rng=RandomStreams(4))

    free = plan()
    need_bytes, need_work = free.method._classical_requirements(free._native["operator"], free._native["reference"],
                                                                free.reconstruction)
    with pytest.raises(ValueError, match=f"classical Chebyshev preparation and recurrence needs about {need_bytes}"):
        plan(max_bytes=need_bytes // 2)
    with pytest.raises(ValueError, match=rf"require {need_work} classical products, above "
                                         rf"max_products={need_work // 2}\. Raise max_products "
                                         rf"to at least {need_work} or set it to None\."):
        plan(max_products=need_work // 2)
    for limits in ({"max_bytes": need_bytes}, {"max_products": need_work}):
        result = Run(plan(**limits)).wait(timeout=30, poll_interval=0)
        assert result.eigenvalue == pytest.approx(1 - np.sqrt(0.3125), abs=1e-12, rel=0)


def test_a_setting_field_accepts_and_refuses_the_values_of_its_reanalysis():
    """The constructor fields that `result.analyze(...)` also accepts as settings take what the reanalysis takes.

    The four Methods' `overlap_cutoff` and Lanczos's `noise_multiplier` and
    `overlap_fail_prob` keep the exact binary64 value of a NumPy float32 and
    refuse a Python and a NumPy boolean, as the reanalysis does, where
    the shared Real field type made `numpy.bool_(True)` the number 1.0.
    """
    from nwqlib.algorithms import ADAPT, QFD
    from nwqlib.operators import ingest_pauli
    from nwqlib.problems import ingest_product

    fields = (
        (FixedGCIM, dict(basis=([1, 0],)), "overlap_cutoff"),
        (QFD, dict(initial_state=ingest_product([[1, 0]]), time_step=.3, powers=(0, 1)), "overlap_cutoff"),
        (ADAPT, dict(initial_state=[1, 1], pool=(ingest_pauli((("Y", 1j),), num_qubits=1),)), "overlap_cutoff"),
        *((Lanczos, dict(initial_state=[1, 0], krylov_dimension=2), name)
          for name in ("overlap_cutoff", "noise_multiplier", "overlap_fail_prob")),
    )
    for method_type, required, name in fields:
        assert getattr(method_type(**required, **{name: np.float32(.1)}), name) == float(np.float32(.1)) != .1
        for flag in (True, np.bool_(True)):
            with pytest.raises(ValueError, match=name):
                method_type(**required, **{name: flag})


def test_adapt_commutator_actual_decision_and_reanalysis():
    from nwqlib.algorithms.gcim.adapt import ADAPT
    from nwqlib.operators import ingest_pauli
    from nwqlib.algorithms.gcim.adapt_verification import AdaptVerificationOptions

    p = Eigenproblem(A=[[1.0, 0], [0, -1.0]])
    method = ADAPT(initial_state=[1, 1], pool=(ingest_pauli((("Y", 1j),), num_qubits=1),))
    plan = method.plan(
        p, output=p.default_output(), execution="quantum", shots=None, rng=RandomStreams(3)
    )
    from test_adapt_primary import commutator_rows

    assert commutator_rows(plan, 0) == (("X", 2.0),)
    run = Run(plan)
    method.prepare(plan, run=run)
    assert not run.trace.events
    result = method.execute(plan, run=run)
    assert result.eigenvalue == pytest.approx(-1, abs=3e-12, rel=0)
    assert result.history[0].gradient_norm == pytest.approx(2, abs=1e-12, rel=0)
    assert result.selected == (0,) and result.stop_reason == "pool_exhausted"
    changed = result.analyze(overlap_cutoff=1e-8)
    assert changed.history == result.history and changed.data is result.data
    # A NumPy real keeps its exact value, and a boolean is refused before the saved observations are read.
    assert result.analyze(overlap_cutoff=np.float32(1e-8)).history == result.history
    from nwqlib.algorithms.gcim import adapt_acquisition

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(adapt_acquisition, "_matched_query_chunks", lambda *a, **k: pytest.fail("a refused cutoff read data"))
        for flag in (True, np.bool_(True)):
            with pytest.raises(ValueError, match="overlap_cutoff"):
                result.analyze(overlap_cutoff=flag)
    receipt, facts = result.verify(
        checks=AdaptVerificationOptions(name="residual", comparisons=("residual",))
    )
    metric = next(f for f in facts if f.fact.quantity == "residual.residual_norm")
    assert metric.fact.value.value < 1e-11
    assert receipt.result_id == result.content_id


def test_saved_eigen_results_restore_selection_without_analysis(tmp_path, monkeypatch):
    from nwqlib.saved_evidence import load_result
    from nwqlib.algorithms.gcim.adapt import ADAPT
    from nwqlib.operators import ingest_pauli

    p = Eigenproblem(A=[[1.0, 0.3], [0.3, -1.0]])
    methods = (
        Lanczos(initial_state=[1, 0], krylov_dimension=2),
        FixedGCIM(basis=([1, 0], [0, 1])),
        ADAPT(initial_state=[1, 1], pool=(ingest_pauli((("Y", 1j),), num_qubits=1),)),
    )
    for index, method in enumerate(methods):
        plan = method.plan(
            p, output=p.default_output(), execution="classical", shots=None, rng=RandomStreams(3)
        )
        run = Run(plan)
        result = method.execute(plan, run=run)
        location = tmp_path / str(index)
        result.save(location)

        def forbidden(*args, **kwargs):
            raise AssertionError("loading reanalyzed or replanned scientific data")

        with monkeypatch.context() as patch:
            patch.setattr(type(method), "analyze", forbidden)
            patch.setattr(type(method), "plan", forbidden)
            loaded = load_result(location, method=type(method))
        assert loaded.content_id == result.content_id and loaded.plan.content_id == plan.content_id
        assert loaded.analyze(overlap_cutoff=1e-9).eigenvalue == pytest.approx(
            result.eigenvalue, abs=2e-12, rel=0
        )


def test_interrupted_analysis_retry_keeps_physical_population_and_rng(monkeypatch):
    """Explicit analysis recovery adds one analysis attempt while preserving acquired populations
    and the RNG trajectory.
    """
    from nwqlib.algorithms.lanczos import workflow as owner

    function = "_sensitivity_weights"
    method = Lanczos(
        initial_state=[1, 0],
        krylov_dimension=2,
        sampling=SensitivitySampling(total_shots=100, pilot_fraction=0.2),
    )
    problem = Eigenproblem(A=[[1.0, 1], [1, 1.0]])
    plan = method.plan(
        problem,
        output=problem.default_output(),
        execution="quantum",
        shots=None,
        rng=RandomStreams(31),
    )
    control = Run(plan)
    expected = control.wait(timeout=5, poll_interval=0)
    run = Run(plan)
    original = getattr(owner, function)
    calls = []

    def interrupted(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("injected interrupted analysis")

    monkeypatch.setattr(owner, function, interrupted)
    with pytest.raises(RuntimeError, match="injected interrupted analysis"):
        run.resume()
    acquired = tuple(e.attempt for e in run.trace.events)
    before = run.rng.snapshot()
    with pytest.raises(RuntimeError, match="interrupted"):
        run.resume()
    assert calls == [1] and run.rng.snapshot() == before
    monkeypatch.setattr(owner, function, original)
    run.resume(reanalyze=True)
    actual = run.wait(timeout=5, poll_interval=0)
    assert expected.eigenvalue is not None
    assert actual.eigenvalue == expected.eigenvalue
    assert len(run.trace.events) == len(control.trace.events)
    assert sum(e.shots for e in run.trace.events) == sum(e.shots for e in control.trace.events)
    assert run.rng.snapshot() == control.rng.snapshot()
    assert set(acquired) <= set(e.attempt for e in run.trace.events)
    assert (
        run.checkpoint_state["analysis_attempts"]
        == control.checkpoint_state["analysis_attempts"] + 1
    )
    assert len(run.checkpoint_state["analysis_retries"]) == 1
    with pytest.raises(ValueError, match="result.analyze"):
        run.resume(reanalyze=True)


@pytest.mark.parametrize("storage", ["dense", "pauli"])
def test_original_matvec_affine_frame_and_saved_ritz(storage, monkeypatch, tmp_path):
    from nwqlib.operators import ingest_pauli
    from nwqlib.algorithms import _eigen_inputs
    from nwqlib.saved_evidence import load_result

    # A²=2.09 I gives an independent spectrum. |0>, A|0> span C²;
    # Gershgorin and Pauli L1 frames have different raw moments but same Ritz roots.
    matrix = np.array([[0.3, 1 - 1j], [1 + 1j, -0.3]])
    inputs = {
        "dense": matrix,
        "pauli": ingest_pauli((("X", 1), ("Y", 1), ("Z", 0.3)), num_qubits=1),
    }
    monkeypatch.setattr(
        _eigen_inputs, "pauli_coefficient_masks", lambda *a: pytest.fail("implicit conversion")
    )
    problem = Eigenproblem(A=inputs[storage])
    result, run = execute(
        problem,
        Lanczos(initial_state=[1, 0], krylov_dimension=2, overlap_cutoff=1e-14),
        "classical",
    )
    assert result.kept_rank == 2
    np.testing.assert_allclose(
        result.eigenvalues, [-np.sqrt(2.09), np.sqrt(2.09)], rtol=0, atol=2e-12
    )
    rec = result.plan.reconstruction
    assert rec.operator == problem.A.reference
    expected_alpha = 2.3 if storage == "pauli" else 0.3 + np.sqrt(2)
    assert rec.alpha == pytest.approx(expected_alpha, rel=2e-14, abs=0)
    assert result.moments[1] == pytest.approx(0.3 / expected_alpha, rel=2e-14, abs=0)
    assert result.plan._native["reference"].basis.dimension == 2
    result.save(tmp_path / storage)
    loaded = load_result(tmp_path / storage, method=Lanczos)
    assert loaded.plan.reconstruction == rec
    assert loaded.analyze(overlap_cutoff=1e-14).eigenvalue == pytest.approx(
        -np.sqrt(2.09), rel=0, abs=2e-12
    )
    run.close()


def test_sparse_three_dimensional_adapt_preserves_embedding(monkeypatch):
    from scipy.sparse import csr_matrix, csc_matrix
    from nwqlib.algorithms.gcim import ADAPT
    from nwqlib.algorithms import _eigen_inputs

    a = np.diag([1.0, -1.0, 2.0])
    generator = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    for sparse in (csr_matrix, csc_matrix):
        monkeypatch.setattr(sparse, "toarray", lambda *a, **k: pytest.fail("sparse densification"))
        method = ADAPT(
            initial_state=[1, 1, 0],
            pool=(sparse(generator),),
            input_conversion="dense_pauli",
            max_iterations=1,
        )
        result, run = execute(Eigenproblem(A=sparse(a)), method, "classical")
        assert result.eigenvalue == pytest.approx(-1, rel=0, abs=3e-12)
        assert result.plan.problem.dimension == 3
        assert result.plan._native["inputs"].hamiltonian.reference.representation in ("csr", "csc")
        assert result.plan._native["reference"].basis.dimension == 4
        run.close()
    # Exact zero pruning cannot become a coefficient cutoff.
    x, z, coefficients = _eigen_inputs.pauli_coefficient_masks(np.array([[0.0, 1e-30], [1e-30, 0.0]]),
                                                               max_bytes=None)
    assert (x.tolist(), z.tolist(), coefficients.tolist()) == ([[1]], [[0]], [1e-30])


def test_dense_custom_adapt_generator_keeps_the_record_of_its_projected_labels(monkeypatch):
    """A dense custom ADAPT generator is projected on its packed words and keeps the label route's records.

    The expected member projects the labels of ``pauli_coefficients`` with
    ``_project_terms`` and ingests them: the stored terms, the processed
    operator and the symmetry evidence agree, for a generator with Y terms
    and a small Hermitian part removed by the projection. A term with a
    negative imaginary coefficient has a negative-zero real part, which the
    member record keeps and the processed operator's content hash does not.
    Planning sums no identical words, since the generator's words are
    distinct.
    """
    import nwqlib
    from nwqlib.algorithms.gcim import ADAPT
    from nwqlib.algorithms._eigen_inputs import dense_pauli_matrix
    from nwqlib.algorithms.gcim.adapt_inputs import _project_terms
    from nwqlib.algorithms.gcim.adapt_records import AdaptSymmetry
    from nwqlib.core.records import Complex128
    from nwqlib.operators import ingest_dense, ingest_pauli, inputs
    from nwqlib.operators._pauli import pauli_coefficients

    rng = np.random.default_rng(11)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    hermitian = rng.normal(size=(4, 4))
    generator = ingest_dense((a - a.conj().T) + 1e-13 * (hermitian + hermitian.T))
    method = ADAPT(initial_state=[1, 0, 0, 0], pool=(generator,), input_conversion="dense_pauli",
                   max_iterations=1, symmetry_tol=1e-10)
    monkeypatch.setattr(inputs, "_coalesced_input", lambda table: pytest.fail("distinct words summed again"))
    plan = nwqlib.plan(Eigenproblem(A=ingest_dense(np.diag([1.0, -1.0, 0.5, 2.0]))), method=method,
                       execution="classical", seed=3)
    member = plan._native["inputs"].members[0]
    monkeypatch.undo()
    matrix = dense_pauli_matrix(generator, input_conversion="dense_pauli", max_bytes=None)
    rows, evidence = _project_terms(pauli_coefficients(matrix), antihermitian=True, tolerance=1e-10, qubits=2)
    assert any("Y" in label for label, _ in rows) and evidence["correction_applied"]
    assert any(c.imag < 0 and math.copysign(1.0, c.real) < 0 for _, c in rows)
    assert member.terms == tuple((label, Complex128(real=c.real, imag=c.imag)) for label, c in rows)
    assert member.processed_input == ingest_pauli(rows, num_qubits=2).reference
    assert member.symmetry == AdaptSymmetry(**evidence)


@pytest.mark.parametrize("d", [5, 8])
def test_dense_pauli_conversion_ingests_masks_with_the_operator_of_its_labels(d):
    """Converting a dense Hermitian matrix through packed masks gives the operator of its labels.

    A random complex Hermitian d-by-d matrix, padded to 8 with its mean
    diagonal for d = 5, is converted with ``dense_pauli``. The operator has
    the content hash and the terms of ingesting the labelled block
    transform, Y terms and their signs included. The transform's words are
    distinct, so the conversion sums no identical words.
    """
    from nwqlib.algorithms._eigen_inputs import dense_pauli_matrix, eigen_operator
    from nwqlib.operators import ingest_dense, ingest_pauli, inputs
    from nwqlib.operators._pauli import pauli_coefficients

    rng = np.random.default_rng(d)
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    problem = Eigenproblem(A=ingest_dense(a + a.conj().T))
    with pytest.MonkeyPatch.context() as guard:
        guard.setattr(inputs, "_coalesced_input", lambda table: pytest.fail("distinct words summed again"))
        operator = eigen_operator(problem, problem.default_output(), input_conversion="dense_pauli")
    matrix = dense_pauli_matrix(problem.A, input_conversion="dense_pauli", max_bytes=None, padding="mean")
    labels = pauli_coefficients(matrix)
    expected = ingest_pauli(((label, c.real) for label, c in labels), num_qubits=3)
    assert any("Y" in label for label, _ in labels)
    assert operator.reference == expected.reference
    assert operator.pauli_terms().labels() == expected.pauli_terms().labels()


def test_dense_pauli_conversion_checks_the_transform_then_the_packed_words():
    """The conversion bytes are the transform's 64*D**2, then 32*D**2 + 64*R once R words are known.

    A single-Z dense Hamiltonian on 6 qubits has R = 1, so the transform
    binds: the public quantum Lanczos Plan is built at 64*D**2 bytes and
    refused one byte below. A random dense Hermitian matrix on 3 qubits has
    R = D**2 words, so packing them binds above the transform. R comes from
    the labelled block transform.
    """
    import nwqlib
    from nwqlib.operators import ingest_dense
    from nwqlib.operators._pauli import pauli_coefficient_masks, pauli_coefficients
    from nwqlib.problems import ingest_occupation

    q = 6
    d = 1 << q
    problem = Eigenproblem(A=ingest_dense(np.diag(np.tile([1.0, -1.0], d // 2))))
    state = ingest_occupation("0" * q, num_qubits=q)

    def build(cap):
        return nwqlib.plan(problem, method=Lanczos(initial_state=state, krylov_dimension=2,
                                                   input_conversion="dense_pauli", max_bytes=cap),
                           execution="quantum", seed=6)

    build(64 * d * d)
    with pytest.raises(ValueError, match="eigenvalue Pauli conversion"):
        build(64 * d * d - 1)

    rng = np.random.default_rng(3)
    a = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    matrix = a + a.conj().T
    words = len(pauli_coefficients(matrix))
    need = 32 * 8 * 8 + 64 * words
    assert words == 64 and need > 64 * 8 * 8
    x, z, coefficients = pauli_coefficient_masks(matrix, max_bytes=need)
    assert len(coefficients) == words
    with pytest.raises(ValueError, match="Pauli mask packing"):
        pauli_coefficient_masks(matrix, max_bytes=need - 1)


def test_supplied_preparation_products_and_declared_alias_preservation(monkeypatch):
    from qiskit import QuantumCircuit
    from test_gcim_native_preparations import reference_kwargs
    from nwqlib.algorithms._eigen_inputs import preparation_requirements
    from nwqlib.algorithms.lanczos import method as lanczos_method

    circuit = QuantumCircuit(1)
    circuit.h(0)
    seed = reference_kwargs(circuit)["reference"]
    assert preparation_requirements(seed)[1] == 4  # 2 amplitudes x 2 gate columns.
    problem = Eigenproblem(A=[[1.0, 0.0], [0.0, -1.0]])
    method = Lanczos(initial_state=seed, krylov_dimension=2)
    plan = method.plan(
        problem,
        output=problem.default_output(),
        execution="classical",
        shots=None,
        rng=RandomStreams(4),
    )
    _, work = method._classical_requirements(problem.A, seed, plan.reconstruction)
    with monkeypatch.context() as guard:
        guard.setattr(
            lanczos_method, "state_direction", lambda *a, **k: pytest.fail("early simulation")
        )
        with pytest.raises(ValueError, match="max_products"):
            execute(problem, method.revise(max_products=work - 1), "classical")
    result, run = execute(problem, method.revise(max_products=work), "classical")
    assert result.eigenvalue == pytest.approx(-1.0, rel=0, abs=2e-12)
    run.close()
    # The same declared InputRef does not establish two distinct circuits equal.
    other = QuantumCircuit(1)
    other.x(0)
    other_seed = reference_kwargs(other)["reference"]
    result, run = execute(problem, FixedGCIM(basis=(seed, other_seed)), "classical")
    assert result.pencil.kept_rank == 2
    assert result.eigenvalue == pytest.approx(-1.0, rel=0, abs=2e-12)
    run.close()
    composite = QuantumCircuit(1)
    composite.append(circuit.to_gate(), [0])
    assert preparation_requirements(reference_kwargs(composite)["reference"])[1] is None
    from qiskit.circuit import Gate

    named = QuantumCircuit(1)
    custom = Gate("h", 1, [])
    custom.definition = circuit
    named.append(custom, [0])
    assert preparation_requirements(reference_kwargs(named)["reference"])[1] is None


def test_matrix_energy_shift_preserves_original_input_relation(monkeypatch, tmp_path):
    from scipy.sparse import csr_matrix, csc_matrix
    from nwqlib.evidence.energy_shift import EnergyShiftOptions
    from nwqlib.saved_evidence import load_result
    from nwqlib.algorithms import _eigen_inputs

    # Binary-exact diagonal shift and complex off-diagonal preservation.
    matrix = np.array([[1.0, 0.25 + 0.5j], [0.25 - 0.5j, -1.0]])
    for index, storage in enumerate((np.array, csr_matrix, csc_matrix)):
        method = Lanczos(initial_state=[1, 0], krylov_dimension=2, overlap_cutoff=1e-14)
        first, first_run = execute(Eigenproblem(A=storage(matrix)), method, "classical")
        second, second_run = execute(
            Eigenproblem(A=storage(matrix + 2 * np.eye(2))), method, "classical"
        )
        assert first.plan.reconstruction.center != second.plan.reconstruction.center
        # No default endpoint table is cached in either solve.
        assert "matrix_entries" not in first.plan._native
        location = second.save(tmp_path / str(index))
        second = load_result(location, method=Lanczos)

        def forbidden(*args, **kwargs):
            pytest.fail("explicit input relation triggered new science")

        with monkeypatch.context() as guard:
            guard.setattr(_eigen_inputs, "pauli_coefficient_masks", forbidden)
            guard.setattr(np.linalg, "eigh", forbidden)
            guard.setattr(np.linalg, "eigvalsh", forbidden)
            options = EnergyShiftOptions.for_result(first, name="shift", shift=2.0, tolerance=2e-12)
            assert options.relation == "matrix_entries"
            # A dense input with no zero entry keeps all entries without coordinates.
            assert options.baseline.table == ("dense_matrix" if storage is np.array else "matrix_entries")
            options = EnergyShiftOptions.model_validate_json(options.model_dump_json())
            receipt, facts = second.verify(checks=options)
        assert receipt.result_id == second.content_id
        value = facts[0].fact.value
        assert value.numerator / value.denominator < 2e-12
        # Same spectrum is insufficient: the exact original input relation must hold.
        changed = matrix + 2 * np.eye(2)
        changed[0, 1] *= -1
        changed[1, 0] *= -1
        wrong, wrong_run = execute(Eigenproblem(A=storage(changed)), method, "classical")
        with pytest.raises(ValueError, match="exact H\\+cI relation"):
            wrong.verify(checks=options)
        for run in (first_run, second_run, wrong_run):
            run.close()
    # Original 3D and implicit sparse diagonal zeros participate as coordinates,
    # including FixedGCIM's same explicit endpoint consumer.
    first, run1 = execute(
        Eigenproblem(A=csr_matrix(np.diag([0.0, 1.0, 2.0]))),
        FixedGCIM(basis=([1, 0, 0],)),
        "classical",
    )
    second, run2 = execute(
        Eigenproblem(A=csc_matrix(np.diag([2.0, 3.0, 4.0]))),
        FixedGCIM(basis=([1, 0, 0],)),
        "classical",
    )
    options = EnergyShiftOptions.for_result(
        first, name="three-dimensional", shift=2.0, tolerance=0.0
    )
    _, facts = second.verify(checks=options)
    assert facts[0].fact.value.numerator == 0
    run1.close()
    run2.close()


def test_a_quantum_energy_shift_compares_the_entries_of_the_original_matrices(tmp_path):
    """Quantum execution measures a Pauli form of each matrix, and the shift check still compares the given entries.

    Exact rational arithmetic on the binary64 entries decides each case, each shift being 1/2: in diag(1, .1) the
    second entry becomes fl(.6), and fl(.6) - fl(.1) - 1/2 = -2**-55, so the relation fails. Both entries of
    diag(1.25, .51) shift exactly, although the Pauli identity coefficient fl((a + b)/2) of the two matrices then
    differs by 1/2 - 2**-53, so the same relation between Pauli inputs that the caller converted fails. The
    three-dimensional matrix has three coordinates, not the four of its padded Pauli form, and its baseline is
    dense and its shifted target CSC. Each shifted Result is saved and loaded before the check.
    """
    from fractions import Fraction
    from scipy.sparse import csc_matrix
    from nwqlib.evidence.energy_shift import EnergyShiftOptions
    from nwqlib.operators import ingest_pauli

    def converted(a, b):
        return ingest_pauli((("I", (a + b) / 2), ("Z", (a - b) / 2)), num_qubits=1)

    cases = (([1.0, 0.1], False), ([1.25, 0.51], True), ([0.0, 1.0, 2.0], True))
    for index, (diagonal, holds) in enumerate(cases):
        assert all(Fraction(value + .5) - Fraction(value) == Fraction(1, 2) for value in diagonal) is holds
        start = [1.0] + [0.0] * (len(diagonal) - 1)
        baseline, shifted = np.diag(diagonal), np.diag(diagonal) + .5 * np.eye(len(diagonal))
        if len(diagonal) == 3:
            shifted = csc_matrix(shifted)
        for method in (Lanczos(initial_state=start, krylov_dimension=1, input_conversion="dense_pauli"),
                       FixedGCIM(basis=(start,), input_conversion="dense_pauli")):
            first, second = (nwqlib.solve(Eigenproblem(A=matrix), method=method, execution="quantum", seed=7)
                             for matrix in (baseline, shifted))
            second = nwqlib.load_result(second.save(tmp_path / f"{index}-{type(method).__name__}"))
            options = EnergyShiftOptions.for_result(first, name="shift", shift=.5, tolerance=1e-12)
            assert options.relation == "matrix_entries"
            if holds:
                # Exact readout forms each energy from a few binary64 operations on values of order one, so the
                # discrepancy is a few units in the last place, far below 1e-12.
                value = second.verify(checks=options)[1][0].fact.value
                assert value.numerator / value.denominator < 1e-12
            else:
                with pytest.raises(ValueError, match="exact H\\+cI relation"):
                    second.verify(checks=options)
            if len(diagonal) == 3:
                # The quantum padding does not change the supplied reference.
                original = nwqlib.solve(Eigenproblem(A=baseline), method=method, execution="classical", seed=7)
                cross = EnergyShiftOptions.for_result(original, name="shift", shift=.5, tolerance=1e-12)
                value = second.verify(checks=cross)[1][0].fact.value
                assert value.numerator / value.denominator < 1e-12
            if diagonal == [1.25, 0.51]:
                first, second = (nwqlib.solve(Eigenproblem(A=converted(a, b)), method=method, execution="quantum",
                                              seed=7) for a, b in ((1.25, .51), (1.75, 1.01)))
                options = EnergyShiftOptions.for_result(first, name="shift", shift=.5, tolerance=1e-12)
                assert options.relation == "pauli_table"
                with pytest.raises(ValueError, match="exact H\\+cI relation"):
                    second.verify(checks=options)


def test_a_higher_cutoff_on_one_result_moves_the_energy_shift_discrepancy_from_zero_to_one():
    """ZI in the basis (|00>, |++>): S_01 = 1/2, H_00 = 1, H_01 = 1/2, H_11 = 0 and the overlap spectrum 1/2, 3/2.

    At the cutoff 1/4 both Results keep both directions, with the lowest
    Ritz values -1/3 and -1/3 + 1/2, so the discrepancy |E' - E - 1/2| is
    zero up to rounding, here below 1e-12. Reanalyzing only the shifted
    Result at the cutoff 1 keeps the direction (1, 1)/sqrt(2), whose energy
    is (1 + 2/2 + 0)/(2 + 2/2) + 1/2 = 7/6, so the discrepancy becomes 1.
    The kept ranks 2 and 1 show that the two solves used different spaces.
    """
    from nwqlib import solve
    from nwqlib.evidence.energy_shift import EnergyShiftOptions
    from nwqlib.operators import ingest_pauli

    method = FixedGCIM(basis=([1, 0, 0, 0], [.5, .5, .5, .5]), overlap_cutoff=.25)
    baseline, shifted = (solve(Eigenproblem(A=ingest_pauli(rows, num_qubits=2)), method=method, execution="classical")
                         for rows in ((("ZI", 1.),), (("ZI", 1.), ("II", .5))))
    assert baseline.eigenvalue == pytest.approx(-1 / 3, abs=1e-15)
    options = EnergyShiftOptions.for_result(baseline, name="shift", shift=.5, tolerance=1e-12)
    for result, rank, discrepancy in ((shifted, 2, 0), (shifted.analyze(overlap_cutoff=1.), 1, 1)):
        value = result.verify(checks=options)[1][0].fact.value
        assert result.pencil.kept_rank == rank
        assert abs(value.numerator / value.denominator - discrepancy) < 1e-12


def test_packed_hamiltonian_conversion_charges_its_arrays_not_records_of_dropped_words():
    """The packed conversion charges its coexisting arrays, and the records charge only the terms they keep.

    A 5-qubit diagonal Hamiltonian with a 2**-28 Hermitian perturbation has
    nearly all 1024 Pauli words nonzero, and ADAPT's coefficient cutoff
    keeps one nonidentity word, beside the identity coefficient that stays
    whole. The public quantum Plan is built at 300000 bytes with those terms.
    One byte below the packing of the nonzero words, counted from the
    labelled block transform, refuses at the packing stage.
    """
    import nwqlib
    from nwqlib.algorithms.gcim import ADAPT
    from nwqlib.operators import ingest_dense, ingest_pauli
    from nwqlib.operators._pauli import pauli_coefficients
    from nwqlib.problems import ingest_occupation

    q, d = 5, 32
    rng = np.random.default_rng(19)
    v = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    matrix = np.diag(np.tile([1.0, -1.0], d // 2)) + 2.0**-28 * (v + v.conj().T)
    problem = Eigenproblem(A=ingest_dense(matrix))
    generator = ingest_pauli((("I" * (q - 1) + "X", 1j),), num_qubits=q)

    def build(cap):
        return nwqlib.plan(problem, method=ADAPT(
            initial_state=ingest_occupation("0" * q, num_qubits=q), pool=(generator,), input_conversion="dense_pauli",
            max_iterations=1, max_bytes=cap, pauli_cutoff=1e-5), execution="quantum", seed=2)

    inputs = build(300_000)._native["inputs"]
    assert len(inputs.nonidentity) == 1 and inputs.dropped_l1 > 0
    words = len(pauli_coefficients(matrix.astype(complex)))
    packing = 32 * d * d + 64 * words
    assert words > 1000 and packing < 300_000
    with pytest.raises(ValueError, match="Pauli mask packing"):
        build(packing - 1)
