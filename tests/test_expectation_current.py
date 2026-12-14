"""Finite Pauli scientific values, actual counts and selected criterion lineage."""

from math import log
import pytest
import nwqlib
from nwqlib.algorithms.expectation import ExpectationMethod
from nwqlib.problems import Accuracy, Expectation
from nwqlib.operators.inputs import ingest_pauli
from nwqlib.problems.inputs import ingest_occupation


def problem(terms=(("I", 1.0), ("Z", 1.0)), state=None):
    return Expectation(
        state=ingest_occupation("0", num_qubits=1) if state is None else state,
        observable=ingest_pauli(terms, num_qubits=1),
    )


@pytest.mark.parametrize("execution", ["quantum"])
def test_supplied_rotations_preserve_public_expectation_and_archive(execution, tmp_path):
    from math import cos, sin
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(2, global_phase=.31)
    circuit.ry(.9, 0)
    circuit.ry(-.4, 1)
    circuit.rz(1.3, 0)
    p = Expectation(state=circuit,
        observable=ingest_pauli((("ZI", 1.), ("IZ", .5), ("XI", .25)), num_qubits=2))
    expected = cos(.4) + .5*cos(.9) - .25*sin(.4)
    result = nwqlib.solve(p, method=ExpectationMethod(), execution=execution)
    assert result.value == pytest.approx(expected, rel=0, abs=2e-13)
    restored = nwqlib.load_result(result.save(tmp_path / execution))
    assert restored.analyze().value == pytest.approx(expected, rel=0, abs=2e-13)


def test_grouped_sampled_readout_shares_group_shots_and_their_covariance():
    from fractions import Fraction

    from nwqlib.evidence.binary import BinaryInferenceOptions

    # Bell labels ZI and IZ share one QWC group, XX forms the other. The
    # weighted score ZI+IZ has per-shot variance 4 while the individual
    # variances sum to 2, so the group variance must use the joint histogram
    # (ExpectationMethod grouped readout, _group_variance).
    p = Expectation(state=[2**-.5, 0., 0., 2**-.5],
                    observable=ingest_pauli((("ZI", 1.), ("IZ", 1.), ("XX", 1.)), num_qubits=2))
    options = BinaryInferenceOptions(sampling_model="iid_bernoulli", independent_populations=True)
    result = nwqlib.solve(p, method=ExpectationMethod(inference=options), execution="quantum",
                          shots=200, seed=7)
    settings = result.plan.reconstruction.settings
    assert [(s.name, s.labels, s.basis, s.qubits) for s in settings] == [
        ("group_0", ("ZI", "IZ"), "ZZ", (0, 1)), ("group_1", ("XX",), "XX", (0, 1))]
    assert [chunk.returned_shots for chunk in result.data.observations.chunks] == [200, 200]
    zi, iz, xx = result.statistics.populations
    assert zi.population.source_ids == iz.population.source_ids != xx.population.source_ids
    assert (zi.population.zeros, zi.population.ones) == (iz.population.zeros, iz.population.ones)
    n0, n = zi.population.zeros, 200
    first, second = 2 * (2 * n0 - n), 4 * n
    covariant = Fraction(n * second - first**2, n * n * (n - 1))
    variance = result.statistics.variance.value.fact.value
    assert Fraction(variance.numerator, variance.denominator) == covariant
    marginal = 2 * Fraction(4 * n0 * (n - n0), n * n * (n - 1))
    assert covariant == 2 * marginal and covariant != marginal
    beta = nwqlib.solve(p, method=ExpectationMethod(inference=options.revise(method="beta")),
                        execution="quantum", shots=200, seed=7).statistics
    assert beta.variance is None and "joint posterior" in beta.variance_unavailable
    assert all(item.point is not None and item.interval.family_size == 3 for item in beta.populations)
    assert beta.interval.family_size == 3 and any("joint credibility" in a for a in beta.interval.assumptions)
    # Qubit 0 is |->, qubit 1 the +1 eigenstate of Y and qubit 2 is |0>, so
    # the one group ZYX, which reads differently reversed, has deterministic
    # parities that differ by site. Each group experiment is Allocate, PREP,
    # the group's basis block, one whole-register Measure and Release
    # (_measured_program), and each label's decoded mean equals its exact
    # expectation, which fixes the qubits of the basis rotations, the bit
    # order and the physical Y sign.
    import numpy as np
    from qiskit.quantum_info import SparsePauliOp, Statevector

    state = np.kron(np.kron([1, 0], np.array([1, 1j]) / 2**.5), np.array([1, -1]) / 2**.5)
    labels = ("IIX", "IYI", "ZII", "ZYX")
    local = nwqlib.solve(
        Expectation(state=state, observable=ingest_pauli([(label, 1.) for label in labels], num_qubits=3)),
        method=ExpectationMethod(), execution="quantum", shots=16, seed=7)
    program = local.plan.construction.program
    nodes = {item.id: item.node for item in program.definitions}
    assert [(r.name, r.width) for r in program.registers] == [("system", 3)]
    assert [(c.name, c.width) for c in program.classical] == [("readout", 3)]
    assert [s.basis for s in local.plan.reconstruction.settings] == ["ZYX"]
    assert nodes["body_group_0"].children == ("allocate", "prepare_science", "basis_0", "measure", "release")
    assert (nodes["measure"].wire, nodes["measure"].result) == ("system", "readout")
    exact = Statevector(state)
    means = {item.population.name.split(":")[1]: (item.population.zeros - item.population.ones) / 16
             for item in local.statistics.populations}
    assert means == pytest.approx(
        {label: exact.expectation_value(SparsePauliOp(label)).real for label in labels}, rel=0, abs=1e-12)
    assert means["IIX"] == means["ZYX"] == -1 and means["IYI"] == means["ZII"] == 1


def test_sampling_accuracy_selects_actual_shots_and_keeps_original_criterion(tmp_path):
    p = problem((("Z", 2.0), ("X", -1.0)))
    accuracy = Accuracy(component="sampling", absolute_tolerance=0.5, confidence=0.9)
    selected = nwqlib.plan(p, method=ExpectationMethod(), accuracy=accuracy, seed=7)
    required = 2 * (3 / 0.5) ** 2 * log(4 / 0.1)
    assert selected.shots - 1 < required <= selected.shots
    # compare selects each candidate's acquisition through the same connector,
    # and a Method without one becomes a blocked row instead of an error.
    from _hadamard_method import HadamardPauliExpectation

    compared = nwqlib.compare(
        p, methods=(ExpectationMethod(), HadamardPauliExpectation()), accuracy=accuracy, seed=7
    )
    assert compared.rows[0].plan.shots == selected.shots
    assert compared.rows[0].plan.selection_accuracy == accuracy
    assert compared.rows[1].plan is None and "accuracy connector" in compared.rows[1].reason
    result = nwqlib.solve(selected)
    assert sum(event.shots for event in result.data.trace.events) == 2 * selected.shots
    assert all(chunk.returned_shots == selected.shots for chunk in result.data.observations.chunks)
    assert result.plan.selection_accuracy == accuracy
    path = result.save(tmp_path / "result")
    restored = nwqlib.load_result(path)
    assert restored.plan.selection_accuracy == accuracy and restored.content_id == result.content_id
    other = accuracy.revise(absolute_tolerance=0.50001)
    changed = nwqlib.plan(p, method=ExpectationMethod(), accuracy=other, seed=7)
    assert changed.shots == selected.shots and changed.content_id != selected.content_id


@pytest.mark.parametrize("reopen", [False, True])
def test_an_accuracy_selected_run_uses_distinct_streams_for_both_groups(tmp_path, reopen):
    """The measured group uses one fixed stream. The second group needs a fresh one."""
    from nwqlib.execution import Run, prepare_experiment, submit_experiment

    selected = nwqlib.plan(problem((("Z", 2.), ("X", -1.))), method=ExpectationMethod(), seed=7,
                           accuracy=Accuracy(component="sampling", absolute_tolerance=.5, confidence=.9))
    point = selected.resolve(selected.experiments[0].name)
    folder = tmp_path / "run"
    with Run(selected, directory=folder, progress=False) as run:
        prepared = prepare_experiment(point, run=run)
        sample = submit_experiment(prepared, run=run)
        with pytest.raises(ValueError, match="stream"):
            submit_experiment(prepared, run=run)
        assert run.trace.jobs == 1
        if not reopen:
            run.wait()
    with nwqlib.load_run(folder, progress=False) as run:
        result = run.wait()
        first, second = result.data.observations.chunks
        assert first == sample and second.experiment != first.experiment
        assert run.collect(sample) is False
        assert run.trace.preparations == run.trace.jobs == 2
        assert len({receipt.counts_sampling.seed for receipt in run.prepared_artifacts}) == 2
        with pytest.raises(ValueError):
            prepare_experiment(point, run=run)


def test_a_finished_run_keeps_its_result_and_declines_new_measurements(tmp_path):
    from nwqlib.execution import Run, prepare_experiment, submit_experiment

    selected = nwqlib.plan(problem((("X", 1.),)), method=ExpectationMethod(), shots=64, seed=7)
    with Run(selected, directory=tmp_path / "run", progress=False) as run:
        handle = prepare_experiment(selected.resolve(selected.experiments[0].name), run=run)
        result = run.wait()
        with pytest.raises(ValueError):
            submit_experiment(handle, run=run, collect=True)
        assert run.trace.jobs == 1 and run.wait() is result
    with nwqlib.load_run(tmp_path / "run", progress=False) as reopened:
        assert reopened.wait().content_id == result.content_id
        assert reopened.observations == result.data.observations


def test_a_cancellation_after_the_result_changes_the_run_and_not_its_published_result(tmp_path):
    """`Run.cancel` after the Result was published is recorded in the Run, and the Result keeps its trace.

    A fixed-time (Hoeffding) interval needs a Run that was neither cancelled
    nor ended early (`_fixed_time`). The Result was published before the
    cancellation, so the Result, its copy reopened from the Run and a
    reanalysis of that copy keep the published trace and the fixed-time
    interval, while the reopened Run reports the cancellation.
    """
    from nwqlib.evidence.binary import BinaryInferenceOptions
    from nwqlib.execution import Run

    inference = BinaryInferenceOptions(method="hoeffding", sampling_model="iid_bernoulli",
                                       independent_populations=True)
    selected = nwqlib.plan(problem((("X", 1.),)), method=ExpectationMethod(inference=inference), shots=256, seed=9)
    with Run(selected, directory=tmp_path / "run", progress=False) as run:
        result = run.wait()
        run.cancel("notebook cleanup")
    with nwqlib.load_run(tmp_path / "run", progress=False) as reopened:
        assert reopened.trace.cancel_requested == "notebook cleanup"
        published = reopened.result
    assert published.content_id == result.content_id and published.data.trace == result.data.trace
    for item in (result, published, published.analyze()):
        assert item.data.trace.cancel_requested is None
        assert item.statistics.fixed_time and item.statistics.interval.kind == "fixed_time"


# Three qubit-wise commuting groups whose labels differ under qubit reversal, and a state whose
# Pauli means are not +-1, so the groups' decoded parities enter the weighted sum with partial weight.
GENERIC_TERMS = (("ZI", 0.7), ("IX", -0.4), ("XY", 0.25), ("YZ", 0.1), ("II", 0.3))
GENERIC_STATE = (0.5, 0.2 + 0.3j, -0.4j, 0.6)


def _generic_values(state):
    import numpy as np
    from qiskit.quantum_info import SparsePauliOp

    matrix = SparsePauliOp.from_list(list(GENERIC_TERMS)).to_matrix()
    state = np.asarray(state)
    quadratic = float(np.vdot(state, matrix @ state).real)
    return matrix, quadratic / float(np.vdot(state, state).real), quadratic


def test_sampled_generic_state_lies_within_its_reported_sampling_radius():
    _, exact, _ = _generic_values(GENERIC_STATE)
    accuracy = Accuracy(component="sampling", absolute_tolerance=0.05, confidence=1 - 1e-6)
    selected = nwqlib.plan(Expectation(state=GENERIC_STATE, observable=ingest_pauli(GENERIC_TERMS, num_qubits=2)),
                           method=ExpectationMethod(), accuracy=accuracy, seed=7)
    result = nwqlib.solve(selected)
    (fact,) = result.facts
    assert fact.fact.quantity == "sampling" and fact.fact.value.value <= 0.05
    # Statistical class with a fixed seed: the reported Hoeffding union-bound radius holds
    # except with probability 1e-6 under the iid shot model (docs/mathematics.md, Proposition 1).
    assert abs(result.value - exact) <= fact.fact.value.value


@pytest.fixture
def injected(monkeypatch):
    from types import SimpleNamespace
    from nwqlib.backends import qiskit_aer
    from nwqlib.blocks import lowering

    data = SimpleNamespace(payloads={}, calls=[])
    lower = lowering._lower_qiskit

    def selected_lower(construction, **kwargs):
        value = lower(construction, **kwargs)
        value.circuit.metadata = {"test_setting": construction.program.root.removeprefix("batch_")}
        return value

    def acquire(prepared):
        name = prepared.circuit.metadata["test_setting"]
        data.calls.append(name)
        return SimpleNamespace(
            raw_output={"counts": data.payloads[name]}, metadata={"native_job_id": str(len(data.calls))}
        )

    monkeypatch.setattr(lowering, "_lower_qiskit", selected_lower)
    monkeypatch.setattr(qiskit_aer, "_submit_aer_execution", acquire)
    return data


def test_small_dense_observable_preserves_complex_pauli_mean_and_archive(tmp_path, monkeypatch):
    import numpy as np
    from nwqlib.operators import _pauli

    # Y expectation on (|0>+i|1>)/sqrt(2) is +1; the tiny Z coefficient survives.
    observable = np.array([[2.0 + 1e-12, -1j], [1j, 2.0 - 1e-12]])
    p = Expectation(state=[1.0, 1j], observable=observable)
    result = nwqlib.solve(p, method=ExpectationMethod(), seed=9)
    assert result.value == pytest.approx(3.0, abs=1e-13, rel=0)
    assert result.plan.problem is p and result.plan.output.observable is p.observable
    assert dict((x.label, x.coefficient) for x in result.plan.reconstruction.terms)["Z"] != 0
    path = result.save(tmp_path / "dense")
    monkeypatch.setattr(_pauli, "pauli_coefficients", lambda *a: pytest.fail("load transformed dense matrix"))
    assert nwqlib.load_result(path).value == result.value
    with pytest.raises(ValueError, match="dimension <=16"):
        nwqlib.plan(
            Expectation(state=np.eye(1, 32, 0).reshape(-1), observable=np.eye(32)), method=ExpectationMethod()
        )
    with pytest.raises(ValueError, match="Hermitian"):
        Expectation(state=[1.0, 0.0], observable=[[1.0, 1e-16], [0.0, 1.0]])


def test_two_qubit_dense_observable_gives_the_exact_quantum_values():
    import numpy as np
    from nwqlib.problems import QuadraticForm

    # A complex amplitude and a norm other than one, so the quadratic form keeps the scale.
    state = 1.7 * np.exp(0.4j) * np.asarray(GENERIC_STATE)
    matrix, normalized, quadratic = _generic_values(state)
    p = Expectation(state=state, observable=matrix)
    # Machine-precision class: exact statevector readout of unit-scale Pauli means with
    # coefficient one-norm 1.75 and a squared state norm of 2.601.
    assert nwqlib.solve(p, method=ExpectationMethod(), seed=7).value == pytest.approx(
        normalized, rel=0, abs=1e-12)
    physical = nwqlib.solve(p, method=ExpectationMethod(), output=QuadraticForm(observable=matrix), seed=7)
    assert physical.value == pytest.approx(quadratic, rel=0, abs=1e-12)


def test_physical_quadratic_form_does_not_take_the_expectation_unit():
    import numpy as np
    from nwqlib.problems import NormalizedExpectation, QuadraticForm
    from nwqlib.problems.records import UNSPECIFIED_UNIT

    # Expectation.unit labels the normalized expectation and gives the state amplitudes no unit
    # (docs/problems.md, Units), so a QuadraticForm has an unspecified unit unless it declares
    # one. The state [3, 4i] has norm 5, and <psi|O|psi> = 2 * 9 - 16 = 2.
    problem = Expectation(state=[3.0, 4j], observable=np.diag([2.0, -1.0]), unit="hartree")
    outputs = (NormalizedExpectation(observable=problem.observable),
               QuadraticForm(observable=problem.observable),
               QuadraticForm(observable=problem.observable, unit="hartree*m^2"))
    results = [nwqlib.solve(problem, method=ExpectationMethod(), output=output, seed=7) for output in outputs]
    # Machine-precision class: exact statevector readout of two amplitudes of magnitude at most 4.
    assert [result.value for result in results] == pytest.approx([2 / 25, 2.0, 2.0], rel=0, abs=1e-12)
    normalized, quadratic, declared = (result.plan.error_model.frame.unit for result in results)
    assert normalized.symbol == "hartree" and declared.symbol == "hartree*m^2"
    assert quadratic.same_unit(UNSPECIFIED_UNIT)


def test_actual_sampling_evidence_keeps_confidence_through_assessment_and_save(injected, tmp_path):
    from nwqlib.evidence.binary import BinaryInferenceOptions

    selected = nwqlib.plan(
        problem((("Z", 1.0),)),
        method=ExpectationMethod(),
        accuracy=Accuracy(component="sampling", absolute_tolerance=0.5, confidence=0.9),
        seed=7,
    )
    injected.payloads = {"group_0": {"0": selected.shots}}
    result = nwqlib.solve(selected)
    (fact,) = result.facts
    assert fact.fact.quantity == "sampling" and fact.fact.value.value <= 0.5
    assert fact.failure_probability == 1 - selected.selection_accuracy.confidence
    requested = result.assess(component="sampling", absolute_tolerance=0.5, confidence=0.99)
    assert requested.status == "INCONCLUSIVE"
    assert requested.facts[0].failure_probability == fact.failure_probability
    calls = injected.calls.copy()
    revised = result.analyze(
        inference=BinaryInferenceOptions(
            method="hoeffding", sampling_model="iid_bernoulli", failure_probability=0.2
        )
    )
    assert revised.facts[0].failure_probability == 0.2 and injected.calls == calls
    assert revised.statistics.interval.probability == 0.8 and result.facts == (fact,)
    restored = nwqlib.load_result(revised.save(tmp_path / "evidence"))
    assert restored.facts == revised.facts and restored.plan.selection_accuracy.confidence == 0.9
    # Bell ZI and IZ share one group and XX forms another, so G = 2 < L = 3.
    # The exported radius sum_j |c_j| sqrt(2 log(2L/delta)/n_g(j)) takes its
    # union bound over labels (_sampling_facts), with n_g(j) the injected
    # size of label j's group.
    from math import sqrt

    coefficients = (("ZI", 1.0), ("IZ", 0.5), ("XX", -2.0))
    bell = nwqlib.plan(
        Expectation(state=[2**-.5, 0., 0., 2**-.5], observable=ingest_pauli(coefficients, num_qubits=2)),
        method=ExpectationMethod(),
        accuracy=Accuracy(component="sampling", absolute_tolerance=1.0, confidence=0.9),
        seed=7,
    )
    injected.payloads = {"group_0": {"00": bell.shots - 1, "11": 1}, "group_1": {"00": bell.shots}}
    result = nwqlib.solve(bell)
    (fact,) = result.facts
    sizes = {item.population.name.split(":")[1]: item.population.zeros + item.population.ones
             for item in result.statistics.populations}
    groups = {item.population.name.split(":")[0] for item in result.statistics.populations}
    assert sorted(sizes) == ["IZ", "XX", "ZI"] and set(sizes.values()) == {bell.shots} and len(groups) == 2
    delta = fact.failure_probability
    radius = sum(abs(c) * sqrt(2 * log(2 * 3 / delta) / sizes[label]) for label, c in coefficients)
    assert fact.fact.value.value == pytest.approx(radius, rel=1e-12, abs=0)


@pytest.mark.parametrize("mode", ["classical", "quantum"])
def test_quadratic_form_preserves_magnitude_phase_and_zero(mode, tmp_path):
    import numpy as np
    from nwqlib.problems import QuadraticForm

    for index, (state, sign, expected) in enumerate(
        (([2, 2], 1, 8), ([2j, 2j], -1, -8), ([6 + 8j, 6 + 8j], 1, 200), ([0, 0], -1, 0))
    ):
        p = Expectation(state=state, observable=sign * np.diag([2.0, 0.0]))
        result = nwqlib.solve(
            p,
            method=ExpectationMethod(),
            output=QuadraticForm(observable=p.observable),
            execution=mode,
            seed=7,
        )
        assert result.value == pytest.approx(expected, rel=0, abs=1e-11)
        assert result.plan.output.frame(p).quantity == "quadratic_form"
        if expected == 0:
            assert result.data.trace.jobs == 0 and not result.contribution_ids
            with pytest.raises(ValueError, match="zero state"):
                nwqlib.plan(p, method=ExpectationMethod(), execution=mode)
        else:
            normalized = nwqlib.solve(p, method=ExpectationMethod(), execution=mode, seed=7)
            assert normalized.value == pytest.approx(sign, rel=0, abs=2e-13)
        restored = nwqlib.load_result(result.save(tmp_path / f"{mode}-{index}"))
        assert restored.value == result.value and restored.analyze().value == result.value
        assert "Quadratic form" in str(restored)


def test_classical_original_dimension_sparse_access_and_early_admission(monkeypatch):
    import numpy as np
    from scipy.sparse import csr_matrix, csc_matrix
    from nwqlib.problems import QuadraticForm
    from nwqlib.algorithms import _eigen_inputs
    from nwqlib.operators import _pauli

    def forbidden(*args, **kwargs):
        pytest.fail("classical input converted or materialized before admission")

    monkeypatch.setattr(_pauli, "pauli_coefficients", forbidden)
    for constructor in (np.array, csr_matrix, csc_matrix):
        p = Expectation(state=[2, 2, 0], observable=constructor(np.diag([2.0, 0.0, -1.0])))
        result = nwqlib.solve(
            p,
            method=ExpectationMethod(),
            output=QuadraticForm(observable=p.observable),
            execution="classical",
        )
        assert result.value == pytest.approx(8, rel=0, abs=2e-13)
        assert result.plan.problem.dimension == 3
        from math import ldexp
        assert ldexp(result.data.observations.chunks[0].values[0].value,
                     result.plan.reconstruction.operator_exponent) == pytest.approx(
            1, rel=0, abs=2e-13
        )
        with pytest.raises(ValueError, match="power-of-two"):
            nwqlib.plan(p, method=ExpectationMethod())
        # A constant diagonal with nonzero off-diagonal entries is not c*I
        # (_classical_constant): <v|O|v> = 2 for v = (1, 1)/sqrt(2), not 1.
        coupled = Expectation(state=[1, 1], observable=constructor(np.array([[1.0, 1.0], [1.0, 1.0]])))
        result = nwqlib.solve(coupled, method=ExpectationMethod(), execution="classical")
        assert result.plan.reconstruction.constant is None
        assert result.value == pytest.approx(2, rel=0, abs=2e-13)
    p = Expectation(state=[1, 1], observable=[[1.0, 0.0], [0.0, -1.0]])
    with monkeypatch.context() as guard:
        guard.setattr(_eigen_inputs, "state_direction", forbidden)
        for method, shots in (
            (ExpectationMethod(max_products=1), None),
            (ExpectationMethod(), 4),
            (ExpectationMethod(estimate_precision=0.1), None),
        ):
            with pytest.raises(ValueError, match="(max_products|classical expectation)"):
                nwqlib.solve(p, method=method, execution="classical", shots=shots)


def test_quadratic_counts_scale_point_variance_interval_and_sampling(injected, tmp_path):
    from decimal import Decimal, localcontext
    from fractions import Fraction
    from nwqlib.problems import QuadraticForm, Accuracy
    from nwqlib.evidence.binary import BinaryInferenceOptions

    inference = BinaryInferenceOptions(
        method="hoeffding", sampling_model="iid_bernoulli", independent_populations=True
    )
    p = problem((("Z", 1.0),), state=[2.0, 2.0])
    output = QuadraticForm(observable=p.observable)
    injected.payloads = {"group_0": {"0": 75, "1": 25}}
    normal = nwqlib.solve(p, method=ExpectationMethod(inference=inference), shots=100, seed=7)
    physical = nwqlib.solve(
        p, method=ExpectationMethod(inference=inference), output=output, shots=100, seed=7
    )
    assert physical.value == pytest.approx(4, rel=0, abs=2e-13)
    variance = physical.statistics.variance.value.fact.value
    assert Fraction(variance.numerator, variance.denominator) == pytest.approx(
        64 * 0.75 / 99, rel=0, abs=2e-13
    )
    npair, ppair = normal.statistics.interval, physical.statistics.interval
    assert (ppair.lower, ppair.upper) == pytest.approx(
        (8 * npair.lower, 8 * npair.upper), rel=0, abs=2e-13
    )
    assert physical.facts[0].frame.quantity == "quadratic_form"
    old_calls = injected.calls.copy()
    revised = physical.analyze(inference=inference.revise(method="anytime_hoeffding"))
    assert injected.calls == old_calls and revised.value == physical.value
    assert nwqlib.load_result(revised.save(tmp_path / "qf-counts")).value == physical.value

    p = problem((("Z", 1.0),), state=[2.0, 0.0])  # Exact input norm 2, s=4.
    output = QuadraticForm(observable=p.observable)
    accuracy = Accuracy(component="sampling", absolute_tolerance=0.5, confidence=0.9)
    selected = nwqlib.plan(p, method=ExpectationMethod(), output=output, accuracy=accuracy, seed=7)
    with localcontext() as context:
        context.prec = 100
        required = 2 * (Decimal(4) / Decimal(0.5)) ** 2 * (Decimal(2) / (1 - Decimal(0.9))).ln()
        assert selected.shots - 1 < required <= selected.shots
    from nwqlib.core.planning import RandomStreams

    with pytest.raises(ValueError, match="actual shots"):
        selected.method.plan(
            p,
            output=output,
            execution="quantum",
            shots=selected.shots - 1,
            accuracy=accuracy,
            rng=RandomStreams(7),
        )
    injected.payloads = {"group_0": {"0": selected.shots}}
    actual = nwqlib.solve(selected)
    assert actual.value == 4
    assert actual.data.trace.events[0].shots == selected.shots
    assert actual.facts[0].fact.value.value <= 0.5
    restored = nwqlib.load_result(actual.save(tmp_path / "qf-accuracy"))
    assert restored.plan.selection_accuracy == accuracy
    assert restored.plan.output.kind == "quadratic_form"


def test_classical_quadratic_matvec_recovers_extreme_observable_scale(tmp_path, monkeypatch):
    import numpy as np
    from scipy.sparse import csr_matrix, csc_matrix
    from nwqlib.operators import inputs as owner
    from nwqlib.problems import QuadraticForm

    # Every entry contributes a*r*r: four terms, without forming r² or 2*a.
    for index, (a, r, expected) in enumerate(((1e308, 1e-160, 4e-12),
                                            (1e-320, 1e160, 4 * (1e-320 * 1e160) * 1e160),
                                            (-1e308, 1e-160, -4e-12),
                                            (2., 3., 72.))):
        for name, observable in (("dense", np.full((2, 2), a)),
                                 ("csr", csr_matrix(np.full((2, 2), a))),
                                 ("csc", csc_matrix(np.full((2, 2), a))),
                                 ("pauli", ingest_pauli((("I", a), ("X", a)), num_qubits=1))):
            p = Expectation(state=[r, r], observable=observable)
            result = nwqlib.solve(p, method=ExpectationMethod(), execution="classical",
                                  output=QuadraticForm(observable=p.observable))
            assert result.value == pytest.approx(expected, rel=1e-13, abs=0)
            assert len(result.data.trace.events) == 1
            assert result.data.trace.events[0].execution == "host_kernel"
            scalar = result.data.observations.chunks[0].values[0]
            assert scalar.label == "scaled_observable" and scalar.value is not None
            if name == "dense":
                path = result.save(tmp_path / str(index))
                with monkeypatch.context() as guard:
                    guard.setattr(owner, "_scaled_observable_action", lambda *a: pytest.fail("load replayed action"))
                    loaded = nwqlib.load_result(path)
                    assert loaded.analyze().value == result.value
                bad = result.plan.revise(reconstruction=result.plan.reconstruction.revise(
                    operator_exponent=result.plan.reconstruction.operator_exponent + 1))
                with pytest.raises(ValueError, match="(Plan|binding|reconstruction|exponent)"):
                    result.validate_plan(bad)
            if a == 1e308:
                normalized = nwqlib.solve(p, method=ExpectationMethod(), execution="classical")
                assert normalized.value is None and normalized.unavailable


def test_classical_scaled_copy_is_checked_at_planning_when_every_state_needs_it():
    """An observable that does not scale exactly is charged its scaled copy at planning.

    For O = 1e-200 IZ in Pauli form, the binary exponent -664 lies beyond
    the exact vector scaling, so every state's evaluation acts with the copy
    O * 2**664 instead of O. The Plan is refused one product below the
    copy's requirement and declares that requirement as its routine's work.
    At it, the Plan runs to 1e-200 * <IZ> for the
    normalized state proportional to |00> + |01> + 0.5|10>.
    """
    import numpy as np
    from nwqlib.algorithms import expectation as owner

    p = Expectation(state=np.array([1.0, 1.0, 0.5, 0.0]), observable=ingest_pauli([("IZ", 1e-200)], num_qubits=2))
    _, copy = owner._classical_action_requirements(p.observable, p.state, max_bytes=None, scaled=True)
    with pytest.raises(ValueError, match=f"scaled copy .* every state needs.* requires {copy} classical products"):
        nwqlib.plan(p, method=ExpectationMethod(max_products=copy - 1), execution="classical")
    plan = nwqlib.plan(p, method=ExpectationMethod(max_products=copy), execution="classical")
    assert plan.construction.kernels[0].invocation_work == copy
    result = nwqlib.solve(plan)
    vector = np.array([1.0, 1.0, 0.5, 0.0]) / np.linalg.norm([1.0, 1.0, 0.5, 0.0])
    expected = 1e-200 * float(vector @ np.diag([1, -1, 1, -1]) @ vector)
    assert result.value == pytest.approx(expected, rel=1e-15, abs=0)


def test_classical_copy_that_only_a_direction_needs_is_checked_before_it_is_formed(monkeypatch):
    """A copy that only one state's direction needs is checked at its own requirement, after the direction.

    O = 2 IZ has exponent 2 and scales exactly. The direction of |00>
    scales exactly too, so that state runs at its ordinary requirement. A
    direction with the smallest positive
    subnormal on |10> does not scale back from 2**-2, so its evaluation
    forms the copy. The copy's requirement plus the 2N of the abandoned
    scaling is checked after the direction and before the copy: one
    product less refuses with the copy's stage and requirement, and the
    requirement itself gives 2.
    """
    import numpy as np
    from nwqlib.algorithms import expectation as owner
    from nwqlib.operators import inputs as inputs_module

    observable = ingest_pauli([("IZ", 2.0)], num_qubits=2)
    ordinary = Expectation(state=np.array([1.0, 0.0, 0.0, 0.0]), observable=observable)
    tail = Expectation(state=np.array([1.0, 0.0, np.nextafter(0.0, 1.0), 0.0]), observable=observable)
    _, work = owner._classical_action_requirements(observable, ordinary.state, max_bytes=None)
    _, copy = owner._classical_action_requirements(observable, tail.state, max_bytes=None, scaled=True)
    fallback = copy + 2 * observable.basis.dimension
    assert work < fallback
    copies = []
    scaled_copy = inputs_module._scaled_observable
    monkeypatch.setattr(inputs_module, "_scaled_observable",
                        lambda *a: copies.append(a) or scaled_copy(*a))

    def solve(problem, cap):
        plan = nwqlib.plan(problem, method=ExpectationMethod(max_products=cap), execution="classical")
        assert plan.construction.kernels[0].invocation_work == work
        return nwqlib.solve(plan)

    assert solve(ordinary, work).value == pytest.approx(2.0, rel=1e-15, abs=0)
    assert copies == []
    with pytest.raises((ValueError, RuntimeError), match=f"direction .* requires {fallback} classical products"):
        solve(tail, fallback - 1)
    assert copies == []
    assert solve(tail, fallback).value == pytest.approx(2.0, rel=1e-15, abs=0)
    assert len(copies) == 1


def test_classical_plan_scans_the_observable_for_exact_scaling_once(tmp_path, monkeypatch):
    """The exactness scan of O*2**(-e) runs once for each bound Plan.

    O = 2 IZ has exponent 2, so deciding whether its scaling is exact reads
    every stored coefficient. Planning reads them once, and solving the
    same Plan twice reads them no more. A loaded Plan reads them at its
    first evaluation only.
    """
    import numpy as np
    from nwqlib.operators import inputs as inputs_module

    calls = []
    scan = inputs_module._scales_exactly
    monkeypatch.setattr(inputs_module, "_scales_exactly", lambda *a: calls.append(1) or scan(*a))
    problem = Expectation(state=np.array([1.0, 0.0, 0.5, 0.0]), observable=ingest_pauli([("IZ", 2.0)], num_qubits=2))
    plan = nwqlib.plan(problem, method=ExpectationMethod(), execution="classical")
    assert len(calls) == 1
    result = nwqlib.solve(plan)
    assert nwqlib.solve(plan).value == result.value == pytest.approx(2.0, rel=1e-15, abs=0)
    assert len(calls) == 1
    loaded = nwqlib.load_result(result.save(tmp_path / "result")).plan
    for _ in range(2):
        assert nwqlib.solve(loaded).value == result.value
    assert len(calls) == 2


def test_classical_expectation_bytes_default_to_the_physical_memory(monkeypatch):
    """`ExpectationMethod` stores `max_bytes=None` and checks its classical workspace against the physical memory.

    A refusal under the default names the physical memory, read when the Plan
    is made. With enough memory the same default Method plans and solves.
    """
    from nwqlib import _limits

    problem = Expectation(state=[1, 1], observable=[[1.0, 0.0], [0.0, -1.0]])
    method = ExpectationMethod()
    assert method.max_bytes is None and method.model_dump(mode="json")["max_bytes"] is None
    monkeypatch.setattr(_limits, "physical_memory_bytes", lambda: 1)
    with pytest.raises(ValueError, match="physical memory"):
        nwqlib.plan(problem, method=method, execution="classical")
    monkeypatch.undo()
    result = nwqlib.solve(problem, method=method, execution="classical")
    assert result.plan.method.max_bytes is None and result.value == pytest.approx(0, abs=1e-15)
