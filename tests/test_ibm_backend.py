"""Circuit transformations, shot limits and storage checks that need no Runtime service."""

import json

import numpy as np
import pytest
from qiskit import QuantumCircuit

import nwqlib
from nwqlib.algorithms.expectation import ExpectationMethod
from nwqlib.algorithms.lchs import PTSC, SampledPairs, Trotter, TrotterErrorBudgeted
from nwqlib.backends import IBMRuntimeBackend
from nwqlib.backends.ibm_runtime import _PreparedIBM
from nwqlib.core.planning import ObservationSpec
from nwqlib.execution import ExecutionLimits, Run, prepare_experiment
from test_expectation_current import problem


@pytest.fixture
def backend():
    # Configuration and admission need no account, even on a machine with a saved default.
    return IBMRuntimeBackend(device="mock_chicago", instance="crn:v1:fictitious-instance",
                             token_env="NWQLIB_UNUSED_TOKEN")


def test_an_instance_that_is_not_a_full_crn_is_refused_when_the_backend_is_built():
    """IBM records each job's instance as a CRN, which reading or recovering the job compares with the configured one."""
    for instance in ("my-instance-name", "auto"):
        with pytest.raises(ValueError, match="full CRN"):
            IBMRuntimeBackend(device="mock_chicago", instance=instance, token_env="NWQLIB_UNUSED_TOKEN")


def counts_selection():
    return nwqlib.plan(problem(), method=ExpectationMethod(), shots=4, seed=7)


def estimate_selection(coefficient=1.0):
    return nwqlib.plan(
        problem((("I", 1.0), ("Z", coefficient))), method=ExpectationMethod(estimate_precision=0.1),
        seed=7
    )


def test_sampler_joint_registers_preserve_shot_alignment_and_logical_bit_order():
    """The two anti-correlated bits and a copy of bit 0 go to interleaved classical registers."""
    from qiskit import ClassicalRegister, QuantumRegister
    from qiskit.primitives import StatevectorSampler

    alpha, beta = ClassicalRegister(2, "alpha"), ClassicalRegister(1, "beta")
    circuit = QuantumCircuit(QuantumRegister(2, "q"), alpha, beta)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.x(1)
    circuit.measure(0, alpha[0])
    circuit.measure(1, alpha[1])
    circuit.measure(0, beta[0])
    pub, = StatevectorSampler(seed=7).run([circuit], shots=64).result()
    # In logical order (alpha[1], beta[0], alpha[0]), low to high, the
    # states with beta=0 and beta=1 are respectively 001 and 110.
    indices, counts = IBMRuntimeBackend._joint_counts(pub.join_data(["alpha", "beta"]), (2, 0, 1))
    copies = pub.data.beta.get_counts()
    assert (indices.dtype, counts.dtype) == ("uint64", "int64")
    assert dict(zip(indices, counts)) == {0b001: copies["0"], 0b110: copies["1"]}


def test_output_bits_count_proven_measurements_against_ibms_job_limit(backend):
    """IBM allows 4,700,000,000 output bits in one Sampler job, measured bits times shots over its circuits."""
    from nwqlib.backends.ibm_runtime import MAX_JOB_OUTPUT_BITS, measured_bits

    unused = QuantumCircuit(2, 3)  # A third classical bit that no measurement writes.
    unused.measure([0, 1], [1, 2])
    twice = QuantumCircuit(1, 2)
    twice.measure(0, 0)
    twice.measure(0, 0)
    branch = QuantumCircuit(2, 2)
    branch.measure(0, 0)
    with branch.if_test((branch.clbits[0], 1)):
        branch.measure(1, 1)
    assert (measured_bits(unused), measured_bits(twice), measured_bits(branch)) == (2, 1, 1)

    def job(circuit, count, shots):
        metadata = dict(observation=ObservationSpec(kind="counts", shots=shots), requested_options_json="{}")
        return tuple(_PreparedIBM(circuit, None, str(i), shots, (), metadata) for i in range(count))

    # 47 one-bit circuits of 10**8 shots are exactly the limit, and a 48th exceeds it.
    assert MAX_JOB_OUTPUT_BITS == 47 * 10**8
    assert backend.fitting_items(job(twice, 47, 10**8)) == 47 and backend.fitting_items(job(twice, 48, 10**8)) == 47
    assert backend.fitting_items(job(unused, 1, MAX_JOB_OUTPUT_BITS // 2)) == 1
    assert backend.fitting_items(job(unused, 1, MAX_JOB_OUTPUT_BITS // 2 + 1)) == 0
    backend.admit_batch(job(twice, 47, 10**8))
    with pytest.raises(ValueError, match="output bits"):
        backend.admit_batch(job(twice, 48, 10**8))


def test_estimator_layout_has_one_entry_per_logical_qubit_before_preparation(backend):
    """The terms I and Z both act on one qubit. An explicit layout must name one physical qubit."""
    spec = estimate_selection().experiments[0].observation
    with pytest.raises(ValueError, match="initial_layout"):
        backend.revise(initial_layout=(2, 3)).target_for(spec)
    backend.revise(initial_layout=(2,)).target_for(spec)


def test_estimator_keeps_small_terms_and_the_logical_qubit_layout(tmp_path, backend):
    selected = estimate_selection(1e-12)
    spec = selected.experiments[0].observation
    with Run(selected, backend=backend, directory=tmp_path / "layout", progress=False) as run:
        # Permuting Pauli labels leaves their binary64 coefficients unchanged.
        for wire, expected in ((2, "ZII"), (0, "IIZ")):
            mapped = backend._observable(spec.estimate, (wire,), 3, run)
            assert mapped.tolist() == {"III": 1., expected: 1e-12}


def test_fractional_rzz_angles_preserve_the_operator_including_global_phase(backend):
    """The RZZ eigenvalues fix the phase even for angles separated by a full turn."""
    from qiskit.circuit import Parameter

    parameter = Parameter("theta")
    circuit = QuantumCircuit(2)
    circuit.rzz(parameter, 0, 1)
    compiled = _PreparedIBM(circuit, None, "rzz", 4, (), {}, parameters=("theta",))
    step = 2.0 ** -20
    angles = (-np.pi / 4, np.pi / 4, 3 * np.pi / 4, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 2 - step,
              np.pi / 2 + step, np.pi - step, np.pi + step, 2 * np.pi + np.pi / 4)
    folded = backend.fold_template(compiled, [{"theta": angle} for angle in angles])
    # For parity z, X changes its sign and the RZ(pi) pair contributes -z.
    # Both expressions use a few binary64 operations on angles below 8 radians.
    z = np.array([1., -1.])
    for angle, (correction, columns) in zip(angles, folded, strict=True):
        alpha, phase = columns["nwqlib_rzz[0]"], columns["nwqlib_rzz_phase"]
        assert 0 <= alpha <= np.pi / 2
        rz_pair, flip = divmod(int(correction), 2)
        eigenvalues = (-z) ** rz_pair * np.exp(1j * (phase - (-1) ** flip * alpha * z / 2))
        np.testing.assert_allclose(eigenvalues, np.exp(-.5j * angle * z), atol=1e-14, rtol=0)


def test_fractional_primitive_options_and_qualified_depth(tmp_path, backend):
    backend = backend.revise(use_fractional_gates=True)
    with Run(counts_selection(), backend=backend, directory=tmp_path / "options", progress=False) as run:
        frozen, reason = backend._options(run, "counts")
        assert reason is None
        assert json.loads(frozen) == {"dynamical_decoupling": {"enable": False},
                                      "twirling": {"enable_gates": False, "enable_measure": False}}
        measured = backend.revise(options_json='{"twirling":{"enable_measure":true,'
                                                '"num_randomizations":4,"shots_per_randomization":20}}')
        assert measured.counts_shot_range(run) == (80, 80)
        assert "twirling.enable_measure" in measured._options(run, "counts")[1]
        with pytest.raises(ValueError, match="gate twirling"):
            backend.revise(options_json='{"twirling":{"enable_gates":true}}')._options(run, "counts")
        for options, reason in (('{"resilience_level": 2}', "gate twirling"),
                                ('{"resilience": {"pec_mitigation": true}}', "probabilistic error cancellation"),
                                ('{"resilience": {"zne_mitigation": true, "zne": {"amplifier": "pea"}}}', "PEA")):
            with pytest.raises(ValueError, match=reason):
                backend.revise(options_json=options)._options(run, "estimated_observable")
        assert "Estimator" in backend._options(run, "estimated_observable")[1]


def circuit_and_qpy_size():
    """A circuit and the length of its QPY copy dumped to a plain stream, the oracle for the size b of the copy."""
    from io import BytesIO
    from qiskit import qpy

    circuit = QuantumCircuit(2)
    for angle in np.linspace(.1, 3., 30):
        circuit.rz(angle, 0)
        circuit.cx(0, 1)
    stream = BytesIO()
    qpy.dump(circuit, stream)
    return circuit, len(stream.getvalue())


def test_the_qpy_copy_is_compared_with_the_stored_data_left_under_ample_memory(tmp_path, backend):
    """A copy of b bytes needs b bytes of max_data_bytes, whatever the memory allows, before the buffer takes them.

    The two limits stand b/2 below and 2b above what the new Run has counted, so the few bytes that the limit's own
    digits add to its saved row cannot decide the outcome.
    """
    from nwqlib._limits import ResourceLimitError

    circuit, size = circuit_and_qpy_size()

    def copy(extra_bytes, name, counted=0):
        with Run(counts_selection(), backend=backend, directory=tmp_path / name, progress=False,
                 limits=ExecutionLimits(max_data_bytes=counted + extra_bytes)) as run:
            left = run._available_data_bytes()
            return backend._qpy(circuit, run), counted + extra_bytes - left

    _, counted = copy(1 << 30, "sizing")
    assert len(copy(2 * size, "fits", counted)[0]) == size
    with pytest.raises(ValueError, match="max_data_bytes") as refused:
        copy(size // 2, "half", counted)
    assert not isinstance(refused.value, ResourceLimitError)


@pytest.mark.parametrize("source", ("max_bytes", "physical memory"))
def test_the_qpy_copy_is_compared_with_the_memory_limit_as_it_grows_without_a_data_limit(tmp_path, monkeypatch, backend,
                                                                                          source):
    """A QPY copy of b bytes is held twice, so 2b is the size that the memory limit admits, with max_data_bytes=None.

    The oracle for b is the length of the same circuit dumped to a plain stream. A limit of 2b admits the copy and
    2b - 1 refuses it. A limit of b refuses with at most half the copy in the buffer, so the comparison comes before
    the buffer takes the bytes.
    """
    import nwqlib._limits as limits
    from nwqlib._limits import ResourceLimitError
    from nwqlib.backends._qpy_buffer import QpyBuffer

    circuit, size = circuit_and_qpy_size()
    offsets, write = [], QpyBuffer.write

    def writes(self, data):
        written = write(self, data)
        offsets.append(self.tell())
        return written

    monkeypatch.setattr(QpyBuffer, "write", writes)

    def copy(limit, name):
        offsets.clear()
        if source == "physical memory":
            monkeypatch.setattr(limits, "physical_memory_bytes", lambda: limit)
        method = ExpectationMethod(max_bytes=limit if source == "max_bytes" else None)
        with Run(nwqlib.plan(problem(), method=method, shots=4, seed=7), backend=backend,
                 directory=tmp_path / name, progress=False) as run:
            return backend._qpy(circuit, run)

    assert len(copy(2 * size, "fits")) == size and max(offsets) == size
    with pytest.raises(ResourceLimitError, match="as QPY"):
        copy(2 * size - 1, "one less")
    with pytest.raises(ResourceLimitError, match="as QPY"):
        copy(size, "half")
    assert max(offsets, default=0) <= size // 2


def test_sampler_decode_arrays_are_admitted_before_submission(tmp_path, backend):
    """The estimate for one bit covers eight unpacked bytes, a packed byte, a joined byte and four int64s."""
    shots = 30000
    expected = shots * (8 + 1 + 1 + 4 * 8)
    chosen = nwqlib.plan(problem(), method=ExpectationMethod(), shots=shots, seed=7)
    with Run(chosen, backend=backend, directory=tmp_path / "run",
             limits=ExecutionLimits(max_data_bytes=200000), progress=False) as run:
        with pytest.raises(ValueError, match=rf"{expected} bytes exceeds this Run's max_data_bytes=200000"):
            chosen.method.prepare(chosen, run=run)
        assert run.trace.preparations == 0 and run.trace.events == ()


def test_a_missing_token_refuses_the_preparation_before_it_is_counted(tmp_path, backend, monkeypatch):
    """Preparing opens the IBM service with the token that `token_env` names, so without it nothing is counted or sent."""
    monkeypatch.delenv(backend.token_env, raising=False)
    with Run(counts_selection(), backend=backend, directory=tmp_path / "run", progress=False) as run:
        with pytest.raises(ValueError, match=f"{backend.token_env} is unavailable"):
            run.resume()
        assert run.trace.preparations == 0 and run.trace.events == ()


@pytest.mark.parametrize(("kind", "options", "reason"), [
    pytest.param("counts", '{"twirling":{"enable_measure":true}}', "twirling.num_randomizations",
                 id="automatic-twirling-split"),
    pytest.param("counts", '{"twirling":{"enable_gates":true,"num_randomizations":3,"shots_per_randomization":2}}',
                 "product is the 4 shots", id="twirling-split-of-other-shots"),
    pytest.param("counts", '{"twirling":{"enable_measure":true,"num_randomizations":1,"shots_per_randomization":2}}',
                 "product is the 4 shots", id="twirling-split-of-fewer-shots"),
    pytest.param("counts", '{"environment":{"private":true}}', "only once", id="private-counts"),
    pytest.param("estimate", '{"environment":{"private":true}}', "only once", id="private-estimate"),
    pytest.param("estimate", '{"default_shots":1024}', "owns precision", id="estimate-shots"),
])
def test_a_private_job_or_a_twirling_split_of_other_shots_is_refused_before_the_preparation_is_counted(
        tmp_path, backend, kind, options, reason):
    """IBM returns a private job's result only once, so a Run could not read it again, a twirled Sampler without a
    split equal to the requested shots can return another number of shots, and an Estimator's default shots would
    override the precision of the estimate Plan. The options and the readout decide each of these, so the request
    is refused before its preparation is counted: the Run records no preparation, no submission and no circuit, shot
    or provider-managed exposure, and no request is sent. Each refusal names its cause."""
    chosen = counts_selection() if kind == "counts" else estimate_selection()
    backend = backend.revise(options_json=options)
    with Run(chosen, backend=backend, directory=tmp_path / "run", progress=False,
             limits=ExecutionLimits(max_data_bytes=4_000_000)) as run:
        with pytest.raises(ValueError, match=reason):
            prepare_experiment(chosen.resolve(chosen.experiments[0].name), run=run)
        assert run.trace.preparations == 0 and not run.trace.submissions
        assert all(not any(counts.values()) for counts in run.exposure.values())


def test_a_twirled_stage_is_refused_before_its_settings_draw_seeds(tmp_path, backend):
    """With twirling, IBM accepts the 4 x 20 = 80 shots of the split in each request, or with no integer split none.

    The pilot of FixedGCIM's three settings under PencilSampling(1200, 0.25)
    requests 100 shots per setting, so preparation refuses before the stage
    draws a seed or prepares a circuit. Twirling without two integers names
    the missing options wherever a counts request range is read.
    """
    from test_plan_measurements import two_stage

    chosen = two_stage("gcim", 1200, .25)
    twirled = backend.revise(options_json='{"twirling":{"enable_measure":true,'
                                          '"num_randomizations":4,"shots_per_randomization":20}}')
    with Run(chosen, backend=twirled, directory=tmp_path / "run", progress=False) as run:
        with pytest.raises(ValueError, match="setting 0 of the pilot stage requests 100 shots"):
            chosen.method.prepare(chosen, run=run)
        assert run.rng.snapshot() == chosen.randomness and run.trace.preparations == 0
        assert backend.counts_shot_range(run) is None
        with pytest.raises(ValueError, match="num_randomizations"):
            backend.revise(options_json='{"twirling":{"enable_measure":true}}').counts_shot_range(run)


def test_guided_qsci_checks_the_last_twirling_request_before_preparing_the_first_job(tmp_path, backend):
    """The first three settings use one shot each and the fourth gets the remaining two."""
    from nwqlib.algorithms import QSCI
    from test_qsci_workflow import _hubbard

    chosen = nwqlib.plan(_hubbard(), method=QSCI(reference=(0, 2), optimize_orbitals=False, combine_guided=False),
                         shots=5, seed=7)
    backend = backend.revise(options_json='{"twirling":{"enable_measure":true,'
                                          '"num_randomizations":1,"shots_per_randomization":1}}')
    with Run(chosen, backend=backend.with_batching(max_circuits_per_job=2),
             directory=tmp_path / "run", progress=False) as run:
        with pytest.raises(ValueError, match="2 shots"):
            chosen.method.prepare(chosen, run=run)
        assert run.trace.preparations == 0 and run.trace.jobs == 0


def test_each_point_of_an_estimator_batch_is_checked_before_the_first_preparation(tmp_path, backend):
    """A Method that specializes each point's estimate has every point checked against the target first.

    The second point's coefficients (0, 0) make a zero observable, which IBM's Estimator refuses, so
    ``prepare`` refuses with that point's key before any preparation or request.
    """
    from nwqlib.core.planning import ReadoutDetails
    from test_selected_runtime import AxisToy, axis_plan

    class PointEstimate(AxisToy):
        def specialize_experiment(self, plan, experiment, bindings):
            estimate = experiment.readout.estimate.revise(coefficients=(0.0, 1.0 - bindings["row"]))
            return experiment.revise(readout=experiment.readout.revise(estimate=estimate))

    chosen = axis_plan(2, method=PointEstimate())
    program = chosen.construction.program
    definitions = []
    for definition in program.definitions:
        if definition.id == "axis":
            definition = definition.revise(node=definition.node.revise(observation_kind="estimated_observable",
                                                                       repetitions=1))
        elif definition.id == "body":
            definition = definition.revise(node=definition.node.revise(children=("allocate", "release")))
        elif definition.id == "measure":
            continue
        definitions.append(definition)
    estimate = estimate_selection().experiments[0].observation.estimate
    chosen = chosen.revise(
        construction=chosen.construction.revise(program=program.revise(classical=(), definitions=tuple(definitions))),
        experiments=(chosen.experiments[0].revise(readout=ReadoutDetails(estimate=estimate)),))
    with Run(chosen, backend=backend, directory=tmp_path / "run", progress=False) as run:
        with pytest.raises(ValueError, match=r"Experiment 'series\[row=1\]' requests readout kind "
                                             r"'estimated_observable': IBM Estimator does not accept a zero observable"):
            chosen.method.prepare(chosen, run=run)
        assert run.trace.preparations == 0 and run.trace.events == ()


def test_batch_size_stays_with_a_saved_run_without_changing_the_backend_identity(tmp_path, backend):
    limited = backend.with_batching(max_circuits_per_job=4).model_copy()
    assert limited.max_circuits_per_job == 4 and backend.max_circuits_per_job is None
    assert limited.model_dump() == backend.model_dump() and limited.content_id == backend.content_id
    with Run(counts_selection(), backend=limited, directory=tmp_path / "batched", progress=False):
        pass
    with nwqlib.load_run(tmp_path / "batched", backend=backend, progress=False) as run:
        assert run.backend.max_circuits_per_job == 4
        assert run.backend.model_copy().max_circuits_per_job is None


def sampled_lchs_plan(time=.7, control_copies=1, **options):
    """Eight sampled-pair LCHS rows of two shots on one system qubit, with a source, so rows mix
    initial and source inputs and carry branch phases."""
    from nwqlib import LinearDynamics
    from nwqlib.algorithms.lchs import LCHS
    from nwqlib.operators import ingest_pauli
    from nwqlib.problems.records import QuadraticForm

    linear = LinearDynamics(A=ingest_pauli([("I", .3+.1j), ("X", .25), ("Z", .2j), ("Y", -.15j)], num_qubits=1),
                            initial_state=[.6, .8j], source=[.3, -.4j], time=time)
    return nwqlib.plan(linear, method=LCHS(estimator=SampledPairs(repeats=2, control_copies=control_copies),
                                           ham_evo=Trotter(steps=2), **options),
                       output=QuadraticForm(observable=ingest_pauli([("X", .7), ("Z", -.45)], num_qubits=1)),
                       shots=16, seed=11)


@pytest.mark.parametrize("options", [
    dict(ham_evo=Trotter(steps=2), estimator=SampledPairs(
        repeats=2, product_formula="richardson")),
    dict(ham_evo=Trotter(steps=2), estimator=SampledPairs(
        repeats=2, product_formula="mpf")),
    dict(ham_evo=TrotterErrorBudgeted(order=1), estimator=SampledPairs(
        repeats=2, product_formula=PTSC(pf_allowance=1e-2, mu_cap=1.5, taylor_cutoff=8)))],
    ids=["richardson", "mpf", "ptsc"])
def test_product_formula_recipe_row_templates_bind_to_each_row_circuit(options, monkeypatch):
    """Each recipe row's template, bound to that row's values, is the row's own pair circuit.

    The oracle is the row builder `construct_pair`, compared as a unitary without global-phase alignment.
    Recipe rows apply several weighted product-formula words, so their gate sequences differ from plain rows.
    Every experiment belongs to exactly one template, and where a template holds rows with different values,
    binding another row's values gives a different unitary, so a template that ignored its parameters fails.
    Grouping the rows walks no SELECT occurrence; only building each template does.
    """
    from qiskit.quantum_info import Operator
    from nwqlib import LinearDynamics
    from nwqlib.algorithms.lchs import LCHS, sampled_native
    from nwqlib.algorithms.lchs.sampled_plan import construct_pair, point_row
    from nwqlib.operators import ingest_pauli
    from nwqlib.problems.records import QuadraticForm

    linear = LinearDynamics(A=ingest_pauli([("I", .3+.1j), ("X", .25), ("Z", .2j), ("Y", -.15j)], num_qubits=1),
                            initial_state=[.6, .8j], source=[.3, -.4j], time=.7)
    chosen = nwqlib.plan(linear, method=LCHS(**options),
                         output=QuadraticForm(observable=ingest_pauli([("X", .7), ("Z", -.45)], num_qubits=1)),
                         shots=16, seed=11)
    block = next(item for item in chosen.blocks if item.record.signature.name == "lchs_pair")
    points = tuple(chosen._static_points())
    rows_of = {point.key: point_row(point) for point in points}
    walks, building = {"grouping": 0, "template": 0}, [False]
    walk_select, build_template = sampled_native._walk_select, sampled_native.build_pair_template

    def counted_walk(*args, **kwargs):
        walks["template" if building[0] else "grouping"] += 1
        return walk_select(*args, **kwargs)

    def counted_build(*args, **kwargs):
        building[0] = True
        try:
            return build_template(*args, **kwargs)
        finally:
            building[0] = False

    checks, check_table = [], sampled_native._real_pauli_table

    def counted_check(*args, **kwargs):
        checks.append(args[1])
        return check_table(*args, **kwargs)

    monkeypatch.setattr(sampled_native, "_walk_select", counted_walk)
    monkeypatch.setattr(sampled_native, "build_pair_template", counted_build)
    monkeypatch.setattr(sampled_native, "_real_pauli_table", counted_check)
    templates = chosen.method.row_templates(chosen, points)
    # Grouping walks no repeated SELECT, and each template walks it when its circuit is read.
    assert walks == {"grouping": 0, "template": 0}
    assert all(template.circuit.data for template in templates)
    monkeypatch.undo()
    assert walks["grouping"] == 0 and walks["template"] >= len(templates)
    # The Plan's L_c and H_c tables are checked once for all rows, when the first row needs them.
    assert len(checks) <= 2 < len(points)
    assert sorted(key for template in templates for key, _ in template.rows) == sorted(rows_of)
    for template in templates:
        for key, values in template.rows:
            bound = template.circuit.assign_parameters(dict(zip(template.parameters, values)))
            expected = Operator(construct_pair(block, (("row", rows_of[key]),), None)).data
            assert np.max(np.abs(Operator(bound).data - expected)) <= 1e-12
            other = next((v for _, v in template.rows if v != values), None)
            if other is not None:
                wrong = template.circuit.assign_parameters(dict(zip(template.parameters, other)))
                assert np.max(np.abs(Operator(wrong).data - expected)) > 1e-6
