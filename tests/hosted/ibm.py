"""Run explicitly against IBM's cloud mock. Its random counts can check accounting and recovery."""

import os

import pytest

import nwqlib
from nwqlib.algorithms import ExpectationMethod, QFD
from nwqlib.algorithms.gcim import PencilSampling
from nwqlib.backends import IBMRuntimeBackend
from nwqlib.backends.inspection import NativeDepthCapRefusal
from nwqlib.execution import ExecutionLimits, Run
from nwqlib.operators import ingest_pauli
from nwqlib.problems import ingest_product


@pytest.fixture
def backend():
    return IBMRuntimeBackend(device="mock_chicago", account_name=os.environ["NWQLIB_IBM_ACCOUNT_NAME"],
                             instance=os.environ["NWQLIB_IBM_INSTANCE"])


def check_mock(run):
    # In job mode launch uses this exact device from the open Run.
    device = run.backend._backend(run._state["backend_context"])
    if (device.name != "mock_chicago" or device.is_mock is not True
            or device.service.active_instance() != run.backend.instance):
        pytest.fail("IBM must resolve mock_chicago as a mock on the requested instance")


def test_twirled_sampler_recovers_the_original_job(tmp_path, backend):
    backend = backend.revise(options_json='{"twirling":{"enable_measure":true,'
                                          '"num_randomizations":4,"shots_per_randomization":20}}')
    # Four randomizations of twenty shots for the single Z measurement.
    shots = 80
    problem = nwqlib.Expectation(state=[1., 1.], observable=ingest_pauli([("Z", 1.)], num_qubits=1))
    selected = nwqlib.plan(problem, method=ExpectationMethod(), shots=shots, seed=7)
    directory = tmp_path / "sampler"
    limits = ExecutionLimits(max_total_circuits=1, max_total_shots=shots)
    prepared = nwqlib.prepare(selected, backend=backend, directory=directory, limits=limits, progress=False)
    with prepared.run as run:
        check_mock(run)
        nwqlib.submit(prepared)
        (submission,) = run.trace.submissions
        assert submission.locator.job_id
        # A second submit of the same Prepared sends nothing while the job is pending.
        with pytest.raises(RuntimeError):
            nwqlib.submit(prepared)
        assert run.trace.jobs == 1 and run.trace.submissions == (submission,)

    with nwqlib.load_run(directory, backend=backend, progress=False) as run:
        check_mock(run)
        result = run.wait(timeout=300)
        (chunk,) = result.data.observations.chunks
        assert chunk.job == submission.locator.job_id
        assert chunk.returned_shots == sum(chunk.histogram().weights) == shots
        assert run.exposure["completed"]["shots"] == shots and run.trace.jobs == 1
        assert backend.reconcile(submission, (), run=run) == submission.locator
    with nwqlib.load_run(directory, backend=backend, progress=False) as run:
        assert run.result.content_id == result.content_id
        assert run.trace.jobs == 1


def test_qfd_checks_depth_across_shot_groups_before_sending_the_first_job(tmp_path, backend):
    """Two product settings precede two controlled evolutions in the first window.

    Each circuit's depth is checked as soon as it is compiled, so the first
    controlled evolution, deeper than 1, stops the window before the fourth
    circuit is compiled.
    """
    problem = nwqlib.Eigenproblem(A=ingest_pauli((("ZZ", 1.), ("XI", .5)), num_qubits=2))
    reference = ingest_product([[.6, .8], [1., 0.]])
    # The pilot has 130 shots for eight settings, so the first two get
    # 17 each and all others 16 each. IBM sends different counts separately.
    method = QFD(initial_state=reference, time_step=.5, powers=(0, 1), max_2q_depth=1,
                 sampling=PencilSampling(total_shots=520, pilot_fraction=.25))
    selected = nwqlib.plan(problem, method=method, seed=7)
    backend = backend.with_batching(max_circuits_per_job=4)
    with Run(selected, backend=backend, directory=tmp_path / "qfd", progress=False) as run:
        check_mock(run)
        with pytest.raises(NativeDepthCapRefusal) as refused:
            run.resume()
        first, second, third = run.prepared_artifacts
        assert [p.observation.shots for p in run.prepared_artifacts] == [17, 17, 16]
        assert all(p.native_depth.native_two_qubit_depth == 0 for p in (first, second))
        assert refused.value.prepared_id == third.content_id and refused.value.depth > 1
        assert run.trace.jobs == 0 and run.trace.events == ()

    # Reducing the job size separates the two shallow settings from the
    # deep one, which is still required and already compiled.
    smaller = backend.with_batching(max_circuits_per_job=2)
    with nwqlib.load_run(tmp_path / "qfd", backend=smaller, progress=False) as run:
        check_mock(run)
        with pytest.raises(NativeDepthCapRefusal) as reopened:
            run.resume()
        assert reopened.value.prepared_id == third.content_id
        assert run.trace.preparations == 3 and run.trace.jobs == 0


def test_cancelled_adapt_returns_without_the_twirling_split_that_refused_its_growth(tmp_path, backend):
    """An unspecified twirling split refuses the reference counts. Cancellation needs no measurement."""
    from nwqlib.algorithms.gcim import build_gcim_chemistry_problem

    molecule = build_gcim_chemistry_problem("H 0 0 0; H 0 0 .74", basis="sto-3g")
    backend = backend.revise(options_json='{"twirling":{"enable_measure":true}}')
    method = molecule.adapt_method(max_iterations=1, sampling=PencilSampling(total_shots=1024, pilot_fraction=.25))
    selected = nwqlib.plan(molecule.eigenproblem(), method=method, shots=128, seed=7)
    directory = tmp_path / "adapt"
    with pytest.raises(ValueError):
        nwqlib.prepare(selected, backend=backend, directory=directory, progress=False)
    for reopened in (False, True):
        with nwqlib.load_run(directory, backend=backend, progress=False) as run:
            check_mock(run)
            assert run.trace.preparations == run.trace.jobs == 0
            if not reopened:
                run.cancel()
            result = run.wait(timeout=0)
            assert (result.stop_reason, result.eigenvalue) == ("cancelled", None)
            assert run.trace.preparations == run.trace.jobs == 0
