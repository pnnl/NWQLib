"""Run one joint measurement on a hosted simulator and recover it from disk."""

import nwqlib
from nwqlib.algorithms import ExpectationMethod
from nwqlib.execution import ExecutionLimits
from nwqlib.operators import ingest_pauli


def check_expectation(backend, target, tmp_path):
    # On |01>, exchanging the qubits changes the sign of the ideal energy.
    # Compute the measured energy from this job's counts, including noisy outcomes.
    problem = nwqlib.Expectation(
        state=[0., 1., 0., 0.],
        observable=ingest_pauli((("ZI", 0.25), ("IZ", 0.75)), num_qubits=2),
    )
    plan = nwqlib.plan(problem, method=ExpectationMethod(), shots=64, seed=105)
    limits = ExecutionLimits(max_total_circuits=1, max_total_shots=64)
    path = tmp_path / "run"
    prepared = nwqlib.prepare(plan, backend=backend, directory=path, limits=limits, progress=False)
    with prepared.run as run:
        nwqlib.submit(prepared)
        run_id = run.run_id
    with nwqlib.load_run(path, backend=backend, progress=False) as run:
        result = run.wait(timeout=300)
        assert run.run_id == run_id and run.trace.preparations == 1
        submission, = run.trace.submissions
        chunk, = result.data.observations.chunks
        assert submission.locator.provider == backend.kind
        assert chunk.job == submission.locator.job_id
        assert run.prepared_artifact(chunk.prepared_id).target.name == target
        assert run.exposure["completed"] == dict(jobs=1, circuits=1, shots=64, provider_managed_sampling=0)
        histogram = chunk.histogram()
        assert histogram.width == 2 and sum(histogram.weights) == chunk.returned_shots == 64
        # ZI/4 + 3 IZ/4 in the order 00, 01, 10, 11. All terms and the
        # division by 64 are exactly representable in binary.
        diagonal = (1., -0.5, 0.5, -1.)
        assert result.value == sum(
            diagonal[index] * int(count)
            for index, count in zip(histogram.index_list(), histogram.weights, strict=True)
        ) / 64
    with nwqlib.load_run(path, backend=backend, progress=False) as run:
        assert run.wait(timeout=0).content_id == result.content_id
        assert run.trace.submissions == (submission,)
    assert nwqlib.load_result(result.save(tmp_path / "result")).content_id == result.content_id
