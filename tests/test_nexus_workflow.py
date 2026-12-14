"""Check local Nexus preparation and the records written before upload."""

import numpy as np
import pytest

import nwqlib
from nwqlib.algorithms.expectation import ExpectationMethod
from nwqlib.backends.nexus import NexusBackend
from nwqlib.execution import ExecutionLimits, Run
from test_expectation_current import problem


@pytest.fixture
def backend():
    return NexusBackend(project="local", device="H2-1LE", max_input_bytes=100_000, max_cost_hqc=0)


@pytest.fixture
def stop_before_upload(monkeypatch):
    """Interrupt the Run when it checks capacity after saving the local circuit."""
    pytest.importorskip("pytket.extensions.qiskit")
    check = Run.check_capacity

    def stop(run, **kwargs):
        if run._state["remote_preparations"]:
            raise InterruptedError("local circuit saved")
        return check(run, **kwargs)

    monkeypatch.setattr(Run, "check_capacity", stop)


def test_nexus_saves_the_synthesis_of_its_local_lowering_with_the_local_data(tmp_path, backend, stop_before_upload):
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import UnitaryGate
    from qiskit.quantum_info import random_unitary
    from nwqlib.operators import ingest_pauli
    from test_dense_synthesis import _dense_synthesis_work

    state = QuantumCircuit(2)
    state.append(UnitaryGate(random_unitary(4, seed=71).data), [0, 1])
    observable = ingest_pauli((("ZZ", 1.),), num_qubits=2)
    plan = nwqlib.plan(nwqlib.Expectation(state=state, observable=observable),
                       method=ExpectationMethod(), shots=4, seed=7)
    path = tmp_path / "run"
    with pytest.raises(InterruptedError, match="local circuit saved"):
        nwqlib.prepare(plan, backend=backend, directory=path, progress=False)
    with nwqlib.load_run(path, backend=backend, progress=False) as run:
        pending, = run._state["remote_preparations"].values()
        assert pending.status == "local" and pending.upload_id is None
        assert run.trace.synthesis_work == _dense_synthesis_work(2)
        data = backend.restore_preparation(run._state["journal"].read_payload(pending.local_data), run=run)
        assert data.snapshot == pending.snapshot
        run.cancel()
        assert run._state["remote_preparations"][pending.preparation_id].status == "cancelled"


def test_a_qls_remote_preparation_saves_its_phase_record_with_its_local_data(tmp_path, backend, stop_before_upload):
    from nwqlib import LinearSystem, NormalizedExpectation
    from nwqlib.algorithms.qls import QLS
    from nwqlib.operators import ingest_pauli

    selected = nwqlib.plan(LinearSystem(A=np.array([[1.0, 0.3], [0.3, 0.6]]), b=[0.8, -0.4]),
                           method=QLS(block_encoding="dense_dilation"),
                           output=NormalizedExpectation(observable=ingest_pauli((("Z", 1.0),), num_qubits=1)),
                           shots=4, seed=7)
    path = tmp_path / "run"
    with pytest.raises(InterruptedError, match="local circuit saved"):
        nwqlib.prepare(selected, backend=backend, directory=path, progress=False)
    with nwqlib.load_run(path, backend=backend, progress=False) as run:
        pending, = run._state["remote_preparations"].values()
        assert pending.status == "local" and pending.upload_id is None
        identity, = pending.logical.evidence
        assert [entry["identity"] for entry in run._state["cache_rows"]["method"]["method_context"]["phases"]] == [identity]


def test_result_allowances_are_admitted_before_any_remote_request(tmp_path, backend):
    # The download allowance for one bit is 1 + 8 bytes per shot.
    chosen = nwqlib.plan(problem(), method=ExpectationMethod(), shots=10_000, seed=7)
    with Run(chosen, backend=backend, directory=tmp_path / "run", progress=False,
             limits=ExecutionLimits(max_data_bytes=84_000)) as run:
        with pytest.raises(ValueError, match="90000 bytes exceeds this Run's max_data_bytes=84000"):
            run.resume()
        assert run.trace.preparations == run.trace.jobs == 0


def test_an_over_limit_pooled_query_is_refused_before_any_preparation_or_submission(tmp_path, backend):
    from nwqlib import Eigenproblem
    from nwqlib._prepared_execution import prepare_static
    from nwqlib.algorithms.qpe import SPE

    # The third query pools 21 repeats. At 1000 shots it exceeds the
    # 10000-shot limit of one H2 program even though earlier queries fit.
    eigenproblem = Eigenproblem(A=np.diag([.25, -.5]))
    method = SPE(initial_state=[0, 1], overlap_lower_bound=1.)
    over = nwqlib.plan(eigenproblem, method=method, shots=1000, seed=17)
    with Run(over, backend=backend, directory=tmp_path / "over") as run:
        with pytest.raises(ValueError, match=r"requests 21000 shots, outside the inclusive per-program range \[1, 10000\]"):
            prepare_static(over, run=run)
        assert run.trace.preparations == run.trace.jobs == 0
    inside = nwqlib.plan(eigenproblem, method=method, shots=100, seed=17)
    for experiment in inside.experiments:
        _, observation = inside.resolve(experiment.name).resolved_observation(inside)
        backend.target_for(observation)
