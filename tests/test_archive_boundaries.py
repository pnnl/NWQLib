"""Small persistence failures retain operation context and scientific data."""

import shutil
import sqlite3

import numpy as np
import pytest

from nwqlib._run_journal import LocalJournal


def test_journal_lock_and_lost_folder_have_owned_context(tmp_path):
    folder = tmp_path / "durable"
    folder.mkdir()
    path = folder / "run.sqlite"
    journal = LocalJournal(path, 4096, create=True)
    try:
        with pytest.raises(BlockingIOError) as caught:
            LocalJournal(path, 4096, create=False)
        assert str(path) in " ".join(caught.value.__notes__)
        journal.commit((("example", "before", 1),))
        shutil.rmtree(folder)
        with pytest.raises(sqlite3.Error) as caught:
            journal.commit((("example", "after", 2),))
        assert str(path) in " ".join(caught.value.__notes__)
    finally:
        journal.close()


def test_noise_archive_preserves_parameters_channels_and_qubit_associations(tmp_path, monkeypatch):
    import nwqlib as nw
    from nwqlib.algorithms import ExpectationMethod
    from nwqlib.backends import AerBackend
    from nwqlib._prepared_execution import Run
    from nwqlib._run_archive import _load_noise_model, _noise_model_data
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator
    from qiskit_aer.noise import NoiseModel, QuantumError, ReadoutError
    from test_prepared_execution import same_native

    circuit = QuantumCircuit(1)
    circuit.h(0)
    circuit.rz(.37, 0)
    error = QuantumError(circuit)
    # Basis gates other than Aer's default select another lowering target,
    # which NoiseModel.to_dict does not record.
    model = NoiseModel(basis_gates=["cx", "u"])
    model.add_all_qubit_quantum_error(error, ["x"])
    model.add_quantum_error(error, ["h"], [1])
    model.add_all_qubit_readout_error(ReadoutError([[.9, .1], [.3, .7]]))
    model.add_readout_error(ReadoutError([[.8, .2], [.4, .6]]), [1])
    saved = model.to_dict()
    monkeypatch.setattr(NoiseModel, "from_dict", lambda *a: pytest.fail("deprecated loader called"))
    restored = _load_noise_model(_noise_model_data(model))
    same_native(restored.to_dict(), saved)
    assert restored.basis_gates == model.basis_gates
    quantum = restored._default_quantum_errors["x"]
    expected = np.diag(np.exp(1j*np.array([-.37/2, .37/2]))) @ (np.array([[1, 1], [1, -1]])/np.sqrt(2))
    np.testing.assert_allclose(Operator(quantum.circuits[0]).data, expected, atol=2e-15, rtol=0)
    assert quantum.id == error.id
    plan = nw.plan(nw.Expectation(state=[1., 0.], observable=[[1., 0.], [0., -1.]]),
        method=ExpectationMethod(), shots=8, seed=7)
    backend = AerBackend.from_noise_model(model)
    with Run(plan, backend=backend) as baseline:
        expected_result = baseline.wait()
    with Run(plan, backend=backend, directory=tmp_path / "noise") as run:
        run.checkpoint({"cached": True})
    metadata = AerBackend.model_validate_json(backend.model_dump_json())
    with nw.load_run(tmp_path / "noise", backend=metadata) as run:
        same_native(run.backend._bound_noise_model().to_dict(), saved)
        # Aer's NoiseModel equality also compares basis gates.
        assert run.backend._bound_noise_model() == model
        assert run.trace.jobs == 0
        actual = run.wait()
        assert actual.value == expected_result.value
        assert sum(chunk.returned_shots for chunk in actual.data.observations.chunks) == 8
        assert sum(chunk.returned_shots for chunk in expected_result.data.observations.chunks) == 8


def test_a_run_or_result_saved_in_another_shared_format_is_refused_with_its_remedy(tmp_path):
    """Loading reads the shared format label before it restores a Plan, and refuses another label with a remedy.

    A Run folder and a Result folder are saved by this version, and their
    labels are then set to the previous shared formats, as a folder written
    by an earlier version carries them. Each refusal names the folder's
    label and the one this version reads, and says to plan and run again.
    """
    import json

    import nwqlib as nw
    from nwqlib.algorithms import ExpectationMethod
    from nwqlib.operators import ingest_pauli
    from nwqlib.problems import Expectation
    from nwqlib.problems.inputs import ingest_occupation
    from nwqlib._run_journal import RUN_FORMAT
    from nwqlib.saved_evidence import RESULT_FORMAT

    plan = nw.plan(Expectation(state=ingest_occupation("1", num_qubits=1),
                               observable=ingest_pauli((("Z", 1.0),), num_qubits=1)),
                   method=ExpectationMethod(), shots=8, seed=7)
    prepared = nw.prepare(plan, directory=tmp_path / "run", progress=False)
    with prepared.run as run:
        nw.submit(prepared)
        run.wait().save(tmp_path / "result")
    for name, label in (("run/run.json", "nwqlib.run/25"), ("result/result.json", "nwqlib.result/18")):
        path = tmp_path / name
        path.write_text(json.dumps(dict(json.loads(path.read_text()), format=label)))
    with pytest.raises(ValueError, match=f"'nwqlib.run/25' is not '{RUN_FORMAT}'.*run the Plan again"):
        nw.load_run(tmp_path / "run")
    with pytest.raises(ValueError, match=f"'nwqlib.result/18'. This NWQLib reads only '{RESULT_FORMAT}'.*"
                                         "plan and run the problem again"):
        nw.load_result(tmp_path / "result")
