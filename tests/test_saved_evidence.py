"""Actual saved arrays, source associations and explicit Result reanalysis."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import sympy as sp

import nwqlib
from nwqlib.algorithms.qhd import QHD
from nwqlib.backends import qiskit_aer
from nwqlib.problems import Optimization


@pytest.fixture
def supplied_qhd(monkeypatch):
    raw = np.zeros(8, dtype=np.complex128)
    raw[0], raw[1], raw[2], raw[4] = 0.5j, 0.5, -0.5j, -0.5
    calls = []

    def acquire(native):
        calls.append(native)
        return SimpleNamespace(
            raw_output={"statevector": raw},
            metadata={
                "native_job_id": "supplied-eight-amplitudes",
                "statevector_semantics": "pre_final_measurement",
            },
        )

    monkeypatch.setattr(qiskit_aer, "_submit_aer_execution", acquire)
    x = sp.Symbol("x")
    problem = Optimization(objective=(x - sp.Rational(1, 5)) ** 2, variables=(x,), bounds=((-1.0, 1.0),))
    plan = nwqlib.plan(
        problem, method=QHD(num_grid_points=3, num_steps=1, total_time=0.1, keep_state=True), seed=7
    )
    return SimpleNamespace(plan=plan, raw=raw, calls=calls)


def test_qhd_saved_array_and_reanalysis_keep_actual_coordinates(tmp_path, monkeypatch, supplied_qhd):
    case = supplied_qhd
    result = nwqlib.solve(case.plan)
    assert len(case.calls) == 1 and result.valid_mass == 0.75 and result.invalid_mass == 0.25
    path = result.save(tmp_path / "result")

    def forbidden(*a, **k):
        raise AssertionError("load attempted planning, native work or publication")

    monkeypatch.setattr(QHD, "plan", forbidden)
    monkeypatch.setattr(qiskit_aer, "_prepare_aer_execution", forbidden)
    monkeypatch.setattr(qiskit_aer, "_submit_aer_execution", forbidden)
    import nwqlib.artifacts as artifacts

    monkeypatch.setattr(artifacts, "sha256", forbidden)
    restored = nwqlib.load_result(path)
    handle = restored.data.artifact(restored.artifact)
    assert type(handle.array) is np.ndarray and isinstance(handle.array.base, np.memmap)
    assert not handle.array.flags.writeable
    np.testing.assert_array_equal(handle.array, case.raw)
    again = restored.analyze()
    assert again.data is restored.data and again.marginals.array.tolist() == [[0.25, 0.25, 0.25]]
    assert again.valid_mass == 0.75 and again.invalid_mass == 0.25 and again.candidate_indices == (1,)
    assert again.objective == pytest.approx(0.04, abs=1e-15, rel=0)
    assert again.origin.invocation_id != result.origin.invocation_id
    assert again.contribution_ids == result.contribution_ids and len(case.calls) == 1


@pytest.mark.parametrize("damage", ["shape", "dtype", "missing"])
def test_saved_array_layout_corruption_rejects_without_scientific_reanalysis(
    tmp_path, monkeypatch, supplied_qhd, damage
):
    result = nwqlib.solve(supplied_qhd.plan)
    path = result.save(tmp_path / damage)
    saved = json.loads((path / "result.json").read_text())
    array = path / saved["data"]["artifacts"][0]["array"]
    if damage == "missing":
        array.unlink()
    else:
        with array.open("wb") as stream:
            np.save(
                stream,
                np.zeros(
                    4 if damage == "shape" else 8, dtype=np.complex128 if damage == "shape" else np.float64
                ),
            )
    monkeypatch.setattr(QHD, "analyze", lambda *a, **k: pytest.fail("damaged archive reached analysis"))
    with pytest.raises((ValueError, FileNotFoundError)):
        nwqlib.load_result(path)
    assert len(supplied_qhd.calls) == 1


def test_saved_source_text_does_not_choose_executable_owner(tmp_path, monkeypatch, supplied_qhd):
    result = nwqlib.solve(supplied_qhd.plan)
    path = result.save(tmp_path / "data")
    saved = json.loads((path / "result.json").read_text())
    saved["selection"]["method"] = "os.system"
    (path / "result.json").write_text(json.dumps(saved))
    import importlib

    monkeypatch.setattr(
        importlib, "import_module", lambda *a: pytest.fail("saved source selected arbitrary import")
    )
    with pytest.raises(ValueError, match="Method|method"):
        nwqlib.load_result(path)


def test_saved_native_layout_preserves_compact_and_declared_inputs(tmp_path, monkeypatch):
    from scipy import sparse
    from nwqlib._choice_archive import ArchiveFiles
    from nwqlib.operators import inputs as operators
    from nwqlib.problems import inputs as states

    state_inputs = [states.ingest_vector([1., 2.]), states.ingest_vector([1j, 2.]),
                    states.ingest_vector([0., 0.]), states.ingest_product([[0., 0.], [1., 0.]]),
                    states.ingest_product([[1j, 1.], [1., 0.]]),
                    states.ingest_occupation("10", num_qubits=2)]
    state_inputs += [states.StateInput.from_record(state_inputs[0].to_record())]
    dense = operators.ingest_dense(np.diag([1., 2.]))
    operator_inputs = [dense, operators.ingest_dense(np.diag([1j, 2j])),
                       operators.ingest_sparse(sparse.csr_matrix(np.diag([1., 2.]))),
                       operators.ingest_sparse(sparse.csc_array(np.diag([1j, 2j]))),
                       operators.ingest_pauli([("Z", 1.)], num_qubits=1),
                       operators.ingest_periodic_stencil(num_qubits=2, mass=.2, diffusion=.1),
                       operators.OperatorInput.from_record(dense.to_record())]
    # A band, a Cartesian pair and a supplied block encoding keep their own
    # data. The binary64 values below need all 53 bits, so a lossy save
    # would change them.
    from qiskit import QuantumCircuit
    from nwqlib.core.records import InputRef, Source
    from nwqlib.subroutines.block_encoding.core import BlockEncoding
    band = operators.ingest_band([0, 1, -1], [1.1, -.3+.1j, -.3-.1j], num_qubits=2)
    circuit = QuantumCircuit(2)
    circuit.ry(.3, 0)
    circuit.cx(0, 1)
    supplied = operators.ingest_block_encoding(
        BlockEncoding(circuit=circuit, alpha=1.1, num_ancillas=1, system_qubits=1, error_bound=.1,
                      implementation="supplied", metadata={}),
        reference=InputRef(identity="user:L", representation="block_encoding",
                           source=Source(name="user", version="1", domain="test", reference="declared")),
        hermitian=True, lower_bound=-.3)
    operator_inputs += [band, operators.ingest_cartesian(band, operators.ingest_pauli([("ZI", .7)], num_qubits=2)),
                        supplied]
    files = ArchiveFiles(tmp_path, 100_000)
    state_data = [files.write_state(f"state-{i}", state) for i, state in enumerate(state_inputs)]
    operator_data = [files.write_operator(f"operator-{i}", op) for i, op in enumerate(operator_inputs)]
    # Sharing is retained by the archive owner, not copied by layout validation.
    repeated = files.write_operator("same", dense)
    assert repeated["array"] == operator_data[0]["array"]
    monkeypatch.setattr(operators, "_digest", lambda *a: pytest.fail("load rehashed native input"))
    monkeypatch.setattr(states, "normalize_physical_vector_with_scale", lambda *a: pytest.fail("load normalized"))
    reopened = ArchiveFiles(tmp_path, 100_000)
    for original, data in zip(state_inputs, state_data, strict=True):
        restored = reopened.read_state(data)
        assert restored.to_record() == original.to_record()
        for name in ("_physical", "_direction"):
            a, b = getattr(original, name), getattr(restored, name)
            if a is None:
                assert b is None
            else:
                np.testing.assert_array_equal(a, b)
                assert a.dtype == b.dtype and not b.flags.writeable
    for original, data in zip(operator_inputs, operator_data, strict=True):
        assert reopened.read_operator(data).to_record() == original.to_record()
    assert reopened.read_operator(operator_data[7]).band() == band.band()
    parts = reopened.read_operator(operator_data[8]).cartesian_parts()
    assert parts.dissipative.band() == band.band() and parts.hamiltonian.pauli_terms().labels() == (("ZI", .7+0j),)
    restored = reopened.read_operator(operator_data[9]).supplied_block_encoding()
    assert (restored.encoding.alpha, restored.encoding.error_bound, restored.lower_bound, restored.hermitian) == (
        1.1, .1, -.3, True)
    assert restored.encoding.circuit == circuit
    assert reopened.read_operator(repeated)._data is reopened.read_operator(operator_data[0])._data


@pytest.mark.parametrize("fault", ["realization", "population"])
def test_save_refuses_an_observation_that_differs_from_its_attempt_or_receipt(tmp_path, fault):
    """A saved count table must describe the preparation and population it came from."""
    from dataclasses import replace
    from _hadamard_method import HadamardPauliExpectation
    from nwqlib.execution import ObservationView
    from nwqlib.operators import ingest_pauli

    problem = nwqlib.Expectation(state=[1.0, 1j], observable=ingest_pauli((("Y", 1.0),), num_qubits=1))
    result = nwqlib.solve(problem, method=HadamardPauliExpectation(), shots=8, seed=7)
    data = result.data
    chunk, = data.observations.chunks
    if fault == "realization":
        other = nwqlib.plan(problem, method=HadamardPauliExpectation(), shots=16, seed=7)
        altered = chunk.revise(realization_id=other.resolve(other.experiments[0].name).content_id)
    else:
        altered = chunk.revise(population="unknown")
    event, = data.trace.events
    view = ObservationView(chunks=(altered,))
    trace = data.trace.revise(events=(event.revise(observation_id=altered.content_id),))
    revised = result.revise(observation_id=view.content_id, contribution_ids=(altered.content_id,))
    forged = revised._attach(result.plan, replace(data, observations=view, trace=trace))
    with pytest.raises(ValueError, match="differs from its actual preparation and completed attempt"):
        forged.save(tmp_path / fault)
    assert not (tmp_path / fault).exists()
