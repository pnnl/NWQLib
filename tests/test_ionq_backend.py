"""IonQ SDK conversion, local request limits and saved measurement layouts."""

import json
import warnings

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator
from scipy.linalg import expm

import nwqlib
from nwqlib.algorithms.expectation import ExpectationMethod
from nwqlib.backends.ionq import IonQBackend
from nwqlib.backends.results import remap_counts
from nwqlib.core.planning import ObservationSpec, RuntimeOptions
from nwqlib.execution import ExecutionLimits, Run
from nwqlib._prepared_execution import prepare_experiment, prepare_static
from test_expectation_current import problem


@pytest.fixture
def backend():
    return IonQBackend(device="simulator", noise_model="forte-1", max_input_bytes=65536, max_response_bytes=65536)


@pytest.fixture
def selected():
    return nwqlib.plan(problem(), method=ExpectationMethod(), shots=4, seed=7)


def convert(circuit, run):
    return run.backend.prepare(
        circuit, observation=ObservationSpec(kind="counts", shots=4), runtime=RuntimeOptions(seed=7),
        position=len(circuit.data), source_definitions=(), run=run, snapshot="conversion",
    )


def test_qpy_buffer_limit_refuses_before_charging_or_drawing_a_seed(tmp_path, backend, selected):
    with nwqlib.prepare(selected, backend=backend, directory=tmp_path / "ample").run as ample:
        seed = ample.prepared_artifacts[0].runtime.seed
    # The QPY buffer and its bytes copy can each occupy max_input_bytes.
    tight = ExecutionLimits(max_data_bytes=2 * backend.max_input_bytes - 1)
    with Run(selected, backend=backend, directory=tmp_path / "tight", limits=tight) as run:
        with pytest.raises(ValueError, match=r"run\.extend_limits\(max_data_bytes="):
            prepare_static(selected, run=run)
        assert run.trace.preparations == 0 and not run.trace.events
        run.extend_limits(max_data_bytes=1 << 30)
        prepare_static(selected, run=run)
        assert run.trace.preparations == 1 and run.prepared_artifacts[0].runtime.seed == seed


def test_restore_checks_data_limit_and_keeps_original_measurement_map(tmp_path, backend, selected):
    with nwqlib.prepare(selected, backend=backend, directory=tmp_path / "ample").run as run:
        record, = run.prepared_artifacts
        restored = backend.restore_native(record, run=run)
        assert restored.measurement_map == (0,) and restored.circuit is restored.input is None
    # The saved JSON needs room for four bytes per character when decoded.
    from _preparation_io import IO

    io = IO()
    io.limits = ExecutionLimits(max_data_bytes=4 * len(record.provider_options_json) - 1)
    with pytest.raises(ValueError, match="max_data_bytes"):
        backend.restore_native(record, run=io)


def test_a_missing_api_key_refuses_the_submission_before_the_run_records_a_job(tmp_path, backend, selected,
                                                                               monkeypatch):
    """Preparing a circuit needs no key, and submitting without one records no job, attempt or shots.

    The refusal leaves nothing uncertain to recover, so the same Run refuses the same way again rather than
    failing on a job that no request could have created.
    """
    monkeypatch.delenv(backend.token_env, raising=False)
    with Run(selected, backend=backend, directory=tmp_path / "run", progress=False) as run:
        with pytest.raises(ValueError, match=f"{backend.token_env} is unavailable"):
            run.resume()
        assert (run.trace.preparations, run.trace.jobs, run.trace.events) == (1, 0, ())
    with nwqlib.load_run(tmp_path / "run", backend=backend, progress=False) as run:
        with pytest.raises(ValueError, match=f"{backend.token_env} is unavailable"):
            run.resume()
        assert (run.trace.preparations, run.trace.jobs, run.trace.events) == (1, 0, ())


def test_batch_size_and_noise_model_apply_to_the_whole_request(tmp_path, backend, selected, monkeypatch):
    # The admission of a submission checks that a key is set and sends nothing.
    monkeypatch.setenv(backend.token_env, "not-sent")
    point = selected.resolve(selected.experiments[0].name)
    with Run(selected, backend=backend, directory=tmp_path / "batch") as run:
        native = prepare_experiment(point, run=run)._native
        # Even the inputs alone exceed this byte limit together. A single
        # request, including its envelope, must still fit.
        limit = len(json.dumps(backend._job_body((native,), run.run_id), separators=(",", ":")))
        narrow = backend.revise(max_input_bytes=limit)
        narrow.admit_submission((native,), run=run)
        count = limit // len(json.dumps(native.input, separators=(",", ":"))) + 1
        batch = (native,) * count
        with pytest.raises(ValueError, match=rf"IonQ request exceeds its limit of {limit} bytes"):
            narrow.admit_submission(batch, run=run)
        body = backend._job_body(batch, run.run_id)
        assert body["backend"] == "simulator" and body["noise"] == {"model": "forte-1"}
        assert body["settings"]["error_mitigation"]["debiasing"] is False
        circuits = body["input"]["circuits"]
        assert all("noise" not in circuit for circuit in circuits)
        assert [c["name"] for c in circuits] == [f"nwqlib:{run.run_id}:{i}" for i in range(count)]


def test_public_converter_preserves_units_and_nontrivial_measured_wires(backend, selected, tmp_path):
    qc = QuantumCircuit(3, 3)
    qc.rx(0.125, 2)
    qc.measure(2, 0)
    qc.measure(0, 2)
    with Run(selected, backend=backend, directory=tmp_path / "converter") as run:
        prep = convert(qc, run)
    # The QIS rotation keeps its angle in radians.
    assert prep.native.input["circuit"][0]["rotation"] == 0.125
    assert prep.native.measurement_map == (2, None, 0)
    # Qubit 2 becomes classical bit 0 and qubit 0 becomes bit 2. The
    # unmeasured middle qubit cannot split a classical outcome.
    indices, counts = remap_counts(np.array([4, 6, 1], dtype=np.uint64),
                                   np.array([3, 2, 1], dtype=np.int64), prep.native.measurement_map)
    assert dict(zip(indices.tolist(), counts.tolist(), strict=True)) == {0b001: 5, 0b100: 1}
    indices, counts = remap_counts([5, 1], [3, 1], (0, 1))
    assert indices.tolist() == [1] and counts.tolist() == [4]


@pytest.mark.parametrize("device, noise_model, match", [
    ("qpu.forte-1", "forte-1", "device='simulator'"),
    ("simulator", None, "ideal simulator ignores shots"),
])
def test_a_noise_model_needs_the_simulator_and_the_ideal_simulator_is_refused_before_any_request(
        backend, selected, tmp_path, device, noise_model, match):
    connection = backend.revise(device=device, noise_model=noise_model)
    with pytest.raises(ValueError, match=match):
        nwqlib.prepare(selected, backend=connection, directory=tmp_path / "refused", progress=False)


@pytest.mark.parametrize("device, noise_model, warn", [
    ("qpu.forte-1", None, True),
    ("simulator", "forte-1", False),
    ("simulator", "aria-1", True),
])
def test_only_targets_outside_the_checked_noise_model_warn_once_per_run(
        backend, selected, tmp_path, device, noise_model, warn):
    connection = backend.revise(device=device, noise_model=noise_model)
    point = selected.resolve(selected.experiments[0].name)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with Run(selected, backend=connection, directory=tmp_path / "notice") as run:
            prepare_experiment(point, run=run)
            prepare_experiment(point, run=run)
            assert run.trace.preparations == 2
    messages = [str(warning.message) for warning in caught if "IonQ" in str(warning.message)]
    assert len(messages) == int(warn)


def test_qis_lowering_keeps_dense_unitaries_exact(backend, selected, tmp_path):
    # Qiskit's usual synthesis loses rotations of order 1e-6 here.
    # The 4x4 matrix reconstructed from the lowered gates agrees with
    # SciPy's exponential within 1e-13, allowing for roundoff.
    rng = np.random.default_rng(3)
    x = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    unitary = expm(-1e-6j * (x + x.conj().T) / 2)
    qc = QuantumCircuit(2, 2)
    qc.append(UnitaryGate(unitary), [0, 1])
    qc.measure([0, 1], [0, 1])
    with Run(selected, backend=backend, directory=tmp_path / "dense") as run:
        prep = convert(qc, run)
        merge = QuantumCircuit(1, 1)
        merge.rz(0.1, 0)
        merge.rz(0.2, 0)
        merge.measure(0, 0)
        assert convert(merge, run).native.circuit.count_ops().get("rz", 0) == 2
    body = prep.native.circuit.remove_final_measurements(inplace=False)
    assert np.abs(Operator(body).data - unitary).max() <= 1e-13
    assert prep.transformation.startswith("exact dense-unitary synthesis")
    assert prep.probability_window_exclusions is None


def test_qis_receipt_records_the_final_layout_of_a_relabeled_lowering(backend, selected, tmp_path):
    # Without a coupling map, level 2 elides both SWAPs and relabels the
    # wires. The measurement map must follow that permutation.
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.x(1)
    qc.swap(0, 1)
    qc.swap(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    with Run(selected, backend=backend.revise(optimization_level=2), directory=tmp_path / "relabeled") as run:
        prep = convert(qc, run)
    assert prep.logical_to_native == prep.native.measurement_map == (1, 2, 0)
