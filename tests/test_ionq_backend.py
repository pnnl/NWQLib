"""Public IonQ conversion with injected HTTP; no provider or simulation calls."""

import json
import nwqlib
from nwqlib._run_archive import load as load_run
from nwqlib.algorithms.expectation import ExpectationMethod
from test_expectation_current import problem
from types import SimpleNamespace
import pytest
from requests.exceptions import ConnectionError
from nwqlib.backends.ionq import IonQBackend
from nwqlib.core.planning import ObservationSpec, RuntimeOptions
from nwqlib._prepared_execution import (
    Run,
    prepare_experiment as prepare,
    refresh_submissions,
    submit_experiment as submit,
    submit_detached,
)


@pytest.fixture
def api(monkeypatch):
    """Supply offline job, child and artifact responses with independent failure controls and a
    request counter.
    """
    import requests

    exchanges = []
    state = SimpleNamespace(
        status="completed",
        histogram={"0": 3, "1": 1},
        fail_read=False,
        lose_ack=False,
        artifact_format="ionq.result.histogram.json.v1",
        children=None,
        variants=None,
        debiasing=False,
        posts=0,
        body=None,
        fail_child=None,
        fail_artifact=None,
        failure=None,
        child_status={"child-a": "completed", "child-b": "completed"},
        child_overrides={},
        jobs=[],
        histograms={},
        reported={},
    )

    class Response:
        status_code = 200

        def __init__(self, payload):
            self.raw = self
            self.payload = json.dumps(payload).encode()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            pass

        def read(self, amt, *, decode_content):
            assert decode_content is True  # requests leaves raw content-encoded bodies undecoded.
            part, self.payload = self.payload[:amt], self.payload[amt:]
            return part

    def request(method, url, **kwargs):
        """Route synthetic responses by the original parent/child identity and expose changed
        artifact or lost-ack cases.

        Each POST takes the next (job id, histogram) of `state.jobs` when one is left, so separate
        single-circuit jobs get their own ids and counts. Otherwise every job has the fixed id
        original-ionq-job. Every job reports the backend of the request, and `state.reported` adds
        or replaces fields of each job reply, such as the noise model a simulator job reports.
        """
        assert url.startswith("https://api.ionq.co/v0.4/")
        assert kwargs["timeout"] == 30.0 and kwargs["stream"] and (not kwargs["allow_redirects"])
        exchanges.append((method, url, kwargs))
        if method == "POST":
            state.posts += 1
            state.body = json.loads(kwargs["data"])
            if state.lose_ack:
                raise requests.ConnectionError("accepted request lost acknowledgement")
            job = "original-ionq-job"
            if state.jobs:
                job, state.histograms[job] = state.jobs.pop(0)
            return Response({"id": job, "status": "submitted"})
        if method == "PUT":
            state.status = "canceled"
            return Response({"id": "original-ionq-job"})
        if state.fail_read:
            raise requests.ConnectionError("original IonQ retrieval interruption")
        batch = state.body is not None and state.body["type"] == "ionq.multi-circuit.v1"
        if batch:
            child_id = url.split("/jobs/")[1].split("/")[0]
            if child_id == state.fail_child:
                raise state.failure or requests.ConnectionError("original child retrieval interruption")
            if "/artifacts/" in url:
                if child_id == state.fail_artifact:
                    raise state.failure
                return Response({"0": 3, "1": 1} if child_id == "child-a" else {"0": 1, "1": 3})
            if child_id == "original-ionq-job":
                return Response(
                    dict(
                        dict(
                            id=child_id,
                            backend=state.body["backend"],
                            type="ionq.multi-circuit.v1",
                            status=state.status,
                            shots=4,
                            child_job_ids=state.children or ["child-b", "child-a"],
                            metadata=state.body["metadata"],
                        ),
                        **state.reported,
                    )
                )
            index = {"child-a": 0, "child-b": 1}[child_id]
            child = dict(
                id=child_id,
                backend=state.body["backend"],
                type="ionq.circuit.v1",
                parent_job_id="original-ionq-job",
                name=state.body["input"]["circuits"][index]["name"],
                status=state.child_status[child_id],
                shots=4,
                settings={"error_mitigation": {"debiasing": False}},
                results={state.artifact_format: {"id": "raw-" + child_id, "format": state.artifact_format}},
            )
            child.update(state.reported)
            child.update(state.child_overrides.get(child_id, {}))
            return Response(child)
        job = url.split("/jobs/")[1].split("/")[0]
        histogram = state.histograms.get(job, state.histogram)
        if "/artifacts/" in url:
            return Response(histogram)
        return Response(
            dict(
                dict(
                    id=job,
                    backend=state.body["backend"],
                    type="ionq.circuit.v1",
                    status=state.status,
                    shots=sum(histogram.values()) if job in state.histograms else 4,
                    child_job_ids=state.children,
                    settings={"error_mitigation": {"debiasing": state.debiasing}},
                    output={"error_mitigation": {"debiasing": {"variants": state.variants}}},
                    results={state.artifact_format: {"id": "raw-artifact", "format": state.artifact_format}},
                ),
                **state.reported,
            )
        )

    monkeypatch.setenv("NWQLIB_IONQ_API_KEY", "injected-test-key")
    monkeypatch.setattr(requests, "request", request)
    backend = IonQBackend(device="qpu.forte-1", max_input_bytes=65536, max_response_bytes=65536)
    return (state, backend, exchanges)


def test_public_counts_reach_finite_pauli_analysis_and_repeat_restore(tmp_path, api):
    state, backend, exchanges = api
    method, selected = selection()
    path = tmp_path / "ionq.sqlite"
    with Run(selected, backend=backend, directory=path) as run:
        with pytest.warns(UserWarning, match="offline"):
            handle = handle_for(selected, backend, run)
        receipt = submit_detached((handle,), run=run)
        state.fail_read = True
        with pytest.raises(ConnectionError, match="retrieval interruption"):
            refresh_submissions(run=run)
        assert run.trace.submissions[0].locator == receipt.locator and run.trace.jobs == 1
    state.fail_read = False
    with load_run(path, backend=backend) as run:
        (chunk,) = refresh_submissions(run=run)
        histogram = chunk.histogram()
        assert histogram.width == 1 and dict(zip(histogram.index_list(), histogram.weights.tolist())) == {0: 3, 1: 1}
        assert chunk.returned_shots == 4 and chunk.job == "original-ionq-job"
        assert run.collect(chunk) and (not run.collect(chunk))
        result = method.analyze(selected, run.data, settings={})
        assert result.value == 1.5
    reads = len(exchanges)
    with load_run(path, backend=backend) as run:
        assert not refresh_submissions(run=run)
        assert len(exchanges) == reads and state.posts == 1 and (run.trace.jobs == 1)


def test_detached_booking_of_a_setting_is_resumed_without_a_second_job(tmp_path, api):
    """A setting booked with `submit_detached` is the reopened Run's acquisition of that setting.

    The fixture's job returns three shots of 0 and one of 1 for <I + Z>, so the Result is 1 + (3 - 1)/4 = 1.5.
    Resuming reads the original attempt, and later calls send no request to start another job.
    """
    state, backend, _ = api
    _, selected = selection()
    path = tmp_path / "manual.sqlite"
    with Run(selected, backend=backend, directory=path) as run:
        (item,) = submit_detached((handle_for(selected, backend, run),), run=run).items
    with load_run(path, backend=backend) as run:
        assert run.resume().result.value == 1.5
        run.resume()
        run.wait(timeout=0)
        (event,) = run.trace.events
        (chunk,) = run.observations.chunks
        assert (event.attempt, event.shots, chunk.attempt, chunk.returned_shots) == (item.attempt, 4, item.attempt, 4)
        assert state.posts == 1 and run.trace.jobs == 1


def test_two_detached_bookings_of_one_setting_stop_resume_and_stay_retrievable(tmp_path, api):
    """Two jobs booked directly for one setting give it no owner, so resume starts no job and keeps both.

    After resume has read both jobs, each attempt's data is still returned by its original attempt.
    """
    state, backend, _ = api
    _, selected = selection()
    path = tmp_path / "twice.sqlite"
    with Run(selected, backend=backend, directory=path) as run:
        for _ in range(2):
            submit_detached((handle_for(selected, backend, run),), run=run)
    with load_run(path, backend=backend) as run:
        for call in (run.resume, lambda: run.wait(timeout=0)):
            with pytest.raises(RuntimeError, match="2 measurements submitted directly"):
                call()
        assert not refresh_submissions(run=run) and state.posts == 2 and run.trace.jobs == 2
        chunks = [run.completed_observation(event.attempt) for event in run.trace.events]
        assert [(chunk.attempt, chunk.returned_shots) for chunk in chunks] == [
            (event.attempt, 4) for event in run.trace.events]
        assert all(run.collect(chunk) for chunk in chunks)


@pytest.mark.parametrize("case", ["raw", "fitted", "compiler_version"])
def test_two_basis_expectation_combines_ionq_jobs_whose_circuits_use_different_gates(tmp_path, api, monkeypatch,
                                                                                     case):
    """<0.25 I + 1.5 Z - 0.5 X> on |0> from one IonQ job per setting, where the Z circuit only measures and X rotates first.

    raw: Z returns 6:2 (mean +1/2) and X 3:5 (mean -1/4), so the value is 1/4 + (3/2)(1/2) - (1/2)(-1/4) = 9/8.
    Swapping the two histograms gives -3/8, reversing both signs -5/8, and both 7/8. The value stays after
    reopening the Run and from the saved Result, with every HTTP request refused.
    fitted: binary readout mitigation with Z 5:3, X 3:5 and calibrations 7:1 (zero) and 2:6 (one). The
    calibration means 3/4 and -1/2 give contrast 5/8 and offset 1/8, so the corrected means are 1/5 and -3/5
    and the value is 1/4 + (3/2)(1/5) - (1/2)(-3/5) = 17/20.
    compiler_version: the X circuit is prepared under another qiskit-ionq version, so the two receipts have
    different compiler contexts and the analysis refuses after both jobs have returned.
    """
    import uuid

    import requests
    from nwqlib.backends import connection
    from nwqlib.evidence.binary import BinaryReadoutMitigation

    state, backend, _ = api
    replies = ([(6, 2), (3, 5)] if case != "fitted" else [(5, 3), (3, 5), (7, 1), (2, 6)])
    jobs = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"ionq-two-basis-{case}-{index}")) for index in range(len(replies))]
    state.jobs = [(job, {"0": zero, "1": one}) for job, (zero, one) in zip(jobs, replies)]
    method = ExpectationMethod(mitigation=BinaryReadoutMitigation(calibration_shots=8) if case == "fitted" else None)
    selected = nwqlib.plan(problem((("I", .25), ("Z", 1.5), ("X", -.5))), method=method, shots=8, seed=17)
    prepared = nwqlib.prepare(selected, backend=backend, directory=tmp_path / "run", progress=False)
    if case == "compiler_version":
        packages = connection.environment
        monkeypatch.setattr(connection, "environment", lambda names: tuple(
            item.revise(version="0.0.1") if item.name == "qiskit-ionq" else item for item in packages(names)))
    with nwqlib.submit(prepared) as run:
        if case == "compiler_version":
            with pytest.raises(ValueError, match="matching actual target/compiler/readout context"):
                run.wait(timeout=1, poll_interval=0)
        else:
            result = run.wait(timeout=1, poll_interval=0)
        chunks = run.observations.chunks
        assert [(chunk.job, tuple(chunk.histogram().weights.tolist()), chunk.returned_shots) for chunk in chunks] == [
            (job, reply, 8) for job, reply in zip(jobs, replies)]
        receipts = [run.prepared_artifact(chunk.prepared_id) for chunk in chunks[:2]]
    assert [receipt.native_basis for receipt in receipts] == [("measure",), ("measure", "rx", "ry")]
    assert state.posts == len(replies)
    if case == "compiler_version":
        assert receipts[0].compiler.version != receipts[1].compiler.version == "0.0.1"
        return
    expected = 9 / 8 if case == "raw" else 17 / 20
    assert result.value == pytest.approx(expected, abs=1e-14)
    if case == "raw":
        monkeypatch.setattr(requests, "request", lambda *args, **kwargs: pytest.fail("reanalysis contacted IonQ"))
        with load_run(tmp_path / "run", backend=backend) as run:
            assert run.wait(timeout=0).value == result.value and run.trace.jobs == 2
        assert nwqlib.load_result(result.save(tmp_path / "result")).analyze().value == pytest.approx(9 / 8, abs=1e-14)


def test_one_post_lost_ack_stays_uncertain_and_never_resubmits(tmp_path, api, monkeypatch):
    state, backend, exchanges = api
    _, selected = selection()
    state.lose_ack = True
    path = tmp_path / "lost.sqlite"
    with Run(selected, backend=backend, directory=path) as run:
        with pytest.raises(ConnectionError, match="lost acknowledgement"):
            run.resume()
        assert run.trace.submissions[0].status == "uncertain"
    with load_run(path, backend=backend) as run:
        assert not refresh_submissions(run=run)
        assert run.trace.jobs == 1 and run.trace.events[0].shots == 4
        assert run.trace.submissions[0].locator is None and state.posts == 1 and (len(exchanges) == 1)
        from nwqlib.execution import RunFailed

        exposure = run.exposure
        monkeypatch.setattr("nwqlib._prepared_execution.sleep",
                            lambda *args: pytest.fail("unrecoverable IonQ outcome entered polling"))
        with pytest.raises(RunFailed) as caught:
            run.wait(timeout=0)
        assert caught.value.stage == "recovery" and caught.value.status == "uncertain"
        assert run.exposure == exposure
        assert state.posts == 1 and len(exchanges) == 1


def test_limits_known_before_a_charge_or_a_request_refuse_with_nothing_counted(api, tmp_path):
    """Two refusals whose remedy must work, because nothing has been spent when they are decided.

    A saved circuit's QPY buffer of twice max_input_bytes is known from the configuration, so a smaller
    max_data_bytes refuses before the preparation's charge and draw, and extend_limits continues with the seed
    of an ample Run. The body of a whole batch is known from the saved requests, so a total above
    max_input_bytes refuses before the submission is saved, though each circuit fits alone.
    """
    from nwqlib.execution import ExecutionLimits

    state, backend, _ = api
    _, selected = selection()
    with Run(selected, backend=backend, directory=tmp_path / "ample") as ample:
        ample.resume()
        seed = next(iter(ample._state["workflow_items"].values())).runtime.seed
    state.posts = 0
    with Run(selected, backend=backend, directory=tmp_path / "tight",
             limits=ExecutionLimits(max_data_bytes=2 * backend.max_input_bytes - 1)) as run:
        with pytest.raises(ValueError, match=r"run\.extend_limits\(max_data_bytes="):
            run.resume()
        assert run.trace.preparations == 0 and not run._state["workflow_items"] and state.posts == 0
        run.extend_limits(max_data_bytes=1 << 30)
        run.resume()
        assert run.trace.preparations == 1 and state.posts == 1
        assert next(iter(run._state["workflow_items"].values())).runtime.seed == seed
    state.posts = 0
    with Run(selected, backend=backend, directory=tmp_path / "sized") as sizing:
        handle = handle_for(selected, backend, sizing)
        body = len(json.dumps(handle._native.input, separators=(",", ":")))
        limit = max(handle.record.payload.bytes, 2 * body)
        count = limit // body + 1
    narrow = backend.model_copy(update=dict(max_input_bytes=limit))
    with Run(selected, backend=narrow, directory=tmp_path / "batch") as run:
        handle = handle_for(selected, narrow, run)
        with pytest.raises(ValueError, match=rf"IonQ request exceeds its limit of {limit} bytes.*max_input_bytes={limit}"):
            submit_detached((handle,) * count, run=run)
        assert run.trace.submissions == () and run.trace.events == () and state.posts == 0


def test_sync_pending_then_same_job_completes_and_cancel_preserves_exposure(api, tmp_path):
    state, backend, _ = api
    _, selected = selection()
    with Run(selected, backend=backend, directory=tmp_path / "pending") as run:
        handle = handle_for(selected, backend, run)
        state.status = "started"
        pending = submit(handle, run=run)
        assert pending.status == "acknowledged"
        assert run.trace.submissions[0].locator.job_id == "original-ionq-job"
        assert run.cancel(reason="explicit test cancellation")
        assert not refresh_submissions(run=run)
        assert state.posts == 1 and run.trace.jobs == 1 and (run.trace.events[0].shots == 4)
        assert run.trace.submissions[0].status == "cancelled"


@pytest.mark.parametrize("gateset", ["qis", "native"])
def test_public_converter_preserves_units_and_nontrivial_measured_wires(api, gateset, tmp_path):
    """Nontrivial measurement maps expose endianness errors while QIS/native gate parameters keep
    their original units.
    """
    from qiskit import QuantumCircuit
    from qiskit_ionq import GPIGate, ZZGate

    state, original, _ = api
    backend = original.revise(gateset=gateset)
    qc = QuantumCircuit(3, 3)
    if gateset == "native":
        qc.append(GPIGate(0.125), [2])
        qc.append(ZZGate(0.2), [0, 2])
    else:
        qc.rx(0.125, 2)
    qc.measure(2, 0)
    qc.measure(0, 2)
    _, selected = selection()
    with Run(selected, backend=backend, directory=tmp_path / "converter") as run:
        prep = backend.prepare(
            qc,
            observation=ObservationSpec(kind="counts", shots=4),
            runtime=RuntimeOptions(seed=7),
            position=len(qc.data),
            source_definitions=(),
            run=run,
            snapshot="mapping",
        )
        gates = prep.native.input["circuit"]
        if gateset == "native":
            assert gates[0]["phase"] == 0.125 and gates[1]["angle"] == 0.2
        else:
            assert gates[0]["rotation"] == 0.125
        assert prep.native.measurement_map == (2, None, 0)
        result = backend._decode(
            {"4": 3, "1": 1},
            artifact_format="ionq.result.histogram.json.v1",
            native=prep.native,
            shots=4,
            job_id="mapped",
            run=run,
        )
        assert dict(zip(*(array.tolist() for array in result.raw_output["counts"]))) == {0b001: 3, 0b100: 1}
        # A v2 output_all key lists qubit 0 first: decimal 4 (qubit 2) is "001" and decimal 1 (qubit 0) is "100".
        result2 = backend._decode(
            {"histogram": {"registers": {"output_all": {"001": 3, "100": 1}}}},
            artifact_format="ionq.result.histogram.json.v2",
            native=prep.native,
            shots=4,
            job_id="mapped",
            run=run,
        )
        assert all((new == old).all() for new, old in zip(result2.raw_output["counts"], result.raw_output["counts"], strict=True))


@pytest.mark.parametrize(
    "change,match",
    [
        ({"artifact_format": "ionq.result.probabilities.json.v2"}, "no raw histogram"),
        # The documented output mapping with debiasing variants, and debiasing reported as the boolean true.
        ({"variants": [{"id": "variant-0"}]}, "debiasing=False"),
        ({"reported": {"output": {"error_mitigation": {"debiasing": True}}}}, "debiasing=False"),
    ],
)
def test_foreign_populations_and_probabilities_never_publish_counts(api, change, match, tmp_path):
    state, backend, _ = api
    _, selected = selection()
    for key, value in change.items():
        setattr(state, key, value)
    with Run(selected, backend=backend, directory=tmp_path / "refused") as run:
        handle = handle_for(selected, backend, run)
        submit(handle, run=run)
        with pytest.raises(ValueError, match=match):
            refresh_submissions(run=run)
        assert run.trace.jobs == 1 and (not run._state["by_attempt"])


def test_batch_reordered_children_partial_failure_and_restore_preserve_populations(tmp_path, api):
    """A running parent costs one GET per poll and no child read. After it completes, an
    interrupted child read keeps the reordered association already validated, and both
    children are then collected from the one parent submission.
    """
    state, backend, exchanges = api
    _, selected = selection()
    path = tmp_path / "children.sqlite"
    state.status = "started"
    state.child_status["child-a"] = "started"
    with Run(selected, backend=backend, directory=path) as run:
        handle = handle_for(selected, backend, run)
        receipt = submit_detached((handle, handle), run=run)
        assert state.body["settings"]["error_mitigation"]["debiasing"] is False and "noise" not in state.body
        assert [entry["name"] for entry in state.body["input"]["circuits"]] == [
            f"nwqlib:{receipt.submission_id}:0",
            f"nwqlib:{receipt.submission_id}:1",
        ]
        reads = len(exchanges)
        assert not refresh_submissions(run=run)
        assert [url.rsplit("/", 1)[1] for _, url, _ in exchanges[reads:]] == ["original-ionq-job"]
        assert [item.attempt for item in run.trace.submissions[0].items] == [item.attempt for item in receipt.items]
        assert run.trace.jobs == 1 and sum((event.shots for event in run.trace.events)) == 8
    state.status = "completed"
    state.child_status["child-a"] = "completed"
    state.fail_child = "child-a"
    with load_run(path, backend=backend) as run:
        with pytest.raises(ConnectionError, match="child retrieval interruption"):
            refresh_submissions(run=run)
        items = run.trace.submissions[0].items
        assert [item.child_job for item in items] == [None, "child-b"]
        assert not run._state["by_attempt"] and run.trace.jobs == 1
    state.fail_child = None
    with load_run(path, backend=backend) as run:
        first, second = refresh_submissions(run=run)
        assert first.chunk == "1" and first.job == "child-b"
        histogram = first.histogram()
        assert histogram.width == 1 and dict(zip(histogram.index_list(), histogram.weights.tolist())) == {0: 1, 1: 3}
        assert second.chunk == "0" and second.job == "child-a" and (second.attempt != first.attempt)
        histogram = second.histogram()
        assert histogram.width == 1 and dict(zip(histogram.index_list(), histogram.weights.tolist())) == {0: 3, 1: 1}
        assert run.collect(first) and run.collect(second)
        assert [item.child_job for item in run.trace.submissions[0].items] == ["child-a", "child-b"]
        assert state.posts == 1 and sum((event.returned_shots for event in run.trace.events)) == 8
        assert run.trace.submissions[0].status == "completed"
    reads = len(exchanges)
    with load_run(path, backend=backend) as run:
        assert not refresh_submissions(run=run) and len(exchanges) == reads
        assert len(run._state["by_attempt"]) == 2 and run.trace.jobs == 1
    artifact_reads = [url for method, url, _ in exchanges if "/artifacts/" in url]
    assert len(artifact_reads) == 2


def test_forte_1_emulator_requests_its_noise_model_and_reads_qubit_0_first(tmp_path, api, monkeypatch):
    """The Forte 1 emulator receives backend "simulator" with noise model forte-1, and its raw v2 counts reach the Result.

    The reply has the fields of a completed emulator job: the requested model with the seed IonQ chose,
    debiasing false in the settings and as a boolean in the output, and only the v2 histogram, here 16 shots
    of "10". A v2 key lists qubit 0 first, so every shot has qubit 0 in |1> and qubit 1 in |0>, and
    <0.5 IZ + 0.25 ZI> = 0.5 (-1) + 0.25 (+1) = -1/4. Reading qubit 0 last would give +1/4. The reopened Run
    returns the saved value without contacting IonQ.
    """
    import requests
    from nwqlib import Expectation
    from nwqlib.operators import ingest_pauli
    from nwqlib.problems.inputs import ingest_occupation

    state, original, _ = api
    backend = original.revise(device="simulator", noise_model="forte-1")
    assert backend.content_id != backend.revise(noise_model="aria-1").content_id
    state.artifact_format = "ionq.result.histogram.json.v2"
    state.histogram = {"histogram": {"registers": {"output_all": {"10": 16}}}}
    state.reported = dict(shots=16, noise={"model": "forte-1", "seed": 1907877745}, output={"error_mitigation": {
        "debiasing": False, "symmetry_verification": {"applied": False, "num_allowed_states": None}}})
    two = Expectation(state=ingest_occupation("00", num_qubits=2),
                      observable=ingest_pauli((("IZ", .5), ("ZI", .25)), num_qubits=2))
    selected = nwqlib.plan(two, method=ExpectationMethod(), shots=16, seed=7)
    prepared = nwqlib.prepare(selected, backend=backend, directory=tmp_path / "run", progress=False)
    with nwqlib.submit(prepared) as run:
        assert run.wait(timeout=1, poll_interval=0).value == -0.25
        (chunk,) = run.observations.chunks
        receipt = run.prepared_artifact(chunk.prepared_id)
    assert {key: state.body[key] for key in ("type", "backend", "noise", "shots", "settings")} == {
        "type": "ionq.circuit.v1", "backend": "simulator", "noise": {"model": "forte-1"}, "shots": 16,
        "settings": {"error_mitigation": {"debiasing": False}}}
    assert receipt.target.name == "simulator:forte-1" and state.posts == 1
    assert chunk.returned_shots == 16 and chunk.histogram().weights.tolist() == [16]
    monkeypatch.setattr(requests, "request", lambda *args, **kwargs: pytest.fail("reopening contacted IonQ"))
    with load_run(tmp_path / "run", backend=backend) as run:
        assert run.wait(timeout=0).value == -0.25 and run.trace.jobs == 1


def test_an_emulator_batch_names_its_noise_model_once_for_all_its_circuits(tmp_path, api):
    """A two-circuit emulator job carries the noise model at the top level, and its children, which report the
    model and the seed of their parent, are both collected."""
    state, original, _ = api
    backend = original.revise(device="simulator", noise_model="forte-1")
    state.reported = {"noise": {"model": "forte-1", "seed": 1907877745}}
    _, selected = selection()
    with Run(selected, backend=backend, directory=tmp_path / "batch") as run:
        handle = handle_for(selected, backend, run)
        submit_detached((handle, handle), run=run)
        chunks = refresh_submissions(run=run)
    assert (state.body["type"], state.body["backend"], state.body["noise"]) == (
        "ionq.multi-circuit.v1", "simulator", {"model": "forte-1"})
    assert not any("noise" in circuit for circuit in state.body["input"]["circuits"])
    assert sorted(chunk.job for chunk in chunks) == ["child-a", "child-b"] and state.posts == 1


@pytest.mark.parametrize("device, noise_model, match", [
    ("qpu.forte-1", "forte-1", "device='simulator'"),
    ("simulator", None, "ideal simulator ignores shots"),
    ("simulator", "ideal", "ideal simulator ignores shots"),
])
def test_a_noise_model_needs_the_simulator_and_the_ideal_simulator_is_refused_before_any_request(
        api, tmp_path, device, noise_model, match):
    _, original, exchanges = api
    backend = original.revise(device=device, noise_model=noise_model)
    _, selected = selection()
    with pytest.raises(ValueError, match=match):
        nwqlib.prepare(selected, backend=backend, directory=tmp_path / "refused", progress=False)
    assert not exchanges


@pytest.mark.parametrize("reported", [None, "aria-1", "ideal"])
def test_an_emulator_job_counts_only_under_the_noise_model_it_requested(api, tmp_path, reported):
    """A reply may omit the optional noise field. A reply that reports another model, ideal included, publishes
    no counts."""
    state, original, _ = api
    backend = original.revise(device="simulator", noise_model="forte-1")
    if reported is not None:
        state.reported = {"noise": {"model": reported, "seed": 1619449062}}
    _, selected = selection()
    with Run(selected, backend=backend, directory=tmp_path / "reported") as run:
        submit(handle_for(selected, backend, run), run=run)
        if reported is None:
            (chunk,) = refresh_submissions(run=run)
            assert chunk.returned_shots == 4
        else:
            with pytest.raises(ValueError, match=f"reports noise model '{reported}'"):
                refresh_submissions(run=run)
            assert run.trace.jobs == 1 and not run._state["by_attempt"]


@pytest.mark.parametrize("device, noise_model, notice", [
    ("qpu.forte-1", None, "IonQ QPUs have offline SDK/API qualification only"),
    ("simulator", "forte-1", None),
    ("simulator", "aria-1", "noise model 'aria-1' has offline SDK/API qualification only; live checks used "
                            "noise model 'forte-1'"),
])
def test_only_runs_outside_the_live_checked_noise_model_warn_about_offline_scope(api, tmp_path, device, noise_model,
                                                                                  notice):
    """Every public Method ran live on the simulator with forte-1, so its Run gives no scope warning. A QPU Run and
    a Run with another noise model warn once, at the first of two preparations, about their offline-only checks."""
    import warnings

    _, original, exchanges = api
    backend = original.revise(device=device, noise_model=noise_model)
    _, selected = selection()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with Run(selected, backend=backend, directory=tmp_path / "notice") as run:
            handle_for(selected, backend, run)
            handle_for(selected, backend, run)
            assert run.trace.preparations == 2
    messages = [str(warning.message) for warning in caught if "IonQ" in str(warning.message)]
    assert len(messages) == (0 if notice is None else 1) and all(notice in message for message in messages)
    assert not exchanges


def selection():
    method = ExpectationMethod()
    return method, nwqlib.plan(problem(), method=method, shots=4, seed=7)


def handle_for(selected, backend, run):
    return prepare(selected.resolve(selected.experiments[0].name), run=run, runtime=RuntimeOptions(seed=7))


def test_restore_admits_before_json_and_keeps_original_measurement_map(monkeypatch):
    from dataclasses import replace
    import numpy as np
    from nwqlib.backends import ionq
    from nwqlib.backends.results import remap_counts
    from test_nexus_backend import IO
    from nwqlib.execution import ExecutionLimits

    backend = IonQBackend(device="qpu.forte-1", max_input_bytes=65536, max_response_bytes=65536)
    record = SimpleNamespace(
        provider_options_json=json.dumps(dict(measurement_map=[2, None, 0], num_qubits=3)),
        observation=ObservationSpec(kind="counts", shots=4),
        classical_layout=(),
        population="unknown",
    )
    run = IO()
    restored = backend.restore_native(record, run=run)
    assert restored.measurement_map == (2, None, 0) and restored.circuit is restored.input is None
    result = backend._decode(
        {"4": 3, "1": 1},
        artifact_format="ionq.result.histogram.json.v1",
        native=restored,
        shots=4,
        job_id="mapped",
        run=run,
    )
    assert dict(zip(*(array.tolist() for array in result.raw_output["counts"]))) == {0b001: 3, 0b100: 1}
    # NumPy int64 counts map to the same classical counts as the provider's Python integers.
    mapped = remap_counts(np.array([4, 1], dtype=np.uint64), np.array([3, 1], dtype=np.int64), restored.measurement_map)
    assert dict(zip(*(array.tolist() for array in mapped))) == {0b001: 3, 0b100: 1}
    # An identity map over the first two of three qubits drops the unmeasured q2 of every state.
    prefix = replace(restored, measurement_map=(0, 1))
    result = backend._decode({"5": 3, "1": 1}, artifact_format="ionq.result.histogram.json.v1", native=prefix,
                             shots=4, job_id="prefix", run=run)
    assert dict(zip(*(array.tolist() for array in result.raw_output["counts"]))) == {0b01: 4}
    # A circuit wider than 64 qubits, which prepare admits, keeps the mapping route with Python integers.
    wide = replace(restored, num_qubits=65, measurement_map=(64, 0))
    result = backend._decode({str((1 << 64) | 1): 2, "1": 1, "2": 1}, artifact_format="ionq.result.histogram.json.v1",
                             native=wide, shots=4, job_id="wide", run=run)
    assert result.raw_output["counts"] == {"11": 2, "10": 1, "00": 1}
    # Classical position 64 takes qubit 1 on both artifact formats.
    # Both routes publish positive counts after mapping the provider entries.
    tall = replace(restored, measurement_map=(2, None, 0) + (None,) * 61 + (1,), shots=12)
    expected = {"0" * 62 + "100": 2, "0" * 64 + "1": 3, "1" + "0" * 61 + "101": 7}
    decimal = {"0": 0, "1": 2, "4": 3, "7": 7}
    for artifact, histogram in (("ionq.result.histogram.json.v1", decimal),
                                ("ionq.result.histogram.json.v2",
                                 {"histogram": {"registers": {"output_all": {format(int(key), "03b")[::-1]: count
                                                                             for key, count in decimal.items()}}}})):
        run.calls.clear()
        result = backend._decode(histogram, artifact_format=artifact, native=tall, shots=12, job_id="tall", run=run)
        assert result.raw_output["counts"] == expected and run.calls == [4 * (65 + 64)]
    run.limits = ExecutionLimits(max_data_bytes=10)
    monkeypatch.setattr(ionq.json, "loads", lambda *a, **k: pytest.fail("JSON parsed before admission"))
    with pytest.raises(ValueError, match="max_data_bytes"):
        backend.restore_native(record, run=run)


def _array_route_native():
    from nwqlib.backends.ionq import _PreparedIonQ

    return _PreparedIonQ(circuit=None, input=None, shots=100_000, measurement_map=(), classical_layout=(),
                         num_qubits=0, metadata={"observation": ObservationSpec(kind="counts", shots=4)})


def test_decode_refuses_below_its_byte_estimate_before_the_state_array(monkeypatch):
    # Sixteen entries and four classical bits: 16*(4+64) = 1,088 bytes.
    from dataclasses import replace
    import numpy as np
    from test_nexus_backend import IO
    from nwqlib.execution import ExecutionLimits

    backend = IonQBackend(device="qpu.forte-1", max_input_bytes=65536, max_response_bytes=65536)
    native = replace(_array_route_native(), num_qubits=4, measurement_map=(0, 1, 2, 3))
    histogram = {str(state): 1 for state in range(16)}
    run = IO()
    run.limits = ExecutionLimits(max_data_bytes=1_087)
    with monkeypatch.context() as patch:
        patch.setattr(np, "empty", lambda *a, **k: pytest.fail("state array allocated before admission"))
        with pytest.raises(ValueError, match="max_data_bytes"):
            backend._decode(histogram, artifact_format="ionq.result.histogram.json.v1", native=native, shots=16,
                            job_id="cap", run=run)
    run.limits = ExecutionLimits(max_data_bytes=1_088)
    result = backend._decode(histogram, artifact_format="ionq.result.histogram.json.v1", native=native, shots=16,
                             job_id="cap", run=run)
    assert result.raw_output["counts"][0].tolist() == list(range(16))


def test_response_reader_holds_at_most_one_byte_past_the_cap(monkeypatch):
    """An oversized body is rejected after at most max_response_bytes + 1 bytes are read.

    A fixed 64 KiB read size lets the reader take up to 64 KiB - 1 bytes past
    the cap before it rejects the body, and the 200,000-byte excess detects
    that.
    """
    import requests

    cap, excess = 100_000, 200_000
    body = json.dumps({"id": "x" * (cap + excess - 10)}).encode()
    assert len(body) == cap + excess
    delivered = []

    class Response:
        """Serves ``body`` through both the streaming iterator and the raw reader, counting bytes."""

        status_code = 200

        def __init__(self):
            self.raw = self
            self.offset = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            pass

        def read(self, amt, *, decode_content):
            assert decode_content is True
            part = body[self.offset:self.offset + amt]
            self.offset += len(part)
            delivered.append(len(part))
            return part

        def iter_content(self, chunk_size):
            while part := self.read(chunk_size, decode_content=True):
                yield part

    monkeypatch.setenv("NWQLIB_IONQ_API_KEY", "injected-test-key")
    monkeypatch.setattr(requests, "request", lambda method, url, **kwargs: Response())
    backend = IonQBackend(device="qpu.forte-1", max_input_bytes=65536, max_response_bytes=cap)
    run = SimpleNamespace(check_data=lambda size: None)
    with pytest.raises(ValueError, match="exceeds max_response_bytes"):
        backend._request("GET", "jobs/cap", run=run)
    assert sum(delivered) == cap + 1


def test_a_histogram_beyond_max_response_bytes_is_refused_at_preparation(api, tmp_path):
    """Four shots on three qubits have at most four histogram entries of 3 + 1 + 4 bytes each, 32 bytes,
    inside the 44-byte fixed structure of the v2 format."""
    from qiskit import QuantumCircuit

    _, original, exchanges = api
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.measure([0, 1, 2], [0, 1, 2])
    _, selected = selection()
    for cap in (75, 76):
        backend = original.revise(max_response_bytes=cap)
        with Run(selected, backend=backend, directory=tmp_path / str(cap)) as run:
            def prepare_circuit():
                return backend.prepare(qc, observation=ObservationSpec(kind="counts", shots=4),
                                       runtime=RuntimeOptions(seed=7), position=len(qc.data),
                                       source_definitions=(), run=run, snapshot="cap")
            if cap == 75:
                with pytest.raises(ValueError, match="at least 76"):
                    prepare_circuit()
            else:
                assert prepare_circuit().native.num_qubits == 3
    assert not exchanges


def test_qis_lowering_keeps_dense_unitaries_exact(api, tmp_path, monkeypatch):
    # Qiskit's own Rx/Ry/Rz/CX lowering of this near-identity unitary errs by
    # about 1e-6 per entry. The expected matrix is SciPy's exponential. The
    # default level 0 receives the exact synthesis and reaches the transpiler,
    # where two Rz rotations stay two.
    import numpy as np
    from scipy.linalg import expm
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import UnitaryGate
    from qiskit.quantum_info import Operator

    state, original, _ = api
    backend = original.revise(gateset="qis", optimization_level=0)
    lowered = []
    convert = IonQBackend._convert
    monkeypatch.setattr(IonQBackend, "_convert", lambda self, circuit: lowered.append(circuit) or convert(self, circuit))
    synthesized, synthesize = [], Run._exact_dense_unitaries
    monkeypatch.setattr(Run, "_exact_dense_unitaries", lambda self, circuit: synthesized.append(circuit) or synthesize(self, circuit))
    rng = np.random.default_rng(3)
    x = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    unitary = expm(-1e-6j * (x + x.conj().T) / 2)
    qc = QuantumCircuit(2, 2)
    qc.append(UnitaryGate(unitary), [0, 1])
    qc.measure([0, 1], [0, 1])
    _, selected = selection()
    with Run(selected, backend=backend, directory=tmp_path / "dense") as run:
        prep = backend.prepare(qc, observation=ObservationSpec(kind="counts", shots=4),
                               runtime=RuntimeOptions(seed=7), position=len(qc.data),
                               source_definitions=(), run=run, snapshot="dense")
        merge = QuantumCircuit(1, 1)
        merge.rz(0.1, 0)
        merge.rz(0.2, 0)
        merge.measure(0, 0)
        backend.prepare(merge, observation=ObservationSpec(kind="counts", shots=4), runtime=RuntimeOptions(seed=7),
                        position=len(merge.data), source_definitions=(), run=run, snapshot="merge")
    assert lowered[1].count_ops().get("rz", 0) == 2
    assert len(synthesized) == 2
    body = lowered[0].remove_final_measurements(inplace=False)
    assert np.abs(Operator(body).data - unitary).max() <= 1e-13
    assert prep.transformation.startswith("exact dense-unitary synthesis")
    assert prep.probability_window_exclusions is None


def test_qis_receipt_records_the_final_layout_of_a_relabeled_lowering(api, tmp_path):
    # Without a coupling map, level 2 elides the two SWAPs and relabels the
    # wires after them. The receipt records Qiskit's final layout [1, 2, 0]
    # instead of the identity; the measurement map follows the relabeling.
    from qiskit import QuantumCircuit

    _, original, _ = api
    backend = original.revise(gateset="qis", optimization_level=2)
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.x(1)
    qc.swap(0, 1)
    qc.swap(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    _, selected = selection()
    with Run(selected, backend=backend, directory=tmp_path / "relabeled") as run:
        prep = backend.prepare(qc, observation=ObservationSpec(kind="counts", shots=4),
                               runtime=RuntimeOptions(seed=7), position=len(qc.data),
                               source_definitions=(), run=run, snapshot="relabeled")
    assert prep.logical_to_native == (1, 2, 0)
