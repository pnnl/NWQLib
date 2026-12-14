"""The shots and measurement visits of one complete run (Plan.measurements), against independent counts and actual runs."""

from collections import Counter
from fractions import Fraction
from math import floor

import numpy as np
import pytest

import nwqlib
from nwqlib import Eigenproblem, estimate
from nwqlib.algorithms import RWPE
from nwqlib.operators import ingest_pauli
from nwqlib.scientist import ComparisonRow
from test_run_lifecycle import CountsMethod, selected


def value(quantity):
    """The integer of an exact or conditional count, None for an unavailable one."""
    return None if quantity.interpretation == "unavailable" else quantity.fact.value.numerator


def counts(measured):
    return value(measured.requested_shots), value(measured.visits), value(measured.shots_per_point)


def stage_counts(stage):
    return value(stage.shots), value(stage.visits), value(stage.shots_per_point)


def run_counts(result):
    """The shots and the measurement visits that the actual run requested."""
    events = result.data.trace.events
    return sum(event.shots for event in events), len(events)


def stage_shots(result, stage):
    return sum(chunk.returned_shots for chunk in result.data.observations.chunks
               if {b.parameter: b.value for b in chunk.bindings}["stage"] == stage)


def two_stage(family, total_shots, pilot_fraction=0.3, one=False):
    """Three settings, or one with ``one``, measured in a pilot and a main stage.

    FixedGCIM on A = Z in the real basis (|0>, |+>) has one group and real
    parts only, so m = b + b(b - 1)/2 = 3 settings, and the basis (|0>,)
    has m = 1. Lanczos with Krylov dimension 2 on Z + 0.1 X measures the
    three unknown moments 1, 2 and 3, and dimension 1 only moment 1.
    """
    from nwqlib.algorithms import FixedGCIM, Lanczos
    from nwqlib.algorithms.gcim import PencilSampling
    from nwqlib.algorithms.lanczos import SensitivitySampling

    if family == "gcim":
        method = FixedGCIM(basis=([1, 0],) if one else ([1, 0], [1, 1]), sampling=PencilSampling(
            total_shots=total_shots, pilot_fraction=pilot_fraction))
        problem = Eigenproblem(A=ingest_pauli((("Z", 1.0),), num_qubits=1))
    else:
        method = Lanczos(initial_state=[2**-.5, 2**-.5], krylov_dimension=1 if one else 2, sampling=SensitivitySampling(
            total_shots=total_shots, pilot_fraction=pilot_fraction))
        problem = Eigenproblem(A=ingest_pauli((("Z", 1.0), ("X", 0.1)), num_qubits=1))
    return nwqlib.plan(problem, method=method, seed=7)


def test_two_stage_plans_request_their_budget_with_each_familys_pilot_rounding():
    """B = 100 and f = 0.3 over m = 3 settings: PencilSampling pilots 29 shots and SensitivitySampling 30.

    PencilSampling floors the exact rational value of the stored binary64 f
    times B, which is below 30 because the stored 0.3 is below 3/10.
    SensitivitySampling truncates the binary64 product 0.3 * 100, which
    rounds to 30.0. Both clamp to [2m, B - 2m] = [6, 94] and spend B in total
    over 2m = 6 measurement visits. The actual runs request the same.
    """
    pilots = {"gcim": floor(Fraction(0.3) * 100), "lanczos": int(0.3 * 100)}
    for family, pilot in pilots.items():
        selected_plan = two_stage(family, 100)
        measured = selected_plan.measurements
        assert selected_plan.shots is None
        assert counts(measured) == (100, 6, None)
        assert [(stage.name, value(stage.shots), value(stage.visits)) for stage in measured.stages] == [
            ("pilot", pilot, 3), ("main", 100 - pilot, 3)]
        assert "requested_shots=100, visits=6, shots_per_point=varies" in str(selected_plan)
        workload = estimate(selected_plan)
        assert workload.measurements == measured
        assert workload.quantity("settings").interpretation == "unavailable"
        result = nwqlib.solve(selected_plan)
        assert run_counts(result) == (100, 6)
        assert (stage_shots(result, 0), stage_shots(result, 1)) == (pilot, 100 - pilot)


def test_a_two_stage_budget_below_four_shots_per_setting_is_refused_when_it_plans():
    """B = 4m = 12 gives both stages 2m = 6 shots. B = 11 cannot give two shots per setting per stage.

    Six shots over three settings with at least two each are exactly two per
    visit in both stages, so the whole run requests 2 per visit, as the
    actual run does. Both families refuse B = 11 when they plan, with the
    minimum 12.
    """
    for family in ("gcim", "lanczos"):
        selected_plan = two_stage(family, 12, pilot_fraction=0.5)
        exact = selected_plan.measurements
        assert counts(exact) == (12, 6, 2) and [stage_counts(s) for s in exact.stages] == [(6, 3, 2), (6, 3, 2)]
        assert [event.shots for event in nwqlib.solve(selected_plan).data.trace.events] == [2] * 6
    with pytest.raises(ValueError, match="at least 4m = 12"):
        two_stage("gcim", 11)
    with pytest.raises(ValueError, match=r"at least 4k = 12 shots for k = 3 .* but is 11\. Raise total_shots"):
        two_stage("lanczos", 11)


def test_a_lanczos_plan_that_leaves_a_needed_moment_unmeasured_has_no_count():
    """SensitivitySampling needs every moment of degree 0 to 2d - 1, known or measured.

    With Krylov dimension 1 the pencil needs mu_1. For A = Z, `degrees=()`
    measures nothing and leaves mu_1 unknown, so the counts are unavailable
    with the reason that `solve` raises. For A = I, mu_1 = 0 is
    known and the same Plan really requests nothing. With dimension 2,
    `degrees=(1,)` leaves degrees 2 and 3.
    """
    from nwqlib.algorithms import Lanczos
    from nwqlib.algorithms.lanczos import SensitivitySampling

    def lanczos(terms, d=1, degrees=()):
        return nwqlib.plan(Eigenproblem(A=ingest_pauli(terms, num_qubits=1)), method=Lanczos(
            initial_state=[2**-.5, 1j * 2**-.5], krylov_dimension=d, degrees=degrees,
            sampling=SensitivitySampling(total_shots=100, pilot_fraction=.5)), seed=7)

    known = lanczos((("I", 1.0),))
    assert counts(known.measurements) == (0, 0, None)
    for selected_plan, missing in ((lanczos((("Z", 1.0),)), "1"), (lanczos((("Z", 1.0), ("X", .1)), 2, (1,)), "2, 3")):
        measured = selected_plan.measurements
        assert counts(measured) == (None, None, None)
        assert measured.requested_shots.fact.reason.endswith(f"degrees {missing}. Plan with degrees=None, which "
                                                             "measures them all")
        with pytest.raises(ValueError) as refused:
            nwqlib.solve(selected_plan)
        assert str(refused.value) == measured.requested_shots.fact.reason


@pytest.mark.parametrize("family", ["gcim", "lanczos"])
def test_one_setting_spends_each_stage_budget_whole(family):
    """B = 100, f = 0.3, m = 1: the one setting receives the pilot budget and then the whole main budget.

    The pilots are 29 and 30 shots as above, clamped to [2m, B - 2m] =
    [2, 98]. Since the two visits request different shots, the run has no
    common shot count per visit.
    """
    pilot = {"gcim": 29, "lanczos": 30}[family]
    selected_plan = two_stage(family, 100, one=True)
    measured = selected_plan.measurements
    assert counts(measured) == (100, 2, None) and measured.shots_per_point.fact.availability == "not_applicable"
    assert [stage_counts(s) for s in measured.stages] == [(pilot, 1, pilot), (100 - pilot, 1, 100 - pilot)]
    assert [event.shots for event in nwqlib.solve(selected_plan).data.trace.events] == [pilot, 100 - pilot]


def test_a_lanczos_result_keeps_the_allocation_its_run_decided(tmp_path, monkeypatch):
    """B = 1400, f = 0.2 over the moments 1, 2, 3, the guide's example: the pilot requests 94, 93, 93, the main stage 1120.

    The Result names, by degree, the requests and returns of both stages as
    the Run's observations record them, and the floors of the decision: the
    uniform main split (374, 373, 373) caps each floor at 2 + (U - 2)//2 =
    (188, 187, 187), above the pilot shots returned. Reanalysis at another
    cutoff, `load_result` and a reopened Run read that decision and decode no
    pilot chunk. The same data analyzed without the Run's iteration state
    carry no allocation.
    """
    from dataclasses import replace

    from nwqlib.algorithms.lanczos import numerical
    from nwqlib.algorithms.lanczos.readout import LanczosReadout

    selected_plan = two_stage("lanczos", 1400, .2)
    prepared = nwqlib.prepare(selected_plan, directory=tmp_path / "run", progress=False)
    with prepared.run:
        result = nwqlib.submit(prepared).wait()
    stages = {0: {}, 1: {}}
    for chunk in result.data.observations.chunks:
        bound = {item.parameter: item.value for item in chunk.bindings}
        stages[bound["stage"]][chunk.experiment] = (bound["shots"], chunk.returned_shots)
    names = [experiment.name for experiment in selected_plan.experiments]
    allocation = result.shot_allocation
    assert (allocation.degrees, allocation.pilot_requested, allocation.floors) == ((1, 2, 3), (94, 93, 93), (94, 93, 93))
    for requested, returned, stage in ((allocation.pilot_requested, allocation.pilot_returned, 0),
                                       (allocation.main_requested, allocation.main_returned, 1)):
        assert tuple(zip(requested, returned)) == tuple(stages[stage][name] for name in names)
    assert sum(allocation.main_requested) == 1120 and allocation.fallback_reason is None
    proposal = numerical._allocate(1120, np.array(allocation.weights))
    assert allocation.binding == sum(proposal < np.array(allocation.floors))
    assert "Shot allocation for degrees 1, 2, 3: pilot 94, 93, 93 requested" in str(result)
    decoded = []
    original = LanczosReadout.chunk_moments

    def recording(readout, setting, chunk, **kwargs):
        decoded.append({item.parameter: item.value for item in chunk.bindings}["stage"])
        return original(readout, setting, chunk, **kwargs)

    monkeypatch.setattr(LanczosReadout, "chunk_moments", recording)
    loaded = nwqlib.load_result(result.save(tmp_path / "result"))
    with nwqlib.load_run(tmp_path / "run", progress=False) as reopened:
        reopened_allocation = reopened.result.shot_allocation
    for again in (result.analyze(overlap_cutoff=.05), loaded, loaded.analyze(overlap_cutoff=.05)):
        assert again.shot_allocation == allocation
    assert reopened_allocation == allocation and 0 not in decoded
    raw = selected_plan.method.analyze(selected_plan, replace(result.data, controller=None), settings={})
    assert raw.shot_allocation is None and "Shot allocation" not in str(raw)


def test_lanczos_reports_additional_main_shots_of_an_analysis_separately_from_the_allocation(tmp_path):
    """A further main-stage measurement of degree one enters an analysis given it, outside the 1200-shot budget.

    The Run's Result reads the six allocated measurements, 300 pilot and 900 main shots, and reports no
    additional shots. The same data with a further 100-shot main measurement of degree one give that degree
    the shots of both tables, its mean weighted by them, and one additional row of 100 requested and 100
    returned shots, while the pilot, the main allocation, the floors and the weights stay as decided. A saved
    copy of that analysis reanalyzes to the same allocation.
    """
    from dataclasses import replace
    from nwqlib.execution import ObservationView, Run, prepare_experiment, submit_experiment
    from nwqlib.ir import Binding

    selected = two_stage("lanczos", 1200, .25)
    point = selected.resolve(selected.experiments[0].name, bindings=(
        Binding(parameter="stage", value=1), Binding(parameter="shots", value=100)))
    with Run(selected, directory=tmp_path / "run", progress=False) as run:
        extra = submit_experiment(prepare_experiment(point, run=run), run=run, collect=False)
        result = run.wait()
        automatic = [e for e in run.trace.events if e.attempt != extra.attempt]
        pooled = run.analyze(additional=[extra])
        assert run.wait() is result and len(run.trace.events) == 7
    allocation = result.shot_allocation
    # Three pilot and three main settings each return all requested shots on Aer.
    assert len(automatic) == 6 and sum(e.shots for e in automatic) == 1200
    assert allocation.pilot_requested == allocation.pilot_returned == (100, 100, 100)
    assert allocation.main_requested == allocation.main_returned == tuple(e.shots for e in automatic[3:])
    assert allocation.additional == () and extra.content_id not in result.contribution_ids
    alone = selected.method.statistics(selected, replace(result.data, observations=ObservationView(chunks=(extra,))),
                                       stage=1)[0][1]
    own, both = dict(result.statistics)[1], dict(pooled.statistics)[1]
    assert both.shots == own.shots + 100 == allocation.main_returned[0] + 100
    assert both.mean == pytest.approx((own.shots * own.mean + 100 * alone.mean) / both.shots, rel=0, abs=1e-15)
    assert pooled.shot_allocation.additional == (("main", 1, 100, 100),)
    assert (pooled.shot_allocation.model_dump(exclude={"additional", "content_id"})
            == allocation.model_dump(exclude={"additional", "content_id"}))
    saved = nwqlib.load_result(pooled.save(tmp_path / "result"))
    assert saved.analyze(overlap_cutoff=.05).shot_allocation == pooled.shot_allocation


@pytest.mark.parametrize("family", ("lanczos", "gcim", "qfd"))
def test_one_fixed_sampling_stream_measures_one_setting_of_a_two_stage_run(tmp_path, family):
    """A circuit whose fixed seed another measurement of the Run uses is refused before it is counted.

    Here a circuit prepared in this Run with the explicit seed of the Run's
    own first pilot setting, prepared and not yet submitted, would repeat
    that setting's draws, and so would a circuit submitted twice. On Aer
    either would count the same samples twice as independent ones. A circuit
    prepared in this Run with a drawn seed adds independent samples, and
    every attempt of the finished Run has its own seed.
    """
    from nwqlib.algorithms import QFD
    from nwqlib.algorithms.gcim import PencilSampling
    from nwqlib.core.planning import RuntimeOptions
    from nwqlib.execution import prepare_experiment, submit_experiment
    from nwqlib.ir import Binding

    selected = (nwqlib.plan(Eigenproblem(A=ingest_pauli((("Z", 1.0),), num_qubits=1)), seed=7, method=QFD(
        initial_state=[2**-.5, 2**-.5], time_step=np.pi / 2, powers=(0, 1),
        sampling=PencilSampling(total_shots=1200, pilot_fraction=.25)))
        if family == "qfd" else two_stage(family, 1200, .25))
    point = selected.resolve(selected.experiments[1].name, bindings=(
        Binding(parameter="stage", value=0), Binding(parameter="shots", value=100)))
    prepared = nwqlib.prepare(selected, directory=tmp_path / "run", progress=False)
    with prepared.run as run:
        held = run.prepared_artifacts[0].counts_sampling.seed
        with pytest.raises(ValueError, match=f"sampler seed {held}"):
            submit_experiment(prepare_experiment(point, run=run, runtime=RuntimeOptions(seed=held)), run=run)
        extra = prepare_experiment(point, run=run)
        submit_experiment(extra, run=run, collect=True)
        with pytest.raises(ValueError, match="already been used"):
            submit_experiment(extra, run=run, collect=True)
        assert len(run.trace.events) == 1
        nwqlib.submit(prepared).wait()
        seeds = [run.prepared_artifact(event.prepared_id).counts_sampling.seed for event in run.trace.events]
    assert len(seeds) == 2 * len(selected.experiments) + 1 == len(set(seeds))


def test_a_circuit_cannot_take_the_seed_of_a_prepared_adaptive_query(tmp_path):
    """ADAPT on Z from (1, 1) with the one generator iY and 100 shots: preparing the Run saves its first query.

    A screening query prepared in the same Run with that prepared query's
    seed is refused before its attempt is counted. Its preparation stays
    counted, and the Run then finishes with the 4 attempts of 100 shots, the
    stop reason and the eigenvalue of an undisturbed Run.
    """
    from nwqlib.algorithms.gcim import ADAPT
    from nwqlib.core.planning import RuntimeOptions
    from nwqlib.execution import prepare_experiment, submit_experiment

    def spent(run):
        return run.trace.preparations, len(run.trace.events), sum(event.shots for event in run.trace.events)

    selected = nwqlib.plan(Eigenproblem(A=ingest_pauli((("Z", 1.0),), num_qubits=1)), method=ADAPT(
        initial_state=[1, 1], pool=(ingest_pauli((("Y", 1j),), num_qubits=1),)), shots=100, seed=7)
    reference = nwqlib.solve(selected, progress=False)
    screen = next(record.realization for record in reference.data.receipts
                  if record.realization.experiment == "screen")
    prepared = nwqlib.prepare(selected, directory=tmp_path / "run", progress=False)
    with prepared.run as run:
        held = run.prepared_artifacts[0].counts_sampling.seed
        colliding = prepare_experiment(screen, run=run, runtime=RuntimeOptions(seed=held))
        with pytest.raises(ValueError, match=f"sampler seed {held}"):
            submit_experiment(colliding, run=run, collect=True)
        assert spent(run) == (2, 0, 0)
        result = run.wait(timeout=0)
        assert spent(run) == (5, 4, 400)
    assert (result.stop_reason, result.eigenvalue) == (reference.stop_reason, reference.eigenvalue)


@pytest.mark.parametrize("family", ["rwpe", "adapt"])
def test_a_circuit_cannot_take_the_seed_of_a_query_whose_preparation_stopped(tmp_path, family):
    """The first query's preparation is counted and stops before its circuit is saved, and the Run is reopened.

    RWPE runs three one-shot steps. ADAPT on Z from (1, 1) with the one
    generator iY and 100 shots makes four queries. The query's charge saved
    its seed, which fixes its Aer counts, so a circuit prepared in the
    reopened Run with that seed is refused before its attempt is counted.
    Rebuilding the query with its saved seed then finishes the Run with two
    more counted preparations than an undisturbed Run, the stopped one and
    the refused circuit, the same attempts and shots, and the same result.
    """
    from nwqlib.algorithms.gcim import ADAPT
    from nwqlib.core.planning import RuntimeOptions
    from nwqlib.execution import prepare_experiment, submit_experiment

    def spent(run):
        return run.trace.preparations, len(run.trace.events), sum(event.shots for event in run.trace.events)

    def stop(stage, done, total):
        if stage == "prepare" and done is None:
            raise KeyboardInterrupt

    problem = Eigenproblem(A=ingest_pauli((("Z", 1.0),), num_qubits=1))
    selected = (nwqlib.plan(problem, method=RWPE(initial_state=[1, 0], max_steps=3), seed=7) if family == "rwpe"
                else nwqlib.plan(problem, method=ADAPT(initial_state=[1, 1],
                                                       pool=(ingest_pauli((("Y", 1j),), num_qubits=1),)),
                                 shots=100, seed=7))
    def answer(result):
        return result.value if family == "rwpe" else result.eigenvalue

    reference = nwqlib.solve(selected, progress=False)
    undisturbed = spent(reference.data)
    with pytest.raises(KeyboardInterrupt):
        nwqlib.prepare(selected, directory=tmp_path / "run", progress=stop)
    with nwqlib.load_run(tmp_path / "run", progress=False) as run:
        held = reference.data.receipts[0].counts_sampling.seed
        colliding = prepare_experiment(reference.data.receipts[-1].realization, run=run,
                                       runtime=RuntimeOptions(seed=held))
        with pytest.raises(ValueError, match=f"sampler seed {held}"):
            submit_experiment(colliding, run=run, collect=True)
        assert spent(run) == (2, 0, 0)
        result = run.resume(rebuild_preparations=True).wait(timeout=0)
        assert spent(run) == (undisturbed[0] + 2, *undisturbed[1:])
    assert answer(result) == answer(reference)


def test_the_settings_of_a_reopened_run_skip_a_seed_that_a_direct_measurement_used(tmp_path):
    """A direct pilot measurement given the Run's first draw as its seed, before the stages create their settings.

    The Run is reopened before its stages draw their seeds. The first pilot
    setting draws past that seed, so the finished Run has seven attempts on
    seven seeds, the first of them the direct measurement's.
    """
    from nwqlib.core.planning import RandomStreams, RuntimeOptions
    from nwqlib.execution import Run, prepare_experiment, submit_experiment
    from nwqlib.ir import Binding

    selected = two_stage("lanczos", 1200, .25)
    first = RandomStreams.restore(selected.randomness).next_seed()
    point = selected.resolve(selected.experiments[0].name, bindings=(
        Binding(parameter="stage", value=0), Binding(parameter="shots", value=100)))
    with Run(selected, directory=tmp_path / "run", progress=False) as run:
        submit_experiment(prepare_experiment(point, run=run, runtime=RuntimeOptions(seed=first)), run=run,
                          collect=True)
    with nwqlib.load_run(tmp_path / "run", progress=False) as run:
        run.wait()
        seeds = [run.prepared_artifact(event.prepared_id).counts_sampling.seed for event in run.trace.events]
    assert seeds[0] == first and len(seeds) == 7 == len(set(seeds))


def test_main_split_stays_unknown_until_the_pilot_has_run():
    # Thirty main shots divide evenly among three settings, but the pilot decides the weights.
    measured = two_stage("lanczos", 60, .5).measurements
    assert measured.stages[1].shots_per_point.fact.availability == "unknown"
    assert measured.shots_per_point.fact.availability == "unknown"


@pytest.mark.parametrize("family", ["gcim", "lanczos"])
def test_a_run_starts_a_two_stage_plan_only_when_its_whole_request_fits(tmp_path, family):
    """Before its first pilot circuit, a Run needs room for B = 100 shots and 2m = 6 circuits, and one less refuses.

    The refusal comes before any preparation, whether `prepare` or a new
    Run's `resume` starts the stages. A new Run cancelled before its first
    pilot circuit raises the cancellation of `Run.wait`, with nothing
    prepared or measured.
    """
    from nwqlib.execution import ExecutionLimits, Run

    selected_plan = two_stage(family, 100)
    for limits, match in ((ExecutionLimits(max_total_shots=99), "max_total_shots"),
                          (ExecutionLimits(max_total_circuits=5), "max_total_circuits")):
        with pytest.raises(ValueError, match=match):
            nwqlib.prepare(selected_plan, limits=limits, directory=tmp_path / match, progress=False)
        with Run(selected_plan, limits=limits, progress=False) as run:
            with pytest.raises(ValueError, match=match):
                run.resume()
            assert (run.trace.preparations, run.trace.events) == (0, ())
    with Run(selected_plan, progress=False) as run:
        with pytest.raises(RuntimeError, match="run cancelled"):
            run.cancel().wait()
        assert (run.trace.preparations, run.trace.events) == (0, ())
    prepared = nwqlib.prepare(selected_plan, limits=ExecutionLimits(max_total_shots=100, max_total_circuits=6),
                              directory=tmp_path / "fits", progress=False)
    with prepared.run as run:
        assert len(run.prepared_artifacts) == 1 and run.trace.events == ()


def test_a_stage_rebuild_is_refused_before_its_charge_when_the_rest_of_the_run_cannot_fit(tmp_path, monkeypatch):
    """B = 24 over m = 3 settings, the second pilot setting's preparation interrupted after its charge.

    At the interruption 2 preparations, 1 attempt and 4 shots are counted.
    Only the first pilot setting's preparation serves the plan, so the run
    still needs 6 - 1 = 5 preparations, 6 - 1 = 5 attempts and 24 - 4 = 20
    shots: 7 preparations in all. With max_total_circuits = 6 the requested
    rebuild is refused with nothing more counted, and with 7 the run ends at
    (7, 6, 24) with the seeds and estimate of an uninterrupted run.
    """
    from nwqlib.backends import AerBackend
    from nwqlib.blocks import lowering
    from nwqlib.execution import ExecutionLimits

    def spent(run):
        return run.trace.preparations, len(run.trace.events), sum(event.shots for event in run.trace.events)

    reference = nwqlib.prepare(two_stage("gcim", 24, .5), directory=tmp_path / "reference", progress=False)
    with reference.run as run:
        expected = nwqlib.submit(reference).wait()
        seeds = [record.runtime.seed for record in run.prepared_artifacts]
    original, calls = lowering._lower_qiskit, []

    def stops_second(*args, **kwargs):
        calls.append(None)
        if len(calls) == 2:
            raise RuntimeError("lowering stopped")
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(lowering, "_lower_qiskit", stops_second)
        prepared = nwqlib.prepare(two_stage("gcim", 24, .5), directory=tmp_path / "run", progress=False,
                                  limits=ExecutionLimits(max_total_circuits=6, max_total_shots=24))
        with prepared.run as run, pytest.raises(RuntimeError, match="lowering stopped"):
            nwqlib.submit(prepared).wait()
    with nwqlib.load_run(tmp_path / "run", backend=AerBackend(), progress=False) as run:
        assert spent(run) == (2, 1, 4)
        with pytest.raises(ValueError, match=r"preparations \(2 counted, 5 requested, at least 7 needed\)"):
            run.resume(rebuild_preparations=True)
        assert spent(run) == (2, 1, 4)
        run.extend_limits(max_total_circuits=7)
        result = run.resume(rebuild_preparations=True).wait()
        assert spent(run) == (7, 6, 24)
        assert [record.runtime.seed for record in run.prepared_artifacts] == seeds
    assert result.eigenvalue == expected.eigenvalue and result.shot_allocation == expected.shot_allocation


def test_a_direct_measurement_equal_to_a_stage_setting_leaves_that_setting_to_be_rebuilt(tmp_path):
    """B = 24 over m = 3 settings: a direct pilot measurement of the second setting, then its own preparation stops.

    The direct measurement has the second pilot setting's realization, four
    shots at stage 0, but no stage setting owns its attempt. The Run is
    interrupted once the second setting's preparation is counted, which leaves
    3 preparations, 2 attempts and 8 shots. The requested rebuild prepares
    the stopped setting again, and the Run ends with 1 + 1 + 1 + 5 = 8
    preparations (first setting, direct, stopped and rebuilt, the other five
    settings), 7 attempts and 24 + 4 = 28 shots.
    """
    from nwqlib.execution import prepare_experiment, submit_experiment
    from nwqlib.ir import Binding

    def spent(run):
        return run.trace.preparations, len(run.trace.events), sum(event.shots for event in run.trace.events)

    selected = two_stage("gcim", 24, .5)
    point = selected.resolve(selected.experiments[1].name, bindings=(
        Binding(parameter="stage", value=0), Binding(parameter="shots", value=4)))
    armed = []

    def interrupt_the_next_preparation(stage, done, total):
        if stage == "prepare" and armed:
            raise KeyboardInterrupt

    prepared = nwqlib.prepare(selected, directory=tmp_path / "run", progress=interrupt_the_next_preparation)
    with prepared.run as run:
        submit_experiment(prepare_experiment(point, run=run), run=run, collect=True)
        armed.append(True)
        with pytest.raises(KeyboardInterrupt):
            nwqlib.submit(prepared)
        assert spent(run) == (3, 2, 8)
    with nwqlib.load_run(tmp_path / "run", progress=False) as run:
        result = run.resume(rebuild_preparations=True).wait()
        assert spent(run) == (8, 7, 28)
    assert result.eigenvalue is not None


def test_rwpe_requests_one_shot_per_step():
    """Quantum RWPE with N steps makes N one-shot executions; its feedback angles do not leave the total unknown."""
    problem = Eigenproblem(A=[[0.2, 0.0], [0.0, 0.7]])
    steps = (0, 1, 4, 8, 14)
    plans = tuple(nwqlib.plan(problem, method=RWPE(initial_state=[1, 0], max_steps=n, tau=0.2),
                              shots=1, seed=7) for n in steps)
    for n, selected_plan in zip(steps, plans):
        assert counts(selected_plan.measurements)[:2] == (n, n)
    assert "requested_shots=0, visits=0, shots_per_point=not applicable" in str(plans[0])
    result = nwqlib.solve(plans[2])
    assert run_counts(result) == (4, 4)
    classical = nwqlib.plan(problem, method=plans[2].method, execution="classical", seed=7)
    assert counts(classical.measurements)[:2] == (0, 0) and "requested_shots" not in str(classical)


@pytest.mark.parametrize("route", ["spe", "qsci", "lchs pairs", "lchs zero time"])
def test_static_routes_count_what_their_run_requests(route):
    """Each point of each experiment runs once, so the counts equal the requests of an actual run.

    SPE multiplies the base shots by each drawn power's multiplicity, guided
    QSCI combines 8 allocations into two distinct gate sequences, and sampled LCHS repeats
    each of 8 rows twice. At zero time LCHS uses the initial state.
    """
    import test_ibm_backend as ibm
    from nwqlib.algorithms import QSCI, SPE
    from test_qsci_workflow import _hubbard

    builders = {
        "spe": lambda: nwqlib.plan(Eigenproblem(A=[[.2, 0.], [0., .7]]), seed=7, shots=np.uint8(128), method=SPE(
            initial_state=[1, 0], overlap_lower_bound=1., num_samples=8, fourier_degree=2)),
        "qsci": lambda: nwqlib.plan(_hubbard(), method=QSCI(reference=(0, 2)), shots=10, seed=7),
        "lchs pairs": ibm.sampled_lchs_plan,
        "lchs zero time": lambda: ibm.sampled_lchs_plan(time=0.0),
    }
    selected_plan = builders[route]()
    measured = selected_plan.measurements
    result = nwqlib.solve(selected_plan)
    requested, visits = run_counts(result)
    assert (value(measured.requested_shots), value(measured.visits)) == (requested, visits)
    per_point = Counter(event.shots for event in result.data.trace.events)
    assert value(measured.shots_per_point) == (next(iter(per_point)) if len(per_point) == 1 else None)
    expected = {"spe": (2048, 4), "qsci": (10, 2), "lchs pairs": (16, 8), "lchs zero time": (32, 2)}
    assert (requested, visits) == expected[route]


def test_adapt_on_a_multiple_of_the_identity_requests_nothing():
    """H = I has one energy on every state, so the run stops after the reference before any query.

    With exact readout and with PencilSampling (and no shots), the Plan
    requests 0 shots in 0 visits and the run records no
    observation. The same holds under the default growth for
    H = -1.5 I + 1e-4 Z with pauli_cutoff=1e-3, which removes the Z term, with
    shots and with PencilSampling without shots. Bounded Ritz growth on that
    operator measures the overlap of its candidate chain with the reference,
    so its requested shots stay unknown.
    """
    from nwqlib.algorithms import ADAPT
    from nwqlib.algorithms.gcim import BoundedRitzGrowth, PencilSampling

    pool = (ingest_pauli((("Y", 1j),), num_qubits=1),)
    identity = Eigenproblem(A=ingest_pauli((("I", 1.0),), num_qubits=1))
    plans = tuple(nwqlib.plan(identity, method=ADAPT(initial_state=[1, 1], pool=pool, max_iterations=1,
                                                     sampling=sampling), seed=7)
                  for sampling in (None, PencilSampling(total_shots=12000, pilot_fraction=.2)))
    truncated = Eigenproblem(A=ingest_pauli((("I", -1.5), ("Z", 1e-4)), num_qubits=1))
    cut = tuple(nwqlib.plan(truncated, method=ADAPT(initial_state=[1, 1], pool=pool, max_iterations=1,
                                                    pauli_cutoff=1e-3, sampling=sampling), shots=shots, seed=7)
                for sampling, shots in ((None, 128), (PencilSampling(total_shots=1200, pilot_fraction=.25), None)))
    for index, selected_plan in enumerate(plans + cut):
        assert counts(selected_plan.measurements) == (0, 0, None) and selected_plan.measurements.stages == ()
        assert "None shots" not in str(selected_plan)
        assert value(estimate(selected_plan).measurements.requested_shots) == 0
        result = nwqlib.solve(selected_plan)
        assert result.data.observations.chunks == () and result.eigenvalue == (1.0 if index < 2 else -1.5)
        if index < 2:
            assert result.stop_reason == "constant_hamiltonian"
    bounded = nwqlib.plan(truncated, method=ADAPT(initial_state=[1, 1], pool=pool, max_iterations=2, pauli_cutoff=1e-3,
                                                  basis_growth=BoundedRitzGrowth(max_chain_length=1)),
                          shots=128, seed=7)
    assert counts(bounded.measurements) == (None, None, 128)
    assert run_counts(nwqlib.solve(bounded, progress=False))[0] > 0


def test_plans_of_one_construction_keep_their_own_requested_shots():
    """Two direct readouts of one circuit share the Program estimate but not the request, even past 2**53."""
    from nwqlib.resources import WorkloadEstimate
    from nwqlib.resources import estimate as fold

    low, high = 2**53, 2**53 + 1
    plans = (selected(shots=low), selected(shots=high))
    assert plans[0].construction == plans[1].construction
    program = fold(plans[0].construction)
    assert program.plan_id is None and program.measurements is None
    workloads = [estimate(p) for p in plans]
    assert [value(w.measurements.requested_shots) for w in workloads] == [low, high]
    assert [w.plan_id for w in workloads] == [p.content_id for p in plans]
    assert WorkloadEstimate.model_validate_json(workloads[1].model_dump_json()) == workloads[1]
    with pytest.raises(ValueError, match="another Plan"):
        ComparisonRow(plans[0].method, plans[0], estimate=workloads[1])


def test_the_first_line_names_exact_readout_from_the_declared_readout_kinds():
    """Zero shots in one visit is an exact simulator readout, zero visits is no measurement.

    Lanczos with Krylov dimension 2 on [[2, 1], [1, 2]] reads its moments
    exactly in one visit. On A = I every moment is known, so it measures
    nothing. The two-stage Lanczos Plan and guided QSCI record no `shots`
    but sample counts, and an Estimator precision makes the provider choose
    the shots. Only the first Plan is labeled exact, in print(plan) and in
    its estimate.
    """
    from nwqlib.algorithms import QSCI, ExpectationMethod, Lanczos
    from nwqlib.problems import Expectation
    from test_qsci_workflow import _hubbard

    method = Lanczos(initial_state=[1, 0], krylov_dimension=2)
    cases = (
        (nwqlib.plan(Eigenproblem(A=[[2.0, 1.0], [1.0, 2.0]]), method=method, seed=7), ("exact",), (0, 1, 0)),
        (nwqlib.plan(Eigenproblem(A=ingest_pauli((("I", 1.0),), num_qubits=1)), method=method, seed=7), (),
         (0, 0, None)),
        (two_stage("lanczos", 100), ("sampled",), (100, 6, None)),
        (nwqlib.plan(_hubbard(), method=QSCI(reference=(0, 2)), shots=10, seed=7), ("sampled",), (10, 2, None)),
        (nwqlib.plan(Expectation(state=[1.0, 0.0], observable=ingest_pauli((("Z", 1.0),), num_qubits=1)),
                     method=ExpectationMethod(estimate_precision=.01), seed=7), ("provider",), (None, 1, None)),
    )
    for selected_plan, readouts, expected in cases:
        measured = selected_plan.measurements
        assert selected_plan.shots is None and (measured.readouts, counts(measured)) == (readouts, expected)
        exact = readouts == ("exact",)
        first = str(selected_plan).splitlines()[0]
        assert ("execution=quantum, readout=exact simulator, requested_shots=0, visits=1," in first) == exact
        assert ("run: readout=exact simulator, requested_shots=0" in str(estimate(selected_plan))) == exact


def test_a_direct_readout_that_the_method_specializes_keeps_its_visit_and_no_total():
    """A Method that may change each point's readout leaves the declared direct shots unproven."""

    class Specialized(CountsMethod):
        def specialize_experiment(self, plan, experiment, values):
            return experiment

    from nwqlib.core.planning import RandomStreams
    from nwqlib.problems import Samples

    selected_plan = Specialized().plan(Eigenproblem(A=[[1, 0], [0, -1]]), output=Samples(), execution="quantum",
                                       shots=7, rng=RandomStreams(31))
    measured = selected_plan.measurements
    assert counts(measured) == (None, 1, None)
    assert "the Method sets the readout of each point" in measured.requested_shots.fact.reason
