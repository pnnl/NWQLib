"""Which collected measurements an ADAPT Run uses, and in which round, when code also measures its queries directly."""

from math import pi

import pytest

import nwqlib
from nwqlib import Eigenproblem
from nwqlib.algorithms.gcim import ADAPT, BoundedRitzGrowth, PencilAcquisition, PencilSampling
from nwqlib.core.planning import RuntimeOptions
from nwqlib.execution import ExecutionLimits, Run, prepare_experiment, submit_experiment
from nwqlib.operators import ingest_pauli


def _plan(**options):
    """ADAPT for H = Z from |+> with the pool iY, one selection, 128 shots per growth query and seed 7.

    The Run measures the reference diagonal and the screen of [Z, iY] = 2X,
    whose value 2 on |+> selects iY, and then the new pair and the new
    diagonal of the two-state basis.
    """
    return nwqlib.plan(Eigenproblem(A=ingest_pauli((("Z", 1.),), num_qubits=1)),
                       method=ADAPT(initial_state=[1, 1], pool=(ingest_pauli((("Y", 1j),), num_qubits=1),),
                                    max_iterations=1, **options), shots=128, seed=7)


def _stopped(plan, path, count, *, starting=False):
    """Start a Run of ``plan`` in ``path`` and interrupt it, as Ctrl-C would, as its ``count``-th circuit preparation reports.

    With ``starting`` the interrupt comes as that preparation starts, after
    it is counted and before its circuit is saved.
    """
    prepared = 0

    def progress(stage, done, total):
        nonlocal prepared
        if stage == "prepare" and (done is None) == starting:
            prepared += 1
            if prepared == count:
                raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        with Run(plan, progress=progress, directory=path) as run:
            run.wait(timeout=0)


def _bound(point):
    return {item.parameter: item.value for item in point.bindings}


@pytest.mark.parametrize("count, stage", [(5, 0), (8, 1)])
def test_direct_measurements_of_a_stage_setting_never_replace_its_scheduled_measurement(count, stage, tmp_path):
    """Measuring a pilot or main setting directly leaves the allocation and the main pencil to the Run's own measurement.

    With PencilSampling(800, 1/4) the Run grows the basis to two states in
    four queries and then measures its three settings in a pilot and a main
    stage. It is interrupted as it prepares the first pilot setting (fifth
    preparation) or the first main setting (eighth). Two direct measurements
    of that setting follow. One Run collects neither, the other collects
    both, the later one first. The pilot that decides the main shots and the
    main pencil read the measurement that the stage scheduled, so both Runs
    end with the same allocation, eigenvalue and moments, and the
    contributions name the scheduled main measurements only, also after
    saving, loading and reanalysis. Both extra measurements stay in the
    Run and count toward the cost whether or not they were collected.
    """
    def finish(collect):
        path = tmp_path / f"collect-{collect}"
        _stopped(_plan(sampling=PencilSampling(total_shots=800, pilot_fraction=.25)), path, count)
        with nwqlib.load_run(path, progress=False) as run:
            point = run.prepared_artifacts[-1].realization
            assert _bound(point)["stage"] == stage
            direct = [submit_experiment(prepare_experiment(point, run=run), run=run, collect=False) for _ in range(2)]
            for chunk in reversed(direct) if collect else ():
                run.collect(chunk)
        with nwqlib.load_run(path, progress=False) as run:
            result = run.wait(timeout=0)
            assert all(run.completed_observation(c.attempt) == c for c in direct)
            assert {c.attempt for c in direct} <= {e.attempt for e in result.data.trace.events}
            assert result.data.trace.jobs == 4 + 2 * 3 + len(direct)
            return result, {chunk.content_id for chunk in direct}

    def moments(result):
        return [moment.model_dump(exclude={"contribution_id", "content_id"}) for moment in result.group_moments]

    plain, _ = finish(False)
    mixed, direct = finish(True)
    loaded = nwqlib.load_result(mixed.save(tmp_path / "saved"))
    for result in (mixed, loaded, loaded.analyze()):
        assert not direct.intersection(c.content_id for c in result.data.observations.chunks)
        assert (result.shot_allocation, result.eigenvalue, moments(result)) == (
            plain.shot_allocation, plain.eigenvalue, moments(plain))
        assert set(result.contribution_ids) == {moment.contribution_id for moment in result.group_moments}
        assert not direct & set(result.contribution_ids)
        assert result.overlap_noise.population == "main_after_pilot"


@pytest.mark.parametrize("sampling", [None, PencilSampling(total_shots=16, pilot_fraction=.5)])
def test_a_run_that_measures_nothing_reports_no_sampled_population(sampling):
    """A sampled Plan whose processed Hamiltonian is a multiple of the identity has no measurement behind its pencil.

    `pauli_cutoff` removes the only nonidentity term of I + 1e-9 Z, so the
    Run measures nothing and growth stops on the reference, and with
    `PencilSampling` both final stages have zero shots. Its one-state
    overlap noise is algebraic, and no measured population stands behind
    it, although an allocation exists with `PencilSampling` and the moments
    and contributions are both empty. A measured one-state pencil keeps its
    population: termwise growth data that stopped at the gradient floor,
    with no grouped moments, and a one-state main stage.
    """
    plan = nwqlib.plan(Eigenproblem(A=ingest_pauli((("I", .75), ("Z", 1e-9)), num_qubits=1)),
                       method=ADAPT(initial_state=[1, 1], pool=(ingest_pauli((("Y", 1j),), num_qubits=1),),
                                    max_iterations=1, pauli_cutoff=1e-8, sampling=sampling), shots=32, seed=7)
    result = nwqlib.solve(plan, progress=False)
    assert not result.data.observations.chunks and (sampling is None) == (result.shot_allocation is None)
    assert (result.overlap_noise.status, result.overlap_noise.population) == ("algebraic", None)
    if sampling is None:
        measured = nwqlib.solve(_plan(gradient_norm_floor=10., acquisition=PencilAcquisition(
            matrix_measurement="termwise", pair_preparation="controlled")), progress=False)
        assert measured.data.observations.chunks and not measured.group_moments
    else:
        measured = nwqlib.solve(_plan(sampling=PencilSampling(total_shots=256, pilot_fraction=.5),
                                      basis_growth=BoundedRitzGrowth(max_chain_length=1, max_basis_size=1)),
                                progress=False)
    assert len(measured.pencil.overlap) == 1 and measured.overlap_noise.status == "algebraic"
    assert measured.overlap_noise.population == ("adaptive_reuse" if sampling is None else "main_after_pilot")


def test_an_exact_query_whose_collection_stopped_after_its_first_point_completes_without_a_new_job(tmp_path):
    """The two point chunks of one exact query, collected across a stop, form one observation of that query.

    With exact readout the reference diagonal and the first screen share
    one attempt with two point chunks. A stop after the first chunk is
    collected leaves the second for the next pass, live or after reopening
    the Run. Both points must enter the same round from that one attempt.
    """
    exact = nwqlib.plan(Eigenproblem(A=ingest_pauli((("Z", 1.),), num_qubits=1)),
                        method=ADAPT(initial_state=[1, 1], pool=(ingest_pauli((("Y", 1j),), num_qubits=1),),
                                     max_iterations=1), shots=None, seed=7)
    plain = nwqlib.solve(exact, progress=False)
    jobs = len(plain.data.trace.events)

    def stop(stage, done, total):
        if stage == "collect" and done == 1:
            raise KeyboardInterrupt

    for reopen in (False, True):
        path = tmp_path / f"reopen-{reopen}"
        with Run(exact, progress=stop, directory=path) as run:
            with pytest.raises(KeyboardInterrupt):
                run.wait(timeout=0)
            assert (run.trace.jobs, len(run.observations.chunks)) == (1, 1)
            if not reopen:
                result = run.wait(timeout=0)
                assert run.trace.jobs == jobs
        if reopen:
            with nwqlib.load_run(path, progress=False) as run:
                result = run.wait(timeout=0)
                assert run.trace.jobs == jobs
        assert (result.stop_reason, result.eigenvalue) == (plain.stop_reason, plain.eigenvalue)
        first = result.data.observations.chunks[:2]
        assert {c.point for c in first} == {"screen", "diagonal"} and first[0].attempt == first[1].attempt
        assert {c.content_id for c in first} == set(result.history[0].contribution_ids)


def test_only_adapt_measurements_enter_growth_after_reopening_and_reanalysis(tmp_path):
    """A direct scan of the reference, objective and later pair costs three extra jobs.

    For H = Z and iY from |+>, the first screen selects iY. At pi/8 the
    objective and two Pauli insertions use all three evaluations. ADAPT
    needs seven measurements, including the new diagonal and the pair. The
    direct scan, reference, screen and three evaluations cost eight jobs.
    With nine circuits there is no room for the next two matrix entries.
    """
    plan = _plan(theta=pi / 8, optimize_every_m=1, optimize_rounds_n=1, max_evals=3)
    plain = nwqlib.solve(plan, progress=False)
    assert (plain.theta, plain.energy_queries, len(plain.data.trace.events)) == ((pi / 8,), 3, 7)
    points = [next(r.realization for r in plain.data.receipts if r.realization.experiment == name)
              for name in ("diagonal", "energy", "pair")]
    path = tmp_path / "growth"
    with nwqlib.prepare(plan, directory=path, limits=ExecutionLimits(max_total_circuits=9),
                        progress=False).run as run:
        direct = [submit_experiment(prepare_experiment(point, run=run, runtime=RuntimeOptions(seed=seed)), run=run)
                  for seed, point in enumerate(points, 131)]
        for chunk in reversed(direct):
            run.collect(chunk)
    with nwqlib.load_run(path, progress=False) as run:
        with pytest.raises(ValueError, match="max_total_circuits"):
            run.wait(timeout=0)
        assert run.trace.jobs == run.trace.preparations == 8
        run.save(tmp_path / "cancelled")
    with nwqlib.load_run(tmp_path / "cancelled", progress=False) as run:
        partial = run.cancel().wait(timeout=0)
        assert run.trace.jobs == 8 and partial.stop_reason == "cancelled"
        assert partial.eigenvalue == plain.history[0].energy
        assert all(c.content_id not in partial.contribution_ids for c in direct)
    with nwqlib.load_run(path, progress=False) as run:
        run.extend_limits(max_total_circuits=10)
        result = run.wait(timeout=0)
        assert run.trace.jobs == run.trace.preparations == 10
        assert sum(e.shots for e in run.trace.events) == 10 * 128
        assert all(run.completed_observation(c.attempt) == c for c in direct)
    loaded = nwqlib.load_result(result.save(tmp_path / "result"))
    for report in (result, loaded.analyze(overlap_cutoff=plan.method.overlap_cutoff)):
        assert (report.energy_queries, report.theta) == (3, plain.theta)
        assert report.eigenvalue == pytest.approx(plain.eigenvalue, rel=0, abs=1e-12)  # Same small pencil.
        ids = {c.content_id for c in report.data.observations.chunks} - {c.content_id for c in direct}
        assert len(ids) == 7 and set(report.contribution_ids) == ids
        assert {key for row in report.history for key in row.contribution_ids} == ids
        assert all(m.contribution_id in ids for m in report.group_moments)


@pytest.mark.parametrize("mode", ["grouped", "termwise", "exact", "classical"])
def test_max_evals_counts_energy_inputs_across_all_their_measurement_groups(mode):
    """One objective at pi/8 exhausts max_evals, leaving no evaluation for a new angle.

    Measuring Z + 0.1 X with shots needs two energy groups for that one
    input. Exact readout or a classical evaluation returns both terms at once.
    """
    acquisition = (PencilAcquisition(matrix_measurement="termwise", pair_preparation="controlled")
                   if mode == "termwise" else PencilAcquisition())
    plan = nwqlib.plan(Eigenproblem(A=ingest_pauli((("Z", 1.), ("X", .1)), num_qubits=1)),
                       method=ADAPT(initial_state=[1, 1], pool=(ingest_pauli((("Y", 1j),), num_qubits=1),),
                                    max_iterations=1, theta=pi / 8, optimize_every_m=1, optimize_rounds_n=1,
                                    max_evals=1, acquisition=acquisition),
                       execution="classical" if mode == "classical" else "quantum",
                       shots=None if mode in ("exact", "classical") else 128, seed=7)
    result = nwqlib.solve(plan, progress=False)
    energy = [chunk for chunk in result.data.observations.chunks if chunk.experiment == "energy"]
    assert (result.energy_queries, result.theta, len(energy)) == (1, (pi / 8,), 1 if plan.shots is None else 2)
    assert {chunk.content_id for chunk in energy} <= set(result.history[1].contribution_ids)


def test_cancelling_after_an_unsent_growth_preparation_returns_the_last_solved_pencil(tmp_path):
    """A query that was prepared but never sent does not hold back a cancellation.

    The Run is interrupted as it prepares its first query, the reference
    diagonal, or its second, the screen, either after the circuit is saved
    or as the preparation starts, when it is counted without a circuit.
    Reopened and cancelled, it waits for nothing and asks for no rebuild,
    because no job was submitted for the query, and returns the last solved
    pencil: none before the reference was measured, and the reference
    energy after it. No preparation or measurement is added, and the
    counted preparation stays counted.
    """
    for count, starting, rounds in ((1, False, 0), (2, False, 1), (2, True, 1)):
        path = tmp_path / f"stop-{count}-{starting}"
        _stopped(_plan(), path, count, starting=starting)
        with nwqlib.load_run(path, progress=False) as run:
            spent = (run.trace.preparations, run.trace.jobs)
            assert spent == (count, count - 1) and len(run.prepared_artifacts) == count - starting
            result = run.cancel().wait(timeout=0)
            assert (run.trace.preparations, run.trace.jobs) == spent
        assert (result.stop_reason, len(result.history)) == ("cancelled", rounds)
        assert result.eigenvalue == (result.history[-1].energy if rounds else None)
