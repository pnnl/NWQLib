"""A new overlap cutoff on FixedGCIM and QFD Results with shots: the moments of the counts are reduced once."""

import math
from typing import ClassVar

import numpy as np
import pytest

import nwqlib
from nwqlib import Eigenproblem
from nwqlib.algorithms import QFD
from nwqlib.algorithms.gcim import FixedGCIM, PencilSampling, fixed_basis
from nwqlib.core.analysis import Result
from nwqlib.execution import ObservationChunk
from nwqlib.operators import ingest_pauli
from nwqlib.problems import ingest_product

# The basis (|0>, cos t|0> + sin t|1>), and the QFD basis (|+>, exp(-iZt)|+>), have the overlap cos t, so S has
# the eigenvalues 1 -+ cos t. For t = 0.3 the smaller one is 0.0447, between the cutoffs 1e-6 and 0.1. With
# about 1000 to 3000 shots per setting its sampled value moves by about 0.01, so 1e-6 keeps both directions
# and 0.1 keeps one.
T = .3
TARGET = Eigenproblem(A=ingest_pauli((("I", .75), ("Z", 1.0)), num_qubits=1))


def _plan(route, method_type=None):
    """The Plan of ``route``, with ``method_type``, a subclass of its FixedGCIM or QFD, when given."""
    basis = ([1, 0], [math.cos(T), math.sin(T)])
    if route == "fixed_gcim_shots":
        return nwqlib.plan(TARGET, method=(method_type or FixedGCIM)(basis=basis), execution="quantum", shots=2000,
                           seed=7)
    sampling = PencilSampling(total_shots=8000 if route == "fixed_gcim_sampling" else 16000, pilot_fraction=.25)
    method = ((method_type or FixedGCIM)(basis=basis, sampling=sampling) if route == "fixed_gcim_sampling" else
              (method_type or QFD)(initial_state=ingest_product([[2**-.5, 2**-.5]]), time_step=T, powers=(0, 1),
                                   sampling=sampling))
    return nwqlib.plan(TARGET, method=method, execution="quantum", seed=7)


def _run(plan, directory):
    prepared = nwqlib.prepare(plan, directory=directory)
    with prepared.run as run:
        nwqlib.submit(prepared)
        return run.wait()


class _Decodes:
    """Counts the reductions of count chunks and the histograms decoded while it is active."""

    def __init__(self, monkeypatch):
        self.reductions = self.histograms = 0
        reduce, histogram = fixed_basis.reduce_group, ObservationChunk.histogram

        def counted_reduce(*args, **kwargs):
            self.reductions += 1
            return reduce(*args, **kwargs)

        def counted_histogram(chunk, *args, **kwargs):
            self.histograms += 1
            return histogram(chunk, *args, **kwargs)

        monkeypatch.setattr(fixed_basis, "reduce_group", counted_reduce)
        monkeypatch.setattr(ObservationChunk, "histogram", counted_histogram)

    def take(self):
        counts, self.reductions, self.histograms = (self.reductions, self.histograms), 0, 0
        return counts


def _science(result):
    """The fields of a Result except the record of the analysis call, which each analysis makes anew."""
    return result.model_dump(exclude={"origin", "content_id"})


@pytest.mark.parametrize("route", ["fixed_gcim_shots", "fixed_gcim_sampling", "qfd_sampling"])
def test_a_new_cutoff_solves_the_saved_moments_again_on_every_route(route, tmp_path, monkeypatch):
    """Live, loaded and reopened-Run Results, and the Results of their reanalysis, decode no histogram again.

    The overlap cutoff enters only the final solve, so a reanalysis at the
    cutoffs 1e-6 and 0.1, and a second reanalysis of its Result, must equal
    a full analysis of the same Plan and data in every field except the
    analysis record, with no chunk reduced and no histogram decoded. This
    holds for the Result that ``run.wait()`` returns before it is ever
    saved, and its first save reads no histogram either. The two cutoffs
    keep two and one overlap directions. The reopened Run measures nothing
    more, and an unknown setting is refused before any reduction.
    """
    plan = _plan(route)
    result = _run(plan, tmp_path / "run")
    decodes = _Decodes(monkeypatch)
    unsaved = result.analyze(overlap_cutoff=.1)
    unsaved_chained = unsaved.analyze(overlap_cutoff=1e-6)
    loaded = nwqlib.load_result(result.save(tmp_path / "result"))
    assert decodes.take() == (0, 0)
    with nwqlib.load_run(tmp_path / "run") as reopened:
        events = len(reopened.trace.events)
        full = {cutoff: _science(plan.method.analyze(result.plan, result.data, settings=dict(overlap_cutoff=cutoff)))
                for cutoff in (1e-6, .1)}
        assert _science(unsaved) == full[.1] and _science(unsaved_chained) == full[1e-6]
        decodes.take()
        for source in (result, loaded, reopened.result):
            for cutoff in (1e-6, .1):
                again = source.analyze(overlap_cutoff=cutoff)
                chained = again.analyze(overlap_cutoff=cutoff)
                assert decodes.take() == (0, 0)
                assert _science(again) == _science(chained) == full[cutoff]
                assert f"Overlap cutoff {again._scalar_text(cutoff)}:" in str(again)
        assert len(reopened.trace.events) == events
        with pytest.raises(ValueError, match="reanalysis accepts overlap_cutoff, not cutoff"):
            loaded.analyze(cutoff=.1)
        # A NumPy real keeps its exact binary32 value and a boolean is refused, neither reading the counts.
        narrow = loaded.analyze(overlap_cutoff=np.float32(.1))
        assert narrow.analysis_cutoff == float(np.float32(.1)) != .1 and narrow.pencil.kept_rank == 1
        with pytest.raises(ValueError, match="overlap_cutoff must be a finite real number"):
            loaded.analyze(overlap_cutoff=True)
        assert decodes.take() == (0, 0)
        with pytest.raises(ValueError, match=r"result\.revise\(\.\.\.\)"):
            result.revise().analyze(overlap_cutoff=.1)
    ranks = [result.analyze(overlap_cutoff=cutoff).pencil.kept_rank for cutoff in (1e-6, .1)]
    assert ranks == [2, 1] and full[1e-6]["eigenvalue"] != full[.1]["eigenvalue"]


def test_moments_that_no_analysis_produced_are_reduced_again_and_saved_only_when_equal(tmp_path, monkeypatch):
    """A rebuilt or revised Result reduces its counts again, and a Result whose moments differ cannot be saved.

    ``model_validate`` and ``revise`` build Results that no analysis
    produced, with the same headers as the original moments. Their
    reanalysis reduces the three count chunks again and returns the full
    analysis, whatever moments they hold. Saving checks unconfirmed moments
    against one new reduction: changed moments are refused, equal ones are
    saved, and the saved Result is then reanalyzed without decoding.
    """
    plan = _plan("fixed_gcim_shots")
    result = _run(plan, tmp_path / "run")
    full = _science(result.analyze(overlap_cutoff=.1))
    chunks = len(result.data.observations.chunks)
    changed = (result.group_moments[0].revise(mean=result.group_moments[0].mean + .25), *result.group_moments[1:])
    rebuilt = type(result).model_validate(result.model_dump())._attach(result.plan, result.data)
    revised = result.revise(group_moments=changed)._attach(result.plan, result.data)
    same = result.revise(target_identification=result.target_identification)._attach(result.plan, result.data)
    decodes = _Decodes(monkeypatch)
    for source in (rebuilt, revised):
        assert _science(source.analyze(overlap_cutoff=.1)) == full
        assert decodes.take() == (chunks, chunks)
    with pytest.raises(ValueError, match="GCIM group moments differ from the reduction"):
        revised.save(tmp_path / "revised")
    assert not (tmp_path / "revised").exists() and decodes.take() == (chunks, chunks)
    path = same.save(tmp_path / "same")
    assert decodes.take() == (chunks, chunks)
    assert _science(nwqlib.load_result(path).analyze(overlap_cutoff=.1)) == full
    assert decodes.take() == (0, 0)


class _Revising(FixedGCIM):
    """A FixedGCIM subclass whose execute returns its Result with a revised moment, as a Method author may write."""

    def execute(self, plan, *, run):
        result = super().execute(plan, run=run)
        if result is None:
            return None
        return result.revise(group_moments=(result.group_moments[0].revise(mean=.25),))


def test_two_stage_override_can_finish_directly_before_wait_publishes_its_answer(tmp_path):
    target = Eigenproblem(A=ingest_pauli((("Z", 1.0),), num_qubits=1))
    method = _Revising(basis=([1, 0],), sampling=PencilSampling(total_shots=128, pilot_fraction=.25))
    plan = nwqlib.plan(target, method=method, seed=7)
    with nwqlib.prepare(plan, directory=tmp_path / "run").run as run:
        for _ in range(2):
            direct = plan.method.execute(plan, run=run)
            assert direct.group_moments[0].mean == .25
            assert run.result is None
    with nwqlib.load_run(tmp_path / "run", method=_Revising) as run:
        result = run.wait()
        # Only the override changes the reported moment. Z on |0> gives +1 for both stages.
        assert result.group_moments[0].mean == .25 and result.analyze().eigenvalue == 1
        assert [event.shots for event in run.trace.events] == [32, 96]


def test_moments_that_a_subclass_returned_are_reduced_again_when_its_run_is_reopened(tmp_path, monkeypatch):
    """A Run publishes the Result its Method returns, so reopening it trusts the moments of FixedGCIM alone.

    Z measured on |0> gives +1 in all eight shots, so the one-column pencil
    has H = S = 1 and the energy is 1 whatever mean the Result reports. The
    subclass publishes the mean 0.25. Reopening the Run's folder and a saved
    copy of the Run reduces the one count chunk again on the first
    reanalysis, which gives 1, not 0.25.
    """
    target = Eigenproblem(A=ingest_pauli((("Z", 1.0),), num_qubits=1))
    plan = nwqlib.plan(target, method=_Revising(basis=([1, 0],)), execution="quantum", shots=8, seed=7)
    prepared = nwqlib.prepare(plan, directory=tmp_path / "run")
    with prepared.run as run:
        nwqlib.submit(prepared)
        result = run.wait()
        run.save(tmp_path / "copy")
    assert result.group_moments[0].mean == .25 and result.analyze().eigenvalue == 1
    decodes = _Decodes(monkeypatch)
    for folder in ("run", "copy"):
        with nwqlib.load_run(tmp_path / folder, method=_Revising) as reopened:
            assert reopened.result.group_moments[0].mean == .25
            assert reopened.result.analyze().eigenvalue == 1
            assert decodes.take() == (1, 1)


class _GCIMAtOneTenth(FixedGCIM):
    """A FixedGCIM subclass whose analyze only changes the default overlap cutoff to 0.1, as a Method author may write."""

    def analyze(self, plan, data, *, settings):
        return super().analyze(plan, data, settings={"overlap_cutoff": .1, **settings})


class _QFDAtOneTenth(QFD):
    """A QFD subclass whose analyze only changes the default overlap cutoff to 0.1."""

    def analyze(self, plan, data, *, settings):
        return super().analyze(plan, data, settings={"overlap_cutoff": .1, **settings})


class _GCIMSubclass(FixedGCIM):
    """A FixedGCIM subclass that overrides nothing."""


class _QFDSubclass(QFD):
    """A QFD subclass that overrides nothing."""


@pytest.mark.parametrize("route, overriding, plain", [("fixed_gcim_shots", _GCIMAtOneTenth, _GCIMSubclass),
                                                      ("fixed_gcim_sampling", _GCIMAtOneTenth, _GCIMSubclass),
                                                      ("qfd_sampling", _QFDAtOneTenth, _QFDSubclass)])
def test_a_subclass_analyze_decides_every_reanalysis(route, overriding, plain, tmp_path, monkeypatch):
    """A subclass's own analyze sets the default of each reanalysis, live, loaded, reopened and chained.

    The subclass's cutoff 0.1 keeps one of the two overlap directions, and
    the Method's default 1e-12 keeps both. A reanalysis without settings,
    and the reanalysis of its Result, must equal the subclass's analysis at
    0.1, and an explicit cutoff still applies, also when it changes the
    cutoff of such a reanalysis. A subclass that leaves analyze alone still
    solves the moments of its run again without decoding a histogram.
    """
    plan = _plan(route, overriding)
    result = _run(plan, tmp_path / "run")
    loaded = nwqlib.load_result(result.save(tmp_path / "result"), method=overriding)
    full = {cutoff: _science(plan.method.analyze(result.plan, result.data, settings=dict(overlap_cutoff=cutoff)))
            for cutoff in (1e-6, .1)}
    with nwqlib.load_run(tmp_path / "run", method=overriding) as reopened:
        for source in (result, loaded, reopened.result):
            again = source.analyze()
            assert again.pencil.kept_rank == 1 and _science(again) == _science(again.analyze()) == full[.1]
            explicit = (source.analyze(overlap_cutoff=1e-6), again.analyze(overlap_cutoff=1e-6))
            assert [_science(item) for item in explicit] == [full[1e-6]] * 2
    unchanged = _run(_plan(route, plain), tmp_path / "plain")
    decodes = _Decodes(monkeypatch)
    ranks = [unchanged.analyze(overlap_cutoff=cutoff).pencil.kept_rank for cutoff in (1e-6, .1)]
    assert ranks == [2, 1] and decodes.take() == (0, 0)


class _Energy(Result):
    """A Result class of a Method author's own, which subclasses only the public Result."""

    eigenvalue: float


def _energy(result):
    return _Energy(eigenvalue=result.eigenvalue, plan_id=result.plan_id, construction_id=result.construction_id,
                   observation_id=result.observation_id, contribution_ids=result.contribution_ids,
                   origin=result.origin)


class _GCIMEnergy(FixedGCIM):
    """A FixedGCIM subclass that returns its eigenvalue in the Result class above."""

    result_type: ClassVar[type] = _Energy

    def analyze(self, plan, data, *, settings):
        return _energy(super().analyze(plan, data, settings=settings))


@pytest.mark.parametrize("container", ["direct", "dataclass", "model"])
def test_saved_custom_energy_must_restore_the_ritz_vector(tmp_path, container):
    from dataclasses import dataclass
    from pydantic import BaseModel
    from nwqlib.problems import ingest_vector
    from nwqlib.problems.records import StateData

    @dataclass(frozen=True)
    class RitzData:
        direction: StateData

    class RitzFields(BaseModel):
        direction: StateData

    class Eigenpair(_Energy):
        if container == "direct":
            direction: StateData
        elif container == "dataclass":
            ritz: RitzData
        else:
            ritz: RitzFields

    class WithVector(_GCIMEnergy):
        result_type: ClassVar[type] = Eigenpair

        def analyze(self, plan, data, *, settings):
            answer = super().analyze(plan, data, settings=settings)
            vector = ingest_vector([0, 1])
            extra = dict(direction=vector)
            if container != "direct":
                wrapper = RitzData if container == "dataclass" else RitzFields
                extra = dict(ritz=wrapper(**extra))
            return Eigenpair(**answer.model_dump(exclude_computed_fields=True), **extra)

    selected = nwqlib.plan(nwqlib.Eigenproblem(A=[[1., 0.], [0., -1.]]),
                           method=WithVector(basis=([1, 0], [0, 1]),
                                             sampling=PencilSampling(total_shots=128, pilot_fraction=.25)), seed=7)
    field = r"Result\.direction" if container == "direct" else r"Result\.ritz\.direction"
    with nwqlib.execution.Run(selected, progress=False) as run:
        live = run.wait()
        pair = live if container == "direct" else live.ritz
        assert pair.direction.physical_vector().tolist() == [0, 1]
        for source in (live, run):
            with pytest.raises(TypeError, match=field):
                source.save(tmp_path / type(source).__name__)
    for start in (True, False):
        with (nwqlib.execution.Run(selected, directory=tmp_path / "run", progress=False) if start
              else nwqlib.load_run(tmp_path / "run", method=WithVector, progress=False)) as run:
            with pytest.raises(TypeError, match=field):
                run.wait()
            assert run.result is None and run.exposure["completed"]["shots"] == 128


class _QFDEnergy(QFD):
    """A QFD subclass that returns its eigenvalue in the Result class above."""

    result_type: ClassVar[type] = _Energy

    def analyze(self, plan, data, *, settings):
        return _energy(super().analyze(plan, data, settings=settings))


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("method_type", [_GCIMEnergy, _QFDEnergy])
def test_a_result_class_of_the_authors_own_is_published_saved_reopened_and_reanalyzed(method_type, staged, tmp_path,
                                                                                         monkeypatch):
    """A Result class that subclasses only Result carries the eigenvalue of one or two stages through every route.

    |0> is the +1 eigenstate of Z, so every shot reads +1, the one-state
    pencil is H = S = 1 and its eigenvalue is exactly 1. The 1024 shots form
    one stage, or a 256-shot pilot and a 768-shot main stage of
    PencilSampling(1024, 0.25). The Run analyzes its data once. Reopening the
    Run twice and loading its saved Result run no analysis, and a reanalysis
    runs one.
    """
    analyses = []
    for base in (FixedGCIM, QFD):
        def counted(self, plan, data, *, settings, analyze=base.analyze):
            analyses.append(type(self))
            return analyze(self, plan, data, settings=settings)

        monkeypatch.setattr(base, "analyze", counted)
    sampling = PencilSampling(total_shots=1024, pilot_fraction=.25) if staged else None
    method = (method_type(basis=([1, 0],), sampling=sampling) if method_type is _GCIMEnergy else
              method_type(initial_state=[1, 0], powers=(0,), time_step=T, sampling=sampling))
    plan = nwqlib.plan(Eigenproblem(A=ingest_pauli((("Z", 1.0),), num_qubits=1)), method=method,
                       execution="quantum", shots=None if staged else 1024, seed=7)
    result = _run(plan, tmp_path / "run")
    assert type(result) is _Energy and result.eigenvalue == 1.0 and analyses == [method_type]
    assert [chunk.returned_shots for chunk in result.data.observations.chunks] == ([256, 768] if staged else [1024])
    loaded = nwqlib.load_result(result.save(tmp_path / "result"), method=method_type)
    for _ in range(2):
        with nwqlib.load_run(tmp_path / "run", method=method_type) as reopened:
            assert type(reopened.wait()) is type(loaded) is _Energy
            assert reopened.result.content_id == loaded.content_id == result.content_id
    assert len(analyses) == 1
    assert loaded.analyze().eigenvalue == 1.0 and len(analyses) == 2


@pytest.mark.parametrize("method_type", [FixedGCIM, QFD])
def test_an_analysis_given_a_further_main_table_weights_it_by_its_returned_shots(method_type):
    """A further main-stage table of the one setting enters an analysis given it, weighted by its shots.

    For A = Z and the one basis state |+>, the projected pencil is S = 1 and H = <+|Z|+>, whose estimate is
    the mean of the system parity (-1)**b over the main-stage shots, read here from the raw counts with the
    system qubit at classical bit 1. PencilSampling(1200, 1/4) measures a 300-shot pilot and a 900-shot main
    table. A further 100-shot main table measured with collect=False stays out of the Run's Result. Given to
    the analysis, it joins the main table, the two weighted 0.9 and 0.1, so the eigenvalue is the parity mean
    of all 1000 main shots. The allocation stays as decided.
    """
    from dataclasses import replace
    from nwqlib.execution import ObservationView, Run, prepare_experiment, submit_experiment
    from nwqlib.ir import Binding

    sampling = PencilSampling(total_shots=1200, pilot_fraction=.25)
    method = (FixedGCIM(basis=([1., 1.],), sampling=sampling) if method_type is FixedGCIM else
              QFD(initial_state=[1., 1.], time_step=T, powers=(0,), sampling=sampling))
    plan = nwqlib.plan(Eigenproblem(A=ingest_pauli((("Z", 1.0),), num_qubits=1)), method=method, seed=7)
    with Run(plan, progress=False) as run:
        point = plan.resolve(plan.experiments[0].name, bindings=(Binding(parameter="stage", value=1),
                                                                 Binding(parameter="shots", value=100)))
        extra = submit_experiment(prepare_experiment(point, run=run), run=run, collect=False)
        result = run.wait()
        assert [event.shots for event in run.trace.events] == [100, 300, 900]

    def parity(chunk):
        histogram = chunk.histogram()
        return sum(weight * (-1) ** ((index >> 1) & 1)
                   for index, weight in zip(histogram.index_list(), histogram.weights.tolist(), strict=True))

    (main,) = (chunk for chunk in result.data.observations.chunks
               if {b.parameter: b.value for b in chunk.bindings}["stage"] == 1)
    assert result.eigenvalue == pytest.approx(parity(main) / 900, rel=0, abs=1e-15)
    data = replace(result.data, observations=ObservationView(chunks=(*result.data.observations.chunks, extra)))
    pooled = plan.method.analyze(plan, data, settings={})._attach(plan, data)
    assert sorted(row.shots for row in pooled.group_moments) == [100, 900]
    assert pooled.eigenvalue == pytest.approx((parity(main) + parity(extra)) / 1000, rel=0, abs=1e-15)
    assert pooled.shot_allocation == result.shot_allocation
