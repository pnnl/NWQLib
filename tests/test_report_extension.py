"""Result displays and summaries from existing data, and an external PREP archive round trip."""

import pytest
import numpy as np

import nwqlib
from nwqlib.algorithms import Lanczos
from nwqlib.operators import ingest_pauli


def constant_result():
    return nwqlib.solve(
        nwqlib.Eigenproblem(A=ingest_pauli((("I", 2.0),), num_qubits=1)),
        method=Lanczos(initial_state=[1, 0], krylov_dimension=1),
        seed=7,
    )


def no_display_work(*args, **kwargs):
    pytest.fail("display/report performed new numerical, acquisition or archive work")


def test_scalar_display_and_report_keep_the_origin_without_new_work(tmp_path, monkeypatch):
    from io import StringIO
    from IPython.lib.pretty import pretty
    from nwqlib.core.planning import RandomStreams

    result = constant_result()
    assert result.eigenvalue == 2.0
    detached = result.revise(origin=None)
    with monkeypatch.context() as patch:
        patch.setattr(Lanczos, "plan", no_display_work)
        patch.setattr(Lanczos, "analyze", no_display_work)
        patch.setattr(type(result), "validate_plan", no_display_work)
        patch.setattr(RandomStreams, "next_seed", no_display_work)
        patch.setattr(np.linalg, "norm", no_display_work)
        for shown in (result, detached):
            print(shown, file=StringIO())
            repr(shown)
            pretty(shown)
        report = result.report()
        assert report["result"]["origin"] == result.origin.model_dump(mode="json")
        # Exact readout publishes only the proved zero sampling contribution.
        assert [f["fact"]["quantity"] for f in report["result"]["facts"]] == ["sampling"]
        assert report["receipts"] == report["artifacts"] == []
        assert detached.report()["plan"] is detached.report()["observations"] is None
    # Tab completion on any record, here a Result, its Plan, its Method and an
    # option record, lists every field, None ones included, and NWQLib's own
    # methods, but not the rest of pydantic's BaseModel API. On a Method it
    # also leaves out the protocol methods that the Method base class declares,
    # which the class and help() still show.
    from pydantic import BaseModel
    from nwqlib.algorithms.lchs import LCHS, Trotter
    from nwqlib.algorithms.protocol import Method
    protocol = {name for name, value in vars(Method).items() if not name.startswith("_") and callable(value)}
    for record in (result, result.plan, result.plan.method, LCHS(), Trotter(steps=4)):
        names = set(dir(record))
        own = {name for cls in type(record).__mro__ if cls.__module__.startswith("nwqlib")
               for name in vars(cls) if not name.startswith("_")} - set(dir(BaseModel))
        hidden = protocol if isinstance(record, Method) else set()
        assert set(type(record).model_fields) | (own - hidden) | {"model_dump", "model_dump_json"} <= names
        assert not names & ({"parse_obj", "dict", "json", "copy", "schema", "model_validate", "model_fields"}
                            | hidden)
        assert hidden <= set(dir(type(record)))
    assert {"sampling_shots", "revise", "content_id"} <= set(dir(LCHS()))
    # Storage is an independent operation; it must not call the reading API.
    monkeypatch.setattr(type(result), "report", no_display_work)
    assert nwqlib.load_result(result.save(tmp_path / "independent-save")).eigenvalue == 2.0


def test_initial_hundred_qubit_output_display_is_metadata_only(monkeypatch):
    from nwqlib._prepared_execution import Run
    from nwqlib.algorithms import LCHS
    from nwqlib.operators.inputs import PeriodicStencil
    from nwqlib.problems.inputs import StateInput, ingest_occupation

    state = ingest_occupation((0,) * 100, num_qubits=100)
    selected = nwqlib.plan(
        nwqlib.LinearDynamics(A=PeriodicStencil(num_qubits=100, mass=.1, diffusion=.1), initial_state=state, time=0),
        method=LCHS(), seed=7,
    )
    # This unacquired prepared-state request is intentionally never prepared:
    # its 2**100-amplitude output is metadata, not authorized native work.
    with Run(selected) as run:
        result = selected.method.analyze(selected, run.data, settings={})._attach(selected, run.data)
    assert not result.data.observations.chunks and result.artifact is None
    monkeypatch.setattr(StateInput, "physical_vector", no_display_work)
    monkeypatch.setattr(np, "zeros", no_display_work)
    monkeypatch.setattr(np, "empty", no_display_work)
    assert f"shape=({1 << 100},)" in str(result)
    assert "no acquired array" in str(result) and "no prepared target recorded" in str(result)
    assert result.report()["artifacts"] == []


def test_lchs_summary_discloses_existing_nonzero_bounds_and_psd_shift(monkeypatch):
    import scipy.linalg
    from nwqlib.algorithms import LCHS
    from nwqlib.algorithms.lchs import providers
    from nwqlib.artifacts import ArtifactHandle

    result = nwqlib.solve(nwqlib.LinearDynamics(A=[[-.3,.1],[.1,.4]],
        initial_state=[1.,0.], time=.1), method=LCHS(),
        execution="classical", output=nwqlib.NormSquared())
    rec = result.plan.reconstruction
    assert rec.psd_shift > 0 and rec.kernel_approximation_bound > 0 and rec.quadrature_bound > 0
    before = result.model_dump(mode="json")
    monkeypatch.setattr(LCHS, "plan", no_display_work)
    monkeypatch.setattr(LCHS, "analyze", no_display_work)
    monkeypatch.setattr(LCHS, "verify", no_display_work)
    monkeypatch.setattr(providers, "eq7_tail_bound", no_display_work)
    monkeypatch.setattr(providers, "_ellipse_rule", no_display_work)
    monkeypatch.setattr(scipy.linalg, "expm", no_display_work)
    monkeypatch.setattr(ArtifactHandle, "array", property(no_display_work))
    monkeypatch.setattr(type(result), "validate_plan", no_display_work)
    text = str(result)
    for field in ("kernel_approximation_bound", "quadrature_bound", "psd_shift"):
        assert format(getattr(rec, field), ".8g") in text
    assert "PSD premise: numerical" in text and "not total physical-output error" in text
    assert result.model_dump(mode="json") == before


def test_guided_qsci_sums_allocations_only_for_identical_gates(tmp_path):
    from nwqlib.algorithms import QSCI
    from nwqlib.operators import ingest_fermion

    problem = nwqlib.ActiveSpaceProblem(
        H=ingest_fermion([(1.0, ())], num_modes=4), alpha_modes=(0, 1), beta_modes=(2, 3),
        n_alpha=1, n_beta=1, spin_orbitals="restricted", orbital_basis="measurement basis", unit="Ha")
    plan = nwqlib.plan(problem, method=QSCI(reference=(0, 2), optimize_orbitals=False), shots=42, seed=7)
    generated = plan.reconstruction.guided_preparations
    separate = nwqlib.plan(problem, method=plan.method.revise(combine_guided=False), shots=42, seed=7)
    assert len(separate.experiments) == len(generated) == 40
    assert separate.reconstruction.guided_preparations == generated
    assert len(plan.blocks) == len(separate.blocks) == len({p.operations for p in generated}) == 2
    assert len(plan.experiments) == 2
    assert nwqlib.estimate(plan).quantity("shots").fact.value.numerator == 42
    # With no double excitations, only the window applies any exchange.
    # Each half-budget of 21 gives two shots per group and three in the last.
    # The window takes ten shots plus the last group's remainder.
    assert [plan._point_shots(e) for e in plan.experiments] == [31, 11]
    for step, group in enumerate(plan.reconstruction.settings):
        expected = tuple((i, separate._point_shots(e)) for i, e in enumerate(separate.experiments)
                         if (i % 4 == 1) == bool(step))
        assert group.guided_shots == expected
    capped = nwqlib.plan(problem, method=plan.method.revise(max_guided_shots=10), shots=42, seed=7)
    assert [capped._point_shots(e) for e in capped.experiments] == [10, 10, 10, 1, 10, 1]
    # Both last allocations have two shots and straddle the boundary.
    allocations = [0] * len(generated)
    for setting in capped.reconstruction.settings:
        for index, shots in setting.guided_shots:
            assert generated[index].operations == generated[setting.preparation].operations
            allocations[index] += shots
    assert allocations == [separate._point_shots(e) for e in separate.experiments]
    with pytest.raises(ValueError, match="largest guided allocation of 2 shots"):
        nwqlib.plan(problem, method=plan.method.revise(max_guided_shots=1), shots=42, seed=7)
    from nwqlib.algorithms.qsci import run_counts
    with nwqlib.execution.Run(plan, directory=tmp_path / "run", progress=False) as run:
        result = run.wait()
        assert run.trace.jobs == 2
        assert [row.shots for row in result.settings] == [31, 11]
        assert len({r.runtime.seed for r in result.data.receipts}) == 2
    with nwqlib.load_run(tmp_path / "run", progress=False) as run:
        assert run.wait().content_id == result.content_id
        counts = run_counts(run)
        assert counts.strata == result.acquisition.strata
        assert run.plan.reconstruction.settings == plan.reconstruction.settings
        assert run.trace.jobs == 2


def test_explicit_external_alternative_prep_roundtrip_keeps_actual_recipe(tmp_path, monkeypatch):
    from _hadamard_method import HadamardPauliExpectation
    from nwqlib.problems import ingest_occupation

    problem = nwqlib.Expectation(
        state=ingest_occupation("1", num_qubits=1),
        observable=ingest_pauli((("Z", 1.0),), num_qubits=1),
    )
    result = nwqlib.solve(
        problem, method=HadamardPauliExpectation(prep_choice="hzh"), shots=8, seed=7
    )
    assert result.value == -1.0
    assert str(result).splitlines()[0] == "Normalized expectation: -1"
    path = result.save(tmp_path / "hzh")
    with pytest.raises(ValueError, match="explicit implementation"):
        nwqlib.load_result(path)
    monkeypatch.setattr(
        HadamardPauliExpectation,
        "plan",
        lambda *a, **k: pytest.fail("archive replanned external Method"),
    )
    restored = nwqlib.load_result(path, method=HadamardPauliExpectation)
    assert restored.content_id == result.content_id and restored.value == result.value
    assert restored.plan.method.prep_choice == "hzh"
    assert restored.plan.blocks[0].record == result.plan.blocks[0].record
    assert restored.plan.blocks[0]._constructor is result.plan.blocks[0]._constructor
    assert restored.analyze().value == -1.0
    assert nwqlib.solve(restored.plan).value == -1.0
    assert result.data.trace.events == restored.data.trace.events
