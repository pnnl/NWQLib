"""Actual external Method science, selected bindings and explicit registration."""

from pathlib import Path
import subprocess
import sys
from typing import ClassVar

import pytest

from _hadamard_method import HadamardPauliExpectation
from _hadamard_method_metadata import DESCRIPTOR, REGISTRATION
from nwqlib import Expectation, plan, prepare, submit
from nwqlib.algorithms.authoring import FixedCircuitArchive
from nwqlib.algorithms.protocol import AlgorithmDescriptor, Method
from nwqlib.core.analysis import Result
from nwqlib.core.planning import Plan
from nwqlib.algorithms.registry import (
    AlgorithmRegistry,
    Registration,
    direct_method,
)
from nwqlib.operators import ingest_pauli


def selected(state, label):
    return plan(
        Expectation(state=state, observable=ingest_pauli(((label, 1.0),), num_qubits=len(label))),
        method=HadamardPauliExpectation(),
        shots=None,
        seed=7,
    )


def execute(chosen):
    assert sum(r.width for r in chosen.construction.program.registers) <= 2
    with submit(prepare(chosen)) as run:
        result = run.wait(timeout=10)
        assert run.trace.jobs == 1 and len(result.contribution_ids) == 1
        return result


def test_external_hadamard_three_independent_states_and_wrong_pair():
    # Z|0>=|0>, <+|Z|+>=0, and Y(1,i)^T=(1,i)^T. The last
    # equality changes sign if controlled Y loses its complex phase.
    results = [
        execute(selected(state, pauli))
        for state, pauli in (((1.0, 0.0), "Z"), ((1.0, 1.0), "Z"), ((1.0, 1j), "Y"))
    ]
    assert [r.value for r in results] == pytest.approx([1.0, 0.0, 1.0], rel=0, abs=2e-12)
    for result in results:
        assert result.ancilla_label == "IZ"
        with pytest.raises(ValueError, match="reconstruction relation"):
            result.revise(value=0.5).validate_plan(result.plan)
    with pytest.raises(ValueError, match="actual Plan acquisition"):
        results[0].plan.method.analyze(results[0].plan, results[1].data, settings={})
    # The original legal Result still supports a declared reanalysis.
    assert results[0].analyze().value == pytest.approx(1.0, rel=0, abs=2e-12)


def test_external_method_limit_gives_a_limited_row_and_an_option_error_raises():
    """A Method raises the public class for its own limit. Any other ValueError is no row and stops the comparison."""
    import nwqlib
    from nwqlib._limits import ResourceLimitError as library_class
    from nwqlib.algorithms import ResourceLimitError

    assert ResourceLimitError is library_class

    class AtItsLimit(HadamardPauliExpectation):
        def plan(self, problem, **options):
            raise ResourceLimitError("this Method needs 64 work units, above its limit of 8")

    class WithABadOption(HadamardPauliExpectation):
        def plan(self, problem, **options):
            raise ValueError("this option conflicts with that one")

    problem = Expectation(state=(1.0, 0.0), observable=ingest_pauli((("Z", 1.0),), num_qubits=1))
    compared = nwqlib.compare(problem, methods=(AtItsLimit(), HadamardPauliExpectation()), seed=7)
    assert compared.rows[0].plan is None and compared.rows[0].resource_limited
    assert "64 work units" in compared.rows[0].reason
    assert compared.rows[1].plan is not None and not compared.rows[1].resource_limited
    with pytest.raises(ValueError, match="conflicts") as raised:
        nwqlib.compare(problem, methods=(WithABadOption(), HadamardPauliExpectation()), seed=7)
    assert type(raised.value) is ValueError


def test_registry_loads_only_exact_selected_factory_and_never_source_paths(monkeypatch):
    import _hadamard_method as implementation

    registry = AlgorithmRegistry((REGISTRATION,))
    calls = []

    def factory(**configuration):
        calls.append(configuration)
        return HadamardPauliExpectation(**configuration)

    monkeypatch.setattr(implementation, "HadamardPauliExpectation", factory)
    assert AlgorithmRegistry().discover() == () and registry.discover() == (REGISTRATION,)
    assert not calls
    actual = registry.resolve(
        REGISTRATION.source, expected_type=HadamardPauliExpectation, prep_choice="hzh"
    )
    assert actual.prep_choice == "hzh" and calls == [{"prep_choice": "hzh"}]
    assert direct_method(actual) is actual
    for source, error in (
        (REGISTRATION.source.revise(version="missing"), LookupError),
        (REGISTRATION.source.revise(reference="os:system"), ValueError),
    ):
        with pytest.raises(error):
            registry.resolve(source)
    assert len(calls) == 1
    with pytest.raises(ValueError, match="duplicate"):
        AlgorithmRegistry((REGISTRATION, REGISTRATION))
    mismatch = Registration(
        source=REGISTRATION.source,
        factory=REGISTRATION.factory,
        descriptor=DESCRIPTOR.revise(maintenance="different description"),
    )
    with pytest.raises(ValueError, match="descriptor differs"):
        AlgorithmRegistry((mismatch,)).resolve(REGISTRATION.source)


def test_fresh_protocol_import_attempt_audit():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "docs/scripts/check_algorithm_protocol.py"],
        cwd=root,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


READ_BACK = r"""
import json, sys
from _ghz_method import GHZMethod
from _hadamard_method import HadamardPauliExpectation
from nwqlib import load_result, load_run
from nwqlib.backends import AerBackend

def no_planning(*args, **kwargs):
    raise AssertionError("the archive planned the Method again")

GHZMethod.plan = HadamardPauliExpectation.plan = no_planning
report = {}
for name, method in (("ghz", GHZMethod), ("hadamard", HadamardPauliExpectation)):
    saved = load_result(sys.argv[1] + f"/{name}-result", method=method)
    with load_run(sys.argv[1] + f"/{name}-run", backend=AerBackend(), method=method) as run:
        reopened = run.resume().result
        exposure = run.exposure["completed"]
    report[name] = dict(
        ids=[saved.content_id, reopened.content_id],
        value=[list(map(list, saved.counts)) if name == "ghz" else saved.value,
               list(map(list, saved.analyze().counts)) if name == "ghz" else saved.analyze().value],
        blocks=[block.record.content_id for block in saved.plan.blocks],
        exposure=[exposure["jobs"], exposure["shots"]])
print(json.dumps(report))
"""


def test_the_standard_archive_reopens_ghz_and_hadamard_in_another_process(tmp_path):
    """Two Methods without saving code of their own, each saved as a Result and as a Run with a folder.

    A second Python process imports both Methods from the same modules and
    reopens everything without planning again. The GHZ counts and the
    Hadamard value come back unchanged and are analyzed again to the same
    Result, and resuming each finished Run submits nothing. The Hadamard input
    is asymmetric: for psi = (1, i)/sqrt(2), Y psi = psi, and c = -2, so the
    ancilla mean is sign(c) <psi|Y|psi> = -1 in every shot and the value is
    |c| * (-1) = -2. A lost sign or a coefficient applied twice changes it.
    """
    import json
    import os

    from _ghz_method import GHZMethod, GHZProblem, case
    from nwqlib.operators import ingest_pauli

    chosen = {
        "ghz": plan(GHZProblem(qubits=3), method=GHZMethod(), shots=100, seed=7),
        "hadamard": plan(Expectation(state=(1.0, 1j), observable=ingest_pauli((("Y", -2.0),), num_qubits=1)),
                         method=HadamardPauliExpectation(), shots=64, seed=7),
    }
    expected = {}
    for name, selection in chosen.items():
        prepared = prepare(selection, directory=tmp_path / f"{name}-run")
        with prepared.run as run:
            submit(prepared)
            result = run.wait(timeout=30)
        result.save(tmp_path / f"{name}-result")
        expected[name] = result
    assert case().accepts(expected["ghz"])  # each outcome with the count of its saved bin
    (bits, low), (other, high) = expected["ghz"].counts
    swapped = expected["ghz"].revise(counts=((bits, high), (other, low)))._attach(expected["ghz"].plan,
                                                                            expected["ghz"].data)
    assert low != high and not case().accepts(swapped)
    assert expected["hadamard"].value == -2.0

    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(root / "src"), str(root / "tests"))))
    completed = subprocess.run([sys.executable, "-c", READ_BACK, str(tmp_path)], env=env, cwd=tmp_path,
                               text=True, capture_output=True, check=False)
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout.splitlines()[-1])
    for name, result in expected.items():
        assert report[name]["ids"] == [result.content_id] * 2
        assert report[name]["blocks"] == [block.record.content_id for block in result.plan.blocks]
        assert report[name]["exposure"] == [1, result.plan.shots]
    assert report["ghz"]["value"] == [list(map(list, expected["ghz"].counts))] * 2
    assert report["hadamard"]["value"] == [-2.0, -2.0]


def test_standard_archive_requires_the_result_class_before_a_saved_run(tmp_path):
    """The Result class needed to reopen a GHZ measurement must be known before its submission."""
    from _ghz_method import GHZMethod, GHZProblem

    class MissingResult(GHZMethod):
        result_type = None

    selection = plan(GHZProblem(), method=MissingResult(), shots=100, seed=7)
    with pytest.raises(TypeError, match="result_type"):
        with prepare(selection, directory=tmp_path / "run", progress=False).run:
            pass
    # Local use without a saved Run needs no reconstruction from files.
    with prepare(selection, progress=False).run as run:
        assert sum(count for _, count in run.wait().counts) == 100


@pytest.mark.parametrize("part", ["undeclared Problem", "nested state", "Record under Any", "Method state",
                                  "nested Method operator", "live input", "own constructor"])
def test_the_standard_archive_refuses_what_it_cannot_rebuild_before_writing(tmp_path, monkeypatch, part):
    """Each Plan has one part that the standard archive could not rebuild, and saving refuses before any write.

    A Problem class that the Method does not declare, a state input inside a
    declared Problem's tuple field, a `StateData` field of the Method, an
    operator inside a tuple field of the Method, a live input bound with
    ``_bind`` and a block bound to an author's constructor each name what is
    wrong. The saved fields of such an input keep only its description. A
    `Source` in an `Any` field of the Problem is refused too, because its saved
    fields rebuild it as a plain dict and so change the Plan's content hash. A Result
    of the undeclared Problem also leaves no folder behind.
    """
    from typing import Any, ClassVar

    from _ghz_method import GHZMethod, GHZProblem, ghz_circuit
    from nwqlib._choice_archive import ArchiveFiles
    from nwqlib.blocks.selection import SelectedBlock
    from nwqlib.core.records import Source
    from nwqlib.operators import ingest_pauli
    from nwqlib.problems.inputs import state_input
    from nwqlib.problems.records import StateData

    class Supplied(GHZProblem):
        extra: Any = None

    class SuppliedMethod(GHZMethod):
        problem_type: ClassVar[type] = Supplied

    class UndeclaredMethod(GHZMethod):
        problem_type: ClassVar[type | None] = None

    class StatefulMethod(GHZMethod):
        reference: StateData

    class NestedMethod(GHZMethod):
        extra: Any = None

    if part == "undeclared Problem":
        selection, match = plan(GHZProblem(qubits=2), method=UndeclaredMethod(), shots=8, seed=7), "problem_type"
    elif part == "nested state":
        problem = Supplied(qubits=2, extra=(1, (state_input(ghz_circuit(2)),)))
        selection, match = plan(problem, method=SuppliedMethod(), shots=8, seed=7), r"Problem\.extra\[1\]\[0\]"
    elif part == "Record under Any":
        source = Source(name="pyscf", version="2.9", domain="integrals", reference="doi:10.1063/5.0006074")
        problem = Supplied(qubits=2, extra={"integrals": source})
        selection, match = plan(problem, method=SuppliedMethod(), shots=8, seed=7), "Problem .*Supplied"
    elif part == "Method state":
        method = StatefulMethod(reference=[2**-.5, 0, 0, 2**-.5])
        selection, match = plan(GHZProblem(qubits=2), method=method, shots=8, seed=7), r"Method\.reference "
    elif part == "nested Method operator":
        method = NestedMethod(extra=(1, (ingest_pauli((("Z", 1.0),), num_qubits=1),)))
        selection, match = plan(GHZProblem(qubits=2), method=method, shots=8, seed=7), r"Method\.extra\[1\]\[0\]"
    else:
        original = plan(GHZProblem(qubits=2), method=GHZMethod(), shots=8, seed=7)
        (body,) = original.blocks
        if part == "live input":
            selection, match = original.revise()._bind(blocks=original.blocks, circuit=ghz_circuit(2)), "circuit"
        else:
            own = SelectedBlock.bind(body.record, payload=body._payload,
                                     constructor=lambda *args, **kwargs: body._constructor(*args, **kwargs))
            selection, match = original.revise()._bind(blocks=(own,)), "'body'"
    writes = []
    monkeypatch.setattr(ArchiveFiles, "writer", lambda self, name: writes.append(name))
    files = ArchiveFiles(tmp_path / "archive", None)
    files.path.mkdir()
    with pytest.raises(TypeError, match=match):
        selection.method.save_archive(selection, files)
    assert writes == [] and not any(files.path.iterdir())
    if part == "undeclared Problem":
        monkeypatch.undo()
        with prepare(selection).run as run:
            with pytest.raises(TypeError, match="problem_type"):
                run.resume().result.save(tmp_path / "result")
        assert not (tmp_path / "result").exists()


def test_standard_result_fields_survive_the_same_read_as_the_run(tmp_path):
    from typing import Any

    from _ghz_method import GHZMethod, GHZProblem, GHZResult
    from nwqlib import load_result, load_run, solve
    from nwqlib.core.records import Source
    from nwqlib.execution import Run
    from nwqlib.problems.records import StateData

    class Vector(GHZResult):
        direction: StateData

    class Untyped(GHZResult):
        source: Any

    class Typed(GHZResult):
        source: Source

    class WithSource(GHZMethod):
        result_type: ClassVar[type] = Typed

        def analyze(self, plan, data, *, settings):
            result = super().analyze(plan, data, settings=settings)
            fields = dict(direction=[1, 0]) if self.result_type is Vector else dict(source=self.descriptor.source)
            return self.result_type(**result.model_dump(exclude_computed_fields=True), **fields)

    class WithState(WithSource):
        result_type: ClassVar[type] = Vector

    class WithAny(WithSource):
        result_type: ClassVar[type] = Untyped

    for method, field in ((WithState(), "direction"), (WithAny(), "source")):
        selected = plan(GHZProblem(), method=method, shots=8, seed=7)
        computed = solve(selected)
        with pytest.raises(TypeError, match=field):
            computed.save(tmp_path / "invalid")
        with Run(selected, directory=tmp_path / field, progress=False) as run:
            with pytest.raises(TypeError, match=field):
                run.wait()
            assert run.result is None and run.completed_observation(run.trace.events[0].attempt).returned_shots == 8

    selected = plan(GHZProblem(), method=WithSource(), shots=8, seed=7)
    with Run(selected, directory=tmp_path / "typed", progress=False) as run:
        result = run.wait()
        saved = result.save(tmp_path / "result")
    with load_run(tmp_path / "typed", method=WithSource, progress=False) as run:
        for restored in (run.wait(), load_result(saved, method=WithSource)):
            assert restored.source == result.source and restored.content_id == result.content_id


def test_the_standard_archive_reopens_a_declared_record_type_and_plain_values_after_moving(tmp_path):
    """A `Source` under `dict[str, Source]` and plain values under `Any` reopen from moved Run and Result folders.

    Loading builds the declared field type, so the `Source` comes back as a
    `Source`. A tuple under `Any` comes back as a list, whose saved fields
    and the Plan's content hash are the same, so it is no reason to refuse
    the Plan. Loading attaches the Result only to its own Plan, so reopening
    shows that the Plan kept its content hash.
    """
    import shutil
    from typing import Any, ClassVar

    from _ghz_method import GHZMethod, GHZProblem
    from nwqlib import load_result, load_run
    from nwqlib.core.records import Source

    class Described(GHZProblem):
        sources: dict[str, Source] = {}
        extra: Any = None

    class DescribedMethod(GHZMethod):
        problem_type: ClassVar[type] = Described

    source = Source(name="pyscf", version="2.9", domain="integrals", reference="doi:10.1063/5.0006074")
    selection = plan(Described(qubits=2, sources={"integrals": source}, extra={"pair": (1, 2)}),
                     method=DescribedMethod(), shots=8, seed=7)
    prepared = prepare(selection, directory=tmp_path / "run")
    with prepared.run as run:
        submit(prepared)
        result = run.wait(timeout=30)
    result.save(tmp_path / "result")
    for name in ("run", "result"):
        shutil.move(tmp_path / name, tmp_path / f"moved-{name}")
    loaded = load_result(tmp_path / "moved-result", method=DescribedMethod)
    assert loaded.plan.problem.sources == {"integrals": source} and loaded.plan.problem.extra == {"pair": [1, 2]}
    with load_run(tmp_path / "moved-run", method=DescribedMethod) as reopened:
        assert reopened.result.counts == loaded.counts == result.counts


class SmallestValue(Result):
    """The smallest objective value among the measured points and the point, 0 or 1."""

    value: float
    index: int

    def validate_plan(self, plan):
        self._validate_common_plan(plan, Plan)
        if self.index not in (0, 1):
            raise ValueError("the point must be 0 or 1")


class BinaryMinimum(FixedCircuitArchive, Method):
    """Measure one qubit of (|0> + |1>)/sqrt(2) and score each measured outcome with the Problem's objective."""

    descriptor: ClassVar[AlgorithmDescriptor] = AlgorithmDescriptor(method="binary_minimum", version="1")
    result_type: ClassVar[type[Result]] = SmallestValue

    def plan(self, problem, *, output, execution, shots, rng):
        from _ghz_method import ghz_circuit, ghz_program
        from nwqlib.blocks import SelectedConstruction, select_preparation
        from nwqlib.core.planning import Experiment, ObservationSpec
        from nwqlib.problems.inputs import state_input

        body = select_preparation("body", state_input(ghz_circuit(1)))
        return Plan(problem=problem, method=self, output=output, execution=execution, shots=shots,
                    randomness=rng.snapshot(),
                    construction=SelectedConstruction(program=ghz_program(1, body), selections=(body.record,)),
                    experiments=(Experiment(name="sample", setting="computational",
                                            observation=ObservationSpec(kind="counts", shots=shots)),),
                    )._bind(blocks=(body,))

    def analyze(self, plan, data, *, settings):
        (chunk,) = data.observations.chunks
        variable = plan.problem.variables[0]
        value, index = min((float(plan.problem.objective.subs(variable, point)), point)
                           for point in chunk.histogram().index_list())
        return SmallestValue(value=value, index=index, plan_id=plan.content_id,
                             construction_id=plan.construction.content_id,
                             observation_id=data.observations.content_id, contribution_ids=(chunk.content_id,))


def test_the_standard_archive_reopens_an_optimization_whose_objective_the_analysis_evaluates(tmp_path):
    """A Method of one's own scores the measured points 0 and 1 with the SymPy objective of a built-in `Optimization`.

    For f(x) = (x - 2/3)**2 the points score f(0) = 4/9 and f(1) = 1/9, and
    100 shots of (|0> + |1>)/sqrt(2) measure both, so the analysis gives the
    value 1/9 at point 1. A Run prepared and closed before its measurement
    reopens, measures once and gives it, and so do the saved Result and its
    reanalysis, which evaluate the reopened objective.
    """
    import sympy as sp

    from nwqlib import load_result, load_run
    from nwqlib.problems import Optimization

    x = sp.Symbol("x", real=True)
    problem = Optimization(objective=(x - sp.Rational(2, 3))**2, variables=(x,), bounds=((0.0, 1.0),))
    selection = plan(problem, method=BinaryMinimum(), shots=100, seed=7)
    with prepare(selection, directory=tmp_path / "run").run as run:
        assert not run.trace.events
    with load_run(tmp_path / "run", method=BinaryMinimum) as run:
        result = run.wait(timeout=30)
        assert run.trace.jobs == 1
    loaded = load_result(result.save(tmp_path / "result"), method=BinaryMinimum)
    assert loaded.content_id == result.content_id
    for item in (result, loaded, loaded.analyze()):
        assert (item.value, item.index) == (1 / 9, 1)


def test_ghz_counts_without_an_error_frame_have_a_shot_estimate():
    from nwqlib import estimate
    from _ghz_method import GHZMethod, GHZProblem

    selection = plan(GHZProblem(qubits=2), method=GHZMethod(), shots=128, seed=7)
    assert estimate(selection).measurements.requested_shots.fact.value.numerator == 128


def test_check_method_runs_the_ghz_case_with_its_wrong_bit_width(monkeypatch):
    """`check-method` on the GHZ case passes, and the wrong Result is the case's 4-bit outcome on a 3-qubit Plan.

    A GHZResult whose `validate_plan` accepted any width would let that wrong
    Result through, which the check reports.
    """
    from _ghz_method import GHZResult, case
    from nwqlib.algorithms.authoring import check_method

    assert check_method(case())["status"] == "CONFORMANT"
    monkeypatch.setattr(GHZResult, "validate_plan", lambda self, plan: None)
    with pytest.raises(ValueError, match="invalid scientific pair was accepted"):
        check_method(case())
