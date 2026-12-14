"""Static preparation keeps its original backend seed, seed-specific calibrations keep their domains, and a static Run counts the work it has reserved before it pays for more."""

import numpy as np
import pytest

import nwqlib
from nwqlib._prepared_execution import Run


def backend_draws(entropy, count):
    """Independent uint32 oracle: low then high halves of PCG64 raw words."""
    _, backend = np.random.SeedSequence(entropy).spawn(2)
    words = np.random.PCG64(backend).random_raw((count + 1) // 2)
    return [part for word in words for part in (int(word) & 0xFFFFFFFF, int(word) >> 32)][:count]


def forbidden(*args, **kwargs):
    raise AssertionError("static read/resume replayed native or numerical work")


@pytest.mark.parametrize("reopen", (False, True))
@pytest.mark.parametrize("templates", (True, False), ids=("row-templates", "one-by-one"))
def test_a_charge_refused_by_the_data_budget_keeps_its_seed_for_a_retry(tmp_path, reopen, templates, monkeypatch):
    """Eight sampled LCHS rows on local Aer: max_data_bytes refuses the first point's preparation charge.

    The budget admits the readout checks but not the charge, so nothing is prepared or acquired. After
    ``run.extend_limits``, on the same Run or after reopening it, every row has the seed of a Run whose
    budget was ample from the start, and the Result is the same. Row templates and preparing each point
    in turn restore the random stream at different places, so both routes run.
    """
    from nwqlib.execution import ExecutionLimits
    from test_ibm_backend import sampled_lchs_plan

    plan = sampled_lchs_plan()
    if not templates:
        monkeypatch.setattr(type(plan.method), "has_row_templates", lambda self, selected: False)
    with Run(plan, directory=tmp_path / "size", progress=False) as sizing:
        created = sum(sizing._state[key] for key in ("data_bytes", "array_bytes", "payload_bytes", "external_bytes"))

    def finished(folder, budget):
        run = Run(plan, directory=folder, limits=ExecutionLimits(max_data_bytes=budget), progress=False)
        try:
            if budget < 2_000_000:
                with pytest.raises(ValueError, match="max_data_bytes"):
                    run.resume()
                assert run.trace.preparations == len(run.trace.events) == 0
                if reopen:
                    run.close()
                    run = nwqlib.load_run(folder, progress=False)
                run.extend_limits(max_data_bytes=2_000_000)
            run.resume()
            return [item.runtime.seed for item in run._state["workflow_items"].values()], run.result.value
        finally:
            run.close()

    seeds, value = finished(tmp_path / "ample", 2_000_000)
    assert len(seeds) == 8 and finished(tmp_path / "retry", created + 256) == (seeds, value)


class _Stop(BaseException):
    """Interrupts a Run from its progress callback after three collected rows."""


def test_aer_binds_sampled_pair_rows_to_their_templates_with_each_rows_seed(tmp_path, monkeypatch):
    """Aer lowers and translates each sampled-pair template once and runs each row with its own seed.

    Eight rows share five templates, so five lowerings serve them. Every row is its own attempt that
    binds its values to the shared translated circuit and runs with its workflow row's seed, and the
    rows keep separate counts sources. Reopening after preparing one row must reuse its template for
    later rows. Reopening after collecting three rows must reuse all five templates.
    """
    from qiskit_aer import AerSimulator
    from nwqlib._counts import CountsSources
    from nwqlib._prepared_execution import _fixes_footprint
    from nwqlib.backends import qiskit_aer
    from nwqlib.blocks import lowering
    from test_ibm_backend import sampled_lchs_plan

    plan = sampled_lchs_plan(lcu_select="structured", control_copies=2)
    # This built-in route's memory check keeps to the first point of an axis.
    assert all(_fixes_footprint(plan, experiment) for experiment in plan.experiments)
    lowered, translated, seeds = [], [], []
    lower, translate, simulate = lowering._lower_qiskit, qiskit_aer._lower_aer_circuit, AerSimulator.run
    monkeypatch.setattr(lowering, "_lower_qiskit", lambda *args, **kwargs: lowered.append(1) or lower(*args, **kwargs))
    monkeypatch.setattr(qiskit_aer, "_lower_aer_circuit",
                        lambda *args, **kwargs: translated.append(1) or translate(*args, **kwargs))
    monkeypatch.setattr(AerSimulator, "run", lambda self, circuit, **kwargs: seeds.append(
        kwargs.get("seed_simulator")) or simulate(self, circuit, **kwargs))

    def stop(stage, done, total):
        if stage == "collect" and done == 3:
            raise _Stop

    def records(run):
        items = run._state["workflow_items"]
        return {key: run.prepared_artifact(item.prepared_id) for key, item in items.items()}

    with nwqlib.prepare(plan, directory=tmp_path / "run", progress=False).run as run:
        assert len(lowered) == 1 and run.trace.events == ()
    with pytest.raises(_Stop):
        with nwqlib.load_run(tmp_path / "run", progress=stop) as run:
            run.resume()
    assert len(lowered) == 5 and len(seeds) == 3
    before = len(translated)
    with nwqlib.load_run(tmp_path / "run", progress=False) as run:
        run.resume()
        items = run._state["workflow_items"]
        assert run.result is not None and len(run.trace.submissions) == len(items) == 8
        assert (len(lowered), len(translated)) == (5, before)
        assert seeds == [item.runtime.seed for item in items.values()] and len(set(seeds)) == 8
        saved = records(run)
        sources = CountsSources(run.prepared_artifact, run._acquisition)
        assert len({sources._preparation(record.content_id).stream for record in saved.values()}) == 8
        # After reopening, the rows of a template restore one circuit, the one their estimate counts.
        restored = {}
        for handle in run._state["handles"].values():
            restored.setdefault(handle.record.template.key, set()).add(id(handle._restore_native().circuit))
        assert [len(circuits) for circuits in restored.values()] == 5 * [1]
        assert run._state["native_held"] == sum(handle._native_bytes for handle in run._state["handles"].values())
    assert all(record.template is not None and record.runtime == items[key].runtime
               and record.counts_sampling.seed == items[key].runtime.seed
               and record.probability_window_exclusions is None for key, record in saved.items())
    assert len({record.template.key for record in saved.values()}) == 5


def test_aer_prepares_the_rows_of_templates_it_cannot_bind_one_by_one(monkeypatch):
    """Aer prepares the rows of a template that needs its values, or that has none, on their own.

    The first template replaces a parameterized RZ by the equal HamiltonianGate(Z/2, t), whose
    translation needs t, and the second is split into templates without parameters. Their rows are
    prepared one by one, while the other three templates are still bound. Every row is charged and
    run once, with the seed that preparing all eight rows one by one draws (``backend_draws``).
    """
    from dataclasses import replace
    from qiskit.circuit.library import HamiltonianGate
    from nwqlib.blocks import lowering
    from test_ibm_backend import sampled_lchs_plan

    plan = sampled_lchs_plan(lcu_select="structured", control_copies=2)
    ordinary = type(plan.method).row_templates

    def timed(template):
        circuit = template.circuit.copy()
        index = next(index for index, item in enumerate(circuit.data)
                     if item.operation.name == "rz" and item.operation.is_parameterized())
        item = circuit.data[index]
        circuit.data[index] = item.replace(operation=HamiltonianGate(np.diag([.5, -.5]), item.operation.params[0]))
        return replace(template, circuit=circuit)

    def concrete(template):
        return tuple(replace(template, key=f"{template.key}:{key}", parameters=(), rows=((key, ()),),
                             circuit=template.circuit.assign_parameters(dict(zip(template.parameters, values))))
                     for key, values in template.rows)

    split = {}

    def row_templates(self, selected, points):
        first, second, *rest = ordinary(self, selected, points)
        split.update(timed=[key for key, _ in first.rows], concrete=[key for key, _ in second.rows])
        return (timed(first), *concrete(second), *rest)

    lowered, lower = [], lowering._lower_qiskit
    monkeypatch.setattr(lowering, "_lower_qiskit", lambda *args, **kwargs: lowered.append(1) or lower(*args, **kwargs))
    monkeypatch.setattr(type(plan.method), "row_templates", row_templates)
    with Run(plan, progress=False) as run:
        run.resume()
        items = run._state["workflow_items"]
        records = {key: run.prepared_artifact(item.prepared_id) for key, item in items.items()}
        assert run.result is not None and len(run._state["preparation_charges"]) == len(run.trace.submissions) == 8
    alone = split["timed"] + split["concrete"]
    assert {key for key, record in records.items() if record.template is None} == set(alone)
    assert len(lowered) == 3 + len(alone)
    assert [item.runtime.seed for item in items.values()] == [record.runtime.seed for record in records.values()] \
        == backend_draws(11, 8)


def test_aer_asks_the_method_only_about_counts_points_and_streams_a_plan_without_templates(monkeypatch):
    """Aer groups only counts points, and a Plan whose Method has no templates runs its points as they come.

    An exact probability readout is never asked about or bound: alone, the Method is not asked, and
    next to a counts experiment it is asked about the counts points only. Each record matches its
    point's own preparation, with the seed drawn in Plan order. With the inherited
    ``Method.row_templates``, a Run of 48 range-axis points generates its first point twice before
    its first result, for the check of the known work and for its preparation, and so does
    ``prepare(settings="all")`` before that preparation.
    """
    from nwqlib.core.planning import Plan, ReadoutDetails
    from test_selected_runtime import AxisToy, axis_plan

    def probabilities(selected, batch):
        program = selected.construction.program
        definitions = tuple(item.revise(node=item.node.revise(observation_kind="probabilities", repetitions=1))
                            if item.id == batch else item for item in program.definitions)
        experiments = tuple(item.revise(readout=ReadoutDetails(qubits=(0,))) if item.batch == batch else item
                            for item in selected.experiments)
        return selected.revise(construction=selected.construction.revise(program=program.revise(
            definitions=definitions)), experiments=experiments)

    asked = []
    with monkeypatch.context() as patch:
        patch.setattr(AxisToy, "row_templates", lambda self, selected, points: asked.append(
            [point.key for point in points]))
        for selected, expected, kinds in ((probabilities(axis_plan(2, method=AxisToy()), "axis"), [], 2 * ["probabilities"]),
                                          (probabilities(axis_plan(2, flat="flat", method=AxisToy()), "flat"),
                                           [["series[row=0]", "series[row=1]"]], 2 * ["counts"] + ["probabilities"])):
            asked.clear()
            with Run(selected, progress=False) as run:
                run.resume()
                records = [run.prepared_artifact(item.prepared_id) for item in run._state["workflow_items"].values()]
            assert asked == expected and [record.observation.kind for record in records] == kinds
            assert all(record.template is None for record in records)
            assert [record.runtime.seed for record in records] == backend_draws(14, len(records))

    generated, points = [], Plan._static_points

    def counted(self, *args, **kwargs):
        for point in points(self, *args, **kwargs):
            generated.append(point.key)
            yield point

    def stop(stage, done, total):
        if stage in ("collect", "prepare") and done:
            raise _Stop

    monkeypatch.setattr(Plan, "_static_points", counted)
    with pytest.raises(_Stop):
        with Run(axis_plan(48, method=AxisToy()), progress=stop) as run:
            run.resume()
    assert generated == ["series[row=0]", "series[row=0]"]
    generated.clear()
    with pytest.raises(_Stop):
        nwqlib.prepare(axis_plan(48, method=AxisToy()), settings="all", progress=stop)
    assert generated == ["series[row=0]", "series[row=0]"]


def test_memory_of_a_static_plan_is_compared_per_circuit_for_the_first_and_as_a_whole_before_paid_work():
    """Five rows on Aer, each keeping one measured bit (200 bytes) and using one instruction (256 bytes) in passing.

    The first circuit needs 200 + 256 bytes and all five 5*200 + 256, the instruction list being temporary.
    A limit between the two lets the first circuit be prepared and inspected, while preparing everything or
    running the Plan refuses before any further preparation or any attempt. At the exact total the whole Plan
    runs, with a prepared circuit counted once, as held, and not again as remaining.

    Fixed shots do not fix the circuit. When a Repeat count reads the axis, the rows hold (100 + 200) and
    (200 + 200) bytes in either order, with a 2000-byte definition and three instructions at the largest,
    3468 in all. A definition with a parameter that reads the axis stays live while the next one is built,
    so two rows with 300 bytes each and two instructions need 2*300 + 2*256 + 2*1000. Two such calls whose
    arguments are row and 3*row share one definition at row 0, but rows 1 and 2 each build two new ones beside
    two of the row before, so three rows of (2*100 + 200) bytes and three instructions need
    3*400 + 3*256 + 2*1000 + 2*1000, though the first row alone suggests one definition less.
    """
    from qiskit import QuantumCircuit
    from nwqlib._prepared_execution import prepare_static
    from nwqlib.blocks import BlockSemantics, SelectedDefinition, select_zero_reflection
    from nwqlib.blocks.lowering import INSTRUCTION_BYTES
    from nwqlib.blocks.selection import NATIVE_POSITION_BYTES, SelectedBlock
    from nwqlib.core import Basis, Source
    from nwqlib.ir import (
        Argument, Binary, BlockCall, BlockSignature, Constant, Definition, ExprRef, Expression, Parameter,
        ParameterRef, PortMap, QuantumPort, Repeat,
    )
    from test_selected_runtime import AxisToy, axis_plan

    class Limited(AxisToy):
        max_bytes: int | None = None

    def rows_from_one(chosen, *, added, nodes, expressions, block, start=1):
        """Start the axis at ``start`` and insert the nodes ``added`` before the measurement of the Plan's one experiment."""
        program = chosen.construction.program
        definitions = []
        for item in program.definitions:
            if item.id == "body":
                item = item.revise(node=item.node.revise(children=("allocate", *added, "measure", "release")))
            if item.id == "axis":
                item = item.revise(node=item.node.revise(axes=(item.node.axes[0].revise(start=start, stop=3),)))
            definitions.append(item)
        program = program.revise(definitions=(*definitions, *nodes), signatures=(block.record.signature,),
                                 expressions=expressions)
        return chosen.revise(construction=chosen.construction.revise(program=program, selections=(block.record,)))._bind(
            blocks=(block,))

    def repeated(limit, *expressions):
        raw = select_zero_reflection("known", 1)
        block = SelectedBlock.bind(raw.record, payload=raw._payload, constructor=raw._constructor,
                                   native_bytes=100, definition_bytes=2000)
        nodes = (Definition(id="call", node=BlockCall(signature="known", ports=(PortMap(port="system", wire="q"),))),
                 Definition(id="repeat", node=Repeat(body="call", count=ExprRef(expression="count"))))
        return rows_from_one(axis_plan(2, method=Limited(max_bytes=limit)), added=("repeat",), nodes=nodes,
                             expressions=expressions, block=block)

    def counted_rows(limit):
        """The Repeat count is the row: 1, then 2."""
        return repeated(limit, Expression(id="count", value=ParameterRef(parameter="row")))

    def reversed_rows(limit):
        """The Repeat count is 3 - row: 2, then 1."""
        return repeated(limit, Expression(id="row", value=ParameterRef(parameter="row")),
                        Expression(id="three", value=Constant(value=3)), Expression(id="minus", value=Constant(value=-1)),
                        Expression(id="negative", value=Binary(op="multiply", left="row", right="minus")),
                        Expression(id="count", value=Binary(op="add", left="three", right="negative")))

    def rotation():
        source = Source(name="test.ry", version="1", domain="one-qubit rotation", reference="Ry(theta)")
        record = SelectedDefinition(signature=BlockSignature(name="rotation", target=source,
            quantum=(QuantumPort(name="q", width=1),), parameters=(Parameter(name="theta", domain="integer"),)),
            semantics=BlockSemantics(kind="unknown", input=None,
                basis=Basis(identity="computational", dimension=2, ordering="q0 rightmost"),
                relation="Ry(theta)", input_projector="identity", output_projector="identity",
                success="deterministic", workspace=0, restoration="none", epsilon=None,
                approximation_metric="operator norm", approximation_evidence="native roundoff unknown",
                inverse_legal=False, control_legal=False, phase="none"),
            implementation=source, choice="Ry", decomposition=None, cost_law=None, cost_context="one angle",
            construction_work=1)

        def build(selected, arguments, method_context):
            circuit = QuantumCircuit(1)
            circuit.ry(dict(arguments)["theta"], 0)
            return circuit

        return SelectedBlock.bind(record, constructor=build, native_bytes=100, definition_bytes=1000)

    def rotations(*arguments):
        return tuple(Definition(id=f"call-{argument}", node=BlockCall(signature="rotation", ports=(PortMap(port="q", wire="q"),),
            arguments=(Argument(parameter="theta", value=ExprRef(expression=argument)),))) for argument in arguments)

    def frontier_rows(limit):
        return rows_from_one(axis_plan(2, method=Limited(max_bytes=limit)), added=("call-angle",), nodes=rotations("angle"),
                             expressions=(Expression(id="angle", value=ParameterRef(parameter="row")),), block=rotation())

    def merged_rows(limit):
        """The two calls have theta = row and 3*row, so one key at row 0, then {1, 3} and {2, 6}."""
        return rows_from_one(axis_plan(3, method=Limited(max_bytes=limit)), added=("call-row", "call-tripled"), start=0,
                             nodes=rotations("row", "tripled"), block=rotation(),
                             expressions=(Expression(id="row", value=ParameterRef(parameter="row")),
                                          Expression(id="three", value=Constant(value=3)),
                                          Expression(id="tripled", value=Binary(op="multiply", left="row", right="three"))))

    for build, total, count in ((counted_rows, 3468, 2), (reversed_rows, 3468, 2), (frontier_rows, 3112, 2),
                                (merged_rows, 5968, 3)):
        if build is not reversed_rows:
            below = build(total - 1)
            with Run(below, progress=False) as run:
                with pytest.raises(ValueError, match=f"preparing every circuit of this Plan needs about {total} bytes"):
                    prepare_static(below, run=run, settings="all")
                assert run.trace.preparations == 0
        fits = build(total)
        with Run(fits, progress=False) as run:
            prepare_static(fits, run=run, settings="all")
            assert run.trace.preparations == count

    # With only the second row left, the Run holds the first one's definition and a new one comes beside it.
    with nwqlib.prepare(frontier_rows(3111), settings="first", progress=False).run as run:
        with pytest.raises(ValueError, match="running the remaining circuits of this Plan needs about 3112 bytes"):
            run.resume()
        assert run.trace.preparations == 1 and len(run.trace.events) == 0

    one, whole = NATIVE_POSITION_BYTES + INSTRUCTION_BYTES, 5 * NATIVE_POSITION_BYTES + INSTRUCTION_BYTES
    between = axis_plan(5, method=Limited(max_bytes=whole - 1))
    with nwqlib.prepare(between, settings="first", progress=False).run as run:
        assert run.trace.preparations == 1
        with pytest.raises(ValueError, match=f"running the remaining circuits of this Plan needs about {whole} bytes"
                                             rf".*max_bytes={whole - 1}"):
            run.resume()
        assert run.trace.preparations == 1 and len(run.trace.events) == 0
    with pytest.raises(ValueError, match=f"preparing every circuit of this Plan needs about {whole} bytes"):
        nwqlib.prepare(between, settings="all", progress=False)
    with pytest.raises(ValueError, match=f"preparing this circuit needs about {one} bytes"):
        nwqlib.prepare(axis_plan(5, method=Limited(max_bytes=one - 1)), settings="first", progress=False)
    exact = axis_plan(5, method=Limited(max_bytes=whole))
    prepared = nwqlib.prepare(exact, settings="first", progress=False)
    with prepared.run as run:
        assert run.wait().value == 5.
        assert run.trace.preparations == len(run.trace.events) == 5


def test_template_rows_are_compared_before_their_charge_and_share_a_circuit_until_their_last_row_goes(tmp_path, monkeypatch):
    """Each row keeps 32768 bytes and each template one circuit of 100000 + 200 bytes, with one definition of 2000.

    Eight rows of two templates need 2*100200 + 8*32768 + 2*256 + 2000 before anything is charged, one
    circuit more than the first check of the whole Plan can know. A row that reuses a compiled template
    builds no circuit, so it needs only its 32768 bytes. The circuit stays until the last of its rows is
    released, also when that row did not compile it, and a restored row reuses a circuit still in memory.

    A template that states its size, here 5000 bytes, is built only after that comparison. Its temporary
    adds three of its own size and two of the template before it (the live containers counted on
    Qiskit 2.6.0 and Aer 0.18.0), so two templates add 3*5000 + 2*5000 at the second. A new template is built
    once, a compiled one never, and each root is gone before the next one is built. When the backend cannot
    bind the template that was built, its rows are prepared on their own with the seeds that preparing them
    one by one draws.
    """
    import dataclasses
    import gc
    import weakref
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter as QiskitParameter
    from qiskit.circuit.library import HamiltonianGate
    from nwqlib._choice_archive import ArchiveFiles
    from nwqlib._prepared_execution import _row_templates, prepare_static, prepare_template_rows, submit_experiment
    from nwqlib.algorithms.protocol import RowTemplate, _DeferredRowTemplate
    from nwqlib.blocks import select_zero_reflection
    from nwqlib.blocks.selection import SelectedBlock
    from nwqlib.ir import BlockCall, Definition, PortMap
    from test_selected_runtime import AxisToy, axis_plan

    roots = []

    class Templated(AxisToy):
        max_bytes: int | None = None
        groups: int = 1
        declared: int | None = None
        unbindable: bool = False

        def row_templates(self, selected, points):
            theta = QiskitParameter("theta")

            def build():
                gc.collect()
                assert all(root() is None for root in roots)
                circuit = QuantumCircuit(1)
                if self.unbindable:
                    circuit.append(HamiltonianGate(np.diag([.5, -.5]), theta), [0])
                else:
                    circuit.rz(theta, 0)
                roots.append(weakref.ref(circuit))
                return circuit

            common = [dict(key=f"group-{group}", block_id=selected.blocks[0].record.content_id, parameters=(theta,),
                           rows=tuple((point.key, (.1 * (index + 1),)) for index, point in enumerate(points)
                                      if index % self.groups == group))
                      for group in range(self.groups) if group < len(points)]
            if self.declared is not None:
                return tuple(_DeferredRowTemplate(**fields, build=build, retained_bytes=self.declared) for fields in common)
            circuit = QuantumCircuit(1)
            circuit.rz(theta, 0)
            return tuple(RowTemplate(**fields, circuit=circuit) for fields in common)

    def rows(count, *, groups=1, limit=None, declared=None, unbindable=False):
        raw = select_zero_reflection("known", 1)
        block = SelectedBlock.bind(raw.record, payload=raw._payload, constructor=raw._constructor,
                                   native_bytes=100_000, definition_bytes=2000)
        chosen = axis_plan(count, method=Templated(max_bytes=limit, groups=groups, declared=declared, unbindable=unbindable))
        program = chosen.construction.program
        definitions = [item.revise(node=item.node.revise(children=("allocate", "call", "measure", "release")))
                       if item.id == "body" else item for item in program.definitions]
        definitions.append(Definition(id="call", node=BlockCall(signature="known", ports=(PortMap(port="system", wire="q"),))))
        return chosen.revise(construction=chosen.construction.revise(
            program=program.revise(definitions=tuple(definitions), signatures=(block.record.signature,)),
            selections=(block.record,)))._bind(blocks=(block,))

    row, circuit, instructions, definition, size = 32768, 100_200, 2 * 256, 2000, 5000
    known = 2 * circuit + 8 * row + instructions + definition
    for declared, total, builds in ((None, known, 0), (size, known + 5 * size, 2)):
        roots.clear()
        below = rows(8, groups=2, limit=total - 1, declared=declared)
        with Run(below, progress=False) as run:
            with pytest.raises(ValueError, match=f"preparing the rows of these templates needs about {total} bytes"):
                prepare_static(below, run=run, settings="all")
            assert run.trace.preparations == 0 and not roots
        fits = rows(8, groups=2, limit=total, declared=declared)
        with Run(fits, progress=False) as run:
            prepare_static(fits, run=run, settings="all")
            assert run.trace.preparations == 8 and run._state["native_held"] == 2 * circuit + 8 * row
            assert len(roots) == builds

    # Below the 100200 bytes of a circuit, a second row of a compiled template still fits, and a third does not.
    limit = circuit + 2 * row
    for declared, builds in ((None, 0), (size, 1)):
        roots.clear()
        tight = rows(8, limit=limit, declared=declared)
        points = tuple(tight._static_points())
        with Run(tight, progress=False) as run:
            prepare_static(tight, run=run, settings="first")
            assert run._state["native_held"] == circuit + row
            prepare_template_rows(tight, run=run, points=points[:2], templates=_row_templates(tight, run, points[:2]))
            assert run.trace.preparations == 2 and run._state["native_held"] == limit and len(roots) == builds
            with pytest.raises(ValueError, match=f"preparing the rows of these templates needs about {limit + row} bytes"):
                prepare_template_rows(tight, run=run, points=points[:3], templates=_row_templates(tight, run, points[:3]))
            assert run.trace.preparations == 2 and len(roots) == builds

    roots.clear()
    timed = rows(4, declared=size, unbindable=True)
    with Run(timed, progress=False) as run:
        run.resume()
        records = [run.prepared_artifact(item.prepared_id) for item in run._state["workflow_items"].values()]
        assert run.result is not None and run.trace.preparations == len(run.trace.submissions) == 4
    assert len(roots) == 1 and all(record.template is None for record in records)
    assert [record.runtime.seed for record in records] == backend_draws(14, 4)

    def never():
        raise AssertionError("built a circuit")

    deferred = _DeferredRowTemplate(key="k", block_id="b", parameters=(), rows=(), build=never, retained_bytes=size)
    assert deferred == deferred and deferred != RowTemplate("k", "b", None, (), ())
    assert repr(deferred) and hash(deferred) == hash(deferred)
    shared = QuantumCircuit(1)
    given = dataclasses.replace(deferred, circuit=shared)
    assert given.circuit is shared and given._retained_bytes is None

    four = rows(4)
    points = tuple(four._static_points())
    with Run(four, directory=tmp_path / "rows", progress=False) as run:
        prepared = prepare_template_rows(four, run=run, points=points, templates=_row_templates(four, run, points))
        first, second, third, fourth = (prepared[point.key] for point in points)
        shared = third._native.circuit
        assert first._native.circuit is shared and run._state["native_held"] == circuit + 4 * row
        for handle in (first, second):
            run.collect(submit_experiment(handle, run=run))
        # The first row compiled the circuit, and the other two rows still run it.
        assert len(run.release_native()["released"]) == 2
        assert run._state["native_held"] == circuit + 2 * row
        with monkeypatch.context() as patch:
            patch.setattr(ArchiveFiles, "read_circuit", lambda *a: pytest.fail("decoded a circuit in memory"))
            first.inspect_circuit()
        assert first._native.circuit is shared and run._state["native_held"] == circuit + 3 * row
        for handle in (third, fourth):
            run.collect(submit_experiment(handle, run=run))
        assert len(run.release_native()["released"]) == 3
        assert run._state["native_held"] == 0
        second.inspect_circuit()
        fourth.inspect_circuit()
        assert second._native.circuit is fourth._native.circuit and second._native.circuit is not shared
        assert run._state["native_held"] == circuit + 2 * row


def spent(run):
    """Preparations, jobs and reserved raw shots of ``run``."""
    return run.trace.preparations, run.trace.jobs, sum(event.shots for event in run.trace.events)


def test_a_directly_measured_row_counts_once_before_the_run_pays_for_the_other_rows(tmp_path):
    """Rows 0 to 3 request row + 1 shots each, 10 in all, and row 3 was measured directly.

    The reopened Run joins that measurement to row 3, whose 4 shots are then reserved, so the other rows request
    the total less row 3's own shots, which differ from every other row's. One shot under the total refuses before
    any new preparation or job. A limit equal to the total completes with one preparation and one job for each
    other row and row 3's direct measurement.
    """
    from nwqlib.execution import ExecutionLimits, prepare_experiment, submit_experiment
    from nwqlib.ir import Binary, Binding, Constant, Expression, ExprRef, ParameterRef
    from test_selected_runtime import AxisToy, axis_plan, revised_batch

    grid, total, row_3 = revised_batch(axis_plan(4, method=AxisToy()), repetitions=ExprRef(expression="reps"),
                                       expressions=(Expression(id="row", value=ParameterRef(parameter="row")),
                                                    Expression(id="one", value=Constant(value=1)),
                                                    Expression(id="reps", value=Binary(op="add", left="row",
                                                                                       right="one")))), 10, 4
    with Run(grid, directory=tmp_path / "grid", progress=False,
             limits=ExecutionLimits(max_total_shots=total - 1)) as run:
        direct = submit_experiment(prepare_experiment(
            grid.resolve("series", bindings=(Binding(parameter="row", value=3),)), run=run), run=run)
    with nwqlib.load_run(tmp_path / "grid", method=AxisToy, progress=False) as run:
        with pytest.raises(ValueError, match=rf"max_total_shots={total - 1} cannot admit the requested raw shots "
                                             rf"\({row_3} counted, {total - row_3} requested"):
            run.wait(timeout=1, poll_interval=0)
        assert spent(run) == (1, 1, row_3)
        run.extend_limits(max_total_shots=total)
        # AxisToy's value is the number of collected observations, one for each row.
        assert run.wait(timeout=1, poll_interval=0).value == 4 and spent(run) == (4, 4, total)
        assert direct.attempt in {chunk.attempt for chunk in run.observations.chunks}


@pytest.mark.parametrize("direct", (False, True), ids=("prepare-first", "measure-first"))
def test_preparing_all_settings_reuses_the_setting_already_prepared_or_measured(direct):
    """A measurement of Z + X on |0> takes two settings of 64 shots each, including the first."""
    from nwqlib.algorithms import ExpectationMethod
    from nwqlib.execution import ExecutionLimits, prepare_experiment, submit_experiment
    from nwqlib.operators import ingest_pauli

    plan = nwqlib.plan(nwqlib.Expectation(state=[1., 0.], observable=ingest_pauli(
        [("Z", 1.), ("X", 1.)], num_qubits=1)), method=ExpectationMethod(), shots=64, seed=7)
    with Run(plan, limits=ExecutionLimits(max_total_circuits=2, max_total_shots=128), progress=False) as run:
        if direct:
            point = plan.resolve(plan.experiments[0].name)
            first = submit_experiment(prepare_experiment(point, run=run), run=run)
        else:
            plan.method.prepare(plan, run=run)
        original, = run.prepared_artifacts
        plan.method.prepare(plan, run=run, settings="all")
        assert spent(run) == (2, int(direct), 64 if direct else 0)
        result = run.wait()
        assert spent(run) == (2, 2, 128)
        assert run.trace.events[0].prepared_id == original.content_id
        if direct:
            assert first.content_id in result.contribution_ids


def test_direct_measurements_of_a_prepared_setting_need_one_choice_and_no_further_purchase(tmp_path):
    """The Run prepares X's one setting, and two direct measurements of it follow, the first collected.

    The Run never submitted its own preparation, so a direct measurement can be the setting's measurement, and
    the Run does not choose between two, even when only one was collected: resume names both and adds nothing.
    Choosing the second with primary=True gives a Result from its 64 shots, with the three preparations and two
    jobs already counted, before and after reopening, and the first stays readable.
    """
    from nwqlib.algorithms import ExpectationMethod
    from nwqlib.execution import ExecutionLimits, prepare_experiment, submit_experiment
    from nwqlib.operators import ingest_pauli

    plan = nwqlib.plan(nwqlib.Expectation(state=[1., 0.], observable=ingest_pauli(
        [("X", 1.)], num_qubits=1)), method=ExpectationMethod(), shots=64, seed=7)
    point = plan.resolve(plan.experiments[0].name)
    with nwqlib.prepare(plan, directory=tmp_path / "choice", progress=False,
                        limits=ExecutionLimits(max_total_circuits=3, max_total_shots=128)).run as run:
        first = submit_experiment(prepare_experiment(point, run=run), run=run, collect=True)
        second = submit_experiment(prepare_experiment(point, run=run), run=run)
        with pytest.raises(RuntimeError, match="primary=True") as caught:
            run.resume()
        assert all(chunk.attempt in str(caught.value) for chunk in (first, second))
        assert spent(run) == (3, 2, 128)
        assert run.collect(second, primary=True)
        result = run.wait()
        assert result.data.observations.chunks == (second,) and spent(run) == (3, 2, 128)
    with nwqlib.load_run(tmp_path / "choice", progress=False) as run:
        assert run.wait().content_id == result.content_id
        assert run.completed_observation(first.attempt) == first and spent(run) == (3, 2, 128)


@pytest.mark.parametrize("direct", ("submission", "preparation"))
def test_direct_work_on_an_admitted_run_is_counted_before_its_next_paid_setting(tmp_path, direct):
    """Three 8-shot settings fit the limit that the Run admitted until direct work on the open Run adds to it.

    The Run measures group_0 and stops. Submitting a circuit of group_0 that was prepared directly before the Run
    started reserves 8 more shots, so under max_total_shots=24 the two other settings, which need 16 beyond the 16
    reserved, are refused before they are prepared. Preparing group_0 directly once more is a second preparation of
    it, so under max_total_circuits=3 the two other settings, which need two more, are refused the same way. With
    the limit raised by what the direct work used, the Run measures each of them once and gives the Bell-state
    value <ZZ> + <XX>/2 + <YY>/4 = 1 + 1/2 - 1/4, even when the additional measurement is collected.
    """
    from nwqlib import Expectation
    from nwqlib.algorithms import ExpectationMethod
    from nwqlib.execution import ExecutionLimits, prepare_experiment, submit_experiment
    from nwqlib.operators import ingest_pauli

    bell = nwqlib.plan(Expectation(state=[1., 0., 0., 1.], observable=ingest_pauli(
        [("ZZ", 1.), ("XX", .5), ("YY", .25)], num_qubits=2)), method=ExpectationMethod(), shots=8, seed=7)
    first = bell.resolve(bell.experiments[0].name)
    limit, start, used, refusal, final = {
        "submission": ("max_total_shots", 24, 8, r"raw shots \(16 counted, 16 requested", (4, 4, 32)),
        "preparation": ("max_total_circuits", 3, 1, r"circuit preparations \(2 counted, 2 requested", (4, 3, 24)),
    }[direct]
    stops = []

    def stop_after_the_first_collection(stage, done, total):
        if stage == "collect" and not stops:
            stops.append(stage)
            raise KeyboardInterrupt

    with Run(bell, directory=tmp_path / "run", progress=stop_after_the_first_collection,
             limits=ExecutionLimits(**{limit: start})) as run:
        early = prepare_experiment(first, run=run) if direct == "submission" else None
        with pytest.raises(KeyboardInterrupt):
            run.resume()
        extra = prepare_experiment(first, run=run) if early is None else submit_experiment(early, run=run, collect=True)
        before = spent(run)
        with pytest.raises(ValueError, match=rf"{limit}={start} cannot admit the requested {refusal}"):
            run.wait(timeout=1, poll_interval=0)
        assert spent(run) == before
        run.extend_limits(**{limit: start + used})
        assert run.wait(timeout=1, poll_interval=0).value == 1.25 and spent(run) == final
        if early is not None:
            assert extra.attempt not in {chunk.attempt for chunk in run.observations.chunks}
            assert extra.content_id not in run.result.contribution_ids
            assert run.completed_observation(extra.attempt).returned_shots == 8


def test_a_lost_direct_measurement_of_the_last_setting_stops_the_run_before_new_work(tmp_path):
    """The last of three 8-shot settings is measured directly on Aer, and its submission is interrupted before it runs.

    The reopened Run joins that attempt to its setting, and Aer cannot return an
    in-process result after its process stopped, so the Plan cannot finish.
    Resume raises RunFailed for that attempt before it prepares or submits the
    two settings before it.
    """
    from nwqlib import Expectation
    from nwqlib.algorithms import ExpectationMethod
    from nwqlib.execution import RunFailed, prepare_experiment, submit_experiment
    from nwqlib.operators import ingest_pauli

    bell = nwqlib.plan(Expectation(state=[1., 0., 0., 1.], observable=ingest_pauli(
        [("ZZ", 1.), ("XX", .5), ("YY", .25)], num_qubits=2)), method=ExpectationMethod(), shots=8, seed=7)

    def interrupt_submission(stage, done, total):
        if stage == "submit":
            raise KeyboardInterrupt

    with Run(bell, directory=tmp_path / "run", progress=interrupt_submission) as run:
        handle = prepare_experiment(bell.resolve(bell.experiments[2].name), run=run)
        with pytest.raises(KeyboardInterrupt):
            submit_experiment(handle, run=run)
    with nwqlib.load_run(tmp_path / "run", progress=False) as run:
        with pytest.raises(RunFailed) as failed:
            run.resume()
        assert (failed.value.stage, failed.value.status) == ("recovery", "uncertain")
        assert spent(run) == (1, 1, 8)


def test_a_run_submits_only_the_circuits_it_prepared_or_restored(tmp_path):
    """Static Lanczos on Z + 0.1 X from (1, 1), dimension 2, 100 shots and seed 7 measures three settings.

    A circuit of the first setting prepared in one Run is refused by a copy of the preparing Run saved and
    reopened, whose preparation records and run ID are equal, so neither the run ID nor an equal record lets
    another Run of the same Plan borrow it. Nothing is counted there. Each Run then measures the three settings
    with its own preparations, three attempts of 100 shots on three seeds.
    """
    from nwqlib import Eigenproblem
    from nwqlib.algorithms import Lanczos
    from nwqlib.execution import prepare_experiment, submit_experiment
    from nwqlib.operators import ingest_pauli

    lanczos = nwqlib.plan(Eigenproblem(A=ingest_pauli((("Z", 1.0), ("X", .1)), num_qubits=1)),
                          method=Lanczos(initial_state=[1., 1.], krylov_dimension=2), shots=100, seed=7)
    with Run(lanczos, progress=False) as owner:
        borrowed = prepare_experiment(lanczos.resolve(lanczos.experiments[0].name), run=owner)
        receiving = nwqlib.load_run(owner.save(tmp_path / "copy"), progress=False)
        assert receiving.run_id == owner.run_id and borrowed.record in receiving.prepared_artifacts
        with receiving as run:
            counted = (run.trace.preparations, run.trace.events)
            with pytest.raises(ValueError, match="belongs to another Run"):
                submit_experiment(borrowed, run=run)
            assert (run.trace.preparations, run.trace.events) == counted
            run.wait()
            seeds = [run.prepared_artifact(event.prepared_id).counts_sampling.seed for event in run.trace.events]
            assert [event.shots for event in run.trace.events] == [100, 100, 100] and len(set(seeds)) == 3
        assert (owner.trace.preparations, owner.trace.events) == (1, ())
        first = submit_experiment(borrowed, run=owner)
        owner.wait()
        assert [event.attempt for event in owner.trace.events][0] == first.attempt
        assert (owner.trace.preparations, len(owner.trace.events)) == (3, 3)


def classical_z():
    """<0|Z|0> = 1, computed by one classical routine of a one-setting Plan."""
    from nwqlib import Expectation
    from nwqlib.algorithms import ExpectationMethod

    return nwqlib.plan(Expectation(state=[1., 0.], observable=[[1., 0.], [0., -1.]]), method=ExpectationMethod(),
                       execution="classical", seed=7)


def test_a_classical_routine_run_directly_is_the_measurement_of_its_setting(tmp_path):
    """A direct invocation of the Run's own classical routine measures its setting, as a direct circuit would.

    ExpectationMethod analyzes the one classical measurement of its setting, so the reopened Run reaches
    <0|Z|0> = 1 with that single invocation, whose data the call did not collect.
    """
    from nwqlib.execution import prepare_experiment, submit_experiment

    chosen = classical_z()
    with Run(chosen, directory=tmp_path / "run", progress=False) as run:
        handle = prepare_experiment(chosen.resolve(chosen.experiments[0].name), run=run)
        direct = submit_experiment(handle, run=run)
    with nwqlib.load_run(tmp_path / "run", progress=False) as run:
        assert run.wait(timeout=0).value == 1.0
        assert [event.attempt for event in run.trace.events] == [direct.attempt]
        assert [chunk.attempt for chunk in run.observations.chunks] == [direct.attempt]


def test_a_classical_routine_prepared_in_another_run_is_refused_before_it_runs(tmp_path):
    """A classical routine is prepared for its own Run, so another Run refuses it before it runs or records anything.

    The receiving Run then measures the setting with its own preparation and reopens with that one measurement, and
    the preparing Run still runs its routine. Both give <0|Z|0> = 1.
    """
    from nwqlib.execution import prepare_experiment, submit_experiment

    chosen = classical_z()
    point = chosen.resolve(chosen.experiments[0].name)
    with Run(chosen, progress=False) as source:
        borrowed = prepare_experiment(point, run=source)
        with Run(chosen, directory=tmp_path / "run", progress=False) as run:
            with pytest.raises(ValueError, match="another Run"):
                submit_experiment(borrowed, run=run)
            assert run.trace.events == () and run.prepared_artifacts == ()
            assert run.wait(timeout=0).value == 1.0
        submit_experiment(borrowed, run=source)
        assert source.wait(timeout=0).value == 1.0 and len(source.trace.events) == 1
    with nwqlib.load_run(tmp_path / "run", progress=False) as run:
        assert run.result.value == 1.0 and len(run.trace.events) == 1
