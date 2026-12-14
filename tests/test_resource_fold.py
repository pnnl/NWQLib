"""Independent tiny event, basis, symbolic and per-location resource witnesses."""

from collections import Counter

import pytest

from nwqlib.blocks import (
    BlockSemantics, SelectedConstruction, SelectedDefinition, lower_qiskit,
    select_preparation, select_zero_reflection, transform_block,
)
from nwqlib.blocks.selection import select_pauli_group_basis
from nwqlib.core import Basis, Float64, InputRef, Source
from nwqlib.evidence import Evidence
from nwqlib.ir import (
    AdaptiveLoop, Allocate, Argument, Binding, BlockCall, BlockSignature, Branch,
    ClassicalStage, ClassicalValue, Definition, ExprRef, Expression, MeasurementBatch,
    MetadataRef, Parallel, Parameter, ParameterRef, PortMap, Program, QuantumPort,
    Register, Release, Repeat, Sequence, Setting,
)
from nwqlib.resources import ResourceContext, ResourceLaw, WorkloadEstimate, Workspace, estimate

SOURCE = Source(name="hand inventory", version="1", domain="declared test recipe", reference="three serial T gates; no native binding")
EVIDENCE = Evidence(kind="user_assertion", source=SOURCE)


def preparation(choice="native"):
    """Actual selected X or HZH extension, with an independent hand inventory."""
    from nwqlib.problems import ingest_occupation
    block=select_preparation("prep",ingest_occupation("1",num_qubits=1),choice=choice)
    program=Program(root="root",registers=(Register(name="system",width=1),),signatures=(block.record.signature,),
        definitions=(Definition(id="allocate",node=Allocate(wire="system")),
            Definition(id="call",node=BlockCall(signature="prep",ports=(PortMap(port="system",wire="system"),))),
            Definition(id="root",node=Sequence(children=("allocate","call")))))
    return SelectedConstruction(program=program,selections=(block.record,)),(block,)


def pauli_encoding(select):
    """PREP-SELECT-unPREP around the one-qubit, three-term SELECT named "select".

    Two index qubits address the three terms plus padding.
    """
    from nwqlib.blocks import PauliEncoding, select_pauli_preparation
    prep=select_pauli_preparation("prep",select)
    blocks=(prep,select,transform_block("unprep",prep,adjoint=True))
    program=Program(root="root",registers=(Register(name="index",width=2),Register(name="system",width=1)),
        signatures=tuple(block.record.signature for block in blocks),
        definitions=(Definition(id="index",node=Allocate(wire="index")),
            Definition(id="system",node=Allocate(wire="system")),
            Definition(id="prep",node=BlockCall(signature="prep",ports=(PortMap(port="system",wire="index"),))),
            Definition(id="select",node=BlockCall(signature="select",
                ports=(PortMap(port="index",wire="index"),PortMap(port="system",wire="system")))),
            Definition(id="unprep",node=BlockCall(signature="unprep",ports=(PortMap(port="system",wire="index"),))),
            Definition(id="encoding",node=Sequence(children=("prep","select","unprep"))),
            Definition(id="root",node=Sequence(children=("index","system","encoding")))))
    return SelectedConstruction(program=program,selections=tuple(block.record for block in blocks),
        encodings=(PauliEncoding(root="encoding",select="select",prepare="prep",unprepare="unprep"),))


def scalar(result, metric, location=None):
    fact = result.quantity(metric, location=location).fact
    assert fact.availability == "concrete", fact
    return fact.value.numerator / fact.value.denominator if fact.value.denominator != 1 else fact.value.numerator


def selected(name="ft", *, width=1, laws=None, bindings=(), workspace=(), parameters=()):
    signature = BlockSignature(name=name, target=SOURCE,
        quantum=(QuantumPort(name="q", width=width),), parameters=parameters)
    if laws is None:
        laws = tuple(ResourceLaw(metric=metric, basis="clifford_t", value=value,
                    interpretation="exact", evidence=EVIDENCE)
                     for metric, value in {"t": 3, "logical_depth": 3, "t_depth": 3, "operations": 3,
                                           "toffoli": 0, "ccz": 0, "arbitrary_rotations": 0}.items())
    return SelectedDefinition(signature=signature,
        semantics=BlockSemantics(kind="unknown", input=None,
            basis=Basis(identity="computational", dimension=1 << width, ordering="q0 rightmost"),
            relation="declared unitary recipe", input_projector="identity", output_projector="identity",
            success="no postselection", workspace=0, restoration="none", epsilon=None,
            approximation_metric="operator norm", approximation_evidence="unknown",
            inverse_legal=False, control_legal=False, phase="declared"),
        implementation=SOURCE, choice="declared only", decomposition=None, cost_law=None,
        cost_parameters=bindings, cost_context="exact selected declaration, conditional on its source",
        construction_work=None, blocker="law-only declaration has no native lowering",
        resource_laws=laws, workspace=workspace)


def calls(record, *, parallel=False, same_wire=False, repeat=1):
    regs = (Register(name="a", width=record.signature.quantum[0].width), Register(name="b", width=record.signature.quantum[0].width))
    definitions = (
        Definition(id="aa", node=Allocate(wire="a")), Definition(id="ab", node=Allocate(wire="b")),
        Definition(id="a", node=BlockCall(signature=record.signature.name, ports=(PortMap(port="q", wire="a"),))),
        Definition(id="b", node=BlockCall(signature=record.signature.name, ports=(PortMap(port="q", wire="a" if same_wire else "b"),))),
        Definition(id="body", node=(Parallel if parallel else Sequence)(children=("a", "b"))),
        Definition(id="repeat", node=Repeat(body="body", count=repeat)),
        Definition(id="root", node=Sequence(children=("aa", "ab", "repeat"))),
    )
    return SelectedConstruction(program=Program(root="root", definitions=definitions,
                                registers=regs, signatures=(record.signature,)), selections=(record,))


def single_call(block, *, repetitions=None):
    """One call of ``block``, each port on its own register, inside a one-setting counts batch when ``repetitions`` is given."""
    ports = block.record.signature.quantum
    body = (tuple(f"allocate_{port.name}" for port in ports) + ("call",)
            + (() if repetitions is None else tuple(f"release_{port.name}" for port in ports)))
    definitions = tuple(Definition(id=f"allocate_{port.name}", node=Allocate(wire=port.name)) for port in ports) + (
        Definition(id="call", node=BlockCall(signature=block.record.signature.name,
                                             ports=tuple(PortMap(port=port.name, wire=port.name) for port in ports))),
        Definition(id="body", node=Sequence(children=body)),
    )
    if repetitions is None:
        root = "body"
    else:
        metadata = MetadataRef(format=SOURCE, data=InputRef(identity="test:setting", representation="test", source=SOURCE))
        root = "batch"
        definitions += tuple(Definition(id=f"release_{port.name}", node=Release(wire=port.name)) for port in ports) + (
            Definition(id="batch", node=MeasurementBatch(body="body", repetitions=repetitions, observation_kind="counts",
                                                         settings=(Setting(label="one", metadata=metadata),))),)
    return SelectedConstruction(program=Program(root=root, definitions=definitions,
        registers=tuple(Register(name=port.name, width=port.width) for port in ports),
        signatures=(block.record.signature,)), selections=(block.record,))


def branch_call(block, *, repetitions=None):
    """``single_call`` whose one call becomes one or two calls of ``block``, chosen by a classical bit in the same execution."""
    construction = single_call(block, repetitions=repetitions)
    program = construction.program
    body = next(item.node for item in program.definitions if item.id == "body")
    children = tuple(child for name in body.children for child in (("coin", "choose") if name == "call" else (name,)))
    definitions = tuple(item for item in program.definitions if item.id != "body") + (
        Definition(id="coin", node=ClassicalStage(implementation=SOURCE, outputs=("coin",))),
        Definition(id="twice", node=Sequence(children=("call", "call"))),
        Definition(id="choose", node=Branch(condition="coin", when_true="call", when_false="twice")),
        Definition(id="body", node=Sequence(children=children)),
    )
    return construction.revise(program=program.revise(definitions=definitions,
                                                      classical=(ClassicalValue(name="coin", dtype="bool"),)))


def controlled_phase(name, amplitude):
    """The controlled direct PREP of ``amplitude * |0>``, whose global phase becomes a phase on the control."""
    import numpy as np
    from nwqlib.problems import ingest_vector
    return transform_block(f"controlled_{name}", select_preparation(name, ingest_vector(
        np.array([amplitude, 0]), max_bytes=1024)), control=True)


# The Ross-Selinger leading term at eps = 1e-10: ceil(3 log2(1e10)) = ceil(99.66) = 100 T per rotation.
SYNTHESIS = dict(basis="clifford_t", precision=Float64(value=1e-10))


def test_typical_rotation_synthesis_gives_t_only_for_single_qubit_phases():
    """The selected leading-term synthesis gives each controlled arbitrary phase 100 T at eps = 1e-10, as an estimate.

    It needs both the precision and TYPICAL_ROTATION_SYNTHESIS, keeps 0 and 1 T for exact Clifford and T
    phases, and leaves T unknown when the block also has a controlled H, a Toffoli or a CCZ.
    """
    import numpy as np
    from nwqlib.blocks.selection import select_pauli_parity
    from nwqlib.problems import ingest_vector
    from nwqlib.resources import TYPICAL_ROTATION_SYNTHESIS
    from nwqlib.resources.fold import typical_rotation_t

    assert [typical_rotation_t(eps) for eps in (1e-10, 1e-3, 0.5, 1.0, 2.0)] == [100, 30, 3, 0, 0]
    rule = ResourceContext(**SYNTHESIS, synthesis=TYPICAL_ROTATION_SYNTHESIS)
    near = single_call(controlled_phase("near", complex(-2**-52, 1)))
    for context in (ResourceContext(basis="clifford_t"), rule.revise(precision=None), rule.revise(synthesis=None),
                    rule.revise(synthesis=SOURCE)):
        assert estimate(near, context=context).quantity("t").fact.availability == "unknown"
    result = estimate(near, context=rule)
    assert (scalar(result, "t"), result.quantity("t").interpretation, scalar(result, "arbitrary_rotations")) == (
        100, "estimate", 1)
    assert all(result.quantity(metric).fact.availability == "unknown"
               for metric in ("t_depth", "operations", "clifford", "logical_depth"))
    for amplitude, count in ((1j, 0), (1 + 1j, 1)):
        named = estimate(single_call(controlled_phase(f"named_{count}", amplitude)), context=rule)
        assert (scalar(named, "t"), named.quantity("t").interpretation) == (count, "exact")
    phased_h = transform_block("controlled_h", select_preparation("h", ingest_vector(
        np.exp(0.3j) * np.array([1, 1]) / np.sqrt(2), max_bytes=1024)), control=True)
    toffoli = transform_block("controlled_zz", select_pauli_parity(
        "zz", "ZZ", basis=Basis(identity="computational", dimension=4, ordering="q0 rightmost")), control=True)
    ccz = transform_block("controlled_reflection", select_zero_reflection("reflection", 2), control=True)
    for block in (phased_h, toffoli, ccz):
        assert estimate(single_call(block), context=rule).quantity("t").fact.availability == "unknown"
    assert scalar(estimate(single_call(phased_h), context=rule), "arbitrary_rotations") == 1


def test_same_choice_small_lowered_inventory_and_trillion_repeat():
    for choice, recipe in (("native", ("x",)), ("hzh", ("h", "z", "h"))):
        construction, native = preparation(choice)
        p = construction.program
        definitions = tuple(d for d in p.definitions if d.id != "root") + (
            Definition(id="repeat", node=Repeat(body="call", count=2)),
            Definition(id="root", node=Sequence(children=("allocate", "repeat"))),
        )
        construction = construction.revise(program=p.revise(definitions=definitions))
        result = estimate(construction)
        # Independent event enumeration: two invocations of the specified recipe.
        events = Counter(gate for _ in range(2) for gate in recipe)
        circuit = lower_qiskit(construction, blocks=native).circuit.decompose()
        assert dict(circuit.count_ops()) == events
        assert scalar(result, "operations") == sum(events.values())
        assert scalar(result, "logical_depth") == sum(events.values())
        huge_p = construction.program.revise(definitions=tuple(
            d.revise(node=Repeat(body="call", count=10**12)) if d.id == "repeat" else d for d in definitions))
        huge = estimate(construction.revise(program=huge_p))
        assert scalar(huge, "operations") == len(recipe) * 10**12
        assert huge.evaluated_contexts == result.evaluated_contexts
        assert huge.work_units == result.work_units
        assert len(huge.model_dump_json()) < len(result.model_dump_json()) + 1000
        assert WorkloadEstimate.model_validate_json(huge.model_dump_json()) == huge
    # A complete summary must preserve the same conformance check as a partial
    # summary. The one-X inventory is derived by hand; completeness uses the
    # actual metric owner only to exercise this admission boundary.
    from nwqlib.resources.records import GATES
    construction, _ = preparation()
    record = construction.selections[0]
    inventory = dict.fromkeys(GATES, 0)
    inventory.update(operations=1, single_qubit=1, clifford=1, logical_depth=1)
    laws = tuple(ResourceLaw(metric=metric, basis="selected_logical", value=value,
        interpretation="exact", evidence=EVIDENCE, bindings=record.cost_parameters)
        for metric, value in inventory.items())
    full = construction.revise(selections=(record.revise(resource_laws=laws),))
    assert scalar(estimate(full), "operations") == 1
    wrong = tuple(law.revise(value=2) if law.metric == "operations" else law for law in laws)
    with pytest.raises(ValueError, match="conflicts with exact primitive"):
        estimate(construction.revise(selections=(record.revise(resource_laws=wrong),)))
    historical = ResourceLaw(metric="operations", basis="selected_logical", value=2,
        interpretation="upper_bound", evidence=Evidence(kind="observed", source=SOURCE), bindings=record.cost_parameters)
    literal = estimate(construction.revise(selections=(record.revise(resource_laws=(historical,)),))).quantity("operations")
    assert literal.fact.value.numerator == 1 and literal.interpretation == "exact"
    assert historical.evidence.content_id in literal.sources
    assert historical.evidence.content_id not in literal.derivation_sources
    assert literal.fact.evidence.kind == "proved_relation"


def test_lowering_keeps_an_unknown_construction_work_unknown_and_skipped_calls_free():
    """A legal selected definition with unknown construction work is built, and the circuit's work is then unknown.

    The same X preparation is selected twice, once with its size rule and once with unknown work. A call of the
    unknown one, before or after the known call, leaves the whole construction work unknown rather than the
    known part. Inside a Repeat of count zero the unknown call is never visited or built, so the circuit keeps
    the known integer of the known call alone.
    """
    from nwqlib.blocks import SelectedBlock
    construction, (block,) = preparation()
    known_only = lower_qiskit(construction, blocks=(block,)).construction_work
    assert type(known_only) is int and known_only > 0
    record = block.record.revise(signature=block.record.signature.revise(name="lazy"), construction_work=None)
    lazy = SelectedBlock.bind(record, payload=block._payload, constructor=block._constructor)

    def lowered(children, count=1):
        program = construction.program
        definitions = tuple(item for item in program.definitions if item.id != "root") + (
            Definition(id="lazy_call", node=BlockCall(signature="lazy", ports=(PortMap(port="system", wire="system"),))),
            Definition(id="repeat", node=Repeat(body="lazy_call", count=count)),
            Definition(id="root", node=Sequence(children=("allocate", *children))))
        selected = construction.revise(program=program.revise(definitions=definitions,
                                                              signatures=(block.record.signature, record.signature)),
                                       selections=(block.record, record))
        return lower_qiskit(selected, blocks=(block, lazy)).construction_work
    assert lowered(("call", "repeat")) is None and lowered(("repeat", "call")) is None
    assert lowered(("call", "repeat"), count=0) == known_only


def test_ft_serial_parallel_basis_precision_and_dependency():
    import json

    record = selected()
    context = ResourceContext(basis="clifford_t")
    serial = estimate(calls(record), context=context)
    parallel = estimate(calls(record, parallel=True), context=context)
    assert scalar(serial, "t") == scalar(parallel, "t") == 6
    assert scalar(serial, "logical_depth") == scalar(serial, "t_depth") == 6
    assert scalar(parallel, "logical_depth") == scalar(parallel, "t_depth") == 3
    assert parallel.quantity("t").fact.evidence.kind == "user_assertion"
    assert all(source.status == "declared" for source in parallel.sources)
    with pytest.raises(ValueError, match="share a wire"):
        calls(record, parallel=True, same_wire=True)
    with pytest.raises(ValueError, match="no exact persisted native binding|law-only"):
        lower_qiskit(calls(record), blocks=())
    missing = estimate(calls(record), context=context.revise(precision=Float64(value=1e-3)))
    assert missing.quantity("t").fact.availability == "unknown"
    # Portable resource data preserves missing inventory versus the declared
    # exact zero Toffoli count without resource replay.
    available = {item["metric"]: item for item in json.loads(serial.model_dump_json())["quantities"]}
    unavailable = {item["metric"]: item for item in json.loads(missing.model_dump_json())["quantities"]}
    assert available["toffoli"]["fact"]["value"]["numerator"] == 0
    assert available["toffoli"]["interpretation"] == "exact"
    assert unavailable["t"]["fact"]["availability"] == "unknown"
    assert unavailable["t"]["fact"]["value"] is None
    assert unavailable["t"]["interpretation"] == "unavailable"
    # Alternative bases for one Toffoli declaration: seven T or one Toffoli.
    laws = tuple(ResourceLaw(metric=m, basis=b, value=v, interpretation="exact", evidence=EVIDENCE)
                 for b, m, v in (("toffoli", "toffoli", 1), ("toffoli", "t", 0),
                                 ("clifford_t", "toffoli", 0), ("clifford_t", "t", 7)))
    construction = calls(selected(width=3, laws=laws))
    primitive = estimate(construction, context=ResourceContext(basis="toffoli"))
    decomposed = estimate(construction, context=context)
    assert (scalar(primitive, "toffoli"), scalar(primitive, "t")) == (2, 0)
    assert (scalar(decomposed, "toffoli"), scalar(decomposed, "t")) == (0, 14)


def test_symbolic_shared_dag_is_bounded_and_bindings_do_not_reuse_laws():
    c, _ = preparation("hzh")
    definitions = list(c.program.definitions[:-1])
    child = "call"
    # A diamond with 2**18 logical leaves; only 18 kept compositions.
    for index in range(18):
        name = f"d{index}"
        definitions.append(Definition(id=name, node=Sequence(children=(child, child))))
        child = name
    definitions += [Definition(id="repeat", node=Repeat(body=child, count=ExprRef(expression="n"))),
                    Definition(id="root", node=Sequence(children=("allocate", "repeat")))]
    p = c.program.revise(definitions=tuple(definitions), parameters=(Parameter(name="n", domain="integer", lower=0),),
        expressions=(Expression(id="n", value=ParameterRef(parameter="n")),))
    symbolic = estimate(c.revise(program=p))
    assert symbolic.quantity("operations").fact.availability == "symbolic"
    assert len(symbolic.expressions) < 10
    assert symbolic.evaluated_contexts < 30
    assert scalar(estimate(c.revise(program=p.bind(n=2))), "operations") == 3 * 2**19
    # The same selected signature at different actual arguments must use different laws.
    param = Parameter(name="k", domain="integer", lower=0, upper=5)
    laws = tuple(ResourceLaw(metric="t", basis="clifford_t", value=n, interpretation="exact", evidence=EVIDENCE,
                            bindings=(Binding(parameter="k", value=n),)) for n in (2, 5))
    record = selected(laws=laws, parameters=(param,))
    program = calls(selected()).program
    from nwqlib.ir import Constant
    expressions = tuple(Expression(id=f"n{n}", value=Constant(value=n)) for n in (2, 5))
    definitions = tuple(d.revise(node=d.node.revise(arguments=(Argument(parameter="k", value=ExprRef(expression="n2" if d.id == "a" else "n5")),)))
                        if d.id in {"a", "b"} else d for d in program.definitions)
    program = program.revise(signatures=(record.signature,), expressions=expressions, definitions=definitions)
    result = estimate(SelectedConstruction(program=program, selections=(record,)), context=ResourceContext(basis="clifford_t"))
    assert scalar(result, "t") == 7
    # A fixed declaration missing k must stay inapplicable. Only explicit
    # whole-domain coverage can price both values with the conservative cap5.
    fixed = ResourceLaw(metric="t", basis="clifford_t", value=5, interpretation="upper_bound", evidence=EVIDENCE)
    unmatched = SelectedConstruction(program=program, selections=(record.revise(resource_laws=(fixed,)),))
    assert estimate(unmatched, context=ResourceContext(basis="clifford_t")).quantity("t").fact.availability == "unknown"
    covered = fixed.revise(unbound_parameters=("k",))
    bounded = unmatched.revise(selections=(record.revise(resource_laws=(covered,)),))
    upper = estimate(bounded, context=ResourceContext(basis="clifford_t"))
    assert scalar(upper, "t") == 10  # Two calls, each bounded by5 over0<=k<=5.
    assert upper.quantity("t").interpretation == "upper_bound"
    with pytest.raises(ValueError, match="ambiguous"):
        estimate(bounded.revise(selections=(record.revise(resource_laws=(*laws, covered)),)),
                 context=ResourceContext(basis="clifford_t"))
    with pytest.raises(ValueError, match="formal parameters"):
        record.revise(resource_laws=(covered.revise(unbound_parameters=("absent",)),))
    with pytest.raises(ValueError, match="distinct"):
        laws[0].revise(unbound_parameters=("k",))


def test_metadata_only_law_and_current_mask_storage():
    source = SOURCE.revise(name="60-qubit million-mask declaration")
    law = ResourceLaw(metric="operations", basis="selected_logical", value=10**6,
        interpretation="upper_bound", evidence=Evidence(kind="external_specification", source=source),
        bindings=(Binding(parameter="q", value=60), Binding(parameter="M", value=10**6)),
        assumptions=("one declared operation slot per term; metadata assertion only",))
    record = selected(width=60, laws=(law,), bindings=law.bindings)
    record = record.revise(semantics=record.semantics.revise(input=InputRef(
        identity="external:million-pauli-masks", representation="uint64[x,z]+complex128", source=source)))
    # q=60 fits one word: two 8-byte masks plus a 16-byte coefficient.
    raw = 10**6 * (2 * 8 + 16)
    context = ResourceContext(resident=(Workspace(location="host", purpose="input", bytes=raw, source=source),))
    result = estimate(calls(record, repeat=10**12), context=context)
    assert scalar(result, "operations") == 2 * 10**18
    assert scalar(result, "input_bytes", "host") == 32_000_000
    assert scalar(result, "known_memory", "host") == 32_000_000
    assert result.quantity("t").fact.availability == "unknown"
    assert len(result.model_dump_json()) < 100_000


def test_per_location_reuse_and_simultaneous_workspace():
    gib = 2**30
    workspace = (Workspace(location="gpu0", purpose="workspace", bytes=5*gib, source=SOURCE),)
    record = selected(workspace=workspace)
    context = ResourceContext(basis="clifford_t")
    serial = estimate(calls(record), context=context)
    concurrent = estimate(calls(record, parallel=True), context=context)
    assert scalar(serial, "memory", "gpu0") == 5*gib
    assert scalar(concurrent, "memory", "gpu0") == 10*gib
    c, _ = preparation()
    # Independently listed live widths: gpu0 2 -> 0 -> 3 -> 0 -> 2; gpu1 remains 7.
    regs = (Register(name="a", width=2, location="gpu0", role="clean_ancilla"),
            Register(name="b", width=3, location="gpu0", role="dirty_ancilla"),
            Register(name="c", width=7, location="gpu1"))
    nodes = [Allocate(wire="c"), Allocate(wire="a"), Release(wire="a"), Allocate(wire="b"),
             Release(wire="b"), Allocate(wire="a")]
    definitions = tuple(Definition(id=str(i), node=node) for i, node in enumerate(nodes)) + (
        Definition(id="root", node=Sequence(children=tuple(str(i) for i in range(len(nodes))))),)
    p = Program(root="root", definitions=definitions, registers=regs)
    peak = estimate(SelectedConstruction(program=p, selections=()))
    assert scalar(peak, "logical_width", "gpu0") == 3
    assert scalar(peak, "logical_width", "gpu1") == 7
    assert scalar(peak, "clean_ancilla", "gpu0") == 2
    assert scalar(peak, "dirty_ancilla", "gpu0") == 3
    missing = estimate(calls(selected()))
    assert missing.quantity("memory", location="logical_device").fact.availability == "unknown"
    # Exclusive 3/7-byte paths with two always-resident bytes: the variable peak
    # is upper 9, while the input-only resident subtotal remains exact 2.
    small = selected("small", workspace=(Workspace(location="gpu0", purpose="workspace", bytes=3, source=SOURCE),))
    large = selected("large", workspace=(Workspace(location="gpu0", purpose="workspace", bytes=7, source=SOURCE),))
    p = calls(large).program
    definitions = tuple(d.revise(node=d.node.revise(signature="small")) if d.id == "a" else d
                        for d in p.definitions if d.id not in {"root", "repeat"}) + (
        Definition(id="coin", node=ClassicalStage(implementation=SOURCE, outputs=("coin",))),
        Definition(id="choose", node=Branch(condition="coin", when_true="a", when_false="b")),
        Definition(id="root", node=Sequence(children=("aa", "ab", "coin", "choose"))),
    )
    p = p.revise(definitions=definitions, signatures=(small.signature, large.signature),
                 classical=(ClassicalValue(name="coin", dtype="bool"),))
    context = ResourceContext(resident=(Workspace(location="gpu0", purpose="input", bytes=2, source=SOURCE),))
    branch = estimate(SelectedConstruction(program=p, selections=(small, large)), context=context)
    assert scalar(branch, "memory", "gpu0") == 9
    assert branch.quantity("memory", location="gpu0").interpretation == "estimate"
    assert any("exclusive paths" in item for item in branch.quantity("memory", location="gpu0").fact.assumptions)
    assert scalar(branch, "input_bytes", "gpu0") == 2
    assert branch.quantity("input_bytes", location="gpu0").interpretation == "estimate"
    # The same resident bytes on both paths depend on neither.
    assert not any("exclusive paths" in item for item in branch.quantity("input_bytes", location="gpu0").fact.assumptions)


def test_a_program_depth_bounds_the_circuit_depth_from_above_and_gate_counts_stay_exact():
    """Depth adds along the Program's order, so H on each of two qubits gives 2, while Qiskit counts
    depth 1 in the lowered circuit. The gate counts do not depend on a schedule, and a zero depth
    cannot be lowered by one."""
    basis = Basis(identity="computational", dimension=4,
                  ordering="coordinate index increasing; qubit 0 is rightmost tensor/bit position")
    group = select_pauli_group_basis("g", "XX", basis=basis)
    nodes = dict(s=Allocate(wire="s"), c=BlockCall(signature="g", ports=(PortMap(port="system", wire="s"),)),
                 root=Sequence(children=("s", "c")))
    program = Program(root="root", registers=(Register(name="s", width=2),), signatures=(group.record.signature,),
                      definitions=tuple(Definition(id=key, node=node) for key, node in nodes.items()))
    construction = SelectedConstruction(program=program, selections=(group.record,))
    result = estimate(construction)
    depth = result.quantity("logical_depth")
    assert scalar(result, "logical_depth") == 2 and depth.interpretation == "upper_bound"
    assert any("serial schedule" in item for item in depth.fact.assumptions)
    assert lower_qiskit(construction, blocks=(group,)).circuit.decompose().depth() == 1
    assert scalar(result, "single_qubit") == 2 and result.quantity("single_qubit").interpretation == "exact"
    assert scalar(result, "t_depth") == 0 and result.quantity("t_depth").interpretation == "exact"


def test_branch_adaptive_and_shot_populations_remain_conditional():
    record = selected()
    c = calls(record)
    p = c.program
    definitions = tuple(d for d in p.definitions if d.id not in {"root", "repeat"}) + (
        Definition(id="coin", node=ClassicalStage(implementation=SOURCE, outputs=("coin",))),
        Definition(id="branch", node=Branch(condition="coin", when_true="a", when_false="body")),
        Definition(id="root", node=Sequence(children=("aa", "ab", "coin", "branch"))),
    )
    p = p.revise(definitions=definitions, classical=(ClassicalValue(name="coin", dtype="bool"),))
    context = ResourceContext(basis="clifford_t")
    branch = estimate(c.revise(program=p), context=context)
    assert scalar(branch, "t") == 6
    assert branch.quantity("t").interpretation == "upper_bound"
    # Counts that both arms leave at the same exact value stay exact.
    assert all(branch.quantity(metric).interpretation == "exact" and scalar(branch, metric) == 0
               for metric in ("settings", "shots", "exact_evaluations", "adaptive_rounds"))
    assert branch.quantity("expected_operations").fact.availability == "unknown"
    loop = AdaptiveLoop(body="a", max_rounds=5, policy=ClassicalStage(implementation=SOURCE), termination="external history")
    definitions = tuple(d.revise(node=loop) if d.id == "branch" else d for d in definitions)
    adaptive = c.revise(program=p.revise(definitions=definitions))
    assert estimate(adaptive, context=context).quantity("t").fact.availability == "unknown"
    bounded = tuple(d.revise(node=loop.revise(resource_envelope="each round uses this fixed selected body, independent of history"))
                    if d.id == "branch" else d for d in definitions)
    result = estimate(c.revise(program=p.revise(definitions=bounded)), context=context)
    assert scalar(result, "t") == 15
    assert result.quantity("t").interpretation == "upper_bound"
    # Two independent settings, three shots each, two three-T calls per shot.
    metadata = MetadataRef(format=SOURCE, data=InputRef(identity="test:setting", representation="test", source=SOURCE))
    original = c.program
    definitions = tuple(d for d in original.definitions if d.id != "root") + (
        Definition(id="ra", node=Release(wire="a")), Definition(id="rb", node=Release(wire="b")),
        Definition(id="experiment", node=Sequence(children=("aa", "ab", "body", "ra", "rb"))),
        Definition(id="batch", node=MeasurementBatch(body="experiment", repetitions=3, observation_kind="counts",
            settings=(Setting(label="a", metadata=metadata), Setting(label="b", metadata=metadata)))),
    )
    batch = c.revise(program=original.revise(root="batch", definitions=definitions))
    result = estimate(batch, context=context)
    assert (scalar(result, "settings"), scalar(result, "shots"), scalar(result, "t")) == (2, 6, 36)
    # Under Repeat(count=0) the root never runs the batch, but the batch stays a
    # declared experiment that a query can select, so a catalog of query
    # templates proves no zero for its settings, shots or measurements. Its
    # counts kind still makes exact evaluations zero. One caller memo serves
    # the raw, catalog and raw requests in turn and returns each its own
    # estimate.
    never = batch.revise(program=batch.program.revise(root="never", definitions=batch.program.definitions + (
        Definition(id="never", node=Repeat(body="batch", count=0)),)))
    memo = {}
    raw = estimate(never, context=context, memo=memo)
    assert (scalar(raw, "settings"), scalar(raw, "shots")) == (0, 0)
    assert raw.quantity("settings").interpretation == raw.quantity("shots").interpretation == "exact"
    templates = estimate(never, context=context, catalog="query templates", memo=memo)
    for metric in ("shots", "settings", "measurements"):
        quantity = templates.quantity(metric)
        assert quantity.fact.availability == "unknown" and quantity.fact.reason == "query templates", str(quantity)
    assert scalar(templates, "exact_evaluations") == 0
    assert templates.quantity("exact_evaluations").interpretation == "exact"
    raw = estimate(never, context=context, memo=memo)
    assert (scalar(raw, "settings"), scalar(raw, "shots")) == (0, 0)
    assert raw.quantity("settings").interpretation == raw.quantity("shots").interpretation == "exact"
    definitions = tuple(d.revise(node=d.node.revise(repetitions=None)) if d.id == "batch" else d for d in definitions)
    unknown = estimate(batch.revise(program=batch.program.revise(definitions=definitions)), context=context)
    assert scalar(unknown, "settings") == 2
    assert unknown.quantity("shots").fact.availability == unknown.quantity("t").fact.availability == "unknown"
    assert result.quantity("logical_depth").interpretation == "upper_bound"
    assert result.quantity("logical_depth").population == "workload schedule envelope"
    workspace = record.revise(workspace=(Workspace(location="gpu0", purpose="workspace", bytes=5, source=SOURCE),))
    memory_batch = batch.revise(selections=(workspace,))
    memory_context = context.revise(resident=(Workspace(location="host", purpose="input", bytes=2, source=SOURCE),))
    memory = estimate(memory_batch, context=memory_context)
    assert scalar(memory, "memory", "gpu0") == 5
    peak = memory.quantity("memory", location="gpu0")
    assert peak.interpretation == "estimate" and peak.required_schedule == "serial_acquisitions"
    assert "required schedule: serial_acquisitions" in str(peak)
    assert all(condition in str(peak) for condition in peak.fact.assumptions)
    assert memory.quantity("input_bytes", location="host").interpretation == "estimate"
    assert memory.quantity("input_bytes", location="host").required_schedule is None
    serial = estimate(memory_batch, context=memory_context.revise(batch_schedule="serial"))
    assert scalar(serial, "memory", "gpu0") == 5
    assert serial.quantity("memory", location="gpu0").interpretation == "estimate"
    assert WorkloadEstimate.model_validate_json(memory.model_dump_json()) == memory

    # Two terminal settings, two shots each; the outer batch repeats that whole
    # workload three times. No terminal populations may be replaced by 1/3.
    inner = batch.program.definitions[-1].node.revise(repetitions=2)
    nested_defs = tuple(d.revise(node=inner) if d.id == "batch" else d for d in batch.program.definitions) + (
        Definition(id="outer", node=MeasurementBatch(body="batch", settings=(inner.settings[0],), repetitions=3)),)
    nested = batch.revise(program=batch.program.revise(root="outer", definitions=nested_defs))
    acquisition = estimate(nested, context=context)
    assert (scalar(acquisition, "shots"), scalar(acquisition, "settings"), scalar(acquisition, "unique_settings")) == (12, 6, 2)
    assert (scalar(acquisition, "root_setting_declarations"), scalar(acquisition, "root_repetitions")) == (1, 3)
    assert scalar(acquisition, "t") == 12 * 6  # Each terminal acquisition has two three-T calls.
    assert acquisition.quantity("shots").population == "terminal MeasurementBatch sampled shots"
    repeated = nested.revise(program=nested.program.revise(root="twice", definitions=nested_defs + (
        Definition(id="twice", node=Repeat(body="outer", count=2)),)))
    repeated_result = estimate(repeated, context=context)
    assert (scalar(repeated_result, "shots"), scalar(repeated_result, "settings"), scalar(repeated_result, "unique_settings")) == (24, 12, 2)
    mixed_defs = tuple(d.revise(node=d.node.revise(body="serial_batches")) if d.id == "outer" else d for d in nested_defs) + (
        Definition(id="serial_batches", node=Sequence(children=("batch", "batch"))),)
    mixed = estimate(nested.revise(program=nested.program.revise(definitions=mixed_defs)), context=context)
    assert (scalar(mixed, "shots"), scalar(mixed, "settings"), scalar(mixed, "unique_settings")) == (24, 12, 2)
    unknown_inner = tuple(d.revise(node=d.node.revise(repetitions=None)) if d.id == "batch" else d for d in nested_defs)
    inner_unknown = estimate(nested.revise(program=nested.program.revise(definitions=unknown_inner)), context=context)
    assert inner_unknown.quantity("shots").fact.availability == "unknown"
    assert scalar(inner_unknown, "exact_evaluations") == 0
    assert scalar(inner_unknown, "settings") == 6 and scalar(inner_unknown, "unique_settings") == 2
    # A grouped exact statistic is one evaluation per terminal invocation,
    # independent of how many labels/bins its future native consumer returns.
    for kind in ("pauli_expectation", "probabilities"):
        exact_defs = tuple(d.revise(node=d.node.revise(repetitions=1, observation_kind=kind))
                           if d.id == "batch" else d for d in nested_defs)
        exact = estimate(nested.revise(program=nested.program.revise(definitions=exact_defs)), context=context)
        assert (scalar(exact, "shots"), scalar(exact, "exact_evaluations"), scalar(exact, "settings")) == (0, 6, 6)
        assert scalar(exact, "t") == 36
    # Known kind excludes the opposite population even when both the terminal
    # and outer repetition counts are unknown. No default-to-one is legal.
    for kind, requested, excluded in (("counts", "shots", "exact_evaluations"),
                                      ("probabilities", "exact_evaluations", "shots")):
        unresolved_defs = tuple(d.revise(node=d.node.revise(repetitions=None,
            **({"observation_kind": kind} if d.id == "batch" else {})))
            if d.id in {"batch", "outer"} else d for d in nested_defs)
        unresolved = estimate(nested.revise(program=nested.program.revise(definitions=unresolved_defs)), context=context)
        assert unresolved.quantity(requested).fact.availability == "unknown"
        assert scalar(unresolved, excluded) == 0
        assert unresolved.quantity(excluded).interpretation == "exact"
    unknown_kind_defs = tuple(d.revise(node=d.node.revise(observation_kind=None))
                              if d.id == "batch" else d for d in nested_defs)
    unknown_kind = estimate(nested.revise(program=nested.program.revise(definitions=unknown_kind_defs)), context=context)
    assert scalar(unknown_kind, "t") == 72
    assert all(unknown_kind.quantity(metric).fact.availability == "unknown" for metric in ("shots", "exact_evaluations"))
    zero_terminal_defs = tuple(d.revise(node=d.node.revise(repetitions=0))
                              if d.id == "batch" else d for d in unknown_kind_defs)
    zero_terminal = estimate(nested.revise(program=nested.program.revise(definitions=zero_terminal_defs)), context=context)
    assert (scalar(zero_terminal, "shots"), scalar(zero_terminal, "exact_evaluations"),
            scalar(zero_terminal, "t"), scalar(zero_terminal, "settings"), scalar(zero_terminal, "unique_settings")) == (0, 0, 0, 6, 2)
    zero_outer = tuple(d.revise(node=d.node.revise(repetitions=0)) if d.id == "outer" else d for d in nested_defs)
    none = estimate(nested.revise(program=nested.program.revise(definitions=zero_outer)), context=context)
    assert (scalar(none, "shots"), scalar(none, "settings"), scalar(none, "unique_settings")) == (0, 0, 0)
    from nwqlib.ir import RangeAxis
    axis_defs = tuple(d.revise(node=d.node.revise(axes=(RangeAxis(parameter="n", start=0, stop=3),)))
                      if d.id == "outer" else d for d in nested_defs)
    axis = estimate(nested.revise(program=nested.program.revise(definitions=axis_defs,
        parameters=(Parameter(name="n", domain="integer", lower=0),))), context=context)
    assert axis.quantity("unique_settings").fact.availability == "unknown"
    assert scalar(axis, "shots") == 36 and scalar(axis, "settings") == 18
    # A terminal n-dependent range needs a sum law; selecting n=2 instead
    # gives a concrete two-acquisition request without enumerating the range.
    dependent_defs = tuple(d.revise(node=d.node.revise(repetitions=ExprRef(expression="n"),
        axes=(RangeAxis(parameter="n", start=0, stop=3),))) if d.id == "batch" else d
        for d in batch.program.definitions)
    dependent = batch.program.revise(definitions=dependent_defs,
        parameters=(Parameter(name="n", domain="integer", lower=0),),
        expressions=(Expression(id="n", value=ParameterRef(parameter="n")),))
    aggregate = estimate(batch.revise(program=dependent), context=context)
    assert aggregate.quantity("shots").fact.availability == "unknown"
    assert scalar(aggregate, "exact_evaluations") == 0
    assert scalar(aggregate, "settings") == 6
    point = estimate(batch.revise(program=dependent.select_experiment("batch", 0, n=2)), context=context)
    assert (scalar(point, "shots"), scalar(point, "t")) == (2, 12)
    # Repetition legality belongs to each setting's binding context, not only globals.
    bad_batch = batch.program.definitions[-1].node.revise(repetitions=ExprRef(expression="n"),
        settings=(Setting(label="negative", metadata=metadata, bindings=(Binding(parameter="n", value=-1),)),))
    definitions = tuple(d.revise(node=bad_batch) if d.id == "batch" else d for d in definitions)
    with pytest.raises(ValueError, match="repetitions must be nonnegative"):
        batch.program.revise(definitions=definitions,
            parameters=(Parameter(name="n", domain="integer"),),
            expressions=(Expression(id="n", value=ParameterRef(parameter="n")),))


def test_native_bounds_product_and_control_phase_are_not_zero_or_exact(monkeypatch):
    import numpy as np
    from nwqlib.blocks.selection import _source
    from nwqlib.problems import ingest_product
    product = select_preparation("prep", ingest_product(np.array([[1, 1j], [2, 1]], dtype=complex), max_bytes=1024))
    # Build the same actual selected call, with whole-register port named system.
    def one(block):
        ports = block.record.signature.quantum
        definitions = tuple(Definition(id=f"allocate_{port.name}", node=Allocate(wire=port.name)) for port in ports) + (
            Definition(id="call", node=BlockCall(signature=block.record.signature.name,
                ports=tuple(PortMap(port=p.name, wire=p.name) for p in ports))),
            Definition(id="root", node=Sequence(children=tuple(f"allocate_{p.name}" for p in ports) + ("call",))),
        )
        return SelectedConstruction(program=Program(root="root", definitions=definitions,
            registers=tuple(Register(name=p.name, width=p.width) for p in ports), signatures=(block.record.signature,)),
            selections=(block.record,))
    base = estimate(one(product), context=ResourceContext(basis="cx"))
    controlled = transform_block("controlled", product, control=True)
    ctrl = estimate(one(controlled), context=ResourceContext(basis="cx"))
    assert scalar(base, "cx") == 0  # Two independent one-qubit preparations have no CX.
    assert scalar(base, "preparation_components") == scalar(ctrl, "preparation_components") == 2
    assert scalar(ctrl, "cx") > 0
    assert ctrl.quantity("cx").interpretation == "upper_bound"
    assert ctrl.quantity("operations").fact.availability == "unknown"
    # The tiny selected native constructor supplies an independent CX inventory;
    # an envelope is compared by inequality, never forced to equal optimization.
    native = lower_qiskit(one(controlled), blocks=(controlled,)).circuit.decompose(reps=8)
    assert set(native.count_ops()) <= {"u", "cx"}
    assert native.count_ops().get("cx", 0) <= scalar(ctrl, "cx")
    reflection = select_zero_reflection("reflection", 1)
    ordinary = estimate(one(reflection))
    coherent = estimate(one(transform_block("controlled", reflection, control=True)))
    assert (scalar(ordinary, "operations"), scalar(ordinary, "global_phases")) == (3, 1)
    assert (scalar(coherent, "operations"), scalar(coherent, "global_phases"), scalar(coherent, "controlled")) == (4, 0, 4)
    assert scalar(estimate(one(select_zero_reflection("empty", 0))), "operations") == 0
    # The actual PREP[i,0] has global pi/2; coherent control is S, which maps
    # X to Y and fixes Z. PREP[1+i,0] analogously gives the named T phase.
    from nwqlib.problems import ingest_vector
    phase = transform_block("controlled_s", select_preparation("s", ingest_vector(
        np.array([1j, 0]), max_bytes=1024)), control=True)
    for basis in ("selected_logical", "clifford_t", "cx"):
        named = estimate(one(phase), context=ResourceContext(basis=basis))
        assert (scalar(named, "clifford"), scalar(named, "non_clifford_depth"), scalar(named, "arbitrary_rotations")) == (1, 0, 0)
    t_phase = transform_block("controlled_t", select_preparation("t", ingest_vector(
        np.array([1 + 1j, 0]), max_bytes=1024)), control=True)
    named_t = estimate(one(t_phase), context=ResourceContext(basis="clifford_t"))
    assert (scalar(named_t, "t"), scalar(named_t, "t_depth"), scalar(named_t, "arbitrary_rotations")) == (1, 1, 0)
    near = transform_block("near_s", select_preparation("near", ingest_vector(
        np.array([complex(-2**-52, 1), 0]), max_bytes=1024)), control=True)
    arbitrary = estimate(one(near), context=ResourceContext(basis="clifford_t"))
    assert scalar(arbitrary, "arbitrary_rotations") == 1
    assert arbitrary.quantity("t").fact.availability == "unknown"
    correct_s = ResourceLaw(metric="clifford", basis="clifford_t", value=1, interpretation="exact",
        evidence=EVIDENCE, bindings=phase.record.cost_parameters, controlled=True)
    phase_construction = one(phase)
    conformance = phase_construction.revise(selections=(phase.record.revise(resource_laws=(correct_s,)),))
    assert scalar(estimate(conformance, context=ResourceContext(basis="clifford_t")), "clifford") == 1
    # Huge detached exponent must be rejected before entering the shift law owner.
    import nwqlib._preparation_laws as owner
    monkeypatch.setattr(owner, "direct_preparation_cx_bound", lambda *args: pytest.fail("unbounded law evaluated"))
    bad = selected(laws=(), bindings=(Binding(parameter="num_qubits", value=10**12), Binding(parameter="multiplicity", value=1)))
    bad = bad.revise(cost_law=_source("direct_preparation_cx_bound"), implementation=_source("preparation.native"))
    with pytest.raises(ValueError, match="integer growth"):
        estimate(calls(bad), context=ResourceContext(basis="cx"))


def test_registered_cx_laws_refuse_only_counts_a_record_cannot_hold(monkeypatch):
    """Two calls of a direct PREP on q qubits have 4(2**q - 2) CX, saved up to q = 14282 and refused from q = 14283.

    2**14284 < 10**4300 < 2**14285, so q = 14282 is the last count a record holds. A zero multiplicity
    or a Pauli readout without system qubits has zero CX at any exponent and never enters its law, a
    law whose control does not match the call is not used, and a nonzero count at exponent 10**12 is
    refused before its law is entered.
    """
    import nwqlib._preparation_laws as owner
    from nwqlib.blocks import selection
    from nwqlib.blocks.selection import _source

    real, seen = owner.direct_preparation_cx_bound, []

    def law(width, *args, **kwargs):
        assert width < 20000, "unbounded law evaluated"
        seen.append(width)
        return real(width, *args, **kwargs)

    monkeypatch.setattr(owner, "direct_preparation_cx_bound", law)
    for name in ("signed_pauli_cx_bound", "pauli_readout_cx_bound"):
        monkeypatch.setattr(selection, name, lambda *a, **k: pytest.fail("unbounded law evaluated"))
    context = ResourceContext(basis="cx")

    def native(law_name, implementation, exponent, factor, width=1):
        names = ("num_qubits", "multiplicity") if law_name.startswith("direct") else ("index_qubits", "system_qubits")
        record = selected(width=width, laws=(), bindings=(Binding(parameter=names[0], value=exponent),
                                                          Binding(parameter=names[1], value=factor)))
        return calls(record.revise(cost_law=_source(law_name), implementation=_source(implementation)))

    for q in (2, 14282):
        result = estimate(native("direct_preparation_cx_bound", "preparation.native", q, 1, width=q), context=context)
        saved = type(result).model_validate_json(result.model_dump_json())
        assert scalar(saved, "cx") == 4 * ((1 << q) - 2)
    with pytest.raises(ValueError, match="integers a saved record can hold"):
        estimate(native("direct_preparation_cx_bound", "preparation.native", 14283, 1, width=14283), context=context)
    seen.clear()
    assert scalar(estimate(native("direct_preparation_cx_bound", "preparation.native", 10**12, 0), context=context), "cx") == 0
    assert scalar(estimate(native("pauli_readout_cx_bound", "pauli.readout_basis", 10**12, 0), context=context), "cx") == 0
    mismatched = estimate(native("direct_preparation_controlled_cx_bound", "preparation.native", 10**12, 1), context=context)
    assert mismatched.quantity("cx").fact.availability == "unknown"
    for law_name, implementation in (("direct_preparation_cx_bound", "preparation.native"),
                                     ("signed_pauli_cx_bound", "pauli.signed_select")):
        with pytest.raises(ValueError, match="CX law integer growth"):
            estimate(native(law_name, implementation, 10**12, 0 if law_name.startswith("signed") else 1), context=context)
    assert seen == []


def test_signed_pauli_native_cx_law_is_consumed_at_actual_fold_binding(monkeypatch):
    from test_semantic_blocks import one
    from nwqlib.blocks import select_pauli_readout, select_signed_pauli
    from nwqlib.blocks import selection
    from nwqlib.operators import ingest_pauli

    block = select_signed_pauli("select", ingest_pauli((("X", -2.), ("Y", 1.), ("I", 3.)), num_qubits=1))
    context = ResourceContext(basis="cx")
    # Four addresses: three UCG transitions per system bit plus two sign CX
    # give 11 slots. The extra control: six per CX plus two per 14 rotations.
    assert scalar(estimate(one(block), context=context), "cx") == 11
    # Names alone must not authorize a built-in law for a different Source.
    declared = one(block)
    for field in ("cost_law", "implementation"):
        original = getattr(block.record, field)
        foreign = original.revise(version="unrecognized-revision")
        mismatched = declared.revise(selections=(block.record.revise(**{field: foreign}),))
        assert estimate(mismatched, context=context).quantity("cx").fact.availability == "unknown"
    controlled = transform_block("controlled", block, control=True)
    assert scalar(estimate(one(controlled), context=context), "cx") == 94
    assert scalar(estimate(one(transform_block("adjoint", block, control=True, adjoint=True)), context=context), "cx") == 94
    readout = select_pauli_readout("readout", select_signed_pauli(
        "select_3", ingest_pauli((("XZI", 1.), ("YIZ", -2.), ("ZZZ", .5)), num_qubits=3)))
    # Three labels pad to L=4 addresses. Each of the three system UCGs has at
    # most 3(L-1)=9 CX and readout has no sign diagonal: 27. One control costs
    # six per CX plus two per one-qubit slot; each UCG has L core and 2L-1
    # completion slots, so 6*27 + 2*3*11 = 228.
    assert scalar(estimate(one(readout), context=context), "cx") == 27
    controlled_readout = transform_block("controlled_readout", readout, control=True)
    assert scalar(estimate(one(controlled_readout), context=context), "cx") == 228
    construction = pauli_encoding(block)
    assert scalar(estimate(construction, context=context), "cx") == 19  # 4 PREP + 11 SELECT + 4 PREP inverse.
    law = selection.signed_pauli_cx_bound
    monkeypatch.setattr(selection, "signed_pauli_cx_bound", lambda *a, **k: law(*a, **k) + 1)
    assert scalar(estimate(construction, context=context), "cx") == 20


def test_a_saved_estimate_has_no_more_evaluated_contexts_than_work_units():
    """Each evaluated context costs at least one work unit."""
    workload = estimate(calls(selected()), context=ResourceContext())
    assert 0 < workload.evaluated_contexts <= workload.work_units


def _counts_batch(name, body):
    metadata = MetadataRef(format=SOURCE, data=InputRef(identity="test:setting", representation="test", source=SOURCE))
    return Definition(id=name, node=MeasurementBatch(body=body, repetitions=1, observation_kind="counts",
                                                     settings=(Setting(label="one", metadata=metadata),)))


def test_evaluated_contexts_count_each_distinct_context_once_whether_or_not_its_result_is_kept():
    """Hand count: 9 node contexts and 1 call cost, with a body shared by two batches and one used once."""
    record = selected()
    use = ("allocate", "call", "release")
    definitions = (
        Definition(id="allocate", node=Allocate(wire="a")), Definition(id="release", node=Release(wire="a")),
        Definition(id="call", node=BlockCall(signature=record.signature.name, ports=(PortMap(port="q", wire="a"),))),
        Definition(id="shared", node=Sequence(children=use)), Definition(id="solo", node=Sequence(children=use)),
        _counts_batch("first", "shared"), _counts_batch("second", "shared"), _counts_batch("third", "solo"),
        Definition(id="root", node=Sequence(children=("first", "second", "third"))),
    )
    construction = SelectedConstruction(program=Program(root="root", definitions=definitions,
        registers=(Register(name="a", width=1),), signatures=(record.signature,)), selections=(record,))
    workload = estimate(construction, context=ResourceContext(basis="clifford_t"))
    # root, three batches, the two bodies, and allocate, call and release with
    # nothing and then one qubit live: both bodies reach these three contexts.
    assert workload.evaluated_contexts == 9 + 1
    assert scalar(workload, "shots") == scalar(workload, "settings") == 3
    assert scalar(workload, "t") == 3 * 3


def _state_bytes(program):
    workload = estimate(SelectedConstruction(program=program, selections=()))
    return {item.location: item.fact.value.numerator for item in workload.quantities
            if item.metric == "statevector_bytes" and item.interpretation == "lower_bound"}


def test_a_batch_passes_the_width_of_its_settings_only_when_they_must_run():
    """Two settings bind a 30- and a 2-qubit register. A run needs the 30 only when every setting runs."""
    from nwqlib.ir import Binding

    metadata = MetadataRef(format=SOURCE, data=InputRef(identity="test:setting", representation="test", source=SOURCE))

    def required(repetitions, lower=None):
        parameters = (Parameter(name="w", domain="integer", lower=1, upper=64),)
        expressions = (Expression(id="w", value=ParameterRef(parameter="w")),)
        if lower is not None:
            parameters += (Parameter(name="r", domain="integer", lower=lower, upper=9),)
            expressions += (Expression(id="r", value=ParameterRef(parameter="r")),)
        settings = tuple(Setting(label=f"w{w}", metadata=metadata, bindings=(Binding(parameter="w", value=w),))
                         for w in (30, 2))
        program = Program(root="batch", parameters=parameters, expressions=expressions,
            registers=(Register(name="q", width=ExprRef(expression="w")),),
            definitions=(Definition(id="allocate", node=Allocate(wire="q")), Definition(id="release", node=Release(wire="q")),
                         Definition(id="body", node=Sequence(children=("allocate", "release"))),
                         Definition(id="batch", node=MeasurementBatch(body="body", repetitions=repetitions,
                                                                      observation_kind="counts", settings=settings))))
        return _state_bytes(program)

    assert required(5) == {"logical_device": 16 << 30}
    assert required(0) == {}
    # Repetitions that a parameter's lower bound proves positive count, and ones that may be zero do not.
    assert required(ExprRef(expression="r"), lower=1) == {"logical_device": 16 << 30}
    assert required(ExprRef(expression="r"), lower=0) == {}


def test_a_loop_passes_its_body_width_only_when_the_body_must_run():
    """A 30-qubit body inside Repeat(k) or an AdaptiveLoop. Only k >= 1 by its parameter's lower bound proves a run."""

    def required(node, parameters=()):
        program = Program(root="loop", parameters=parameters,
            expressions=tuple(Expression(id=p.name, value=ParameterRef(parameter=p.name)) for p in parameters),
            registers=(Register(name="q", width=30),),
            definitions=(Definition(id="allocate", node=Allocate(wire="q")), Definition(id="release", node=Release(wire="q")),
                         Definition(id="body", node=Sequence(children=("allocate", "release"))),
                         Definition(id="loop", node=node)))
        return _state_bytes(program)

    count = ExprRef(expression="k")
    assert required(Repeat(body="body", count=count), (Parameter(name="k", domain="integer", lower=1, upper=9),)) == {
        "logical_device": 16 << 30}
    assert required(Repeat(body="body", count=count), (Parameter(name="k", domain="integer", lower=0, upper=9),)) == {}
    assert required(AdaptiveLoop(body="body", max_rounds=5, policy=ClassicalStage(implementation=SOURCE),
                                 termination="external history")) == {}


def test_one_complex128_state_vector_depends_on_circuit_width_and_not_shots():
    from nwqlib import Expectation, estimate as estimate_plan, plan
    from nwqlib.algorithms import ExpectationMethod
    from nwqlib.operators import ingest_pauli
    from nwqlib.problems import ingest_occupation

    for q, gib in ((29, 8), (30, 16)):
        problem = Expectation(state=ingest_occupation((0,) * q, num_qubits=q),
                              observable=ingest_pauli((("Z" + "I" * (q - 1), 1.),), num_qubits=q))
        for shots in (1, 96):
            workload = estimate_plan(plan(problem, method=ExpectationMethod(), shots=shots, seed=7))
            body = workload.quantity("statevector_bytes", location="logical_device")
            assert body.interpretation == "lower_bound" and body.required_schedule is None
            assert body.fact.unit.symbol == "byte" and body.fact.value.numerator == gib * 2**30


def test_state_vector_lower_bound_excludes_an_optional_wide_branch():
    program = Program(root="root", registers=(Register(name="a", width=2), Register(name="b", width=30)),
                      classical=(ClassicalValue(name="coin", dtype="bool"),), definitions=(
                          Definition(id="coin", node=ClassicalStage(implementation=SOURCE, outputs=("coin",))),
                          Definition(id="a", node=Allocate(wire="a")), Definition(id="b", node=Allocate(wire="b")),
                          Definition(id="ra", node=Release(wire="a")), Definition(id="rb", node=Release(wire="b")),
                          Definition(id="wide", node=Sequence(children=("b", "rb"))),
                          Definition(id="narrow", node=Sequence(children=("a", "ra"))),
                          Definition(id="either", node=Branch(condition="coin", when_true="wide", when_false="narrow")),
                          Definition(id="root", node=Sequence(children=("coin", "either")))))
    # The narrow path needs four amplitudes, even though the other path reaches 30 qubits.
    assert _state_bytes(program) == {"logical_device": 64}
