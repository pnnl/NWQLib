# Program checks

This page is for contributors. It states the rules that the structural check of a [`Program`](../glossary.md#program) applies, the limits on that check's own work, and where each rule is implemented. [Method](../glossary.md#method) authors who build a Program start from [Describe a circuit as a Program](../ir.md), which lists the nodes and the limits a refused Program names.

Two terms recur:

- Admission is the structural check that accepts or rejects a Program. It runs when the Program is built and again when a [Run](../glossary.md#run) prepares or lowers it (builds its Qiskit circuit).
- Kept definitions and kept fields are the ones stored in the Program record. The number of kept field slots is the count of record fields and tuple entries stored in it.

## What the check covers {#what-the-check-covers}

The public `nwqlib.ir` package constructs immutable Program records, saves shared graphs and checks bounded bindings and declared lifecycles without an SDK. It imports Pydantic and the standard library through the core record module. These operations do not import algorithms, construct circuits, prove block actions, calculate resource totals, build Qiskit instructions or execute classical policies.

Structural readiness is one prerequisite for the code that later uses the Program. It is neither execution approval nor semantic conformance, the check that a block's implementation keeps what its declaration promises ([Declared quantum and classical lifecycle](#declared-quantum-and-classical-lifecycle)).

## A symbolic example {#a-symbolic-example}

The following Program declares a one-qubit rotation block signature and a measured experiment body. It has seven kept definitions and four expressions, with two settings that share the label Z and the same experiment body. The body contains a Repeat and another reference to the same BlockCall:

```python
from nwqlib.core import Float64, InputRef, Source
from nwqlib.ir import (
    Allocate, Argument, Binary, Binding, BlockCall, BlockSignature,
    ClassicalValue, Constant, Definition, ExprRef, Expression, Measure,
    MeasurementBatch, MetadataRef, Parameter, ParameterRef, PortMap, Program,
    QuantumPort, Register, Release, Repeat, Sequence, Setting,
)

rotation = Source(name="example rotation", version="1",
                  domain="declared unitary", reference="example:rotation")
readout = MetadataRef(
    format=Source(name="example readout", version="1",
                  domain="setting metadata",
                  reference="example:readout-schema"),
    data=InputRef(identity="example:readout-z/1",
                  representation="example readout v1", source=rotation),
)
theta_argument = Argument(parameter="theta",
                          value=ExprRef(expression="theta"))
settings = tuple(
    Setting(label="Z",
            bindings=(Binding(parameter="theta",
                              value=Float64(value=theta)),),
            metadata=readout)
    for theta in (0.0, 0.5)
)
nodes = {
    "allocate": Allocate(wire="q"),
    "call": BlockCall(signature="rotation",
                      ports=(PortMap(port="target", wire="q"),),
                      arguments=(theta_argument,)),
    "repeat": Repeat(body="call", count=ExprRef(expression="n")),
    "measure": Measure(wire="q", result="bits"),
    "release": Release(wire="q"),
    "experiment": Sequence(
        children=("allocate", "repeat", "call", "measure", "release")),
    "batch": MeasurementBatch(body="experiment", settings=settings),
}
symbolic = Program(
    root="batch",
    parameters=(Parameter(name="n", domain="integer", lower=0),
                Parameter(name="theta", domain="real")),
    expressions=(
        Expression(id="n", value=ParameterRef(parameter="n")),
        Expression(id="theta", value=ParameterRef(parameter="theta")),
        Expression(id="zero", value=Constant(value=0)),
        # 0 <= n
        Expression(id="valid",
                   value=Binary(op="le", left="zero", right="n")),
    ),
    constraints=(ExprRef(expression="valid"),),
    registers=(Register(name="q", width=1),),
    classical=(ClassicalValue(name="bits", dtype="bits", width=1),),
    signatures=(BlockSignature(
        name="rotation", target=rotation,
        quantum=(QuantumPort(name="target", width=1, requires="coherent"),),
        parameters=(Parameter(name="theta", domain="real"),),
        obligations=("The selected implementation must implement its "
                     "declared rotation.",),
    ),),
    definitions=tuple(Definition(id=k, node=n) for k, n in nodes.items()),
)
# The unbound constraint and repeat count:
print(symbolic.check_readiness().blockers)
```

Binding the repeat count to one trillion, as in the public operations of [Construction and identity](#construction-and-identity), leaves the seven kept definitions and four expressions unchanged. `symbolic.bind(n=-1)` rejects the negative count.

## Construction and identity

Program holds ordered finite tables: definitions, expressions, parameters, registers, classical values and block signatures. Definition holds a local ID and a discriminated node. Child and body fields contain local IDs, never nested copies of another body. Expression similarly has a local ID and references other expressions. Duplicate IDs, missing references, cycles, unsupported kinds and excessive graph depth are rejected during construction, including in unused definitions. Reusing a definition does not imply reusing a quantum state.

Program and all its parts inherit the content hash, immutability, independent exported copies and validated revisions of the core Record. JSON preserves the reference strings when records are saved and loaded. Parameters, bindings, widths, mappings, metadata format and data references, premises and the structural limits (`AdmissionLimits`) all enter the content hash. Local IDs are reference names, and the content hash of the enclosing Program fixes their definitions.

The public operations are:

```python
assert not symbolic.check_readiness().ready
bound = symbolic.bind(n=10**12)  # validated revision; original unchanged
restored = Program.model_validate_json(bound.model_dump_json())
restored.check_readiness().require_ready()
assert len(tuple(restored.iter_definitions())) == 7
```

These operations behave as follows:

- `iter_definitions()` visits kept definitions once in declaration order. It is not a dynamic instruction iterator or a resource estimator.
- `check_readiness()` rejects known-invalid values and returns explicit blockers for unresolved requirements. The result also reports expression evaluations and the other checking work in `lifecycle_steps` for that one check. This count is checking work, not quantum events or algorithm costs.
- `require_ready()` refuses the Program as structurally executable if any blocker remains.

## Parameters and expressions {#bounded-symbolic-subset}

Parameter declares either exact integer or finite binary64 real values, with optional inclusive bounds. Bind integers as Python integers and reals as core Float64 records. Booleans, fractional integer bindings, nonfinite reals and out-of-domain values are rejected. Quantum widths and Repeat counts are nonnegative integers, and measured classical bit widths are positive. Zero-width quantum registers can represent an absent index register, but do not have a positive-width measurement result.

The expression tree accepts Constant, ParameterRef and Binary nodes. Binary operations are add, multiply, exact ceiling division, min, max, equality, less-than and less-or-equal. Operands have the same numeric domain, comparisons return bool, and ceiling division requires integers and a positive denominator. Exact arithmetic is performed directly on bounded Python integers, so this subset needs no symbolic simplification routine. There is no source-string evaluation, arbitrary SymPy input, exponentiation, expansion, simplification or callable object.

Each kept expression and declared width evaluates once per distinct binding context, including contexts with unresolved parameters. Repeated setting labels or metadata do not repeat a width scan when their binding context is unchanged. Missing parameters produce unknown values, never zero or false.

Constraints reference bool expressions and apply at the root context and each batch binding context. A false constraint rejects the Program, and an unknown constraint blocks readiness. Thus a parameter needed by a global constraint must have a root binding even when individual settings also override it. A width, count or argument that later code uses must resolve before readiness. Block formal parameter domains are checked against the typed expressions and the concrete argument bounds.

## Admission limits {#admission-limits}

The limits, with the error each refusal raises, are in [Describe a circuit as a Program](../ir.md#limits). This section records how the check counts.

`AdmissionLimits` limits graph depth (`max_depth`, default and maximum 128), which is also the recursion limit of the check. Every integer value and computed integer must be one that a saved record can hold, `-10**4299 < value < 10**4300` ([Exact evidence integer representation](../ENGINEERING_CONSTANTS.md#exact-evidence-integer-representation)). Integer multiplication rejects a product before forming it when the operand bit lengths prove that a saved record cannot hold it. Any other product is formed and then checked.

The definitions and declarations, the kept fields and the work of one check grow linearly with a Program already in memory and have no limit. Work depends on kept structure and bounded distinct contexts, not on Repeat multiplicity.

The check counts its work before building context keys, copying or keeping cached states or processing correlation members, and the `Readiness` result reports the count. The counted units are units of checking work, not CPU cycles or measured byte totals.

Correlation components share immutable member sets interned within each check, so equal state-cache keys reuse the same component object instead of comparing its full member set for every wire.

## Declared quantum and classical lifecycle

All references are whole registers, ordered by declaration and signature. Subregister slicing and parallel scheduling are not part of this check. A BlockCall maps every exclusive formal port exactly once, in signature order, and aliased wires and known width mismatches are rejected.

BlockSignature holds a versioned Source target, ordered QuantumPorts, formal parameters, interface availability, coupling and semantic obligations. A declaration is a promise that the semantic check of the block must verify against the selected implementation.

The structural check follows three facts per register through the Program.

- The state says which promise a later port requirement may rely on. It is zero, coherent, measured (the observed computational basis state, which a later unitary call makes coherent again unless a jointly coupled mixed or unknown register enters the same call), mixed, unknown or released.
- The coherence epoch numbers the coherent generations of the register. The first allocation starts it at 0. Each measurement, reset, release, reallocation or port that promises a newly prepared zero or coherent output adds one to the register it acts on and to every register correlated with it. A StateClaim names a register and an epoch, so a coherence promise written before a measurement no longer matches after it.
- The correlation group is the set of registers that a joint or undeclared BlockCall may have entangled with this one. A nonunitary effect on one member makes the other members mixed, because measuring or discarding part of an entangled state leaves the rest without a coherent-state guarantee.

The class `_Admission` in `ir/validation.py` documents the complete model.

| Node or effect | Meaning for the structural check |
| --- | --- |
| Allocate | Begin a fresh zero state in the current experiment. Double allocation is rejected. |
| Release | Explicitly discard a live wire. Later use is rejected until another Allocate. |
| Measure | Define a typed bits value and break the old coherence epoch. The wire remains live. |
| Reset | Prepare zero on a live wire and begin a new coherence epoch. |
| QuantumPort unitary | Clear known zero. Keep coherence epochs only when the declared input and coupling support that guarantee. |
| QuantumPort preserve | Promise exact input-state restoration, including a known-zero promise. |
| QuantumPort zero or coherent | Promise a new preparation with a new epoch. |
| Unknown interface or effect | Keep explicit readiness blockers. Never invent a valid implementation. |
| CoherentRegion | Check named current coherent epochs and forbid breaking them in its body. |
| ClassicalStage in_job | Read available classical inputs and define typed outputs. Unrelated live wires remain usable. |
| ClassicalStage host | Require all quantum wires released before crossing the boundary. Classical values may persist. |

Epochs advance on measurement, reset, discard and new preparations. Allocate after Release advances the existing wire's generation rather than restoring an old epoch merely because the name matches. Root starts with no allocated wires or available classical values. Root may finish with live wires for later code that uses a quantum output, and finishing with live wires does not transport them to another job.

### Correlation groups {#correlation-groups}

A joint multiport BlockCall conservatively connects its wires' correlation groups. Measurement, reset or discard invalidates old coherence claims on all connected partners, including partners not named by that operation. The affected partner state becomes mixed or unknown for subsequent requirements. Explicit independent coupling promises that the call creates no cross-port correlation, and that promise also needs semantic conformance. Independent local operations do not erase correlations already present. The correlation groups are a conservative model of declared effects, not a simulation or proof of separability or of clean-ancilla restoration.

An unrestricted joint unitary can transfer a mixed input to another output (SWAP is one allowed example). Accordingly, affected unitary outputs and their correlated partners cannot keep a coherent promise just because their own input was fresh. Such calls remain valid for later uses that need only a live wire, but conflict with a protected coherent promise. Entirely coherent joint inputs and genuinely independent action preserve their appropriate coherence guarantees.

Unknown effects instead make state and epoch obligations unresolved, so an unknown block inside a CoherentRegion remains representable with readiness blockers. Resolving it to a valid declared unitary can make the Program ready. A known Measure, Reset or incompatible preparation inside that protected region is still rejected.

### Branches and loops {#branches-and-loops}

Measurement followed by in-job classical processing, a bool Branch, and Reset followed by another unitary are valid. Measuring one wire while an unrelated wire stays coherent is valid. Moving live state across a [host](../glossary.md#host-kernel) boundary is not. A host workflow discards old wires explicitly, processes available classical values, then uses Allocate for a new experiment.

The check examines both arms of a Branch regardless of an eventual runtime condition. Later classical availability is the intersection of what the two arms make available, and both arms must agree on live wire names. Correlation groups are conservatively joined, and differing epochs become unknown. A value produced on only one arm cannot be read unconditionally.

Identical correlation partitions are reused. Different partitions are joined by traversing their finite group and member incidences, keeping the transitive closure without reconnecting the same component once per wire.

For a Repeat, the check examines at most the first two effects of the body and requires a stable iteration boundary for multiple or symbolic repetitions, then composes epoch increments arithmetically. A zero count exports no body effects, but its body is still checked for invalid declared uses. A symbolic count that may be zero cannot guarantee body-only classical outputs. When the count is directly an integer ParameterRef with a declared lower bound of at least one, the zero count is excluded, so the outputs of the stable loop are available. The unresolved count still blocks executable readiness. Other symbolic expressions receive no general positivity proof.

AdaptiveLoop represents zero to `max_rounds` iterations. The check examines its body and then the versioned ClassicalStage policy, including policy reads of measurements from that body. The termination rule remains a declaration, with no scheduler or callable execution. Nonstationary state or correlation effects and changing live-wire sets are explicitly unsupported loop compositions. Independent experiments should use MeasurementBatch.

## Generic independent measurement experiments

MeasurementBatch references one shared body, kept settings and optional compact RangeAxes. The content hash of a Setting covers its label, bindings and MetadataRef. `repetitions` declares independent body invocations, uniformly for terminal and outer batches.

Terminal `observation_kind` uses the shared SDK-free `ObservationKind`. Its values request the following:

- `counts` requests sampled shots.
- `estimated_observable` requests a provider estimate, whose shots the provider chooses.
- `pauli_expectation`, `probabilities` and `trajectory` request exact evaluations, that is, exact readout without shot sampling, subject to numerical rounding. A `trajectory` evaluates the selected body once, and its ordered observation points belong to the selected Experiment's readout details (`ReadoutDetails.positions`), never to settings.

An outer batch has kind `None` and repeats descendants. The structural check rejects a nonterminal kind. Unknown kind or repetitions remain valid planning metadata.

Building the logical circuit uses one selected body regardless of these measurement declarations. A Repeat node of the Program keeps its in-circuit meaning. On the backend, the measurement code must separately reject missing requirements before preparation.

MetadataRef carries both a versioned format Source and immutable declared data InputRef. An analyzer can therefore distinguish Lanczos degree, parity and readout formats from the matrix, pair, Pauli and quadrature formats of GCiM, the generator-coordinate-inspired method, without `nwqlib.ir` importing either algorithm. The structural check neither decodes nor fetches the contents of the metadata.

Each setting or axis point starts with empty wire and classical scope. Its body must explicitly release all wires, and no state or classical result escapes by name. A later observation step associates measured results with their point or setting. Repeated references to the batch keep fresh logical scope and do not carry a coherent state between experiments. This separation of state does not establish statistical independence of the measurements.

Nesting an independent batch while outer quantum wires remain live is explicitly unsupported, including inside a CoherentRegion. Fresh local scope cannot hide an outer lifetime obligation from a host boundary. Root batches and batches entered after explicit release are valid. Ordinary in-job ClassicalStage processing with unrelated live wires remains valid in its existing scope.

A RangeAxis keeps start, exclusive stop and positive step as three integers. It validates its domain endpoints without generating any Cartesian product. The axis takes every value of its grid, so the structural check refuses a setting of the batch or a Program binding that binds the axis parameter. The static points of a [Plan](../glossary.md#plan) (`Plan._static_points`) therefore include every value of the axis, as the resource estimate does. Axis-dependent count, width, argument and constraint requirements remain unresolved until a point is selected. Axis-independent bodies can be structurally ready without enumerating points.

Select one point with `program.select_experiment(batch_id, setting_index, k=3)`, giving exactly one valid integer for each axis. This call creates a validated revision rooted at that batch, containing one setting and no axes, with the selected values bound globally.

The selected graph keeps only reachable definitions and their signature and expression dependencies. All global constraints, their dependencies, complete quantum and classical register layouts, effective bindings and premises remain. Definitions use deterministic root-first traversal order. The parent of the revision identifies the entire original Program, and no observation IDs or experiments are created.

`plan(...)` reuses the immutable source index and the content hashes of the source across experiments. After this one-time source work, selected construction and validation visit the selected closure plus kept global metadata. Large global metadata still costs work at every selected validation.

The fresh-process check in `docs/scripts/check_core_records.py` exercises Program construction, JSON and schema persistence, bounded binding and readiness while blocking SDK and algorithm import attempts. Its negative control, the poison control that [Maintenance](../MAINTENANCE.md#validation-commands) describes, verifies that catching an ImportError cannot hide an attempted import.

## Explicit parallel resource composition

Parallel joins direct declared unitary or preserve BlockCalls on disjoint whole registers. A shared wire is an explicit dependency, so the check rejects this composition. Sequence remains serial. The node accepts no allocation, classical stage or nonunitary child.

Register location and system, clean or dirty role describe logical resource placement, independently of compiled wires. MeasurementBatch can keep an explicit nonnegative repetitions expression, and AdaptiveLoop can keep a uniform upper bound on resources (`resource_envelope`) over its history. The [resource estimate](../resources.md) reads these declarations. They enable no new circuit building and approve no computation.

The Program and resource entry walkers set work aside before copying child references. An over-budget kept collection is rejected by its length before its children are pushed on the traversal stack. Symbolic Repeat still keeps one body regardless of its integer count. For measurement resource accounting, terminal batches keep their counts of sampled shots, exact evaluations and settings through nested batch and Repeat composition, and outer root declarations and repetitions are separate metrics. See the resource guide, [Peaks and the serial schedule](../resources.md#peaks-and-the-serial-schedule), for the explicit serial scheduling condition on variable batch peaks.

## Rules and where they are implemented {#rules-and-code-owners}

These structural rules are NWQLib's own design and have no paper source. Each one rejects an invalid or oversized Program, or records a readiness blocker for an unresolved requirement, before any circuit, resource estimate or backend preparation exists.

| Rule | Failure it prevents | Code |
| --- | --- | --- |
| Construction runs the complete structural check | Later code receiving an unchecked Program | `ir.records.Program`, `ir.validation.check_program` |
| Linear register lifetime: Allocate, use, Release, and no live register at a host stage | Use after release, or quantum state crossing a host boundary | `ir.validation._Admission.visit` |
| Coherence epochs advance on measurement, reset, release and new preparation | A coherent-state promise made before a measurement being accepted after it | `ir.validation._Admission.visit`, `ir.validation._Admission.break_epoch` |
| Correlation groups and partner invalidation | A measurement on one register leaving an entangled partner marked coherent | `ir.validation._Admission.connect`, `ir.validation._Admission.invalidate_coherence` |
| Branch join and loop stability | Paths or iterations that disagree on live registers or their states | `ir.validation._Admission.join`, `ir.validation._Admission.visit` |
| Independent batch scope | State or classical results leaking between experiments | `ir.validation._Admission.visit` |
| Unknown values become blockers and false constraints reject the Program | An unbound width, count or constraint read as zero or false | `ir.validation._Admission.expressions`, `ir.validation._Admission.integer` |
| Finite inventory, depth, work and integer limits | Unbounded checking work or memory from caller metadata | `ir.expressions.AdmissionLimits`, `ir.validation._Admission.tick` |
| Point selection keeps global constraints and register layouts | A selected experiment that drops a constraint or a register | `ir.selection.select_experiment` |
