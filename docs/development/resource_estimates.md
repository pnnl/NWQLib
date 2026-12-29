# Resource estimation from a circuit description {#resource-estimate-bookkeeping}

Trace a planned resource count from the selected [Program](../glossary.md#program) through its blocks and repetitions. The estimate describes a construction before execution. For the work a Run has already submitted or set aside, see [execution accounting](execution.md#execution-accounting).

## Estimate a construction directly

`nwqlib.resources.estimate` takes a `SelectedConstruction`, the backend-independent Program and chosen definitions that logical lowering accepts, and returns a `WorkloadEstimate`. It never reads native inputs, builds a circuit, transpiles, calls a backend or chooses another recipe. The following example estimates the HZH preparation of `|1>` that `plan` chooses for an `ExpectationMethod` configured with `prep_choice="hzh"`. The default X recipe has one operation. The [block guide](../blocks.md) describes both recipes.

```python
from nwqlib import Expectation, plan
from nwqlib.algorithms import ExpectationMethod
from nwqlib.operators import ingest_pauli
from nwqlib.problems import ingest_occupation
from nwqlib.resources import WorkloadEstimate, estimate

problem = Expectation(
    state=ingest_occupation("1", num_qubits=1),
    observable=ingest_pauli((("Z", 1.0),), num_qubits=1),
)
selected = plan(
    problem, method=ExpectationMethod(prep_choice="hzh"), seed=7
)
workload = estimate(selected.construction)
operations = workload.quantity("operations")
assert operations.fact.value.numerator == 3
assert operations.lifecycle == "planned"
restored = WorkloadEstimate.model_validate_json(workload.model_dump_json())
```

Load resource records through their current concrete classes, as in the last line. Their serialized schema version and identifier describe the supplied construction and quantities. The compact JSON keeps every fact and content hash.

## Evidence of each count

The evidence for each cost rule (`ResourceLaw`, a formula that gives the count of one metric) is kept in the estimate's shared source table. The evidence statuses follow these rules:

- Arithmetic on counts produces a derived fact with declared evidence (status `"declared"`). It never produces witnessed evidence (status `"witnessed"`), which names the record of the computation that produced the value, such as a preparation record of a built circuit or an execution record.
- A user's assertion remains an assertion.
- A value extrapolated from observed source data becomes an empirical prediction even when another summand is asserted.

The separate `derivation_sources` references identify the evidence used for the value, and `sources` also keeps supporting evidence from conformance checks. A literal count of one X gate therefore stays exact when an overlapping upper-bound cost rule is also checked against it. An estimated zero cost remains an estimate after a positive number of repetitions, while an exact multiplicity of zero removes even body work whose cost is unavailable.

Every quantity that `estimate` returns has lifecycle `"planned"`. Each resource quantity is identified by its metric, basis and source, so an upper bound on native CX gates stays planned and keeps its original source. A resource quantity does not imply a planning, preparation or execution stage.

Counts of compiled circuits, submitted or observed work, and projections of physical error correction, magic-state factories or routing are not part of this estimate and come from later steps.

## Counting rules for selected blocks

A `SelectedDefinition` may contain several cost rules (`ResourceLaw`) for one metric, for example one for each combination of control and adjoint flags, provided that at most one of them applies to a given call and resource context. A cost rule applies only when it matches all of these:

- the chosen control and adjoint flags,
- the concrete cost and call bindings,
- the metric basis,
- the precision,
- the synthesis choice.

Through `unbound_parameters`, a cost rule can explicitly cover the whole accepted domain of named formal parameters, and every other argument must still match its fixed bindings. An empty `unbound_parameters` keeps matching at exactly one point. The covered names must be declared, distinct and disjoint from the fixed bindings. Coverage alone supplies no scientific proof.

A call for which two cost rules of the same metric apply is rejected. Each applicable cost rule supplies its metric, and a metric that no cost rule supplies is counted from the definition's ordered primitive recipe. When the primitives also determine exactly a metric that a cost rule supplies, that exact count is kept and checked against the declared exact value or bound.

Literal recipes are checked once per bounded context of the chosen definition even when cost rules supply all metrics. A definition described only by cost rules or by a native summary needs no traversal of a decomposition. Agreement of these scalar counts does not prove the chosen quantum action, and it does not turn source evidence into evidence witnessed by a preparation record of a built circuit.

The finite native CX adapters recognize the exact registered content hashes of the chosen block implementations for direct PREP, signed Pauli SELECT and Pauli readout. They reuse the registered CX bounds of those implementations (the functions that `cost_law` names), including outer-control rotations, sign diagonals and phases, and reject excessive integer growth before a shift or multiplication. Product PREP keeps its $q$ single-qubit component calls through `preparation_components` and does not receive the generic bound for a $q$-qubit vector. An upper bound on CX gates supplies no missing T, rotation, depth or workspace facts.

Bases are `selected_logical`, `cx`, `clifford_t` and `toffoli`. T, Toffoli, CCZ, arbitrary-rotation, logical-depth, T-depth and non-Clifford-depth metrics are canonical. A Toffoli count and a T decomposition are alternative bases, and no count is converted automatically from one to the other or added across them. Unknown rotation precision or missing synthesis cannot imply a fixed T count. Cost rules for fault-tolerant bases can describe a conditional estimate without an executable block.

The executable primitive gates are X, H, Z, S-adjoint, CX, multi-controlled Z and global phase. Control acts on each primitive, including global phase. Primitive arity and the concrete target widths of the chosen definitions are checked before counting.

An effective one-qubit phase whose conventional value is 0, $\pm\pi/2$, $\pm\pi$, $\pm 3\pi/2$ or $\pm 2\pi$ is classified as Clifford, and $\pm\pi/4$ is the T or T-inverse phase. These comparisons are exact, so an arbitrary angle close to one of these values is not rounded to it. In particular, controlled PREP of [i,0] is S on its control, with zero non-Clifford depth.

## Composition, repetition and branches

Sequence and ordered primitive recipes are serial. `Parallel` is an explicit join of direct declared unitary/preserve calls on disjoint whole registers. It sums work and takes the maximum depth. Shared-wire calls and nonunitary effects are rejected by the Program check. Logical lowering rejects `Parallel`. Resource estimation does not imply a parallel compiler implementation.

Repeat multiplies work without expansion. The [fold](../glossary.md#fold) is the computation of resource counts from a Program's calls, using their cost rules, primitive recipes and registered CX bounds, without building circuits (`resources/fold.py`). The fold computes one result per context of a chosen definition and its call bindings and one per context of graph and register lifetimes, within the Program's existing work and integer limits. It keeps each result for reuse, except the result of a node that the walk provably reaches once: the root, and a node whose only reference comes from such a node that visits it once, as the body of a one-setting measurement batch does. A measurement batch visits its body once per setting, so the body of a batch with several settings keeps its result. `evaluated_contexts` counts the contexts computed, whether or not their results are kept. The context fixes the basis, precision and synthesis, and the content hash of the chosen definition fixes control, adjoint and recipe. There is no persistent global cache.

Expression definitions reuse the bounded syntax tree of Constant, ParameterRef, add, multiply, ceildiv, min, max and comparison nodes with local references. JSON does not expand shared expressions. Arbitrary parsing, symbolic expansion, general range summation and automatic simplification are not supported. This subset uses exact integer arithmetic and binary64 real arithmetic, which can round, without a separate SymPy engine.

When the fold enters a Program or the metadata of a chosen definition or context, it reserves room for a collection's children before pushing them on the traversal stack, so a rejected collection cannot first create a copy of its references that exceeds the limit. This limit bounds the graph traversal and does not bound memory use or CPU time.

A branch contributes, for each metric, the maximum over its alternatives, with upper-bound scope, and a metric with the same exact value on every alternative stays exact. No branch probability or model of the expected number of rounds is inferred. The cost of an adaptive body is known only when an explicit `resource_envelope` asserts a bound per round that holds uniformly over the history, and otherwise it remains unknown. The work and workspace of the adaptive policy remain separate missing costs.

Each setting of a `MeasurementBatch` starts with [empty wire and classical scope](program_checks.md#generic-independent-measurement-experiments). The resource calculation makes no assumption of statistical independence. An explicit `repetitions` multiplies the body work, and without it the repeated work remains unknown. A terminal batch's `observation_kind` is `counts`, `pauli_expectation`, `probabilities`, `estimated_observable`, `trajectory`, or unknown (`None`). `estimated_observable` leaves shots unknown because the provider chooses them.

An outer batch repeats its descendants and must have kind `None`. Its summed depths are an upper bound for running the whole workload serially. This schedule implies no dependency between settings and gives no depth for an individual circuit.

Costs and repetitions that depend on a batch axis stay unknown, because their total is a sum over the axis range, and the scalar expressions supported here exclude such range sums. Costs that do not depend on the axis are multiplied by its number of settings, computed from the compact axis description.

## Trajectory readout items and bytes

For one declared trajectory, `N_items = sum_k L_k`. The points contribute these items:

- A Pauli point contributes its number of distinct requested labels.
- A probability marginal on $q_k$ chosen wires contributes $2^{q_k}$ logical outcomes regardless of how many entries its sparse saved array eventually holds.
- An amplitude point contributes the dimension of its selected output declaration.
- A reduction contributes the output cardinality computed by its registered shape function from the validated parameters.
- Two distinct views at one boundary contribute both payloads.

Positions are neither repetitions nor shots. An empty request is algebraic work with no measurement. `readout_shape` and `readout_bytes` use the same declared points as this count (`core/planning.py::point_items`).

The saved data set aside for a trajectory is the sum of its point declarations, fixed observation headers and value payloads, and the complete trajectory declaration is counted once, in its preparation record (`_prepared_execution.trajectory_reservation`). Before native preparation, the Run sums the amounts set aside for the points, each according to its representation (`_prepared_execution._admit_readout`):

- A dense or adaptively sparse probability array sets aside $8\cdot 2^{q_k}$ bytes.
- Pauli values set aside the JSON size of their prototype.
- Amplitude arrays set aside their binary payload.
- A reduction sets aside the JSON size of its registered output components (`ReducedValues`).

The fixed header of a probability point covers its array manifests, scalar summaries, the growth of its saved-array rows and its payload-reference rows at their largest valid encoding. Each point's job text and any bytes beyond that bound are counted when the outcome is saved. An unsupported reduction or a reduction with unresolved output shape fails before native preparation. The data set aside for saving and the working memory of the execution are checked separately.

## Register lifetimes and workspace

Register `location` and `role` specify, per location, the logical width of system, clean and dirty qubits. Allocate, Release and reuse determine the peaks. Quantum width is not converted into statevector bytes or into wires of a compiled circuit. Declared additional quantum workspace is included, and unknown clean or dirty requirements stay unknown.

Classical registers remain live from their definition until the experiment ends. Outputs of a branch, or of a loop that may run zero times, may or may not be live and contribute a conservative storage bound. A guaranteed positive direct symbolic Repeat exports the same availability as IR.

An empty Reset has no events or depth layer. A nonempty Reset has one layer. For a valid unresolved width that may be zero, its depth remains the symbolic min(1,width). Measure keeps its check that the result width is positive.

The fold of quantum register lifetimes keeps running sums of widths by role and location. Unresolved widths keep the multiplicities of their expressions, so Release removes the register's formal contribution without symbolic subtraction. Wire membership and equal lifetimes across branches and loops belong to the Program check. The fold does not copy the complete set of live wires at every Allocate or Release. One hundred one-bit registers therefore need only a compact running subtotal, and symbolic peaks keep their binding context.

The `Workspace` entries of a chosen definition give the bytes that one call needs at the same time. Parallel calls sum them per location, and serial calls reuse them. `ResourceContext.resident` holds the declared input, analysis, I/O, materialization or stored (`purpose="stored"`) payloads that stay in memory for the whole workload. The fold allocates no entry. Missing block workspace or classical-stage workspace stays unknown. The estimate does not combine device capacities or claim feasibility. An 8 GiB device cannot host a declared 10 GiB peak merely because a second 8 GiB device exists.

## Reachable definitions and the estimator's own work

`defined_selections` lists the identifiers of the chosen definitions that may be reached, excluding those under a Repeat or measurement batch known to run zero times. Its upper subtotal of construction work covers these distinct declarations. The list is distinct from the native definitions that lowering built, which its preparation record lists, from dynamic construction replay and from the hidden cache of base gates. `work_units` ([work units](../glossary.md#work-units)) and `evaluated_contexts` report the fold's own bounded operation counts, which are neither CPU time nor measured memory. The fold's work limit grows in proportion to the Program's own checking work, as described in the engineering constants.

## Pauli-mask storage example

A metadata-only case with $q=60$ and $M=10^6$ (`tests/test_resource_fold.py::test_metadata_only_law_and_current_mask_storage`) declares the current raw storage of Pauli masks as two uint64 words and a complex128 coefficient per term, 32,000,000 bytes in total. It reads no payload. The figure excludes the workspace for merging terms, indices, copies and Python object overhead, and it does not measure the cost or throughput of reading the input.

## Value domains

Concrete resource quantities are real and nonnegative. Exact cardinalities are integral. Exact `expected_operations` and estimated or upper-bound resource values may be fractional. These restrictions belong to resources, while generic `Fact` values remain usable for signed and complex quantities.
