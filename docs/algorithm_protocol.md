# Add a method

A [Method](glossary.md#method) turns a [Problem](glossary.md#problem) into a [Plan](glossary.md#plan) (the [Program](glossary.md#program) and the experiments to run) and turns the observations into a [Result](glossary.md#result). This page states what a Method must provide, its optional hooks, how to register a Method and how to check it with `check-method`. [Run your own circuit](own_circuit.md) shows the smallest Method, which needs only `descriptor`, `plan` and `analyze`. [Compose blocks](blocks.md) shows how to build the subroutines a Program calls, such as PREP and SELECT.

## The reference Method {#the-reference-method}

The examples on this page use NWQLib's reference Hadamard Method, `HadamardPauliExpectation`, an external Method that estimates the normalized expectation of one Pauli term for an `Expectation` Problem with a Hadamard test. It uses the same public operations as the built-in Methods. Its complete implementation is [`tests/_hadamard_method.py`](https://github.com/pnnl/NWQLib/blob/main/tests/_hadamard_method.py), and its registration, which does not import the implementation, is [`tests/_hadamard_method_metadata.py`](https://github.com/pnnl/NWQLib/blob/main/tests/_hadamard_method_metadata.py). Both files are in the source repository, where the test suite uses them, and are not installed with the package.

Put your own Method in an importable module of your package, here called `my_methods`:

```python
from nwqlib import Expectation, plan, prepare, submit
from nwqlib.operators import ingest_pauli
from my_methods import HadamardPauliExpectation

problem = Expectation(
    state=(1., 1j),
    observable=ingest_pauli((("Y", 1.),), num_qubits=1),
)
selected = plan(problem, method=HadamardPauliExpectation(), seed=7)
prepared = prepare(selected)
with prepared.run as run:
    submit(prepared)
    result = run.wait()
    print(result.value)  # approximately one
```

Define a function `case()` that returns a `MethodCase` next to the Method, as the reference Hadamard Method does, and run the complete check on your module:

```sh
python -m nwqlib check-method my_methods:case
```

### What the reference Method builds and checks

The reference Hadamard Method supports one nonzero real Pauli term $A=cP$ and a normalized preparation of the matching dimension. It rejects several terms, unsupported representations and another output before building anything.

Its Program calls four blocks in this order:

1. PREP on the system register
2. H on the ancilla
3. the controlled signed-Pauli SELECT
4. the inverse of H

With the ancilla first in register order, its final Pauli label is `I...IZ`. For $A=cP$, the ancilla mean is $\operatorname{sign}(c) \langle\psi|P|\psi\rangle$, and multiplication by $|c|$ recovers the original normalized expectation. The block functions of `nwqlib.blocks` build the circuits, their control, global phase and restoration. The Method supplies their ordered ports and the scientific interpretation.

Its tests check three answers known independently of the Method:

| State | Observable | Expected value |
| --- | --- | --- |
| $\lvert 0\rangle$ | $Z$ | 1 |
| $\lvert +\rangle$ | $Z$ | 0 |
| $\lvert +i\rangle$ | $Y$ | 1 |

The complex case catches a sign error in $Y$. A negative coefficient tests the controlled phase. Explicit counts with an HZH preparation show a valid alternative choice of block. These checks use at most two qubits, and the Method builds no reference state and solves no eigenproblem. The Method shows how to write a Method and is not a new algorithm.

The reference Hadamard Method returns `NormalizedExpectation` through a small Result subclass whose `.value` has the same output frame (quantity, metric, unit and scope) as that built-in output.

Its Result's [`validate_plan`](#optional-hooks) checks the inputs, the factor $|c|$ that the Plan records as `alpha`, the control, the ancilla wire and the Plan's `reconstruction` field. That field holds the data the Method needs to turn the ancilla mean back into the expectation. Its `validate_data` ties the reported mean to the completed observation. A Result with another scalar value and the same Plan is valid on its own but fails `validate_plan`, and the original observation remains available for reanalysis. These checks neither reconstruct a state nor recompute the quantum experiment.

## Configure the Method {#configuration-and-selected-science}

Configure the Method class as follows:

1. Subclass `nwqlib.algorithms.protocol.Method`, an immutable Record.
2. Declare the constant `descriptor: ClassVar[AlgorithmDescriptor]` and the Method's scientific configuration fields on that class. Required inputs stay required, and schema inspection does not invent values for them.

A descriptor states scope and references. It neither proves scientific applicability nor establishes that a backend supports the Method. Its `method` and `version` identify the implementation that a registration resolves, including the configuration fields that its factory accepts.

Give the descriptor a new `version` when a change renames, removes or reinterprets a configuration field. Registry resolution and the `--version` option of the [command line](cli.md) match the exact pair and never fall back to another version, so a configuration written for one version does not reach the factory of another.

The Method's content hash is part of every Plan it makes, so changing a configuration field gives a new Plan instead of altering an existing one. Execution, analysis and saved archives then use that one Plan without running `plan` again, which keeps each Result and observation tied to the construction it came from.

Tab completion on a Method instance, which reads `dir(method)`, lists the configuration fields, the Record operations such as `revise` and the methods that the Method's own class adds. It leaves out the hooks that the `Method` base class declares, including your overrides of them, so that a user sees the options first. The hooks stay on the class and in `help(MyMethod)`, and the tables of [What every Method provides](#required-hooks) and [Optional hooks](#optional-hooks) list them.

### What every Method provides {#required-hooks}

| Part | What your Method must do |
| --- | --- |
| Planning: `plan(problem, *, output, execution, shots, rng, accuracy=None)` | Return the common Plan, keeping the original Problem, the configured Method, the output and the state of the random-number generator after planning. Raise the errors that the note below the table lists. |
| Construction | Put the Program and its block records in the Plan's `construction`, and attach the in-memory `SelectedBlock` objects and any named in-memory inputs with `Plan._bind`. Resource estimates and circuit building read the same blocks. |
| Analysis: `analyze(plan, data, *, settings)` | Return the scientific Result computed from that Plan and the data it uses. Check `settings` as the note below the table describes. |

**Planning errors.** When an assumption of the Method fails for this input, raise `ApplicabilityError`. For a step over a memory or work limit, raise `ResourceLimitError`. Both come from `nwqlib.algorithms`, and `compare` records each as a row with no Plan. Any other exception, such as a `ValueError` for an invalid option, raises from `compare`.

**Analysis.** The `analyze` hook does not collect observations. `settings` holds the names a caller passes to `result.analyze(...)`. Document the settings that your Method can change after measurement and raise `ValueError` for any other name, so a Method without such settings refuses every non-empty `settings`. NWQLib does not check these names for you. NWQLib attaches the Result to the Plan and the data with `Result._attach`, which calls `validate_plan`, and also accepts a Result already attached to the same Plan and data.

### Optional hooks {#optional-hooks}

Leave out the hooks your Method does not support. Do not add placeholder archive or sampling methods to make capability inspection succeed.

| Hook | What your Method must do |
| --- | --- |
| Error information: `error_model(plan)` | Return the Method's known and unavailable error sources, each with its `ErrorFrame`. The default returns `plan.error_model`. |
| Explicit verification: `verify` | Override it only for supported checks that the caller requests explicitly. Each check's cost is counted where its work runs. |
| Result checks: `validate_plan(self, plan)` and `validate_data(self, data)` on your Result class | Raise `ValueError` when the Result's fields do not follow from its Plan or its data. `Result._attach` calls `validate_plan`, and saving a Result calls `validate_data` before writing. In `validate_plan`, call `_validate_common_plan` first, as the [protected hooks](#supported-protected-extension-hooks) table describes. |
| Saving and loading: `result_type`, `save_archive(plan, files)`, `load_archive(saved, files)` | `result_type` names the Result class. The two hooks save and restore the input data and the in-memory blocks without planning again. `FixedCircuitArchive` provides both for a Plan that its record, built-in inputs, the Method's own Records and NWQLib's blocks describe. [Run your own circuit](own_circuit.md#when-the-archive-hooks-are-required) says when they are needed. |
| Shots from an accuracy request: `sampling_shots(self, problem, *, output, accuracy, execution, shots)` | Return the shot count. It runs before planning. Without it, automatic shot selection is unavailable and `plan(..., accuracy=...)` raises `ApplicabilityError`. Explicitly supplied shots and a Method's own adaptive iteration keep their own rules for the shots they request. |
| Circuit preparation: `prepare(plan, *, run, settings="first")` | The default prepares the first fixed setting, or all fixed settings for `settings="all"`. Override it to prepare the next setting from previous observations. |
| Circuits with shared gates: `row_templates(plan, points)`, `has_row_templates(plan)` | Supply parameterized templates for groups of points with the same readout. Override `has_row_templates` when eligibility depends on the Plan. See [IBM circuit templates](ibm.md#ibm-templates). |
| Adaptive execution: `prepare_all_refusal()` | Override it when your Method chooses later settings from earlier outcomes, as [Adaptive Methods](#adaptive-methods) describes. |
| Resource estimates of adaptive queries: `query_catalog_reason()` | Override it when one experiment of your Plan can serve any number of queries whose parameter values your iteration chooses from earlier outcomes, as [Adaptive Methods](#adaptive-methods) describes. |
| Requested shots of a run: `measurements(plan)` | Override it when your `execute` does not run each point of each experiment once, as [Adaptive Methods](#adaptive-methods) describes. |
| Points and submissions: `validate_point(plan, experiment, values)`, `specialize_experiment(plan, experiment, values)`, `selected_kernels(plan, experiment, program)`, `before_submit(plan, prepared, *, run)` | Override them when your experiments take parameter values per point or your Method must refuse a submission. The defaults accept every point and submission and change nothing. |
| Continuing an interrupted analysis: `recover_analysis` | A separate, explicitly called hook that continues a saved interrupted analysis. It does not resubmit earlier circuits. |

**Points and submissions.** A point is one assignment of values to the Program's parameters, such as one grid value of a `MeasurementBatch` axis. A `SelectedKernel` declares a classical routine that runs in place of a circuit. When one point of an experiment is resolved, three hooks act on it:

- `validate_point` raises for values that break your Method's own relations.
- `specialize_experiment` returns the experiment with its readout fixed from those values and keeps its `name`, `setting`, `batch` and `setting_index`.
- `selected_kernels` returns the point's tuple of `SelectedKernel` records, each the Plan's entry of the same name or a revision of it with the same implementation, inputs and dependencies.

`before_submit` runs before a submission is recorded and raises to refuse it.

### Adaptive Methods {#adaptive-methods}

Methods whose settings are all fixed before running inherit the common preparation and execution. The common preparation and execution prepare and run each experiment once, in Plan order. An experiment whose `MeasurementBatch` has range axes (`RangeAxis`) is prepared and run once for each point of its axes, in increasing axis order with the last axis fastest.

Adaptive Methods advance their iteration state through the same Run. A Method whose iteration chooses later settings from earlier outcomes overrides `prepare_all_refusal` to return why, and what can be prepared instead. `prepare(plan, settings="all")` first calls `method.prepare_all_refusal()`, before a Run exists, and raises `ValueError` with the returned reason when that reason is not `None`, so a refusal leaves no Run folder. Without the override, the inherited preparation would prepare every experiment of the Plan, and every point of its range axes, and count them against the Run's limits, including experiments the iteration never submits.

The Method's `prepare(plan, *, run, settings)` hook receives `settings` on every call. It receives `"all"` for a `settings="all"` request that `prepare_all_refusal` does not refuse. An override of the hook must accept that keyword, and either prepare every setting for `"all"` or have `prepare_all_refusal` refuse it.

Both `nwqlib.estimate(plan)` and `compare` call `method.query_catalog_reason()` to estimate a whole Plan. The default returns `None`, and the estimate adds up the Plan's construction as the workload of a Run.

When one experiment can serve any number of queries whose parameter values the iteration chooses from earlier outcomes, the counts of that construction are not the totals of a Run. Such a Method overrides `query_catalog_reason` to return why, and how to estimate one query. ADAPT-GCiM returns such a reason, as [ADAPT queries](algorithms/gcim_guide.md#adapt-queries) describes.

By returning a reason, the Method states two things:

- Every query it runs is a point of one of the Plan's experiments, bound by `Plan.resolve`.
- The construction of that point keeps the experiment's measurement batch, observation kind and repetitions.

The estimate then reports the counts as follows:

- A count is zero only when no query can contribute to it, for example the shots when every measurement batch of the Plan returns exact readouts, computed without shot sampling, subject to numerical rounding.
- The other counts are unavailable, with the reason, except `root_setting_declarations` and `root_repetitions`, the setting declarations and body repetitions of a `MeasurementBatch` at the root of the Program, which keep their values.
- Each width and byte peak is labelled as a footprint of the experiments.

`plan.measurements`, which `print(plan)` and `nwqlib.estimate(plan)` read, calls `method.measurements(plan)` once per Plan ([Requested shots of a Plan](resources.md#requested-shots-of-a-plan)). The default counts every point of every quantum experiment once, as the default `execute` runs them, with the shots that its readout fixes. A count that the Plan's declarations do not fix is unavailable with the reason, as when `query_catalog_reason` returns one, or when your Method overrides `specialize_experiment` and the Plan has an experiment outside a measurement batch. A Method whose own `execute` measures a different set overrides `measurements` to state what it knows before the run, for example a budget that a pilot and a main stage always spend. Build each count with `nwqlib.resources.records.measurement_count`, which labels it exact, conditional with its premises, or unavailable with its reason, and records whether it covers the whole run, one stage (`stage=`) or each visit (`per_visit=True`). Return a `PlanMeasurements`, and leave its `readouts` at the default, because `plan.measurements` sets them from the readout that each experiment declares. The hook reads only the Plan, and never plans, prepares, runs or draws random numbers.

### Only for reductions during data collection {#reduction-hooks}

A Plan can declare a reduction that NWQLib's shared execution code applies to saved output data, such as a saved simulator state, during data collection, after the backend has returned the data. Such a Method registers its reducer. It adds the reduction allowance only when its reductions count against an explicit work limit of its own.

| Part | What your Method must do |
| --- | --- |
| Reducer registration | Register the reducer by name, as [Reducer registration](#reducer-registration) describes. |
| Reduction allowance (optional): `reduction_allowance(plan, point, *, observation, width, run)` | Run the Method's reduction-workspace check, raising `ValueError` to reject, and return the Method's remaining work allowance as a Python `int`, or `None` when the Method sets no work limit. Without the hook the reductions have no work limit. |

**Reduction allowance.** Preparation calls `reduction_allowance` before any backend work and may call it again on submission and after a reopen, so the hook reads its record of work already used without changing it. With `prepare(plan, settings="all")` each preparation is checked separately, so a cumulative limit subtracts the work of the reductions the Run has already completed. A finite allowance needs a reducer that registers its work.

### Reducer registration {#reducer-registration}

A reducer is registered by name in `core.planning.READOUT_REDUCERS` with its shape function and, when it executes, its execution function. It can also register two more functions:

- a work function, which a Method's finite work allowance needs,
- a workspace function giving the bytes of its main arrays, which the Run checks with the saved states against `simulator_memory_mb` before the backend circuit is prepared.

A reducer included in NWQLib registers itself when its module is imported. That module is listed in `core.planning.BUILTIN_REDUCER_MODULES`, so that a saved record naming the reducer passes its check in a process that has not imported the module (`core.planning.registered_reducer`).

A reducer registered with `receives_context=True` also receives a read-only `ReductionContext` of the [preparation record](glossary.md#preparation-record) that produced the data. The context holds the record's [probability window](backends.md#optimization-level), its [exclusions](glossary.md#roundoff-exclusion) and its qualified state errors.

The record's state-error budget bounds the computed state only up to a common global phase. A saved-state reduction receives this estimate as `state_error` only when its declared outputs are invariant under that phase. The estimate is conditional on a [first-order model of the simulator's own roundoff](ENGINEERING_CONSTANTS.md#probability-windows-of-exact-execution) that covers the target. The estimate also requires the following:

- The operation count must be known.
- Every exclusion must have been assessed and resolved by the reducer's own arithmetic bounds.
- The classical phase correction must also have been assessed.

Phase-defined state uncertainty is unavailable unless a separate phase-error model supplies it, and the context reports that reason.

A classical phase correction multiplies the saved amplitudes by one finite complex phase factor. Its multiplication error and the factor's deviation from unit modulus enter the state-error estimate and probability window used by all code that uses the corrected array.

Checks of projected probabilities can use the modulo-phase estimate even when other diagnostics from the same reducer depend on phase. If the assumptions of that roundoff model remain unavailable, these checks use the propagated probability-window convention and report the original exclusions. The propagated window is also unavailable when the classical phase correction has not been assessed.

The context gives three values:

- `state_error`: the modulo-phase estimate for a reducer registered with `phase_invariant=True`, and None with a `state_error_reason` for any other reducer.
- `modulo_phase_state_error`: the modulo-phase estimate, for every reducer.
- `probability_window`: the preparation record's window propagated through the classical phase correction, or None when the backend did not assess that correction.

The registration field `state_error_resolutions`, empty by default, names the exclusion labels of the preparation record whose effects are bounded by the reducer's own arithmetic. The context's state errors are computed with those labels resolved.

A Method that saves the reducer's statistics in its results, or checks them again, must pass the same labels to the preparation record's `saved_state_error` and use its `saved_state_probability_window`, so that data collection, saving and any later check use the same resolved labels.

### What the shared code keeps {#what-the-shared-code-keeps}

An external Method needs no change to NWQLib's shared code. It uses NWQLib's counting of backend work, its run logs and its data transfer to and from backends. Input conversion and circuit building keep their own size limits, and the Run's limits bound the total data collected and saved. An unknown SDK cost stays unknown.

## Register a Method {#explicit-trusted-registration}

`AlgorithmRegistry()` starts empty. `builtin_registrations()` reads the built-in Method types and descriptors from the same table as the names NWQLib exports. It can import built-in configuration modules, but it constructs no Method, does no planning and imports no quantum SDK. Listing the built-in Methods can therefore load NumPy, SciPy and configuration dependencies, which has an import cost. `options_schema(registration)` reads the configured Method's `model_json_schema()`.

A `Registration` contains an exact [Source](glossary.md#source), a trusted `module:attribute` factory (the function or class that constructs the Method), and optionally an already known descriptor and Method type. Listing registrations does not run a factory. Declare the registration in a module that does not import the Method implementation, as `tests/_hadamard_method_metadata.py` does.

For example, with a module `my_methods_metadata` whose factory is `my_methods:HadamardPauliExpectation`:

```python
from nwqlib.algorithms.registry import AlgorithmRegistry
from my_methods_metadata import REGISTRATION

registry = AlgorithmRegistry((REGISTRATION,))
print(registry.discover())  # my_methods remains unloaded

method = registry.resolve(REGISTRATION.source, prep_choice="native")
```

`resolve` calls only that factory, with the supplied configuration. `expected_type=MyMethod` optionally checks that the Method is an instance of the caller's type and returns it with that type. `direct_method(instance)` checks a Method you already constructed, without a factory. No cache reuses an earlier configuration.

`third_party_registrations()` lists installed `nwqlib.algorithms` entry points named `method@version`. It reads metadata without loading entry-point code. Unknown external descriptors and schemas remain unknown. Duplicate versions are rejected, and a missing version does not fall back to another. Discovery is explicit, and listing the built-in Methods does not discover installed extensions.

Factories and Method hooks are trusted Python code and run without a security sandbox. A saved Source is lookup data, never an import instruction. Resolution requires an exact registration in the current process, including where the Method came from. Loading the saved Result of an external Method requires `load_result(path, method=MyMethod)`, and strings in an archive cannot cause an arbitrary module to be loaded.

## Check a Method with an author case {#author-cases-and-their-limits}

`MethodCase` holds the Method and Problem, an optional output, the execution, shots and seed, and three callbacks:

- `evaluate(plan)` runs the declared, bounded data collection through `prepare` and `submit`, or analyzes data you supply, and returns the Result attached to that Plan.
- `accepts(result)` checks a scientific relation that is expected independently of the Method.
- `invalid_result(result)` changes a scientific field while keeping the Result's concrete type and Plan content hash. The changed Result must remain valid on its own. `check_method` then requires your Result's `validate_plan` to reject it, so a Result class that keeps the base `validate_plan`, which compares only content hashes, fails the check.

`check_method` runs planning and the supplied evaluation, checks the expected relation and the Method's error information, and saves and reopens one temporary Result archive, loading the external Method explicitly. The usual archive byte limits apply.

The check adds no reference solve, array reconstruction or verification campaign of its own. The round-trip comparison uses the saved scientific records and their content hashes, not the Python identity of reopened circuit objects. The `accepts` callback alone checks the independent relation, including the meaning of arrays when relevant.

A test-only identity case uses the built-in Expectation Method and the relation $\langle\psi|2I|\psi\rangle/\langle\psi|\psi\rangle=2$, without running circuits. With this case, `check_method` fails in each of these situations:

- The expected relation is false.
- `invalid_result` leaves the scientific fields of the Result unchanged.
- `validate_plan` is replaced by one that accepts every Result.

`CONFORMANT`, the status that [`check-method`](cli.md#check-an-explicitly-selected-method) prints, means this one case passed. It does not certify other callbacks, other inputs, physical accuracy, provider support or general execution cost. Use a case whose cost and independent expected relation you understand.

## API reference

<a id="api-owners"></a>The API entries for `MethodCase`, `check_method`, `AlgorithmRegistry` and `Registration` are in [Extending NWQLib](api/extending.md):

- <a id="nwqlib.algorithms.authoring.MethodCase"></a>[`MethodCase`][nwqlib.algorithms.authoring.MethodCase]
- <a id="nwqlib.algorithms.authoring.check_method"></a>[`check_method`][nwqlib.algorithms.authoring.check_method]
- <a id="nwqlib.algorithms.registry.AlgorithmRegistry"></a>[`AlgorithmRegistry`][nwqlib.algorithms.registry.AlgorithmRegistry]
- <a id="nwqlib.algorithms.registry.AlgorithmRegistry.discover"></a>[`AlgorithmRegistry.discover`][nwqlib.algorithms.registry.AlgorithmRegistry.discover]
- <a id="nwqlib.algorithms.registry.AlgorithmRegistry.resolve"></a>[`AlgorithmRegistry.resolve`][nwqlib.algorithms.registry.AlgorithmRegistry.resolve]
- <a id="nwqlib.algorithms.registry.Registration"></a>[`Registration`][nwqlib.algorithms.registry.Registration]

## Supported protected extension hooks

These names start with an underscore but are supported for Method and Result implementations. They attach and check the Plan's construction and Result. Calling them does not run a second computation and does not permit a different saved format.

| Hook | What your implementation must do |
| --- | --- |
| `Plan._bind(self, *, blocks=(), **native)` | Attach the in-memory block objects and named in-memory inputs once, and return that Plan. On loading, attach the same objects again instead of planning again. |
| `Result._attach(self, plan, data)` | Attach the original Plan and RunData after checking content hashes, observation membership and `validate_plan`. It returns the same Result and refuses to attach it to another Plan or other data. |
| `Result._validate_common_plan(self, plan, plan_type)` | Call it from a concrete `validate_plan` to check the exact Plan type, the Plan's content hash and the recorded Method, then check the Method-specific scientific relation. |
| `Result._summary_lines(self)` | Return a finite sequence of readable lines from existing scalar fields. It must not collect data, solve a reference problem, write arrays or reanalyze. |
| `_plan_summary_lines(self)` on a Plan's `reconstruction` record | Optional. Return a finite sequence of readable lines from the record's fields, which `print(plan)` adds after its first line. It has the same limits as `Result._summary_lines`. |

A Method that can be saved defines `result_type`, `save_archive(plan, files)` and `load_archive(saved, files)`. The base Method class provides no archive hooks. `FixedCircuitArchive` from `nwqlib.algorithms.authoring` provides both hooks when it comes first in the Method's bases. It covers a Plan whose Problem and output are built-in kinds or the Method's own Records, named in the class attributes `problem_type` and `output_type`, whose `reconstruction` is `None` or a Record named in `reconstruction_type`, and whose blocks `write_blocks` saves, bound one per selected definition of the construction in the same order. A block encoding from `select_block_encoding` is not among those blocks, and `ConstrainedOptimization` is not among the built-in Problems that it rebuilds. The SymPy objective and variables of an `Optimization` are saved and read back as SymPy expressions, so the Method's `analyze` can evaluate the objective of a reopened Plan. The reference Hadamard Method and the [GHZ example](own_circuit.md#when-the-archive-hooks-are-required) use it. Before it writes a file, it refuses with `TypeError` a Plan outside that scope, such as one with an operator or state input inside the Method's own Records or fields, for example a `StateData` initial state, or with inputs bound by `plan._bind(**native)`. It also refuses a Record, such as a `Source`, held in a field declared with `Any` or `object` in the Method or its own Records, because loading would rebuild it as a plain dict and change the Plan's content hash. Declaring the field with the Record type, as in `dict[str, Source]`, keeps the Record.

For a custom Method, including a subclass of a built-in Method, saving a Result or publishing it in a Run with a directory reconstructs the Result once in memory to check its fields. Give nested records explicit types. A `StateData` field in a Result would save only a description of the state, even inside a dataclass or Pydantic model. To recover a small vector, save its components in a field of type `tuple[complex, ...]`. If the Result cannot be reconstructed, saving raises `TypeError`. A Run with a directory still holds the measurements that it collected.

A Method outside that scope writes the two hooks itself. The `files` argument is an `ArchiveFiles` object, not a filename. Save the Plan description with `plan.to_record()`. `files.read_plan` rebuilds the Plan from that record, the input, output and block readers restore the in-memory objects, and `load_archive` attaches them with `plan._bind`. `files.read_problem` and `files.read_output` rebuild only the built-in Problem and output kinds. A Method's own Records are rebuilt from their saved fields with `model_validate`, and an operator or state input inside them is saved with `files.write_operator` or `files.write_state` and read back with the matching reader. `write_blocks` and `read_blocks` from `nwqlib.blocks` save and restore the blocks of the block functions they support, which do not include `select_block_encoding`.

Each file write counts against the archive's byte limits. Use the `ArchiveFiles` object you receive rather than writing files by other means.

A loader that caches data must register every file it depends on with `files.read_path(name)` during restore, including files whose contents are read later. Registration reads only file metadata, raises for a missing file and does not scan the contents. Reopening a Run protects the registered files before it removes the cache files with the reserved `.nwqlib-cache-` prefix that the run log does not reference.
