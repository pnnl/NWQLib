# Plan, compare and solve

Compare several Methods on one scientific problem, first by their costs before anything runs and then by their answers. A Problem holds the physical input, and a configured Method chooses the numerical approximation and the circuits. `plan` returns that choice as a [`Plan`](glossary.md#plan), and `solve` executes it and returns the Method's Result. To solve a single problem, start with [Install and first result](quickstart.md). [Choose a problem and output](problems.md) lists the Problems and what each output means.

## Compare configured methods

`compare` plans each Method for the same Problem, whose inputs are checked once when the Problem is built, and estimates the resources of each Plan without running any circuit. The Hamiltonian below is a two-qubit transverse-field Ising model, given as a Qiskit `SparsePauliOp`:

```python
import nwqlib
from nwqlib.algorithms import FixedGCIM, Lanczos
from qiskit.quantum_info import SparsePauliOp

H = SparsePauliOp.from_list([("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)])
problem = nwqlib.Eigenproblem(A=H)
comparison = nwqlib.compare(
    problem,
    methods=(
        Lanczos(initial_state=[1, 0, 0, 0], krylov_dimension=2),
        FixedGCIM(basis=([1, 0, 0, 0], [0, 1, 1, 0], [0, 0, 0, 1])),
    ),
    seed=7,
)
for row in comparison.rows:
    print(row.method.descriptor.method, row.reason or "planned")
    if row.plan is not None:
        print(row.estimate.quantity("logical_width", location="logical_device"))
```

```text
chebyshev_lanczos planned
logical_width at logical_device: 4 count [exact]
  basis=selected_logical; lifecycle=planned; population=simultaneous live footprint
fixed_gcim planned
logical_width at logical_device: 3 count [exact]
  basis=selected_logical; lifecycle=planned; population=simultaneous live footprint
```

`logical_width` is the peak number of logical qubits in use at once. The indented line gives the gate basis of the count, the workflow stage and what exactly is counted, as [Read the labels](resources.md#meaning-of-each-quantity) explains. `row.estimate.quantities` lists every count of the row's circuit description, and `row.estimate.measurements` holds the shots and measurement visits that one complete run of its Plan requests ([Requested shots of a Plan](resources.md#requested-shots-of-a-plan)). An unavailable count carries its reason and is distinct from zero ([Estimate resources](resources.md)).

A Method you write goes into `methods` beside the built-in ones and is compared in the same way ([Run your own circuit](own_circuit.md), [Add a method](algorithm_protocol.md)).

### Rows without a Plan

`compare` gives a row without a `Plan` in these cases:

| When | The row has | Solving the row raises |
| --- | --- | --- |
| The Method does not support the problem | a `reason` | `ApplicabilityError` |
| The Method's planning stops at a memory or work limit, whether the default physical memory, a default cap or a limit you set | `resource_limited=True` and a `reason` that states what the step needs | `ResourceLimitError`, which is a `ValueError` |

Given a Problem, `plan` and `solve` raise the same exception directly. When planning stops at a limit, the other rows keep their Plans. A limit therefore decides whether a row has a Plan and does not change which Methods are compared. A row with `resource_limited=True` shows where planning stopped. Planning with a higher limit can still be refused, and the assumptions checked later have not been checked.

An invalid input or option raises an error from `compare`. A numerical or accuracy failure in planning also raises an error from `compare`, and the comparison then returns no rows. One such failure is a phase synthesis of LCHS (linear combination of Hamiltonian simulation) that fails its residual test at a length its own rule calls sufficient. QLS (quantum linear system solver) computes its phases when a Run prepares its first circuit, so its phase synthesis cannot fail in `compare` ([Phase synthesis in a Run](algorithms/qls_guide.md#phase-synthesis-in-a-run)).

### Order of the rows

`compare` returns one row per Method, in the order given. To compare different shot counts, make a Plan with `nwqlib.plan(..., shots=...)` for each count and call `nwqlib.estimate(plan)` on each one.

For sampled Plans, check the [schedule condition](resources.md#peaks-and-the-serial-schedule) on `logical_width`. If the circuit executions of each measurement batch run one after another, pass `context=ResourceContext(batch_schedule="serial")` to `estimate` or `compare`, importing `ResourceContext` from `nwqlib.resources`.

## Solve the compared rows {#execute-the-selected-row}

Solve each planned row and print its energy beside the exact smallest eigenvalue from NumPy:

```python
import numpy as np

exact = np.linalg.eigvalsh(H.to_matrix())[0]
for row in comparison.rows:
    if row.plan is not None:
        result = nwqlib.solve(row)
        name = row.method.descriptor.method
        print(f"{name:18} {result.eigenvalue: .6f}  exact {exact: .6f}")
```

```text
chebyshev_lanczos  -1.224745  exact -1.414214
fixed_gcim         -1.414214  exact -1.414214
```

Both rows ran on the local Aer statevector simulator with exact readout, the default described in [exact and sampled execution](#exact-and-sampled-execution). In exact readout the simulator computes probabilities, Pauli expectation values or amplitudes without shot sampling, subject to numerical rounding. The Lanczos result is a projected estimate from the Krylov space of `krylov_dimension=2`, and it is not claimed to be the ground energy ([Chebyshev Lanczos](algorithms/lanczos.md)). Lanczos with `krylov_dimension=3` returns -1.414214 for this Hamiltonian.

When the supplied preparations miss the ground state, a projected energy from Lanczos or GCiM (generator coordinate inspired method), or an eigencomponent energy estimated by QPE (quantum phase estimation), can differ from the smallest eigenvalue. A QPE estimate refers to the eigenstates that its preparation overlaps, so it is not automatically the ground energy. Equal construction tolerances or exact readouts do not make two methods equally accurate, and they do not rank the methods.

The eigenvalue notebook (`examples/gcim_lanczos_qpe_eigenvalue_intro.ipynb`, see [Examples](examples.md)) applies ADAPT-GCiM, Lanczos and QCELS to the Hamiltonian of a stretched H4 chain and compares their energies with the exact FCI reference.

To solve one row, select it by index, as in `nwqlib.solve(comparison.select(1))`. `select` returns the row unchanged. Both `prepare` and `solve` use the original Plan. The backend must support its instructions and readout.

`solve` also accepts a Problem with a Method, or an existing `Plan`. For direct control of execution, use `prepare`, `submit` and `Run.wait`. [Run on a backend](prepared_execution.md) explains asynchronous execution, pending work and repeated submissions. Adaptive methods make their later decisions and measurements within the same Run.

## Exact and sampled execution {#exact-and-sampled-execution}

Pass `execution` and `shots` to `plan` or `compare`, or to `solve` with a Problem. A `Plan` or comparison row already fixes the execution mode and the sampling rule. Changing either requires a new Plan.

`execution="quantum"`, the default, runs the Method's circuits. `execution="classical"` evaluates the Method's numerical model on the classical computer, without circuits.

The Method determines how to count `shots`. Passing the same `shots=N` to two Methods can give different total costs.

| Measurement | What `shots=N` requests |
| --- | --- |
| [Grouped Pauli expectation](algorithms/expectation.md) | N shots per qubit-wise commuting group |
| [Sampled SPE or RFE](algorithms/qpe_guide.md#scientific-choices-and-actual-cost) | N shots per draw of a power and quadrature. A setting drawn three times receives 3N shots in one measurement. |
| [Guided QSCI](algorithms/qsci_guide.md#guided-ground-state) | N shots in total across the generated circuits, with N at least 4 |
| [`QSCI.from_preparations`](algorithms/qsci_guide.md#prepare-the-states-to-measure) | N shots for each supplied preparation, including repeated ones |
| [Sampled LCHS branch pairs](algorithms/lchs_evolution.md#sampled-branch-pairs) when the state evolves | N shots in total, split into `N / repeats` rows with `SampledPairs.repeats` shots each. N must be divisible by `repeats`. |
| [ADAPT with `PencilSampling`](algorithms/gcim_measurements.md#pilot-and-main-stages-in-adapt) | N shots per setting during basis growth. The final basis has a separate `PencilSampling.total_shots` budget. |

To compare the shots that different Plans request, read `plan.measurements.requested_shots`, which `print(plan)` of a quantum Plan shows as `requested_shots` ([Requested shots of a Plan](resources.md#requested-shots-of-a-plan)). For example, with `shots=8`, guided QSCI distributes eight shots over its circuits. The same request with four supplied preparations uses 32 shots. [Analyzing existing counts](algorithms/qsci_guide.md#analyze-counts-measured-elsewhere) uses no new shots.

Omitting `shots` leaves the choice to the Method. Many methods default to exact readout on a simulator. Quantum QSCI requires a shot count, and [random-walk phase estimation](algorithms/qpe.md) uses one shot per quantum update. With [`SensitivitySampling` for Lanczos](algorithms/lanczos_guide.md#allocate-shots-by-sensitivity) or [`PencilSampling` for `FixedGCIM` or QFD](algorithms/gcim_measurements.md#pilot-and-main-shot-allocation), omit `shots` and set `total_shots` in the sampling options. The pilot measurements determine the main stage's allocation.

`plan.shots` keeps the `shots` value in the Method's convention, and alone it does not tell you whether a Plan samples. A guided QSCI Plan, and a Lanczos, FixedGCIM or QFD Plan with a pilot and a main stage, record `None` there and still measure counts. `plan.measurements.readouts` gives the kinds of readout of the visits, and the first line of `print(plan)` starts its counts with `readout=exact simulator` when some visits are exact readouts ([Requested shots of a Plan](resources.md#requested-shots-of-a-plan)).

A provider estimate, such as the result of a provider's Estimator primitive, has its own precision. NWQLib does not count the raw shots behind it against the Run's shot limit.

### Exact simulation, preparation records and roundoff

In exact readout the simulator computes the requested quantities without shot sampling, subject to numerical rounding. A single trajectory can evaluate several observables that share one coherent circuit prefix. The Plan declares where each observation is taken, its labels or marginals, and any readout views. A readout view is a basis change for an intermediate readout that is undone afterward. Several non-destructive observations can belong to one experiment. After each intermediate readout view, the simulator restores the ideal state before the evolution continues. With finite shots, every shot of a setting starts from a fresh state preparation.

The [preparation record](glossary.md#preparation-record), which the Run keeps for each prepared circuit or classical computation, counts every executed operation, including readout basis rotations and their inverses. The Run checks the size of the complete readout data before submission. Readout values from one circuit execution share the preparation record of that execution.

An exact probability or Pauli expectation may exceed its unit bound only within a binary64 roundoff window. The window is computed from the record's operation count and the full register width. It does not bound the effect of anything that the record lists as an exclusion, such as a supplied matrix instruction, a non-default compiler optimization level or an unchecked simulator version ([Readout tolerance branches](error_evidence.md#readout-tolerance-branches)).

### Readouts that a backend must support

To execute a Plan, a backend must support every readout that the Plan schedules. A [trajectory readout](backends.md#trajectory-readout) reads several points of one circuit's evolution in one simulation. A reduction of the state is a value that a function registered with NWQLib by name (a reducer) computes from the simulated state at a point. The supported readouts differ by simulator:

- In one trajectory, Aer's exact statevector target supports Pauli, probability and amplitude readouts at these points, readout views, and reductions of the state.
- NWQ-Sim CPU statevector, including its Slurm adapter, supports Pauli and probability points and such reductions, with readout views at Pauli and probability points. Its intermediate reductions must be phase invariant, and amplitude output uses a separate experiment with a single observation point at its end ([NWQ-Sim readouts](nwqsim.md#routes-and-readouts)).

If a target does not declare a readout capability that the trajectory needs, NWQLib rejects that trajectory before building or running its circuit.

## Interpret and save the Result

A Result holds the Method's scientific quantities, its `Plan` and the `RunData` of its execution. The observations, preparation records, saved arrays and trace events in `RunData` record what ran. A scalar output does not mean that a full state was computed or saved. `result.report()` reads only what the Result holds, including the error bounds attached to it, and runs no reference solve, check or measurement. A Result can hold an accurate projected value and still not show that the value is the ground energy, or what its total accuracy is.

`print(result)` reads only records the Result already holds. Its output runs in this order:

1. The first lines give the scientific value and what it means, for example that a Ritz value is not a ground-state proof and that a QHD (quantum Hamiltonian descent) candidate is not a global optimum. A QPE Result also describes its estimator and prepared samples there. Array outputs show at most eight elements that are already in memory, and larger or unloaded arrays show their shape, their normalization and phase convention, and their units.
2. The next lines give the Method and the execution mode, the backend target of the first prepared circuit, how many of the collected observation records the Result used (printed as `data: k/n chunks used`), and the number of attempts, with any whose outcome is uncertain and any failed classical computations (printed as `failed host invocations`). When `run.change_container` moved an IBM Run to another Batch or Session, one more line says so and points to `data.trace.container_changes`, because jobs before and after the change can have run under different device conditions ([Continue in another Batch or Session](ibm.md#continue-in-another-batch-or-session)).
3. The last line always says `accuracy not assessed`, because a Result stores no assessment and only an explicit `assess` call compares it with an accuracy criterion.

[`result.report()`](api/workflow.md#nwqlib.core.analysis.Result.report) returns the same summary with the Plan, the Result and its run records as a dictionary.

```python
result.save("compared-gcim-result")
restored = nwqlib.load_result("compared-gcim-result")
print(restored.eigenvalue)  # -1.414213562373095
```

[Save, load and reanalyze results](saved_evidence.md) covers saved Results and reanalysis. [Continue an interrupted run](run_archives.md) covers continuing a Run with its inputs and iteration state. To load the saved data of a Method you wrote, pass that Method, as in `nwqlib.load_result(path, method=MyMethod)`.

## Estimate or verify {#estimate-rank-or-verify}

| Goal | Operation | Guide |
| --- | --- | --- |
| Estimate the cost of an existing `Plan` | `nwqlib.estimate(plan)` | [Estimate resources](resources.md) |
| Check a named scientific relation using the data the Result holds | `result.verify(...)` | [Check accuracy and verify a result](verification.md) |
| List the built-in Methods, or those that declare a Problem's type | `nwqlib.methods()`, `nwqlib.methods(problem)` | [Use the command line](cli.md#python-discovery), [Add a method](algorithm_protocol.md) |

A bound or check that no operation has computed stays unavailable.
