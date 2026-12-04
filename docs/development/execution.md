# Execution and storage {#execution-ownership}

This page is for contributors who change how a [Run](../glossary.md#run) prepares circuits, submits them, collects their results and saves its state. `_prepared_execution.Run` implements this prepare, submit and collect lifecycle once, and the public functions `scientist.prepare` and `scientist.submit` use the same object. No object other than the Run reconstructs a request or changes the work counted against the limits.

An adaptive [Method](../glossary.md#method) chooses each next experiment from the observations collected so far. Its iteration code obtains that experiment through `Plan.resolve`, and its saved iteration state records the information needed to continue.

Backend adapters implement native preparation, submission, retrieval and cancellation. Native means belonging to the backend's own SDK, so a native circuit is the object that the backend executes, such as a Qiskit circuit for Aer or a pytket circuit for Nexus.

The page uses these terms:

- An acquisition is one execution of a prepared circuit with its specified readout and shot count, or one invocation of a classical routine (a classical computation that a [Program](../glossary.md#program) runs in place of a circuit, called a host kernel in the code), together with the collection of the resulting data. All the shots of a counts readout belong to one acquisition, and one submission to a backend can hold several acquisitions.
- Lowering builds a Qiskit circuit from a Program and its [bound blocks](../glossary.md#binding).
- A preparation record (`PreparedArtifact`) describes one prepared circuit or classical routine as it was built.
- The run log is the SQLite file `run.sqlite` of a saved Run, written through `_run_journal.LocalJournal`. In the run log, the Run records its limits, preparations, submissions, observations and checkpoints, each reservation before its work starts and each outcome after it completes.

## Checks before native preparation

`_prepared_execution.prepare_experiment` checks the construction that planning chose and keeps only the native block bindings of exactly that construction. It then runs its checks in order of increasing cost, so an unsupported request fails before any circuit exists:

1. **Program readiness** of the chosen construction.
2. **Simulator memory** (Aer, readouts other than counts and trajectories). The statevector simulation must fit `simulator_memory_mb`: the live state of $16\cdot 2^w$ bytes for $w$ qubits, one more state for amplitudes and $8\cdot 2^k$ bytes for a probability marginal on $k$ wires (`AerBackend.admit_simulation_memory`). The check needs only these integers, so it comes before the readout is sized. When this check refuses a QHD (quantum Hamiltonian descent) circuit with one-hot encoding, the refusal names the qubit count of `encoding="binary"`.
3. **Trajectory target support** (trajectories only). A trajectory reads the state at several points of one coherent evolution ([trajectory readout](../backends.md#trajectory-readout)). A backend that cannot execute its schedule of points, one of its readout views (a basis change applied before a point's readout and undone afterwards) or one of its reductions rejects the trajectory, naming the backend and the unsupported feature. This check precedes the checks of the trajectory's readout shape and reservation, and native construction and submission.
4. **Readout items and payload bytes** (`_prepared_execution._admit_readout`). When `max_data_bytes` is set, the Run subtracts the bytes of the readout declaration from `max_data_bytes` and divides the remaining bytes by the readout's bytes per item (its statistic stride) to obtain the largest admissible number of items. A trajectory reserves the sum of its point declarations, fixed observation headers and value payloads, whose sizes depend on their representation. For a trajectory, the readout shape check also refuses a chosen Program that declares measurement registers, because a trajectory reads the coherent state without measuring it. [Readout reservation](#readout-reservation) gives the reservation of each readout kind.
5. **Target readout support** for readouts other than trajectories.
6. **One coherent evolution** (trajectories only). The chosen Program, NWQLib's intermediate representation (IR) of the circuit, must be one coherent evolution along the executed prefix. An explicit reset of a nonempty register, or an outcome-dependent branch or adaptive loop that starts before the last point's boundary or appears in the tail or inverse of a readout view, is refused with a message that names the "selected IR".
7. **Reduction work and simulator memory** (trajectories only). Each reduction must have a registered shape for its parameters and a registered execution. The memory and work of the trajectory are then checked as follows:
    - The trajectory's live state, every save it keeps (probability marginals, expectations and saved states) and the transient marginal workspace are checked against `simulator_memory_mb`, with the thread cap that the simulator is given.
    - The reductions run after the simulation, while the kept saves are still held and the live state is released, so the kept saves together with the largest registered reduction workspace must also fit `simulator_memory_mb`. Aer reports the bytes of its kept saves, and for another backend the saved states are counted.
    - A Method with an explicit work limit of its own defines the `reduction_allowance(plan, point, *, observation, width, run)` hook. The hook first applies the Method's own limit on the private workspace of its reducers and returns its remaining work allowance. The reductions' registered work is then checked against that allowance.
8. **Direct state preparations** (`_admit_direct_preparations`). The direct state preparations that the circuit calls must fit the physical memory of the computer. They are counted as follows:
    - Each call of a block that declares one, controls and adjoints included, counts its tree of fewer than $4\cdot 2^q + 2\cdot q$ instructions on $q$ qubits at 256 bytes each, with Repeat multiplicity. The count comes from the counting pass that lowering then reuses (`lowering._count_definition`).
    - Controls and adjoints, whose trees lowering builds, count in the circuit and in each lowered readout view.
    - On the noiseless Aer statevector target and the local NWQ-Sim runner, an exact Pauli readout (without shot sampling, subject to numerical rounding) or a trajectory counts only the untransformed calls before its position or last boundary (`connection.executed_stop`, which both adapters also truncate with, and `_Count.lazy_bytes_before`).
    - A trajectory on Aer adds each view's tail and inverse as often as it applies them (`qiskit_aer._view_applications`), and on NWQ-Sim each tail once.
    - Every other readout and backend counts the whole circuit.
    - On Aer, when the first instruction is an untransformed one that the backend sets as the initial state, that one call counts $48\cdot 2^n$ bytes for the $n$ qubits of the circuit instead. The check decides this as the backend does (`qiskit_aer._direct_initial_state_bytes`).

    `prepare_static` checks every resolved point of a static [Plan](../glossary.md#plan) this way before the first preparation, and `DirectPreparationGate` checks its own tree when it is built ([engineering constants](../ENGINEERING_CONSTANTS.md#selected-block-lowering-limits)).

9. **Amplitude materialization** must fit `max_data_bytes`, or the physical memory of the computer when that limit is not set.
10. **Cumulative circuit cap.** A new circuit preparation must fit `max_total_circuits`.

The readout of a classical routine skips steps 2 and 5 to 8.

Then, unless the caller supplies `runtime`, the Run draws the runtime seed and commits the preparation charge (`PreparationCharge`, the record that counts the preparation against the Run's limits) together with the position of its random-number generator (RNG), as step 2 of [Write order and crash windows](#write-order-and-crash-windows). Lowering starts only after that commit.

## Lowering and native preparation

Lowering matches each reachable block call to its chosen definition by exact [content hash](../glossary.md#content-hash). It rejects a missing or mismatched binding, a duplicate bound block and a bound block absent from the chosen construction. Random draws at run time come from the Run's saved RNG. Compiler options come from the chosen backend configuration, and a resource context (`ResourceContext`) cannot change lowering or execution. Preparation records of native circuits keep the readout shape, the layout, the compiler and the content hash of the backend configuration, the seed and the provenance of the acquisition.

Each chosen block lowers to a Qiskit gate, which cannot hold a reset, a measurement or an `Initialize`. After lowering and before submission, the adapter checks the top-level instructions of the lowered circuit. A trajectory's preparation record holds the body length and each point's resolved boundary.

The exact statevector target of Qiskit Aer executes a trajectory in one simulation. It inserts every point's saves at the point's boundary in the bound body before lowering, shares one save between identical requests at one boundary, and executes nothing after the last save. Its preparation record counts the native evolution operations executed through the final observation, counts no save instruction, and does not multiply that count by the number of labels or points. At a readout view's boundary, Aer applies the view's tail, the view's saves and, when a later observation follows, the exact inverse of that tail. A view executes for Pauli and probability points.

## Submission

The shared submission code calls `Method.before_submit(plan, prepared_tuple, run=run)` once before new acquisitions start. The call comes before the code commits the submission intent (the record of a submission that the Run writes before contacting the backend) and before any backend work. `prepared_tuple` holds one prepared circuit on a synchronous backend, which returns the result from its submit call, or the whole batch on a detached backend, whose jobs run outside the process and are retrieved later. Retrieval never repeats this hook.

A Method uses the hook to keep each sample set valid under the Method's definition.

For example, QPE (quantum phase estimation) and finite-Pauli sampling whose shot count was chosen from an `Accuracy` reject a known reuse of a fixed random stream, including data that completed but was not used and attempted work whose outcome is uncertain. Distinct UUIDs, circuits or seeds, or equal histograms, do not establish independence.

For a static Plan, whose list of experiments is fixed at planning, the inherited execution code asks a Method's `reduction_allowance` hook again before it submits an existing preparation, including one that a reopened Run submits, so the acquisition is checked against the allowance and the limits in force at submission.

The circuits and shots of the complete fixed workload, the memory estimate of its circuits and the preparations that its points without a record still need are checked before the first execution ([Prepared-circuit memory](#prepared-circuit-memory)). `max_data_bytes` is checked per stage, because adding the upper bounds of results not yet known could refuse a Plan that fits. Refusals have these effects:

- A stage refused before it starts counts nothing, data already measured stay saved, and `Run.extend_limits` continues stages refused before they start.
- A data-limit refusal while saving an already counted preparation leaves that preparation counted without a record, and `Run.resume(rebuild_preparations=True)` prepares it again ([rebuild an interrupted preparation](../run_archives.md#rebuild-an-interrupted-preparation)).

Each submission intent then records the circuits, shots, jobs and provider-managed sampling before execution. After the intent, the Run handles these cases:

- A failed call updates the attempt's event (`ConsumptionEvent`) and its submission record (`SubmissionRecord`) together.
- A lost acknowledgement leaves the submission uncertain, that is, with an outcome that cannot be established, and keeps its original job locators (`JobLocator`, the provider's identifiers of a job).
- A refresh retrieves the original job, saves each successful observation once and in a single transaction, and keeps earlier successful items if a later item fails.

Repeated collection neither duplicates observations nor reduces the Run's exposure, its counts by outcome of the jobs, circuits, shots and provider-managed sampling it has submitted.

## Execution limits

`ExecutionLimits` bounds the work that a Run counts and the data that it saves. The data limit admits new work and new records. It is checked at these points:

- before an array that a Method saves,
- before output that a backend job has not yet returned is reserved,
- before a native payload is saved,
- before other writes to the run log.

The rows that record work already admitted, such as its status, failure or outcome, are counted but never refused by this limit ([Saved data beyond the limit](#saved-data-beyond-the-limit)).

The simulator memory field (`simulator_memory_mb`) is passed to the simulator and does not bound the memory of the whole process. For provider estimates, sampling that the provider manages is counted separately from explicitly requested shots.

The result that a simulator returns (for NWQ-Sim, its result packet) records the number of state evolutions it executed, independently of the shot count and of the number of MPI ranks.

`Run.extend_limits` writes only the new current limits and one `LimitAmendment` ([Limit amendments](#limit-amendments)) with a fixed set of fields, in one transaction of the run log. It records the known counters in the amendment before the commit, and the Run's limits and amendment history in memory change only after the commit succeeds. Limits equal to the current ones write nothing. The encoded size of an amendment counts against `max_data_bytes`, and an amendment does not copy the earlier amendments, the trace or arrays.

The header of the run log holds the initial limits, and reopening restores the saved current limits and the amendment history before the Run continues. A saved completed [Result](../glossary.md#result) records the length of the amendment history and the byte counter at the time it was captured, so raising the Run's limits later does not change the limits that the Result reports.

### Prepared-circuit memory {#prepared-circuit-memory}

Before a point's charge, or before the first new work of a static Run, the sum `held + kept + temporary + new static definitions` is compared with the Method's `max_bytes`, or with the physical memory when that is `None` (`_admit_circuit_memory`), so a refusal counts nothing. A call without an estimate does not switch the comparison off, and the refusal says how much it left out. For a static Run, the comparison covers the points not yet prepared (`_admit_static_workload`), so `prepare(settings="first")` leaves the whole-Plan comparison to the first execution. The estimate and its scope are listed in [engineering constants](../ENGINEERING_CONSTANTS.md#prepared-circuit-memory-estimate). It is calibrated on Aer, and it is not a bound on process memory.

`_held_bytes` reads `native_held` instead of scanning the handles. On Aer, `PreparedHandle._restore_native` compares a saved circuit with the limit before reading it and adds it to `native_held`. A reopened Run on another backend starts `native_held` at zero and adds nothing for restored handles, because such a handle holds a backend's request text or a provider reference, or a decoded circuit for which the memory estimate is not calibrated. A false refusal would strand a saved, possibly paid Run.

For such a reopened Run, the held total leaves out the unsubmitted backlog, each of whose circuits was compared when it was prepared. With `max_bytes=None` that comparison used the physical memory of the computer at that time, so a Run reopened on a computer with less memory has no comparison for its restored backlog. `Run.release_native` frees circuits on Aer only.

## Readout reservation

The reservation before an acquisition bounds JSON sizes with `_run_journal._json_bound`, and a saved outcome is counted at its measured encoded size. The upper bound for one item is the largest encoded size of one count, probability or Pauli statistic, and the bound for the readout is that per-item bound multiplied by the declared number of items.

Labels of the scalars that a classical routine returns count with their escaped UTF-8 lengths, and arrays with their declared byte counts, so the size is obtained without enumerating outcomes. Strings count with their escaped UTF-8 size, integers with their decimal size, and finite binary64 values with a conservative upper bound of 32 bytes. When a row is replaced, its existing encoded bytes are deducted from the bytes it adds, so a repeated update of a batch header counts only its growth.

The table gives what each readout or field reserves and when the reservation is checked. Reserving bytes allocates no output buffer.

| Readout or field | What is reserved | When it is checked |
| --- | --- | --- |
| Declared observations, bindings and register layouts | Their known encoded sizes, exactly, in the fixed reservation | Before native preparation, and again at submission |
| Application records (`KernelApplication`) of a classical routine whose JSON size bound the routine declares in `SelectedKernel.application_bytes` | That bound, exactly, in the fixed reservation, because the Method fixes these records at planning | At submission |
| Single-endpoint probability readout | Eight bytes per possible outcome and the declared fields of its observation | Before native preparation, and again at submission |
| Counts, exact Pauli scalar and amplitude readouts | The upper bound per item times the declared number of items | Before native preparation, and again at submission |
| Trajectory | For each point's observation, its one-point declaration, fixed header fields and values, separately, as the note below the table describes | Before native work, and with the saved preparation record before submission |
| The job text of a saved observation, its timing, provider annotations, failure text and its other fields | Nothing | Counted at their encoded size when they are saved |

For a trajectory, the fixed header of a probability point covers its array manifests, scalar summaries, the growth of its saved-array rows and its payload-reference rows at their largest valid encoding, with a job identifier of the length the backend states ([Readout allowances](../ENGINEERING_CONSTANTS.md#readout-allowances)).

### Saved data beyond the limit

The rows that record work already admitted are saved at their encoded size, so the Run's saved total can exceed `max_data_bytes` by an amount that depends on those rows. `Run._write` saves a write at its encoded size, even beyond the limit, when it reserves no output, is not a limit amendment, deletes no row, and each of its rows is one of the following:

- a revision of a saved event, submission or remote preparation row,
- an observation, array publication or payload row of an attempt whose output is still reserved or whose event the same write revises,
- the control row that records a cancellation request.

A write without rows, such as one that only records the collection order, is treated the same way. Every other write, such as a preparation record, workflow row, checkpoint, cache row or Result, is refused when it adds bytes and the total would exceed the limit.

After such an excess, new work and new records therefore wait for `run.extend_limits(max_data_bytes=...)`, whose new limit must cover the saved and reserved total. A write that adds no bytes, such as one that only deletes cache rows, is not refused.

The contract checks apply to every write. These writes are therefore still refused:

- an array beyond its attempt's reservation,
- a value of the wrong shape,
- an observation whose readout differs from its preparation record,
- a row conflict.

A storage error still stops the Run.

The run log does not compare its total with the limit, so `load_run` reopens a Run beyond its limit and its jobs can still be refreshed. `run.save` refuses such a Run until its limit is raised.

## Saved Run storage

Before any work, a Run with a saved folder saves the inputs that planning chose, and it records checkpoints of the iteration state in the run log. Checkpoints reference existing observations and immutable arrays instead of copying a growing history. A Method saves and restores its numerical and native caches through its archive hooks. Loading restores those values without rebuilding eigensystems, references, circuits or chosen inputs. Unchanged cache objects reuse their files after reopening. The active frontier is the saved state from which a reopened Run continues ([Cache rows and the active frontier](#cache-rows-and-the-active-frontier)). A changed cache file becomes current only when the active frontier commits, and superseded files are then removed.

### Cache files

New cache payloads use the reserved `.nwqlib-cache-` filename prefix. An interruption can leave a completed or partial file without a committed reference in the run log. Reopening takes the Run's exclusive lock, loads the committed cache objects and the files they depend on, and then removes unreferenced files with that prefix before it counts the saved file bytes and writes any recovery revision. This order allows recovery even when uncommitted files fill the data allowance. Plan inputs, referenced cache files and files without the reserved prefix are kept. Recovery scans filenames once and uses the references gathered by ordinary cache restoration. It does not parse unreferenced arrays or circuits.

### Checkpoints of the iteration state {#controller-checkpoints}

A checkpoint of the iteration state is one header row, holding its sequence number and field names, and one row per top-level state field. The header, the changed field rows and the RNG position commit in one transaction.

The caller of `Run.checkpoint(state, changed=names)` names each field that changed since its previous checkpoint, including an added or removed field. The call encodes and writes only the named fields, and every other field keeps its committed row. The Run rejects an unnamed added or removed field but does not compare the values of the other fields. Omitting `changed` writes every field. `run.checkpoint_state` and `RunData.controller` join the committed rows into one state.

[ADAPT-GCiM](../algorithms/gcim.md) names all of its small fields at every checkpoint. It adds the projected pencil when an analysis replaces it.

Each record of the decision history, which holds the gradients of the pool members not yet selected, is a field of its own, `history.000000`, `history.000001` and so on in record order. ADAPT names a record's field when the record is appended or when the newest record is updated, so a checkpoint encodes at most the newest record. Resuming the iteration code, retrying an interrupted analysis with `run.resume(reanalyze=True)` and reanalyzing saved data join these fields in record order, and they refuse a history whose fields are not records 0 to n - 1.

The retry makes two checkpoints, the first naming only its retry entry `analysis_retries` and the second only the markers that it clears, `analysis_in_progress`, `stop_reason`, `pending_labels` and, in the final stages, their cursor `final`.

Under `ADAPT.sampling`, the pilot counts and the shot allocation of the final stages are top-level fields of their own, `pilot_counts` and `shot_allocation`. ADAPT names `pilot_counts` when the stages start and `shot_allocation` when the stages start and when the allocation is decided.

A checkpoint made while acquiring one observation therefore writes that observation's pending entry and the small fields, and does not encode the pencil, the pilot counts, the shot allocation or the decision history again.

### Cache rows and the active frontier

Each immutable native definition, each lowered Aer source and each prepared circuit (`PreparedHandle`) has its own cache row under a fixed key. A prepared circuit's row saves its memory estimate (`native_bytes`), so a reopened Run on Aer can compare the circuit with the limit before reading its file. The code that changes the dictionaries holding these objects records the changed keys, so a checkpoint does not traverse all earlier prepared circuits or definitions.

The active frontier has two rows, each saved only when it changes:

| Row | Holds | Saved when |
| --- | --- | --- |
| `frontier` | The current parameter specializations (definitions lowered for fixed parameter values) and backend data | Each native preparation replaces its specializations and rewrites only this small row |
| `method` | The current method context | Each access to a method context that is not a dictionary marks the row for saving at the next write to the run log, unless the code responsible for the context marks its own changes |

ADAPT marks its context after each projected analysis and when its iteration code returns, both for acquisitions of classical routines and for native preparations. That context holds keyed caches such as state vectors, Hamiltonian actions and compiled gates. If the process ends before the iteration code returns, a resumed Run recomputes at most the cache entries created after the last saved context.

File references are indexed per row. A successful replacement or deletion updates only those references and then removes newly unreferenced cache files. A failed commit restores the changed dictionary entries, the identities of the provisional files and the bytes counted for them. Traversing the active frontier, writing an explicit saved copy and the single restoration at reopening still visit every item they cover, so not every operation of the iteration code has constant cost.

### Collection order

Each collected observation has its own positive collection ordinal in the run log, and zero means completed but not yet collected. The collection order is therefore independent of the order of completion and of preparation records, including when completed observations are collected in reverse order. Repeated collection keeps the original ordinal. The saved caches of ADAPT use the Run's canonical observations and rebuild their lookup and order once on restore, without running circuits or analysis. A standalone Result keeps its own saved copy of its observations and context.

### Writes to the run log

`Run._write` encodes each changed row once and passes that checked encoding to SQLite. `LocalJournal` checks the byte total and the binary declarations of the transaction again. Upserts and deletions of cache rows and checkpoint fields can share one transaction, and conflicting keys are rejected before any row changes. Deletion is limited to cache rows and to checkpoint fields that the Method removed from its iteration state. Scientific observations, preparation records and payload associations cannot be deleted. The in-memory byte counters change only after the commit.

The bytes of rows and binary data that the Run counts are distinct from the bytes that the database files allocate. Deleting rows does not necessarily shrink the SQLite files, and checkpoints do not run VACUUM.

### Locking and durability

The run log relies on the durability of the local file system, and a POSIX advisory lock lets one process at a time hold the Run open. A lock file left by a crash is reused after its process exits, and its presence alone does not mean a live process.

Close a Run before reopening it, and keep the Run folder available while arrays mapped from its files are in use. Sharing an open Run with a forked process, replacing its files from outside and opening a Run on a distributed or network file system are not supported.

When a write fails, the Run blocks further changes and records no completion that did not happen. Reopening loads the current limits, including any raised ones, before the larger checkpoint data, and work already counted stays counted.

## Cancellation and recovery

Cancellation prevents new work and sends one request to the original job of each pending preparation or submission, identified by its locator, before that job's read. Only a status returned by the provider establishes cancellation. The request flag commits before the call. The cases of a cancellation request are handled as follows:

- An `Exception` from `cancel` or `cancel_preparation` reverts the flag and does not stop the read. The refresh commits the status and outcomes first, then writes `refresh_failure` and raises, so the status commit, which clears the failure text, cannot erase it. When the read also fails, the request's error is raised with the read's error as its context and note, and the saved text names both.
- A `KeyboardInterrupt` leaves the flag set, because the request may have arrived, and nothing is read in that pass.
- A job recorded as ended, or marked `terminal_without_result`, receives no request.
- A preparation that has ended keeps its saved state and provider text, so a refused request leaves no saved text there, and the caller receives the error once.

`resume(reanalyze=True)` is a separate recovery, requested explicitly and implemented by the Method, that repeats the Method's classical analysis after an interruption. `resume()` without this argument and `wait()` do not repeat it. Recovery must keep the scientific settings, the saved samples, the RNG state and the exposure, and it cannot replace provider work whose outcome is unresolved.

Each `RunData` shares the immutable observations, preparation records and arrays of its Run. Result context is optional and belongs to the specific verification that uses it. A Method must supply its immutable saved state and its archive hooks. The Run never computes additional reference values only to save them. Loading a completed Run returns its saved Result without reanalysis. [Run on a backend](../prepared_execution.md) and [Save, load and reanalyze results](../saved_evidence.md) describe the public workflow.

## Write order and crash windows

Every write that reserves work happens before that work starts, and every write that saves an outcome includes all of that outcome. In-memory state changes only after the commit to the run log succeeds, and it is restored when the commit fails.

### Static Plans and their points

A static Plan has a fixed list of points, each prepared and acquired once by `prepare_static` and `execute_static`. A point is an experiment, or, for an experiment whose `MeasurementBatch` has range axes, one combination of axis values.

The Run keys the workflow row of a point by the experiment name followed by its axis values, such as `pairs[row=3]` (`Plan._static_points`). A backslash or `[` in the experiment name is preceded by a backslash in the key, so an experiment named `pairs[row=3]` has the key `pairs\[row=3]` and never shares a workflow row with an axis point.

The points are generated one at a time, and each axis is read only as far as the generated points need. `prepare_static` prepares the first point, or all of them for `prepare(plan, settings="all")`, and `execute_static` prepares each remaining one when it reaches it.

Before it generates any point, `prepare_static` counts the circuits of the batch experiments from their axis bounds and refuses a count beyond `max_total_circuits`. It counts shots the same way for each batch experiment whose Program fixes the shots of every point, such as a counts batch with constant repetitions, and refuses a total beyond `max_total_shots`. A direct experiment, whose readout the Method can specialize for its bindings, and shots that depend on an axis value are counted point by point once each point is resolved.

Before its first preparation, `prepare_static` checks the readouts against the backend target and the whole Plan against the Run's cumulative limits. The points are resolved and checked as follows:

- A counts, Pauli expectation or probability batch whose Program fixes the shots of every point gives each point the same shots and a readout kind that every backend target treats alike. `prepare_static` therefore resolves and checks only its first point and counts its other points from the axis bounds.
- Every other point, of a direct experiment, of a batch whose shots depend on an axis value, or of an estimate or trajectory batch, is resolved and checked one at a time.

Each point's own Program checks run when that point is prepared, before its charge. When the backend target refuses a point there, the error names the point's key, or the experiment when its first point stands for the whole experiment. For a counts readout, the error also names the shots per program that the point requests, and for any other readout, its readout kind.

A backend that binds parameterized circuits holds the remaining points together once, so that the Method can group them into templates.

### Commits of one static acquisition

One static acquisition passes through these commits, and a process can stop between any two of them:

1. **Workflow rows of a template batch.** On a backend that binds parameterized circuits, the runtime seeds of the batch's points and the RNG position commit in one transaction before anything is prepared, so a restart before a preparation charge prepares each point with its same seed. If `max_data_bytes` refuses this commit, the RNG keeps its earlier position, so resuming after `run.extend_limits(max_data_bytes=...)` draws the same seeds as reopening the Run does. A point prepared on its own has no separate commit here. Its workflow row and runtime seed commit with its preparation charge, so a restart before that charge draws the seed again from the same saved RNG position.
2. **Preparation charge and RNG position.** If `max_data_bytes` refuses this commit, a seed drawn for it returns to the RNG, so resuming after `run.extend_limits(max_data_bytes=...)` draws the same seed as reopening the Run does. If the process stops after this commit and before the preparation record, reopening counts the circuit preparation against `max_total_circuits`. The Run never repeats a preparation attempt on its own, since that would be new counted work that the caller did not request, so `execute_static` raises `PreparationNotRebuilt` before it submits any further experiment. After `prepare(plan, settings="all")` this row can precede experiments that were never submitted. `Run.resume(rebuild_preparations=True)` is the caller's request to prepare such a row again ([Rebuild a counted preparation](#rebuild-a-counted-preparation)).
3. **Preparation record and native payload**, with the cache row that holds the prepared Aer circuit in QPY, Qiskit's binary circuit format. If the process stops here, the preparation is complete on disk. A later `resume` submits the saved payload without lowering or transpiling again. The charge row of this commit adds the work of the exact dense syntheses that lowering and the backend made for the preparation, so a preparation that stops before this commit counts no synthesis. A remote preparation adds that work in the commit that saves its local data, before any provider call.
4. **Submission intent, reserved events and output reservation.** This commit saves the submission intent, one event (`ConsumptionEvent`) with status `reserved` for each attempt, and the bytes reserved for the output. The backend is contacted only after this commit. If the process stops before an acknowledgement or outcome commits, reopening makes the reserved events `uncertain` with their shots and circuits still counted. The submission itself then depends on the backend:
    - An unacknowledged detached submission becomes `uncertain`. Its original job can be recovered only if the backend can reconcile the submission, that is, find the job by the original submission identity.
    - An interrupted synchronous Aer submission with no locator becomes `failed` with `results_consumed=True`, because its in-process output is unavailable, and its pending output-byte reservation is released. If the uncancelled Run has no retrievable outcome and the Method cannot return a valid Result, `resume()` and `wait()` raise `RunFailed` at the recovery stage with status `uncertain` and the original attempt identity. The attempt stays uncertain and its work stays counted in the Run's exposure. A new Run is required to execute the Plan again ([Recovery of interrupted attempts](#recovery-of-interrupted-attempts)).

    A synchronous backend has no acknowledgement step, so this window lasts until its outcome commits.

5. **Acknowledged locator** (detached backends). If the process stops after this commit, the submission stays `acknowledged` and its events `reserved`, and the next refresh retrieves the original job by its locator.
6. **Outcome.** For a synchronous acquisition, the completed event, the observation (`ObservationChunk`), the submission status and any arrays saved with the observation commit in one transaction, so reopening never finds one without the others. An observation of a circuit was checked against its preparation record when it was decoded and against its submission's job when it was saved, so reopening indexes it without checking it again.
7. **Collection ordinal.** The Method's collection of the observation is a separate commit, so reopening restores the order in which the Method collected observations even when they completed in a different order. The static workflow collects each synchronous outcome as it completes, so there its ordinal commits with step 6.

A refresh of a detached job splits step 6. It first commits the provider's status and item associations on their own, so they survive a later decoding error. The observations then commit in a second transaction, which also sets the submission's `results_consumed` flag once the job is terminal. If the process stops between these two commits, the flag is still unset, so the next refresh reads the same job again and skips items already saved.

An acquisition that code makes directly with `prepare_experiment` and `submit_experiment` or `submit_detached` passes through commits 2 to 6 without a workflow row, because `prepare_experiment` writes a row only for a point that the static workflow is preparing and `_begin_submission` joins an attempt only to such a row. Before it admits, prepares or submits anything, `execute_static` traces each quantum attempt saved since its previous call on the same Run object (`_adopt_manual_attempts`). The attempt's preparation record gives the point whose realization it equals (`Plan._static_point`, then `Plan._point_realization`), and a point that already has an attempt keeps it. A point without an attempt takes the attempt when it is the only such attempt of that point and the point has no row, or a row that names the same preparation record, or a row with no preparation and the same runtime seed. The joins of one call commit in one transaction of workflow rows, so a stop before that transaction leaves the attempts without a row and the next call traces them again. A joined attempt then follows the static workflow in its current state, pending, completed, failed, cancelled or uncertain. A point with two or more such attempts, or with one whose preparation or seed differs from its row, gets no attempt, and `execute_static` raises `RuntimeError` before any new work. A record prepared in another Run of the same Plan and backend has no local charge, so its row has no `preparation_id`. `_admit_static_workload` counts that point as prepared from the record's own execution kind, and this Run counts no preparation for it. Because a Run's attempts can come from direct submissions that never passed admission, the admission compares the counted circuit attempts and reserved raw shots, plus the circuits and planned shots of the circuit points without an attempt, with `max_total_circuits` and `max_total_shots`. A further attempt of an owned point, or an attempt of no point, stays counted and takes nothing off that request. A preparation or submission without a workflow row clears the admission of the Run object, so the next `execute_static` admits the remaining points again before it prepares or submits anything.

Every collected chunk reaches the Method's analysis, including a further acquisition of an owned point that the caller collected. A Method whose `analyze` accepts one acquisition per point declares the internal class attribute `_one_acquisition_per_point` (QSCI, LCHS and QLS). For such a Method the same pass compares each newly collected chunk's attempt with its point's owner, so the several chunks of one trajectory attempt count as one acquisition. A chunk of another attempt stops `execute_static` with `RuntimeError` before any new work, whether it was collected before the Run was reopened or later in the same process. Uncollected acquisitions and pooling Methods are unaffected. Every attempt keeps its job and data, which `refresh_submissions` and `Run.completed_observation` read. `Run.resume(rebuild_preparations=True)` makes the same pass before its own admission check and first new charge, so such a point also stops a requested rebuild before anything is prepared. The pass reads only the attempts saved and the chunks collected since its previous call on the same Run object, so a poll with nothing new makes no lookup.

Remote compilation follows the same order, with the intent first. The intent of each upload or compilation commits before the SDK call. The backend adapter passes the new identity to an acknowledgement callback as soon as the SDK returns it, and the callback commits it before any further work that could fail. An intent without an acknowledged identity is resolved only by reconciliation with the original preparation identity.

Cache checkpoints write new files under unused names, commit their references, and then delete files that no row references. An interruption can leave uncommitted or superseded cache files. Reopening removes those that carry the reserved cache prefix before it counts the saved file bytes. A failed commit removes the provisional files, removes their bytes from the data count and restores the previous dictionary entries. This recovery covers an interrupted process and does not cover power loss.

### Rebuild a counted preparation

`Run.resume(rebuild_preparations=True)` is the caller's request to prepare again a counted preparation that has no record (`_rebuild_static_preparations`). After its one refresh and before `Method.execute`, the request does the following:

- It captures the rows that point at a counted local charge with no record, no remote preparation and no execution attached.
- It checks the whole Plan's remaining preparations against `max_total_circuits`.
- It gives each row at most one new charge under its saved realization and seed.

The old charge stays as a counted attempt. The new charge and the row's pointer to it commit together in the existing transaction of `prepare_experiment` or `_bind_template_rows`, so each stop reopens at a committed prefix of `charged/no-record`, `new charged/no-record`, `prepared record` and `submitted`. Restore reads each `preparation` row on its own, so one row with several charges needs no format change.

The request is not saved and ends with the call. A second failure therefore needs a new request, and `wait` makes none.

A row of a template goes through `prepare_template_rows`, so a template that a saved record holds is reused and only a template that no record holds is compiled. An adaptive Method has no workflow rows, so nothing is captured and its own refusal stands.

## Lifecycle rules {#lifecycle-rules-and-their-owners}

The lifecycle rules of a Run, with the failure each prevents, the code that keeps it and the test that checks it, are indexed in [Design rationale](design_rationale.md#runs-journals-and-archives). Two further rules belong to this page:

| Rule | Failure it prevents | Code |
| --- | --- | --- |
| Collection order is its own ordinal | A reopened Method receiving observations in another order | `Run.collect`, `LocalJournal.commit` |
| The native circuits of fully collected preparations can be released | Memory held by native circuits that a long Run no longer uses | `Run.release_native`, `PreparedHandle._restore_native` |

## Resource estimate bookkeeping {#resource-estimate-bookkeeping}

### Estimate a construction directly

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

### Evidence of each count

The evidence for each cost rule (`ResourceLaw`, a formula that gives the count of one metric) is kept in the estimate's shared source table. The evidence statuses follow these rules:

- Arithmetic on counts produces a derived fact with declared evidence (status `"declared"`). It never produces witnessed evidence (status `"witnessed"`), which names the record of the computation that produced the value, such as a preparation record of a built circuit or an execution record.
- A user's assertion remains an assertion.
- A value extrapolated from observed source data becomes an empirical prediction even when another summand is asserted.

The separate `derivation_sources` references identify the evidence used for the value, and `sources` also keeps supporting evidence from conformance checks. A literal count of one X gate therefore stays exact when an overlapping upper-bound cost rule is also checked against it. An estimated zero cost remains an estimate after a positive number of repetitions, while an exact multiplicity of zero removes even body work whose cost is unavailable.

Every quantity that `estimate` returns has lifecycle `"planned"`. The workflow stages of `Limit` declarations are named by `Stage` (`core/records.py`). Each resource quantity is identified by its metric, basis and source, so an upper bound on native CX gates stays planned and keeps its original source. A resource quantity does not imply a planning, preparation or execution stage.

Counts of compiled circuits, submitted or observed work, and projections of physical error correction, magic-state factories or routing are not part of this estimate and come from later steps.

### Counting rules for selected blocks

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

### Composition, repetition and branches

Sequence and ordered primitive recipes are serial. `Parallel` is an explicit join of direct declared unitary/preserve calls on disjoint whole registers. It sums work and takes the maximum depth. Shared-wire calls and nonunitary effects are rejected by the Program check. Logical lowering rejects `Parallel`. Resource estimation does not imply a parallel compiler implementation.

Repeat multiplies work without expansion. The [fold](../glossary.md#fold) is the computation of resource counts from a Program's calls, using their cost rules, primitive recipes and registered CX bounds, without building circuits (`resources/fold.py`). The fold keeps one result per context of a chosen definition and its call bindings and one per context of graph and register lifetimes, within the Program's existing work and integer limits. The context fixes the basis, precision and synthesis, and the content hash of the chosen definition fixes control, adjoint and recipe. There is no persistent global cache.

Expression definitions reuse the bounded syntax tree of Constant, ParameterRef, add, multiply, ceildiv, min, max and comparison nodes with local references. JSON does not expand shared expressions. Arbitrary parsing, symbolic expansion, general range summation and automatic simplification are not supported. This subset uses exact integer arithmetic and binary64 real arithmetic, which can round, without a separate SymPy engine.

When the fold enters a Program or the metadata of a chosen definition or context, it reserves room for a collection's children before pushing them on the traversal stack, so a rejected collection cannot first create a copy of its references that exceeds the limit. This limit bounds the graph traversal and does not bound memory use or CPU time.

A branch contributes, for each metric, the maximum over its alternatives, with upper-bound scope, and a metric with the same exact value on every alternative stays exact. No branch probability or model of the expected number of rounds is inferred. The cost of an adaptive body is known only when an explicit `resource_envelope` asserts a bound per round that holds uniformly over the history, and otherwise it remains unknown. The work and workspace of the adaptive policy remain separate missing costs.

The settings of a MeasurementBatch are independent experiments. An explicit `repetitions` multiplies the body work, and without it the repeated work remains unknown. A terminal batch's `observation_kind` is `counts`, `pauli_expectation`, `probabilities`, `estimated_observable`, `trajectory`, or unknown (`None`). `estimated_observable` leaves shots unknown because the provider chooses them.

An outer batch repeats its descendants and must have kind `None`. Its summed depths are an upper bound for running the whole workload serially. They do not claim that independent jobs have that causal depth, and they are not a depth per circuit.

Costs and repetitions that depend on a batch axis stay unknown, because their total is a sum over the axis range, and the scalar expressions supported here exclude such range sums. Costs that do not depend on the axis are multiplied by its number of settings, computed from the compact axis description.

### Trajectory readout items and bytes

For one declared trajectory, `N_items = sum_k L_k`. The points contribute these items:

- A Pauli point contributes its number of distinct requested labels.
- A probability marginal on $q_k$ chosen wires contributes $2^{q_k}$ logical outcomes regardless of how many entries its sparse saved array eventually holds.
- An amplitude point contributes the dimension of its selected output declaration.
- A reduction contributes the output cardinality computed by its registered shape function from the validated parameters.
- Two distinct views at one boundary contribute both payloads.

Positions are neither repetitions nor shots. An empty request is algebraic work with no measurement. Assessment, `readout_shape` and `readout_bytes` use the same declared points as this count (`core/planning.py::point_items`).

The saved data set aside for a trajectory is the sum of its point declarations, fixed observation headers and value payloads, and the complete trajectory declaration is counted once, in its preparation record (`_prepared_execution.trajectory_reservation`). Before native preparation, the Run sums the amounts set aside for the points, each according to its representation (`_prepared_execution._admit_readout`):

- A dense or adaptively sparse probability array sets aside $8\cdot 2^{q_k}$ bytes.
- Pauli values set aside the JSON size of their prototype.
- Amplitude arrays set aside their binary payload.
- A reduction sets aside the JSON size of its registered output components (`ReducedValues`).

The fixed header of a probability point covers its array manifests, scalar summaries, the growth of its saved-array rows and its payload-reference rows at their largest valid encoding. Each point's job text and any bytes beyond that bound are counted when the outcome is saved. An unsupported reduction or a reduction with unresolved output shape fails before native preparation. The data set aside for saving and the working memory of the execution are checked separately.

### Register lifetimes and workspace

Register `location` and `role` specify, per location, the logical width of system, clean and dirty qubits. Allocate, Release and reuse determine the peaks. Quantum width is not converted into statevector bytes or into wires of a compiled circuit. Declared additional quantum workspace is included, and unknown clean or dirty requirements stay unknown.

Classical registers remain live from their definition until the experiment ends. Outputs of a branch, or of a loop that may run zero times, may or may not be live and contribute a conservative storage bound. A guaranteed positive direct symbolic Repeat exports the same availability as IR.

An empty Reset has no events or depth layer. A nonempty Reset has one layer. For a valid unresolved width that may be zero, its depth remains the symbolic min(1,width). Measure keeps its check that the result width is positive.

The fold of quantum register lifetimes keeps running sums of widths by role and location. Unresolved widths keep the multiplicities of their expressions, so Release removes the register's formal contribution without symbolic subtraction. Wire membership and equal lifetimes across branches and loops belong to the Program check. The fold does not copy the complete set of live wires at every Allocate or Release. One hundred one-bit registers therefore need only a compact running subtotal, and symbolic peaks keep their binding context.

The `Workspace` entries of a chosen definition give the bytes that one call needs at the same time. Parallel calls sum them per location, and serial calls reuse them. `ResourceContext.resident` holds the declared input, analysis, I/O, materialization or stored (`purpose="stored"`) payloads that stay in memory for the whole workload. The fold allocates no entry. Missing block workspace or classical-stage workspace stays unknown. `capacities` keeps `Limit` declarations for a later assessment. The estimate does not combine device capacities or claim feasibility. An 8 GiB device cannot host a declared 10 GiB peak merely because a second 8 GiB device exists.

### Reachable definitions and the estimator's own work

`defined_selections` lists the identifiers of the chosen definitions that may be reached, excluding those under a Repeat or measurement batch known to run zero times. Its upper subtotal of construction work covers these distinct declarations. The list is distinct from the native definitions that lowering built, which its preparation record lists, from dynamic construction replay and from the hidden cache of base gates. `work_units` ([work units](../glossary.md#work-units)) and `evaluated_contexts` report the fold's own bounded operation counts, which are neither CPU time nor measured memory. The fold's work limit grows in proportion to the Program's own checking work, as described in the engineering constants.

### Pauli-mask storage example

A metadata-only case with $q=60$ and $M=10^6$ (`tests/test_resource_fold.py::test_metadata_only_law_and_current_mask_storage`) declares the current raw storage of Pauli masks as two uint64 words and a complex128 coefficient per term, 32,000,000 bytes in total. It reads no payload. The figure excludes the workspace for merging terms, indices, copies and Python object overhead, and it does not measure the cost or throughput of reading the input.

### Value domains

Concrete resource quantities are real and nonnegative. Exact cardinalities are integral. Exact `expected_operations` and estimated or upper-bound resource values may be fractional. These restrictions belong to resources, while generic `Fact` values remain usable for signed and complex quantities.

## Execution accounting {#execution-accounting}

### Count-likelihood index

The count-likelihood check keeps, in the Run, an index built from the preparation records and the identities of the measurements. The fixed random streams of work already committed and set aside cannot be used for another independent sample, even if the result of that work is uncertain or never collected. Completed observations update that index once, and reopening rebuilds it once when the check is next needed. The index is not saved as a second observation history, and it does not prove independence.

### Limit amendments

Every increase of a limit appends an immutable `LimitAmendment` to `run.limit_amendments`. It records the complete old and new limits, its sequence number, a timezone-aware timestamp and the counters immediately before the commit, namely:

- circuit preparations,
- circuit measurement attempts,
- explicitly prescribed raw shots,
- saved data bytes,
- pending output bytes.

The record refuses circuit and shot counters that exceed the old limits, and saved and pending bytes that together exceed the new `max_data_bytes`. Those bytes can exceed the old limit ([Saved data beyond the limit](#saved-data-beyond-the-limit)). Failed and unused preparations count, and so do set-aside and uncertain measurements. The work of classical routines and unknown provider-managed sampling do not become circuit or shot counts. Equal values change nothing.

The new limit and its single history row commit together, and their metadata must fit the new data limit. When the check or the write fails, neither change takes effect. Recording a limit amendment uses saved bytes, so later writes can require a larger limit. `run.trace` and each Result's data keep the limits and the part of the amendment history that existed when they were captured, so raising the Run's limits later does not alter an earlier Result.

`run.extend_limits(...)` sets new cumulative limits and returns no work already counted to the budget. Saving and reopening keep the ordered amendment history, both for a Run that started in memory and for a Run with a folder.

To keep the limits and amendments it captured, a completed Result needs only a marker of the history length and the captured byte counter beside the saved Result, without another full trace or copy of the arrays. A reopened Result keeps its own identity and observations and is attached to the Run's trace as saved, apart from that marker and byte counter. Events and submissions that the Run revised after the Result, for example through a later `run.cancel()` and its refresh, appear there with their later status, and so does that cancellation request.

### Recovery of interrupted attempts

If an interrupted attempt has no retrievable outcome, `resume()` and `wait()` raise `RunFailed` with `stage="recovery"` and `status="uncertain"`. This applies to interrupted classical routines and local Aer calls without a recoverable backend job. The error names the original attempt and the saved Run, and it keeps the recorded failure text, the observations and the counted work.

A Method may still return a valid partial Result before this check. Remote work with a locator that can be refreshed, or with a supported way to reconcile the submission to that locator, stays pending. The order of the writes to the run log behind these recovery rules, and what a crash between any two of them leaves behind, is described in [Write order and crash windows](#write-order-and-crash-windows).

For a reopened synchronous Aer attempt without a job locator (next paragraph), the recorded failure text is the one written on reopening, which states that the in-process result is unavailable. It does not assert that the underlying execution failed.

When an uncancelled Run reopens an interrupted synchronous Aer attempt with no saved job locator, its in-process result is unavailable. If the Method cannot return a valid Result from the saved data, both `resume()` and `wait()` raise `RunFailed` with `stage="recovery"`, `status="uncertain"` and the original attempt identity in `attempt`. The exception includes the attempt record in `trace`, the saved Run directory and the Run's exposure.

Reopening marks the submission `failed` with `results_consumed=True` to record that its output cannot be retrieved, and releases its pending output-byte reservation. Detached submissions keep that reservation while their original job can still supply output. The attempt stays `uncertain`, and its job, circuit and shot counts stay in the exposure.

Inspect the saved evidence or cancel this Run. To execute the Plan again, start a new Run. Nothing is resubmitted in the original Run.

NWQ-Sim can recover a lost launch acknowledgement from the original submission UUID even when no job locator was saved.

## Report reader limits {#report-reader-limits}

### Method discovery in the CLI and in Python

A missing or ambiguous registration raises an error, and discovery does not fall back to another registration. Discovery of the built-in Methods reads the same configuration as the Python exports. In Python, discovery returns the immutable registration records themselves, and a compact display does not replace them with strings.

### Saved report reader

`report PATH` reads `result.json` through the archive JSON reader, checks the shared format and prints the saved metadata. The observations were joined to their preparation records and attempts when the Result was saved. Arrays, native circuits and caches of the iteration code are not loaded.

## Saved run mechanics {#saved-run-mechanics}

### QHD constrained-run directories

With `solve_augmented_lagrangian(..., directory=path)`, every inner Run of the augmented-Lagrangian layer is created with `prepare(..., directory=...)` under `iterations/<k>/run/`, or `iterations/<k>/levels/<z>/run/` with refinement, and has its own run log ([Continue an interrupted run](../run_archives.md)). The directory also holds `problem.pickle` and the outer record `controller.json`, which stores the arguments of the run, the configuration of the backend of every inner Run and the rounds and levels that have completed.

A noisy Aer backend's model is saved once as `noise-model.json`, in the form that `run.save` uses ([Aer](../aer.md#noise)). After each completed round or level, and once more when the run ends, the layer writes the new outer record to a temporary file and renames it over the previous one, so an interruption leaves one of the two complete records.

The outer record repeats no observation of the Runs, and its size grows linearly with the completed rounds and levels. It is rewritten after each of them, so the bytes written over a run grow with the square of their number, while the directory keeps one copy. The per-level `tables.json` files contain generated table-stage data. Their total saved size is the sum of their UTF-8 file lengths and grows with the number of saved levels and their table sizes. They belong to the outer layer and are not counted against the inner Runs' `max_data_bytes`. Their save and load memory is checked against the level Method's `max_bytes`.

In a refinement run directory of `refine_box(..., directory=path)`, each level also writes its table-stage data once as `levels/<z>/tables.json`, which holds the search model's unscaled support tables, their evaluation count and, when it is rational, the refinement's constant C. A resumed level in progress reads these tables instead of evaluating them again, and the refinement takes C from the first level's file. Saving and loading a level file are checked against the level's `QHD.max_bytes`, with the earlier levels' Results counted as live data.

`resume_augmented_lagrangian(path, backend=...)` reads the constraint preprocessing and the check counts that the first call saved in `controller.json` and does not evaluate the setup's support tables and summand scans again. `resume_augmented_lagrangian` then binds the model saved in the directory, with its errors and basis gates, to its own copy of that backend for the Runs it creates, as `load_run` binds a Run's saved model for the reopened Run. Every round is therefore lowered to the Aer target of the original Runs. `resume_augmented_lagrangian` reads the files that the layer wrote as they are, including the saved preprocessing and check counts, which it does not recompute, and does not detect an edit.

### LCHS route names and records

The four route fields of `LCHS` (`ham_evo`, `init_prep`, `lcu_prep` and `estimator`) accept a route name or the record of that route's options (`src/nwqlib/algorithms/lchs/route_options.py`). Method validation replaces a name that has a record by the record with default options before the content hash is computed (`LCHS._route` in `src/nwqlib/algorithms/lchs/method.py`), so `"trotter"` and `Trotter()` give one Method, one content hash and one saved form. A saved record carries its fixed `kind` field, which selects the record type when the Method is loaded. Names without options, such as `"auto"` and `"direct"`, are saved as names.

### ADAPT reanalysis of saved observations {#adapt-reanalysis-of-saved-chunks}

During reanalysis, ADAPT checks each saved observation against its query. The `Plan` keeps only its most recent resolution, so a forward pass over Q distinct queries normally resolves Q points again, even when a query supplies several adjacent observations. Saving a quantum Result also derives the query constructions needed to check its saved data. These passes use the data already collected and do not run the quantum circuits again.

The matrix stage validates each original query before assembly and passes one current matrix to projection. That temporary matrix is released after use and is not saved as another history, and restoring an interrupted projection rebuilds it from the original observations. Mutable Qiskit `Gate` definitions stay in the private Run cache for continuation and are excluded from public Result data.

## Saved formats {#saved-formats}

### Checks at save, load, analysis and first read {#checks-at-save-load-analysis-and-first-read}

These checks of saved Results and Runs add to the checks that [Saved folders are read-only](../saved_evidence.md#saved-folders-are-read-only) lists for every load.

| Check | When |
| --- | --- |
| The Method's archive hook reconstructs its selected inputs and saved computation data. For example, LCHS (linear combination of Hamiltonian simulation) restores its selected `LCHSData` parameters, PREP tensors and periodic Strang payload ([LCHS guide](../algorithms/lchs.md#explicit-checks-and-saved-results)) | Every load |
| A counts observation requests at most $2^{63} - 1$ shots, the int64 maximum of the weights that `ObservationChunk.histogram()` returns, and each of its counts and their exact total are at most its requested shots | When the observation is created and when it is loaded |
| The joins of observations to their preparation records and attempts, including the unit bound of exact probabilities | When an observation is created and before a Result is saved. Loading does not repeat them |
| QHD's observed masses against the roundoff window of their executions (`validate_analysis_masses`) | When QHD analyzes them, not when a Result is loaded |
| The block order and byte count of a reopened Run's saved array | When the array is first read from the run log. Reopening registers each saved array without reading it |

A trajectory readout is saved with the observation of every declared point. The collection of these observations, in the preparation record's point order, must be the one that the readout's completed attempt names.

### Run archive format {#run-archive-format}

Current loaders support Run format 26 (`nwqlib.run/26`) and Result format 19 (`nwqlib.result/19`). In both, a classical routine declaration records `application_bytes`, the application record bytes that each invocation sets aside. Both formats keep the history of limit amendments.

The Run format reserves the cache filename prefix for the Run. Each row of the run log stores the byte size of its JSON text in a column written with the text, and the size limits and saved-data totals read that column without reading the text. With each prepared Aer circuit, the format stores the prefix phases of its saved trajectory states and its thread cap. The run log keeps the initial limits and every later amendment.

In both formats, the ADAPT iteration state has the checkpoint format `adapt_gcim/4`, with one field per decision-history record ([Checkpoints of the iteration state](#controller-checkpoints)). Archives of earlier versions, v1.0.3.post2 included, which saved `adapt_gcim/3` with the whole history in one field, are refused by their format numbers. A state of another checkpoint format is refused when a Run resumes, when it retries an interrupted analysis and when its saved data are reanalyzed. The refusal message names the unsupported format and differs from the message for a different Plan or runtime.

`run.json` contains `{format, selection, limits}`: the format, the name of the selection file and the execution limits in force when the folder was written. The manifest has a fixed set of scalar fields. The selection file, normally `selection.json`, holds the Method name and the record returned by the Method's archive hook. The built-in hooks put the `Plan` record in that record and hold or name the selected data there. The header of the run log stores the original Plan identity, which is compared with the Plan restored by the Method hook.

A Run writes the manifest as `run.json.partial` and then renames it to `run.json`, which replaces the file atomically within one filesystem, before it commits the header of its run log. A creation that a `max_data_bytes` refusal or an interruption stops before or during that write therefore leaves no `run.json`, and a folder with `run.json` holds a complete one. For a folder with `run.sqlite` and no `run.json`, `load_run` adds a note that the creation of the Run stopped before any preparation or measurement. The partial file stays and counts among the folder's saved file bytes.

`run.sqlite` is the run log, which holds the current limits, the preparation and observation records, cache references and the completed Result when present. An observation row leaves out its readout declaration, which its preparation record stores, and reopening restores the declaration from that record, so a readout with many labels is stored once per preparation. The adjacent `.lock` file lets only one process at a time hold the Run open.

These files and their referenced payloads form one Run, and `run.json` alone is not sufficient for continuation.

### Arrays and trajectory observations

Probability readouts store their numerical values in binary arrays. The observation (`ObservationChunk`) contains the array manifests, the outcome layout and scalar summaries of the probabilities. Dense probabilities use outcome positions as indices. Sparse probabilities use sorted unique integer indices.

The first selected probability qubit is least significant in its outcome index.

Saved reports describe these arrays without loading their values. Counts keep one JSON count record per stored outcome.

A trajectory readout saves one observation per point. Each names its point ID and resolved boundary, so a saved value maps to its body, point and preparation record after reload, and the point observations share the completion, preparation, shots and native work of their acquisition. A point observation stores only its own point's readout declaration and the content hash of the trajectory declaration, which the preparation record stores once.

A saved numerical array has one payload in the run log, committed with its manifest and completed observation. An in-memory Run saved later writes those same payload bytes and associations in one transaction, and no second NPY file is written for the array.

Run loading registers each saved array without reading it. Its first use reads the saved blocks once per payload digest into one read-only buffer. This read checks block order and byte count without recomputing the digest or scanning the values, and each manifest gets a view of its own dtype and shape. An array first used after the Run is closed is read through a read-only connection to the run log, and an array already read stays readable.

Run loading also registers the saved circuit file of each prepared circuit without decoding it, and the circuit is decoded at its first submission or inspection.

A reopened Run reads the bytes of an array already saved in the run log under the Run's data limit the first time the array is used, for example by `run.artifacts.get(manifest)` or `ObservationChunk.histogram()` of a probability observation, and keeps one copy of each payload for the Run's lifetime.

Loading a standalone Result checks each saved observation array against its manifest for shape, little-endian encoding (`<c16` for complex128, `<f8` for float64 or `<u8` for uint64 outcome indices), byte count and contiguity. A reopened Run checks the shape, encoding, block order and byte count of each array when it is first read from the run log. A mismatch is rejected.

Plan inputs and method-cache arrays, which are not observation arrays, are saved as single files. An explicit Run copy or standalone Result save is a separate requested output and may contain its own payload. Copying a saved Run whose cache rows are all committed copies the files that those rows name under the same names, without decoding or encoding the cached objects again.

### Result archive format

A saved Result directory contains `result.json` and its supporting payload files. The JSON object in `result.json` is `{format, selection, data, result}`, with format `nwqlib.result/19`. It is distinct from the human-readable dictionary returned by `result.report()`. That report is not a loadable archive.

The `selection` entry of this object holds the Method name and the record returned by the Method's archive hook. The built-in hooks put the `Plan` record in that record and hold or name the selected data there.

For example, LCHS saves its node tables, the actions of its classical routine (`host_actions`) and SELECT angle tables in their own JSON file with NPY arrays.

A Run folder uses its separate `run.json` and run-log format, described in [Run archive format](#run-archive-format).

### Circuit entries and Qiskit UCGate compatibility {#qiskit-ucgate-compatibility}

Ordinary native entries use QPY, Qiskit's binary circuit format, and entries containing UCGate or a direct state preparation use the versioned NWQLIB-QPY-UC1 container around a QPY storage representation.

In Qiskit 2.6.0, a native `UCGate` can be written by QPY but cannot be loaded, because QPY passes the gate's matrix table as separate positional constructor arguments, whereas `UCGate` expects one list. This is a constructor reconstruction defect and not evidence of a reversed qubit order.

NWQLib stores an encountered UCGate as a compact QPY instruction carrying its matrix table and explicit reconstruction fields. A file prefix `NWQLIB-QPY-UC1` identifies this versioned container. The reader restores the nominal number of qubits, existing simplified table, active controls, `up_to_diagonal`, label and any already materialized definition. Circuit phase and wire associations remain attached to their original circuit.

Under this SDK's convention, the target is wire 0 and simplified control indices are one-based within the gate, from 1 through `num_qubits - 1`.

Loading does not rerun multiplexor simplification or expand the table to all nominal controls. Saving does not synthesize a UCGate or construct its full matrix.

The same container stores a `DirectPreparationGate` as a QPY instruction of its width carrying its state vector, without its definition, and the reader rebuilds the gate with its definition unbuilt. Raw QPY would store the definition of this custom gate, its direct tree, so saving a Run's definition cache would build a tree of about 1 KiB per amplitude that the execution never used, whereas the state takes 16 bytes per amplitude.

A tree that a backend executed is saved with that backend's own translation, such as the translated definitions of Aer. A reopened Run therefore restores its definitions without building any tree. When it prepares a new point, it sets an opening preparation as the Aer initial state, as a new Run does.

Use NWQLib's archive loaders for these `.qpy` entries, because the prefix makes them containers rather than standalone input for `qiskit.qpy.load`. Circuit files without this adaptation remain ordinary QPY. An old raw QPY entry affected by the upstream bug still reports its original SDK failure, with the entry path. The loader cannot infer missing reconstruction fields from it.

The small `test_native_ucgate_qpy_limitation_canary` test exercises raw QPY on one two-qubit UCGate, without simulation or synthesis. If native loading succeeds or its failure changes, reassess the codec against simplified controls, diagonal flags and executable round trips on that SDK.

### Method record formats

The archives of the following built-in Methods use these formats:

| Method | Archive format | What the archive saves |
| --- | --- | --- |
| QLS (quantum linear system solver) | `qls/10` | The Plan stores `QLS.phase_tol` and the phase recipe `QLSReconstruction.phase_recipe`. The synthesized phases are saved once with the Run's data and with a saved Result, under the `qls_phases` context of the Method |
| ADAPT | `adapt/10` | The commutator rows of all pool members, once, as four NPY arrays beside the Plan record. `AdaptReconstruction` has schema version 8 |
| QSCI (quantum-selected configuration interaction) | `qsci/5` | A guided Plan saves the input and measured-basis Problems and its generated preparations. A Plan of supplied counts stores them once as outcome, count and setting-boundary arrays with the setting records. The basis, coefficient and per-determinant arrays of the analysis are saved once as NPY files with the Run's data and with a saved Result. For frontier enrichment the final arrays cover the measured and added determinants, and the scalar records distinguish the original measured correction from the final Ritz solve |
| QPE | `qpe/<estimator>/9` | The archives also store the selected polar base of a unitary input. QCELS (quantum complex exponential least-squares) keeps analysis source `qpe.qcels.analysis` version 3, and the other estimators use `qpe.analysis` version 3 |

The preparation record of each QLS circuit lists the identity of the synthesized phases in `LogicalPreparationReceipt.evidence`. Earlier development formats require their original source code and environment.

The outer record of a QHD constrained run uses `qhd.constrained_run/6`, and that of a standalone refinement uses `qhd.refinement_run/7`. A saved constrained-result archive uses `qhd.constrained/5`, and a saved standalone refinement archive uses `qhd.refinement/5`, both with inner QHD Results in `qhd/8`. These format names belong to the layer and Method records, separately from the common Run and Result formats.

## Backend adapter contract {#backend-adapter-contract}

### Adapter rules

Every connection implements one adapter contract, stated in the module docstring of `nwqlib.backends.connection`. The shared execution code in `nwqlib._prepared_execution` saves the intent, locator and observations around each adapter call and relies on these rules.

| Rule | Failure it prevents | Code |
| --- | --- | --- |
| Readout, shots and batch shape are checked before preparation, upload or submission | Provider work spent on a request that cannot produce the chosen observation | each adapter's `target_for` and `admit_batch` |
| For a counts, Pauli expectation or probability readout, `target_for` decides from the readout kind and shots and the adapter's own configuration, and treats a probability readout and its amplitude form alike, so `prepare_static` checks one point for a batch that fixes these for all its points | A point refused only at its own preparation, after earlier points ran | each adapter's `target_for` |
| Intent and the submissions set aside are saved before one create request, and NWQLib never retries a create request. The IBM SDK's own safe retries are described in [IBM Runtime](../ibm.md) | A duplicate job after a lost acknowledgement | `submit_detached` and each adapter's `launch` |
| A lost acknowledgement is matched only by the label written at launch. No match or several matches leave the intent uncertain and counted | Binding another job, resubmitting, or refunding work whose outcome is unknown | `refresh_submissions` and each `reconcile` |
| Refresh reads the original job, saves each completed item once and keeps earlier items when a later item fails | Duplicate or lost observations | `refresh_submissions` and each `refresh` |
| Cancellation is one request to the original job before its read, confirmed only by later status, and the submissions stay counted. An exception from the request stops neither that read nor the other jobs' requests | Treating a request as a confirmed cancellation or a refund, or losing a finished job's result to a refused request | `Run.cancel`, each `cancel` and `cancel_preparation` |
| Measurement maps and bit order are translated in one decoder per adapter | Reordered bits or mixed registers | `_decode` for IBM, IonQ and Nexus, `_submit_aer_execution` for Aer, and `NWQSimBackend._result` with the runner for NWQ-Sim and Slurm |
| Gate-angle units are fixed at preparation | IonQ native gates read in the wrong unit | `IonQBackend.prepare` keeps native turns and lowers QIS gates in radians |
| Bytes that NWQLib reads or parses are checked against the byte limit before the read or parse | Unbounded provider responses or saved payloads | `run.check_data` calls in each adapter |
| The qualification notice states offline versus live evidence once per Run | Reading an offline transport check as a live test of the device or site | each adapter's `qualification_notice` |
| A backend whose `kind` is not in `LOCAL_SIMULATORS` gets `PAID_BUDGETS` (512 circuits, 1,000,000 shots) for each circuit or shot budget that the given `ExecutionLimits` leave unset, a backend without a `kind` included. Adapters declare no budget of their own, and a provider's hard limits are refused in the adapter's own checks | Unbounded paid work on a backend whose charges NWQLib cannot know | `execution.with_paid_budgets`, called by `Run` before its header is saved, and each adapter's `target_for` and `admit_batch` |

### Data-limit checks before the charge and the intent {#data-limit-checks-before-the-charge-and-the-intent}

An adapter whose request size follows from what is already known defines one or both optional hooks. `admit_preparation` runs before the preparation charge and its random draw, and `admit_submission` runs after `admit_batch` and before the submission intent. A refusal from either counts nothing, sets nothing aside and leaves nothing uncertain. `Run.extend_limits` lets the Run continue after a data-limit refusal. A size known only from native translation stays in `prepare`, after its charge.

| Adapter | `admit_preparation` checks | `admit_submission` checks |
| --- | --- | --- |
| IBM Runtime | The requested options as JSON, and for a counts readout the decode scratch of a returned PUB. The size of a circuit's QPY copy is not known yet, so `_qpy_buffer.run_qpy_buffer` compares it with the memory and data limits when the SDK writes it, after the charge | No hook |
| IonQ | In a Run with a folder, the QPY buffer and its copy | The whole job's encoded request against its byte limits |
| Nexus | The download and decode allowances that follow from the requested shots | The saved program references and the job description |
| NWQ-Sim | No hook | One runner request: the input written once and read by each rank, and the output |
| Slurm | No hook | The spool files, the scheduler reply and the runner's output |

The `launch` of Nexus repeats these checks after the intent and before any remote call, so an error there leaves the attempt uncertain with no job. NWQ-Sim repeats its batch check, and Slurm checks the scheduler reply.

On the two offline Nexus test doubles measured, the Run's saved total (71,786 and 80,213 bytes) exceeded the largest value of its `admit_submission` (1,652 bytes), so an earlier data check refused first. The program reference on the live service was not measured, so this hook stays as the check for a reference that exceeds those totals.

### Nexus preparation stages

Called on their own, the upload and compile methods of `NexusBackend` save none of the records that make execution recoverable, so the shared execution code records each of the following steps itself. Upload and compilation are preparation work, not quantum executions or measured shots.

| Stage | Saved before the outgoing request | Acknowledgement / continuation |
| --- | --- | --- |
| Local selection | Preparation ID, snapshot, original observation and register maps, and `NexusPreparationData` with pytket `Circuit.to_dict()` JSON | `prepare_local` converts the circuit, as the note below the table describes |
| Upload | Upload intent, exact local data, project, unique `nwqlib:upload:<id>` name | `upload` returns public `CircuitRef` JSON. Save it before compilation |
| Compile | Compile intent, acknowledged input reference, target/configuration, optimization level, `nwqlib:compile:<id>` name | `start_compile` returns a `JobLocator`. Save it before refreshing |
| Compile pending | Original locator and input reference | `refresh_compile` returns `BackendRefresh`, with no repeated upload or compilation |
| Compile complete | The input and output that the completed result associates | `refresh_compile` returns `NativePreparation` holding the compiled `CircuitRef` in `provider_options_json.compiled_program` |
| Execute | The accepted submission and the ordered list of programs and shots | `launch` returns an execution locator immediately, and the shared execution code saves it |

In the local selection stage, `prepare_local` takes these steps:

1. It replaces each dense `UnitaryGate` by its exact synthesis from the Run's synthesis cache (each distinct matrix synthesized once per Run object, its work counted in the Run's `synthesis_work`).
2. It uses public Qiskit `transpile` to `u`/`cx` at optimization level 0.
3. It then invokes the public Qiskit-to-pytket converter once, without simulation.

`reconcile_preparation` queries the original name and project. Compile-stage reconciliation also requires `input_ref_json`. `reconcile` checks the execution association. Both inspect at most two matches through the public paginated iterator. No match leaves the intent unresolved, and multiple matches raise. Neither case permits an automatic replacement upload, compile, or execution.

`upload` and `start_compile` require an `acknowledge` callback from the shared execution code. `upload` calls it with the circuit ID and `start_compile` calls it with the `JobLocator` immediately after the SDK returns, before the serialization and limit checks that can fail. After an upload acknowledgement followed by serialization failure, `restore_upload` reads that same public circuit ID and never uploads again. `restore_preparation` parses the saved provider model. `refresh_compile` takes a `load_data` callback and invokes it only after successful terminal compilation and output association, so queued refreshes do not load the saved circuit JSON.

### NWQ-Sim runner protocol

The runner protocol is `nwqlib.nwqsim/3`. Amplitude output uses a separate interleaved binary64 file, and a probability marginal a separate dense binary64 file of $2^k$ values, one per outcome of the $k$ observed qubits.

Bit zero of a marginal index is the first observed wire. For observed wires `(0,...,k-1)`, a native basis index contributes to `x & (2**k-1)`. Unobserved high bits are summed into that bin. The native index itself is the bin only for an identity-ordered full-register observation.

The result names each file with its dtype, element count and bytes, and the adapter checks them before reading it. The runner removes the files of an attempt that ends without its terminal result.

The U/CX request writer encodes one compact JSON gate at a time and refuses the request before writing a gate whose bytes, added to those already written and the closing suffix, would exceed the byte limit. Gate parameters are checked to be finite when the gates are read from the translated circuit.

With MPI, rank zero alone forms the histogram and writes it. It projects each outcome onto its classical bits in the sampler's outcome array, sorts that array and counts runs, so each distinct outcome is formatted once.

After a local launch intent loses its acknowledgement, the adapter checks the file metadata and the existing child process through `can_reconcile`, without a replacement launch or refund.

### NWQ-Sim trajectories

For a CPU/SV trajectory, the adapter marks each point boundary of the bound body with a labeled barrier, lowers the body through its last point to U/CX once, and reads each boundary's native gate position from its barrier. Nothing after the last point runs. A view's tail is lowered once, and its inverse is the reversed, adjointed tail of that lowered sequence. The runner evolves the gates between consecutive boundaries with one NWQ-Sim call each, without resetting or renormalizing the state, and applies a view's inverse only when a later point follows. Pauli values are keyed by point and label, each marginal is a dense binary64 file and each saved state a complex128 file.

The provider-status row is committed first, and the outcome write replaces it with the completed rows. Acknowledgement, status and outcome writes are counted at their encoded size while the output bytes remain set aside, and they are saved even beyond `max_data_bytes` ([Saved data beyond the limit](#saved-data-beyond-the-limit)).
