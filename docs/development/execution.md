# Execution and storage {#execution-ownership}

This page is for contributors who change how a [Run](../glossary.md#run) prepares circuits, submits them, collects their results and saves its state. `_prepared_execution.Run` implements this prepare, submit and collect lifecycle once, and the public functions `scientist.prepare` and `scientist.submit` use the same object. No object other than the Run reconstructs a request or changes the work counted against the limits.

An adaptive [Method](../glossary.md#method) chooses each next experiment from the observations collected so far. Its iteration code obtains that experiment through `Plan.resolve`, and its saved iteration state records the information needed to continue.

Backend adapters implement native preparation, submission, retrieval and cancellation. Native means belonging to the backend's own SDK, so a native circuit is the object that the backend executes, such as a Qiskit circuit for Aer or a pytket circuit for Nexus.

| Guide | What to look up |
| --- | --- |
| <span class="section-links"><a id="resource-estimate-bookkeeping"></a><a id="estimate-a-construction-directly"></a><a id="evidence-of-each-count"></a><a id="counting-rules-for-selected-blocks"></a><a id="composition-repetition-and-branches"></a><a id="trajectory-readout-items-and-bytes"></a><a id="register-lifetimes-and-workspace"></a><a id="reachable-definitions-and-the-estimators-own-work"></a><a id="pauli-mask-storage-example"></a><a id="value-domains"></a></span>[Resource estimation from a circuit description](resource_estimates.md) | Check [counting rules](resource_estimates.md#counting-rules-for-selected-blocks), [register lifetimes](resource_estimates.md#register-lifetimes-and-workspace) and [the estimator’s own work](resource_estimates.md#reachable-definitions-and-the-estimators-own-work). |
| <span class="section-links"><a id="report-reader-limits"></a><a id="method-discovery-in-the-cli-and-in-python"></a><a id="saved-report-reader"></a><a id="saved-run-mechanics"></a><a id="qhd-constrained-run-directories"></a><a id="lchs-route-names-and-records"></a><a id="adapt-reanalysis-of-saved-chunks"></a><a id="saved-formats"></a><a id="checks-at-save-load-analysis-and-first-read"></a><a id="run-archive-format"></a><a id="arrays-and-trajectory-observations"></a><a id="result-archive-format"></a><a id="qiskit-ucgate-compatibility"></a><a id="method-record-formats"></a></span>[Saved Runs, Results and reports](archives.md) | Find [format checks](archives.md#checks-at-save-load-analysis-and-first-read), [Run files](archives.md#run-archive-format), [Result files](archives.md#result-archive-format) or [QPY circuit entries](archives.md#qiskit-ucgate-compatibility). |
| <span class="section-links"><a id="backend-adapter-contract"></a><a id="adapter-rules"></a><a id="data-limit-checks-before-the-charge-and-the-intent"></a><a id="nexus-preparation-stages"></a><a id="nwq-sim-runner-protocol"></a><a id="nwq-sim-trajectories"></a></span>[Backend adapter contract](backend_adapters.md) | Check [submission limits](backend_adapters.md#data-limit-checks-before-the-charge-and-the-intent), [Nexus preparation](backend_adapters.md#nexus-preparation-stages) or the [NWQ-Sim protocol](backend_adapters.md#nwq-sim-runner-protocol). |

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

A Run submits only handles that it prepared or restored. `_own_handles` checks the whole batch against the objects registered in the open Run before restoring any native circuit. A saved copy can share the same Run ID and identical preparation records, so comparing IDs alone would let one copy execute a circuit from the other.

The shared submission code calls `Method.before_submit(plan, prepared_tuple, run=run)` once before new acquisitions start. The call comes before the code commits the submission intent (the record of a submission that the Run writes before contacting the backend) and before any backend work. `prepared_tuple` holds one prepared circuit on a synchronous backend, which returns the result from its submit call, or the whole batch on a detached backend, whose jobs run outside the process and are retrieved later. Retrieval never repeats this hook.

A Method uses the hook to keep each sample set valid under the Method's definition.

For example, QPE (quantum phase estimation) and finite-Pauli sampling whose shot count was chosen from an `Accuracy` reject a known reuse of a fixed random stream, including data that completed but was not used and attempted work whose outcome is uncertain. Distinct UUIDs, circuits or seeds, or equal histograms, do not establish independence.

Lanczos, FixedGCIM and QFD can combine additional counts in an explicit analysis. ADAPT reuses measurements from its own growth steps and needs fresh draws for new queries and stages. These Methods call `Run.admit_count_preparations(prepared, likelihood=False)` to check for known reuse of a fixed stream, leaving stronger likelihood checks to the Methods that need them.

The Run indexes fixed sampler seeds in `fixed_seeds`. Each entry identifies a setting awaiting submission, a query with a checkpoint whose preparation is counted, another preparation or an attempt. An attempt counts even if its outcome is uncertain or uncollected. When a seed matches, the Run compares the same producer information as `CountsSources` (seed, backend configuration, target, compiler and environment) without constructing an identifier for every observation. A circuit cannot take a stream already used by an attempt or reserved for another query. A static setting can accept a direct submission that `_adopt_manual_attempts` would use for that setting.

Two Runs of one `Plan` start with the same random state. On Aer, NWQ-Sim and Slurm with NWQ-Sim, the runtime seed fixes the sampling stream. For a setting awaiting preparation, only that seed is available to compare. A Plan with only exact or provider-estimated readouts needs no entry for these settings. The preparation charge of an RWPE step or ADAPT growth query saves the query's runtime seed with its checkpoint number, and the seed enters the index with the charge, so a preparation that stops before its record is saved keeps its seed for `run.resume(rebuild_preparations=True)`. `Run._next_seed` skips occupied seeds. Reopening the Run rebuilds the index from preparation charges, attempts and workflow rows. A seed that a controller checkpoint holds before the query's preparation is charged is not in the index, so a direct preparation with an explicit seed can take it if the Run stops between that checkpoint and the charge. The query then cannot be measured with its saved seed in this Run.

For a static Plan, whose list of experiments is fixed at planning, the inherited execution code asks a Method's `reduction_allowance` hook again before it submits an existing preparation, including one that a reopened Run submits, so the acquisition is checked against the allowance and the limits in force at submission.

The Run checks the work outstanding before each new step. For a static Plan of $N$ circuit points requesting $S$ raw shots in total, the full request is $(N, N, S)$ in units of circuit preparations, circuit execution attempts and raw shots. For a pilot and main stage with $k$ settings and $B$ shots across the stages, the request is $(2k, 2k, B)$, or zero when there is no measurement. A row covers one preparation once it has a preparation record or a saved remote preparation. Once it has an attempt, it covers that attempt and its requested shots. A local charge without a record leaves the preparation outstanding. A trajectory has one attempt for all its points.

`Run._recount_rows` updates each total by the change in the row's share after the write commits and rebuilds the totals once on reopening. `_admit_static_workload` and `_admit_stage_workload` subtract these totals from the request. `Run.check_capacity` adds the remainder to all counted work, including unused and uncertain attempts. It compares the first two entries separately with `max_total_circuits` and the third with `max_total_shots`. For [prepared-circuit memory](#prepared-circuit-memory) the first check covers the remaining points together. The Run checks `max_data_bytes` incrementally because summing upper bounds on unknown outputs can rule out a Plan that fits.

- If the budget for a new stage is too small, the Run keeps the previous measurements and counts nothing for the stage. Raise the limit with `Run.extend_limits` and call `Run.resume` to continue.
- A data-limit refusal while saving an already counted preparation leaves that preparation counted without a record, and `Run.resume(rebuild_preparations=True)` prepares it again ([rebuild an interrupted preparation](../run_archives.md#rebuild-an-interrupted-preparation)).

Each submission intent then records the circuits, shots, jobs and provider-managed sampling before execution. After the intent, the Run handles these cases:

- A failed call updates the attempt's event (`ConsumptionEvent`) and its submission record (`SubmissionRecord`) together.
- A lost acknowledgement leaves the submission uncertain, that is, with an outcome that cannot be established, and keeps its original job locators (`JobLocator`, the provider's identifiers of a job).
- A refresh reads the original job. If the adapter returns decoded items together with an error, the Run validates and commits those observations before raising the error. The result keys of one read are checked together first, and an unknown or repeated key commits nothing of that read. When every key is known and appears once, each returned item is decoded and validated on its own, the points of a trajectory together. An item that fails is left out of the commit, together with the arrays it queued, keeps its reservation and is read again later, while the items that passed commit. Previously committed results stay available.
- One job's read, query or decoding error is recorded on its submission, and the pass goes on to the other pending jobs. After the pass, the first job's error is raised as itself with a note that lists the other failed jobs, the number of new results and the Run's folder, and `Run.resume` does not call `Method.execute` after it. A failed write to the run log sets `storage_failed` and stops the pass at once, with or without a cancellation, because the in-memory state may no longer match the run log. An interruption such as `KeyboardInterrupt` also stops it at once.

Repeated collection neither duplicates observations nor reduces the Run's exposure, its counts by outcome of the jobs, circuits, shots and provider-managed sampling it has submitted.

## Execution limits

`ExecutionLimits` bounds the work that a Run counts and the data that it saves. The data limit admits new work and new records. It is checked at these points:

- before an array that a Method saves,
- before output that a backend job has not yet returned is reserved,
- before a native payload is saved,
- before other writes to the run log.

The rows that record work already admitted, such as its status, failure or outcome, are counted but never refused by this limit ([Saved data beyond the limit](#saved-data-beyond-the-limit)).

The simulator memory field (`simulator_memory_mb`) is passed to the simulator and does not bound the memory of the whole process. When a Run's limit changes or it reopens on a machine with a different default, `AerBackend.execution_options` passes the current limit to the next job. Before the attempt of such a circuit, `_admit_execution_memory` repeats the memory checks of steps 2 and 7 of [Checks before native preparation](#checks-before-native-preparation) with the circuit's width, readout and recorded thread cap. It also refuses a circuit whose first direct state preparation is set as the whole initial state when that set state does not fit, because preparing again under the new limit would build a circuit for the state. A counts simulation is left to Aer's own check of the value it receives. For provider estimates, sampling that the provider manages is counted separately from explicitly requested shots.

The result that a simulator returns (for NWQ-Sim, its result packet) records the number of state evolutions it executed, independently of the shot count and of the number of MPI ranks.

`Run.extend_limits` writes only the new current limits and one `LimitAmendment` ([Limit amendments](#limit-amendments)) with a fixed set of fields, in one transaction of the run log. It records the known counters in the amendment before the commit, and the Run's limits and amendment history in memory change only after the commit succeeds. Limits equal to the current ones write nothing. The encoded size of an amendment counts against `max_data_bytes`, and an amendment does not copy the earlier amendments, the trace or arrays.

The header of the run log holds the initial limits, and reopening restores the saved current limits and the amendment history before the Run continues. A saved completed [Result](../glossary.md#result) records the length of the amendment history and the byte counter at the time it was captured, so raising the Run's limits later does not change the limits that the Result reports.

### Prepared-circuit memory {#prepared-circuit-memory}

Before a point's charge, or before the first new work of a static Run, the sum `held + kept + temporary + new static definitions` is compared with the Method's `max_bytes`, or with the physical memory when that is `None` (`_admit_circuit_memory`), so a refusal counts nothing. A call without an estimate does not switch the comparison off, and the refusal says how much it left out. For a static Run, the comparison covers the points not yet prepared (`_admit_static_workload`), so `prepare(settings="first")` leaves the whole-Plan comparison to the first execution. An explicit rebuild, a direct preparation or a change in simulator memory requires a fresh comparison before further execution. Only a complete readout and memory pass supplies the totals cached in `static_need`. The estimate and its scope are listed in [engineering constants](../ENGINEERING_CONSTANTS.md#prepared-circuit-memory-estimate). It is calibrated on Aer, and it is not a bound on process memory.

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

For ADAPT, `run.resume(reanalyze=True)` records the retry in `analysis_retries` before a second checkpoint clears `analysis_in_progress`, resets `stop_reason` and `pending_labels`, and updates the `final` stage when needed. Reopening uses `load_run_context` for the computation caches. The ADAPT iteration code reconstructs its growth measurements from attempts linked to its checkpoints.

Under `ADAPT.sampling`, the pilot counts and the shot allocation of the final stages are top-level fields of their own, `pilot_counts` and `shot_allocation`. ADAPT names `pilot_counts` when the stages start and `shot_allocation` when the stages start and when the allocation is decided.

A checkpoint made while ADAPT acquires one observation therefore writes that observation's pending entry and the small fields, and does not encode the pencil, the pilot counts, the shot allocation or the decision history again.

[Lanczos with `SensitivitySampling`](../algorithms/lanczos_guide.md#allocate-shots-by-sensitivity), [FixedGCIM or QFD with `PencilSampling`](../algorithms/gcim_measurements.md#pilot-and-main-shot-allocation) and the final stages of ADAPT under `ADAPT.sampling` use `measure_stage`. Before creating the stage, the Run checks its requests against the backend range and the remaining work of both stages against the Run limits. Then one transaction records each point and its seed in setting order. The key `"<workflow>:<stage>:<index>"`, for example `"pencil_sampling:main:2"`, identifies the row. A row records its preparation and attempt directly. A call resumes after the leading settings already collected (`stage_prefix`).

For each stage, `_admit_stage_requests` compares the smallest and largest fixed requests with the current inclusive range of `counts_shot_range(run)`. Before the pilot, it also checks that the remaining main budget lies between $k$ times the lower and upper limits for $k$ settings. The actual main requests are checked after allocation. ADAPT checks both stages for its selected basis after growth. An interrupted local preparation in the next setting or the saved batching window stops new work until an explicit [rebuild](#rebuild-a-counted-preparation). A batch contains settings from only one stage.

Lanczos saves `pilot_allocations` and `main_allocations` in `lanczos.sensitivity/7`. FixedGCIM and QFD save `pilot_counts` and `decision` in `gcim.pencil_sampling/3`. Each saves its allocation before the main stage and records `analysis_started` before the final calculation. The Run saves the Result once. FixedGCIM and QFD check the complete stage against the analysis budget before marking the calculation as started. If this check fails, reopening the Run checks the same measurements again. A start marker without a Result indicates an interruption. An explicit retry is recorded before the marker is cleared. Lanczos reports additional main shots from the measurements chosen for each analysis, separately from the original allocation. ADAPT records the identifiers of the pilot and main measurements in setting order in `adapt_gcim/7`.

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

Each collected observation has its own positive collection ordinal in the run log, and zero means completed but not yet collected. The collection order is therefore independent of the order of completion and of preparation records, including when completed observations are collected in reverse order. Repeated collection keeps the original ordinal. The saved caches of ADAPT use the Run's canonical observations and rebuild their lookup once on restore, without running circuits or analysis. A standalone Result keeps its own saved copy of its observations and context.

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

A refresh of a detached job splits step 6. It first commits the provider's status and item associations on their own, so they survive a later decoding error. The observations then commit in a second transaction, which sets `results_consumed` for a completed, failed or cancelled job only if the adapter returned no error and every returned item passed its checks. If the process stops between these two commits, the flag is still unset, so the next refresh reads the same job again and skips items already saved.

A direct submission with `prepare_experiment` and `submit_experiment` or `submit_detached` passes through commits 2 to 6 without a workflow row. Before preparing, rebuilding or executing static points, `_adopt_manual_attempts` checks new attempts against their exact Plan points, including bindings. A point keeps an assigned attempt. An unassigned point takes a single matching attempt, collected or not, and replaces a preparation or seed of its row that was never submitted. That preparation stays counted. Only a row whose remote preparation is still compiling waits for it to end, because the end of the compilation joins its record to the row. When several attempts match, execution stops before new work and reports the competing attempts. `run.collect(chunk, primary=True)` records the choice and any new collection ordinal in one transaction. The other choices stay in the run log with their original costs.

The assignment preserves the attempt's current status. A job that failed, was cancelled or ended without supplying a required measurement stops new work, as does an uncertain attempt whose outcome cannot be recovered. `Run.wait` uses the same test (`Run._requires_attempt`) as static execution. Valid observations returned by the job still supply their settings, and a later refresh can retrieve a result that arrives after `terminal_without_result`. A required job still in progress holds back new submissions under `with_batching`.

Before any workflow rows exist, `Run.observations` returns all collected measurements, including those of Methods that submit directly. Once the Run has rows, the view includes their assigned attempts, the collected single direct attempt of each static point without one, which `_adopt_manual_attempts` would join, and the Method's checkpoint attempts in collection order. A submission without a checkpoint of a preparation whose charge names a checkpoint without an attempt is refused before its intent (`_own_handles`), so it cannot use the circuit and seed of the Method's pending step. `Run.completed_observation` reads any saved measurement. `Run.analyze(additional=...)` combines the original observations and explicitly selected measurements in submission order. It checks the acquisition key and contents against the Run's own records, uses each measurement once and attaches the current trace and preparation records to a separate Result. It calls the Method's analyzer on the selected data so that reductions based on the original measurements alone cannot stand in for the new calculation.

`_adopt_manual_attempts` reads new attempts and revisits only unresolved choices. The walk over the points then starts after the leading points that the same Run object has already collected (`static_prefix`). `Plan._static_points(start=...)` reaches that position from the point counts of the experiments and the mixed-radix digits of the axis grids, without building the points before it, so a poll whose next point is still pending reads that point alone. A reopened Run walks the collected points once. Three checks also start after the history that can no longer change. They are the check of `resume` for an uncertain attempt that cannot be retrieved, the check of `wait` for a confirmed failure, which `execute_static` also makes for the attempts that points own, and the check for an interrupted preparation before new static work. They start after the leading attempts that have a saved observation and are not failed, the leading remote preparations that have completed and the leading workflow rows that hold a preparation record, because none of these can change again. Each check then reads everything from the first entry that can still change, including later entries that are already settled, since only the leading run is passed. In a serial run, where only the last job is pending, a poll reads that job's attempts and submission alone. When an earlier job is still pending, the attempts and submissions after it are read too. A reopened Run passes each leading run once. Submissions are saved in the order of their first attempts, so the first error raised is the one that a scan from the start finds.

With a job size from `IBMRuntimeBackend.with_batching`, the Run's `batching` row holds `max_circuits_per_job` and the open window, the keys of the next `cap` points without an attempt in Plan order. `_submit_window` writes the window in the transaction that creates its new workflow rows and seeds (`_static_items`), so a reopened Run with the same size finds the window's points by their rows rather than by counting preparations. While any point has an owned attempt without a saved result, whether in the window, in the window of an earlier size or joined from a direct measurement, nothing new is sent. Otherwise the window's unsubmitted points are prepared in Plan order, and their counts of equal shots form one group when the Method sets the internal class attribute `_independent_points`, which the built-in Methods with a static route set. For any other Method only the rows of one template share a group, as without a size. Each call sends the first group, or its first part when the group exceeds the backend's per-job limit (`fitting_items`). `load_run` with an explicit different size writes the new row before any new work, and the next window opens, under the new size, once the open window's attempts have their results. When the backend reports another size, as one given no choice does for a saved size, `Run._bind_batching` replaces `run.backend` by a copy that reports the size in effect in its private `_run_batching` and keeps the caller's choice, or its absence, in `_batching`. A new Run and `load_run` read only `_batching`, and copies drop `_run_batching`, so a size saved with one folder never reaches another Run.

Remote compilation follows the same order, with the intent first. The intent of each upload or compilation commits before the SDK call. The backend adapter passes the new identity to an acknowledgement callback as soon as the SDK returns it, and the callback commits it before any further work that could fail. An intent without an acknowledged identity is resolved only by reconciliation with the original preparation identity.

Cache checkpoints write new files under unused names, commit their references, and then delete files that no row references. An interruption can leave uncommitted or superseded cache files. Reopening removes those that carry the reserved cache prefix before it counts the saved file bytes. A failed commit removes the provisional files, removes their bytes from the data count and restores the previous dictionary entries. This recovery covers an interrupted process and does not cover power loss.

### Rebuild a counted preparation

`Run.resume(rebuild_preparations=True)` is the caller's request to prepare again a counted preparation that has no record. The request stays set while `Method.execute` runs (`rebuild_requested`), because only an iterating Method knows the work that the rest of its `Plan` needs. `measure_stage` rebuilds the rows of its stage that `_rebuildable` finds, before the stage's next new preparation or submission. A stage row's attempt is written on the row in its submission's transaction, so a direct measurement of an equal point never stands in for that row or keeps it from being rebuilt. It first checks the preparations, measurement attempts and shots that both stages still need, with those rows counted as unprepared (`_admit_stage_workload`), so a Run that cannot finish refuses before the new charge. It then prepares each row again from its saved point and seed, in row order. RWPE checks its current step (`controller._admit`) and takes the new charge under the step's own checkpoint. ADAPT checks the remaining queries of a matrix or candidate-row stage, a screen or one energy evaluation together. Each rebuilt growth query gets a new preparation checkpoint. Either way the new charge is the one the step or query names, with its saved feedback or point and seed, and the first charge stays counted. Only these two controllers name a checkpoint in a charge, by passing `checkpoint_sequence` to `prepare_experiment`, and `Run.preparation_for_checkpoint` reads only such charges, so a preparation that a caller makes directly while a step or query is pending stays counted and is never taken for it. For static points, after its one refresh and before `Method.execute`, the request does the following (`_rebuild_static_preparations`):

- It captures the rows that point at a counted local charge with no record, no remote preparation and no execution attached.
- It checks the preparations, measurement attempts and shots that the rest of the Plan still needs against their limits (`_admit_static_workload`).
- It gives each row at most one new charge under its saved realization and seed.

The old charge stays as a counted attempt. The new charge and the row's pointer to it commit together in the existing transaction of `prepare_experiment` or `_bind_template_rows`, so each stop reopens at a committed prefix of `charged/no-record`, `new charged/no-record`, `prepared record` and `submitted`. Restore reads each `preparation` row on its own, so one row with several charges needs no format change.

The request is not saved and ends with the call. A second failure therefore needs a new request, and `wait` makes none.

A row of a template goes through `prepare_template_rows`, so a template that a saved record holds is reused and only a template that no record holds is compiled.

## Lifecycle rules {#lifecycle-rules-and-their-owners}

The lifecycle rules of a Run, with the failure each prevents, the code that keeps it and the test that checks it, are indexed in [Design rationale](design_rationale.md#runs-journals-and-archives). Two further rules belong to this page:

| Rule | Failure it prevents | Code |
| --- | --- | --- |
| Collection order is its own ordinal | A reopened Method receiving observations in another order | `Run.collect`, `LocalJournal.commit` |
| The native circuits of preparations whose attempts completed, collected before the Result, can be released | Memory held by native circuits that a long Run no longer uses | `Run.release_native`, `PreparedHandle._restore_native` |

## Execution accounting {#execution-accounting}

### Trace the remaining work of a fixed Plan

In `_prepared_execution.py`, `_static_points_workload` counts the preparations, measurement attempts and requested shots for the entire Plan. `Run._recount_rows` updates the part already covered by the settings of that Plan. Before new work, `_admit_static_workload` subtracts that part from the Plan totals and `Run.check_capacity` adds the remainder to everything already counted in the Run.

For two settings of 64 shots each, a direct measurement assigned to the first setting accounts for 64 of the 128 planned shots. The second setting still needs 64. If the Run also spent 64 shots repeating the first setting, it has spent 128 and needs 64 more. A cap of 128 now blocks the second setting. The repeat cannot supply the missing setting, even if both histograms happen to agree.

Trace direct measurements through `_static_join` before checking this subtraction. The tests in `tests/test_static_runtime.py` cover both a single matching measurement and a choice between several. For additional counts after the original Result, `tests/test_run_archive.py` checks which shots enter a new analysis and which stay only in the Run's history.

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

`Run.change_container` follows the same pattern for the Batch or Session of an IBM Runtime Run. It checks the ID with `IBMRuntimeBackend.check_container` and then writes one `container_change` row, a `ContainerChange` with the old and new IDs and the Run's job, attempt and shot counts, under the data limit, and changes memory only after the write. The header and `run.backend` keep the configured `container_id`, so preparation records, template keys and the `load_run` comparison are unchanged. `admit_submission` and the fallback of `launch` look up `run.container_id`, the last change or else the configured ID (`IBMRuntimeBackend._container`), and a refused lookup makes the SDK service's previous instance active again. `admit_submission` and `check_container` also read the container's details once (`IBMRuntimeBackend._accepting`) and refuse a container in the state `pending_closed` or `closed` or with `accepting_jobs` false, so each new job sends one request for those details besides the lookup. Job locators name no container, so jobs sent before a change are read as before. A Result row saves how many changes its trace holds (`result_record`), so a later change does not alter an earlier Result.

`run.extend_limits(...)` sets new cumulative limits and returns no work already counted to the budget. Saving and reopening keep the ordered amendment history, both for a Run that started in memory and for a Run with a folder.

The Result row records the lengths of the limit and container histories, the data byte count, `cancel_requested` and `termination_reason` at publication. When the Run reopens, `load` uses those lengths to recover the limits, amendments and container changes in effect then. A later `run.cancel()` can change the status of events and submissions in the reopened trace. The Result keeps its original cancellation request and termination reason, so a later request cannot change how reanalysis interprets the stopping rule.

### Recovery of interrupted attempts

If an interrupted attempt has no retrievable outcome, `resume()` and `wait()` raise `RunFailed` with `stage="recovery"` and `status="uncertain"`. This applies to interrupted classical routines and local Aer calls without a recoverable backend job. The error names the original attempt and the saved Run, and it keeps the recorded failure text, the observations and the counted work.

A Method may still return a valid partial Result before this check. Remote work with a locator that can be refreshed, or with a supported way to reconcile the submission to that locator, stays pending. The order of the writes to the run log behind these recovery rules, and what a crash between any two of them leaves behind, is described in [Write order and crash windows](#write-order-and-crash-windows).

For a reopened synchronous Aer attempt without a job locator (next paragraph), the recorded failure text is the one written on reopening, which states that the in-process result is unavailable. It does not assert that the underlying execution failed.

When an uncancelled Run reopens an interrupted synchronous Aer attempt with no saved job locator, its in-process result is unavailable. If the Method cannot return a valid Result from the saved data, both `resume()` and `wait()` raise `RunFailed` with `stage="recovery"`, `status="uncertain"` and the original attempt identity in `attempt`. The exception includes the attempt record in `trace`, the saved Run directory and the Run's exposure.

Reopening marks the submission `failed` with `results_consumed=True` to record that its output cannot be retrieved, and releases its pending output-byte reservation. Detached submissions keep that reservation while their original job can still supply output. The attempt stays `uncertain`, and its job, circuit and shot counts stay in the exposure.

Inspect the saved evidence or cancel this Run. To execute the Plan again, start a new Run. Nothing is resubmitted in the original Run.

NWQ-Sim can recover a lost launch acknowledgement from the original submission UUID even when no job locator was saved.
