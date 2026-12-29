# Run on a backend

<a id="prepared-execution"></a>Use `solve(plan, limits=...)` when you want the completed [Result](glossary.md#result) in one call. It waits for the Method to finish and closes its [Run](glossary.md#run). Use `prepare` and `submit` to inspect circuits before measurement, choose a Run folder or keep control while jobs are pending. Both routes accept `ExecutionLimits`.

A [`Plan`](glossary.md#plan) holds the [Problem](glossary.md#problem), the configured [Method](glossary.md#method), the output, the scientific settings and the randomness, together with the construction that `plan(...)` chose and its costs, computed before the backend prepares the circuits. `prepare` creates one `Prepared` object attached to an open `Run`, and `submit` advances that Run. A pending provider job stays reachable through the returned Run.

## Run locally with limits

```python
import nwqlib
from nwqlib.algorithms.expectation import ExpectationMethod
from nwqlib.execution import ExecutionLimits
from nwqlib.operators.inputs import ingest_pauli
from nwqlib.problems import Expectation

problem = Expectation(state=[1., 1.],
    observable=ingest_pauli((("I", 1.), ("Z", 1.)), num_qubits=1))
plan = nwqlib.plan(problem, method=ExpectationMethod(), shots=64, seed=7)
limits = ExecutionLimits(max_total_circuits=1, max_total_shots=64)
prepared = nwqlib.prepare(plan, limits=limits)
with prepared.run as run:
    nwqlib.submit(prepared)
    result = run.wait()
    print(result.value)
    print(run.exposure["completed"])
```

```text
1.0625
{'jobs': 1, 'circuits': 1, 'shots': 64, 'provider_managed_sampling': 0}
```

The exact expectation of $I + Z$ in the normalized state $(1, 1)/\sqrt{2}$ is 1, and 64 shots estimate it as 1.0625. The Run checked the whole workload, one circuit and 64 shots, against `limits` before it prepared anything.

`run.exposure` reports the work that the Run has submitted or set aside ([exposure](glossary.md#exposure)). It counts jobs per submission, and it counts circuits, reserved shots and provider-managed sampling per attempt. It reports these counts under four categories:

- `completed`
- `reserved`, including jobs awaiting acknowledgement or completion
- `uncertain`, including failed or cancelled provider jobs whose consumed work is unknown
- `failed`, which applies to confirmed failures of classical computations and adds no quantum work

Work is counted against the Run's limits ("charged" in messages and records) when it is set aside, before it runs. It stays counted when it fails, is cancelled, is never used or has an uncertain outcome. Classical computation and unknown provider-managed sampling do not become circuit or shot counts. A provider estimate does not become a known count of raw shots.

`run.data` is a read-only record of the current observations, preparation records, execution trace and saved arrays. It shares the arrays rather than copying them. Completed observations are saved once, and collecting them again does not duplicate them. Failed and unused work, classical computations and work set aside remain in the trace.

## Run on a provider

For a provider, pass a backend object and a folder for the Run's saved state to `prepare`. This IBM template needs the `ibm` extra and an account authorized for the named device and instance. Pass the full CRN of the instance as `instance`, because reading or recovering a job compares it with the CRN that IBM records for the job ([Credentials](ibm.md#credentials)). It continues the example of [Run locally with limits](#run-locally-with-limits) and uses its `plan`:

```python
from nwqlib.backends import IBMRuntimeBackend

backend = IBMRuntimeBackend(device="YOUR-IBM-DEVICE",
                            instance="crn:v1:bluemix:public:quantum-computing:REGION:a/ACCOUNT-ID:INSTANCE-ID::")
prepared = nwqlib.prepare(plan, backend=backend, directory="my-run")
with prepared.run as run:
    nwqlib.submit(prepared)
    print(run.directory)
    print(run.exposure)
```

Constructing the backend reads no credentials and does not contact the service. Remote execution requires a Run folder. When `directory` is omitted, the Run creates `~/.nwqlib/runs/<run_id>`, which `run.directory` reports. The `Plan` and the prepared backend circuits are saved before submission. Preparation may itself wait for remote compilation.

After submission, choose how far to advance the Run. If you closed it, [reopen its folder](run_archives.md#reopen-the-saved-run) first.

| Goal | Call | Can it submit more circuits? |
| --- | --- | --- |
| Retrieve pending jobs only | `refresh_submissions(run=run)` from `nwqlib.execution` | No. It saves new observations, including pending [additional measurements](run_archives.md#additional-measurements). |
| Advance the Method once | `run.resume()` | Yes, if the Method needs another setting. Inspect `run.result` to see if it finished. |
| Wait for the original Result | `run.wait(timeout=...)` | Yes. It repeats `resume` until completion, failure or timeout. |

Once the original Result is ready, `resume` and `wait` return immediately. For a measurement saved by an earlier refresh, look up its attempt in `run.trace.events` and call `run.completed_observation(attempt)`.

A retrieval error is raised to the caller after the other pending jobs have been read and their results saved. The Run keeps the locator of the original provider job (the saved reference to the job, such as its job ID), and nothing is submitted again. To collect the jobs later, close the Run and reopen its folder with `load_run`, as [Continue an interrupted run](run_archives.md#save-and-reopen-pending-work) shows. A second `submit(prepared)` raises `RuntimeError` and submits nothing ([Run a Plan again](#run-a-plan-again)).

The [IBM](ibm.md), [IonQ](ionq.md), [Nexus](nexus.md), [Slurm](slurm.md) and [NWQ-Sim](nwqsim.md) pages give each backend's constructor, supported readouts and the scope of its testing.

## Limits on circuits, shots and data {#limits-on-circuits-shots-and-data}

`ExecutionLimits` caps the work of one Run. Before preparing or executing a `Plan` with fixed [settings](glossary.md#setting), the Run checks how many circuit preparations, measurements and shots the Plan still needs. The pilot and main stages of Lanczos with `SensitivitySampling` and of `FixedGCIM` and QFD with `PencilSampling` need two circuits per setting and the `total_shots` of both stages. A Plan of these Methods without a setting to measure, as for an operator that is a multiple of the identity, needs no circuit and no shot. Quantum RWPE checks one circuit and one shot at each step. [ADAPT](algorithms/gcim_adapt.md#continue-and-reanalyze) checks the remaining queries for the current matrix, extension rows, gradient screen or energy evaluation. With `PencilSampling`, it checks both [final stages](algorithms/gcim_measurements.md#pilot-and-main-stages-in-adapt) once growth has selected the basis. Each backend call sets its circuits and shots aside before it starts.

Each new step compares the work already counted plus the outstanding requests with the current limits. If you prepared the first of two settings and then request both, only the second needs a new preparation. If you already measured the first, the Run also subtracts that measurement and its requested shots from the remaining work. A [direct submission](run_archives.md#settings-submitted-directly) checks just the work you requested. A further measurement of a setting stays counted in full. After `run.extend_limits` raises a limit, `run.resume()` continues unfinished work. To request [additional counts](run_archives.md#additional-measurements) after the original Result is ready, use `run.measure_extra(source)`.

| Field | Default | What it caps |
| --- | --- | --- |
| `max_total_circuits` | `None` (no limit) on Aer and local NWQ-Sim, 512 on other backends | Quantum preparations, and separately circuit measurement attempts, over the Run |
| `max_total_shots` | `None` (no limit) on Aer and local NWQ-Sim, 1,000,000 on other backends | Raw shots set aside, including uncertain attempts |
| `max_data_bytes` | `None` (no limit) | Saved Run data (arrays, serialized backend circuits and run-log output) beyond which the Run starts no new work. It does not cap the memory of the computer |
| `simulator_memory_mb` | `None` (physical memory of the computer) | Simulator memory allowance in MiB. Aer receives it as its cap on quantum-state storage. On Aer, the Run checks the statevector simulation of a readout other than counts against it before preparation, and before submission for a circuit prepared under another value |

These limits count the work and data that the Run records. They are not provider billing, process memory (RSS) or proven CPU-time bounds.

### Memory for state preparations and syntheses

Before a circuit is prepared, the Run also checks that the direct state preparations of vectors that the circuit calls fit in the physical memory of the computer. For a `Plan` with fixed settings, it checks every setting this way before the first preparation. The check counts memory as follows ([engineering constants](ENGINEERING_CONSTANTS.md#selected-block-lowering-limits)):

- On $q$ qubits, each call builds a circuit of about $4 \cdot 2^{q}$ gates, counted at 256 bytes each, once for every time the circuit applies it.
- Noiseless Aer instead sets an uncontrolled, non-inverted preparation that opens a statevector simulation as the initial state, which the Run counts at $48 \cdot 2^{n}$ bytes for the $n$ qubits of the circuit.
- A preparation that the `Plan` holds but the circuit does not call counts nothing.
- On Aer and the local NWQ-Sim runner, an uncontrolled, non-inverted call after the position of an exact Pauli expectation or the last point of a trajectory also counts nothing, because these backends run only the instructions before that position.

`run.trace.synthesis_work` counts the work of the exact dense-unitary syntheses that the Run's saved preparations made when a backend translated a circuit to a gate basis or when circuit construction added controls to a circuit block. It counts this work in the [work units](glossary.md#work-units) of the syntheses' size formula. A preparation that fails before it is saved counts none. Basis translation synthesizes each distinct matrix once per Run object. A reopened Run synthesizes the matrix and counts its work again.

These syntheses have no time limit, and their work grows about eightfold with each further qubit of the matrix. Before they start, the Run checks their memory against the physical memory of the computer, emptying its synthesis cache first when that makes room ([exact synthesis](development/dense_synthesis.md#admission-of-the-exact-synthesis)).

### Saved data

Saved data are checked stage by stage, because what results will save is not known in advance and a sum of upper bounds could refuse a `Plan` that fits. Before a circuit or classical computation runs, the Run sets aside room for its declared results under `max_data_bytes`. A `Plan` that passed the circuit and shot comparison can therefore still stop partway at this limit. What stays counted, and how to continue, depend on where the limit stops the Run:

- **A stage is refused before it starts.** The stage counts nothing, and the circuits, shots and results already recorded stay as they are. To continue the stage, call `run.extend_limits(max_data_bytes=...)` followed by `run.resume()`.
- **The limit interrupts saving an already counted preparation.** That preparation stays counted without a preparation record. After raising the limit, `run.resume(rebuild_preparations=True)` prepares it again in the same Run without repeating any job. This holds for a `Plan` with fixed settings and for the pilot or main setting, RWPE step or ADAPT growth query whose preparation stopped ([rebuild an interrupted preparation](run_archives.md#rebuild-an-interrupted-preparation), which also lists the exceptions). A new Run with a larger limit instead prepares the `Plan` from its start and can repeat earlier jobs, and the original saved observations stay readable.
- **The records of a started execution take the saved data past the limit.** These records, such as the status, timing, provider messages and the descriptive data saved with the results, are always saved at their actual size. The Run's saved data can therefore exceed `max_data_bytes` by an amount that depends on those records. The Run then refuses new work, a new Result and `run.save` to a new folder until `run.extend_limits(max_data_bytes=...)` raises the limit above the saved total. The saved observations stay readable, and `load_run` reopens such a folder.

### Memory of the prepared circuits {#memory-of-the-prepared-circuits}

Before it builds circuits, the Run compares a coarse estimate of their memory with the `max_bytes` of the Method, or with the physical memory of the computer when that is `None`. The estimate adds four parts:

- what the Run already holds
- what the new circuits keep
- what building them needs for a time
- their new gate definitions

The estimate counts each circuit's top-level instructions, or uses the memory formula of a Method that has measured its own circuits ([engineering constants](ENGINEERING_CONSTANTS.md#prepared-circuit-memory-estimate)). `prepare(plan, settings="all")` compares the whole `Plan` before its first preparation. `prepare(plan)` compares the first circuit and leaves the rest of the `Plan` to the first execution, so `submit` or `run.resume()` can refuse a `Plan` that `prepare` accepted.

A refusal states the estimate and what it left out for lack of a formula. Nothing is built or counted for that request. To continue, reduce the size or accuracy of the problem, use a computer with more memory, or plan again with a larger `max_bytes`, since a Run keeps the limit of its Method. When one later circuit is refused on Aer, `run.release_native()` can also make room by freeing circuits whose results have been collected, as described under [Release prepared circuits in a long run](#release-prepared-circuits-in-a-long-run). A comparison of the whole `Plan` comes before its circuits run, so `run.release_native()` frees nothing for that comparison.

The estimate is calibrated on Aer, where the measured growth of preparation at the calibrated sizes was usually within a factor of two of it. Other backends have no calibration of their own and use the same count. The estimate is not a bound on the memory of the process. Input preparation bodies, IBM's folded circuit classes, an eager sampled quantum signal processing (QSP) template and a template circuit kept from an earlier request have no estimate here. A block you supply has an estimate only if you pass that estimate.

On Aer, a reopened Run compares each saved circuit with the limit before reading it. A reopened Run on another backend starts its total of the memory it already holds at zero and adds nothing for the circuits it restores. The total that a refusal prints is therefore low by what was prepared and not yet submitted when the Run stopped. Those circuits were compared with the limit when they were prepared. With `max_bytes=None` that limit was the physical memory of the computer at that time, so reopening such a Run on a computer with less memory has no comparison for them.

### Raise a limit during a run

A refusal by an execution limit ends with the next step that applies when you read it. While you hold the open Run, raise the limit with `run.extend_limits` and continue with `run.resume()`. `solve` and `prepare` close a Run that fails before they return it. If that Run has a folder, the message names it, and you reopen it with `load_run` before raising the limit. Without a folder, call `solve` or `prepare` again with `limits=ExecutionLimits(...)`, which repeats the work from its start. For `simulator_memory_mb`, `None` selects the physical memory that the computer reports, and for the other limits it removes the limit.

`run.extend_limits(max_total_shots=128)` sets a new cumulative cap of 128. It does not add 128 shots, reset usage or change scientific settings. Each increase appends one `LimitAmendment` record to `run.limit_amendments`, with the old and new limits, a timestamp and the counters immediately before the change. Equal values change nothing. The new cap and its record are saved together. A failed limit check or write saves neither. Recording an increase adds saved data, so later writes can need a larger `max_data_bytes`. A Result keeps the limits and their history as they were when the Result was created, so increasing the Run's limits later does not alter an earlier Result. [Execution accounting](development/execution.md#execution-accounting) lists the recorded counters.

### Checks just before submission {#checks-just-before-submission}

The circuit and shot limits of `ExecutionLimits` are checked for the whole fixed workload before preparation. A Method can also check each prepared circuit just before its submission. `FixedGCIM`, ADAPT-GCiM (`ADAPT`) and quantum filter diagonalization (QFD) check their `max_2q_depth` there, because the native two-qubit depth, the two-qubit gate depth of the circuit compiled for the device, is known only after the backend has compiled the circuit ([IBM Runtime](ibm.md#native-two-qubit-depth)). A refused circuit has been prepared, and its preparation stays counted, but the Run records no submission and spends no shots on it. When preparing a group of circuits for automatic submission with these Methods, the Run checks each circuit as soon as it is prepared and prepares no further circuit of the group after one that the limit refuses. Circuits in the group can go to different jobs if they require different numbers of shots. On backends that support `prepare(plan, settings="all")`, you can still prepare all fixed settings for inspection before the submission check.

Only IBM Runtime computes this depth. On IBM Runtime, `prepare(plan, settings="all")` is refused ([Prepare every setting before measuring](#prepare-every-setting-before-measuring)). `prepare` therefore builds the first setting and `submit` each later setting when it reaches it. With one setting per job, the default for these Methods, a deeper setting is found and refused only after the earlier settings have run, and their counts and shots stay in the Run. With a [job size](ibm.md#group-circuits-into-jobs) from `with_batching`, the Run checks the settings prepared together before sending any of them, even when their shot counts put them in different jobs. For `FixedGCIM` and QFD, `plan.method.analyze(plan, run.data, settings={})` then returns a Result that lists the settings without data in `missing` and has no projected matrices.

Aer uses the Run's current `simulator_memory_mb`. The limit can change after `run.extend_limits` or when you reopen the Run on a computer with a different default. For outputs other than counts, NWQLib repeats the simulation memory checks before recording an attempt under the new limit. A refusal leaves the preparation counted and adds no attempt. A circuit that sets its first direct state preparation as Aer's initial state also needs room for that state and Aer's copy of it, $32\cdot 2^n$ bytes on $n$ qubits besides the live state. When they do not fit, `prepare_experiment(point, run=run)` builds the state preparation as a circuit instead. Aer checks the memory of a counts simulation itself and raises an error when the simulation does not fit, after the Run has counted its attempt.

## Cancel, close and handle failures

### Cancel a Run

`run.cancel()` prevents new work, requests cancellation of the original remote jobs and compilations and keeps all counted work. A provider status establishes cancellation, and a request alone does not. Each pending job receives one request and is then read.

A request can fail, for example because the provider refuses to cancel a job that has already finished. A failed request is recorded as not sent, and cancellation proceeds as follows:

- The other jobs still receive their requests, and the job of the failed request is still read.
- The Run saves what the read found, so the result of a finished job is saved, where `run.completed_observation(attempt)` returns it, and a finished compilation keeps its record. The Run then raises the first error of a failed request from `cancel`, `resume` or `wait`.
- If the read of that job fails too, the raised error is the request's, with a note naming the read's error.
- While the job has not ended, a later `run.cancel()` or `run.resume()` sends the request again and reads the job.

A job recorded as ended receives no further request. `run.wait()` returns the Result when the saved outcomes complete it. On cancellation, [RWPE](algorithms/qpe_guide.md#continuation-and-saved-evidence) returns the Gaussian after the steps it has applied, or the prior if there were none. [ADAPT](algorithms/gcim_adapt.md#continue-and-reanalyze) can report the last pencil it solved during growth once it has no pending growth queries. If it has yet to solve one, the Result has no energy. A remote compilation that has ended before submission leaves no job to wait for.

If cancellation leaves the Method without a Result, `run.wait()` raises `RunFailed` when a required operation has failed or was cancelled. Otherwise it raises `RuntimeError` and names the Run's folder if it has one.

A cancellation after the Run has returned its Result is recorded in the Run, in `run.trace.cancel_requested`, and leaves that Result unchanged. The Result, also as the reopened Run returns it, keeps the `cancel_requested` and `termination_reason` of its trace as they were when the Run returned it, as it keeps the limits. Its reanalysis therefore treats the data as it did before the cancellation, for example in deciding whether `ExpectationMethod` can report a fixed-time interval.

Three other cases affect cancellation:

- A request interrupted while it was being sent stays recorded as sent, because it may have arrived, and it is not sent again.
- A backend without a cancellation operation, such as local [NWQ-Sim](nwqsim.md), receives no request. The Run then adds a notice to `run.warnings`, and a job already launched can still finish and be read by a later `run.resume()` of the same Run.
- Cancellation cannot interrupt a synchronous backend call that is already running.

### Close a Run

Inspect `prepared.circuits` before closing a Run. Those returned circuit copies cannot change the prepared input. Closing a Run releases its private caches and its lock on the folder. It keeps the Result, the scientific data, the preparation records and all counted work. Closing does not cancel a job.

`solve` closes the Run it creates before returning its Result or raising an error, and a failed `prepare` also releases its Run. The saved files and original jobs of these Runs remain available for recovery. A successful `prepare` and `submit` leave you an open Run to close yourself, for example with `with prepared.run as run:`.

### Handle failures

`run.wait()` raises `nwqlib.execution.RunFailed` when a confirmed failure or cancellation of an original compilation or execution prevents the Method from returning a valid Result. The exception provides `stage`, `status`, `locator`, `failure`, `directory`, and unchangeable copies of `trace` and `exposure` taken when the error is raised. Pending work still raises `TimeoutError` when the requested timeout expires. A retrieval error keeps its original exception and locator and is not reclassified as a failed job. Whether a partial result is returned depends on the Method. No failure causes an automatic replacement submission. A `Plan` whose settings are fixed in advance needs a measurement of each setting. If a job fails, is cancelled or ends without a result, the Run keeps any valid measurements and still reads pending jobs. While any required setting in that job lacks a valid measurement, `resume` and `wait` prepare and submit no further setting, and `wait` raises `RunFailed` for that job. A failed or cancelled job does not block the Run if every required setting in that job has a valid measurement. For example, the final counts for a [Nexus](nexus.md#counts-and-job-status) setting can pass the checks even if they cover fewer shots than requested.

`run.trace.submissions[i].refresh_failure` holds the text of the last failed read or cancellation request of that job. The next successful read clears this text. It therefore remains on a completed submission only when the request failed in the same refresh whose read found the job finished.

When a provider or the local system confirms that a required job ended with no result so far, the submission stays `uncertain` and `run.wait()` raises `RunFailed` with `stage="recovery"` instead of polling. A later `run.resume()` can still collect a result that arrives afterwards, without a replacement job, and the counted circuits and shots stay counted.

Once its failure is saved, a classical computation that raised an exception has event status `failed`. Its original exception propagates from `submit`. A later `wait`, or reopening the Run, exposes `RunFailed` with the recorded failure. The invocation and its work stay counted. Unused output capacity can be released, and that work stays counted. Process interruption, or failure to save completion, leaves the attempt `uncertain`. Such an attempt is not treated as a completed failure of a classical computation or retried implicitly.

If an interrupted attempt has no retrievable outcome, `resume()` and `wait()` raise `RunFailed` with `stage="recovery"` and `status="uncertain"`, and nothing is resubmitted. [Interrupted attempts](run_archives.md#interrupted-attempts) describes what to do next.

Ordinary `resume` does not retry an interrupted classical analysis. A Method that supports retrying its analysis accepts `run.resume(reanalyze=True)` to retry that saved analysis explicitly. Completed Results use `result.analyze(...)` instead.

### Files in a Run folder

Keep files you create outside the `.nwqlib-cache-` filename prefix, which is reserved for disposable cache files. After an interruption, reopening deletes files with that prefix that the run log does not reference. It does so while it holds the Run's lock, before it counts the saved data. Current inputs and referenced cache files are kept.

Recovery covers an interrupted process (an exception, a keyboard interrupt or a killed process). Writes to the run log (`run.sqlite`) are synchronized to disk, but external input and cache files are written without `fsync`, so the folder does not guarantee recovery after power loss.

[Readout reservation](development/execution.md#readout-reservation) gives the bytes set aside for each readout, and [Execution accounting](development/execution.md#execution-accounting) describes how the Run counts work and recovers interrupted attempts.

## Prepare every setting before measuring

By default, `prepare` prepares the setting that the Method submits first, and `submit` prepares each later setting when it reaches it. For a `Plan` whose settings are fixed in advance, the setting submitted first is its first experiment.

`prepare(plan, settings="all")` prepares every fixed setting in `Plan` order and submits nothing. `prepared.circuits`, `prepared.inspect_resources(index=...)` and [logical compilation](fault-tolerant-resources.md#compile-every-setting-of-a-plan) therefore reach every circuit before any measurement. `prepared.setting_names[i]` is the name of the `Plan` experiment (an entry of `plan.experiments`) that circuit i implements. If one experiment covers a range of parameter values, its name appears once for each point, in the order of the range.

The Methods below refuse `settings="all"` before a Run is created, because their later settings or shot counts depend on earlier outcomes.

| Method | What depends on earlier outcomes |
| --- | --- |
| ADAPT | Its later queries act on generators chosen from earlier outcomes. |
| Lanczos with `SensitivitySampling` | The pilot measurements determine the main-stage shots for each moment. |
| `FixedGCIM` or QFD with [`PencilSampling`](algorithms/gcim_measurements.md#pilot-and-main-shot-allocation) | The pilot measurements determine the main-stage shots for each setting of the projected matrices. |
| Random-walk phase estimation (RWPE) | Each RWPE feedback angle depends on the outcomes before it. |

For these Methods, `prepare(plan)` prepares the next setting.

Each setting is prepared and counted once, and a Run with a folder saves it. `submit` uses the saved preparations without building them again, and so does `resume` of a saved Run reopened after `prepare`. A preparation that fails or is interrupted after it was counted stays counted without a preparation record. The Run never repeats it on its own, because that would be new counted work, so `resume` raises before it submits any further setting. `run.resume(rebuild_preparations=True)` asks for that work ([rebuild an interrupted preparation](run_archives.md#rebuild-an-interrupted-preparation)).

The default mode and `"all"` both draw each setting's runtime seed in `Plan` order, so choosing `"all"` does not change the seeds. In both modes the Run checks the circuits and shots of the whole fixed workload against its limits before the first preparation, so `"all"` has no limit of its own.

### Backends for preparing every setting

`"all"` needs local Aer, local NWQ-Sim or classical execution. Remote backends are [open work](ROADMAP.md#preparing-every-setting-on-remote-backends). Another backend, such as IBM Runtime, IonQ, Nexus or Slurm, is refused before a Run is created, because its preparation can be a remote compilation that the provider charges for.

Here, exact readouts are probabilities, Pauli expectation values or amplitudes that a simulator computes without shot sampling, subject to numerical rounding. The construction is the same on every backend, so for counts and exact readouts, preparing on Aer shows the circuit of every setting whose simulation fits `simulator_memory_mb`.

## Inspect prepared circuits

`prepared.inspect_resources(index=0)` counts the top-level operations of one prepared backend circuit by name, without copying it. Inspection requires an open Run. The index follows the order of `prepared.circuits` and `prepared.setting_names`. The `max_bytes` of `inspect_resources`, by default the physical memory of the computer, bounds the data of that inspection, not the memory of the compiler. Supplying `transpile_options` requests one extra compilation of that circuit. The resulting count describes the compiled copy, records the effective options and does not replace the circuit that runs.

Compilation follows the configured backend and the preparation record. Alternative resource contexts describe estimates and cannot change the circuit being executed. Counts of prepared circuits refer to the effective compiler configuration and layout of the backend.

An Aer noise model attached to the backend can select a narrower gate basis. When the Plan reads sampled counts, preparation translates canonical intermediate gates to that basis with Qiskit's BasisTranslator, so noise applies to the gates that are executed. The preparation record identifies this translation and the effective gate counts. Exact readouts still require a noiseless backend. Raw noisy counts do not establish a bound on physical bias.

### Release prepared circuits in a long run {#release-prepared-circuits-in-a-long-run}

A Run keeps the prepared circuit of each point while it is open, so a `Plan` with one circuit per sampled row grows with its rows. For linear combination of Hamiltonian simulation (LCHS) with `estimator="sampled_pairs"` on a two-qubit input, with 198 instructions per circuit on Aer and every circuit still held, 20,000 rows raised the resident memory by 611 MB and 100,000 rows by 3135 MB, or 31 to 32 kB per row (Python 3.12.14, Qiskit 2.6.0, Aer 0.18.0, macOS, one thread). One million rows would be about 32 GB by extrapolation, which was not run. These values describe this example and are not a limit that the Run enforces.

For a long open Run with a folder, `run.release_native()` frees the in-memory Qiskit circuits whose measurements have completed, that are not in use and that already have saved QPY copies (QPY is Qiskit's binary circuit format). Before the Run's Result, the Method must also have collected their results. After it, this includes the circuits of [additional measurements](run_archives.md#additional-measurements), whose saved data stay available for `run.analyze`. Only Aer circuits are released, so this call makes no room on another backend. It returns `released` and `kept`:

- `released`, the content hashes of the freed preparations
- `kept`, pairs of a content hash and the reason the circuit was kept

Circuits of other backends, unsaved circuits, unsubmitted work and circuits that the Method or a pending job still needs are kept. The preparation records and the order of the prepared circuits remain. Shared gate definitions needed for future preparations remain cached.

Keep the Run folder available for later inspection. Inspecting a released circuit loads its saved QPY once, without rebuilding, transpiling or submitting it, and an explicit repeated submission can use that same restored input. What `release_native()` returns describes released circuits, not measured bytes or RSS. References you hold can keep circuits in memory.

## Progress display

In an interactive notebook, `solve` and `prepare` update one compact progress display. It shows input checks, preparation, submission, collected observations and analysis, and the job size of an IBM backend from `with_batching` when the Run is prepared or reopened. Preparation and collection counts come from saved arrays and observations, and unknown totals stay unknown. Scripts are quiet by default. Use `progress=False` to turn the display off, or supply a synchronous `progress(stage, done, total)` callable. Its stages are `"input"`, `"prepare"`, `"submit"`, `"collect"` and `"analyze"`, and `"jobs"` with the job size as `done`. If the callable fails, the Run turns it off and records a notice for the current process in `run.warnings`. The Run never retries scientific work, draws another seed or resubmits a job. A finished analysis stage reports the progress of execution, not the accuracy of the result.

## Run a Plan again

`submit(prepared)` starts the Run of a `Prepared` once. Another call with the same `Prepared` raises `RuntimeError` before it prepares or submits anything, also when the first call raised, so the Run's jobs are not sent twice. A notebook cell that also calls `prepare` starts a new Run each time it runs. While a Run is open, `prepared.run.wait()` or `prepared.run.resume()` continues it, and `load_run` reopens a Run with a folder after it is closed.

To run the `Plan` again, call `prepare` for a new Run. Every Run of a `Plan` starts its seed draws at the same state, so on a sampler that takes the seed, such as Aer's, the new Run can repeat the random draws of the first. For new samples, plan again with another `seed`.
