# Continue an interrupted run

<a id="save-results-and-continue-runs"></a>Reopen a saved [Run](glossary.md#run) folder to collect provider jobs that are still pending, to continue after an interruption or to get back a completed run's [Result](glossary.md#result). To save, load and reanalyze a completed Result, see [Save, load and reanalyze results](saved_evidence.md).

A Result folder lets you inspect and reanalyze the measurements in that Result. A Run folder also lets you continue pending jobs or [measure a setting again](#additional-measurements). Both save the original [`Plan`](glossary.md#plan), including the construction and costs computed before the backend prepares the circuits.

| Next action | Save | Open |
| --- | --- | --- |
| Inspect or reanalyze saved scientific output | `result.save(path)` | `nwqlib.load_result(path, method=None)` |
| Continue the same execution | `run.save(path)` or `run.directory` of the open Run | `nwqlib.load_run(path, backend=None, method=None)`. Pass the Run's backend unless the Run is classical or used the default `AerBackend()` |

Save destinations must be new folders whose parents already exist. A Run created with `prepare(..., directory=...)` creates its working folder and missing parents itself.

## Save a completed local run

```python
import nwqlib
from nwqlib.algorithms import ExpectationMethod
from nwqlib.backends import AerBackend

problem = nwqlib.Expectation(state=[1., 0.], observable=[[1., 0.], [0., -1.]])
selected = nwqlib.plan(problem, method=ExpectationMethod(), shots=64, seed=7)
prepared = nwqlib.prepare(selected)
with prepared.run as run:
    nwqlib.submit(prepared)
    result = run.wait()
    result.save("expectation-result")
    run.save("expectation-run")

restored = nwqlib.load_result("expectation-result")
print(restored.value)
with nwqlib.load_run("expectation-run", backend=AerBackend()) as completed:
    same_result = completed.wait()
    print(same_result.value)
```

```text
1.0
1.0
```

The state `(1, 0)` is an eigenstate of Z with eigenvalue 1, so every shot gives +1 and the estimate is exactly 1. Opening the completed Run restores its saved Result, and `wait()` returns that Result without another measurement or analysis. `load_result` needs no backend and cannot continue a pending provider job ([Save, load and reanalyze results](saved_evidence.md)).

A local Run held in memory can save a copy even though no folder was chosen at preparation. The copy gets its own run log, and the open Run keeps its existing storage. Call `run.save` while the Run is open, at a point where `submit`, `resume` or `wait` has returned. Closing releases private execution caches and the Run's lock. The Result and its immutable scientific data remain available.

## Save and reopen pending work

For a remote backend, choose the backend and a folder before preparation. The following IBM template requires the `ibm` extra and an account authorized for the named device and instance. It continues the example of [Save a completed local run](#save-a-completed-local-run) and uses its `Plan`, named `selected`, which reads sampled counts. Pass the full CRN of the instance as `instance`, because reading or recovering a job compares it with the CRN that IBM records for the job ([Credentials](ibm.md#credentials)).

```python
from nwqlib.backends import IBMRuntimeBackend

backend = IBMRuntimeBackend(device="YOUR-IBM-DEVICE",
                            instance="crn:v1:bluemix:public:quantum-computing:REGION:a/ACCOUNT-ID:INSTANCE-ID::")
prepared = nwqlib.prepare(selected, backend=backend, directory="provider-run")
with prepared.run as run:
    nwqlib.submit(prepared)
    snapshot = run.save("provider-snapshot")
    print(run.exposure)
```

Constructing the backend reads no credentials and does not contact the service.

Preparation can itself wait for remote compilation. `submit` returns the Run when the Method reaches its next stopping point. `run.result` is `None` while scientific output is pending. `run.save(path)` copies the Run's current state at that point into a new folder, including the original preparation IDs, provider job locators (the saved references to the provider jobs, such as their job IDs), completed observations and the Method's iteration state. If `directory` is omitted, remote execution creates the folder `~/.nwqlib/runs/<run_id>`. Read its path from `run.directory`.

### Reopen the saved Run

After closing the original Run, reopen either its working folder or the saved copy with an instance of the same backend configuration. The following code continues the IBM template of this section:

```python
with nwqlib.load_run(snapshot, backend=backend) as continued:
    continued.resume()
    if continued.result is None:
        print(continued.exposure)
    else:
        continued.result.save("provider-result")
```

`load_run` requires the matching backend configuration. For the Run of a classical Plan (`execution="classical"`), or a Run prepared on the default local Aer backend `AerBackend()`, omit `backend` or pass `backend=None`, and `load_run` uses the saved configuration. Any other Run, such as one on Aer with a noise model, on a provider or on NWQ-Sim, needs its backend. A configuration passed as `backend` must match the saved one, and a mismatch is refused with a message that names the saved configuration.

An IBM backend's job size from `with_batching` is saved with the Run, so `load_run` continues with it unless the backend passed to it carries another choice ([Group circuits into jobs](ibm.md#group-circuits-into-jobs)).

`load_run` restores these parts of the Run:

- the saved `Plan`
- the random-number generator positions
- the Method's iteration state
- the prepared backend circuits
- existing numerical caches
- completed observations
- pending submissions

It performs no planning, analysis, circuit building or numerical reference reconstruction, and it does not contact the provider.

**Continue only one copy of a run**, the original or the saved copy, since their provider job IDs identify the same work. Continue the original working folder if the saved copy must stay unchanged. Opening a saved copy makes that folder the working folder of the Run.

`load_run` opens the folder's existing writable run log (`run.sqlite`) and takes the Run's exclusive lock. It does not copy the run log to a new working location. Recovery can record an interrupted attempt's status.

### Retrieve jobs or continue the Plan

To retrieve existing jobs without starting later settings, call `refresh_submissions(run=run)` from `nwqlib.execution`. The return value contains only observations newly saved in this call. To retrieve a previously saved measurement, use its attempt identifier from `run.trace.events` with `run.completed_observation(attempt)`.

Until the original Result is ready, `run.resume()` checks outstanding jobs and then lets the Method proceed. That step can submit work the Plan still needs. It never replaces a known job or an uncertain submission. `run.wait(timeout=..., poll_interval=...)` repeats this process. A timeout leaves the same Run available for continuation.

### Recover from a retrieval error

If a job cannot be read, for example because a download fails, the Run still reads the other pending jobs. Within a job, each result that passes the Run's checks is saved even if another fails. The failed result keeps its position for a later read.

After trying every job, `resume` raises the first error with a note listing the other failed jobs, the number of results saved and the Run folder. That pass submits nothing new. Earlier passes of `wait` may already have submitted jobs. The Run keeps the job locators and every saved result. Once the error is resolved, retry retrieval or continuation on the same Run.

A failed write to the Run's folder, such as a full disk, stops the pass at once, because later results could not be recorded consistently. The open Run then refuses further work, and `load_run` reopens it from the folder with every job and result saved before the failure.

### Match results to settings

Use the attempt identifier and position within the job to match measurements. Submission and retrieval times cannot tell you when the device ran a circuit.

| Record | Meaning |
| --- | --- |
| Plan settings | Order requested by the Method |
| Job and position in the run log | Submission order and the circuit's position within its job |
| `started` | Local submission time shared by all circuits in a job |
| `finished` | Local time when the Run saved the result or recorded the job's end. A later submission can finish first. |
| `run.observations` | Collection order. For fixed settings, `resume` and `wait` collect in Plan order even when results were saved out of order. |
| Provider timing metadata, when saved | Times as defined by the provider, for example the IBM Estimator |

## Settings submitted directly {#settings-submitted-directly}

A Run submits only the circuits and classical computations it prepared or restored itself. Prepare each setting with `prepare_experiment(point, run=run)` in the Run that will submit it, even when another Run uses the same `Plan`, backend and seed. A batch containing a circuit prepared elsewhere fails before any circuit in the batch is submitted. Reopening a Run with `load_run` lets it continue using its own saved preparations.

While `run.result` is `None`, you can measure a setting yourself with `submit_experiment` or send several circuits with `submit_detached`, for example as [one IonQ job](ionq.md#batches). For a Plan with fixed settings, `run.resume()` and `run.wait()` use a single matching submission for its setting, also when the Run had already prepared that setting without submitting it. That preparation stays counted, and the setting is measured once. They read a pending job, collect the completed measurement and submit only settings that still need a measurement. `refresh_submissions(run=run)` from `nwqlib.execution` reads pending jobs without continuing the Plan.

If a job fails, is cancelled or ends without returning the data for a required setting, the Run stops before any new preparation or submission and `wait()` raises `RunFailed`. The same holds for an [interrupted attempt](#interrupted-attempts) whose outcome cannot be recovered. Each attempt keeps its identifier and counts towards the limits. The Run uses any valid measurements that the job returned and can still [collect late results](prepared_execution.md#handle-failures).

On Aer, NWQ-Sim and Slurm with NWQ-Sim, two circuits with the same sampler seed can repeat random draws even when their histograms differ. Runs of one Plan start from the same random state. Within a Run, automatic seed allocation skips occupied seeds, including after reopening. An explicit seed can conflict with a measurement already made or with one awaiting submission. Lanczos, FixedGCIM, QFD, ADAPT, sampled LCHS pairs and the QPE methods reject reuse of a fixed sampling stream. If a scheduled local preparation stopped, [rebuild it](#rebuild-an-interrupted-preparation) with its own seed.

The following example continues the `Plan` named `selected` from [Save a completed local run](#save-a-completed-local-run). It measures the `Plan`'s one setting directly on the local Aer backend, then reopens the Run to finish it and reads the measurement by its attempt identifier.

```python
from nwqlib.execution import Run, prepare_experiment, submit_experiment

with Run(selected, directory="direct-run") as run:
    setting = selected.resolve(selected.experiments[0].name)
    attempt = submit_experiment(prepare_experiment(setting, run=run), run=run).attempt

with nwqlib.load_run("direct-run") as reopened:
    print(reopened.wait().value, reopened.trace.jobs)
    print(reopened.completed_observation(attempt).returned_shots)
```

```text
1.0 1
64
```

The Run still has one job, so `wait` measured nothing again. `run.completed_observation(attempt)` returns the saved data of a completed measurement by its attempt identifier, also after `resume` or `refresh_submissions` has read the job and a later refresh returns nothing new. For a trajectory measurement it returns the tuple of the data of its points. The attempt identifiers are in `run.trace.events`.

### Choose between several measurements

If several submissions match one unassigned fixed setting, the Run does not choose among them, even when you collected only one. It stops before new work and lists the setting and attempt identifiers. Choose a completed attempt and call `run.collect(run.completed_observation(attempt), primary=True)`, then `run.wait()`. For a trajectory, pass one point of the returned tuple to select the whole attempt. An assigned measurement stays assigned.

If you need a confidence bound for a fixed sampling plan, choose the measurement independently of its outcomes. For example, if you always choose the higher of two estimates, the result can be biased even when both measurements are independent.

Before the Run has fixed settings or stages on record, `run.data` and `run.observations` include your hand-collected data for direct analysis. Once the Run has recorded those settings, the view includes each setting's assigned measurement, or, for a setting without one, its only direct measurement once you collect it, and the measurements of saved iteration steps. A further measurement of an assigned setting counts against the [Run limits](prepared_execution.md#limits-on-circuits-shots-and-data) and remains readable by attempt identifier. Collecting it leaves the original analysis unchanged. A failed or cancelled extra job does not prevent a fixed Plan from completing.

A direct measurement cannot replace a scheduled pilot or main measurement. [RWPE](algorithms/qpe_guide.md#continuation-and-saved-evidence) and [ADAPT](algorithms/gcim_adapt.md#continue-and-reanalyze) use their own steps to decide what to measure next. If you also measure a query yourself, both measurements count towards the limits. A circuit that the Method prepared for its pending step is refused before anything is counted when you submit it without that step's `checkpoint_sequence`. `run.wait()` measures it, and `prepare_experiment(point, run=run)` prepares a separate measurement. For a separate analysis of QSCI data, see [Analyze counts measured elsewhere](algorithms/qsci_guide.md#analyze-counts-measured-elsewhere).

## Measure a setting again and analyze selected counts {#additional-measurements}

After inspecting the original Result, use `run.measure_extra(source)` to request another measurement of one counts setting. This prepares a circuit and spends shots. Decide separately whether to include the new counts in an analysis. `run.analyze(additional=[extra])` uses the original measurements and just the extra data you specify. It starts no jobs.

The local example reopens the [64-shot Run](#save-a-completed-local-run) and repeats its only setting. The original Result keeps the first 64 shots. The new Result uses 128, and the Run records both jobs.

```python
with nwqlib.load_run("expectation-run") as run:
    base = run.wait()
    source = base.data.observations.chunks[0]
    print(source.experiment, source.observation.shots)
    extra = run.measure_extra(source)
    combined = run.analyze(additional=[extra])
    combined.save("combined-result")
    print(base.data.trace.jobs, run.trace.jobs)
    print(sum(c.returned_shots for c in combined.data.observations.chunks))
```

To repeat this example from scratch, use new names for the Run and Result folders. Each call to `measure_extra` requests new work, even after reopening. Before calling it, inspect the experiment name and `source.observation.shots`, the size of the request. The number returned, `source.returned_shots`, can be smaller.

| Original measurement | Additional request |
| --- | --- |
| Fixed counts setting of `ExpectationMethod`, FixedGCIM, QFD, Lanczos, QCELS, SPE or RFE | Repeat the setting's requested shots. For SPE and RFE this includes the multiplicity of the sampled power. |
| Main setting of [Lanczos with `SensitivitySampling`](algorithms/lanczos_guide.md#allocate-shots-by-sensitivity), [FixedGCIM or QFD with `PencilSampling`](algorithms/gcim_measurements.md#pilot-and-main-shot-allocation) | Repeat the request or give another size within the Plan and backend limits, for example `run.measure_extra(source, shots=100)`. The pilot measurements and allocation stay fixed. |

For example, in a two-stage FixedGCIM calculation with one setting, 300 pilot shots and 900 main shots, a further 100 main shots bring the Run total to 1,300. If all shots return and you select that measurement, the main estimate uses 1,000 shots. The Method weights each table by the number of shots returned. Choosing which data to include after looking at the outcomes can invalidate uncertainty estimates that assume a fixed sample size or a choice independent of those outcomes.

To compare selections, call `run.analyze` again with a different list. Each call starts from the original Result and counts a measurement once even if listed twice. You can also select a matching counts measurement made directly in this Run before the original Result was ready. Read it with `run.completed_observation(attempt)`. The Method applies its analysis limits to all the selected data. If that analysis fails, the Run still has the original Result and every completed measurement. `run.wait()` always returns that original Result and `combined.analyze()` uses the combined data, including after [saving and loading the Result](saved_evidence.md).

If an additional job was sent before an interruption, reopen the Run folder and call `refresh_submissions(run=run)` from `nwqlib.execution` to check the existing job. Find its attempt identifier in `run.trace.events` and read the completed measurement with `run.completed_observation(attempt)`. `wait()` and `resume()` return immediately once the original Result is ready.

## Interrupted attempts

An interrupted local attempt, such as a classical computation or a local Aer call without a recoverable backend job, has no external job to retrieve. If the Method cannot return a valid Result from the data already collected, both `resume()` and `wait()` raise `RunFailed` with `stage="recovery"`, `status="uncertain"` and the original attempt's identifier in `attempt`. In a `Plan` whose settings are fixed in advance, they raise it before preparing or submitting any other setting, whichever setting the attempt measured.

The exception includes the attempt record in `trace`, the saved Run folder and the Run's exposure (its counts of jobs, circuits and shots submitted or set aside), and it keeps the recorded failure text, the observations and the counted work. The attempt stays `uncertain`, and its job, circuit and shot counts stay counted against the Run's limits. The error causes no resubmission, and it does not mean that the same local attempt can continue.

When an uncancelled Run reopens an interrupted synchronous Aer attempt with no saved job locator, its in-process result is unavailable. The recorded failure text is then written on reopening. It states that the in-process result is unavailable and does not assert that the underlying execution failed.

After such a `RunFailed` error, continue as follows:

1. Inspect the saved observations and counted work.
2. Close or cancel the Run.
3. To execute the `Plan` again, start a new Run. Nothing is resubmitted in the original Run.

These cases concern jobs that were submitted to a backend:

- A remote job with a job locator, or a supported way to recover that locator, stays pending and can still be retrieved.
- Cancelling such a job sends one request and reads the job. A request that fails is sent again by a later call on the reopened Run until the job is recorded as ended ([Cancel, close and handle failures](prepared_execution.md#cancel-close-and-handle-failures)).
- When a provider or the local system confirms that a job ended with no result so far, `wait()` raises `RunFailed` with `stage="recovery"` instead of polling. A later `resume()` can still collect a result that arrives afterwards.
- When a job request raised or lost its acknowledgement and the search by its submission UUID finds no job, `wait()` without a timeout raises the same error after that search, since there is no job to wait on. `resume()` and `wait(timeout=...)` search again, so a job that the provider lists late is still collected ([IBM retries](ibm.md#retries-and-cancellation)).
- NWQ-Sim can recover a lost launch acknowledgement from the original submission UUID even when no job locator was saved.

A Method that can finish from the data already collected may return its Result before this error is raised.

## Rebuild an interrupted preparation {#rebuild-an-interrupted-preparation}

A preparation is counted before its circuit is built, so one that fails or is interrupted before its circuit is saved stays counted without a preparation record. A common cause is `max_data_bytes` stopping the Run while it saves a circuit, which can happen in the middle of a `Plan`, after earlier jobs have run. In a `Plan` whose settings are fixed in advance, `run.resume()` and `run.wait()` then raise `PreparationNotRebuilt`, a `RuntimeError`, and submit nothing more, because preparing that setting again is new counted work. To ask for that work:

1. Reopen a closed Run with `load_run`.
2. Raise the limit that stopped it with `run.extend_limits(max_data_bytes=...)`.
3. Call `run.resume(rebuild_preparations=True)` once.
4. Continue with `run.wait()`.

`run.resume(rebuild_preparations=True)` prepares each such setting once more before anything new is submitted, and the Run then continues as usual.

- **What it keeps.** Each setting keeps its bindings and runtime seed. Jobs already submitted keep their provider job IDs and are not sent again, and an attempt whose outcome is uncertain stays uncertain. A compiled circuit with parameters that is already saved is reused without compiling it again.
- **What it costs.** The earlier attempt stays counted, and each new circuit preparation counts against `max_total_circuits`, so `run.trace.preparations` can exceed the number of settings. That limit caps preparations and measurement attempts separately, not their sum. The new circuit counts against `max_data_bytes` like any other. Before the first new preparation, the Run compares the preparations, measurement attempts and shots that the rest of the `Plan` still needs, the rebuilt settings included, with their limits, so a budget too small for them refuses with nothing new counted. `run.extend_limits(...)` raises the limit that the refusal names.
- **What the request covers.** The request ends with that call. A preparation that fails again stays counted, and going on needs another call with `rebuild_preparations=True`. `run.wait()` never rebuilds. When no setting needs rebuilding, the call is an ordinary `resume`.

In tests on Aer, a rebuilt Run and an uninterrupted Run of the same `Plan` gave the same value. On a provider device, calibration can change the compilation and sampling is random, so the same seed does not promise the same bits.

For Methods that choose later settings from earlier results, this option rebuilds the setting whose preparation stopped. It covers pilot and main settings of Lanczos with `SensitivitySampling`, `FixedGCIM` and quantum filter diagonalization (QFD) with `PencilSampling`, and the final stages of ADAPT-GCiM (`ADAPT`). It also covers a step of random-walk phase estimation (RWPE) and a growth query of ADAPT. The setting is prepared again with its saved shots, feedback angle or parameters and seed, earlier results and decisions are not computed again, and the random draws of later steps stay the same. The Run checks the remaining measurements of the pilot and main stages together. RWPE checks its next step. [ADAPT](algorithms/gcim_adapt.md#continue-and-reanalyze) checks each matrix, set of extension rows, gradient screen or energy evaluation when it starts. The final stages depend on the basis selected at the end of growth.

The following interruptions require separate handling.

- A remote preparation with saved local data continues by reading its original upload or compilation job from the provider, and an upload or compilation is never started a second time ([Nexus](nexus.md)).
- `resume_augmented_lagrangian` and `resume_box_refinement` do not make this request, as described under [QHD constrained and refinement runs](#qhd-constrained-and-refinement-runs).
- A limit that is part of the saved backend configuration or of the `Plan`, such as `max_input_bytes` of IonQ and Nexus or the Method's `max_bytes`, cannot be raised in the Run. A preparation that such a limit refuses fails again when rebuilt, and passing the limit needs a new Run, which repeats earlier jobs.

## Methods that iterate between rounds

RWPE and ADAPT continue their iterations on this same Run. Lanczos with `SensitivitySampling` and `FixedGCIM` or QFD with `PencilSampling` continue their pilot and main stages from the saved measurements. Ordinary `resume` does not retry an interrupted classical analysis. Where the Method supports explicit recovery, `run.resume(reanalyze=True)` retries that saved analysis step. This retry can change a later optimizer trajectory and is separate from retrieving a pending quantum job.

## QHD constrained and refinement runs

Each unrefined quantum Hamiltonian descent (QHD) augmented-Lagrangian round and each box-refinement level executes its `Plan` in its own Run, its inner Run. Automatic inequality selection (`inequality_form="auto"`) can plan additional inner Plans for comparison before that execution. The constrained run saves the round's resolved inequality representation before its first inner Run and reuses it on resume. With `directory=...`, both `solve_augmented_lagrangian` and `refine_box` create these Runs on disk under one directory and keep an outer record of the completed rounds and levels. `resume_augmented_lagrangian` and `resume_box_refinement` continue an unfinished round's or level's Run with `load_run` under the rules of this page and never give it a second Run ([QHD guide](algorithms/qhd_constrained.md#constrained-problems)).

Resume reopens the recorded inner Run with its recorded `Plan` and run log. Completed work stays in the outer record and is counted once. A recoverable Run can continue, including a remote result that becomes available after interruption. An interrupted local measurement or classical evolution cannot be completed from the saved Run. An interrupted local preparation stops resume too, because resume makes no new preparation. To prepare it again, open the Run of that round or level under the directory with `load_run`, call `run.resume(rebuild_preparations=True)` ([rebuild an interrupted preparation](#rebuild-an-interrupted-preparation)) and resume again.

By default, a Run that cannot be finished raises an error with a recovery note. With `end_at_unfinishable=True`, such a Run after a completed round or level can instead return `termination="inner_failed"` with the completed results and counted work. If no round or level has completed, the error is still raised.

Two problems with a saved run log need your action:

- A folder whose run log has no saved header cannot be reopened, even with `end_at_unfinishable=True`. For such a folder, follow the error's instruction about removing that named inner folder before retrying. Resume does not remove or recreate it automatically.
- When an existing run log cannot be read, keep the folder and retry when it is readable. Its resource counts can be unknown.

A saved result archive and a run's working directory serve different purposes:

| You have | Use |
| --- | --- |
| A saved constrained-result archive | `load_augmented_lagrangian` |
| The working directory of an unfinished constrained run | `resume_augmented_lagrangian`, then save its returned constrained result to an archive if needed |
| A saved standalone refinement archive | `load_box_refinement` |
| The working directory of an unfinished refinement run | `resume_box_refinement`, then call `save` on its returned result to create a separate result archive |

## What stays associated

The Run folder keeps the [Problem](glossary.md#problem), Method, output, reconstruction (the data the Method needs to interpret the observations) and randomness together with the preparation records, submission attempts, observations, limits and the work counted against them, and the Method's iteration decisions.

Saving writes the data each Method chose and the caches it has already computed. Examples include:

- linear combination of Hamiltonian simulation (LCHS) quadrature, source times, product-formula (PF) schedules, quantum signal processing (QSP) phases and matrix-product-state (MPS) cores
- quantum linear system solver (QLS) encoding and the original factors that a classical QLS `Plan` reuses
- the eigensystem, reference state and spectral weights that quantum phase estimation (QPE) has already computed

Empty or unavailable caches stay empty or unavailable. Saving does not run a phase search, eigensolver, tensor-train singular value decomposition (TT-SVD), objective-grid evaluation or backend compilation to recreate missing data. Shared array and circuit objects are written once per save, by Python object identity.

The QSP phases of a quantum QLS Run are data of its circuits rather than a cache. The Run writes them in the same step as the record of the first preparation that uses them. The record of each circuit names them, and analysis reads the residual of the named phases. A Run or Result whose data no longer hold them reports that residual as unknown and computes no new phases ([Phase synthesis in a Run](algorithms/qls_guide.md#phase-synthesis-in-a-run)).

An Aer noise model is saved with its basis gates, quantum channel widths including idle wires, and the gates and qubits to which each error applies. `load_run` restores error probabilities and gate parameters, and uses the saved generators and rates for a `PauliLindbladError`. Reopening makes no measurement.

The loaded model is attached to the reopened Run's own copy of the backend (`run.backend`), so the backend passed to `load_run` keeps the model it holds. Later checkpoints of the Run reuse the loaded model and the unchanged backend caches.

Built-in Methods are looked up in NWQLib's list of supported Methods. An external Method must be supplied explicitly as `method=YourMethod` when loading, and must match the saved implementation. A saved `Source` or module path never determines which code is imported. Method-specific formats may require their own dependencies, but do not restore arbitrary Python sessions, clients, sockets or credentials. Reconnect through the backend's normal credential configuration. See the [IBM](ibm.md), [IonQ](ionq.md), [Nexus](nexus.md) and [Slurm](slurm.md) guides.

## Circuit files {#qiskit-ucgate-compatibility}

Load saved `.qpy` circuit entries through NWQLib's loaders (`load_run`, `load_result`), not `qiskit.qpy.load`, because entries containing a Qiskit `UCGate` use a versioned container that works around a Qiskit QPY defect ([dependency issues](dependency_issues.md#qpy-and-ucgate)). Other entries remain ordinary QPY.

## Storage and folder contents {#files-arrays-and-recovery-limits}

<a id="saved-folders-are-read-only"></a>Leave the files in a Run folder under NWQLib’s control. The folder must be writable when you reopen it because the Run locks and updates its log. [Saved folders are read-only](saved_evidence.md#saved-folders-are-read-only) lists the loading checks.

### Limits on saved data

When set, `ExecutionLimits.max_data_bytes` limits the saved data and file bytes of a Run before it starts new work. The records of work already started can take the saved total beyond it ([Limits on circuits, shots and data](prepared_execution.md#limits-on-circuits-shots-and-data)). `max_data_bytes` does not bound the temporary memory of Qiskit or other SDKs, the process memory (RSS) or the serialization time. Data count against it when they are written, and loading reads a saved folder without counting its files again.

`run.extend_limits(...)` sets cumulative caps, and previous use stays counted. Save and reopen keep the ordered history of increases. A completed Result keeps the caps and their history as they were when the Result was created, even when the Run was extended later ([raise a limit during a run](prepared_execution.md#raise-a-limit-during-a-run)).

### Files, arrays and formats

A Run folder holds `run.json`, the selection file (normally `selection.json`), the run log `run.sqlite` with its adjacent `.lock` file, and the files these reference. They form one Run, and `run.json` alone is not sufficient for continuation. A folder with `run.sqlite` and no `run.json` comes from a Run whose creation stopped before any preparation or measurement, and `load_run` adds a note saying so. [Saved formats](development/archives.md#saved-formats) describes the files.

A relative `directory` is resolved once, when the Run is created or reopened, so changing the current working directory, as `%cd` does in a notebook, does not affect the open Run. The folder can be moved between sessions, because `load_run` finds its files from the path it is given.

Keep the whole folder available while using a restored `Plan` or Result. Numerical arrays load as read-only NumPy mappings, and their bytes are not normalized or regenerated. Run folders must also stay writable for run-log updates, the lock and new cache files. Available output arrays are restored with their manifests. Missing bytes remain unavailable and do not trigger another measurement.

`run.save(path)` copies the current data, the caches computed so far and a consistent copy of the run log at that point. It does not move the open Run or reset the counted work. Unchanged arrays and backend circuits can be reused after reopening. Superseded working cache files are removed only after their replacements are saved. An output array can also be present in the run log's binary storage, so file usage can include both copies.

The `.nwqlib-cache-` filename prefix is reserved for cache files that reopening can remove ([files in a Run folder](prepared_execution.md#files-in-a-run-folder)). Loaders support one current Run format and one current Result format. A folder of another format raises an error that names both formats, and the folder is neither converted nor overwritten. To read its Result or collect the jobs that its Run still waits for, open it with the NWQLib release that wrote it. A new Plan and Run in this version repeat the work and its cost. Changing an input, preparation or readout requires a new `Plan`. To change only the [analysis settings](saved_evidence.md#settings-that-analyze-accepts), reuse the saved observations.
