# Continue an interrupted run

<a id="save-results-and-continue-runs"></a>Reopen a saved [Run](glossary.md#run) folder to collect provider jobs that are still pending, to continue after an interruption or to get back a completed run's [Result](glossary.md#result). To save, load and reanalyze a completed Result, see [Save, load and reanalyze results](saved_evidence.md).

A Result folder supports inspection and the reanalysis a [Method](glossary.md#method) supports. A Run folder supports continuing the same execution, including pending jobs. Both save the original [`Plan`](glossary.md#plan) (the construction and its costs, computed by `plan` before any circuit exists).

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

For a remote backend, choose the backend and a folder before preparation. The following IBM template requires the `ibm` extra and an account authorized for the named device and instance. It continues the example of [Save a completed local run](#save-a-completed-local-run) and uses its `Plan`, named `selected`, which reads sampled counts.

```python
from nwqlib.backends import IBMRuntimeBackend

backend = IBMRuntimeBackend(device="YOUR-IBM-DEVICE", instance="YOUR-IBM-INSTANCE")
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

`run.resume()` retrieves the outcomes of outstanding original jobs and lets the Method take its next step. Known jobs and uncertain submission attempts are never replaced by a new submission. A retrieval error is raised to the caller, and the Run keeps the original locator. `run.wait(timeout=..., poll_interval=...)` repeatedly resumes until a Result is available or its timeout is reached. A timeout leaves the same Run available for later continuation.

## Settings submitted directly {#settings-submitted-directly}

Code can measure settings of a `Plan` itself and let the Run finish the rest, for example to send several circuits as one IonQ job ([IonQ batches](ionq.md#batches)). It prepares each circuit with `prepare_experiment` of `nwqlib.execution` on the Run and submits it with `submit_detached` or `submit_experiment`. In a `Plan` whose settings are fixed in advance, `run.resume()` and `run.wait()` then take each such measurement as the measurement of its setting. They read its job while it is pending, pass its data to the Method once it has completed, and prepare and submit only the settings that have no measurement. A measurement that failed, was cancelled or is uncertain keeps that outcome and its attempt identifier, as a measurement that `resume` submitted does, and nothing is submitted in its place. A circuit prepared in another Run of the same `Plan` and backend can be submitted too, and this Run then counts its job but no preparation for it. `refresh_submissions(run=run)` reads pending jobs and never submits, whereas `resume` and `wait` also continue the `Plan`.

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

The Result uses the observations collected in the Run (`run.observations`). These are the data of each setting's own measurement, which `resume` collects, and any data that code collected itself with `run.collect(data)` or `submit_experiment(..., collect=True)`. Collecting the same data again changes nothing. Further measurements of a setting are treated as follows:

- **Before `resume` has taken a measurement for the setting.** Two or more measurements submitted directly, or one whose preparation or seed differs from a preparation the Run saved for that setting, for example with `nwqlib.prepare`, leave the Run without a single measurement to use. `resume` and `wait` raise `RuntimeError` before they prepare or submit anything, and the message names the setting and the attempts.
- **Afterwards, not collected.** A further measurement submitted directly stays an extra job. Its preparation, measurement attempt and shots count against the Run's [limits](prepared_execution.md#limits-on-circuits-shots-and-data) and its data are readable by its attempt identifier, but it does not replace the setting's measurement and the Result does not use it.
- **Afterwards, collected.** The analysis receives the further measurement together with the setting's own. A Method that pools the measurements of a setting, such as `ExpectationMethod`, uses both. QSCI, LCHS and QLS analyze one measurement per setting, so `resume` and `wait` raise `RuntimeError` before they prepare or submit anything, and the message names the setting and both attempts.

After such a `RuntimeError` the Run continues the `Plan` no further. Every measurement keeps its job and data, which `refresh_submissions` and `run.completed_observation(attempt)` read as described above. The counts of a chosen QSCI measurement can still be analyzed through `occupation_counts` ([Analyze counts measured elsewhere](algorithms/qsci.md#analyze-counts-measured-elsewhere)).

A Method whose later settings depend on earlier outcomes, such as those listed under [Rebuild an interrupted preparation](#rebuild-an-interrupted-preparation), chooses and submits its own measurements, and `resume` does not take a measurement submitted directly as one of them.

## Interrupted attempts

An interrupted local attempt, such as a classical computation or a local Aer call without a recoverable backend job, has no external job to retrieve. If the Method cannot return a valid Result from the data already collected, both `resume()` and `wait()` raise `RunFailed` with `stage="recovery"`, `status="uncertain"` and the original attempt's identifier in `attempt`.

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
- **What it costs.** The earlier attempt stays counted, and each new circuit preparation counts against `max_total_circuits`, so `run.trace.preparations` can exceed the number of settings. That limit caps preparations and measurement attempts separately, not their sum. The new circuit counts against `max_data_bytes` like any other. Before the first new preparation, the Run compares the preparations that the rest of the `Plan` still needs with `max_total_circuits`, so a budget too small for them refuses with nothing new counted. `run.extend_limits(max_total_circuits=...)` raises that limit.
- **What the request covers.** The request ends with that call. A preparation that fails again stays counted, and going on needs another call with `rebuild_preparations=True`. `run.wait()` never rebuilds. When no setting needs rebuilding, the call is an ordinary `resume`.

In NWQLib's checks on Aer and on an offline IBM test service, the value of a rebuilt Run equals the value of an uninterrupted Run of the same `Plan`. A provider's compilation can change with its device calibration and its sampling is random, so on a live device the same seed does not promise the same bits. This recovery has been checked only offline.

The option covers local preparation in a `Plan` with fixed settings. Three cases fall outside it:

- A remote preparation with saved local data continues by reading its original upload or compilation job from the provider, and an upload or compilation is never started a second time ([Nexus](nexus.md)).
- A Method whose later settings depend on earlier outcomes keeps its own refusal, and the option adds no preparation to it. This applies to ADAPT-GCiM (`ADAPT`), random-walk phase estimation (RWPE), Lanczos with `SensitivitySampling`, and to `FixedGCIM` and quantum filter diagonalization (QFD) with `PencilSampling`. A new Run with a larger limit prepares the `Plan` again and can repeat earlier jobs, and the original saved observations stay readable. `resume_augmented_lagrangian` and `resume_box_refinement` do not make this request either, as described under [QHD constrained and refinement runs](#qhd-constrained-and-refinement-runs).
- A limit that is part of the saved backend configuration or of the `Plan`, such as `max_input_bytes` of IonQ and Nexus or the Method's `max_bytes`, cannot be raised in the Run. A preparation that such a limit refuses fails again when rebuilt, and passing the limit needs a new Run, which repeats earlier jobs.

## Methods that iterate between rounds

RWPE, Lanczos with `SensitivitySampling` and ADAPT continue their own iteration on this same Run. Ordinary `resume` does not retry an interrupted classical analysis. Where the Method supports explicit recovery, `run.resume(reanalyze=True)` retries that saved analysis step. This retry can change a later optimizer trajectory and is separate from retrieving a pending quantum job.

## QHD constrained and refinement runs

Each unrefined quantum Hamiltonian descent (QHD) augmented-Lagrangian round and each box-refinement level executes its `Plan` in its own Run, its inner Run. Automatic inequality selection (`inequality_form="auto"`) can plan additional inner Plans for comparison before that execution. The constrained run saves the round's resolved inequality representation before its first inner Run and reuses it on resume. With `directory=...`, both `solve_augmented_lagrangian` and `refine_box` create these Runs on disk under one directory and keep an outer record of the completed rounds and levels. `resume_augmented_lagrangian` and `resume_box_refinement` continue an unfinished round's or level's Run with `load_run` under the rules of this page and never give it a second Run ([QHD guide](algorithms/qhd.md#constrained-problems)).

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

The Run folder keeps the [Problem](glossary.md#problem), Method, output, reconstruction (the data the Method needs to interpret the observations) and randomness together with the preparation records, submission attempts, observations, limits and the work counted against them, and the Method's iteration decisions. A row chosen with `comparison.select` ([Plan, compare and solve](scientist.md)) also keeps its original `PlanEstimate` and `Allocation`. Continuation does not reevaluate the profile, replace shots or configure the backend from an Allocation. Changed runtime or compiler evidence remains distinct from the original forecast, as described in [Check device fit and run time](profiles.md#original-forecasts-and-observed-telemetry).

Saving writes the data each Method chose and the caches it has already computed. Examples include:

- linear combination of Hamiltonian simulation (LCHS) quadrature, source times, product-formula (PF) schedules, quantum signal processing (QSP) phases and matrix-product-state (MPS) cores
- quantum linear system solver (QLS) encoding and the original factors that a classical QLS `Plan` reuses
- the eigensystem, reference state and spectral weights that quantum phase estimation (QPE) has already computed

Empty or unavailable caches stay empty or unavailable. Saving does not run a phase search, eigensolver, tensor-train singular value decomposition (TT-SVD), objective-grid evaluation or backend compilation to recreate missing data. Shared array and circuit objects are written once per save, by Python object identity.

The QSP phases of a quantum QLS Run are data of its circuits rather than a cache. The Run writes them in the same step as the record of the first preparation that uses them. The record of each circuit names them, and analysis reads the residual of the named phases. A Run or Result whose data no longer hold them reports that residual as unknown and computes no new phases ([Phase synthesis in a Run](algorithms/qls.md#phase-synthesis-in-a-run)).

An Aer noise model attached to the backend is saved with its error circuits, the gates and qubits they apply to, and its basis gates, which determine the Aer target for which later preparations build circuits. Loading starts from the saved basis gates and reconstructs quantum and readout errors with their probabilities, parameterized gates and all-qubit or local qubit associations. Loading uses the saved parameters rather than replacing a gate name with a fixed matrix. Restoring this data does not simulate the error channel or run another measurement, and Qiskit Aer's usual checks of the error objects still apply.

The loaded model is attached to the reopened Run's own copy of the backend (`run.backend`), so the backend passed to `load_run` keeps the model it holds. Later checkpoints of the Run reuse the loaded model and the unchanged backend caches.

Built-in Methods are looked up in NWQLib's list of supported Methods. An external Method must be supplied explicitly as `method=YourMethod` when loading, and must match the saved implementation. A saved `Source` or module path never determines which code is imported. Method-specific formats may require their own dependencies, but do not restore arbitrary Python sessions, clients, sockets or credentials. Reconnect through the backend's normal credential configuration. See the [IBM](ibm.md), [IonQ](ionq.md), [Nexus](nexus.md) and [Slurm](slurm.md) guides.

## Circuit files {#qiskit-ucgate-compatibility}

Load saved `.qpy` circuit entries through NWQLib's loaders (`load_run`, `load_result`), not `qiskit.qpy.load`, because entries containing a Qiskit `UCGate` use a versioned container that works around a Qiskit QPY defect ([dependency issues](dependency_issues.md#qpy-and-ucgate)). Other entries remain ordinary QPY.

## Storage and folder contents {#files-arrays-and-recovery-limits}

<a id="saved-folders-are-read-only"></a>Treat a saved Run folder as read-only, as for a saved Result. [Saved folders are read-only](saved_evidence.md#saved-folders-are-read-only) lists the loading checks.

### Limits on saved data

When set, `ExecutionLimits.max_data_bytes` limits the saved data and file bytes of a Run before it starts new work. The records of work already started can take the saved total beyond it ([Limits on circuits, shots and data](prepared_execution.md#limits-on-circuits-shots-and-data)). `max_data_bytes` does not bound the temporary memory of Qiskit or other SDKs, the process memory (RSS) or the serialization time. Data count against it when they are written, and loading reads a saved folder without counting its files again.

`run.extend_limits(...)` sets cumulative caps, and previous use stays counted. Save and reopen keep the ordered history of increases. A completed Result keeps the caps and their history as they were when the Result was created, even when the Run was extended later ([raise a limit during a run](prepared_execution.md#raise-a-limit-during-a-run)).

### Files, arrays and formats

A Run folder holds `run.json`, the selection file (normally `selection.json`), the run log `run.sqlite` with its adjacent `.lock` file, and the files these reference. They form one Run, and `run.json` alone is not sufficient for continuation. A folder with `run.sqlite` and no `run.json` comes from a Run whose creation stopped before any preparation or measurement, and `load_run` adds a note saying so. [Saved formats](development/execution.md#saved-formats) describes the files.

A relative `directory` is resolved once, when the Run is created or reopened, so changing the current working directory, as `%cd` does in a notebook, does not affect the open Run. The folder can be moved between sessions, because `load_run` finds its files from the path it is given.

Keep the whole folder available while using a restored `Plan` or Result. Numerical arrays load as read-only NumPy mappings, and their bytes are not normalized or regenerated. Run folders must also stay writable for run-log updates, the lock and new cache files. Available output arrays are restored with their manifests. Missing bytes remain unavailable and do not trigger another measurement.

`run.save(path)` copies the current data, the caches computed so far and a consistent copy of the run log at that point. It does not move the open Run or reset the counted work. Unchanged arrays and backend circuits can be reused after reopening. Superseded working cache files are removed only after their replacements are saved. An output array can also be present in the run log's binary storage, so file usage can include both copies.

The `.nwqlib-cache-` filename prefix is reserved for cache files that reopening can remove ([files in a Run folder](prepared_execution.md#files-in-a-run-folder)). Loaders support one current Run format and one current Result format. Other versions raise an explicit format error and are not converted or overwritten. Changing an input, preparation, readout or scientific setting requires a new Problem or Method and a new `Plan`.
