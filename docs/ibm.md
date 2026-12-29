# IBM Runtime

<a id="ibm-runtime-execution"></a>`IBMRuntimeBackend` runs NWQLib's circuits on an IBM Quantum device through Qiskit IBM Runtime. Install the `ibm` extra, construct a connection for your device and instance, and run with the steps in [Run on any backend](backends.md#run-on-any-backend). The example below is a template and is not run here, because it needs an IBM account:

```python
from nwqlib.backends import IBMRuntimeBackend

backend = IBMRuntimeBackend(device="YOUR-IBM-DEVICE",
                            instance="crn:v1:bluemix:public:quantum-computing:REGION:a/ACCOUNT-ID:INSTANCE-ID::")
```

The configuration cannot change after construction.

The backend returns sampled counts through the client-side SamplerV2 of qiskit-ibm-runtime. When the [Method](glossary.md#method) requests a provider expectation estimate, as `ExpectationMethod(estimate_precision=...)` does, the backend returns it through the client-side EstimatorV2. These primitives build each job on your computer and send it to IBM's `executor` program. When the [Run](glossary.md#run) reads the job, they turn the returned result into counts or estimates on your computer. The `ibm` extra requires qiskit-ibm-runtime 0.52.0 or later, the first release whose top-level `SamplerV2` and `EstimatorV2` are these primitives ([Dependency issues](dependency_issues.md#qiskit-ibm-runtime)).

Before contacting the service, the backend rejects two kinds of request:

- exact readouts, which a simulator computes from the state with `shots=None`, without shot sampling and subject to numerical rounding
- [trajectory readout](backends.md#trajectory-readout), which reads several points of one simulated evolution

NWQLib's error budget, the error bounds and checks that it reports as [error evidence](glossary.md#error-evidence), covers only NWQLib's own computation. It excludes what the IBM SDK and service do to a job, such as error mitigation, twirling, the processing of observables and shots and the uncertainties they report, and it excludes hardware error. NWQLib keeps the returned counts and estimates without correcting them, and [Client-side primitives](dependency_issues.md#client-side-primitives) lists the SDK behavior that changes them.

## Credentials {#credentials}

The constructor reads no credentials and does not contact the service. Preparing or refreshing a run loads the SDK and its credentials. With `account_name`, the backend uses that saved SDK account. Otherwise it reads the environment variable named by `token_env`, by default `NWQLIB_IBM_RUNTIME_TOKEN`. If that variable is unset when a preparation would open the service, the preparation fails before anything is counted or sent, and the same run continues once it is set. Secrets are not saved in the run's records.

To use a saved account, save it once with the SDK, for example `QiskitRuntimeService.save_account(token=..., instance=..., name="my-account")` from `qiskit_ibm_runtime`, and pass its name:

```python
from nwqlib.backends import IBMRuntimeBackend

backend = IBMRuntimeBackend(device="YOUR-IBM-DEVICE",
                            instance="crn:v1:bluemix:public:quantum-computing:REGION:a/ACCOUNT-ID:INSTANCE-ID::",
                            account_name="my-account")
```

Pass the full CRN of the instance, copied from the Instances page of IBM Quantum Platform, as `instance`, both here and in `save_account`. The instance passed here must be the one whose jobs the Run will read, because retrieval and job recovery compare it with the CRN that IBM records for each job. The SDK also accepts an instance's name and submits jobs with it, but a Run configured with a name could not match its own jobs when it reads them, so `IBMRuntimeBackend` raises `ValueError` for an `instance` that does not start with `crn:`, before it contacts the service.

`save_account` writes the key in plain text to `~/.qiskit/qiskit-ibm.json` and refuses a name that is already saved unless `overwrite=True` is passed, which replaces that saved account. The [IBM hardware workflow notebook](https://github.com/pnnl/NWQLib/blob/main/examples/ibm_hardware_run.ipynb) shows how to save, list and replace a personal account without printing its key, and how to run, limit and reopen a run with it.

## Submit and wait {#ibm-runtime-prepared-execution}

Pass the connection to `nwqlib.prepare(plan, backend=backend, directory=...)`, call `nwqlib.submit(prepared)` and continue through the returned run. [Save and reopen pending work](run_archives.md#save-and-reopen-pending-work) shows how to save that run and reopen it later. Job mode is the default. `mode="batch"` or `mode="session"` attaches every job to the existing Batch or Session whose ID you pass as `container_id`.

Before the Run records a job, it checks where the job will go. In job mode it refuses to submit inside a `with Session(...)` or `with Batch(...)` block, which would move the job into that container. In batch or session mode it looks the container up by its ID and refuses one that belongs to another device or instance, or that IBM reports closed. These refusals, and an error of the lookup itself, count no attempt and no shots, and the Run keeps its earlier jobs and results. After leaving the `with` block or once the lookup works again, `run.resume()` continues the same Run. When the container has closed, for example after the pilot stage of `PencilSampling`, the Run keeps the pilot's results and counted shots and can send the jobs it still needs to another open container ([Continue in another Batch or Session](#continue-in-another-batch-or-session)).

Preparation transpiles to the device's instruction set and keeps the logical-to-physical layout, the effective primitive options, the SDK versions and the [native two-qubit depth](#native-two-qubit-depth) of the compiled circuit. The effective options are the requested `options_json` with the defaults that preparation writes in:

- resilience level 0 for an estimate
- an explicit `false` for each unset dynamical-decoupling or twirling option of counts

Every job of the preparation is built with these effective options. The client-side primitives apply the twirling, dynamical-decoupling and mitigation options on your computer while they build the job. The metadata of an Estimator job, which each estimate saves, reports the options that the Estimator applied. The default `optimization_level` is 1, and the [rules shared by all backends](backends.md#optimization-level) apply.

### Options that are refused

The options and the experiment's readout, shots and circuit width decide these refusals, so each comes before the experiment's preparation is counted:

- An `initial_layout` whose length differs from the number of qubits of a Sampler or Estimator circuit. The layout names one physical qubit for each qubit of a circuit, so it fits a Plan only when all its circuits have that width. ADAPT can measure a reference with an ancilla and then screen gradients without it. Leave `initial_layout` as None for circuits of different widths. Each preparation checks its own width.
- `environment.private=true`. IBM returns the result of a private job only once, so a Run could not read it again after a failed or interrupted retrieval. Leave the option false.
- `default_shots` or `default_precision` for an Estimator estimate, whose precision the Plan sets with `ExpectationMethod(estimate_precision=...)`.
- Gate or measurement twirling of counts, unless `options_json` sets `twirling.num_randomizations` and `twirling.shots_per_randomization` to integers whose product is the shots of each experiment, such as 16 and 64 for 1024 shots. Otherwise the Sampler chooses the split itself and can return another number of shots ([Client-side primitives](dependency_issues.md#client-side-primitives)). Twirling without two integers is refused at the first check of a counts request. This rule has two further effects:
    - One `options_json` holds the split for every experiment of a Run, so a Run whose experiments request different shots cannot twirl its counts. For a Plan with fixed measurements, NWQLib checks every requested shot count against the split before preparing the first circuit. This includes QSCI settings that get different shares of a total budget.
    - With `SensitivitySampling` of Lanczos or `PencilSampling` of `FixedGCIM`, ADAPT-GCiM or QFD (quantum filter diagonalization), every setting of the pilot and main stages must request the product $t$, so each stage of $k$ settings needs exactly $kt$ shots. Before the first pilot circuit, the Run refuses a Plan whose pilot or main stage has another total. ADAPT-GCiM checks the selected basis when growth ends. The results of the pilot stage decide the shots of each main setting, which are usually unequal, so a main stage whose settings do not all request $t$ is refused after the jobs of the pilot stage have run, before any main circuit is prepared.

The SDK can also refuse a request while it builds the job, which happens after the Run has recorded the submission. No request reaches IBM, so no job runs and nothing is charged. NWQLib cannot tell such a refusal from a failure after the request was sent, so the submission stays [uncertain](glossary.md#uncertain), its work stays counted and it is not submitted again. The SDK's error message describes the refusal. Change the options or the observable and start a new Run of the [Plan](glossary.md#plan) ([Interrupted attempts](run_archives.md#interrupted-attempts)).

For example, with qiskit-ibm-runtime 0.52.0, the Estimator refuses in this way zero-noise extrapolation with `resilience.zne.extrapolator` set to `"double_exponential"` and the default three noise factors, and probabilistic error cancellation with `resilience.layer_noise_model` unset.

### Limits of one job {#limits-of-one-job}

Before the Run records a job, NWQLib compares the compiled circuits with these limits from [IBM's job limits page](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/job-limits):

- 30,000,000 RZ gates, 20,000,000 SX gates and 5,000,000 two-qubit gates in one circuit
- 4,700,000,000 output bits in one Sampler job, counted for each circuit, or each row of parameter values, as its measured classical bits times its shots

These counts never exceed what IBM counts. A classical bit counts only when a measurement outside any `if_test` or other control-flow block writes it, so a bit that no measurement writes, such as the unused phase bit of a diagonal [GCiM](algorithms/gcim.md) setting, adds nothing, and neither does a second measurement into the same bit. Gates and measurements that IBM adds while running the job, for twirling or dynamical decoupling, only increase IBM's counts. A job refused here would therefore exceed the limit on IBM too, while a job within these counts can still exceed a limit because of those additions. IBM checks its limits again when it receives the job, including its limit on the instructions of each qubit, which NWQLib does not check. IBM's output-bit limit also covers Estimator jobs, whose output bits NWQLib does not compute, so only IBM checks that limit for them. Their jobs and attempts count in the Run as any others do.

When the circuits that a Run would send together exceed the output-bit limit, it sends them in their order as several jobs, each as large as the limit allows. A circuit that exceeds a limit on its own is refused before its submission is recorded, so no job, attempt or shot is counted for it, and its preparation stays counted. Fewer shots in a new Plan bring it within the output-bit limit. A circuit beyond a gate limit needs fewer gates, from a smaller problem or another Method or compilation setting. Circuits passed together to `submit_detached` are sent as one job, so a set beyond the output-bit limit is refused, and the error names how many of them fit.

### Saved circuits and retrieval

The run folder keeps each circuit as QPY (Qiskit's binary circuit format) before submission, so a prepared but unsubmitted circuit survives an interruption. Before the Run keeps those bytes, it makes two comparisons:

- their number with what is left of `max_data_bytes`
- twice their number, for the two copies held in memory while they are written, with the Method's `max_bytes` or the physical memory of the computer

The second comparison is a coarse estimate and not a bound on process memory, and Qiskit has already serialized the circuit by the time this comparison runs.

Either refusal leaves the preparation counted without a record. After a data limit, `run.extend_limits(max_data_bytes=...)` and `run.resume(rebuild_preparations=True)` finish the same Run without repeating a job ([rebuild an interrupted preparation](run_archives.md#rebuild-an-interrupted-preparation)). Later retrieval uses the original job and does not serialize the circuit again, and resuming a known job uses its original job ID without recompiling or submitting another job.

The saved QPY circuits are not content-hashed or authenticated, and editing them does not trigger a check of the archive's mathematical assumptions. They have ordinary local IDs and keep their saved bytes. Jobs already submitted and their returned results still describe their original executions.

A failed retrieval records the original job state and raises the original exception with its traceback, and a later explicit refresh can retrieve the same job. Errors in decoding a result are raised and are not treated as a pending job.

A PUB (primitive unified bloc) is the unit of input of an IBM primitive, a circuit with its parameter values and its shot count or precision. When NWQLib fails to decode one PUB of a job, the PUBs decoded before that one stay saved. The SDK, however, turns the whole returned result into counts or estimates in one step when the job is read, so an error in that step leaves no PUB of the job decoded, and each later read repeats that step.

### Continue in another Batch or Session {#continue-in-another-batch-or-session}

A Batch or Session can close, or stop accepting new jobs, before a Run in batch or session mode has sent all its jobs. Before each job, the Run looks the container up and reads its details once. It refuses the job, with a message that names `run.change_container`, when IBM reports the container closed, in the state `pending_closed` or with `accepting_jobs` false. IBM can report a Batch that was closed while its jobs ran as `open` with `accepting_jobs` false. The refusal comes before the Run records the job, so it counts no attempt and no shots. A container that stops accepting jobs after this check refuses the job request itself, and that submission stays [uncertain](glossary.md#uncertain) and counted. The Run keeps its preparations, jobs, results and counted shots, and it can send the jobs it still needs to another open container:

1. Open another Batch or Session with qiskit-ibm-runtime, of the Run's mode, on the same device and in the same instance, and note its ID.
2. Call `run.change_container(container_id="...")` on the open Run. If the Run is closed, reopen its folder first with `load_run(folder, backend=backend)`, where `backend` is the Run's original configuration. The call looks the ID up and saves the change, and it prepares and sends nothing.
3. Call `run.resume()` or `run.wait()`. The Run collects the jobs it already sent, by their job IDs, and sends the circuits it has not yet submitted, including those already prepared, to the new container.

The call refuses a container of another mode, device or instance, a closed one and one whose details report that it no longer accepts jobs, and a refusal saves and sends nothing. The Run checks the container in the same way again before each job. Only `run.change_container` changes a Run's container. `load_run` refuses a backend whose `container_id` differs from the saved configuration, so reopen the folder with the original backend also after a change. The configuration, with the device, instance, options, `calibration_id`, fractional-gate choice and the job size of `with_batching`, stays as it was prepared.

`run.container_id` gives the ID that the next job joins. `run.container_changes` lists each change with the old and new IDs and the jobs, attempts and shots that the Run had recorded before it, and `run.trace.submissions` lists the jobs in the order they were sent, with their job IDs, so the jobs before a change's `jobs` count went to its old container or an earlier one. A Result keeps the changes in `result.data.trace.container_changes`, also after `result.save` and `load_result`.

A change does not repeat work. A job that the closed container cancelled or failed stays counted and is not sent again, so a Run that still needs its results cannot finish. A job whose submission is uncertain stays uncertain, and `refresh_submissions(run=run)` of `nwqlib.execution` looks for it without sending new jobs.

The jobs on the two sides of a change can run under different device calibrations and noise. After the change, the Method can use measurements from both sides without any further step, as it would in one container. It can also use measurements from before the change to choose later ones, as the pilot of `PencilSampling` sets the shots of the main stage, whether or not every measurement enters the final estimate. NWQLib records when the change happened and which jobs ran before it, with each job's ID and the times the Run recorded for it, and the printed Result has a line that points to `data.trace.container_changes`. NWQLib does not record the calibration of a job or correct for a difference. Decide before you call `run.change_container` whether such a difference matters for the accuracy you need, for example from the device's calibration data, and start a new Run if it does.

## Circuits that differ only in angles {#ibm-templates}

When all [settings](glossary.md#setting) of a Plan are fixed before running, its Run prepares one circuit for each experiment. For an experiment whose `MeasurementBatch` has range axes (`RangeAxis`), the Run prepares one circuit for each combination of axis values, such as each row of `LCHS(estimator="sampled_pairs")`. Preparation compiles one template circuit with the rotation angles as parameters for each group with the same gates, when these circuits meet all of these conditions, as those rows do:

- they return counts
- they differ only in rotation angles
- they share one readout, shots included

One job then sends the unsubmitted circuits, each group as one Sampler PUB with one row of parameter values per circuit. A chosen [job size](#group-circuits-into-jobs) or IBM's [output-bit limit](#limits-of-one-job) can split them into several jobs, each with its own PUB of the rows it sends. Every circuit keeps its own [preparation record](glossary.md#preparation-record), with its values in [`PreparedArtifact.template`][nwqlib.execution.PreparedArtifact], its own attempt and its requested shots, which count against the Run's limits. A reopened Run binds the angles of a later circuit to the saved template without compiling again. A Method declares these groups with `Method.row_templates` ([Extending NWQLib](api/extending.md)).

`IBMRuntimeBackend(use_fractional_gates=True)` opens the device with IBM's fractional gates, $\mathrm{RX}(\theta)$ at any angle and $\mathrm{RZZ}(\theta)$ with $0\le\theta\le\pi/2$, and compiles for that device. Preparation refuses a device without these gates. It also refuses the options that IBM documents as unsupported with them:

- gate twirling
- probabilistic error cancellation
- noise amplification by probabilistic error amplification (PEA), including Estimator resilience level 2

The compiler cannot fold an RZZ angle that is a parameter of such a compiled circuit into that range, so preparation folds each circuit's angles without compiling again, keeping the unitary and its global phase. The circuits that need the same correction gates then share one folded template and one PUB, so the number of PUBs depends on the angles. The [`IBMRuntimeBackend`][nwqlib.backends.ibm_runtime.IBMRuntimeBackend] reference gives the folding rule. The SDK test checks the folded angles, corrections and phase against the eigenvalues of the original RZZ gate.

With qiskit-ibm-runtime 0.52.0 and samplomatic 0.21.0, the Sampler refuses measurement twirling of these folded circuits while it builds the job, with an error about the shape of `parameter_values`. The submission then stays uncertain ([Submit and wait](#ibm-runtime-prepared-execution)).

For QSCI, IBM Runtime groups circuits awaiting submission by their requested shots and sends each group as a Sampler job. With `QSCI.from_preparations(...)`, `shots` applies to each supplied circuit, so without a [job size](#group-circuits-into-jobs) a new Run submits them together in one job, unless they exceed IBM's [output-bit limit](#limits-of-one-job) and go as several. For [Hamiltonian-guided QSCI](algorithms/qsci_guide.md#guided-ground-state), the Plan combines identical gate sequences before IBM groups the circuits into jobs. Combining circuits can increase the job count. For example, 512 one-shot circuits can fit in one job, while two combined requests of 384 and 128 shots need two jobs. With `max_guided_shots=128` the latter requests become four equal ones that can share a job. The two-site example in the QSCI notebook requests two circuits with different shot counts, hence two jobs. With `combine_guided=False`, the same 400,000 shots require 640 circuits at 312 shots and 640 at 313. These also fit in two jobs under the output-bit limit, but the Run then needs `ExecutionLimits.max_total_circuits` of at least 1,280. Each setting's counts identify its own job and position in the returned data.

## Group circuits into jobs {#group-circuits-into-jobs}

Without a choice, each Method decides how its circuits share IBM jobs. QSCI sends the circuits that request equal shots as one job, all its jobs at once. The rows of a template, such as those of `LCHS(estimator="sampled_pairs")`, go in one job. Every other Method sends one circuit per job and waits for its result before sending the next. With or without a choice, circuits beyond IBM's [output-bit limit](#limits-of-one-job) go as several jobs.

To set the number of circuits in one job, pass the backend that `with_batching` returns to `prepare` or `solve`:

```python
backend = backend.with_batching(max_circuits_per_job=27)
```

With a limit N, the Run takes the next N circuits of the Plan that have not been submitted, in Plan order, prepares them and sends those that request equal shots as one job. Every built-in Method with fixed settings declares its settings independent, which lets circuits of equal shots share a job. A Method of your own that subclasses one of them, such as `FixedGCIM`, groups its circuits the same way. In a Method of your own written on `Method` with its default execution, only the rows of one template share a job, and its other circuits still go one per job. A row of parameter values counts as one circuit. One job is pending at a time. The next job goes once every result of the previous one is saved, and the next N circuits once all of these have been sent. A job of a circuit that you submitted directly and that the Run takes as that circuit's measurement ([Settings submitted directly](run_archives.md#settings-submitted-directly)) counts as a previous job too. A failed job without a required measurement or a read error stops new jobs, and the jobs already sent are still read. RFE's queries of 128, 128, 384, 384, 256, 256, 256 and 256 shots, for example, form 3 jobs with N = 4 (queries 1–2, 3–4 and 5–8) and 5 jobs with N = 3. `max_circuits_per_job=1` sends one circuit per job, and `None` returns to the Methods' own grouping. The limit applies to the jobs that `submit`, `resume` and `wait` send. A list of prepared circuits passed to `submit_detached` goes as the one job it describes, and is refused whole when it exceeds a limit of one job. The [`with_batching`][nwqlib.backends.ibm_runtime.IBMRuntimeBackend.with_batching] and [`max_circuits_per_job`][nwqlib.backends.ibm_runtime.IBMRuntimeBackend.max_circuits_per_job] reference entries give the same rules.

Each circuit keeps its own preparation, seed, attempt, shots and result, so the grouping changes how many jobs carry the circuits, not what is measured. The circuits of one job share its queue wait and its time limit, such as `max_execution_time` in `options_json`. Fewer jobs do not establish a shorter run, a lower cost or independent shots ([Counts](#counts)). A Method whose next circuit depends on the previous result, as in RWPE or the growth steps of ADAPT, sends one circuit per job with any limit. A Method with a pilot and a main stage, such as QFD with `PencilSampling`, groups the settings of one stage only, so its main settings go after the pilot's results have set their shots. A job also stays within the [limits of one job](#limits-of-one-job), so circuits beyond IBM's output-bit limit go as several jobs.

The choice is saved with the Run and is not part of the backend's configuration, so `load_run` accepts a backend with another choice as the saved configuration. `load_run` with a backend that was given no choice continues with the saved one. A backend from `with_batching` replaces it. The Run saves the new choice before any new work, waits for the results of the job already sent, and groups the circuits not yet submitted under the new limit. Saving the new choice adds a little saved data, so a Run whose saved data have reached its `max_data_bytes` refuses it, and `load_run` raises. Reopen such a folder with a backend that has no choice, raise the limit with `run.extend_limits(max_data_bytes=...)`, close the Run and reopen it with the new choice. `run.backend.max_circuits_per_job` reports the limit in effect, including one saved with a reopened folder, and the notebook progress display shows it when the Run is prepared or reopened. `load_run` of another folder, `prepare` and `solve` take from `run.backend` only a choice made with `with_batching`. Without one, the other folder continues with its own saved limit, and a new Run uses the Methods' own grouping.

## Counts

SamplerV2 returns joint classified counts. Each PUB keeps its original item position, also when one prepared circuit appears more than once. Named classical registers are joined shot by shot before the logical bit order is restored.

Each circuit of a job returns its own set of shots, which by itself establishes neither independence nor stationarity. With twirling, the Sampler combines the shots of all its randomizations into one set of counts. Shots of one randomization can share noise, so counts whose number equals the requested shots still do not establish independent, identically distributed shots. The intervals that NWQLib computes from them remain conditional on the declared sampling model. Fixed simulator seeds can repeat known data and do not establish independent observations.

Before the registers of one Sampler PUB are joined, `sampler_decode_bytes` in `nwqlib.backends.ibm_runtime` estimates the arrays of joining and decoding them at $S\cdot(9\cdot Q+w+32)$ bytes for $S$ shots, $w$ classical bits and $Q$ packed bytes per shot over all registers. The estimate is checked against the run's `ExecutionLimits.max_data_bytes` ([Engineering constants](ENGINEERING_CONSTANTS.md)). This check applies `max_data_bytes` to one PUB at a time, separately from the run's cumulative total of saved data, and does not bound Python object memory, Runtime transport or whole-process memory.

The representation of the counts depends on the number of classical bits:

- Up to 64 classical bits, the backend returns one uint64 index and one int64 count per distinct outcome.
- Above 64 classical bits, it returns bit-string count keys, and their Python strings and dictionaries are not part of the estimate.

The shared decoder checks either representation against the cardinality of the prepared readout and builds the public count records.

## Native two-qubit depth {#native-two-qubit-depth}

The native two-qubit depth of a circuit is its two-qubit gate depth after compilation to the device's instruction set, including the routing that the compilation adds. It is the largest number of two-qubit gates on any chain of operations that depend on one another. Preparation records it for each compiled circuit in [`PreparedArtifact.native_depth`][nwqlib.execution.PreparedArtifact].

`FixedGCIM`, ADAPT and QFD read it when you pass `max_2q_depth=D`. With `with_batching`, NWQLib checks each circuit of a group it prepares together as soon as it is compiled and compiles no further circuit of that group after one that the limit refuses. For example, measurement twirling leaves every depth unqualified, so a new Run stops after compiling one circuit, and with D = 1 a group whose third circuit is the first deeper than 1 stops after compiling three. It checks all the circuits prepared together before sending the first job, even if different shot counts put the circuits in separate jobs. It checks the circuits of each job before submission. After reopening, the first check also covers the required circuits already prepared but still unsent, even if you have reduced the job size. A circuit whose depth exceeds D, or whose depth is not qualified in the sense below, is not submitted. What happens then depends on the method:

- A `FixedGCIM` or QFD run raises `nwqlib.backends.inspection.NativeDepthCapRefusal`.
- An ADAPT run ends with the stop reason `native_depth_refused` and the last pencil it solved.

In both cases the circuits submitted earlier keep their counts and shots. IBM Runtime is the only backend that computes this depth, so on every other backend an integer limit refuses the first circuit.

A recorded depth is qualified, that is, it is the depth of the compiled circuit that NWQLib submits with no request to change its gates, only when all of these hold:

- The circuit is a counts (SamplerV2) preparation. An Estimator preparation never has a qualified depth, because the provider measures the observable with circuits that it builds from the submitted one.
- The effective options keep `dynamical_decoupling.enable`, `twirling.enable_gates` and `twirling.enable_measure` false, so that the provider runs the submitted circuit without changing its gates. An option set to `true` stays on and leaves the depth unqualified.
- Every operation of the compiled circuit has a known meaning on the device target (`nwqlib.backends.inspection.inspect_native_depth` lists the operations that qualify).

Experiments that differ only in their rotation angles, such as the rows of LCHS (linear combination of Hamiltonian simulation) `sampled_pairs`, run one compiled template bound to each row's values, or, with fractional gates, one of the circuits folded from it whose RZZ angles lie in $[0,\pi/2]$. Every row of such a circuit runs the same gates on the same qubits, so its recorded depth is that of the circuit bound to its first row.

Such a recorded depth is qualified only when the device accepts every value of each parameterized gate, as it does for a gate without angle bounds and for the folded RZZ gates. Folding adds only single-qubit gates, so the folded circuits of one template have the same two-qubit depth.

An unqualified depth is unknown, never zero, and its reason is recorded in its place. With an integer limit, an unqualified depth refuses the circuit. Without a limit, the default `None`, preparation and execution continue as usual.

The limit also refuses a circuit whose preparation recorded a version of nwqlib, Qiskit or qiskit-ibm-runtime other than the installed one, as after a Run is reopened in another environment. This refusal raises `NativeDepthCapRefusal` with its `provenance` set for every method, ADAPT included, and the Run stays resumable. Reopened where the recorded versions are installed, the Run checks the same circuit against the limit again. A new Run prepared in the installed environment records depths of its own.

## Expectation estimates

For finite-Pauli expectation, `ExpectationMethod.estimate_precision` selects EstimatorV2. The Estimator sets the shots of each measurement configuration, a group of Pauli terms measured together, from the precision. `ExecutionLimits.max_total_shots` does not count these shots, so that limit does not cap Estimator spending.

NWQLib maps the full weighted observable, including identity terms and every nonzero coefficient, to the circuit's physical layout and passes it to the Estimator. The Estimator can then remove terms whose coefficients are at most 1e-8 in absolute value ([Client-side primitives](dependency_issues.md#client-side-primitives)). The default resilience level is zero. Other supported options require explicit selection, and experimental overrides are rejected before preparation.

The returned signed estimate is kept without clipping. Each estimate also keeps these values separately:

- the reported `stds`
- the `ensemble_standard_error`, when the Estimator returns one
- the requested settings
- the returned metadata

`EstimateValue.standard_error` holds the reported `stds` only when it is finite and nonnegative and the request turns zero-noise extrapolation (ZNE) off, with `resilience.zne_mitigation` set to `false` or at resilience level 0 without that option. Otherwise it is `None`, and `uncertainty_unavailable` gives the reason. NWQLib does not verify the statistical interpretation of these values, and its error budget excludes the provider's processing and hardware error.

## Runs on IBM hardware {#runs-on-ibm-hardware}

On 2026-12-01 each built-in Method that this backend supports ran one small problem with a known exact answer on an IBM device. Every job completed and returned the planned shots, or the Estimator's estimate. Each run saved its Run and its [Result](glossary.md#result), and both, reopened in a new process, gave the same result and named the same jobs.

The runs used release-candidate builds of NWQLib 1.0.5, which save Runs in `nwqlib.run/26` and Results in `nwqlib.result/19`, the formats of v1.0.5, with qiskit-ibm-runtime 0.52.0 and Qiskit 2.6.2, in job mode. ExpectationMethod used the client-side Estimator at precision 0.1 and resilience level 0, and the other Methods used the client-side Sampler with dynamical decoupling and twirling off.

The table below compares each result with the exact answer through a model of the device. The comparison uses a global depolarizing model of the device that was fixed before any hardware data. It multiplies every measured expectation other than the identity by a visibility $v$ between 1 and $0.98^g\,0.95^q$, where $g$ is the largest number of two-qubit gates in one compiled circuit of the run and $q$ the number of measured qubits. It widens the resulting range of the Method's result by the sampling tolerance of the planned shots.

The model only describes the device for this comparison. It is not an error bound of NWQLib, and the outcome of the comparison does not decide whether a run worked.

| Method | Problem and exact answer | Device | Jobs, circuits and shots | Result | Comparison with the exact answer | IBM-reported usage (resource units) |
| --- | --- | --- | --- | --- | --- | --- |
| ADAPT | Lowest eigenvalue of $Z$ from $\lvert+\rangle$ with the pool $\{iY\}$ and one selection, −1 | `ibm_fez` | 4, 4, 8000 | −0.9522 | Within the model range | 0.148 |
| ExpectationMethod | $\langle1\rvert Z\lvert1\rangle$, −1 | `ibm_fez` | 1, 1, Estimator precision 0.1 | −0.98 | Within the model range | 0.029 |
| FixedGCIM | Lowest eigenvalue of $\mathrm{diag}(1,-1)$ in the basis $(2,1)/\sqrt5$, $(1,-2i)/\sqrt5$, with a 2000-shot pilot and a 6000-shot main stage, −1 | `ibm_boston` | 8, 8, 8000 | −0.9075 | Within the model range | 0.262 |
| LCHS | $\langle u(T)\rvert Z\lvert u(T)\rangle$ for $du/dt=-(0.3I+0.25X)u$, $u(0)=(1,0)$, $T=0.7$, from 1024 sampled branch pairs, 0.6570 | `ibm_marrakesh` | 1, 1024, 1024 | 0.4844 | Inconclusive | 0.054 |
| Lanczos | Lowest eigenvalue of $Z+0.1X$ from $\lvert+\rangle$ with Krylov dimension 2, $-\sqrt{1.01}=-1.0050$ | `ibm_boston` | 3, 3, 6144 | −1.0039 | Within the model range | 0.112 |
| QCELS (quantum complex exponential least-squares) | Lowest eigenvalue of $\mathrm{diag}(0.2,0.7)$ from its eigenvector, with powers 0 to 2 of $e^{-2iH}$, 0.2 | `ibm_marrakesh` | 6, 6, 12000 | 0.2050 | Within the model range | 0.223 |
| QFD | Lowest eigenvalue of $Z$ in the basis $\lvert+\rangle$, $e^{-1.2iZ}\lvert+\rangle$, −1 | `ibm_fez` | 4, 4, 8000 | −1.6839 | Outside the model range | 0.148 |
| QHD (quantum Hamiltonian descent) | Minimizer of $(x-0.2)^2$ on a four-point periodic grid of $[-1,1)$, binary encoding, two steps to $T=3$, 0 | `ibm_boston` | 1, 1, 2000 | 0, with probability 0.513 | Within the model range | 0.037 |
| QLS (quantum linear system solver) | $\langle x\rvert Z\lvert x\rangle/\langle x\vert x\rangle$ for $Ax=b$, $A=[[1.1,0.1],[0.1,0.9]]$, $b=(1,0.25)$, polynomial degree 5, 0.9231 | `ibm_kingston` | 1, 1, 4000 | 0.8569 | Within the model range | 0.046 |
| QSCI (quantum-selected configuration interaction) | Lowest energy of an eight-site Hubbard chain with two electrons of each spin, 16 qubits, from two excitation groups and one two-window preparation with caps up to 32, −5.6344 for the whole sector | `ibm_boston` | 3, 3, 6000 | −5.3003 with measured candidates, −5.3227 with spin strings on the same counts | No model range | 0.111 |
| RFE (randomized Fourier estimation) | Eigenvalue 0.2 of $\mathrm{diag}(0.2,-0.1)$ from its eigenvector on a four-point Fourier grid, 0.2 | `ibm_marrakesh` | 6, 6, 2048 | 0.2 | Within the model range | 0.179 |
| RWPE (random-walk phase estimation) | Eigenvalue 0.2 of $\mathrm{diag}(0.2,0.7)$ from its eigenvector with eight adaptive one-shot steps, 0.2 | `ibm_boston` | 8, 8, 8 | 0.0214 | Inconclusive | 0.227 |
| SPE (statistical phase estimation) | Lowest energy in the support of $(0.8,0.6)$ under $\mathrm{diag}(0.2,0.7)$ with Fourier degree 2, 0.2 | `ibm_fez` | 4, 4, 2048 | 0.1743 | Inconclusive | 0.122 |

The thirteen runs used 1.699 resource units together, as IBM reported them for the finished jobs.

QFD's result, −1.6839, lies below the exact −1 and outside the model range $[-1.2035,-0.6103]$. The Result reports `pencil.sampled_failure="ritz_outside_operator_enclosure"` and an enclosure violation of 0.6839. The lowest generalized eigenvalue of the overlap and Hamiltonian matrices saved with the Result, at the overlap cutoff $10^{-12}$ with rank 2 kept, reproduces −1.6839 exactly, so the analysis computed what the returned counts imply. The counts of one setting, the real part of the off-diagonal entry, lie farther from their ideal distribution than the model allows, with total variation distance 0.302 against an allowance of 0.235. A pencil of sampled matrices gives no variational bound, so its lowest eigenvalue can fall below the exact one, as here.

For LCHS, RWPE and SPE, the model gives no range for the result, so their comparison with the exact answer is inconclusive. Their runs completed, saved and reopened like the others. The LCHS estimate 0.4844 lies within the Method's own covering radius, 0.181 at failure probability 0.05, of the exact 0.6570. The RWPE update replayed from the eight returned bits gives the Result's mean and width exactly, and its nominal 95% Gaussian-model interval $[-0.222,0.265]$ contains 0.2, which is not a coverage guarantee.

A run shows that the submission, retrieval, decoding, saving and reopening of that workload worked on that device on that date. The problems use at most four logical qubits, apart from the 16 of QSCI, and test the workflow, so the results do not establish the accuracy of hardware results for other problems, devices, options, primitives or workloads, or how jobs behave in a queue over time.

Each QSCI rule selects 32 of the sector's 784 determinants from the same device counts. These runs used the nested solver, so each reported energy is the lowest eigenvalue of $H$ restricted to the span of those determinants. The variational principle places each energy at or above the sector ground energy in exact arithmetic. The device model gives no range for these energies. Independent diagonalization in each selected space reproduced the corresponding result within $4.5\times10^{-15}$ Ha.

The [IBM hardware workflow notebook](https://github.com/pnnl/NWQLib/blob/main/examples/ibm_hardware_run.ipynb) reanalyzes these counts and shows how to run the same workflow with your account. [QSCI on IBM hardware](algorithms/qsci_guide.md#a-run-on-ibm-hardware) compares the device counts with noise-free counts for the same preparations.

The notebook also estimates the energy of one particle hopping between two sites. It chooses a trial-state angle locally and sends that state and its Hamiltonian to the Estimator once. On 2026-12-01, `ibm_fez` returned −0.9600 in hopping-energy units, compared with −1.1180 for the ideal state and −0.5000 for the best state localized on one site. IBM reported a standard error of 0.0279 at target precision 0.05 and billed 0.03361 resource units for this additional job. The reported standard error gives no bound on systematic device error.

## Retries and cancellation

Every job carries the tag `nwqlib:<submission UUID>`. If its job ID never reaches the run folder, because the process stopped or the launch raised after the request was sent, the submission stays uncertain and its work stays counted. The next refresh then searches for the job. It asks the service for at most two jobs of IBM's `executor` program with that tag on the configured device and instance. The search includes IBM's mock devices, whose jobs the service's job list leaves out unless asked. Counts and estimates both run as `executor` jobs, and decoding checks which kind each returned PUB holds.

The outcome of the search depends on the matches:

- One match whose instance, program, device and tag agree with the submission becomes the saved reference to the job.
- No match leaves the submission unresolved, and two matches raise, because neither case identifies the original job and neither permits a new submission.

With no match there is no job to wait on, so `run.wait()` without a timeout raises `RunFailed` with `stage="recovery"` and `status="uncertain"` after that search. The error names the attempt and the run folder. The job may still appear, because the request may have reached IBM before the error, and a new job may take time to appear in IBM's list of jobs. A later `run.resume()`, or `run.wait(timeout=...)`, which keeps searching until its timeout, collects the job's results once IBM lists it. Neither sends the job again. If the job never appears, its attempts stay uncertain and counted, and a new Run measures the `Plan` again.

A run cancellation stops new work and requests cancellation of each pending job, and later provider status confirms the outcome. Cancellation does not return the jobs or shots already counted. A cancellation request that fails is sent again by a later `run.cancel()` or `run.resume()` until the job is recorded as ended, and it does not stop the read of that job, so the result of a job that had already finished is saved. A cancellation request interrupted while being sent is not repeated ([Cancel, close and handle failures](prepared_execution.md#cancel-close-and-handle-failures)).

The SDK retries certain 5xx POST responses under IBM's documented safe-retry rules, with at most five retries per HTTP request and at most three connection retries. NWQLib itself never resends a job request.

The transport of qiskit-ibm-runtime 0.52.0 was checked through a local HTTP server with the real SDK client, primitive, job and decoder. A lost POST acknowledgement was not resubmitted, the tag lookup recovered the original job, and a read answered first with 503 was retried. These tests establish the behavior of the client, not server billing or hardware accuracy.

Internal SDK buffers, the read timeout, compilation memory and total network traffic are not bounded by the backend's metadata limit. No NWQLib limit bounds the memory that the SDK uses on your computer to build each job and to process its result.
