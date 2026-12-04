# IBM Runtime

<a id="ibm-runtime-execution"></a>`IBMRuntimeBackend` runs NWQLib's circuits on an IBM Quantum device through Qiskit IBM Runtime. Install the `ibm` extra, construct a connection for your device and instance, and run with the steps in [Run on any backend](backends.md#run-on-any-backend). The example below is a template and is not run here, because it needs an IBM account:

```python
from nwqlib.backends import IBMRuntimeBackend

backend = IBMRuntimeBackend(device="YOUR-IBM-DEVICE",
                            instance="crn:v1:bluemix:public:quantum-computing:REGION:a/ACCOUNT-ID:INSTANCE-ID::")
```

The configuration cannot change after construction. Offline SDK and transport checks cover no live account, queue or QPU.

The backend returns sampled counts through the client-side SamplerV2 of qiskit-ibm-runtime. When the [Method](glossary.md#method) requests a provider expectation estimate, as `ExpectationMethod(estimate_precision=...)` does, the backend returns it through the client-side EstimatorV2. These primitives build each job on your computer and send it to IBM's `executor` program. When the [Run](glossary.md#run) reads the job, they turn the returned result into counts or estimates on your computer. The `ibm` extra requires qiskit-ibm-runtime 0.52.0 or later, the first release whose top-level `SamplerV2` and `EstimatorV2` are these primitives ([Dependency issues](dependency_issues.md#qiskit-ibm-runtime)).

Before contacting the service, the backend rejects two kinds of request:

- exact readouts, which a simulator computes from the state with `shots=None`, without shot sampling and subject to numerical rounding
- [trajectory readout](backends.md#trajectory-readout), which reads several points of one simulated evolution

NWQLib's error budget, the error bounds and checks that it reports as [error evidence](glossary.md#error-evidence), covers only NWQLib's own computation. It excludes what the IBM SDK and service do to a job, such as error mitigation, twirling, the processing of observables and shots and the uncertainties they report, and it excludes hardware error. NWQLib keeps the returned counts and estimates without correcting them, and [Client-side primitives](dependency_issues.md#client-side-primitives) lists the SDK behavior that changes them.

## Credentials {#credentials}

The constructor reads no credentials and does not contact the service. Preparing or refreshing a run loads the SDK and its credentials. With `account_name`, the backend uses that saved SDK account. Otherwise it reads the environment variable named by `token_env`, by default `NWQLIB_IBM_RUNTIME_TOKEN`. Secrets are not saved in the run's records.

To use a saved account, save it once with the SDK, for example `QiskitRuntimeService.save_account(token=..., instance=..., name="my-account")` from `qiskit_ibm_runtime`, and pass its name:

```python
from nwqlib.backends import IBMRuntimeBackend

backend = IBMRuntimeBackend(device="YOUR-IBM-DEVICE",
                            instance="crn:v1:bluemix:public:quantum-computing:REGION:a/ACCOUNT-ID:INSTANCE-ID::",
                            account_name="my-account")
```

Pass the full CRN of the instance, copied from the Instances page of IBM Quantum Platform, as `instance`, both here and in `save_account`. The instance passed here must be the one whose jobs the Run will read, because retrieval and job recovery compare it with the CRN that IBM records for each job. The SDK also accepts an instance's name and looks up its CRN, but a Run configured with a name cannot match its own jobs when it reads them.

`save_account` writes the key in plain text to `~/.qiskit/qiskit-ibm.json` and refuses a name that is already saved unless `overwrite=True` is passed, which replaces that saved account. The [IBM hardware workflow notebook](https://github.com/pnnl/NWQLib/blob/develop/examples/ibm_hardware_run.ipynb) shows how to save, list and replace a personal account without printing its key, and how to run, limit and reopen a run with it.

## Submit and wait {#ibm-runtime-prepared-execution}

Pass the connection to `nwqlib.prepare(plan, backend=backend, directory=...)`, call `nwqlib.submit(prepared)` and continue through the returned run. [Save and reopen pending work](run_archives.md#save-and-reopen-pending-work) shows how to save that run and reopen it later. Job mode is the default. `mode="batch"` or `mode="session"` attaches every job to the existing Batch or Session whose ID you pass as `container_id`.

Preparation transpiles to the device's instruction set and keeps the logical-to-physical layout, the effective primitive options, the SDK versions and the [native two-qubit depth](#native-two-qubit-depth) of the compiled circuit. The effective options are the requested `options_json` with the defaults that preparation writes in:

- resilience level 0 for an estimate
- an explicit `false` for each unset dynamical-decoupling or twirling option of counts

Every job of the preparation is built with these effective options. The client-side primitives apply the twirling, dynamical-decoupling and mitigation options on your computer while they build the job. The metadata of an Estimator job, which each estimate saves, reports the options that the Estimator applied. The default `optimization_level` is 1, and the [rules shared by all backends](backends.md#optimization-level) apply.

### Options that are refused

The preparation of each experiment refuses these options before that experiment is submitted:

- `environment.private=true`. IBM returns the result of a private job only once, so a Run could not read it again after a failed or interrupted retrieval. Leave the option false.
- Gate or measurement twirling of counts, unless `options_json` sets `twirling.num_randomizations` and `twirling.shots_per_randomization` to integers whose product is the shots of each experiment, such as 16 and 64 for 1024 shots. Otherwise the Sampler chooses the split itself and can return another number of shots ([Client-side primitives](dependency_issues.md#client-side-primitives)). This rule has two further effects:
    - One `options_json` holds the split for every experiment of a Run, so a Run whose experiments request different shots cannot twirl its counts.
    - With `PencilSampling` of `FixedGCIM`, ADAPT-GCiM or QFD (quantum filter diagonalization), the results of the pilot stage decide the shots of the main stage, so the refusal can come after the jobs of the pilot stage have run.

The SDK can also refuse a request while it builds the job, which happens after the Run has recorded the submission. No request reaches IBM, so no job runs and nothing is charged. NWQLib cannot tell such a refusal from a failure after the request was sent, so the submission stays [uncertain](glossary.md#uncertain), its work stays counted and it is not submitted again. The SDK's error message describes the refusal. Change the options or the observable and start a new Run of the [Plan](glossary.md#plan) ([Interrupted attempts](run_archives.md#interrupted-attempts)).

For example, with qiskit-ibm-runtime 0.52.0, the Estimator refuses in this way zero-noise extrapolation with `resilience.zne.extrapolator` set to `"double_exponential"` and the default three noise factors, and probabilistic error cancellation with `resilience.layer_noise_model` unset.

### Saved circuits and retrieval

The run folder keeps each circuit as QPY (Qiskit's binary circuit format) before submission, so a prepared but unsubmitted circuit survives an interruption. Before the Run keeps those bytes, it makes two comparisons:

- their number with what is left of `max_data_bytes`
- twice their number, for the two copies held in memory while they are written, with the Method's `max_bytes` or the physical memory of the computer

The second comparison is a coarse estimate and not a bound on process memory, and Qiskit has already serialized the circuit by the time this comparison runs.

Either refusal leaves the preparation counted without a record. After a data limit, `run.extend_limits(max_data_bytes=...)` and `run.resume(rebuild_preparations=True)` finish the same Run without repeating a job ([rebuild an interrupted preparation](run_archives.md#rebuild-an-interrupted-preparation)). Later retrieval uses the original job and does not serialize the circuit again, and resuming a known job uses its original job ID without recompiling or submitting another job.

The saved QPY circuits are not content-hashed or authenticated, and editing them does not trigger a check of the archive's mathematical assumptions. They have ordinary local IDs and keep their saved bytes. Jobs already submitted and their returned results still describe their original executions.

A failed retrieval records the original job state and raises the original exception with its traceback, and a later explicit refresh can retrieve the same job. Errors in decoding a result are raised and are not treated as a pending job.

A PUB (primitive unified bloc) is the unit of input of an IBM primitive, a circuit with its parameter values and its shot count or precision. When NWQLib fails to decode one PUB of a job, the PUBs decoded before that one stay saved. The SDK, however, turns the whole returned result into counts or estimates in one step when the job is read, so an error in that step leaves no PUB of the job decoded, and each later read repeats that step.

## Circuits that differ only in angles {#ibm-templates}

When all [settings](glossary.md#setting) of a Plan are fixed before running, its Run prepares one circuit for each experiment. For an experiment whose `MeasurementBatch` has range axes (`RangeAxis`), the Run prepares one circuit for each combination of axis values, such as each row of `LCHS(estimator="sampled_pairs")`. Preparation compiles one template circuit with the rotation angles as parameters for each group with the same gates, when these circuits meet all of these conditions, as those rows do:

- they return counts
- they differ only in rotation angles
- they share one readout, shots included

One job then sends all unsubmitted circuits, each group as one Sampler PUB with one row of parameter values per circuit. Every circuit keeps its own [preparation record](glossary.md#preparation-record), with its values in [`PreparedArtifact.template`][nwqlib.execution.PreparedArtifact], its own attempt and its requested shots, which count against the Run's limits. A reopened Run binds the angles of a later circuit to the saved template without compiling again. A Method declares these groups with `Method.row_templates` ([Extending NWQLib](api/extending.md)).

`IBMRuntimeBackend(use_fractional_gates=True)` opens the device with IBM's fractional gates, $\mathrm{RX}(\theta)$ at any angle and $\mathrm{RZZ}(\theta)$ with $0\le\theta\le\pi/2$, and compiles for that device. Preparation refuses a device without these gates. It also refuses the options that IBM documents as unsupported with them:

- gate twirling
- probabilistic error cancellation
- noise amplification by probabilistic error amplification (PEA), including Estimator resilience level 2

The compiler cannot fold an RZZ angle that is a parameter of such a compiled circuit into that range, so preparation folds each circuit's angles without compiling again, keeping the unitary and its global phase. The circuits that need the same correction gates then share one folded template and one PUB, so the number of PUBs depends on the angles. The [`IBMRuntimeBackend`][nwqlib.backends.ibm_runtime.IBMRuntimeBackend] reference gives the folding rule. The compiled circuits with parameters and the folding were checked offline with the SDK.

With qiskit-ibm-runtime 0.52.0 and samplomatic 0.21.0, the Sampler refuses measurement twirling of these folded circuits while it builds the job, with an error about the shape of `parameter_values`. The submission then stays uncertain ([Submit and wait](#ibm-runtime-prepared-execution)).

For QSCI, IBM Runtime groups circuits awaiting submission by their requested shots and sends each group as a Sampler job. With `QSCI.from_preparations(...)`, `shots` applies to each supplied circuit, so a new Run submits them together in one job. A [Hamiltonian-guided QSCI Plan](algorithms/qsci.md#guided-ground-state) with 400,000 total shots has 640 circuits at 312 shots and 640 at 313. In a new Run these form two Sampler jobs. Set `ExecutionLimits.max_total_circuits` to at least 1,280 for this Plan. Each setting's counts identify its own job and position in the returned data.

## Counts

SamplerV2 returns joint classified counts. Each PUB keeps its original item position, also when one prepared circuit appears more than once. Named classical registers are joined shot by shot before the logical bit order is restored.

Each physical circuit execution produces its own set of shots, which by itself establishes neither independence nor stationarity. With twirling, the Sampler combines the shots of all its randomizations into one set of counts. Shots of one randomization can share noise, so counts whose number equals the requested shots still do not establish independent, identically distributed shots. The intervals that NWQLib computes from them remain conditional on the declared sampling model. Fixed simulator seeds can repeat known data and do not establish independent observations.

Before the registers of one Sampler PUB are joined, `sampler_decode_bytes` in `nwqlib.backends.ibm_runtime` estimates the arrays of joining and decoding them at $S\cdot(9\cdot Q+w+32)$ bytes for $S$ shots, $w$ classical bits and $Q$ packed bytes per shot over all registers. The estimate is checked against the run's `ExecutionLimits.max_data_bytes` ([Engineering constants](ENGINEERING_CONSTANTS.md)). This check applies `max_data_bytes` to one PUB at a time, separately from the run's cumulative total of saved data, and does not bound Python object memory, Runtime transport or whole-process memory.

The representation of the counts depends on the number of classical bits:

- Up to 64 classical bits, the backend returns one uint64 index and one int64 count per distinct outcome.
- Above 64 classical bits, it returns bit-string count keys, and their Python strings and dictionaries are not part of the estimate.

The shared decoder checks either representation against the cardinality of the prepared readout and builds the public count records.

## Native two-qubit depth {#native-two-qubit-depth}

The native two-qubit depth of a circuit is its two-qubit gate depth after compilation to the device's instruction set, including the routing that the compilation adds. It is the largest number of two-qubit gates on any chain of operations that depend on one another. Preparation records it for each compiled circuit in [`PreparedArtifact.native_depth`][nwqlib.execution.PreparedArtifact].

`FixedGCIM`, ADAPT and QFD read it when you pass `max_2q_depth=D`. Each circuit is then checked just before its submission, after its preparation. A circuit whose depth exceeds D, or whose depth is not qualified in the sense below, is not submitted. What happens then depends on the method:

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

The runs used release-candidate builds of NWQLib 1.0.5, which write the archive formats of this release, with qiskit-ibm-runtime 0.52.0 and Qiskit 2.6.2, in job mode. ExpectationMethod used the client-side Estimator at precision 0.1 and resilience level 0, and the other Methods used the client-side Sampler with dynamical decoupling and twirling off.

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

Each QSCI rule selects 32 of the sector's 784 determinants from the same device counts. Its reported energy is the lowest eigenvalue of $H$ restricted to the span of those determinants. The variational principle places each energy at or above the sector ground energy in exact arithmetic. The device model gives no range for these energies. Independent diagonalization in each selected space reproduced the corresponding result within $4.5\times10^{-15}$ Ha.

The [IBM hardware workflow notebook](https://github.com/pnnl/NWQLib/blob/develop/examples/ibm_hardware_run.ipynb) reanalyzes these counts and shows how to run the same workflow with your account. [QSCI on IBM hardware](algorithms/qsci.md#a-run-on-ibm-hardware) compares the device counts with noise-free counts for the same preparations.

The notebook also estimates the energy of one particle hopping between two sites. It chooses a trial-state angle locally and sends that state and its Hamiltonian to the Estimator once. On 2026-12-01, `ibm_fez` returned −0.9600 in hopping-energy units, compared with −1.1180 for the ideal state and −0.5000 for the best state localized on one site. IBM reported a standard error of 0.0279 at target precision 0.05 and billed 0.03361 resource units for this additional job. The reported standard error gives no bound on systematic device error.

## Retries and cancellation

Every job carries the tag `nwqlib:<submission UUID>`. If its job ID never reaches the run folder, because the process stopped or the launch raised after the request was sent, the submission stays uncertain and its work stays counted. The next refresh then searches for the job. It asks the service for at most two jobs of IBM's `executor` program with that tag on the configured device and instance. Counts and estimates both run as `executor` jobs, and decoding checks which kind each returned PUB holds.

The outcome of the search depends on the matches:

- One match whose instance, program, device and tag agree with the submission becomes the saved reference to the job.
- No match leaves the submission unresolved, and two matches raise, because neither case identifies the original job and neither permits a new submission.

A run cancellation stops new work and requests cancellation of each pending job, and later provider status confirms the outcome. Cancellation does not return the jobs or shots already counted. A cancellation request that fails is sent again by a later `run.cancel()` or `run.resume()` until the job is recorded as ended, and it does not stop the read of that job, so a result that had already finished is collected. A cancellation request interrupted while being sent is not repeated ([Cancel, close and handle failures](prepared_execution.md#cancel-close-and-handle-failures)).

The SDK retries certain 5xx POST responses under IBM's documented safe-retry rules, with at most five retries per HTTP request and at most three connection retries. NWQLib itself never resends a job request.

The transport of qiskit-ibm-runtime 0.52.0 was checked through a local HTTP server with the real SDK client, primitive, job and decoder. A lost POST acknowledgement was not resubmitted, the tag lookup recovered the original job, and a read answered first with 503 was retried. These tests establish the behavior of the client, not server billing or hardware accuracy.

Internal SDK buffers, the read timeout, compilation memory and total network traffic are not bounded by the backend's metadata limit. No NWQLib limit bounds the memory that the SDK uses on your computer to build each job and to process its result.
