# IonQ

<a id="ionq-execution"></a>`IonQBackend` returns raw sampled counts from IonQ Quantum Cloud. Install `nwqlib[ionq]` to submit circuits. The [Forte 1 simulator notebook](https://github.com/pnnl/NWQLib/blob/main/examples/ionq_emulator_run.ipynb) starts with a recorded two-qubit measurement and shows how to repeat it for free with a direct IonQ account. For the simulator configuration, see [Simulate with a noise model](#simulate-with-a-noise-model).

For a physical QPU, choose a `qpu.*` device explicitly. Running a job there uses your account's QPU allocation. Construct the connection below, then follow [Run on any backend](backends.md#run-on-any-backend).

```python
from nwqlib.backends.ionq import IonQBackend

backend = IonQBackend(
    device="qpu.forte-1",
    max_input_bytes=1_000_000,
    max_response_bytes=1_000_000,
)
```

The configuration cannot change after construction. Constructing it neither imports the provider SDK nor contacts IonQ.

The byte values in the example are limits, not provider cost estimates. Choose `ExecutionLimits` for the intended workload.

Before any conversion or request, the backend rejects:

- outputs other than counts
- the ideal simulator, `device="simulator"` without a noise model or with `noise_model="ideal"`, which ignores the requested shots
- a noise model with a `qpu.*` device
- shot counts outside 1 to 1,000,000

Lanczos with `SensitivitySampling` and FixedGCIM, QFD and the final stages of ADAPT-GCiM with `PencilSampling` measure each setting of a pilot and a main stage as one circuit. The IonQ range is 1 to 1,000,000 shots per circuit. Before the first pilot circuit, the Run refuses a Plan whose main stage needs more shots than its settings can hold, since no allocation could fit them. ADAPT-GCiM checks the selected basis when growth ends. With no groups, growth can stop at the reference without any final measurements. The pilot results decide the shots of each main setting, which are checked against this range before any main circuit is prepared.

## Simulate with a noise model

IonQ's hosted simulator can apply the noise model of an IonQ system, such as Forte 1. Select it with `device="simulator"` and `noise_model`:

```python
backend = IonQBackend(
    device="simulator",
    noise_model="forte-1",
    max_input_bytes=1_000_000,
    max_response_bytes=1_000_000,
)
```

With a noise model, the simulator runs one noisy simulation for each requested shot, so its histogram holds one count for each shot ([IonQ: simulation with noise models](https://docs.ionq.com/features/simulation-with-noise-models)). The run reads that raw histogram as it reads the histogram of a QPU job. IonQ lists the models `forte-1`, `forte-enterprise-1`, `aria-1` and `aria-2`, and states that noise-model simulation is free for users with direct IonQ access. IonQ describes each model as an approximation of system performance without a guarantee of accuracy, so the simulated counts are not a prediction of a QPU run.

A job submitted with this configuration sends `"backend": "simulator"` and `"noise": {"model": "forte-1"}`. IonQ chooses the seed. NWQLib records the target `simulator:forte-1` for every prepared circuit and rejects counts if IonQ reports a different model.

A new Run normally submits each setting as its own job. To group settings into one job, use [`submit_detached`](#batches). The child circuits can share the parent job's seed, so separate child IDs alone do not establish statistical independence.

## Credentials

Set `NWQLIB_IONQ_API_KEY` only when you execute or retrieve a job. Preparing circuits and reading saved data need no key. A submission without it fails before the run records a job or counts its shots, so the run has nothing to recover and can submit after the variable is set. Credentials are not saved in the configuration, the preparation record or the run folder.

## Circuits and gates

Qiskit's public transpiler translates each circuit to Rx, Ry, Rz and CX at `optimization_level`, 0 by default, under the [rules shared by all backends](backends.md#optimization-level). The public `qiskit_ionq.helpers.qiskit_circ_to_ionq_circ` converter then writes IonQ's QIS gate list, with rotations in radians.

This conversion to IonQ's flat gate list requires final measurements and keeps the classical bit that each measured qubit writes. Unmeasured classical bits stay zero. The conversion does not offer OpenQASM 3, mid-circuit measurement, reset or control flow.

## Submit and wait

`nwqlib.prepare(plan, backend=backend, directory=...)` followed by `nwqlib.submit(prepared)` returns an open run. The job can stay pending. `run.resume()` and `run.wait()` retrieve the original jobs and advance the method.

To continue later, close the run, then reopen its folder with `nwqlib.load_run(directory, backend=backend)`. The run saves each circuit as QPY (Qiskit's binary circuit format) before the original submission. An exception during retrieval keeps the job for a later explicit refresh.

## Batches

The lower-level function `submit_detached` of `nwqlib.execution` takes a tuple of prepared circuits (`PreparedHandle` objects) of a run saved to a folder. Each circuit comes from `prepare_experiment(plan.resolve(name), run=run)` on a `Run(plan, backend=backend, directory=...)` of `nwqlib.execution`, where `name` names a setting of the `Plan`. `submit_detached` submits the circuits of the tuple as one job when their requested shots are equal. The call is `submit_detached((handle,), run=run)`.

In a `Plan` whose settings are fixed in advance, `run.resume()` and `run.wait()` then read that job, also on the Run reopened with `nwqlib.load_run`, and take each of its circuits as the measurement of its setting. They submit only the settings that have no measurement. If you submitted the same setting twice, choose one measurement with `run.collect(chunk, primary=True)` before continuing. Both measurements stay readable. [Settings submitted directly](run_archives.md#settings-submitted-directly) describes later repeats too.

A batch holds at most 5,000 circuits and 150,000 gates in total, the multi-circuit limits of the [create-job reference](https://docs.ionq.com/api-reference/v0.4/jobs/create-job). NWQLib counts one gate per entry of a circuit's IonQ gate list and applies the same 150,000-gate total to a single-circuit job, for which the reference gives no gate limit.

One batch remains one submitted job, with its own set of shots per child. The run handles the child jobs of a batch as follows:

- Each circuit receives a name made of its submission ID and its item index. Each returned child job must have that name and the correct parent job. Its position in the returned list does not decide which measurement it is.
- Duplicate names, duplicate child IDs and a child job that no longer matches its circuit are rejected before any result is downloaded.
- The run folder saves the child job IDs before their individual observations, and keeps the raw result ID of each child before downloading it.
- Children are read once the parent job is no longer pending. Completed children can then be used while others are still pending.
- If a later status, download or decode fails, the run first saves the child and result IDs and the completed observations it has, then raises the original exception with its cause. Those completed observations stay available from their original attempts.
- Later refreshes skip results already saved and refuse to replace a known result ID.

## Read the counts

The counts output requires a [raw histogram result](https://docs.ionq.com/api-reference/v0.4/schemas/results-formats). The decoder accepts two histogram formats:

- The decimal-state histogram v1. A v1 decimal key is read as an integer whose bit q is qubit q, the convention of qiskit-ionq's own decoder.
- The joint `output_all` histogram v2. A v2 key is a string of 0s and 1s whose first character is qubit 0, so on two qubits the key `10` has qubit 0 in state 1 and qubit 1 in state 0. The decoder reverses the key to obtain the integer of the v1 key.

Count keys put classical bit 0 rightmost. Classical bit b takes the value of the qubit that the converter's measurement map assigns to b. The decoder preserves the integer count of each outcome and applies the original measurement map.

The decoder checks the shots it read against both the histogram sum and the accepted shot count. Separate register marginals cannot establish a joint histogram and are rejected.

Probability results are never rounded, resampled, sharpened, or reported as binomial counts or an exact readout (a value that a simulator computes from the state without shot sampling, subject to numerical rounding). Counts from a new physical measurement do not establish independent identically distributed samples, stationarity or an error bound. The method's own statistical assumptions still apply.

Before a histogram with $m$ entries and $c$ classical bits is decoded, $m(c+64)$ bytes are checked against the run's data limit. Up to 64 native qubits and 64 classical bits, the NumPy arrays take about 57 bytes per entry. Wider inputs build bit-string count keys of $c+16$ bytes per entry written as JSON. The estimate of $m(c+64)$ bytes is coarse and covers the larger of these two decodes. Public count records count against the run's limit on saved data. This check does not bound Python object memory, transport buffers or the total memory of a batch.

Every job, single-circuit or batch, is sent with debiasing disabled. Unexpected nested child jobs, debiasing reported as enabled, and debiasing variants are rejected before the results are saved. The [job schema](https://docs.ionq.com/api-reference/v0.4/jobs/get-job) gives variant IDs, shots and a nullable `qubit_map`, but does not define that map's direction or the coordinate convention of each variant result. Supporting variants would require keeping their separate sets of shots and establishing those conventions. Variants cannot be pooled by assumption. These are limits of NWQLib's support, not a claim that IonQ lacks those service features.

## Retries and cancellation

One submission makes one documented [v0.4 create-job request](https://docs.ionq.com/api-reference/v0.4/jobs/create-job), not the SDK's retrying job-creation method. A lost acknowledgement leaves the submission [uncertain](glossary.md#uncertain), with its shots and jobs still counted. No replacement job is submitted.

The public API has no qualified idempotency key (a request label that lets the service recognize a repeated request) or exact lookup by metadata or name. Therefore an unknown job ID cannot be recovered automatically, and an empty or partial job listing is never taken as proof of rejection. Without an acknowledged job ID, `run.wait()` raises `RunFailed` with an uncertain recovery status.

Cancellation requests cancellation of the known job. Only later status establishes the outcome. A cancellation request that fails is sent again by a later call until the job is recorded as ended. A failed request does not stop the read of that job ([Cancel, close and handle failures](prepared_execution.md#cancel-close-and-handle-failures)).

## Byte limits and timeouts

The backend has two byte limits:

- `max_input_bytes` limits serialized requests and the optional QPY output.
- `max_response_bytes` limits the HTTP body bytes that the backend reads from one response. The backend never holds more than one byte beyond it, and that extra byte is what reveals an oversized body, which is then rejected.

For $s$ shots on $q$ qubits, a compact histogram can contain up to $\min(s,2^q)$ entries. A size allowance for the histogram alone is `44 + min(s, 2**q) * (q + len(str(s)) + 4)` bytes. The v2 envelope accounts for 44 bytes, and each entry has a quoted bit string, a colon, an integer count and a separator. Repeated outcomes can make the histogram much smaller. Other fields and whitespace can increase the response size. NWQLib enforces the limit as it reads the actual response, so a job may have completed before the limit stops retrieval.

`max_input_bytes` and `max_response_bytes` do not bound network buffering inside requests and urllib3, JSON object memory, provider compilation, runtime, process memory or billing. The run's limits on saved data cover the represented results and saved output and do not bound provider CPU time, network latency or money spent. The request timeout is a connect and read timeout, not a total wall-clock deadline.

Each refresh reads the known parent job once and, when the parent is no longer pending, each outstanding child's status once. A refresh downloads a completed child's raw result once, skipping child measurements already saved. A failed download or decode may need a later explicit download of the same missing item. Children decoded before the failure are kept and not downloaded again. An interruption before the results are saved remains distinct from that handled error. No retrieval failure causes another submission.

## What has been checked

On December 2, 2026, all 13 built-in Methods ran through IonQ's direct v0.4 API with `backend="simulator"` and `noise.model="forte-1"`. The 53 jobs returned 52,700 shots. Each histogram was decoded independently using the recorded measurement map and compared with NWQLib's integer counts. Each saved Run and standalone Result was reopened in a fresh process with provider requests disabled. The runs used NWQLib 1.0.5, Qiskit 2.6.2 and qiskit-ionq 1.1.1.

| Method | Measured quantity | Jobs | Returned shots | Forte 1 noise model | Problem reference |
| --- | --- | ---: | ---: | ---: | ---: |
| ExpectationMethod | Expectation of $0.25 Z_1 + 0.75 Z_0$ | 1 | 64 | −0.5 | −0.5 |
| ADAPT | Lowest energy of $Z$ | 4 | 8,000 | −0.9461 | −1 |
| FixedGCIM | Lowest energy of $Z$ in a two-state basis | 8 | 8,000 | −0.9317 | −1 |
| Lanczos | Lowest energy of $Z+0.1X$ | 3 | 6,144 | −1.0074 | −1.0050 |
| QFD | Lowest energy of $Z$ in a two-state basis | 4 | 8,000 | −0.9300 | −1 |
| QSCI | Ground-state energy of the two-site Hubbard model (Ha) | 3 | 384 | −1.2361 | −1.2361 |
| QCELS | Eigenvalue from a fit to the measured phases | 6 | 12,000 | 0.2075 | 0.2 |
| SPE | Lowest energy present in the initial state | 4 | 2,048 | 0.1498 | 0.2 |
| RFE | Eigenvalue on a four-point Fourier grid | 6 | 2,048 | 0.2000 | 0.2 |
| RWPE | Eigenvalue from eight adaptive one-shot steps | 8 | 8 | 0.3756 | 0.2 |
| QHD | Most probable coordinate on a four-point grid | 1 | 2,000 | 0 | 0 |
| QLS | Normalized $Z$ expectation of the solution | 1 | 4,000 | 0.8868 | 0.9231 |
| LCHS | Final $Z$ quadratic form | 4 | 4 | 0.9186 | 0.6570 |

The reference column gives the target of each small problem. RWPE used one shot at each update, and LCHS sampled four branch pairs with one shot each. These two runs exercised adaptive execution and branch-pair sampling with little information for their numerical estimates.

For QSCI, the input circuit, excitation group and orbital window each returned 128 shots. Respectively, 127, 126 and 123 had one electron of each spin. The measured and spin-string selection rules used the same counts and selected the same two determinants. Direct diagonalization of their two-dimensional Hubbard Hamiltonian gave $-1.2360679775$ Ha. In a separate 48-shot run, all three preparations went into one IonQ job. Reopening the Run retrieved the three child histograms and matched each to its original circuit.

The two-qubit example provides a direct check of the bit order. Applying $X$ to qubit 0 alone gave the v2 `output_all` key `10` and decimal outcome 1. Applying it to qubit 1 alone gave `01` and decimal outcome 2. Each circuit returned its indicated outcome in all 16 shots. These checks used the cloud simulator. The [IonQ simulator notebook](https://github.com/pnnl/NWQLib/blob/main/examples/ionq_emulator_run.ipynb) shows how the order affects the measured energy.
