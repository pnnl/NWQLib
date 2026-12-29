# Quantinuum Nexus

<a id="quantinuum-nexus-h2"></a>`NexusBackend` runs NWQLib's circuits on Quantinuum H2 hardware and emulators through Quantinuum Nexus. The Nexus-hosted `H2-1LE` emulator uses your Nexus compilation and simulation quotas. To run the example, install `nwqlib[nexus]`, log in locally with `qnx login`, and copy a project UUID from the Projects page. The group shown in your profile controls quota allocation. The project stores circuits, jobs and results. [Nexus quotas](https://docs.quantinuum.com/nexus/user_guide/concepts/quotas.html)

```python
from pathlib import Path
import nwqlib
from nwqlib.algorithms import ExpectationMethod
from nwqlib.backends.nexus import NexusBackend
from nwqlib.execution import ExecutionLimits
from nwqlib.operators import ingest_pauli

backend = NexusBackend(project="YOUR-EXISTING-PROJECT-UUID", device="H2-1LE",
                       max_cost_hqc=0, max_input_bytes=1_000_000)
observable = ingest_pauli([("ZI", 0.25), ("IZ", 0.75)], num_qubits=2)
problem = nwqlib.Expectation(state=[0, 1, 0, 0], observable=observable)
plan = nwqlib.plan(problem, method=ExpectationMethod(), shots=64, seed=105)
directory = Path("nexus-expectation-run")  # choose a new location for a new Run
limits = ExecutionLimits(max_total_circuits=1, max_total_shots=64)
prepared = nwqlib.prepare(plan, backend=backend, limits=limits, directory=directory)
with nwqlib.submit(prepared) as run:
    run.wait(timeout=300)
with nwqlib.load_run(directory, backend=backend) as run:
    print(run.result.value)
```

In the prepared state $|01\rangle$, the ideal expectations of `ZI` and `IZ` are +1 and −1. The weighted expectation is therefore −0.5. If waiting times out, reopen the same directory and call `run.wait()` to continue the existing job. The SDK manages authentication locally.

## Install {#costs-timeout-and-qualification}

Install the `nexus` extra with normal dependency resolution. The stable environment uses Python 3.14.10, qnexus 0.52.0 and pandas 2.3.3. The separate Nexus CI job checks this combination and the SDK's public conversion and result interfaces. qnexus declares `pandas>=2,<3`.

## Log in and choose a project

The [Quantinuum emulator notebook](https://github.com/pnnl/NWQLib/blob/main/examples/quantinuum_nexus_run.ipynb) shows how to save or switch your local login, create a project from Python, or select an existing one by name or UUID. Its default cells analyze recorded measurements offline.

Use an existing qnexus login, configuration and project. The backend never creates a project, logs in, changes environments, estimates cost by running a syntax checker, or retries a submission. `credential_name` names an account or key reference in Nexus and is not a token. The execution region is `us` or `sg`. The login or home region of the Nexus connection stays in the SDK configuration.

Before the first remote request of each operation, the backend checks that local authentication is present. Empty local authentication raises an error before any request. Presence does not prove that authentication is valid, so expiry and service errors still come from the SDK and propagate unchanged during the remote work you request.

qnexus 0.52 submits jobs using the active account. It can retrieve jobs previously started with qnexus 0.49 and a named credential. If a Run still needs to launch a compile or execute job using `credential_name`, reopen it with qnexus 0.49, which supports that submission option.

The backend keeps the SDK's singleton client and its in-memory cookies, including authentication that the SDK loaded from disk, and accepts the SDK-managed token environment. It does not reload the client, inspect token contents, or call the login and expiry checks that use the network.

## Upload and compilation {#durable-preparation-boundary}

Preparation first builds the circuit locally:

1. Each dense `UnitaryGate` is replaced by its [exact synthesis](backends.md#exact-synthesis-of-dense-matrices).
2. Public Qiskit `transpile` translates the circuit to `u` and `cx` at optimization level 0 with the original runtime seed. Qiskit carries the global phase when translating rotations to this basis.
3. The public Qiskit-to-pytket converter runs once, without simulation. The converter receives its documented `UGate` and `CXGate` representation, and the original named classical bits are kept.

Preparation then uploads the circuit and starts a Nexus compile job. Upload and compilation are preparation work, not quantum executions or measured shots. The run saves each step before and after its request and never repeats an upload or compilation after an interruption.

A step whose acknowledgement was lost is looked up by its name, `nwqlib:upload:<id>`, `nwqlib:compile:<id>` or `nwqlib:execute:<submission>`, in the original project, among at most two matches. No match leaves the step unresolved, and several matches raise an error. Neither case permits an automatic replacement upload, compilation or execution. If a search finds no matching upload or compilation, `run.wait()` without a timeout raises `RunFailed` with `stage="prepare"` and `status="uncertain"`. Use `run.resume()` to look again or `run.wait(timeout=...)` to keep checking for a limited time. The step-by-step rules are in [Backend adapter contract](development/backend_adapters.md#backend-adapter-contract).

`run.cancel()` marks a preparation that has not reached compilation as cancelled without a provider call. It sends a running compile job one request before that job is read. If the request fails, the read still happens. A compile job that has ended keeps its record, or its saved state and provider text, and the error is then raised. A compile job still running receives the request again from a later `run.cancel()` or `run.resume()`. A request interrupted while being sent is not repeated ([Cancel, close and handle failures](prepared_execution.md#cancel-close-and-handle-failures)).

`optimization_level` is the level of the Nexus compile job, 1 by default, and the [rules shared by all backends](backends.md#optimization-level) apply. Each target identifies a stable project, device and region, and the compiler record keeps the compile-job ID, so that independently compiled programs can form one compatible execute request.

A compiled program is opaque. Its native operation count, list of native gates and logical-to-physical qubit mapping remain unavailable. A hard limit that needs this information rejects the run before execution. Restoring results needs only the saved reference to the compiled program and the original bit map, not a local circuit or a reconstruction of the uploaded program. The backend does not download a compiled circuit only to report its operations.

The submitted job description contains the ordered program IDs, requested shots, project, target configuration, execution region, optimization level, credential name and requested HQC (Hardware Quantum Credit) cap. NWQLib supplies this description to match jobs, and Nexus returns it. The description is not a shot count or authentication confirmed separately by the provider.

The job ID, project, job type, backend configuration, input and output program references and result statuses are data reported by the provider. Restoring a run reads SDK formats without a circuit hash, replanning, numerical reconstruction or mathematical revalidation.

## Counts and job status

The H2 circuit workflow accepts the named H2 hardware and emulator devices (`H2-N`, `H2-NE`, `H2-NLE`). Before submission it rejects syntax-checker targets, outputs other than counts, and Helios.

Each program may run 1 to 10,000 shots. The range applies to all shots of the program, such as a sampled query's shots times its multiplicity. Every experiment is checked against it before the first preparation or submission.

Lanczos with `SensitivitySampling` and FixedGCIM, QFD and the final stages of ADAPT-GCiM with `PencilSampling` measure each setting of a pilot and a main stage as one program. Before the first pilot circuit, the Run checks each pilot setting against the range and refuses a Plan whose main stage would have more than 10,000 shots per setting, which no allocation of its shots could fit. For example, three settings with `total_shots=60000` and `pilot_fraction=0.2` leave 48,000 shots to a main stage that can hold at most 30,000. ADAPT-GCiM checks the selected basis when growth ends. With no groups, growth can stop at the reference without any final measurements. The pilot results decide the shots of each main setting, which are checked before any main circuit is prepared.

A `Plan` whose experiments are all fixed before running also checks the requested output of every experiment against the target before its first preparation. Such a refusal names the experiment. For counts it also names the shots per program that the experiment requests, and for any other output the kind of output.

Batch items may have unequal shot counts, but each must refer to a distinct compiled program. Repeated use of one compiled program requires separate Nexus submissions, because the backend does not assume an undocumented ordering convention for job items.

NWQLib writes global classical bits from high to low. The decoder joins each returned result to its original input `CircuitRef`, checks the original project and classical bits, and calls pytket's public `BackendResult.get_counts(cbits=...)` with the full original global bit order. Joint outcomes over several registers stay joint, and registers are never marginalized separately and multiplied.

Raw integer counts stay unnormalized. The returned shots may be fewer than requested. Result tuples keep the provider's return order, while their keys identify the original submitted items.

These rules apply:

- A completed item can be saved while another item is still pending. Growing `RUNNING` histograms are not downloaded or saved early. A provider failure or cancellation can carry final partial counts.
- A transport or decoding error raises its original exception. The run keeps the reference to the known job and the observations already saved.
- If a later download or decode fails, the adapter returns any earlier results and associations with the error. The Run saves them after validation and raises the original exception with its cause. The unfinished result stays pending, and no error is turned into a successful completion.
- Repeated fetches do not create new measurements. The run saves each result once, bound to its original submitted item. After reopening, an already completed item is skipped before any input or result is downloaded. NWQLib keeps no temporary cache of item associations or raw arrays.
- NWQLib does not treat a cancellation request as immediately confirmed, and the request does not return the work already counted.

## Cost cap and timeouts

`max_cost_hqc` is passed through `start_execute_job(max_cost=[...])` once for each submitted program. It is an HQC limit, not currency, an estimate of the required cost or a total across the batch. The backend does not read the provider's actual cost or its child hardware jobs. One Nexus job is not evidence of one physical hardware invocation.

The run's limits on saved data cover the represented JSON, bit and count data and the saved output. SDK HTTP buffering, internal serialization, local Qiskit transpilation and remote compilation cost, process memory and server billing are outside those limits. `max_input_bytes` bounds a conservative estimate of the JSON size before the pytket circuit is encoded.

qnexus 0.49.0 and 0.52.0 use an HTTP client with `timeout=None`. Its public create, get and result methods offer no per-request timeout. A refresh performs a bounded number of SDK operations and never waits through the queue, but one request can block indefinitely. NWQLib installs no patch of the private HTTP client or of global sockets. The SDK can refresh authentication after an HTTP 401 and resend the unauthenticated request. The backend never calls `retry_submission`.

## What has been checked

On December 1, 2026, all 13 built-in Methods completed a small problem on H2-1LE through the NWQLib API. Each completed Run and saved Result was reopened in a fresh process. The two-qubit example above gave −0.5 from 64 shots. Three pandas environments read the same 64 counts from one Nexus execute job.

| Method | Execute jobs | Returned shots | Measured quantity | Emulator | Reference |
| --- | ---: | ---: | --- | ---: | ---: |
| ExpectationMethod | 1 | 64 | Weighted Pauli expectation | −0.5 | −0.5 |
| ADAPT | 4 | 8,000 | Lowest energy | −1.0063 | −1 |
| FixedGCIM | 8 | 8,000 | Lowest energy | −0.9942 | −1 |
| Lanczos | 3 | 6,144 | Lowest energy | −0.9927 | −1.0050 |
| QFD | 4 | 8,000 | Lowest energy | −0.9898 | −1 |
| QSCI | 3 | 384 | Lowest energy | −1.2361 | −1.2361 |
| QCELS | 6 | 12,000 | Eigenvalue | 0.2005 | 0.2 |
| SPE | 4 | 2,048 | Eigenvalue | 0.1823 | 0.2 |
| RFE | 6 | 2,048 | Eigenvalue | 0.2000 | 0.2 |
| RWPE | 8 | 8 | Eigenvalue | 0.2208 | 0.2 |
| QHD | 1 | 2,000 | Most probable grid coordinate | 0 | 0 |
| QLS | 1 | 4,000 | Normalized observable | 0.9102 | 0.9231 |
| LCHS | 4 | 4 | Quadratic form | ≈0 | 0.6570 |

For QSCI, a four-mode Hubbard calculation used a supplied circuit, an excitation group and a two-window preparation. Both selection policies gave −1.2360679775 Ha from the same 384 shots, in agreement with independent diagonalization in each selected space.

For QCELS, SPE, RFE and RWPE, the sampling model treats distinct provider acquisitions as independent observations. NWQLib checks the job and item identities and rejects known sampling-stream reuse. The emulator does not expose its random stream. The four LCHS shots exercised compilation, data collection and recovery, but gave a poor estimate of the quadratic form.

When a Method produces many distinct circuits, Nexus may compile and submit them separately. Set total circuit and shot limits before preparation. In particular, a sampled-pairs LCHS request can require a separate compile job for every one-shot row.

## Helios and sources {#helios-boundary-and-sources}

Helios uses a separate workflow for programs and results. The official workflow uploads HUGR and executes it with `HeliosConfig`, and the generic `start_execute_job` also accepts QIR references. Its QSYS/HUGR and QIR result formats are not pytket register counts, and the H2 circuit converter is not evidence that those programs are valid for Helios. Supporting Helios would need an NWQLib workflow that produces such programs and an explicit mapping from their result records to the requested observations. The documented Helios maximum-cost behavior also has a multi-program caveat.

The documented pytket bridge is `guppy.load_pytket(name, input_circuit, use_arrays=True)`, called by a Guppy entry point that is compiled to HUGR. The register arguments and results use lexicographic order, measured qubits require explicit disposal, and only gates supported by the Guppy quantum library may be loaded. These are additional program and result conventions, so H2 conversion tests do not check that bridge. Nexus does not offer server-side tket compilation for HUGR programs.

The sources of this page are:

- [Public compile API](https://docs.quantinuum.com/nexus/nexus_api/compile.html)
- [Public execute API](https://docs.quantinuum.com/nexus/nexus_api/execute.html)
- [Job retrieval, results and cancellation](https://docs.quantinuum.com/nexus/nexus_api/jobs.html)
- [Public reference types](https://docs.quantinuum.com/nexus/nexus_api/references.html)
- [H2 workflow](https://docs.quantinuum.com/systems/trainings/h2/getting_started/)
- [Helios workflow](https://docs.quantinuum.com/systems/trainings/helios/getting_started/)
- [Systems program and compilation pathways](https://docs.quantinuum.com/systems/user_guide/hardware_user_guide/workflow.html)
- [Public Guppy pytket-loading API](https://docs.quantinuum.com/guppy/api/decorator.html)
- [Helios HQC costing and multi-program caveat](https://docs.quantinuum.com/systems/trainings/helios/getting_started/costing.html)
- [Backend configurations and HQC units](https://docs.quantinuum.com/nexus/nexus_api/backend_configs.html)
- [qnexus 0.52.0 source](https://github.com/Quantinuum/qnexus/tree/d70cf05270c7165a4721aaed86ad0bb038acad48) and [0.49.0 source](https://github.com/Quantinuum/qnexus/tree/7c5b696744224af5b9fa4c6bfc78a016f0a7c04b)

The execute-job interface carries one shot count and cost cap per program item, and NWQLib applies its 10,000-shot H2 limit to each item. This reading follows the [per-program Nexus API](https://docs.quantinuum.com/nexus/_modules/qnexus/client/jobs/_execute.html) and the [multi-program batching guide](https://docs.quantinuum.com/systems/trainings/h2/getting_started/batch_jobs.html), and does not treat the Nexus container as one H2 program. This reading does not cover the provider's internal scheduling or aggregate batch limits. The [Nexus job-size limit](https://docs.quantinuum.com/nexus/user_guide/concepts/jobs.html#job-size) allows at most 300 programs per execute job, which NWQLib checks before submission.
