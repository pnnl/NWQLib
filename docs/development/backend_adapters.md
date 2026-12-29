# Backend adapter contract {#backend-adapter-contract}

An adapter translates a prepared operation into work on its backend. The [Run](execution.md) counts that work and associates each response with the original attempt. Trace a result by its position in the submitted job even when responses arrive in a different order.

## Adapter rules

Every connection implements one adapter contract, stated in the module docstring of `nwqlib.backends.connection`. The shared execution code in `nwqlib._prepared_execution` saves the intent, locator and observations around each adapter call and relies on these rules.

| Rule | Failure it prevents | Code |
| --- | --- | --- |
| Readout, shots and batch shape are checked before preparation, upload or submission | Provider work spent on a request that cannot produce the chosen observation | each adapter's `target_for` and `admit_batch` |
| A provider's per-job limit that the prepared circuits prove is applied before the intent. The shared code sends the items of one group as consecutive jobs of the length that `fitting_items` allows, and `admit_batch` refuses an item that exceeds the limit alone | A job that the provider refuses after its submission is recorded, which leaves its work uncertain | IBM's `fitting_items` and `admit_batch`, `_submit_static_job` |
| An adapter whose shots of one counts request must lie in a range known from its configuration, such as a provider's per-program limit or IBM's twirling split, returns that inclusive range from the optional `counts_shot_range(run)`, which `target_for`, `admit_preparation` or `prepare` also applies. It raises `ValueError` when no request can meet the configuration. A static Plan checks the shots of all settings before the first preparation. A pilot or main stage checks its requests before it creates its settings | Spending shots before discovering a known conflict with a later request or the main stage total | `counts_shot_range` of Nexus, IonQ and IBM, `_static_points_workload`, `_admit_stage_requests` |
| For a counts, Pauli expectation or probability readout, `target_for` decides from the readout kind and shots and the adapter's own configuration, and treats a probability readout and its amplitude form alike, so `prepare_static` checks one point for a batch that fixes these for all its points | A point refused only at its own preparation, after earlier points ran | each adapter's `target_for` |
| Intent and the submissions set aside are saved before one create request, and NWQLib never retries a create request. The IBM SDK's own safe retries are described in [IBM Runtime](../ibm.md) | A duplicate job after a lost acknowledgement | `submit_detached` and each adapter's `launch` |
| A lost acknowledgement is matched only by the label written at launch. No match or several matches leave the intent uncertain and counted | Binding another job, resubmitting, or refunding work whose outcome is unknown | `refresh_submissions` and each `reconcile` |
| Refresh skips results already saved and commits the validated results returned alongside an adapter error | Duplicate or lost observations | `refresh_submissions` and each `refresh` |
| Cancellation is one request to the original job before its read, confirmed only by later status, and the submissions stay counted. An exception from the request stops neither that read nor the other jobs' requests | Treating a request as a confirmed cancellation or a refund, or losing a finished job's result to a refused request | `Run.cancel`, each `cancel` and `cancel_preparation` |
| Measurement maps and bit order are translated in one decoder per adapter | Reordered bits or mixed registers | `_decode` for IBM, IonQ and Nexus, `_submit_aer_execution` for Aer, and `NWQSimBackend._result` with the runner for NWQ-Sim and Slurm |
| Bytes that NWQLib reads or parses are checked against the byte limit before the read or parse | Unbounded provider responses or saved payloads | `run.check_data` calls in each adapter |
| The qualification notice identifies the tested configurations once per Run | Applying simulator results to a device or site that was never tested | each adapter's `qualification_notice` |
| A backend whose `kind` is not in `LOCAL_SIMULATORS` gets `PAID_BUDGETS` (512 circuits, 1,000,000 shots) for each circuit or shot budget that the given `ExecutionLimits` leave unset, a backend without a `kind` included. Adapters declare no budget of their own, and a provider's hard limits are refused in the adapter's own checks | Unbounded paid work on a backend whose charges NWQLib cannot know | `execution.with_paid_budgets`, called by `Run` before its header is saved, and each adapter's `target_for` and `admit_batch` |

## Data-limit checks before the charge and the intent {#data-limit-checks-before-the-charge-and-the-intent}

An adapter whose request size follows from what is already known defines one or both optional hooks. `admit_preparation` runs before the preparation charge and its random draw, and `admit_submission` runs after `admit_batch` and before the submission intent. A refusal from either counts nothing, sets nothing aside and leaves nothing uncertain. `Run.extend_limits` lets the Run continue after a data-limit refusal. A size known only from native translation stays in `prepare`, after its charge.

An adapter whose limit on one counts request depends on the circuit's qubits defines a third optional hook, `admit_counts_request(width=..., shots=...)`. `_admitted_point` calls it only for a counts readout, after `admit_preparation`, with the qubits of the point's registers. IBM uses it for an explicit `initial_layout`, whose length must equal the circuit's qubits, which are those of the point's registers because lowering builds each circuit from exactly those registers. A refusal from it also counts nothing and draws no seed. This per-request check is separate from `counts_shot_range`, which bounds the requests of a whole stage before the stage starts.

| Adapter | `admit_preparation` checks | `admit_submission` checks |
| --- | --- | --- |
| IBM Runtime | The requested options as JSON, validated by the installed SDK for the readout's primitive, which refuses a private job and Estimator options that override the Plan's precision, and for a counts readout the decode scratch of a returned PUB. The size of a circuit's QPY copy is not known yet, so `_qpy_buffer.run_qpy_buffer` compares it with the memory and data limits when the SDK writes it, after the charge | No hook |
| IonQ | In a Run with a folder, the QPY buffer and its copy | The whole job's encoded request against its byte limits |
| Nexus | The download and decode allowances that follow from the requested shots | The saved program references and the job description |
| NWQ-Sim | No hook | One runner request: the input written once and read by each rank, and the output |
| Slurm | No hook | The spool files, the scheduler reply and the runner's output |

The `launch` of Nexus repeats these checks after the intent and before any remote call, so an error there leaves the attempt uncertain with no job. NWQ-Sim repeats its batch check, and Slurm checks the scheduler reply.

## Nexus preparation stages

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

`reconcile_preparation` queries the original name and project. Compile-stage reconciliation also requires `input_ref_json`. `reconcile` checks the execution association. Both inspect at most two matches through the public paginated iterator. No match leaves the intent unresolved, and multiple matches raise. Neither case permits an automatic replacement upload, compile, or execution. When no upload or compilation matches, `wait()` without a timeout raises `RunFailed` at the preparation stage. A later `resume()` repeats the lookup.

`upload` and `start_compile` require an `acknowledge` callback from the shared execution code. `upload` calls it with the circuit ID and `start_compile` calls it with the `JobLocator` immediately after the SDK returns, before the serialization and limit checks that can fail. After an upload acknowledgement followed by serialization failure, `restore_upload` reads that same public circuit ID and never uploads again. `restore_preparation` parses the saved provider model. `refresh_compile` takes a `load_data` callback and invokes it only after successful terminal compilation and output association, so queued refreshes do not load the saved circuit JSON.

## NWQ-Sim runner protocol

The runner protocol is `nwqlib.nwqsim/3`. Amplitude output uses a separate interleaved binary64 file, and a probability marginal a separate dense binary64 file of $2^k$ values, one per outcome of the $k$ observed qubits.

Bit zero of a marginal index is the first observed wire. For observed wires `(0,...,k-1)`, a native basis index contributes to `x & (2**k-1)`. Unobserved high bits are summed into that bin. The native index itself is the bin only for an identity-ordered full-register observation.

The result names each file with its dtype, element count and bytes, and the adapter checks them before reading it. The runner removes the files of an attempt that ends without its terminal result.

The U/CX request writer encodes one compact JSON gate at a time and refuses the request before writing a gate whose bytes, added to those already written and the closing suffix, would exceed the byte limit. Gate parameters are checked to be finite when the gates are read from the translated circuit.

With MPI, rank zero alone forms the histogram and writes it. It projects each outcome onto its classical bits in the sampler's outcome array, sorts that array and counts runs, so each distinct outcome is formatted once.

After a local launch intent loses its acknowledgement, the adapter checks the file metadata and the existing child process through `can_reconcile`, without a replacement launch or refund.

## NWQ-Sim trajectories

For a CPU/SV trajectory, the adapter marks each point boundary of the bound body with a labeled barrier, lowers the body through its last point to U/CX once, and reads each boundary's native gate position from its barrier. Nothing after the last point runs. A view's tail is lowered once, and its inverse is the reversed, adjointed tail of that lowered sequence. The runner evolves the gates between consecutive boundaries with one NWQ-Sim call each, without resetting or renormalizing the state, and applies a view's inverse only when a later point follows. Pauli values are keyed by point and label, each marginal is a dense binary64 file and each saved state a complex128 file.

The provider-status row is committed first, and the outcome write replaces it with the completed rows. Acknowledgement, status and outcome writes are counted at their encoded size while the output bytes remain set aside, and they are saved even beyond `max_data_bytes` ([Saved data beyond the limit](execution.md#saved-data-beyond-the-limit)).
