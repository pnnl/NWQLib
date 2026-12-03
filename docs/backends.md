# Choose a backend

A backend is where NWQLib runs the circuits of a [`Plan`](glossary.md#plan): a local simulator, an HPC simulator or a cloud quantum computer. The Plan holds the method and construction that `nwqlib.plan` fixes before any circuit exists. Pick a backend by task from the table below, build its connection object and pass it to `nwqlib.prepare` or `nwqlib.solve`.

## Choose by task

| Task | Backend and connection | What has been checked |
| --- | --- | --- |
| Small exact simulation on your machine | [Aer](aer.md), `AerBackend()`, the default. Install `nwqlib[aer]` | Runs locally. Exact simulation stores the full state, so memory limits its width. The noiseless exact simulator can also read Pauli values, probabilities and reductions at several points of one evolution in one simulation ([trajectory readout](#trajectory-readout)). |
| Noisy counts | [Aer](aer.md) with a noise model, `AerBackend.from_noise_model(noise)`. Install `nwqlib[aer]` | A noise model applies to sampled counts only. |
| Larger simulation, on one machine or with MPI or a GPU | [NWQ-Sim](nwqsim.md), `NWQSimBackend`. Install `nwqlib[qiskit]` | CPU/SV runners built from a revision that [Qualified NWQ-Sim revisions](nwqsim.md#qualified-nwq-sim-revisions) lists as qualified or checked are supported, and a local run can be continued after the Python process exits. CPU/SV also supports [trajectory readout](#trajectory-readout) of Pauli values, probabilities and reductions by registered reducers in one evolution. Its trajectory readout has been checked with a built runner on macOS arm64 only. |
| NWQ-Sim on an HPC cluster | [Slurm](slurm.md), `NWQSimSlurmBackend`. For installation and a first job, use the [Perlmutter quickstart](slurm.md#perlmutter-quickstart). | Live runs on NERSC Perlmutter. See the [site guide](slurm.md#what-has-been-checked) for the NWQ-Sim targets and workloads checked. |
| IBM quantum hardware | [IBM Runtime](ibm.md), `IBMRuntimeBackend`. Install `nwqlib[ibm]` | All 13 IBM-supported built-in [Methods](glossary.md#method) completed a small problem on an IBM QPU, covering both Sampler and Estimator, and each saved [Run](glossary.md#run) and [Result](glossary.md#result) reopened in a new process. Follow the [IBM hardware notebook](https://github.com/pnnl/NWQLib/blob/develop/examples/ibm_hardware_run.ipynb) or see the [results for all 13 Methods](ibm.md#runs-on-ibm-hardware). |
| Sample counts on IonQ Quantum Cloud | [IonQ](ionq.md), `IonQBackend`. Install `nwqlib[ionq]` | [All 13 built-in Methods](ionq.md#what-has-been-checked) ran on the hosted simulator with the Forte 1 noise model. Follow the [IonQ simulator notebook](https://github.com/pnnl/NWQLib/blob/develop/examples/ionq_emulator_run.ipynb) to repeat a measurement with your own account. |
| Quantinuum H2 | [Quantinuum Nexus](nexus.md), `NexusBackend`. Install `nwqlib[nexus]`. | Upload, compilation, execution and result recovery have been exercised on H2-1LE for [all 13 built-in Methods](nexus.md#what-has-been-checked). The H2 QPU requires separate validation. |
| An OpenQASM file for another tool | [Export OpenQASM](qasm-streaming.md), `export_qasm` or `write_qasm3_file`. Install `nwqlib[qiskit]` for `export_qasm` | Writes text only. Nothing is executed. |

A reduction is a statistic that a registered function, its reducer, computes from the simulated state, and the reducer declares the work count of that statistic ([Reducer registration](algorithm_protocol.md#reducer-registration)).

Each combination of NWQ-Sim backend and simulation method, such as CPU/SV, has its own build and its own supported outputs.

Two operations are not backends: [resource estimation](resources.md), which submits no job, and [fault-tolerant compilation and physical projection](fault-tolerant-resources.md) with NWQEC and QDK.

## Run on any backend

Every backend uses the same four steps: prepare the Plan for the backend, submit it, wait for the result, and reopen the saved run folder later if needed. This example runs on Aer and prints `1.0` twice, because the state $\lvert 0\rangle$ is an eigenstate of $Z$ with eigenvalue 1:

```python
import nwqlib
from nwqlib.algorithms import ExpectationMethod
from nwqlib.backends import AerBackend

problem = nwqlib.Expectation(state=[1., 0.],
                             observable=[[1., 0.], [0., -1.]])
plan = nwqlib.plan(problem, method=ExpectationMethod(), shots=128, seed=7)
backend = AerBackend()

prepared = nwqlib.prepare(plan, backend=backend, directory="my-run")
with prepared.run as run:
    nwqlib.submit(prepared)
    print(run.wait().value)

with nwqlib.load_run("my-run", backend=backend) as run:
    print(run.wait().value)
```

`prepare` builds the circuit of the first [setting](glossary.md#setting) for the backend, or the circuits of every setting with `settings="all"` (local Aer, local NWQ-Sim and classical runs only), and saves them with the Plan in the new folder `directory`. `submit` sends the circuits, and it builds the circuit of each later setting when it reaches that setting. `run.wait()` returns the Result. `load_run` reopens the folder. Here the run has finished, so `wait()` returns the saved Result without measuring again.

For a provider, replace the connection and expect the job to stay pending. The template below continues the previous example. It is not run here, because it needs the provider's credentials:

```python
backend = ...  # IBMRuntimeBackend, IonQBackend, NexusBackend or
               # NWQSimSlurmBackend, configured as on its page
prepared = nwqlib.prepare(plan, backend=backend, directory="provider-run")
with prepared.run as run:
    nwqlib.submit(prepared)
    print(run.exposure)  # circuits and shots submitted so far

# Later, in this or another process, with the same backend configuration:
with nwqlib.load_run("provider-run", backend=backend) as run:
    result = run.wait(timeout=3600)
    print(result.value)
```

For a provider, `submit` returns the run when the method next has to wait for a job. `run.result` is `None` while the job is pending. `run.wait(timeout=...)` checks the provider until the Result is ready and raises `TimeoutError` when the timeout passes, leaving the run available for a later `wait()` or `resume()`. `run.resume()` refreshes each pending job once and returns. [Run on a backend](prepared_execution.md) covers the limits of a run, and [Continue an interrupted run](run_archives.md) covers saved folders.

## What every backend does

<a id="match-the-methods-readout"></a>

### Readouts

Each method declares the output it needs: counts, Pauli statistics, probability marginals, a provider estimate, amplitudes or the output of a classical routine. Each backend checks the request against its capabilities and rejects an unsupported combination before the affected work starts. A backend name alone does not establish support for every instruction, control, width or output.

Classical execution calls the method's numerical routine. Statevector execution simulates the circuit and returns the requested output. An exact readout (`shots=None`) is a probability, Pauli expectation or amplitude that the simulator computes from the state without shot sampling, subject to numerical rounding. Counts come from finite-shot execution. The method's guide gives its option names and supported modes.

### Exact synthesis of dense matrices

In the cases that the table under [Optimization level](#optimization-level) lists, a backend replaces each dense `UnitaryGate` by its exact synthesis before it translates the circuit to its gate set, because Qiskit's own synthesis of such a gate is not exact to rounding ([dense unitaries](development/dense_synthesis.md#controlled-dense-unitaries)). A run synthesizes each distinct matrix once and reuses the synthesized circuit in every circuit it prepares later. The run checks the memory of each batch of new syntheses against the physical memory before the batch starts. It counts their work, in [work units](glossary.md#work-units), in `ExecutionTrace.synthesis_work`, a total over the preparations it saves. A reopened run synthesizes a matrix, and counts its work, again.

### Optimization level

`optimization_level` is the Qiskit transpiler level (on Nexus, the level of the Nexus compile job). On NWQ-Sim, IBM Runtime and IonQ, levels 2 and 3 resynthesize two-qubit blocks with Qiskit's own synthesis, so at these levels the transpiler receives the circuit as given, without exact synthesis.

The [preparation record](glossary.md#preparation-record) is what NWQLib saves for each prepared circuit: how it was built, for which backend, and the error assessment of its output. For an exact readout, a roundoff derivation bounds to first order how far binary64 roundoff can move the total probability from one. This bound is the probability window. For such a readout, `PreparedArtifact.state_error()` also gives a first-order bound on the 2-norm distance, up to a global phase, of the simulated state from the exact state.

The record's `probability_window_exclusions` lists the operations and conditions that this derivation does not cover. A level other than the backend's default adds the label `optimization_level` to that list, and the record's operation count describes the compiled circuit.

| Backend | Default level | Exact synthesis of dense matrices | Per-instruction roundoff constant and `state_error()` |
| --- | --- | --- | --- |
| Aer | No transpiler level | Only with a noise model whose gate basis omits `UnitaryGate`, outside control-flow blocks. Otherwise Aer applies the matrix directly | Derived for qiskit-aer 0.18.0, 0.18.2 and 0.18.4, see [Aer](aer.md#readout-and-population) |
| NWQ-Sim and Slurm | 0 | At levels 0 and 1 | Derived for CPU/SV. At a level other than 0, `state_error()` gives no bound, see [NWQ-Sim](nwqsim.md#optimization-level) |
| IBM Runtime | 1 | At levels 0 and 1, outside control-flow blocks | None, so `state_error()` gives no bound at any level |
| IonQ, QIS gates | 0 | At levels 0 and 1 | None, so `state_error()` gives no bound at any level |
| IonQ, native gates | 0, the only accepted level | No Qiskit translation | None, so `state_error()` gives no bound |
| Nexus | 1, of the Nexus compile job | Always, before the local translation to `u`/`cx` at level 0 | None, so `state_error()` gives no bound at any level |

### Trajectory readout

A trajectory reads several points of one circuit's evolution in one simulation, on Aer and on NWQ-Sim CPU/SV. A point is a position in the circuit at which NWQLib reads a Pauli expectation, a probability marginal or a reduction, and on Aer also amplitudes. Before NWQLib reads a point, it can first apply a short circuit, the point's tail, such as a basis change, which is undone before the evolution continues.

Trajectory readout evaluates the declared points of one deterministic, noiseless coherent evolution. Probabilities and Pauli expectations are functions of the pure state at each point. A reduction uses a reducer registered by name, which must support the state representation and the backend ([Reducer registration](algorithm_protocol.md#reducer-registration)).

The circuit up to the last point and the tails must not introduce measurement-conditioned evolution, resets, postselection or non-unitary channels. Before building their circuit, both backends refuse a tail, or the part of the circuit up to the last point, that contains any of the following operations, also inside the definition of a composite instruction such as `Initialize`:

- a measurement
- a reset
- control flow
- an opaque instruction without a definition

Operations after the last point are neither run nor checked.

<a id="continue-and-cancel"></a>

### Continue, cancel and recover {#provider-rules}

A saved run continues with its original `Run.resume()` and `Run.wait()`, which read the original job. A failed retrieval keeps the reference to the provider's job and does not cause a replacement submission. `run.cancel()` stops new work in the run and requests cancellation of each pending remote job.

IBM Runtime, IonQ, Nexus and Slurm runs warn once per run about the scope of the checks made for that backend. A run reopened after it has saved its state does not repeat the warning.

The simulator process of a local NWQ-Sim run continues after Python exits, so the computer or VM that runs it must keep running until the job finishes. The run names that host and its result directory before launch.

Interrupted submissions follow these rules on every provider:

- NWQLib sends each job request once and never resubmits it, also after an error or a lost acknowledgement. The IBM SDK's own safe retries of single HTTP requests are described on the [IBM Runtime](ibm.md#retries-and-cancellation) page.
- If the provider's acknowledgement (the job ID) is lost, the submission stays [uncertain](glossary.md#uncertain) and its circuits and shots stay counted against the run's limits. The next refresh looks for the job by the label written at submission, listed below. Without a unique match the submission stays uncertain. IBM and Nexus raise an error on multiple matches. Slurm leaves the lookup unresolved.
- A refresh reads the original job, saves each completed item once and keeps earlier items when a later item fails.
- Cancellation is one request to the original job, followed by a read of that job. Only later provider status confirms the cancellation, and the submitted work stays counted. A cancellation request that fails does not stop the read, and it is sent again by a later call until the job is recorded as ended. A cancellation request interrupted while being sent is not sent again ([Cancel, close and handle failures](prepared_execution.md#cancel-close-and-handle-failures)).

| Backend | Label that identifies a submission |
| --- | --- |
| IBM Runtime | Job tag `nwqlib:<submission>` |
| Quantinuum Nexus | Job name `nwqlib:execute:<submission>`, with its program and shot description |
| Slurm | Job name `nwqlib-<submission>` |
| NWQ-Sim, local | Result directory `<spool>/<submission>`, where `spool` is the directory of `NWQSimBackend` that holds its result files |
| IonQ | None. No exact job lookup has been checked for the IonQ v0.4 API, so a lost IonQ acknowledgement stays uncertain |

The rules that each backend connection implements are listed in [Backend adapter contract](development/execution.md#backend-adapter-contract).

## Estimate and inspect resources

`nwqlib.estimate(plan, context=...)` adds up the resource formulas of the planned construction without building a circuit. `prepared.inspect_resources()` counts the operations of a circuit that is already prepared. Nonempty `transpile_options` of `inspect_resources` request an additional compilation for that inspection. Formulas and counts of prepared circuits describe different objects and are not interchangeable hardware costs. See [Resource estimates](resources.md).

## Export circuits

`export_qasm` writes a built Qiskit circuit as OpenQASM 2 or 3 text, for use with NWQ-Sim outside NWQLib or with another simulator. NWQEC compilation reads its OpenQASM 2 output. The separate function `write_qasm3_file` writes a Plan's circuit directly as OpenQASM 3 for a subset of constructions, and NWQLib makes no claim that its output runs on NWQ-Sim. See [Export OpenQASM](qasm-streaming.md).

## Source map

| Step | Source | Location | Code |
| --- | --- | --- | --- |
| Dense-unitary CX count $(23/48)\,4^n-(3/2)\,2^n+4/3$ | [Shende et al. (2006)](https://arxiv.org/abs/quant-ph/0406176v5) | Eq. (19) in Appendix A (printed page 16), and Table 1 (printed page 14), row "QSD (l = 2, optimized)", which lists 0 CX for $n=1$, 3 for $n=2$, 20 for $n=3$ and 100 for $n=4$. The integer formula reproduces the entries for $n\ge 2$, and the code returns the $n=1$ entry 0 as an explicit base case | `backends.resources.dense_unitary_cx_qsd_upper_bound` |
| Banded block-encoding CX per query | NWQLib count of one QFT/inverse-QFT pair plus the recorded multiplexor, diagonal and PREP counts | comment in the code | `backends.resources.block_encoding_per_query_cx` |
| Exact Pauli expectation computed directly from the CPU/SV amplitudes inside the NWQ-Sim runner, without a dense Pauli matrix | NWQLib derivation from the action of a Pauli string on a basis state, with $Y=iXZ$ | comment in the code | `pauli_value` in `backends/_native/nwqsim_runner.cpp` |
| Bytes per process of the NWQ-Sim arrays of known size | Inspected NWQ-Sim constructor and sampler allocations | [NWQ-Sim](nwqsim.md#memory-per-process) | `backends.nwqsim._buffer_bytes` and the runner |
| Estimator fields `evs`, `stds` and `ensemble_standard_error`, kept as reported, with `stds` as `standard_error` when ZNE is known to be off | [IBM Estimator input and output guide](https://quantum.cloud.ibm.com/docs/en/guides/estimator-input-output). The `Source` of the uncertainty records the installed qiskit-ibm-runtime and qiskit-mitigation versions | URL recorded in the `Source` of the uncertainty | `backends.ibm_runtime.IBMRuntimeBackend._estimate_result` |
| Qualified [native two-qubit depth](ibm.md#native-two-qubit-depth) of IBM counts, with dynamical decoupling and twirling off | Client-side `SamplerOptions` of qiskit-ibm-runtime, read for the defaults of the three options that change the submitted circuit, which preparation writes as an explicit `false` | comments in the code | `backends.ibm_runtime.IBMRuntimeBackend._options`, `backends.inspection.inspect_native_depth` |

The surface-code patch, syndrome-cycle, logical-error-rate and magic-state factory models are listed under [Models and sources](fault-tolerant-resources.md#models-and-sources). The state-memory and linear time models are listed under [Finite time models](profiles.md#finite-time-models).

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Shende, V. V., Bullock, S. S., & Markov, I. L. (2006). Synthesis of quantum-logic circuits. IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems, 25, 1000–1010. [arXiv:quant-ph/0406176v5](https://arxiv.org/abs/quant-ph/0406176v5) [doi:10.1109/TCAD.2005.855930](https://doi.org/10.1109/TCAD.2005.855930)
