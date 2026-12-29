# Backends and export

Choose a backend to run a [Plan](../glossary.md#plan), check its supported readouts or export circuits as OpenQASM.

Import the entries on this page from these modules:

- the OpenQASM functions and records from `nwqlib.io`
- `TimingObservation` from `nwqlib.execution`
- every other entry from `nwqlib.backends`

```python
from nwqlib.backends import AerBackend
from nwqlib.io import export_qasm, write_qasm3_file
```

Pass a backend as `backend=` to `solve` or `prepare`. Without one, a quantum Plan runs on `AerBackend()`.

For example, the expectation of Z in the state |0> is exactly 1:

```python
from nwqlib import Expectation, solve
from nwqlib.algorithms import ExpectationMethod
from nwqlib.backends import AerBackend

problem = Expectation(state=[1.0, 0.0], observable=[[1.0, 0.0], [0.0, -1.0]])
result = solve(problem, method=ExpectationMethod(), backend=AerBackend(),
               seed=7)
print(result.value)  # 1.0
```

## Choose a backend

| Backend and class | Outputs | Needs |
| --- | --- | --- |
| [Qiskit Aer](../aer.md), local: `AerBackend` | Counts, and Pauli expectations, probabilities and amplitudes by exact readout, which involves no shot sampling but is subject to numerical rounding | `nwqlib[aer]` |
| [NWQ-Sim](../nwqsim.md), local: `NWQSimBackend` | Counts. CPU statevector also gives Pauli expectations, probabilities and amplitudes by exact readout | A runner built for one backend and method |
| [NWQ-Sim on a Slurm cluster](../slurm.md): `NWQSimSlurmBackend` with `SlurmProfile` | The same as NWQ-Sim | A runner built at the site and a Slurm account |
| [IBM Quantum](../ibm.md): `IBMRuntimeBackend` | Counts and provider expectation estimates | `nwqlib[ibm]` and a saved IBM account or a token in `NWQLIB_IBM_RUNTIME_TOKEN` |
| [IonQ QPU or cloud simulator with a hardware noise model](../ionq.md): `IonQBackend` | Raw counts | `nwqlib[ionq]` and an API key in `NWQLIB_IONQ_API_KEY` |
| [Quantinuum H2 through Nexus](../nexus.md): `NexusBackend` | Counts | `nwqlib[nexus]` and an existing qnexus login |

Every backend except Aer runs jobs that continue after Python exits. Save the [Run](../glossary.md#run) to a directory and reopen it with `load_run`, as [Continue an interrupted run](../run_archives.md) describes.

The backend guides describe the workloads checked on [IBM hardware](../ibm.md#runs-on-ibm-hardware), the [IonQ simulator](../ionq.md#what-has-been-checked), the [Nexus emulator](../nexus.md#what-has-been-checked) and [NERSC Perlmutter](../slurm.md#what-has-been-checked).

[Choose a backend](../backends.md) compares the backends, and [Backend adapter contract](../development/backend_adapters.md#backend-adapter-contract) states the rules every backend implements.

::: nwqlib.backends.connection.AerBackend
    options:
      heading_level: 3
      members:
        - from_noise_model

::: nwqlib.backends.nwqsim.NWQSimBackend
    options:
      heading_level: 3
      members: false

::: nwqlib.backends.slurm.NWQSimSlurmBackend
    options:
      heading_level: 3
      members: false

::: nwqlib.backends.slurm.SlurmProfile
    options:
      heading_level: 3
      members:
        - script

::: nwqlib.backends.ibm_runtime.IBMRuntimeBackend
    options:
      heading_level: 3
      members:
        - with_batching
        - max_circuits_per_job

::: nwqlib.backends.ionq.IonQBackend
    options:
      heading_level: 3
      members: false

::: nwqlib.backends.nexus.NexusBackend
    options:
      heading_level: 3
      members: false

## Backend targets

A target lists the readouts a backend supports. For example, Aer uses `AER_STATEVECTOR_TARGET` for exact readouts and `AER_COUNTS_TARGET` for sampled counts.

::: nwqlib.backends.capabilities.BackendTarget
    options:
      heading_level: 3
      members: false

::: nwqlib.backends.targets.AER_STATEVECTOR_TARGET
    options:
      heading_level: 3

::: nwqlib.backends.targets.AER_COUNTS_TARGET
    options:
      heading_level: 3

## Measured time

Read `event.timing.seconds` in `run.trace.events` when `event.timing` is available. For a synchronous circuit submission, the interval starts before the progress callback and any setup for saving output arrays. It ends when the backend returns or raises, before NWQLib decodes the output. For a classical kernel, the timer starts after the callback and covers the kernel call alone.

::: nwqlib.execution.TimingObservation
    options:
      heading_level: 3
      members: false

## Export OpenQASM

`export_qasm` converts any Qiskit circuit to OpenQASM 3 or 2. `write_qasm3_file` and `write_qasm3` write a Plan's circuit (`plan.construction`) as OpenQASM 3 without a quantum SDK, for the constructions listed in [Export OpenQASM](../qasm-streaming.md#writer-subset). `materialize_qasm3_file` imports such a file back into Qiskit after checking it against its write record, the `QasmWriteReceipt` that `write_qasm3_file` returned.

::: nwqlib.io.qasm.export_qasm
    options:
      heading_level: 3

::: nwqlib.io.streaming.write_qasm3_file
    options:
      heading_level: 3

::: nwqlib.io.streaming.write_qasm3
    options:
      heading_level: 3

::: nwqlib.io.streaming.QasmWriteReceipt
    options:
      heading_level: 3
      members: false

::: nwqlib.io.streaming.QasmWriteError
    options:
      heading_level: 3
      members: false

::: nwqlib.io.streaming.QasmPrefix
    options:
      heading_level: 3
      members: false

::: nwqlib.io.materialization.materialize_qasm3_file
    options:
      heading_level: 3

::: nwqlib.io.materialization.QasmMaterialization
    options:
      heading_level: 3
      members: false
