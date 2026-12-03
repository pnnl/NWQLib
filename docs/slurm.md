# Slurm

<a id="slurm-execution-and-site-handoff"></a>`NWQSimSlurmBackend` runs an [NWQ-Sim](nwqsim.md) runner as a Slurm batch job on an HPC cluster and collects its result. The run is asynchronous. `nwqlib.submit(prepared)` returns a saved run, and `run.resume()` and `run.wait()` continue the same job, also from a later process.

## Perlmutter quickstart {#perlmutter-quickstart}

<a id="perlmutter-nvidia-profile"></a>Measure an expectation on a single Perlmutter A100, then collect the same Slurm job from a new Python process. You need a NERSC project with a GPU allocation and a checkout of NWQLib containing the [Perlmutter setup script](assets/setup_perlmutter.sh).

### Install the single-GPU runner

On a **login node**, open the top directory of your NWQLib checkout. Replace `YOUR_CPU_ACCOUNT` with the project name shown in Iris. CPU jobs use this account and GPU jobs use its `_g` account. Choose an installation prefix accessible from the compute nodes and a new scratch directory for this example.

```bash
export NERSC_PROJECT=YOUR_CPU_ACCOUNT
export NWQ_PREFIX="$HOME/.local/opt/nwqlib-perlmutter"
export RUN_ROOT="$SCRATCH/nwqlib-first-run"
mkdir "$RUN_ROOT"
salloc -A "${NERSC_PROJECT}_g" -C gpu -q shared_interactive -N 1 -n 1 -c 32 --gpus=1 -t 00:30:00
```

On the **compute node** in that allocation, run the setup script from the checkout. It installs the Python environment under `$NWQ_PREFIX/env` and compiles the selected native runner. When it finishes, leave the allocation with `exit`. [NERSC interactive allocations](https://docs.nersc.gov/jobs/interactive/#shared-node-allocation-1-or-2-gpus)

```bash
bash scripts/setup_perlmutter.sh "$NWQ_PREFIX" nvgpu-sv
exit
```

Back on the **login node**, load the modules, activate the installed environment and read the runner's description. Check for `NVGPU`, `SV` and the NWQ-Sim revision used for `build_identity` below.

```bash
module load python/3.14-26.11.0 gpu cudatoolkit/13.2
source "$NWQ_PREFIX/env/bin/activate"
"$NWQ_PREFIX/bin/nwqlib-nvgpu-sv" --describe
```

### Submit one measurement

In Python on the login node, define the problem, Method and Plan as for a local NWQLib simulation. Here `"1000"` sets $q_0=1$ and $q_3=0$. Since the rightmost Pauli character acts on $q_0$, the expectation of $0.75 Z_3 + 0.25 Z_0$ is $0.75-0.25=0.5$.

```python
import nwqlib
from nwqlib.algorithms import ExpectationMethod
from nwqlib.operators import ingest_pauli
from nwqlib.problems import ingest_occupation

state = ingest_occupation("1000", num_qubits=4)
observable = ingest_pauli([("ZIII", .75), ("IIIZ", .25)], num_qubits=4)
plan = nwqlib.plan(nwqlib.Expectation(state=state, observable=observable),
                   method=ExpectationMethod(), shots=32, seed=7)
```

In the same process, describe the allocation and runner with `SlurmProfile`. The shared GPU queue reserves one A100 and 32 logical CPUs for this job. `prepare` writes the Plan and circuit to the Run directory. `submit` calls `sbatch` once. When Slurm grants the allocation, its batch script calls `srun` to start the native runner on the compute node.

```python
import os
from datetime import datetime, timedelta
from pathlib import Path
from nwqlib.backends import NWQSimSlurmBackend, SlurmProfile
from nwqlib.execution import ExecutionLimits

root = Path(os.environ["RUN_ROOT"])
today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
profile = SlurmProfile(
    cluster="perlmutter", account=os.environ["NERSC_PROJECT"] + "_g",
    qos="shared", constraint="gpu", walltime="00:05:00",
    nodes=1, ranks_per_node=1, threads=32, gpus_per_task=1,
    gpu_bind="closest", cpu_bind="cores", modules=("gpu", "cudatoolkit/13.2"),
    executable=str(Path(os.environ["NWQ_PREFIX"]) / "bin" / "nwqlib-nvgpu-sv"), backend="NVGPU", method="SV",
    build_identity="17f5b5366b22fcce95b282bf42339098f0956fa2",
    spool=str(root / "spool"),
)
backend = NWQSimSlurmBackend(
    profile=profile, accounting_since=today.isoformat(),
    accounting_until=(today + timedelta(days=1)).isoformat(),
    max_input_bytes=65536, max_output_bytes=1048576, max_buffer_bytes=1048576,
    max_response_bytes=4096, timeout_seconds=30,
)
with (root / "backend.json").open("x") as config:
    config.write(backend.model_dump_json())

prepared = nwqlib.prepare(plan, backend=backend, directory=root / "run",
    limits=ExecutionLimits(max_total_circuits=1, max_total_shots=32))
with prepared.run as run:
    nwqlib.submit(prepared)
    print(run.trace.submissions[0].locator.job_id)
```

The printed number is the Slurm JobID. You can close Python or log out once `submit` has saved it. To see the current queue entry, run `squeue -j JOB_ID` on the login node with that number. `PENDING` means the job is waiting for its allocation. The batch script starts the runner automatically when the status becomes `RUNNING`. After a finished job leaves the queue, the same command may say `Invalid job id specified`. Use the original JobID with `sacct` and reopen the saved Run as below.

### Collect the original job

Start a **new Python process** on the login node in the same environment. If you logged out, set `NWQ_PREFIX` and `RUN_ROOT` to the same paths, reload the modules and activate the environment as above. Pass the saved backend configuration and Run directory to `load_run`. All 32 samples should have bit string `0001`, with $q_0$ printed on the right.

```python
import json
import os
from pathlib import Path
import nwqlib
from nwqlib.backends import NWQSimSlurmBackend

root = Path(os.environ["RUN_ROOT"])
backend = NWQSimSlurmBackend(**json.loads((root / "backend.json").read_text()))
with nwqlib.load_run(root / "run", backend=backend) as run:
    result = run.wait(timeout=600, poll_interval=30)
    print(result.value)  # 0.5
```

If the wait times out, repeat the collection step for the same job. To check its allocation, replace `JOB_ID` with the printed number and run `sacct --clusters=perlmutter -X -j JOB_ID -o JobIDRaw,State,ExitCode,ElapsedRaw,AllocCPUS,AllocTRES`. Divide `ElapsedRaw` by 3,600 to get elapsed hours. Here one elapsed hour corresponds to one GPU-hour, 32 allocated logical-CPU-hours and one quarter of a charged GPU node-hour.

See [NERSC queues and charges](https://docs.nersc.gov/jobs/policy/) for the shared and whole-node rates.

## Submit a job {#common-detached-execution}

You need:

- a runner built for the profile's NWQ-Sim backend and simulation method, as [Build the runner](nwqsim.md#building-a-selected-nwq-sim-runner) describes, on the shared path that the profile names
- `nwqlib[qiskit]` on the host that prepares the run

For another Slurm cluster, supply its settings in the template below.

```python
import nwqlib
from nwqlib.backends import NWQSimSlurmBackend, SlurmProfile
from nwqlib.execution import ExecutionLimits

backend = NWQSimSlurmBackend(
    profile=SlurmProfile(
        cluster="YOUR_CLUSTER", account="YOUR_ALLOCATION",
        walltime="00:05:00", nodes=1, ranks_per_node=1, threads=1,
        executable="/YOUR_SHARED_PATH/nwqlib-nwqsim",
        build_identity="YOUR_QUALIFIED_NWQSIM_SOURCE_COMMIT",
        spool="/YOUR_SHARED_PATH/nwqlib-spool",
    ),
    accounting_since="YYYY-MM-DDT00:00:00",
    accounting_until="YYYY-MM-DDT00:00:00",
    max_input_bytes=65536, max_output_bytes=1048576,
    max_buffer_bytes=1048576, max_response_bytes=4096, timeout_seconds=30,
)
prepared = nwqlib.prepare(plan, backend=backend, directory="slurm-run",
    limits=ExecutionLimits(max_total_circuits=1, max_total_shots=32))
with prepared.run as run:
    nwqlib.submit(prepared)
    print(run.exposure)  # circuits and shots submitted so far

# A later process reopens the same folder with the same backend.
with nwqlib.load_run("slurm-run", backend=backend) as run:
    run.resume()
```

Supply the `Plan`, finite `ExecutionLimits` and the runner's byte limits. Keep the whole backend configuration to reopen the run.

`build_identity` must equal the NWQ-Sim source commit that the runner reports, and preparation checks this before it builds the circuit. The profile alone decides the NWQ-Sim backend and simulation method, executable, build and shared result directory (`spool`).

`accounting_since` and `accounting_until` bound the one `sacct` query that finds the job by its name if the acknowledgement of the submission is lost. Choose site-local times, with the start before the end, that cover the period in which you will submit. A job whose ID was saved needs no lookup.

Preparation never calls the scheduler. Prepare on a host where the runner and its shared libraries are available. The batch script loads the profile's modules. These modules do not change the environment of the process that prepares the job.

`SlurmProfile` describes the job and runs nothing, and it can be saved. Its fields hold the account, cluster, partition or QoS, walltime, nodes, ranks and threads, GPU binding, NWQ-Sim backend and simulation method, modules, build identity, executable and shared result directory. Supply the verified executable and the site's module names. A profile is not evidence that its runner supports a device.

## Routes and optimization level

The profile's NWQ-Sim backend and simulation method must match the runner's description. Each NWQ-Sim backend and simulation method has its own requirements:

- CPU SV and DM require one rank and no GPU allocation.
- MPI/SV allows a power-of-two total rank count with at least two local qubits per rank. Every rank takes part in one simulation, and rank zero alone writes the result.
- NVGPU and AMDGPU SV and DM require one process and exactly one GPU per task. Several processes sharing one GPU are rejected.
- NVGPU_MPI/SV requires the corrected [CUDA/MPI runner](nwqsim.md#building-a-selected-nwq-sim-runner), a power-of-two rank count, one visible GPU per task and at least five local qubits per rank. Rank zero publishes the shared counts.
- MPI/DM and NVGPU_MPI/DM are rejected.
- NWQ-Sim's public state-creation function at the inspected revisions `b35763d` and `efd0226` has no AMD GPU/MPI combination, so `SlurmProfile` has no backend value for it.

The backend also checks an MPI or GPU runner before `sbatch`. No rank writes to the run folder. Counts need no extra state gather.

The backend's own `optimization_level`, 0 by default, is passed to the NWQ-Sim backend. The translation, the refusals and the exclusion `optimization_level` in the [preparation record](glossary.md#preparation-record) are therefore those of [NWQ-Sim](nwqsim.md#optimization-level).

## What the backend checks

The run saves the submission and counts its work before `sbatch`. The backend's checks of the configuration and of the input size run before that, so a refusal there leaves no submission, log entry, submitted work or output bytes set aside in the run. The run's checks of the output, request and response bytes against its remaining data allowance still run after the submission is saved.

Submission and decoding follow these rules:

- A lost acknowledgement is resolved with one bounded `sacct` query for the original submission UUID. The backend never queues a replacement.
- Decoding uses the saved copy of the prepared circuit and its original revision, requested output and shots. The returned observation's job is the numeric scheduler ID.
- Each successful result packet records one circuit evolution, independent of shots, ranks and allocated threads.
- Repeated resumes keep one observation and one job.
- If a scheduler command such as `sbatch` is missing, the original `FileNotFoundError` names the command and gives setup guidance. No replacement submission or scheduler retry follows.

At launch, the file check counts:

- one input write and one read of that input by the runner per rank
- the script write
- one shared `max_output_bytes` allowance for the runner's output

Every refresh checks the `max_output_bytes` allowance again before it reads a result file.

`max_buffer_bytes` bounds the arrays of known size in each process, by the host and device formulas of each method in [Memory per process](nwqsim.md#memory-per-process). It excludes additional SDK workspace and whole-process memory. Plan the total allocation across ranks as well as the per-process limit.

## Refresh and cancel

Each refresh makes one `squeue` call, makes one `sacct` call only when the job has left the queue, and reads the runner's output, within its byte limit, if it exists. Missing accounting stays unknown. Job arrays and partial or mismatched rows stay [uncertain](glossary.md#uncertain), because the backend submits one job and not an array. Scheduler state, exit code and visibility of the raw result are separate fields. A refresh reads the same job and never launches another one.

NWQLib decodes and validates the result packet and its files, applies nonzero exit codes and saves each measurement once. A completed allocation without output is not a scientific completion, and an output file is not proof of successful execution.

The result packet and the exit status decide what a refresh records:

- A malformed completed packet, or one from another job, raises an error and can still be refreshed, without counting an evolution.
- A failure packet written by the runner keeps the work it reports.
- A known nonzero exit value or signal prevents a successful result. `provider_status` and the failure keep the original Slurm `ExitCode` pair.
- A valid result from the runner can be saved while accounting is delayed, with the provider status still `unknown`. Such a saved result establishes the runner's output, not the later success of the allocation or its epilogue.
- A completed or cancelled allocation without a visible result packet can still be refreshed, and no execution is counted for it.

Cancellation addresses the original cluster and job once. Only a later refresh confirms its outcome. Cancellation does not return the work already counted. A `scancel` that fails, for example because the job has already finished, does not stop the read of that job, so a visible result is collected before the error is raised. While the job has not ended, a later call sends `scancel` again. An `scancel` interrupted while being sent never causes a second cancellation ([Cancel, close and handle failures](prepared_execution.md#cancel-close-and-handle-failures)).

The outcome depends on the accounting state of the allocation:

| Accounting state | Result packet | What happens |
| --- | --- | --- |
| `BOOT_FAIL`, `DEADLINE`, `FAILED`, `NODE_FAIL`, `OUT_OF_MEMORY`, `PREEMPTED` or `TIMEOUT` | Not visible | `run.wait()` raises `RunFailed` with `stage="recovery"` and `status="uncertain"`. A later `run.resume()` can still collect a packet that appears afterwards. |
| `COMPLETED` | Not visible | The job stays uncertain and `run.wait()` keeps polling, because the file can appear later on a shared file system. |
| An active state, such as `PENDING` or `RUNNING` | | The job carries no failure text. |

`run.wait()` therefore has no default time limit, so pass `timeout=` to bound it.

## Other Perlmutter runners

For another target, replace `nvgpu-sv` in the setup command and set the profile's `executable` to the absolute path of `$NWQ_PREFIX/bin/nwqlib-TARGET`. Each CPU target uses the CPU account, `constraint="cpu"`, `modules=("cpu",)` and no GPU fields. For a small job, select `qos="shared"` on one node and `threads=1` per rank.

| Target | Profile backend | Profile method | Placement |
| --- | --- | --- | --- |
| `cpu-sv` | `CPU` | `SV` | One rank |
| `cpu-dm` | `CPU` | `DM` | One rank |
| `mpi-sv` | `MPI` | `SV` | A power-of-two rank count, at most $2^{q-2}$ for $q$ qubits. Select `mpi_type="cray_shasta"` for a cross-node Cray MPICH launch. |
| `nvgpu-dm` | `NVGPU` | `DM` | Use the single-GPU account, constraint, modules and binding in the quickstart. |

### Distributed NVIDIA statevector counts

Use target `nvgpu-mpi-sv` and load `gpu` and `nvshmem/3.2.5-1` in the preparation shell. Set `modules=("gpu", "nvshmem/3.2.5-1")` and the absolute path of `$NWQ_PREFIX/bin/nwqlib-nvgpu-mpi-sv` in the profile. The installed launcher applies the Cray MPICH and NVSHMEM transport settings after the modules load. The [native build guide](nwqsim.md#building-a-selected-nwq-sim-runner) describes the source and compiler requirements.

On Perlmutter, select `mpi_type="cray_shasta"` in the distributed `SlurmProfile`. This passes `--mpi=cray_shasta` to `srun` so Cray MPICH starts the tasks in one communicator. With the site's default PMIx configuration, two processes on separate nodes each reported rank zero. For the two-node example, use `backend="NVGPU_MPI"`, `method="SV"`, `qos="regular"`, `nodes=2`, `ranks_per_node=1`, `threads=32`, `gpus_per_task=1` and `gpu_bind="closest"`. The ranks used two GPUs. The regular QoS reserved both whole nodes (eight GPUs and 256 logical CPUs), so each elapsed hour cost two GPU node-hours. Use a power-of-two number of ranks with at least five local qubits per rank, which permits at most $2^{q-5}$ ranks for $q$ qubits.

## Frontier AMD HIP profile

```python
from nwqlib.backends import SlurmProfile

frontier = SlurmProfile(
    cluster="frontier", account="YOUR_ALLOCATION", partition="batch",
    walltime="00:05:00", nodes=1, ranks_per_node=1, threads=7,
    gpus_per_task=1, gpu_bind="closest", cpu_bind="cores",
    modules=("YOUR_VERIFIED_COMPILER_MODULE", "YOUR_VERIFIED_ROCM_MODULE"),
    executable="/YOUR_SHARED_PATH/nwqlib-nwqsim",
    backend="AMDGPU", method="SV",
    build_identity="YOUR_QUALIFIED_NWQSIM_SOURCE_COMMIT",
    spool="/YOUR_SHARED_PATH/nwqlib-spool",
)
```

The [Frontier user guide](https://docs.olcf.ornl.gov/systems/frontier_user_guide.html) describes `srun` CPU and GPU placement and the site's allocation requirements. Check the account, partition and modules again before each new site run.

HIP returns only counts through this runner, and exact readouts are rejected. An exact readout is a value that a simulator computes from the state with `shots=None`, without shot sampling and subject to numerical rounding. CPU/MPI uses the MPI/SV runner and the CPU-only allocation described in [Other Perlmutter runners](#other-perlmutter-runners). NWQ-Sim's public state-creation function has no AMD GPU/MPI combination, which the documented checks do not cover. The Frontier profile has offline coverage only.

## What has been checked

The quickstart ran from a fresh Perlmutter installation on December 2, 2026. The setup script built the single-A100 runner from NWQ-Sim `17f5b536`. The submitted four-qubit measurement completed in seven seconds of allocated time, and the collection step in a new Python process returned `0.5`.

All 13 built-in Methods completed small problems on Perlmutter with the CPU/SV runner built from NWQ-Sim `bc7743b`. The 20 Slurm jobs included 128 shots for QSCI and two one-shot adaptive steps for RWPE. The other Methods used exact simulator readouts. Each saved Result passed its numerical comparisons, and all 13 standalone Results reopened in a new Python process. For example, the four QHD grid probabilities agreed with a direct four-dimensional evolution to within $10^{-8}$, and the SPE estimate agreed with an independent reconstruction of its finite-grid threshold crossing.

The following checks measured basis-state populations on December 2, 2026. The entangled circuits put ideal probabilities $3/4$ and $1/4$ on two outcomes. A second circuit converted a relative phase to a deterministic measurement by interference. The outcome indices in the table use $q_0$ as the least significant bit.

| NWQ-Sim target and placement | NWQ-Sim revision | Measurement |
| --- | --- | --- |
| CPU/SV (one rank), MPI/SV (two CPU ranks on one node), NVGPU/SV (one A100) | `bc7743b` | Each four-qubit example returned index 1 in all 32 shots and expectation $+0.5$. |
| CPU/DM (one CPU rank), NVGPU/DM (one A100), both ideal | `d5feff7` | Each four-qubit entangled circuit returned index 2 (87 shots) and 15 (41 shots). Interference gave index 11 in all 32 shots on each target. |
| NVGPU_MPI/SV (two or four nodes, one A100 and one rank per node) | `17f5b536` | Both placements gave index 2 (87 shots) and 99 (41 shots) for the seven-qubit entangled circuit. Interference gave index 67 in all 32 shots at each placement. |

All four distributed Runs reopened with their original jobs and results. Slurm recorded two nodes and eight allocated GPUs for each two-rank job, and four nodes and 16 allocated GPUs for each four-rank job. The steps used one GPU on each node. After the single-A100 NVGPU/SV job left `squeue`, a fresh Python process recovered the original job status from `sacct` and collected the saved result. Offline scheduler tests also cover cancellation, delayed accounting and lost submission acknowledgements.

## Check a new site with one small job {#bounded-later-live-check}

Before larger work on a new site, run one small job by hand:

1. Use a single-rank runner verified on the site, a small runner input that NWQLib has already checked, and finite input, output and buffer limits.
2. Read the generated batch script, then submit it once with `sbatch --parsable job.sh` from its shared result directory.
3. Save the job ID and cluster, refresh that job once, and compare its output with a small reference whose answer you know independently.

The allocation's walltime bounds the scheduled execution, not the time in the queue. See [sbatch](https://slurm.schedmd.com/sbatch.html) and [sacct](https://slurm.schedmd.com/sacct.html) for the command-line behavior.

## Advanced: launcher and transport {#advanced-launcher-and-transport}

`NWQSimSlurmBackend` builds a `SlurmLauncher` from its profile and limits, and the run uses it to call the scheduler. A direct caller of these objects takes over the run's duties described at the end of this section.

`profile.script(submission_id, max_input_bytes=...)` renders a batch script for review without submitting it. The runner receives three arguments: the input JSON, the result JSON and the maximum input bytes. It writes the `nwqlib.nwqsim/3` result and its binary amplitude or probability files.

Construct `SlurmLauncher(profile, max_response_bytes=..., timeout_seconds=...)` with explicit finite limits. Its `SlurmTransport` runs the local command-line arguments without a shell, bounds the combined stdout and stderr, and kills and reaps the local process at the deadline or on overflow. Command errors keep their return code and bounded output. The transport removes inherited `SBATCH_*` and `SRUN_*` variables, because `SBATCH_*` values would override the reviewed script's `#SBATCH` directives and `SRUN_*` values would add `srun` options that the script leaves unset. Killing the local client does not undo a scheduler request that may have been accepted. Offline tests can supply `transport(argv, max_output_bytes=...)` instead.

`launch`, `refresh`, `reconcile` and `cancel` take the run as `run` and check their file writes and each scheduler response (`max_response_bytes`) through `run.check_data` before doing the work.

`launcher.admit(payload, max_input_bytes=...)` reads no run and writes nothing. `launch` runs it before any write to the result directory or scheduler call. `launcher.admit` checks:

- `max_response_bytes >= 12 + len(profile.cluster.encode("ascii"))`
- the rank and GPU request
- the build identity of a non-CPU runner
- the script rendering
- the payload's input byte allowance

The response minimum covers a ten-digit job ID, the separator, the known cluster and one LF in the canonical `sbatch --parsable` output. The normal response limit and the run's data check still apply to every command. Status and accounting responses can need a larger limit.

The job locator that `launch` returns has these fields:

- `instance` is the submission UUID.
- `job_id` is the Slurm job number.
- `cluster` and `account` keep the scheduler routing.

Save the profile with the job locator so that a reopened run uses the same shared result directory.

`launch` creates `<spool>/<submission UUID>` exactly once, writes `input.json` and `job.sh`, and calls `sbatch --parsable`. An acknowledgement failure leaves these files in place and raises the original error. Repeating a launch with that UUID fails before a second scheduler call.

`reconcile` makes one `sacct` query with the original UUID job name and the saved time window. No match or several matches stay unresolved, and there is no automatic retry or resubmission. Slurm job matching is not an exactly-once service.

The launcher neither keeps a run log nor saves an observation. A direct caller must save the submission and its counted work before calling `launch`, then save the returned job locator.
