"""Build the Quantinuum Nexus user tutorial."""

# %% [markdown]
# # Estimate an eigenvalue on the Quantinuum H2 emulator
#
# This example measures six circuits on two qubits to estimate an eigenvalue of a Hamiltonian. Run all cells with the defaults to try the solver on Aer and analyze counts already returned by the Nexus-hosted H2-1LE emulator. The local example takes a few seconds.
#
# Install with `python -m pip install "nwqlib[aer,notebook]"`. The saved local output used Python 3.14.10, Qiskit 2.6.2 and Aer 0.18.4. For your own Nexus run, also install `nwqlib[nexus]` in the kernel environment.
#
# To submit your own circuits, sign in with your Nexus account, select or create a project, then enable submission in Section 3. Section 4 shows how to repeat one of the six measurements.

# %%
## Setup: imports for a local run
import numpy as np
import nwqlib
from nwqlib import Eigenproblem
from nwqlib.algorithms import QCELS

## Problem: the initial state is the eigenvector with energy 0.2
H = np.diag([0.2, 0.7])
initial_state = [1.0, 0.0]
problem = Eigenproblem(A=H)

## NWQLib: plan the measurements and run them on Aer
method = QCELS(initial_state=initial_state, tau=2.0, num_times=2, max_time=5.0)
plan = nwqlib.plan(problem, method=method, shots=2000, seed=11)
local = nwqlib.solve(plan, progress=False)

## Display only: the sampled energy and its reference
print(f"Aer energy {local.eigenvalue:.5f}, exact eigenvalue {np.linalg.eigvalsh(H)[0]:.5f}")

# %% [markdown]
# For your own two-level problem, replace `H` with a Hermitian matrix and `initial_state` with a state having substantial overlap with the eigenstate of interest. A single-exponential fit models one populated energy. With these integer powers, energies separated by $2\pi/\tau$ give identical signals. Choose $\tau$ so the expected energy lies on the intended phase branch.
#
# ## Read the recorded Nexus measurements
#
# For $U=e^{-i\tau H}$ and an initial eigenstate of energy $E$, the signal at power $p$ is $z_p=e^{-ip\tau E}$. For each of three powers, two Hadamard tests measure its real and imaginary parts. Each part is estimated by $(n_0-n_1)/(n_0+n_1)$ from its own circuit's counts.
#
# The six pairs below are the counts returned by H2-1LE for the Hamiltonian and reference state shown above on December 1, 2026. The saved NWQLib Result gave an energy of 0.20048833. Editing the local problem leaves these recorded measurements attached to their original input.

# %%
## Analysis: recover each complex signal from its two pairs of counts
# Rows are powers 0, 1, 2. Within each row: (real zeros, ones), (imaginary zeros, ones).
recorded_counts = np.array([
    [[2000, 0], [1000, 1000]],
    [[1921, 79], [613, 1387]],
    [[1714, 286], [262, 1738]],
])
means = (recorded_counts[:, :, 0] - recorded_counts[:, :, 1]) / recorded_counts.sum(axis=2)
signal = means[:, 0] + 1j * means[:, 1]
recorded_tau = 2.0
powers = np.arange(len(signal))

## Check: fit the recorded phases independently on their unaliased energy interval
# Eliminating the complex amplitude leaves a one-dimensional maximization.
energies = np.linspace(-np.pi / recorded_tau, np.pi / recorded_tau, 20001)
scores = abs(np.exp(1j * recorded_tau * energies[:, None] * powers) @ signal)
grid_energy = energies[np.argmax(scores)]

## Display only: the complex measurements and the independently fitted energy
for power, z in zip(powers, signal):
    print(f"power {power}: {z.real:+.3f} {z.imag:+.3f}i")
print(f"Nexus emulator: {recorded_counts.sum():,} shots. Independent grid fit: {grid_energy:.5f}")

# %% [markdown]
# QCELS fits an amplitude $a$ and energy $E$ to $z_p \simeq a e^{-ip\tau E}$. At each trial energy the best complex amplitude is the mean of $z_p e^{ip\tau E}$ over $p$. The independent check maximizes the magnitude of that mean on a grid. The grid spacing limits the precision of this check. The fit and its elimination of $a$ follow [Ding and Lin (2023)](https://arxiv.org/abs/2211.11973v2), Eqs. (9), (11) and (12), p. 9.
#
# The sampling model treats distinct acquisitions as independent observations. NWQLib uses job and item identifiers to recognize repeated measurements from the same acquisition. Device drift can still correlate separate acquisitions.
#
# ## 1. Save or switch your Nexus login
#
# Run `qnx login` once in a terminal in the environment where qnexus is installed, or select `"login"` in the cell below. Complete the login in Quantinuum's browser window. With the default local configuration qnexus saves its access and refresh tokens under `~/.qnx/auth/` and reuses them in later processes. Leave this cell at `None` when the correct account is already saved.
#
# Select `"switch"` to start a fresh browser login and choose a different account. In your Nexus profile, check which group is marked as the default. That group supplies usage quota. A project is the separate container where Nexus stores circuits, jobs and results. [Quantinuum authentication and quotas](https://docs.quantinuum.com/nexus/trainings/notebooks/basics/auth_quotas.html)

# %%
## Setup: local login is optional and separate from submission
ACCOUNT_ACTION = None  # None, "login" or "switch"
if ACCOUNT_ACTION is not None:
    import qnexus as qnx

    if ACCOUNT_ACTION not in ("login", "switch"):
        raise ValueError('Choose "login", "switch" or None.')
    qnx.login(force=ACCOUNT_ACTION == "switch")

# %% [markdown]
# ## 2. Choose an existing project or create a new one
#
# **Existing project.** Set `PROJECT_ACTION = "existing"` and enter its UUID in `PROJECT_ID`, or enter its exact name in `PROJECT_NAME`. Use the UUID when several visible projects share a name. This path reads the project from your account.
#
# **New project.** Set `PROJECT_ACTION = "create"`, leave `PROJECT_ID` empty and enter a new name. Your local Python process creates the project in your Nexus account and prints its UUID. For a later session, select `"existing"` and use that UUID. Circuit submission is a separate step.

# %%
## Setup: select one project operation
PROJECT_ACTION = None  # None, "existing" or "create"
PROJECT_ID = ""
PROJECT_NAME = ""

## Nexus: look up the selected project or create it once
project = None
if PROJECT_ACTION is not None:
    import qnexus as qnx

    if PROJECT_ACTION == "existing" and bool(PROJECT_ID) != bool(PROJECT_NAME):
        project = qnx.projects.get(id=PROJECT_ID) if PROJECT_ID else qnx.projects.get(name=PROJECT_NAME)
    elif PROJECT_ACTION == "create" and PROJECT_NAME and not PROJECT_ID:
        if next(iter(qnx.projects.get_all(name_exact=[PROJECT_NAME])), None) is not None:
            raise ValueError('A project has this name. Select "existing" or choose a new name.')
        project = qnx.projects.create(name=PROJECT_NAME)
    else:
        raise ValueError('For "existing", supply a name or UUID. For "create", supply a new name only.')
    print(f"Selected project {project.annotations.name}: {project.id}")

# %% [markdown]
# ## 3. Submit or reopen your emulator run
#
# To repeat the recorded workload, keep the original problem at the top, select your Nexus project and set `RUN_NEXUS = True`. This Plan has six settings with 2,000 shots each. The emulator uses Nexus compilation time, simulation time and project storage. The backend requests a zero per-program HQC cap. A physical H2 QPU requires a different device and budget. [Quantinuum Nexus quotas](https://docs.quantinuum.com/nexus/user_guide/concepts/quotas.html)
#
# Choose a new directory for a new Plan or a different project. Rerunning the cell with the same directory reads the saved Run and follows its original jobs. If a wait times out, run the cell again. The Result folder beside the Run can be read offline.

# %%
## Setup: enable submission only after selecting the project
from pathlib import Path
from nwqlib.backends.nexus import NexusBackend
from nwqlib.execution import ExecutionLimits

RUN_NEXUS = False
run_directory = Path.home() / "nwqlib-runs" / "nexus-qcels"

## NWQLib: prepare and submit a new Plan or reopen its saved Run
if RUN_NEXUS:
    if project is None:
        raise ValueError("Select a Nexus project in Section 2 first.")
    backend = NexusBackend(project=str(project.id), device="H2-1LE",
                           max_input_bytes=4_000_000, max_cost_hqc=0)
    limits = ExecutionLimits(max_total_circuits=6, max_total_shots=12_000)
    if run_directory.exists():
        handle = nwqlib.load_run(run_directory, backend=backend, progress=False)
        if handle.plan.content_id != plan.content_id:
            handle.close()
            raise ValueError("This directory holds a different Plan. Choose a new run directory.")
    else:
        prepared = nwqlib.prepare(plan, backend=backend, directory=run_directory, limits=limits, progress=False)
        handle = nwqlib.submit(prepared)
    with handle as run:
        live = run.wait(timeout=300)

    ## NWQLib: save the Result and reopen it without a provider call
    result_directory = run_directory.with_name(run_directory.name + "-result")
    if not result_directory.exists():
        live.save(result_directory)
    restored = nwqlib.load_result(result_directory)
    if restored.content_id != live.content_id:
        raise ValueError("The Result directory belongs to a different result.")
    print(f"H2-1LE energy: {restored.eigenvalue:.5f}")
else:
    print("Live submission is off.")

# %% [markdown]
# ## 4. Add shots to one QCELS query
#
# After Section 3 finishes, set `REPEAT_QUERY` to `True` to repeat the last measurement on H2-1LE. This adds one circuit and 2,000 shots to the six circuits and 12,000 shots already used. The Run needs new total limits of seven circuits and 14,000 shots. The extra measurement uses project resources under the same zero HQC cap.
#
# QCELS recomputes one part of the signal from both count tables, keeps the other five measurements and fits the energy again. [Analyzing the selected data](../docs/run_archives.md#additional-measurements) submits no further jobs. The original estimate remains available.

# %%
REPEAT_QUERY = False
if REPEAT_QUERY and RUN_NEXUS:
    with nwqlib.load_run(run_directory, backend=backend, progress=False) as run:
        original = run.wait()
        source = original.data.observations.chunks[-1]
        run.extend_limits(max_total_circuits=7, max_total_shots=14_000)
        extra = run.measure_extra(source)
        combined = run.analyze(additional=[extra])
    print(f"H2-1LE, {source.experiment}: {source.returned_shots} + {extra.returned_shots} shots")
    print(f"Original energy {original.eigenvalue:.5f}, combined energy {combined.eigenvalue:.5f}")
else:
    print("No additional measurement requested.")

# %% [markdown]
# ## References
#
# - Ding, Z., & Lin, L. (2023). Even Shorter Quantum Circuit for Phase Estimation on Early Fault-Tolerant Quantum Computers with Applications to Ground-State Energy Estimation. PRX Quantum, 4(2), 020331. [arXiv:2211.11973v2](https://arxiv.org/abs/2211.11973v2) [doi:10.1103/PRXQuantum.4.020331](https://doi.org/10.1103/PRXQuantum.4.020331)
