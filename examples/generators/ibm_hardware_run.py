"""Shared IBM hardware workflow: recorded ibm_boston counts reanalyzed, an Aer rehearsal and an optional live run."""

# %% [markdown]
# # From recorded IBM device counts to your own IBM run
#
# This notebook shows how NWQLib runs a [Plan](../docs/glossary.md#plan) on an IBM quantum computer, saves it and returns to it after an interruption.
#
# Its worked example is the lowest energy of an eight-site Hubbard chain from quantum-selected configuration interaction (QSCI, [Kanno et al. (2023)](https://arxiv.org/abs/2302.11320v1)). The chain has hopping coefficient $t=-1$ Ha, on-site repulsion $U=4$ Ha and two electrons of each spin, on 16 qubits. The [QSCI introduction](qsci_active_space_intro.ipynb) explains the method.
#
# **Run All submits nothing to IBM, reads no IBM account and costs nothing.** It analyzes counts that the IBM device `ibm_boston` returned, rehearses the same workflow on the local Aer simulator and leaves the live cells switched off.
#
# Install with `python -m pip install "nwqlib[aer,notebook]"`, or `"nwqlib[aer,notebook,ibm]"` for the optional live run. Keep `ibm_hardware_data.py`, `qsci_design.py` and the `data` folder from the repository's `examples` folder next to the notebook.
#
# A timed run took about 4 s on an Apple M3 Max (Python 3.12.14, Qiskit 2.6.2, Aer 0.18.2). The saved local outputs use Python 3.14.10, Qiskit 2.6.2 and Aer 0.18.4.
#
# > **How to read this notebook.** Each result is labeled **recorded** (returned on 1 December 2026 by `ibm_boston` for the QSCI counts and by `ibm_fez` for the two-site energy), **simulated here** (local Aer) or **live** (your IBM device, only when you switch it on).
# >
# > - Sections 1 and 2: the recorded counts analyzed here, and the same Plan run, saved and reopened on Aer
# > - Section 3: an energy for IBM's Estimator, a particle hopping between two sites, computed here
# > - Section 4: your own problem on Aer and how to add shots after seeing the result
# > - Sections 5 to 7: your IBM account, one optional paid run, and interruptions and what can cost money

# %%
## Setup: import the helpers for the recorded data, next to this notebook
from ibm_hardware_data import (REFERENCE_DETERMINANT_ENERGY_HA, SECTOR_GROUND_ENERGY_HA, boston_hubbard,
                               read_boston_counts)  # next to this notebook

## Problem: the eight-site chain, the QSCI Method of the device run, and the recorded counts
problem, measured_rule = boston_hubbard()                      # 8-site Hubbard chain on 16 qubits
counts, recorded = read_boston_counts(problem.orbital_basis)   # the device's counts, as returned, and the run's metadata

## NWQLib: use the recorded nested solver to compare measured and spin-string candidates on the same counts
spin_string_rule = measured_rule.revise(candidates="spin_strings")
measured = measured_rule.analyze_counts(problem, acquisition=counts)          # on this computer
spin_strings = spin_string_rule.analyze_counts(problem, acquisition=counts)   # the same counts again

## NWQLib: read the recorded shots, and the shots that the two analyses submitted
device_shots = sum(counts.shots(i) for i in range(len(counts.strata)))
new_shots = sum(event.shots for analysis in (measured, spin_strings) for event in analysis.data.trace.events)

## Display only: what was recorded, and the energy of each rule
print(f"Recorded on {recorded['device']}, {recorded['date']}: {recorded['jobs']} jobs, {device_shots:,} shots, "
      f"{recorded['resource_units']:.3f} IBM resource units. Analyzed here with {new_shots} additional shots:")
for rule, selection in (("Measured rule, including spin partners", measured), ("Spin-string rule", spin_strings)):
    print(f"  {rule + ':':<40}E = {selection.eigenvalue:.4f} Ha on {selection.dimension} determinants")
print(f"  {'Exact lowest energy of the sector:':<40}E = {SECTOR_GROUND_ENERGY_HA:.4f} Ha, reference determinant "
      f"{REFERENCE_DETERMINANT_ENERGY_HA:.4f} Ha (computed, not measured)")

# %% jupyter={"source_hidden": true}
# Helpers for tables, one figure, the shots of each setting and the state of a Run, and the imports that the
# visible cells also use. They read records and print, count or plot them, and they call no prepare, submit,
# resume or wait.
## Setup: imports, plot style and the number of sites, which the visible cells also use
from html import escape

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML, display

plt.rcParams.update({"figure.dpi": 110, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
SITES = 8  # alpha orbital k is mode k and beta orbital k is mode 8 + k


## Display only: format values and show tables
def format_value(value, digits=4):
    """Round only the display to ``digits`` significant digits. Calculations keep full precision."""
    if value is None:
        return "not available"
    if isinstance(value, (bool, np.bool_, str)):
        return str(value)
    if isinstance(value, (int, np.integer)) or isinstance(value, (float, np.floating)) and float(value).is_integer():
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        return f"{value:.{digits}g}"
    return str(value)


def show_table(rows, headers, *, digits=4):
    """Display rows of values as an HTML table."""
    body = "".join("<tr>" + "".join('<td style="text-align:left">' + escape(format_value(value, digits)) + "</td>"
                                    for value in row) + "</tr>" for row in rows)
    display(HTML("<table><thead><tr>" + "".join("<th>" + escape(label) + "</th>" for label in headers)
                 + "</tr></thead><tbody>" + body + "</tbody></table>"))


## Setup: read one quantity of a resource estimate
def amount(estimate, metric):
    """The value of one quantity of a resource estimate, or None when the estimate leaves it unknown."""
    fact = estimate.quantity(metric).fact
    return fact.value.numerator if fact.availability == "concrete" else None


## Setup: the shots of each setting, and those with two electrons of each spin
def in_sector(label):
    """True when a measured 16-bit outcome holds two alpha and two beta electrons."""
    return bin(label & (1 << SITES) - 1).count("1") == 2 and bin(label >> SITES).count("1") == 2


def setting_rows(acquisition):
    """Per setting: its name, preparation, shots, shots with two electrons of each spin and distinct outcomes."""
    rows = []
    for index, stratum in enumerate(acquisition.strata):
        words, numbers = acquisition.outcomes(index)
        labels = [int(word[0]) for word in words]
        rows.append((stratum.setting, stratum.preparation, acquisition.shots(index),
                     int(sum(n for label, n in zip(labels, numbers) if in_sector(label))), len(labels)))
    return rows


## Display only: the selection of two analyses of one set of counts, side by side
def rule_rows(first, second, exact):
    """Side-by-side selection records of two analyses of one set of counts."""
    return [
        ("Candidates, reference included", first.pools.eligible, second.pools.eligible),
        ("Final basis: determinants that a shot returned", int(np.sum(first.membership == 0)),
         int(np.sum(second.membership == 0))),
        ("Final basis: spin partners", int(np.sum(first.membership == 1)), int(np.sum(second.membership == 1))),
        ("Final basis: products admitted only by the spin-string rule", int(np.sum(first.membership == 2)),
         int(np.sum(second.membership == 2))),
        ("Final basis, reference included", first.dimension, second.dimension),
        ("E [Ha]", first.eigenvalue, second.eigenvalue),
        ("E − exact [Ha]", first.eigenvalue - exact, second.eigenvalue - exact),
    ]


## Display only: print the state of a Run from its saved records
def run_status(run, *, planned=None, show_folder=True):
    """Print, from the Run's saved records, its jobs, the circuits sent and the work counted against its limits.

    `planned` is the number of circuits the Plan sends in all when it is known before the run, as for the fixed
    settings of the examples. `None` means it is not known, as for a Method that chooses later settings from
    earlier results, and then nothing is said about how many remain.
    """
    submissions = run.trace.submissions
    sent = sum(len(s.items) for s in submissions)
    print(f"Run folder: {run.directory if show_folder else run.directory.name}")
    for number, s in enumerate(submissions, 1):
        job = s.locator.job_id if s.locator is not None else "no job ID recorded"
        provider = f", provider status {s.provider_status}" if s.provider_status else ""
        print(f"  submission {number}: job {job}, {s.status}{provider}")
    completed, pending, uncertain = (run.exposure[key] for key in ("completed", "reserved", "uncertain"))
    print(f"  circuits sent: {sent}{'' if planned is None else f' of {planned}'}. Jobs completed {completed['jobs']}, "
          f"pending {pending['jobs']}, uncertain {uncertain['jobs']}. Shots counted by NWQLib: completed "
          f"{completed['shots']:,}, pending {pending['shots']:,}.")
    managed = [run.exposure[key]["provider_managed_sampling"] for key in ("completed", "reserved", "uncertain")]
    if any(managed):
        print(f"  Attempts whose shots IBM chooses, as for the Estimator: completed {managed[0]}, pending {managed[1]}, "
              f"uncertain {managed[2]}. NWQLib does not count their shots.")
    if run.result is not None:
        print("  The Run is complete and holds its Result.")
    elif planned is None:
        print("  Continuing checks the submitted jobs. The Method can request further circuits within the Run's limits.")
    elif sent < planned:
        print(f"  Circuits still to submit: {planned - sent}. Continuing submits the remaining work within the Run's limits.")
    else:
        print("  Every circuit of the Plan has been sent. Continuing reads the existing jobs and sends no new one.")


## Display only: plot the energy of the two-site trial state against its angle
def show_energy_curve(thetas, energies, chosen, chosen_energy):
    """Plot the exact-readout energy of the two-site trial state against its angle, with the two reference levels."""
    fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
    ax.plot(thetas, energies, "o-", color="#0072B2", markersize=3, label="E(θ), exact readout on Aer")
    ax.axhline(-0.5, color="0.45", linestyle=":", label="Particle on site 1 (θ = 0), −1/2")
    ax.axhline(-np.sqrt(5) / 2, color="#D55E00", linestyle="--", label="Lowest eigenvalue, −√5/2")
    ax.plot([chosen], [chosen_energy], "*", color="#D55E00", markersize=12, label=f"dimer_theta = {chosen:.3f}")
    ax.set(xlabel="θ [rad]", ylabel="E [hopping units]", xlim=(0, np.pi / 2),
           title="Energy of cos θ |10⟩ − sin θ |01⟩, no shots")
    ax.legend(fontsize=8, loc="upper left")
    plt.show()

# %% [markdown]
# ## 1. The recorded run, analyzed here
#
# **What did the device return, and which determinants did each rule select?** This section reads the recorded counts and contacts nothing.
#
# Each setting is one prepared circuit that ran as one IBM Sampler job of 2,000 shots. Classical bit $k$ of a shot reports the occupation of mode $k$, alpha orbital $k$ for $k<8$ and beta orbital $k-8$ otherwise, in the chain's Hückel orbitals. The preparation names recorded with the counts identify the two excitation groups and the AB window in that order.
#
# The two rules admit these determinants:
#
# - The measured rule, `candidates="measured"`, admits every returned determinant with two electrons of each spin and its spin partner, the same determinant with the alpha and beta orbitals exchanged.
# - The spin-string rule, `candidates="spin_strings"`, admits every product of an alpha string and a beta string that some shot contained, including products that no shot returned.
#
# Both rules grow the basis from the reference determinant to 32 determinants by the same [two-state energy gain](../docs/algorithms/qsci_selection.md#selection) and diagonalize the same Hamiltonian.

# %%
## NWQLib: read the shots of each recorded setting
recorded_rows = setting_rows(counts)

## Display only: the shots of each setting
show_table(recorded_rows, ("Setting", "Preparation", "Shots", "Shots with 2 + 2 electrons", "Distinct outcomes"))

## Analysis: recorded shots with two electrons of each spin, and with another number
recorded_inside = sum(row[3] for row in recorded_rows)  # column 3: shots with two electrons of each spin
print(f"Recorded shots with another number of electrons: {device_shots - recorded_inside:,} of {device_shots:,}")

## Display only: what each rule selected from the recorded counts
show_table(rule_rows(measured, spin_strings, SECTOR_GROUND_ENERGY_HA),
           ("Recorded counts, analyzed here", "Measured rule, including spin partners", "Spin-string rule"), digits=5)

# %% [markdown]
# Starting from the specified reference, the two [excitation groups](../docs/algorithms/qsci_guide.md#double-excitation-groups) and the [window ordering](../docs/algorithms/qsci_guide.md#two-window-orbital-mixing) `window_AB` ideally give two electrons of each spin in every shot. The shots counted above that hold another number show that the device departed from the ideal circuits.
#
# Each energy is the lowest eigenvalue of the Hermitian Hamiltonian on its 32 determinants, so it lies at or above the exact energy, and lower is closer. The spin-string rule gives the lower energy for these counts, which does not rank the two rules for other preparations, devices or samples.
#
# Neither result carries an error bound or a confidence interval. NWQLib keeps the returned counts unchanged, and its error budget excludes hardware error and what IBM's software does to a job ([IBM Runtime](../docs/ibm.md)).
#
# ## 2. The same Plan on the local simulator
#
# **Can the whole workflow run, stop and reopen before anything is paid?** This section runs the steps of a live run on the local Aer simulator:
#
# 1. plan
# 2. estimate
# 3. prepare into a [Run](../docs/glossary.md#run) folder
# 4. submit
# 5. close
# 6. reopen
# 7. wait
# 8. save and load the [Result](../docs/glossary.md#result)
#
# It uses the planning configuration of the recorded run, 2,000 shots per setting and seed 105, and samples without noise. Its counts are **simulated here**. The three settings take under a second on the Apple M3 Max named at the top of this notebook.

# %%
## Setup: imports
from pathlib import Path
from tempfile import mkdtemp

import nwqlib
from nwqlib.execution import ExecutionLimits

## NWQLib: plan the recorded configuration, estimate its cost, and set the limits from the estimate
selected = nwqlib.plan(problem, method=measured_rule, shots=recorded["shots_per_setting"], seed=105)  # the Plan
cost = nwqlib.estimate(selected)   # before any circuit exists
settings = amount(cost, "settings")   # fixed settings, one circuit each, known before the run
limits = ExecutionLimits(max_total_circuits=settings, max_total_shots=amount(cost, "shots"))

## Display only: settings, shots and gates of the Plan
print(f"{settings} settings, {amount(cost, 'shots'):,} shots and "
      f"{amount(cost, 'two_qubit'):,} two-qubit gates over all shots, before compilation for a device")

# %%
## NWQLib: prepare the Plan into a new Run folder, on local Aer
rehearsal_dir = Path(mkdtemp(prefix="nwqlib-rehearsal-")) / "hubbard-run"   # a new folder for this Run
prepared = nwqlib.prepare(selected, directory=rehearsal_dir, limits=limits, progress=False)   # local Aer

## NWQLib: submit, record the job IDs and the work counted against the limits, and print the Run's state
with prepared.run as run:
    nwqlib.submit(prepared)   # On Aer all three settings run now. On IBM, submit returns once a job is queued.
    first_jobs = [s.locator.job_id for s in run.trace.submissions]
    first_exposure = run.exposure
    run_status(run, planned=settings, show_folder=False)

## NWQLib: reopen the closed Run, as after a kernel restart, and read its saved Result
# Reopening reads the folder and contacts nothing.
with nwqlib.load_run(rehearsal_dir, progress=False) as run:
    rehearsed = run.wait()   # the saved Result of the completed Run, without measuring again
    same_jobs = [s.locator.job_id for s in run.trace.submissions] == first_jobs
    same_work = run.exposure == first_exposure

## Display only: job IDs and counted work after reopening
print(f"Reopened: the same {len(first_jobs)} job IDs {same_jobs}, counted work unchanged {same_work}")

# %% [markdown]
# A Result is saved once, in a folder of its own. Running a cell again must not report a save that did not happen. The function below therefore saves into a new folder. For an existing folder, it checks that the folder holds this very Result, or stops without writing.
#
# A reanalysis of the same Run with other analysis options has the same Plan and Run but is another Result, so the check compares the Results themselves. The live run of Section 6 uses the function too.

# %%
## Setup: save a Result in a new folder, or confirm that the folder already holds it
def save_result_once(result, folder):
    """Save `result` in a new `folder`, or confirm that `folder` already holds this same Result."""
    if not folder.exists():
        result.save(folder)
        return f"saved in {folder.name}"
    try:
        saved = nwqlib.load_result(folder)
    except (OSError, ValueError) as error:
        raise FileExistsError(f"{folder} exists and holds no saved Result. Nothing was written.") from error
    if saved.content_id != result.content_id:
        raise FileExistsError(f"{folder} holds another Result, from another Plan, Run or analysis. Nothing was "
                              "written. Move that folder or choose another one.")
    return f"already in {folder.name}, the same Result"


## NWQLib: save the Result, run the same save again, and reload the saved Result
result_dir = rehearsal_dir.parent / "hubbard-result"
first_save_message = save_result_once(rehearsed, result_dir)
print("Result", first_save_message)
repeated_save_message = save_result_once(rehearsed, result_dir)
print("Running the save again:", repeated_save_message)
restored = nwqlib.load_result(result_dir)   # needs no backend and contacts nothing

## Display only: the reloaded energy
print(f"Saved Result reloaded: E = {restored.eigenvalue:.4f} Ha, equal {restored.eigenvalue == rehearsed.eigenvalue}")

# %% [markdown]
# The job IDs above identify the local Aer runs. On IBM the same fields hold your job IDs, and `run.exposure` counts the jobs, circuits and shots that the Run has sent or set aside against its limits. The job IDs and `run.exposure` stay the same after reopening, because reopening sends nothing.
#
# **Does the device's energy differ from a noise-free sample of the same Plan?** The spin-string rule analyzes the simulated counts too, and the table sets both runs side by side.

# %%
## NWQLib: analyze the simulated counts with the spin-string rule
rehearsed_strings = spin_string_rule.analyze_counts(problem, acquisition=rehearsed.acquisition)

## Check: exact lowest energy of the sector
exact = SECTOR_GROUND_ENERGY_HA

## Analysis: simulated shots with two electrons of each spin
rehearsed_inside = sum(row[3] for row in setting_rows(rehearsed.acquisition))

## Display only: the recorded and the simulated run side by side
show_table([
    (f"Recorded on {recorded['device']}", recorded_inside, measured.pools.eligible, measured.eigenvalue - exact,
     spin_strings.pools.eligible, spin_strings.eigenvalue - exact),
    ("Simulated here, Aer without noise", rehearsed_inside,
     rehearsed.pools.eligible, rehearsed.eigenvalue - exact,
     rehearsed_strings.pools.eligible, rehearsed_strings.eigenvalue - exact),
], ("Same Plan, 3 × 2,000 shots", "Shots with 2 + 2 electrons", "Measured rule: candidates",
    "Measured rule: E − exact [Ha]", "Spin-string rule: candidates", "Spin-string rule: E − exact [Ha]"))

# %% [markdown]
# The two runs share the Plan, the caps and the analysis, and differ in what produced the counts.
#
# Both are single finite samples. Another seed of the noise-free simulation gives other counts and other energies, so the difference between the rows mixes sampling variation with the departures of the device from the ideal circuits. The difference is not a measurement of the effect of noise on the energy.
#
# ## 3. An energy for IBM's Estimator: one particle on two sites
#
# **How much energy does a particle gain by spreading over two sites, and what would one Estimator job measure?** IBM's Estimator returns the expectation value of a whole observable from one job, here the energy of one prepared state.
#
# Everything in this section runs on this computer without shots. The Plan at its end is the one that `LIVE = "estimator"` sends in Section 6.
#
# Two qubits hold one particle, qubit $q_1$ for site 1 and qubit $q_0$ for site 0, and a ket $|q_1q_0\rangle$ lists them in that order. In units of the hopping energy the Hamiltonian is
#
# $$H=\tfrac12(XX+YY)+\tfrac14(ZI-IZ),$$
#
# with Pauli labels in Qiskit's order, the left letter acting on $q_1$. The first term moves the particle between the sites with amplitude +1. The second lowers $|10\rangle$, the particle on site 1, by 1/2 and raises $|01\rangle$ by 1/2.
#
# On these two states $H$ is the matrix
#
# $$\begin{pmatrix}-1/2&1\\1&1/2\end{pmatrix}$$
#
# with eigenvalues $\pm\sqrt5/2$. The trial state is
#
# $$\psi(\theta)=\cos\theta\,|10\rangle-\sin\theta\,|01\rangle$$
#
# and its energy is
#
# $$E(\theta)=-\tfrac12\cos2\theta-\sin2\theta$$
#
# Because the hopping amplitude is positive, the lower state has opposite signs on the two sites, hence the minus sign in $\psi$. The particle localized on site 1, $\theta=0$, has $E=-1/2$. The minimum over $\theta$ is $-\sqrt5/2\approx-1.118$, at
#
# $$\theta^*=\tfrac12\arctan 2\approx0.554$$
#
# The cell evaluates $E(\theta)$ with NWQLib's exact readout on Aer, which computes the expectation from the state without shot sampling, subject to numerical rounding. The grid shows how the energy varies with the angle. The cell sets the live angle to the analytic minimizer of $E(\theta)$ and reports its energy alongside the grid minimum.
#
# `dimer_theta` is the angle the paid run would use. Any value in $[0,\pi/2]$ works.

# %%
## Setup: imports
from math import atan2, sqrt

from nwqlib.algorithms import ExpectationMethod
from nwqlib.operators import ingest_pauli

## NWQLib: the two-site Hamiltonian as Pauli terms, in units of the hopping energy
dimer_H = ingest_pauli((("XX", 0.5), ("YY", 0.5), ("ZI", 0.25), ("IZ", -0.25)), num_qubits=2)


## Setup: the trial state, and its energy by exact readout on Aer
def dimer_state(theta):
    """cos(theta)|10> - sin(theta)|01>, as the amplitudes of |00>, |01>, |10> and |11>."""
    return [0.0, -np.sin(theta), np.cos(theta), 0.0]


def exact_energy(theta, observable=dimer_H):
    """<observable> in dimer_state(theta), by exact readout on Aer: no shots, numerical rounding only."""
    return nwqlib.solve(nwqlib.Expectation(state=dimer_state(theta), observable=observable),
                        method=ExpectationMethod(), progress=False).value


## NWQLib: energy on a grid of angles, by exact readout
grid = np.linspace(0.0, np.pi / 2, 31)
grid_energies = np.array([exact_energy(theta) for theta in grid])

## Problem: the angle for the live run
dimer_theta = atan2(2, 1) / 2   # the default minimizes this model's energy

## NWQLib: energies of the trial and localized states, including the trial energy contributions
chosen_angle_energy = exact_energy(dimer_theta)
hopping = exact_energy(dimer_theta, ingest_pauli((("XX", 0.5), ("YY", 0.5)), num_qubits=2))
onsite = exact_energy(dimer_theta, ingest_pauli((("ZI", 0.25), ("IZ", -0.25)), num_qubits=2))
localized_energy = exact_energy(0.0)

## Display only: compare the localized state, grid minimum and chosen angle
print(f"Localized on site 1, theta = 0:  E = {localized_energy:+.4f}   (expected -1/2)")
print(f"Grid minimum E = {grid_energies.min():+.4f} at theta = {grid[np.argmin(grid_energies)]:.4f}")
print(f"Chosen theta = {dimer_theta:.4f}, E = {chosen_angle_energy:+.4f}")
print(f"At dimer_theta: hopping part {hopping:+.4f}, on-site part {onsite:+.4f}")
show_energy_curve(grid, grid_energies, dimer_theta, chosen_angle_energy)

# %% [markdown]
# The on-site part alone cannot go below $-1/2$ for any state, so energies below $-1/2$ come from the hopping part, which needs a coherent superposition of the two sites. A state with no coherence between the sites, such as a mixture of $|10\rangle$ and $|01\rangle$, stays at or above $-1/2$.
#
# **What does the paid Plan request?** The Plan below asks IBM's Estimator for $\langle H\rangle$ in $\psi(\theta)$ at $\theta=$ `dimer_theta`, at target precision 0.05. NWQLib submits one circuit and its observable in a single Estimator request (one PUB). IBM chooses the measurements and shots, so the raw shot count in the NWQLib Plan is zero.
#
# IBM reports the uncertainty of its estimate in `stds`. Its interpretation depends on the Estimator options, and it gives no bound on the total deviation from the ideal energy. See [IBM's explanation of Estimator uncertainty](https://quantum.cloud.ibm.com/docs/en/guides/estimator-input-output).
#
# The Estimator measures the Pauli terms in separate bases, so its value is not variational and can lie below $-\sqrt5/2$ through sampling or readout error. The Plan needs the IBM backend, because the local Aer simulator does not accept this output.

# %%
## NWQLib: plan the Estimator request at precision 0.05, with a limit of one circuit
dimer_plan = nwqlib.plan(nwqlib.Expectation(state=dimer_state(dimer_theta), observable=dimer_H),
                         method=ExpectationMethod(estimate_precision=0.05), seed=105)
dimer_limits = ExecutionLimits(max_total_circuits=1)

## NWQLib: estimate the raw shots counted by the Plan
dimer_estimate = nwqlib.estimate(dimer_plan)

## Check: ideal energy at the angle used to build this Plan
dimer_exact = -0.5 * np.cos(2 * dimer_theta) - np.sin(2 * dimer_theta)

## Display only: the Estimator setting, its precision, the raw shots and the exact value
print(f"{len(dimer_plan.experiments)} Estimator setting, precision {dimer_plan.method.estimate_precision}, "
      f"raw shots counted by NWQLib {amount(dimer_estimate, 'shots')}. Exact value "
      f"{dimer_exact:.4f}, localized state -0.5000.")

# %% [markdown]
# **What did one job on a device return?** This Plan ran once on the IBM device `ibm_fez` on 1 December 2026, as one Estimator job, at the angle $\theta^*$. The cell below holds what that job returned as plain numbers, **recorded**, together with that angle and the exact energy there, so the comparison stays the same when you change `dimer_theta`.

# %%
## Setup: what the ibm_fez job returned, as recorded numbers
recorded_dimer = dict(device="ibm_fez", date="2026-12-01", jobs=1, resource_units=0.033610,
                      theta=0.5535743588970452, exact=-sqrt(5) / 2,   # the job's angle theta* and E(theta*)
                      value=-0.9600000000000001, standard_error=0.02791448996489099)

## Check: difference from the exact energy at the job's angle
recorded_difference = recorded_dimer["value"] - recorded_dimer["exact"]

## Display only: the recorded value against the exact energy and against -1/2
print(f"Recorded on {recorded_dimer['device']}, {recorded_dimer['date']}: {recorded_dimer['jobs']} Estimator job, "
      f"{recorded_dimer['resource_units']:.4f} IBM resource units, theta = {recorded_dimer['theta']:.4f}")
print(f"  E = {recorded_dimer['value']:.3f}, IBM's standard error {recorded_dimer['standard_error']:.3f}")
print(f"  E - exact at that angle = {recorded_difference:+.3f}, "
      f"{recorded_difference / recorded_dimer['standard_error']:.1f} reported standard errors")
print(f"  E - (-1/2) = {recorded_dimer['value'] + 0.5:+.3f}, against the lowest energy of a state without coherence")

# %% [markdown]
# At the job's angle the recorded energy lies +0.158 above the exact $-\sqrt5/2$, which is 5.7 times the standard error IBM reported. This comparison measures the discrepancy for one job. It does not establish a systematic bias or identify its cause.
#
# The recorded energy also lies below $-1/2$, the lowest energy that the ideal model allows for any state without coherence between the sites. That comparison describes the observed number.
#
# With the device's bias unknown, the comparison with $-1/2$ does not certify coherence on the device. One value at one angle on one device and date gives neither the device's energy landscape nor its best angle.
#
# ## 4. The same workflow with your own problem
#
# You can run this section on its own. The first cell takes a [Problem](../docs/glossary.md#problem), a [Method](../docs/glossary.md#method) and a shot count. The next cell repeats one measurement for the example below.
#
# The example estimates $\langle Z\rangle$ in the state $\cos\theta\,|0\rangle+\sin\theta\,|1\rangle$ on Aer. Its exact value is $\cos 2\theta$. For another problem, copy the first cell to the end of Section 4 and replace `my_problem`, `my_method` and `my_shots` in the copy. The copy defines the Plan used by `LIVE = "my_plan"` in Section 6.
#
# - **Input.** A Problem and a Method that `nwqlib.plan` accepts.
# - **Limits.** `nwqlib.estimate(my_plan)` gives the settings and shots before anything runs, and `my_limits` takes them as limits. When the estimate leaves a number unknown or zero, set that limit yourself. This happens for a Method that chooses later settings from earlier results, and for IBM's Estimator, which chooses its own shots.
#
#   These numbers count circuits and shots, not jobs or IBM usage, because one job can carry many circuits.
# - **Output.** `my_result.value` is the estimated expectation value, here from `my_shots` sampled shots without noise. Another Method returns its own output, which its guide describes.
# - **On a device.** Set `LIVE = "my_plan"` in Section 6 and run the notebook from the top. The template cell below comes before the live cells, so they send the `my_plan` that it has just defined from your current problem.
#
#   The live cells print NWQLib's summary of the Result. `live_setup` sends only `max_execution_time` as an IBM option, so add there any option your Method needs.

# %%
## Setup: imports
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import nwqlib
from nwqlib.algorithms import ExpectationMethod
from nwqlib.execution import ExecutionLimits

## Problem: your angle and number of shots
my_theta, my_shots = np.pi / 8, 4000

## NWQLib: your Problem and Method, the Plan and its cost estimate
my_problem = nwqlib.Expectation(state=[np.cos(my_theta), np.sin(my_theta)], observable=[[1.0, 0.0], [0.0, -1.0]])
my_method = ExpectationMethod()
my_plan = nwqlib.plan(my_problem, method=my_method, shots=my_shots, seed=7)
my_cost = nwqlib.estimate(my_plan)

## NWQLib: limits from the estimate
def estimated_limit(metric):
    fact = my_cost.quantity(metric).fact
    if fact.availability == "concrete":
        return fact.value.numerator or None
    return None


my_limits = ExecutionLimits(max_total_circuits=estimated_limit("settings"), max_total_shots=estimated_limit("shots"))

## NWQLib: prepare the Plan into a new Run folder
my_dir = Path(mkdtemp(prefix="nwqlib-my-run-")) / "my-run"
my_prepared = nwqlib.prepare(my_plan, directory=my_dir, limits=my_limits, progress=False)

## NWQLib: submit inside the open Run
with my_prepared.run as my_run:
    nwqlib.submit(my_prepared)

## NWQLib: reopen the Run and wait for its Result
with nwqlib.load_run(my_dir, progress=False) as my_run:
    my_result = my_run.wait()

print(my_result)

# %% [markdown]
# ### Measure the same setting again on Aer
#
# The first estimate used the entire budget of one circuit and 4,000 shots. To see how another 4,000 shots affect $\langle Z\rangle$, reopen the same Run and raise its **total** limits to two circuits and 8,000 shots. The example has one measurement setting, so its only count table identifies what to repeat.
#
# `measure_extra` runs the circuit again. Only `analyze(additional=[extra])` combines the two tables. It uses the shots each table returned and leaves the original Result unchanged. The example uses the local simulator. Repeating a measurement on an IBM device would submit a new job and could incur a charge.

# %%
my_exact = float(np.cos(2 * my_theta))
print(f"Exact <Z> = cos(2 theta) = {my_exact:.4f}")
with nwqlib.load_run(my_dir, progress=False) as my_run:
    base = my_run.wait()
    source, = base.data.observations.chunks
    my_run.extend_limits(max_total_circuits=2, max_total_shots=2 * my_shots)
    extra = my_run.measure_extra(source)
    combined = my_run.analyze(additional=[extra])

print(f"Aer, original {source.returned_shots:,} shots: <Z> = {base.value:.4f}")
print(f"Aer, combined {source.returned_shots + extra.returned_shots:,} shots: <Z> = {combined.value:.4f}")

# %% [markdown]
# A larger sample need not give an estimate closer to the exact value on any one run. If you choose the sample size after inspecting the outcomes, a fixed-sample confidence interval may lose its stated coverage. The [guide to additional measurements](../docs/run_archives.md#additional-measurements) explains how to select measurements and recover their counts. This example uses raw counts. Section 3's Estimator returns an estimate and a standard error instead.
#
# ## 5. Your IBM account
#
# **How does the live run find your account without this notebook seeing your key?** The live run of Section 6 reads an IBM account that you saved beforehand on your own computer. Run Section 6 only with your own account.
#
# Save the account once in a terminal Python session, not in a notebook cell, so that no output keeps it. The block below is a template and does not run here. Replace each placeholder in capitals with your own values.
#
# ```python
# from getpass import getpass
# from qiskit_ibm_runtime import QiskitRuntimeService
#
# QiskitRuntimeService.save_account(
#     channel="ibm_quantum_platform",
#     token=getpass("IBM Cloud API key: "),   # typed, not shown or stored in your shell history
#     instance="crn:v1:bluemix:public:quantum-computing:REGION:a/ACCOUNT-ID:INSTANCE-ID::",   # placeholder
#     name="MY-PROFILE",                       # placeholder: the name you pass as ACCOUNT_NAME
# )
# ```
#
# - **Instance.** Copy the full CRN of your instance from the Instances page of IBM Quantum Platform.
#
#   The SDK also accepts an instance's display name, but NWQLib compares the instance that IBM records for each job with the literal text of `instance`, and a display name does not match the CRN. The live cells therefore stop before contacting IBM unless `INSTANCE` starts with `crn:`.
# - **Where the key goes.** The SDK writes the profile to `~/.qiskit/qiskit-ibm.json` in plain text. Use it on a computer you trust and restrict the file, for example with `chmod 600 ~/.qiskit/qiskit-ibm.json`.
#
#   `QiskitRuntimeService.saved_accounts()` and `active_account()` return the key in their values, so a notebook output of them shows it. To see which profiles you have, `sorted(QiskitRuntimeService.saved_accounts())` lists the names only.
# - **New key.** Replace a key in three steps:
#     1. Create the new key at IBM.
#     2. Save it under the same `name` with `overwrite=True` and the same `channel` and `instance`, because the new entry replaces the whole old one.
#     3. Delete the old key at IBM.
#
#   A Run started with that profile name continues with the new key.
# - **Another profile or instance.** A different profile, instance, device or option set is a different backend, so start its work in a new `RUN_DIR`. An existing Run reopens only with its original device, instance, profile name and options, and with a key that may read its jobs.
# - **Key for one session only.** Instead of a saved profile, use `ACCOUNT_NAME = None` and set the key in this process with `os.environ["NWQLIB_IBM_RUNTIME_TOKEN"] = getpass("IBM Cloud API key: ")`.
#
#   Choose before the first submission. The Run records which of the two you chose, so a Run started with the session key continues only with it, and a Run started with a profile only with that profile.
#
# IBM's page [Save your login credentials](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/save-credentials) describes the account options. Your own Run folders, saved Results and executed live cells contain your instance CRN, profile name and job IDs, so check them before you share them.
#
# ## 6. Your own run on an IBM device
#
# **What does a live run send, and what can it cost?** Choose at most one example for each run folder. Your usage depends on your device, queue and IBM pricing plan, so the recorded values below describe those runs and are not a quote.
#
# - `LIVE = "sampler"` submits all three circuits from Section 2 in one Sampler job because each requests 2,000 shots (6,000 total). Each circuit returns its own counts. The counts analyzed in Section 1 came from three jobs on `ibm_boston` on 1 December 2026, which used 0.111 IBM resource units in total.
# - `LIVE = "estimator"` sends `dimer_plan` of Section 3, the two-site energy at `dimer_theta`, as one Estimator job at precision 0.05. It uses IBM's resilience level 0, so no error mitigation. On `ibm_fez` on 1 December 2026 it used 1 job and 0.0336 IBM resource units and gave the value of Section 3.
#
#   NWQLib counts no raw shots for it, so `max_total_shots` does not limit it. The one-circuit limit and `max_execution_time` do.
# - `LIVE = "my_plan"` sends `my_plan`, your own problem from Section 4, which a run from the top defines before it reaches the live cells.
#
# The table describes the Sampler and Estimator examples. For `my_plan`, the Method determines which circuits can be submitted together and whether later circuits depend on earlier results.
#
# | Step | Call | Contacts IBM | Starts a job |
# | --- | --- | --- | --- |
# | Connection | `IBMRuntimeBackend(...)` | No, and it reads no key | No |
# | Plan and estimate | `nwqlib.plan`, `nwqlib.estimate` | No | No |
# | Prepare | `nwqlib.prepare(..., directory=RUN_DIR)` | Yes. It reads your account, opens the device, compiles the first setting on this computer and saves it | No |
# | Submit | `nwqlib.submit(prepared)` | Sends all three Sampler circuits together, or the single Estimator circuit | Yes, one |
# | Reopen | `nwqlib.load_run(RUN_DIR, backend=...)` | No | No |
# | Continue after submission | `run.wait(timeout=...)` or `run.resume()` | Checks the submitted job and reads its results when ready | No |
#
# If the job is still queued or running after `WAIT_SECONDS`, `run.wait` raises `TimeoutError` and the cell prints its status. Run that cell again later to collect the same job from the saved Run.
#
# `MAX_EXECUTION_TIME` sets IBM's execution time limit per job. For the Sampler, the example's 20-second limit covers all three circuits together. The recorded three-job run did not measure how long the grouped job takes. The Run's limits restrict the circuits and shots that the Run sends in total.

# %%
## Setup: choose a workflow, IBM account, device and execution limits
LIVE = None   # None sends nothing. "sampler", "estimator" or "my_plan" sends that one Plan and bills your account.
DEVICE = "YOUR-IBM-DEVICE"              # placeholder: a device your instance can use
INSTANCE = "YOUR-FULL-INSTANCE-CRN"     # placeholder: the full CRN, starting with crn:v1:
ACCOUNT_NAME = "YOUR-SAVED-PROFILE"     # placeholder: your saved profile, or None for NWQLIB_IBM_RUNTIME_TOKEN
RUN_DIR = Path.home() / "nwqlib-runs" / f"ibm-{LIVE}"   # keep it, so that the next run of this cell finds the Run here
MAX_EXECUTION_TIME = 20                 # seconds per IBM job, shared by all circuits in that job
WAIT_SECONDS = 900                      # how long the cell that continues the Run waits before it returns

# %% [markdown]
# Both live cells call the two functions below with the values above as they are when the cell runs:
#
# - `live_setup` builds the IBM connection, the Plan, its limits and, when it is known before the run, the number of circuits the Plan sends.
# - `check_saved_plan` stops before anything is sent when `RUN_DIR` holds a Run of another Plan, for example after `LIVE` changed or a cell raised an exception.
#
# Neither function sends anything or reads an account. A reopened Run whose jobs are still queued continues with those jobs and is never sent again.

# %%
## Setup: the IBM connection, Plan, limits and circuit total that LIVE selects, checked before anything is sent
def live_setup():
    """Return the IBM connection, the Plan, its limits and its circuit total (or None) that LIVE selects."""
    import json

    from nwqlib.backends import IBMRuntimeBackend

    if any(str(value).startswith("YOUR-") for value in (DEVICE, INSTANCE, ACCOUNT_NAME)):
        raise ValueError("Replace the placeholders DEVICE, INSTANCE and ACCOUNT_NAME with your own values.")
    if not INSTANCE.startswith("crn:"):
        raise ValueError("INSTANCE must be the full CRN from the Instances page of IBM Quantum Platform.")
    options = {"max_execution_time": MAX_EXECUTION_TIME}
    if LIVE == "sampler":
        plan, plan_limits, circuits = selected, limits, settings   # the Plan rehearsed in Section 2
    elif LIVE == "estimator":
        plan, plan_limits, circuits = dimer_plan, dimer_limits, 1  # the Plan of Section 3, one Estimator circuit
        options["resilience_level"] = 0                            # an Estimator option: no error mitigation
    elif LIVE == "my_plan":
        if "my_plan" not in globals():
            raise NameError("Run the cell of Section 4 first. It defines my_plan and my_limits.")
        plan, plan_limits, circuits = my_plan, my_limits, None     # your Plan, total not assumed
    else:
        raise ValueError('LIVE must be None, "sampler", "estimator" or "my_plan".')
    connection = IBMRuntimeBackend(device=DEVICE, instance=INSTANCE, account_name=ACCOUNT_NAME,
                                   options_json=json.dumps(options))
    return connection, plan, plan_limits, circuits


## Setup: stop before anything is sent when RUN_DIR holds a Run of another Plan
def check_saved_plan(run, plan):
    """Refuse a reopened Run whose saved Plan is not `plan`, before anything is sent."""
    if run.plan.content_id != plan.content_id:
        raise ValueError(f"{run.directory} holds a Run of another Plan than LIVE = {LIVE!r} selects. This cell sent "
                         "nothing. Restore the values the Run was started with, or choose a new RUN_DIR.")

# %% [markdown]
# The cell below starts the Run when `RUN_DIR` does not exist and reopens it when it does, so running it again sends no second copy of a job.
#
# **After a kernel restart**, for example on another day, rebuild the Plans and helpers before you continue:
#
# 1. Run the cells above Section 5 again, which send nothing to IBM. Keep any value you changed there, such as `dimer_theta` or your problem in Section 4, as it was when the Run started.
# 2. Run this section from the cell that sets `LIVE` on, with `LIVE`, `DEVICE`, `INSTANCE`, `ACCOUNT_NAME`, `RUN_DIR` and `MAX_EXECUTION_TIME` as they were when the Run started.
#
# The cell below then reopens the Run. The cell that continues the Run reads its known jobs and sends no new job for a setting already sent.

# %%
## NWQLib: start the live Run, or reopen it when RUN_DIR already holds it
if LIVE is None:
    print("Live mode is off. This cell sent nothing, read no account and created no folder.")
else:
    backend, live_plan, live_limits, live_circuits = live_setup()
    if (RUN_DIR / "run.json").exists():
        # Reopen the saved Run and print its state.
        with nwqlib.load_run(RUN_DIR, backend=backend) as live_run:   # the saved Run, nothing sent
            check_saved_plan(live_run, live_plan)
            run_status(live_run, planned=live_circuits)
    elif RUN_DIR.exists():
        # Stop at a folder that holds no saved Run.
        raise FileExistsError(f"{RUN_DIR} exists but holds no saved Run. This cell sent nothing and left the folder "
                              "as it is. The folder cannot show whether an earlier attempt sent a job, so check your "
                              "job list at IBM before you start new work in another RUN_DIR.")
    else:
        # Save the Run before submitting to IBM.
        prepared = nwqlib.prepare(live_plan, backend=backend, directory=RUN_DIR, limits=live_limits)
        with prepared.run as live_run:
            nwqlib.submit(prepared)   # starts paid execution on IBM
            run_status(live_run, planned=live_circuits)

# %% [markdown]
# The next cell reopens the Run, reads the submitted job and saves its Result. If the wait times out, run the cell again to check the same job. If the kernel stopped before submission, continuing can submit the pending work.

# %%
## NWQLib: continue the live Run, wait for it, and save and report its Result
if LIVE is None:
    print("Live mode is off. Nothing to continue.")
else:
    from nwqlib.execution import RunFailed

    backend, live_plan, live_limits, live_circuits = live_setup()
    if not (RUN_DIR / "run.json").exists():
        raise FileNotFoundError(f"{RUN_DIR} holds no saved Run. This cell sent nothing. Run the cell that starts the "
                                "Run first.")

    # Reopen the Run and wait for its Result.
    live_result = None
    with nwqlib.load_run(RUN_DIR, backend=backend) as live_run:   # the saved Run, nothing sent
        check_saved_plan(live_run, live_plan)
        try:
            live_result = live_run.wait(timeout=WAIT_SECONDS)
        except TimeoutError:
            print(f"Still queued or running after {WAIT_SECONDS} s. Run this cell again later, also on another day.")
        except RunFailed as failure:
            print(f"The Run stopped at {failure.stage} with status {failure.status}. Nothing was sent again. "
                  "Section 7 describes what to do.")
        run_status(live_run, planned=live_circuits)

    # Save the Result once, then report it for the Plan that LIVE selects.
    if live_result is not None:
        live_result_dir = RUN_DIR.with_name(RUN_DIR.name + "-result")
        print(f"Result {save_result_once(live_result, live_result_dir)}: {live_result_dir}. "
              "Open it later with nwqlib.load_result, without IBM.")
        if LIVE == "sampler":   # the QSCI Plan of Section 2, so its counts can be analyzed by both rules
            live_strings = spin_string_rule.analyze_counts(problem, acquisition=live_result.acquisition)
            print(f"Live: measured rule E = {live_result.eigenvalue:.4f} Ha, spin-string rule "
                  f"E = {live_strings.eigenvalue:.4f} Ha, exact {SECTOR_GROUND_ENERGY_HA:.4f} Ha")
        elif LIVE == "estimator":   # the two-site Plan of Section 3
            estimate = live_result.provider_output_estimates[0]
            value, error, ideal = estimate["value"], estimate["standard_error"], exact_energy(dimer_theta)
            print(f"Live: E = {value:.4f}, E - (-1/2) {value + 0.5:+.4f}. At the current dimer_theta = "
                  f"{dimer_theta:.4f}: exact {ideal:.4f}, E - exact {value - ideal:+.4f}")
            print(f"IBM's reported standard error {error:.4f}" if error is not None
                  else f"IBM reported no standard error: {estimate['uncertainty_unavailable']}")
        else:   # your Plan: NWQLib's summary of its Result, read for your Method's output
            print(live_result)

# %% [markdown]
# ## 7. Interruptions, reopening and what can cost money
#
# **Where does each interruption leave the Run, and what brings it back?** The saved folder identifies the jobs that continuing the Run can collect. Continuing starts a job only for work that has yet to be submitted.
#
# | Situation | What the folder holds | Way back | New job |
# | --- | --- | --- | --- |
# | `prepare` failed, for example on a wrong profile name or device | A Run with nothing sent | Correct the values and use a new `RUN_DIR`, because the folder keeps the configuration it was created with | No |
# | The kernel stopped after `prepare`, before `submit` | A Run whose first setting is prepared and unsent | Rebuild the Plans as Section 6 describes, then run both live cells. The first reopens the Run and the second submits the pending work | One job for the three Sampler circuits, or one for the Estimator circuit |
# | `submit` was interrupted after sending | A submission whose job ID may be missing | Continue. NWQLib asks IBM for the job by the tag it carries and never sends it again. See the note below the table | No |
# | `wait` reached its timeout after submission | A queued or running job | Run the cell that continues the Run again later to collect that job | No for the Sampler and Estimator examples |
# | A job failed or was cancelled | The failure, its counted work and any completed settings | `RunFailed` reports it. Running the Plan again needs a new `RUN_DIR` | Only in that new Run |
# | `RUN_DIR` exists but holds no Run | Another folder, or a Run whose creation stopped before saving it | Both live cells stop before contacting IBM and leave the folder as it is. The folder cannot show whether an earlier attempt sent a job, so check your job list at IBM, then choose another `RUN_DIR` | Not from these cells |
# | `RUN_DIR` holds a Run of another Plan, for example after `LIVE` changed | That Run with its own Plan | Both live cells stop before sending anything. Restore the values it was started with, or choose a new `RUN_DIR` | No |
# | The Result folder exists | A saved Result | The cell that continues the Run checks that the folder holds this same Result, and otherwise stops without writing | No |
# | Device, instance, profile or options changed | The Run with its original configuration | `load_run` refuses and names the saved configuration. Restore the original values, or start new work in a new `RUN_DIR` | Only in that new Run |
# | The Run is complete | The Run and its Result | The cell that continues the Run returns the saved Result. `nwqlib.load_result` opens a saved Result without IBM | No |
#
# **`submit` interrupted after sending.** If IBM finds no job with the submission's tag, the submission stays uncertain, so check your job list at IBM before you start a new Run.
#
# [Continue an interrupted run](../docs/run_archives.md) describes these rules for every backend. [IBM Runtime](../docs/ibm.md) describes retries and cancellation. The saved output below is from the local Aer rehearsal. It shows a Run reopened before submission, with all three circuits still unsent, and the error from opening a folder without a Run.

# %%
## NWQLib: prepare a Run on Aer and close it before submit, as a stopped kernel would
stopped_dir = rehearsal_dir.parent / "stopped-after-prepare"
stopped_prepared = nwqlib.prepare(selected, directory=stopped_dir, limits=limits, progress=False)
stopped_prepared.run.close()   # the kernel stops here, before submit

## NWQLib: reopen the stopped Run without continuing it, print its state and count its submissions
with nwqlib.load_run(stopped_dir, progress=False) as stopped:   # reopened, and not continued
    run_status(stopped, planned=settings, show_folder=False)
    stopped_sent = len(stopped.trace.submissions)

## NWQLib: try to open a Result folder as a Run, and print the error
try:
    nwqlib.load_run(result_dir, progress=False)   # a Result folder is not a Run folder
except FileNotFoundError as error:
    print(f"A folder without a Run: {type(error).__name__}, no {Path(error.filename).name}")

# %% [markdown]
# ## References
#
# Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.
#
# - Kanno, K., Kohda, M., Imai, R., Koh, S., Mitarai, K., Mizukami, W., & Nakagawa, Y. O. (2023). Quantum-Selected Configuration Interaction: classical diagonalization of Hamiltonians in subspaces selected by quantum computers. [arXiv:2302.11320v1](https://arxiv.org/abs/2302.11320v1)
