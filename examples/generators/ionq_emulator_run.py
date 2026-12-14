"""Build the IonQ noise-model simulator tutorial."""

# %% [markdown]
# # Measure a two-qubit energy on IonQ's Forte 1 noise-model simulator
#
# A single circuit measures both qubits of $|01\rangle$ to estimate the energy of $H=0.25\,Z_1+0.75\,Z_0$. Qubit 0 is in state 1, so the exact energy is $0.25-0.75=-0.5$.
#
# **Run All works offline.** It analyzes 64 shots returned by IonQ's cloud simulator on December 2, 2026, with the `forte-1` noise model. Section 3 shows how to measure your own two-qubit state with a direct IonQ account.
#
# Install with `python -m pip install "nwqlib[ionq,notebook]"`. Run All takes about 3 s, and the saved output used Python 3.14.10 and Qiskit 2.6.2.
#
# > **How to read this notebook.** Each result is labelled **recorded** (returned by IonQ's cloud simulator with the `forte-1` noise model on 2 December 2026) or **live** (your own run, only when you switch it on).
# >
# > - Section 1: the order of the qubits in a count, and what the noise-model simulator is
# > - Section 2: your IonQ API key
# > - Sections 3 and 4: run your Plan, reopen the Result or add 64 shots

# %%
import nwqlib
from nwqlib.algorithms import ExpectationMethod
from nwqlib.operators import ingest_pauli

## Problem: H in the state |01>, amplitudes of |00>, |01>, |10>, |11>. A label's rightmost letter acts on qubit 0
terms = {"ZI": 0.25, "IZ": 0.75}
problem = nwqlib.Expectation(state=[0.0, 1.0, 0.0, 0.0], observable=ingest_pauli(list(terms.items()), num_qubits=2))

## NWQLib: one circuit that measures both qubits, 64 shots
plan = nwqlib.plan(problem, method=ExpectationMethod(), shots=64, seed=105)

## Recorded: counts that IonQ's simulator returned for this Plan, keys with qubit 0 rightmost
recorded_counts, recorded_value = {"00": 0, "01": 64, "10": 0, "11": 0}, -0.5  # value: NWQLib's saved Result

## Analysis: each Z reads +1 for a measured 0 and -1 for a 1, and the energy averages the outcomes over the shots
def outcome_energy(key, coefficients=terms):
    z1, z0 = (1 - 2 * int(bit) for bit in key)
    return coefficients["ZI"] * z1 + coefficients["IZ"] * z0

def energy(counts, exchanged=False, *, coefficients=terms):
    total = sum(outcome_energy(key[::-1] if exchanged else key, coefficients) * n for key, n in counts.items())
    return total / sum(counts.values())

## Display only: the energy of all shots, then each outcome and its energy
print(f"Recorded, 64 shots: E = {energy(recorded_counts):+.4f}, NWQLib's saved Result {recorded_value:+.4f}, exact -0.5000")
print(f"E - exact = {energy(recorded_counts) + 0.5:+.4f}. Read with the qubits exchanged: E = {energy(recorded_counts, True):+.4f}")
for key, count in recorded_counts.items():
    print(f"Outcome {key}, IonQ output_all key {key[::-1]}: {count:2d} shots, energy {outcome_energy(key):+.2f}")

# %% [markdown]
# Each shot contributes $0.25\,z_1+0.75\,z_0$, with $z_q=+1$ for outcome 0 and $-1$ for outcome 1. All 64 recorded shots gave `01`, so their mean equals the exact energy. Exchanging the qubits changes the sign because their $Z$ coefficients differ.
#
# ## 1. The order of the qubits, and the simulator
#
# A Pauli label is read right to left, so `ZI` acts with Z on qubit 1. This notebook writes a count key as Qiskit and NWQLib do, with classical bit 0 rightmost. Here bit 0 holds the measurement of qubit 0, so `01` means that qubit 0 read 1. IonQ's `output_all` histogram writes qubit 0 leftmost, so the same outcome appears there as `10`. This order was checked on IonQ's cloud simulator, not on a QPU.
#
# IonQ runs a classical simulation with an approximate model of Forte 1 errors, sampling one outcome per shot. The simulation is free for direct IonQ accounts. A job submitted to `qpu.forte-1` uses the physical device and its pricing. [IonQ noise models and their accuracy](https://docs.ionq.com/features/simulation-with-noise-models)
#
# - The simulator compiles a circuit written in abstract gates, as NWQLib sends it by default, to IonQ's native gates and optimizes it as for a QPU.
# - It applies no debiasing.
# - A simulation with a Forte model takes at most 29 qubits.
#
# IonQ chooses a seed for each new job. Repeating these 64 shots can give different counts.
#
# ## 2. Your IonQ API key
#
# Create an API key on the API Keys page of IonQ Quantum Cloud. Each key belongs to one project, and the jobs submitted with it count against that project's budget ([Managing API keys](https://docs.ionq.com/guides/managing-api-keys)). NWQLib reads it from the environment variable `NWQLIB_IONQ_API_KEY` only when the live cell submits or retrieves a job, and it never saves the key. Set `KEY_SOURCE` in Section 3 to one of these:
#
# - `"environment"`, the default. Set `NWQLIB_IONQ_API_KEY` in the shell that starts Jupyter.
# - `"prompt"`. The live cell asks for the key with `getpass` and keeps it in this Python process only.
# - `"keychain"`, on macOS. Save the key once in a terminal. The command asks for the key, so it never appears in your shell history:
#
# ```bash
# security add-generic-password -a "$USER" -s NWQLIB_IONQ_API_KEY -U -w
# ```
#
# To switch to another key, run the same command again with the new key, because `-U` replaces the saved one, or choose `"prompt"` for this session. Finish a Run with the key that started it before you switch. The cell reports only whether a key was found and from which source.
#
# ## 3. Measure your own state or reopen a saved Result
#
# - `ACTION = "run"` runs your Plan on the cloud simulator with a limit of one circuit and 64 shots. Rerunning the cell continues the saved Run. NWQLib follows an acknowledged job by its original ID. If the Run had only reached preparation, it still needs to submit its circuit.
# - `ACTION = "reopen"` reads the Result that a completed run saved beside `RUN_DIR`, without a key or a request.
#
# To repeat the recorded problem, keep the inputs below. To try another, set the four normalized amplitudes in the order $|00\rangle, |01\rangle, |10\rangle, |11\rangle$, choose real coefficients for `ZI` and `IZ`, and use a fresh run directory. Both terms are diagonal, so one joint measurement gives the energy. The exact comparison weights each outcome energy by the squared magnitude of its amplitude.

# %%
## Setup: choose one action. None keeps Run All offline
from pathlib import Path

## Your problem: edit these inputs to prepare a different state or weight the Z terms differently
my_state = [0.0, 1.0, 0.0, 0.0]
my_terms = {"ZI": 0.25, "IZ": 0.75}
my_problem = nwqlib.Expectation(state=my_state, observable=ingest_pauli(list(my_terms.items()), num_qubits=2))
my_plan = nwqlib.plan(my_problem, method=ExpectationMethod(), shots=64, seed=105)
my_exact = sum(abs(a)**2 * outcome_energy(format(i, "02b"), my_terms) for i, a in enumerate(my_state))

## Cloud configuration: select an action and the directory for your Run
ACTION = None  # None, "run" or "reopen"
KEY_SOURCE = "environment"  # where "run" finds your key: "environment", "prompt" or "keychain"
DEVICE, NOISE_MODEL = "simulator", "forte-1"  # IonQ's cloud simulator with its Forte 1 noise model
RUN_DIR = Path.home() / "nwqlib-runs" / "ionq-forte-1-energy"
RESULT_DIR = RUN_DIR.with_name(RUN_DIR.name + "-result")
WAIT_SECONDS = 300

# %%
## Setup: put your API key in this process's environment, only for ACTION = "run"
import os

restored = None
if ACTION not in (None, "run", "reopen"):
    raise ValueError('ACTION must be None, "run" or "reopen".')
if ACTION == "run":
    if KEY_SOURCE == "prompt":
        from getpass import getpass

        os.environ["NWQLIB_IONQ_API_KEY"] = getpass("IonQ API key: ")
    elif KEY_SOURCE == "keychain":
        import subprocess
        from getpass import getuser

        os.environ["NWQLIB_IONQ_API_KEY"] = subprocess.run(
            ["security", "find-generic-password", "-a", getuser(), "-s", "NWQLIB_IONQ_API_KEY", "-w"],
            capture_output=True, text=True, check=True).stdout.strip()
    elif KEY_SOURCE != "environment":
        raise ValueError('KEY_SOURCE must be "environment", "prompt" or "keychain".')
    if not os.environ.get("NWQLIB_IONQ_API_KEY"):
        raise ValueError(f"No IonQ API key found ({KEY_SOURCE}). Section 2 shows how to provide one.")
    print(f"IonQ API key found ({KEY_SOURCE}).")

## NWQLib: submit the Plan once, or reopen your saved Run and follow its job
if ACTION == "run":
    from nwqlib.backends.ionq import IonQBackend
    from nwqlib.execution import ExecutionLimits

    if DEVICE != "simulator":
        raise ValueError("This notebook submits only to IonQ's cloud simulator. A QPU job can be charged to your "
                         "account. Start one from the IonQ guide.")
    backend = IonQBackend(device=DEVICE, noise_model=NOISE_MODEL, max_input_bytes=1_000_000,
                          max_response_bytes=1_000_000)
    if (RUN_DIR / "run.json").exists():
        handle = nwqlib.load_run(RUN_DIR, backend=backend, progress=False)
        if handle.plan.content_id != my_plan.content_id:
            handle.close()
            raise ValueError(f"{RUN_DIR} holds a Run of another Plan. Choose a new RUN_DIR.")
        print(f"Continuing the saved Run in {RUN_DIR}.")
    elif RUN_DIR.exists():
        raise FileExistsError(f"{RUN_DIR} exists but holds no Run. Nothing was submitted. Choose a new RUN_DIR.")
    else:
        limits = ExecutionLimits(max_total_circuits=1, max_total_shots=64)
        print(f"Submitting one circuit of {my_plan.shots} shots to IonQ's cloud simulator, "
              f"noise model {NOISE_MODEL}.")
        handle = nwqlib.submit(nwqlib.prepare(my_plan, backend=backend, directory=RUN_DIR, limits=limits,
                                              progress=False))
        print(f"Submitted now. The Run is saved in {RUN_DIR}.")
    with handle as run:
        try:
            live = run.wait(timeout=WAIT_SECONDS)
        except TimeoutError:
            live = None
            print(f"Still queued or running after {WAIT_SECONDS} s. Run this cell again to follow the same job.")
    if live is not None and not RESULT_DIR.exists():
        live.save(RESULT_DIR)

## NWQLib: read your saved Result, without a key or a request
if ACTION == "reopen" or (ACTION == "run" and live is not None):
    if not RESULT_DIR.exists():
        raise FileNotFoundError(f'No saved Result in {RESULT_DIR}. Run the cell with ACTION = "run" first.')
    restored = nwqlib.load_result(RESULT_DIR)
    if restored.plan.content_id != my_plan.content_id or (ACTION == "run" and restored.content_id != live.content_id):
        raise ValueError(f"{RESULT_DIR} holds another Result. Choose a new RUN_DIR.")
    (chunk,) = restored.data.observations.chunks
    histogram = chunk.histogram()
    live_counts = {format(index, "02b"): int(count) for index, count in zip(histogram.index_list(), histogram.weights)}

    ## Display only: your counts and energy, beside the exact value
    source = "Saved Result" if ACTION == "reopen" else "Live"
    print(f"{source}, {sum(live_counts.values())} shots: counts {live_counts}, E = {restored.value:+.4f}, "
          f"from the counts {energy(live_counts, coefficients=my_terms):+.4f}, exact {my_exact:+.4f}")
elif ACTION is None:
    print("Live mode is off. Nothing was submitted and no key was read.")

# %% [markdown]
# ## 4. Add 64 shots on the IonQ simulator
#
# After Section 3 finishes with `ACTION = "run"`, set `ADD_SHOTS` to `True` here to submit one more circuit to the simulator. The first 64 shots used the original budget. Raising the totals to two circuits and 128 shots allows one more measurement in that Run.
#
# `measure_extra` returns the second count table. The [additional analysis](../docs/run_archives.md#additional-measurements) uses both tables and leaves the Result saved in Section 3 unchanged. An extra measurement can give the same energy, especially for this computational basis state.

# %%
ADD_SHOTS = False
if ADD_SHOTS and ACTION == "run" and live is not None:
    with nwqlib.load_run(RUN_DIR, backend=backend, progress=False) as run:
        original = run.wait()
        source, = original.data.observations.chunks
        run.extend_limits(max_total_circuits=2, max_total_shots=128)
        extra = run.measure_extra(source)
        combined = run.analyze(additional=[extra])
    print(f"IonQ, original {source.returned_shots} shots: E = {original.value:+.4f}")
    print(f"IonQ, combined {source.returned_shots + extra.returned_shots} shots: E = {combined.value:+.4f}")
else:
    print("No additional measurement requested.")
