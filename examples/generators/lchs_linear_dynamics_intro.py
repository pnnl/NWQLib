# %% [markdown]
# # Non-unitary dynamics with LCHS: a pulse carried and spread by a flow
#
# A dye pulse circulates in a closed channel, carried by the flow and spread by diffusion. On 8 grid points, its concentration solves the linear ODE $du/dt=-Au$. This notebook computes $u(T)$ with NWQLib's Linear Combination of Hamiltonian Simulation (LCHS) on a quantum circuit and checks it against `scipy.linalg.expm`.
#
# Install with `python -m pip install "nwqlib[aer,notebook,tensor]"`. Add `scikit_tt`, which is not on PyPI, with `python -m pip install "scikit_tt @ git+https://github.com/PGelss/scikit_tt.git"`. To work on NWQLib itself, run `python -m pip install -e ".[aer,notebook,tensor]"` in a clone of the repository instead of the first command.
#
# The notebook simulates at most 12 qubits. Its result card reports the run time and the resources of the executed plan. The full notebook took 31 s in the recorded run with Python 3.12.14, Qiskit 2.6.0 and Aer 0.18.0 on macOS arm64.
#
# > **How to read this notebook.** The next cells solve the channel and show the answer with its cost.
# >
# > - Sections 1 to 5: will it run, what it costs, how accurate, how large, what it assumes
# > - Section 6: your own $A$, $u(0)$ and source $b$
# > - Section 7 and Go deeper A to D: what NWQLib adds, the method in detail
# > - Go deeper E: a norm estimated from random pairs of evolutions, for a decaying atom
# > - Appendix A and B: the full resource estimate and a saved result

# %%
## Setup: imports
from time import perf_counter

import numpy as np

from nwqlib import LinearDynamics, plan, solve
from nwqlib.algorithms.lchs import LCHS, Trotter

## Problem: channel, pulse, final time and Trotter steps
POINTS = 8           # grid points around the channel, log2(POINTS) = 3 system qubits
SPEED = 1.0          # channel lengths per unit time, so one time unit is one trip around the channel
DIFFUSIVITY = 0.01   # channel lengths squared per unit time. Péclet number 100, so transport dominates.
PULSE_WIDTH = 0.15   # 1/e half-width of the initial pulse, channel lengths
FINAL_TIME = 0.25    # a quarter trip, in which the pulse moves two grid points
TROTTER_STEPS = 8    # product-formula steps per Hamiltonian evolution (Section 3)

## Problem: the operator A and the initial pulse u0
# Upwind transport and central diffusion on a ring of POINTS grid points give du/dt = -A u.
h = 1.0 / POINTS
shift = np.roll(np.eye(POINTS), 1, axis=0)  # moves every value one grid point downstream
A = SPEED * (np.eye(POINTS) - shift) / h - DIFFUSIVITY * (shift + shift.T - 2 * np.eye(POINTS)) / h**2
x = np.arange(POINTS) * h
u0 = np.exp(-((x - 0.25) / PULSE_WIDTH) ** 2)

## NWQLib: plan and solve the channel, timed
started = perf_counter()
problem = LinearDynamics(A=A, initial_state=u0, time=FINAL_TIME)
# plan selects the kernel, the quadrature and the circuit, and runs nothing.
selected = plan(problem, method=LCHS(ham_evo=Trotter(steps=TROTTER_STEPS)), seed=7)
result = solve(selected, progress=False)  # builds and simulates the circuit
seconds = perf_counter() - started
u = np.asarray(result.solution)           # u(T) with its physical norm and phase

# %% jupyter={"source_hidden": true}
# Helpers for tables, figures, the result card and the counts of an estimate. The display helpers format
# values read from the records passed to them. No helper calls plan or solve.
## Setup: imports and plot style, which the visible cells also use
from html import escape

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML, display

plt.rcParams.update({"figure.dpi": 110, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


## Display only: format numbers and byte counts, and show tables
def format_value(value, digits=3):
    """Round only the display to ``digits`` significant digits. Calculations keep full precision."""
    if value is None:
        return "not available"
    if isinstance(value, (bool, np.bool_, str)):
        return str(value)
    if isinstance(value, (int, np.integer)) or isinstance(value, (float, np.floating)) and float(value).is_integer():
        return f"{int(value):,}"  # counts, including those that estimates return as floats
    if isinstance(value, (float, np.floating)):
        return f"{value:.{digits}g}"
    if isinstance(value, (tuple, list)):
        return ", ".join(format_value(item, digits) for item in value)
    return str(value)


def format_bytes(count):
    """Show a byte count in bytes and in kilobytes or megabytes."""
    if count >= 1e6:
        return f"{count:,} bytes ({count / 1e6:.3g} MB)"
    return f"{count:,} bytes" + (f" ({count / 1e3:.3g} kB)" if count >= 1e3 else "")


def show_table(rows, headers=("Quantity", "Value", "Meaning"), *, digits=3, details=None):
    """Display rows of computed quantities as a table, optionally collapsed under a summary line."""
    body = "".join("<tr>" + "".join('<td style="text-align:left">' + escape(format_value(value, digits)) + "</td>"
                                    for value in row) + "</tr>" for row in rows)
    table = ("<table><thead><tr>" + "".join("<th>" + escape(label) + "</th>" for label in headers)
             + "</tr></thead><tbody>" + body + "</tbody></table>")
    if details is not None:
        table = "<details><summary>" + escape(details) + "</summary>" + table + "</details>"
    display(HTML(table))


## Setup: read one count or byte total of an estimate
def quantity(estimate_result, metric, **where):
    """Read one concrete count or byte total of an estimate."""
    return estimate_result.quantity(metric, **where).fact.value.numerator


## Display only: the result card with its text, plot and steps
def show_card(result, reference, initial, predicted, seconds):
    """Show the result card: the answer against the reference, the quantum and classical cost, the plot and the steps."""
    rec, u = result.plan.reconstruction, np.asarray(result.solution)
    error = np.linalg.norm(u - reference) / np.linalg.norm(reference)
    qubits = len(rec.success_bits) + len(rec.system_bits)
    target = result.data.receipts[0].target.name
    shots = quantity(predicted, "shots")
    display(HTML(
        f"<p><strong>Result.</strong> LCHS computed the concentration at T = {result.plan.problem.time:g} on a "
        f"{qubits}-qubit circuit. It agrees with <code>scipy.linalg.expm</code> to a relative error of {error:.2%}. "
        f"The circuit ran on the <code>{target}</code> simulator, with exact readout of all {len(u)} amplitudes. "
        f"<code>result.solution</code> is the physical u(T) with its norm and phase, not a unit vector. The norm of "
        f"u(T) is {np.linalg.norm(u) / np.linalg.norm(initial):.0%} of the initial norm after diffusion.</p>"
        f"<p><strong>Cost.</strong> Quantum: {qubits} qubits, "
        f"{quantity(predicted, 'cx'):,} CX gates predicted before building, "
        f"{'no shots (exact readout)' if shots == 0 else f'{shots:,} shots'}. Classical: "
        f"{format_bytes(quantity(predicted, 'known_memory', location='host'))} of arrays counted before the run, "
        f"circuit construction work {result.data.trace.construction_work_reserved:,} units counted by the run, "
        f"{seconds:.1f} s on this computer.</p>"))
    grid = np.arange(len(u)) / len(u)
    fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
    ax.plot(grid, initial, ":", color="0.5", label="Initial pulse")
    ax.plot(grid, reference, "o-", color="#E69F00", label="scipy.linalg.expm")
    ax.plot(grid, u.real, "x--", color="#0072B2", label="LCHS, exact simulator readout")
    ax.set(xlabel="Position around the channel", ylabel="Concentration",
           title=f"Concentration at T = {result.plan.problem.time:g}")
    ax.legend(fontsize=9)
    plt.show()
    steps = (
        "Split A into its dissipative Hermitian part L = (A + A<sup>†</sup>)/2 and the transport part iH, and checked "
        "that L is positive semidefinite, the condition of the LCHS identity.",
        'Chose the kernel of <a href="https://arxiv.org/abs/2312.03916v2">An et al. (2026)</a> and a Gauss quadrature '
        f"of {rec.physical_branches} nodes k<sub>j</sub> "
        f"for the default tolerance {result.plan.method.approx_tol:g}, and computed the coefficients "
        f"c<sub>j</sub> and the sum of their magnitudes α = {format_value(rec.coefficient_l1_norm)}.",
        f"Built the {qubits}-qubit circuit, in which {len(rec.success_bits)} address qubits select one of the "
        f"{rec.physical_branches} evolutions e<sup>−i(k<sub>j</sub>L+H)T</sup>, each from "
        f"{result.plan.method.ham_evo.steps} product-formula steps, and simulated it on the Aer statevector simulator.",
        "Kept the outcome in which the address qubits signal success and restored the scale α‖u(0)‖.",
    )
    display(HTML("<p><strong>What NWQLib did for you.</strong></p><ol>"
                 + "".join(f"<li>{step}</li>" for step in steps) + "</ol>"))

# %%
## Setup: imports
from scipy.linalg import expm

from nwqlib import estimate
from nwqlib.resources import ResourceContext

## Check: classical reference with scipy.linalg.expm
reference = expm(-FINAL_TIME * A) @ u0  # the classical answer, used only for comparison

## NWQLib: predict the counts from the resource formulas, with no circuit built
predicted = estimate(selected, context=ResourceContext(basis="cx"))

## Display only: the result card
show_card(result, reference, u0, predicted, seconds)

# %% [markdown]
# **Your own dynamics.** Section 6 has a template cell for any small dense $A$, initial state and constant source, within the limits listed next to it.
#
# ## 1. Will it run?
#
# **`plan` decides whether your equation fits before anything is built, and a refusal names the limit to change.**
#
# - **Equation and sign.** NWQLib solves $du/dt=-Au+b$. For an equation written $du/dt=Mu+b$, pass `A = -M`.
# - **Dissipation.** LCHS needs the Hermitian part $(A+A^\dagger)/2$ to be positive semidefinite. When it is not, NWQLib adds a multiple $sI$ of the identity that makes it so, and multiplies the answer by the growth factor $e^{sT}$.
# - **Input.** The input is a square NumPy array $A$ with real or complex entries, an initial state and an optional constant source. A time-dependent $A$ or $b$ is not implemented ([Supply inputs](../docs/inputs.md)). When it runs as a circuit, LCHS also accepts these forms of $A$, which are never expanded into a matrix:
#
#     - a Pauli sum, as in Go deeper E,
#     - a periodic band operator,
#     - its Hermitian parts given separately,
#     - a block-encoding circuit you supply,
#     - a `PeriodicStencil`, a periodic finite-difference operator on $2^q$ grid points given by its mass, diffusion and potential coefficients.
# - **Size.** The circuit has $\lceil\log_2n\rceil$ system qubits for $n$ unknowns, plus an address register that indexes every evolution. `plan` reports the width before anything runs.
# - **Output.** `result.solution` is the physical $u(T)$, that is, the solution in the problem's own scale and units. It is available from exact readout, in which the simulator computes the amplitudes without shot sampling, subject to numerical rounding. Finite-shot runs return one requested quantity instead ([LCHS guide](../docs/algorithms/lchs_guide.md)).
#
# Planning checks the work of each stage against a limit set on `LCHS`. Work is a nominal measure of classical computation that NWQLib derives from the problem sizes by formula ([work units](../docs/glossary.md#work-units)). Its units combine estimates of arithmetic and of circuit construction, and they are neither a uniform count of scalar operations nor a time.
#
# The composite Gauss quadrature of this channel first completes a scalar search for its number of panels and points per panel. It then checks the work of that search and of building the chosen rule before it forms the node arrays.
#
# The cell sets the quadrature work limit to 10,000 units, below what this channel needs. Planning refuses with a `ValueError` that names `max_quadrature_work` and the amount, and the second half of the cell plans again with that amount.

# %%
## NWQLib: plan with a quadrature work limit too small for the channel, and print the refusal
started = perf_counter()
try:
    plan(problem, method=LCHS(ham_evo=Trotter(steps=TROTTER_STEPS),
                              max_quadrature_work=10_000), seed=7)
except ValueError as refusal:
    print(f"Refused after {(perf_counter() - started) * 1e3:.1f} ms, before any circuit existed:\n{refusal}")

## NWQLib: plan again with the amount that the refusal names
remedied = plan(problem, method=LCHS(ham_evo=Trotter(steps=TROTTER_STEPS),
                                     max_quadrature_work=11_513), seed=7)

## Display only: the accepted plan beside the plan of the result card
show_table([
    ("Quadrature work limit", remedied.method.max_quadrature_work, "The amount the refusal named"),
    ("Nodes k_j", remedied.reconstruction.physical_branches, "The same quadrature as the card"),
    ("Qubits", len(remedied.reconstruction.success_bits) + len(remedied.reconstruction.system_bits),
     "Reported by plan, before building"),
    ("Same choices as the card's plan", remedied.reconstruction.content_id == selected.reconstruction.content_id,
     "Identical nodes, coefficients and circuit choice"),
], headers=("After raising max_quadrature_work", "Value", "Meaning"))

# %% [markdown]
# ## 2. What it costs
#
# **`estimate` predicts the quantum cost before the circuit exists, and the run records the classical cost.** Quantum cost means qubits, gates and shots, and classical cost means memory, work and time on this computer.
#
# Three functions are involved:
#
# - `estimate` adds up a gate-count formula for each block of the construction that `plan` chose, without building a circuit.
# - `prepare` builds the circuit without running it.
# - `inspect_resources` compiles a copy of the circuit with Qiskit.

# %%
## Setup: imports
from nwqlib import prepare

## NWQLib: read the plan's record, build the circuit without running it, and compile a copy with Qiskit
rec = selected.reconstruction
prepared = prepare(selected, progress=False)
with prepared.run:  # the prepared Run holds the circuit until the block ends
    compiled = prepared.inspect_resources(
        transpile_options={"basis_gates": ["cx", "u"], "optimization_level": 1, "seed_transpiler": 7})

## NWQLib: read the predicted CX count from the estimate
# quantity, one of the hidden helpers, reads predicted.quantity(metric).fact.value.numerator, the count as an
# exact integer.
predicted_cx = quantity(predicted, "cx")

## Display only: predicted and compiled quantum cost
show_table([
    ("Qubits", quantity(predicted, "logical_width", location="logical_device"), compiled["num_qubits"]),
    # .interpretation says how to read a predicted value: exact, upper_bound, estimate, conditional or unavailable.
    ("CX gates", f"{predicted_cx:,} ({predicted.quantity('cx').interpretation})", compiled["operations"].get("cx", 0)),
    ("Shots", quantity(predicted, "shots"), "None: exact readout"),
    ("Single-qubit gates", "not predicted", compiled["operations"].get("u", 0)),
    ("Depth", "not predicted", compiled["depth"]),
    ("T gates", "not predicted", "Not in the cx and u basis"),
], headers=("Quantum cost", "Predicted by estimate", "Compiled circuit"))
print(f"Compiled CX / predicted CX = {compiled['operations'].get('cx', 0) / predicted_cx:.3f} "
      f"(Qiskit optimization level 1).")

# %%
## NWQLib: read the run's record of its classical cost
trace = result.data.trace

## Display only: classical cost before and during the run
show_table([
    ("Memory of the arrays counted before the run", format_bytes(quantity(predicted, "known_memory", location="host")),
     "Not measured"),
    ("Total classical memory", "Not predicted: a classical workspace of the construction has no byte count", "Not measured"),
    ("Circuit construction [work units]", quantity(predicted, "construction_work"),
     trace.construction_work_reserved),
    ("Stored run data", "Not predicted", format_bytes(trace.data_bytes)),
    ("Time on this computer", "Not predicted", f"{seconds:.2f} s for plan and solve, "
     f"{sum(event.timing.seconds for event in trace.events):.3f} s of it in the simulator call"),
], headers=("Classical cost", "Before the run", "Measured or recorded by the run"))

# %% [markdown]
# - **Memory.** `estimate` counts the bytes of the arrays whose size it knows. A classical workspace of the construction has no byte count, so the total stays unknown.
# - **Work.** `estimate` bounds the work counted once for each distinct circuit definition. The run records that contribution plus the work counted for each use of a definition in circuit construction. For the default channel, the two contributions are equal, giving a recorded total twice the estimate.
# - **Gates.** Nearly all CX gates belong to SELECT, which applies one controlled evolution per node. Go deeper C compares uniform grids, on which SELECT needs one controlled evolution per address bit.
# - **Not estimated:** physical qubits, error correction, run time on hardware and price.
#
# ## 3. How accurate?
#
# **The error is measured against `scipy.linalg.expm` and set beside the bounds the [Plan](../docs/glossary.md#plan) states.** Each row says which kind of number it is: measured against reference, upper bound, or unavailable with its reason.
#
# Two approximations add up. The **kernel and quadrature** (Go deeper A) replace an integral by a finite sum, and the **product formula** approximates each evolution. The cell evaluates the same finite sum classically with exact matrix exponentials, which isolates the error of the kernel and quadrature.

# %%
## Setup: imports
from nwqlib.algorithms.lchs import LCHSVerification

## NWQLib: evaluate the same finite sum classically, with exact matrix exponentials
exact_sum = solve(problem, method=LCHS(ham_evo="dense_exact"), execution="classical",
                  progress=False)

## Check: relative errors of the circuit result and of the finite sum against the reference
relative_error = np.linalg.norm(u - reference) / np.linalg.norm(reference)
quadrature_error = np.linalg.norm(np.asarray(exact_sum.solution) - reference) / np.linalg.norm(reference)

## NWQLib: verify against expm, and read the Plan's error terms and pruning bound and the run's roundoff
_, facts = result.verify(checks=LCHSVerification(reference="expm", metric="relative_l2"))
# term.fact.fact is the fact of one error term of the Plan: its bound, or the reason it is unavailable.
terms = {term.name: term.fact.fact for term in selected.error_model.terms}
pruning = next(item.fact.value.value for item in selected.facts if item.fact.quantity == "trotter_pruning")
# result.data.receipts[0] is the preparation record of the simulated circuit. Its state_error() returns
# (bound, None), or (None, reason) when no roundoff bound is available.
roundoff, roundoff_reason = result.data.receipts[0].state_error()

## Analysis: success probability from α and the solution norm
success = (np.linalg.norm(u) / (rec.coefficient_l1_norm * np.linalg.norm(u0))) ** 2

## Check: absolute errors against the reference, and the total amount of dye in both solutions
absolute_error = np.linalg.norm(u - reference)
finite_sum_absolute_error = quadrature_error * np.linalg.norm(reference)
dye_totals = (h * u.sum().real, h * reference.sum())

## Display only: accuracy table with the kind of each number
show_table([
    ("Relative error ‖u − u_ref‖ / ‖u_ref‖", relative_error, "Measured against reference"),
    # facts[0].fact.value.value reads the relative error that result.verify measured.
    ("The same, from result.verify", facts[0].fact.value.value, "Measured against reference by NWQLib's check"),
    ("Absolute error ‖u − u_ref‖", absolute_error, "Measured against reference"),
    ("Absolute error of the finite sum", finite_sum_absolute_error,
     "Measured against reference. Exact exponentials, evaluated classically: kernel and quadrature only"),
    # terms[name].value.value reads the bound of one error term.
    ("Kernel truncation error", terms["kernel_approximation"].value.value, "Upper bound from the Plan, absolute"),
    ("Quadrature error", terms["k_quadrature"].value.value, "Upper bound from the Plan, absolute"),
    ("Product-formula error", None, "Unavailable: " + terms["trotter_synthesis"].reason),
    ("Part of it from Pauli terms removed at each node", pruning,
     "Upper bound from the Plan, absolute. It is not added to any total"),
    ("Roundoff of the simulated state", roundoff, "Upper bound" if roundoff is not None else "Unavailable: " + roundoff_reason),
    ("Total amount of dye Σu h", dye_totals, "LCHS / reference. The exact ODE conserves it"),
    ("Success probability", success, "From α and the solution norm. On hardware it sets the repetitions"),
], headers=("Quantity", "Value", "Kind of number"))

# %% [markdown]
# Most of the error comes from the product formula, for which the Plan states no bound with this evolution backend.
#
# **The Trotter steps trade accuracy for circuit size.** Doubling the steps per evolution about doubles the predicted CX count and lowers the error several times. The cell solves the channel once more with 16 steps. The solve takes about 4 s. Go deeper B sweeps five step counts.

# %%
## NWQLib: solve the channel again with 16 Trotter steps per evolution
trotter_runs = {TROTTER_STEPS: result}
trotter_runs[16] = solve(problem, method=LCHS(ham_evo=Trotter(steps=16)), seed=7,
                         progress=False)

## NWQLib: estimate the CX count and compute the relative error of both solves
trotter_rows = [(count, quantity(estimate(run.plan, context=ResourceContext(basis="cx")), "cx"),
                 np.linalg.norm(np.asarray(run.solution) - reference) / np.linalg.norm(reference))
                for count, run in trotter_runs.items()]

## Display only: the two step counts side by side
show_table(trotter_rows, headers=("Trotter steps per evolution", "Predicted CX", "Relative error"))

# %% [markdown]
# ## 4. How large can I go?
#
# **The local simulator sets the limit. Beyond it, `plan` and `estimate` still give the cost.** The table lists the limits this run had and the channel's use of them.
#
# `solve(..., execution="classical")` with `ham_evo="dense_exact"` evaluates the finite sum classically, for systems too large to simulate. Its plan states the memory and work before anything runs. [Planning at scale](resource_estimation_at_scale.ipynb) plans circuits far beyond any simulator.

# %%
## NWQLib: read this run's limits and the circuit width
limits, width = trace.limits, len(rec.success_bits) + len(rec.system_bits)

## NWQLib: plan the classical evaluation and estimate its cost, with nothing run
host_estimate = estimate(plan(problem, method=LCHS(ham_evo="dense_exact"),
                              execution="classical", seed=7))  # nothing runs yet

## Display only: the simulator and SELECT limits, and the cost of the classical evaluation
show_table([
    ("Simulator memory limit",
     "Physical memory (default)" if limits.simulator_memory_mb is None else f"{limits.simulator_memory_mb:,} MiB",
     f"Default simulator_memory_mb. The {width} qubits of this channel hold a {format_bytes(16 << width)} complex128 state"),
    ("SELECT construction work limit",
     "No limit (default)" if selected.method.max_select_work is None else selected.method.max_select_work,
     "Default max_select_work"),
    ("Classical evaluation: memory of its arrays", format_bytes(quantity(host_estimate, "known_memory", location="host")),
     "Stated by plan before it runs"),
    ("Classical evaluation: work", quantity(host_estimate, "classical_work"),
     f"Units, a planning quantity, not seconds. {host_estimate.quantity('classical_work').interpretation.replace('_', ' ')}"),
], headers=("Limit or cost", "Value", "Meaning"))

# %% [markdown]
# ## 5. What does it assume?
#
# **The runs are noiseless, and every count is a logical count.** The circuit uses exact readout or is sampled with finite shots without noise. A finite-shot request runs with a noise model on the local simulator ([Local Aer](../docs/aer.md)). [Choose a backend](../docs/backends.md) lists the other backends.
#
# ## 6. Your own dynamics
#
# The cell below is the whole workflow without the channel. It solves a damped, driven oscillator $\ddot x+\gamma\dot x+\omega^2x=f$, written for $u=(\omega x,\dot x)$ as $du/dt=-Au+b$. Replace `my_A`, `my_u0`, `my_b` and `my_time` to solve your own system.
#
# - **Input.** `my_A` is a square NumPy array with real or complex entries, and `my_u0` and `my_b` are vectors of the same length. The source is constant in time, and `source=None` removes it.
# - **Source.** A source adds the integral $\int_0^Te^{-A(T-s)}b\,ds$, which LCHS evaluates at `duhamel_nodes` quadrature times. Each quadrature time adds one more copy of the nodes, so the address register grows with the number of quadrature times.
# - **Size limits.** The circuit must fit the local simulator's memory. With the default of 8 quadrature times, this $2\times2$ system needs 13 qubits. The 4 quadrature times of the cell give 12 qubits.
# - **Output.** `my_result.solution` is the physical $u(T)$ with its norm and phase, from exact readout by the simulator.

# %%
## Setup: imports
import numpy as np
from scipy.linalg import expm

from nwqlib import LinearDynamics, plan, solve
from nwqlib.algorithms.lchs import LCHS, Trotter

## Problem: your matrix, initial state, source and final time
omega, damping, force = 2.0, 0.4, 0.5
my_A = np.array([[0.0, -omega], [omega, damping]])  # your matrix, for du/dt = -A u + b
my_u0 = np.array([omega * 1.0, 0.0])               # your initial state, here x = 1 at rest
my_b = np.array([0.0, force])                      # your constant source, or None
my_time = 1.0

## NWQLib: plan, and print the number of evolutions and qubits
my_problem = LinearDynamics(A=my_A, initial_state=my_u0, time=my_time, source=my_b)
my_plan = plan(my_problem, method=LCHS(ham_evo=Trotter(steps=8), duhamel_nodes=4),
               seed=7)  # nothing runs yet
print(f"{my_plan.reconstruction.physical_branches} evolutions, "
      f"{len(my_plan.reconstruction.success_bits) + len(my_plan.reconstruction.system_bits)} qubits")

## NWQLib: solve
my_result = solve(my_plan, progress=False)
my_u = np.asarray(my_result.solution)

## Check: Duhamel's formula with scipy.linalg.expm, and the relative error
propagator = expm(-my_A * my_time)
my_reference = propagator @ my_u0 + np.linalg.solve(my_A, (np.eye(len(my_u0)) - propagator) @ my_b)  # needs my_A invertible
my_error = np.linalg.norm(my_u - my_reference) / np.linalg.norm(my_reference)

## Display only: relative error
print(f"relative error {my_error:.2%}")

# %% [markdown]
# ## 7. What NWQLib adds
#
# - **Planning beyond simulation.** `plan` and `estimate` work at sizes no simulator holds ([Planning at scale](resource_estimation_at_scale.ipynb)).
# - **The formula behind every number.** Each predicted count comes from a gate-count formula per block ([Mathematics](../docs/mathematics.md)). Section 2 sets the predicted counts beside the compiled circuit, and [Planning at scale](resource_estimation_at_scale.ipynb) compares the formulas with compiled circuits at small sizes.
# - **Arguments switch the kernel and the evaluation.** `LCHS(lchs_kernel=..., k_quadrature=...)` selects another published kernel with a quadrature it accepts (Go deeper C). `ham_evo="dense_exact"` with `execution="classical"` evaluates the same problem classically (Section 3).
# - **A norm or an observable from random pairs of evolutions.** `estimator="sampled_pairs"` estimates a scalar of $u(T)$ from circuits that each hold two evolutions instead of the whole sum, with a numerical covering radius at a stated confidence (Go deeper E).
# - **Saved and reloaded.** A saved result reloads with its plan, and its numbers can be recomputed from it (Appendix B).
#
# [Why NWQLib](../docs/why_nwqlib.md) compares this workflow with other packages.
#
# ## Go deeper
#
# ### A. The channel as a linear ODE, and what `plan` selected
#
# **How does the flow become $du/dt=-Au$, and what did `plan` choose?** This section draws the inputs and reads the Plan, and runs no solve.
#
# On a ring of `POINTS` grid points with spacing $h$, let $S$ shift every value one point downstream. Upwind differences for the transport $c\,\partial_xu$ and central differences for the diffusion $\nu\,\partial_{xx}u$ give
#
# $$A=\frac{c}{h}(I-S)-\frac{\nu}{h^2}\left(S+S^{\mathsf T}-2I\right)=L+iH.$$
#
# The Hermitian part is $L=(\nu/h^2+c/(2h))(2I-S-S^\dagger)$. The two coefficients come from physical diffusion and the upwind transport discretization. This positive-semidefinite operator damps variations in concentration. The remaining term $iH=c(S^\dagger-S)/(2h)$ is centered transport and preserves the norm when it acts alone.
#
# For the default inputs, the numerical diffusivity $ch/2=0.0625$ exceeds the physical diffusivity $\nu=0.01$. The semidiscrete flow preserves nonnegative concentrations. Most of the spreading in the plots is therefore a grid effect. Doubling `POINTS` halves the numerical diffusion and costs one more system qubit.

# %%
## Analysis: the Hermitian part L of A and the Hermitian H of its anti-Hermitian part iH
L = (A + A.conj().T) / 2
H = (A - A.conj().T) / 2j

## Display only: grid, spectra, diffusion and norms of the channel
show_table([
    ("Grid points / system qubits", (POINTS, int(np.log2(POINTS))), "One amplitude per grid point"),
    ("Smallest eigenvalue of L", np.linalg.eigvalsh(L).min(), "Zero up to roundoff for the constant mode"),
    ("Spectral norms ‖L‖, ‖H‖", (np.linalg.norm(L, 2), np.linalg.norm(H, 2)), "Rates of diffusion and transport, 1/time"),
    ("Physical / numerical diffusion", (DIFFUSIVITY, SPEED * h / 2), "ν and c h / 2, channel lengths squared per time"),
    ("Norm ‖u(0)‖ → ‖u(T)‖", (np.linalg.norm(u0), np.linalg.norm(reference)), "Physical and numerical diffusion damp the pulse"),
])

## Display only: the reference evolution from scipy.linalg.expm at six times, and maps of L and H
dense_times = np.linspace(0, FINAL_TIME, 6)
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), layout="constrained")
for time, color in zip(dense_times, plt.cm.viridis(np.linspace(0, 0.9, len(dense_times))), strict=True):
    axes[0].plot(x, (expm(-time * A) @ u0), "o-", color=color, markersize=3, label=f"t = {time:.2f}")
axes[0].set(xlabel="Position around the channel", ylabel="Concentration", title="Reference evolution")
axes[0].legend(fontsize=7)
for ax, matrix, title in ((axes[1], L, "Physical + upwind diffusion L"), (axes[2], H.imag, "Transport: Im H")):
    scale = np.abs(matrix).max()
    image = ax.imshow(matrix.real, cmap="RdBu_r", vmin=-scale, vmax=scale)
    ax.set(title=title, xlabel="Column", ylabel="Row")
    fig.colorbar(image, ax=ax)
plt.show()

# %% [markdown]
# LCHS writes the non-unitary $e^{-AT}$ as a weighted sum of unitary evolutions, each of which a quantum computer can simulate:
#
# $$e^{-AT}=\int_{\mathbb R}\frac{f(k)}{1-ik}\,e^{-i(kL+H)T}\,dk\;\approx\;\sum_j c_j\,e^{-i(k_jL+H)T}.$$
#
# The **kernel** $f(k)$ decides how fast the integrand decays, and the **quadrature** chooses the nodes $k_j$. With exact state preparation, the ideal circuit succeeds with probability
#
# $$p=\|\hat u(T)\|^2/(\alpha^2\|u(0)\|^2)$$
#
# Here $\alpha=\sum_j|c_j|$ is the normalization and $\hat u(T)$ is the output of the circuit's finite quadrature and product formula.
#
# At a fixed output norm, a kernel with a smaller $\alpha$ therefore needs fewer repetitions. The table reads the chosen kernel and quadrature from the Plan.
#
# <details><summary>The identity, the coefficients and the circuit</summary>
#
# The identity is Eq. (6) of [An et al. (2026)](https://arxiv.org/abs/2312.03916v2) and holds when $L$ is positive semidefinite. With quadrature weights $w_j$, the LCHS coefficients are $c_j=w_jf(k_j)/(1-ik_j)$ (their Eq. (61)).
#
# The circuit combines the terms as a linear combination of unitaries (LCU). PREP loads the amplitudes $\sqrt{|c_j|/\alpha}$ on an address register, SELECT applies the evolution chosen by the address, and PREP is undone.
#
# Each evolution $e^{-i(k_jL+H)T}$ is built from `TROTTER_STEPS` steps of a second-order product formula over the Pauli terms of $L$ and $H$.
#
# </details>

# %%
## Setup: imports
from nwqlib.algorithms.lchs import resolve_lchs_coefficient_plan

## NWQLib: resolve the nodes and coefficients that plan chose
coefficients = resolve_lchs_coefficient_plan(selected)
nodes, values = np.asarray(coefficients.nodes), np.asarray(coefficients.coefficients)

## Display only: kernel, quadrature, normalization and qubits of the plan
show_table([
    ("Kernel / quadrature", (coefficients.resolved_lchs_kernel.implementation,
                             coefficients.resolved_k_quadrature.implementation), "Selected from approx_tol"),
    ("Nodes k_j", len(nodes), f"From {nodes.min():.3g} to {nodes.max():.3g}"),
    ("Normalization α", rec.coefficient_l1_norm, "Sum of |c_j|, dimensionless"),
    ("Qubits", len(rec.success_bits) + len(rec.system_bits),
     f"{len(rec.system_bits)} system qubits and {len(rec.success_bits)} address qubits"),
    ("SELECT implementation", rec.selected_select, "How the address register controls the evolutions"),
])

## Display only: the coefficients c_j against the nodes k_j
order = np.argsort(nodes)
fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
ax.plot(nodes[order], values.real[order], "o-", markersize=3, label="Re c_j")
ax.plot(nodes[order], values.imag[order], "x--", markersize=3, label="Im c_j")
ax.set(xlabel="Node k", ylabel="Coefficient", title="Selected LCHS coefficients")
ax.legend(fontsize=9)
plt.show()

# %% [markdown]
# ### B. Trotter steps against quadrature
#
# **Which of the two approximations should you refine?** The cell repeats the channel solve with 1 to 16 product-formula steps per evolution, each with exact readout. The three new solves take about 2 s.
#
# As the step count grows, the quantum result approaches the exact-exponential finite sum of Section 3, whose error more steps cannot reduce.

# %%
## NWQLib: solve the channel for each step count that has no run yet
steps = (1, 2, 4, 8, 16)
for count in steps:
    if count not in trotter_runs:
        trotter_runs[count] = solve(problem, method=LCHS(ham_evo=Trotter(steps=count)),
                                    seed=7, progress=False)

## Check: relative error of each run against the reference
trotter_errors = [np.linalg.norm(np.asarray(trotter_runs[count].solution) - reference) / np.linalg.norm(reference)
                  for count in steps]

## Display only: error against the step count, beside the error of the finite sum
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.loglog(steps, trotter_errors, "o-", color="#0072B2", label="Quantum LCHS with Trotter steps")
ax.axhline(quadrature_error, color="#D55E00", linestyle="--", label="Finite sum with exact exponentials")
ax.set(xlabel="Trotter steps per evolution", ylabel="Relative error", xticks=steps, xticklabels=steps,
       title="Two sources of error")
ax.legend(fontsize=9)
plt.show()

# %% [markdown]
# The product-formula error dominates at every step count shown, so for this example the evolution is the approximation to refine. The product-formula error falls about fourfold per doubling of the steps, as expected for a second-order formula.
#
# ### C. Three kernels
#
# **How do the kernel and the grid change the gate count, the success probability and the error?** The cell plans and solves four constructions on the circuit and evaluates each finite sum with exact exponentials. The eight solves take about 3 s.
#
# - `near_optimal_eq7`, the default kernel ([An et al. (2026)](https://arxiv.org/abs/2312.03916v2), Eq. (7), with $\beta=0.75$), with Gauss quadrature on panels. Its coefficients decay almost exponentially in $|k|$.
# - `cauchy_density`, the original kernel ([An et al. (2023)](https://doi.org/10.1103/PhysRevLett.131.150603)). Its slowly decaying tails need a wide $k$ range.
# - `low_somma_f2`, the Fourier kernel ([Low and Somma (2025)](https://arxiv.org/abs/2508.19238v2), Eq. (6) with $j=2$, $y=1$), with the trapezoidal rule of their Theorem 3.
#
# On a uniform grid of $2^m$ nodes, SELECT needs one controlled evolution per address bit in each product-formula step instead of one per node. The table compares the default Gauss grid with a 6-qubit uniform grid and adds the other two kernels.
#
# <details><summary>The kernels' integrands and why a uniform grid is cheaper</summary>
#
# The Cauchy kernel's integrand factor $f(k)/(1-ik)$ is $1/(\pi(1+k^2))$, restated as Eq. (5) of [An et al. (2026)](https://arxiv.org/abs/2312.03916v2). The Low–Somma identity is approximate ([Low and Somma (2025)](https://arxiv.org/abs/2508.19238v2), Theorem 1, Eq. (8)), and its error is part of the kernel bound.
#
# On a uniform grid, $k_j$ is a binary number. Within each product-formula step of length $\Delta t$, the factor $e^{-ik_jL\Delta t}$ then becomes a product of controlled evolutions, one per address bit.
#
# </details>

# %%
## Setup: imports
from nwqlib.algorithms.lchs import ProviderConfig

## Setup: a uniform grid, and the four kernels and grids to compare
# A uniform grid on 6 address qubits has the 64 nodes k = j * 2**-2 for the integers j from -32 to 31,
# so k runs from -8 to 7.75 in steps of 0.25.
uniform = ProviderConfig(implementation="signed_binary_uniform", parameters={"num_qubits": 6, "lsb_position": -2})
choices = {
    "An–Childs–Lin, Gauss (default)": {},
    "An–Childs–Lin, uniform grid": {"k_quadrature": uniform},
    "Cauchy, uniform grid": {"lchs_kernel": "cauchy_density", "k_quadrature": uniform},
    "Low–Somma, trapezoid": {"lchs_kernel": "low_somma_f2", "k_quadrature": "symmetric_uniform_trapezoid"},
}

## NWQLib: for each kernel and grid, plan, solve on the circuit, evaluate the finite sum classically and estimate
rows, kernel_coefficients = [], {}
for label, options in choices.items():
    candidate = plan(problem, method=LCHS(ham_evo=Trotter(steps=TROTTER_STEPS),
                                          **options), seed=7)
    run = solve(candidate, progress=False)
    exact = solve(problem, method=LCHS(ham_evo="dense_exact", **options),
                  execution="classical", progress=False)
    solution = np.asarray(run.solution)
    alpha = candidate.reconstruction.coefficient_l1_norm
    selected_coefficients = resolve_lchs_coefficient_plan(candidate)
    kernel_coefficients[label] = (np.asarray(selected_coefficients.nodes),
                                  np.asarray(selected_coefficients.coefficients))
    # The predicted CX count, the success probability, and the errors of the finite sum and of the circuit
    choice_cx = quantity(estimate(candidate, context=ResourceContext(basis="cx")), "cx")
    choice_success = (np.linalg.norm(solution) / (alpha * np.linalg.norm(u0))) ** 2
    choice_sum_error = np.linalg.norm(np.asarray(exact.solution) - reference) / np.linalg.norm(reference)
    choice_quantum_error = np.linalg.norm(solution - reference) / np.linalg.norm(reference)
    rows.append((label, len(selected_coefficients.nodes), choice_cx, alpha, choice_success,
                 candidate.reconstruction.selected_select, choice_sum_error, choice_quantum_error))

## Display only: the four kernels and grids in one table
show_table(rows, headers=("Kernel and grid", "Nodes", "Predicted CX", "α", "Success probability", "SELECT",
                          "Error, exact exponentials", "Error, quantum"))

## Display only: coefficient magnitudes of the four constructions
fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
for (label, (k, c)), marker in zip(kernel_coefficients.items(), "o^sd", strict=True):
    order = np.argsort(k)
    ax.semilogy(k[order], np.abs(c[order]), marker + "-", markersize=3, label=label)
ax.set(xlabel="Node k", ylabel="|c_j|", title="Coefficient magnitudes of the four constructions")
ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# The uniform grids use the structured SELECT, with one controlled evolution per address bit, and cut the predicted CX count many times. They lose accuracy in exchange, and the loss is largest for the Cauchy kernel.
#
# The Cauchy kernel has the smallest $\alpha$ and the highest success probability. The Low–Somma kernel has the smallest finite-sum error but the largest $\alpha$ and the lowest success probability.
#
# ### D. Loading the coefficient and initial states
#
# **Can an approximate loader replace exact state preparation?** The first cell compiles an exact loader and two matrix-product-state (MPS) loaders for six coefficient states. The second cell solves the channel with five state-preparation choices. The two cells take about 3 s together.
#
# Exact loading of an arbitrary $m$-qubit state needs a CX count that doubles with every qubit. An MPS of small bond dimension loads a smooth vector, such as the LCHS coefficient magnitudes or the initial pulse, with a CX count that grows only linearly in $m$.
#
# The first cell compares both for the An–Childs–Lin coefficients on uniform grids of 5 to 9 qubits, with $k$ in $[-16,16)$, and for the 270 Gauss coefficients of the default plan. The infidelity is one minus the squared overlap with the exact target.

# %%
## Setup: imports
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import StatePreparation

from nwqlib.subroutines.state_preparation import (build_mps_circuit_state_preparation,
                                                  validate_mps_circuit_state_preparation)

## Setup: compile exact and MPS loading of one coefficient state, one row of rows per number of MPS layers
rows = []


def compare_loaders(label, target):
    """Compile exact loading and two- and four-layer MPS loading of one coefficient state."""
    qubits = int(np.log2(len(target)))
    loader = QuantumCircuit(qubits)
    loader.append(StatePreparation(target), range(qubits))
    exact_cx = transpile(loader, basis_gates=["cx", "u"], optimization_level=1, seed_transpiler=7).count_ops()["cx"]
    for layers in (2, 4):
        mps = validate_mps_circuit_state_preparation(build_mps_circuit_state_preparation(target, num_layers=layers))
        mps_cx = transpile(mps.circuit, basis_gates=["cx", "u"], optimization_level=1,
                           seed_transpiler=7).count_ops()["cx"]
        rows.append((label, qubits, layers, exact_cx, mps_cx, 1 - mps.fidelity_to_target))


## NWQLib: coefficient states of uniform grids on 5 to 9 qubits and of the Gauss grid, and their loaders compared
for qubits in range(5, 10):
    grid = ProviderConfig(implementation="signed_binary_uniform",
                          parameters={"num_qubits": qubits, "lsb_position": 5 - qubits})  # spacing 2**(5 - qubits)
    compare_loaders("Uniform grid", resolve_lchs_coefficient_plan(problem, k_quadrature=grid).prep_amplitudes())
compare_loaders("Gauss grid", coefficients.prep_amplitudes())  # the 270 coefficients of Go deeper A

## Display only: the loader table
show_table(rows, headers=("Coefficients", "Address qubits", "MPS layers", "Exact loading CX", "MPS CX", "MPS infidelity"))

## Display only: CX counts of exact and MPS loading on the uniform grids
table = np.array([row[1:] for row in rows if row[0] == "Uniform grid"])
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
two = table[table[:, 1] == 2]
ax.semilogy(two[:, 0], two[:, 2], "o-", color="#D55E00", label="Exact loading")
for layers, color in ((2, "#0072B2"), (4, "#56B4E9")):
    subset = table[table[:, 1] == layers]
    ax.semilogy(subset[:, 0], subset[:, 3], "s-", color=color, label=f"MPS, {layers} layers")
ax.set(xlabel="Address qubits m", ylabel="CX gates", xticks=two[:, 0], title="Loading the LCHS coefficients, uniform grids")
ax.legend(fontsize=9)
plt.show()

# %% [markdown]
# In the full algorithm, these options choose the loaders:
#
# - `lcu_prep="mps_circuit"` loads the coefficients with an MPS circuit.
# - `init_prep="mps_circuit"` does the same for $u(0)$.
# - `MPSCircuit(num_layers=...)`, passed in place of the string `"mps_circuit"`, sets the number of layers of a loader.
#
# These options act only in quantum execution. Classical execution evaluates the finite sum directly and prepares no state, so a classical result does not change with them and carries no compression error.
#
# The cell uses a 5-qubit uniform grid on $[-8,8)$ and repeats the default Gauss grid with MPS-loaded coefficients.

# %%
## Setup: imports
from nwqlib.algorithms.lchs import MPSCircuit

## Setup: five state-preparation choices on a 5-qubit uniform grid and on the Gauss grid
mps_coefficients = {"lcu_prep": "mps_circuit"}
mps_uniform = ProviderConfig(implementation="signed_binary_uniform", parameters={"num_qubits": 5, "lsb_position": -1})
cases = (
    ("Uniform grid", "Exact loading for both", {"k_quadrature": mps_uniform}),
    ("Uniform grid", "MPS for the coefficients, 2 layers", {"k_quadrature": mps_uniform, **mps_coefficients}),
    ("Uniform grid", "MPS for the coefficients, 4 layers",
     {"k_quadrature": mps_uniform, "lcu_prep": MPSCircuit(num_layers=4)}),
    ("Uniform grid", "MPS for the initial pulse", {"k_quadrature": mps_uniform, "init_prep": "mps_circuit"}),
    ("Gauss grid", "MPS for the coefficients, 2 layers", mps_coefficients),
)

## NWQLib: solve the channel with each choice, and compute its relative error against the reference
rows = [("Gauss grid", "Exact loading for both", relative_error)]
for grid_label, label, options in cases:
    run = solve(problem, method=LCHS(ham_evo=Trotter(steps=TROTTER_STEPS), **options),
                seed=7, progress=False)
    loader_error = np.linalg.norm(np.asarray(run.solution) - reference) / np.linalg.norm(reference)
    rows.append((grid_label, label, loader_error))

## Display only: relative error for each state preparation
show_table(rows, headers=("Quadrature", "State preparation", "Relative error"))

# %% [markdown]
# On the uniform grid, MPS loading changes the error by a small fraction of the error the grid itself causes. On the Gauss grid, MPS loading raises the error several times.
#
# The Gauss nodes are ordered by increasing $k$, but their spacings and quadrature weights are nonuniform. The 270 coefficients are padded with zeros to 512 addresses. The coefficient state therefore differs in structure from that of a uniform grid, and the loader table shows that the MPS circuits approximate it less accurately.
#
# The loader table counts CX gates for the loaders alone, not for a complete LCHS circuit.
#
# ### E. A norm from random pairs of evolutions
#
# **Can a scalar of $u(T)$, such as its norm, be estimated without a circuit that holds the whole sum?** This section runs 500 one-shot circuits of two qubits on a one-qubit problem.
#
# A two-level atom is driven at Rabi frequency $\Omega$ and decays from its excited state $|1\rangle$ at rate $\Gamma$. Until it emits a photon, its unnormalized state obeys $du/dt=-Au$ with
#
# $$A=\tfrac{\Gamma}{2}|1\rangle\langle1|+i\tfrac{\Omega}{2}X$$
#
# The squared norm $\lVert u(T)\rVert^2$ is the probability that no photon has been emitted by time $T$. The cell gives $A$ as a Pauli sum, so no matrix is formed.
#
# With an explicit evolution backend, `estimator="sampled_pairs"` estimates `NormSquared`, `QuadraticForm` and `NormalizedExpectation` outputs from rows. `shots` sets the number of rows, each measured once. Each row is built and measured in three steps:
#
# 1. It draws two terms of the LCHS sum, with probabilities proportional to their coefficient magnitudes.
# 2. It prepares both evolutions in one circuit with one extra qubit.
# 3. It measures that qubit and the system.
#
# The mean of the signed scores over the rows estimates the physical quantity. The reported covering radius includes sampling error, product-formula bias and the kernel and quadrature contribution.
#
# Here each evolution is a product formula. The evolution backend `"trotter_error_budgeted"` chooses the step count of each product formula so that its error bound fits 0.1 times `approx_tol`.

# %%
## Setup: imports
from nwqlib import Accuracy, NormSquared
from nwqlib.operators import ingest_pauli

## Problem: drive and decay rates, final time and number of rows
RABI, DECAY, ATOM_TIME = 0.8, 0.4, 1.0  # drive and decay rates, per unit time, and the final time
ROWS = 500                               # independent rows, each one random pair of evolutions measured once

## Problem: the atom's A as a Pauli sum, starting in the ground state
# A = (DECAY/2)|1><1| + i (RABI/2) X, written as Pauli terms: (DECAY/4)(I - Z) + i (RABI/2) X.
atom_A = ingest_pauli([("I", DECAY / 4), ("Z", -DECAY / 4), ("X", 0.5j * RABI)], num_qubits=1)
atom = LinearDynamics(A=atom_A, initial_state=[1, 0], time=ATOM_TIME)  # starts in the ground state |0>

## Setup: LCHS with sampled pairs, product-formula evolutions and approx_tol = 0.05
pairs = LCHS(estimator="sampled_pairs", ham_evo="trotter_error_budgeted",
             approx_tol=0.05)

## NWQLib: draw the rows and solve, timed
started = perf_counter()
atom_plan = plan(atom, method=pairs, output=NormSquared(), shots=ROWS, seed=7)  # draws the rows, runs nothing
atom_result = solve(atom_plan, progress=False)
atom_seconds = perf_counter() - started
atom_estimate = atom_result.pair_estimate  # the raw estimate of ||u(T)||^2 and its covering radius

## Check: no-photon probability from scipy.linalg.expm
dense_A = np.array([[0, 0.5j * RABI], [0.5j * RABI, DECAY / 2]])  # the same A as a matrix, for the reference only
atom_exact = np.linalg.norm(expm(-ATOM_TIME * dense_A) @ [1, 0]) ** 2

## NWQLib: predict the qubits and the CX gates of the rows
atom_cost = estimate(atom_plan, context=ResourceContext(basis="cx"))
cx = atom_cost.quantity("cx")

## Check: difference between the estimate and the reference
atom_difference = abs(atom_estimate.norm_squared - atom_exact)

## Display only: estimate, covering radius, bounds, reference and cost
show_table([
    ("No-photon probability ‖u(T)‖², estimate", atom_estimate.norm_squared, f"Mean over {ROWS} rows of one shot each"),
    ("Covering radius", atom_estimate.radius_n,
     f"Numerical bound for physical ‖u(T)‖² at confidence {1 - atom_estimate.failure_n:.0%}"),
    ("Kernel and quadrature bounds", atom_plan.reconstruction.kernel_approximation_bound
     + atom_plan.reconstruction.quadrature_bound, "Upper bound on ‖finite sum − u(T)‖ for this unit initial state"),
    ("No-photon probability from scipy.linalg.expm", atom_exact, "Reference"),
    ("|Estimate − reference|", atom_difference, "Measured against reference"),
    ("Qubits", quantity(atom_cost, "logical_width", location="logical_device"), "Predicted by estimate"),
    # cx.fact.availability is "concrete" when the count has a value, and cx.fact.value.numerator is that count.
    ("CX gates", cx.fact.value.numerator if cx.fact.availability == "concrete" else None,
     f"Predicted by estimate, {cx.interpretation.replace('_', ' ')}, summed over the rows"),
    ("Time on this computer", f"{atom_seconds:.1f} s", "Plan and solve"),
], headers=("Decaying atom, sampled pairs", "Value", "Meaning"))

# %% [markdown]
# The covering radius targets the no-photon probability of the physical solution. It adds the product-formula bias and the kernel and quadrature contribution to Hoeffding's bound for the mean of the row scores. These are numerical evaluations of ideal-arithmetic bounds, with no complete enclosure of coefficient, angle or score arithmetic.
#
# Only the sampling part decreases as one over the square root of the number of independent rows. Measuring each row more than once (`SampledPairs.repeats`) does not improve this bound. The confidence is one minus `SampledPairs.fail_prob`, default 0.05, split equally over the quantities the output needs, here the norm squared alone.
#
# An `accuracy` request constrains the sampling part of the radius instead of fixing the number of rows. It leaves the evolution and model bias contributions unchanged. The cell asks for a sampling radius of 0.02, plans the rows that this radius needs and counts their CX gates, without running them.

# %%
## NWQLib: plan the rows for a sampling radius of 0.02, and estimate their CX gates without running them
accurate_plan = plan(atom, method=pairs, output=NormSquared(), seed=7,
                     accuracy=Accuracy(absolute_tolerance=0.02, component="sampling"))  # instead of ROWS
accurate_cx = estimate(accurate_plan, context=ResourceContext(basis="cx")).quantity("cx")

## Display only: number of rows and their CX gates
print(f"Rows for a sampling radius of 0.02: {accurate_plan.shots}")  # one shot per row
print("CX gates summed over these rows:",
      accurate_cx.fact.value.numerator if accurate_cx.fact.availability == "concrete" else accurate_cx.fact.availability)

# %% [markdown]
# `estimate` counts the gates of all rows without building a circuit. Running them takes one circuit per row, about 140 times as many as the 500-row run above. A [Run](../docs/glossary.md#run) on a backend that may charge, such as IBM, also needs `ExecutionLimits(max_total_circuits=...)` above its default of 512 circuits.
#
# With `ham_evo="qsp_block_encoding"`, each evolution is instead a quantum signal processing (QSP) polynomial of block encodings of $L$ and $H$. Planning fits the phases of these polynomials once for a finite set of evolution times (`SampledPairs.qsp_bank`). This evolution backend also evolves a periodic band operator and block-encoding circuits you supply.
#
# `SampledPairs(qsp_bank="stochastic")` keeps the low-order terms of each polynomial and draws one higher-order term separately for each evolution of a row, which can lower the average degree.
#
# A larger recovery factor $\zeta$ enlarges the range of the scores by $\zeta^2$ and the rows needed for a given sampling radius by $\zeta^4$. A lower average degree therefore does not by itself make a run cheaper.
#
# Replace `atom_A`, the initial state and `ATOM_TIME` to estimate your own norm. The product-formula evolution backend takes $A$ as a Pauli sum or as Pauli parts $L$ and $H$. The [LCHS guide](../docs/algorithms/lchs_evolution.md#sampled-branch-pairs) lists the requirements of each evolution backend. [LCHS derivations](../docs/algorithms/lchs_derivations.md#sampled-branch-pairs) derives the scores, the radii and each bias bound.
#
# **On an IBM device.** The LCHS run on an IBM device used the sampled-pairs estimator with the product-formula evolution backend on another one-qubit problem, $du/dt=-(0.3I+0.25X)u$ with $u(0)=(1,0)$ and $T=0.7$. It estimated the quadratic form $\langle u(T)\rvert Z\lvert u(T)\rangle$ from 1024 rows of one shot each.
#
# The rows differ only in rotation angles, so they shared one compiled circuit with their angles as parameters and reached the device as one job. The result is one number with its covering radius, not the vector $u(T)$ of the main example. The covering radius assumes a noiseless device.
#
# [Runs on IBM hardware](../docs/ibm.md#runs-on-ibm-hardware) gives the result of that run beside the exact value. The [IBM hardware workflow notebook](ibm_hardware_run.ipynb) goes through the steps of such a run, from the plan and its limits to reopening it after an interruption, with your own saved IBM account.
#
# ## Appendix
#
# ### A. The full resource estimate
#
# Block invocations count the calls of the building blocks: PREP, SELECT, the inverse of PREP and the loading of $u(0)$. The ancilla qubits are the address qubits. The last line names the gate counts that the resource formulas of this construction leave unknown.

# %% jupyter={"source_hidden": true}
## Display only: labels of the resource metrics for Appendix A
RESOURCE_LABELS = {
    "logical_width": "Qubits", "system": "System qubits", "clean_ancilla": "Ancilla qubits",
    "cx": "CX gates", "calls": "Block invocations", "preparation_components": "Single-qubit factors of product-state loading",
    "known_memory": "Memory of the selected arrays [bytes]",
    "construction_work": "Classical construction work [work units]",
}
UNMODELED_LABELS = {
    "operations": "total gates", "single_qubit": "single-qubit gates", "two_qubit": "two-qubit gates",
    "controlled": "controlled gates", "clifford": "Clifford gates", "t": "T gates", "toffoli": "Toffoli gates",
    "ccz": "CCZ gates", "arbitrary_rotations": "arbitrary rotations", "cx": "CX gates", "logical_depth": "depth",
    "t_depth": "T depth", "non_clifford_depth": "non-Clifford depth", "global_phases": "global phases",
}


## Display only: table of an estimate, and the counts its formulas leave out
def show_estimate(workload):
    """Show the resource quantities an estimate determines, and name the ones its formulas do not cover."""
    rows = [(RESOURCE_LABELS[q.metric], q.fact.value.numerator if q.fact.value.kind == "rational" else q.fact.value.value,
             q.interpretation.replace("_", " "))
            for q in workload.quantities if q.metric in RESOURCE_LABELS and q.fact.availability == "concrete"]
    show_table(rows, headers=("Quantity", "Value", "Kind of value"), digits=6)
    missing = sorted({UNMODELED_LABELS[q.metric] for q in workload.quantities
                      if q.metric in UNMODELED_LABELS and q.fact.availability == "unknown"})
    if missing:
        display(HTML("<p>Not covered by the resource formulas of this construction: " + escape(", ".join(missing)) + ".</p>"))

# %%
## Display only: the full resource estimate of the channel
show_estimate(predicted)

# %% [markdown]
# ### B. A saved result, reloaded and recomputed
#
# `result.save` saves the plan with its quadrature nodes and coefficients, and the solution. Loading restores them without choosing the quadrature or running the circuit again. The cell recomputes the card's relative error from the loaded solution and compares the two.

# %%
## Setup: imports
from pathlib import Path
from tempfile import mkdtemp

from nwqlib import load_result

## NWQLib: save the result to a temporary folder and load it back
restored = load_result(result.save(Path(mkdtemp()) / "channel-lchs"))

## Check: relative error of the loaded solution
restored_error = np.linalg.norm(np.asarray(restored.solution) - reference) / np.linalg.norm(reference)

## Display only: the loaded values against the card, and the identifiers of the saved records
show_table([
    ("Relative error, recomputed from the loaded solution", restored_error,
     "Equal to the card's value" if restored_error == relative_error else "Differs from the card's value"),
    ("Nodes of the loaded plan", restored.plan.reconstruction.physical_branches,
     "Equal to the nodes of the card's plan" if restored.plan.reconstruction.physical_branches == rec.physical_branches
     else "Differs"),
])
show_table([
    ("Plan identifier", result.plan_id, "The equation, the configured method and the requested output"),
    ("Result identifier", result.content_id, "This solution and the observations it used"),
], details="Identifiers of the saved records")

# %% [markdown]
# ## References
#
# Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.
#
# - An, D., Childs, A. M., & Lin, L. (2026). Quantum algorithm for linear non-unitary dynamics with near-optimal dependence on all parameters. Communications in Mathematical Physics, 407(1), 19. [arXiv:2312.03916v2](https://arxiv.org/abs/2312.03916v2)
# - An, D., Liu, J.-P., & Lin, L. (2023). Linear combination of Hamiltonian simulation for nonunitary dynamics with optimal state preparation cost. Physical Review Letters, 131(15), 150603. [doi:10.1103/PhysRevLett.131.150603](https://doi.org/10.1103/PhysRevLett.131.150603) [arXiv:2303.01029v2](https://arxiv.org/abs/2303.01029v2)
# - Low, G. H., & Somma, R. D. (2025). Optimal quantum simulation of linear non-unitary dynamics. [arXiv:2508.19238v2](https://arxiv.org/abs/2508.19238v2)
