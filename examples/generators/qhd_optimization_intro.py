# %% [markdown]
# # Nonconvex optimization with quantum Hamiltonian descent
#
# A function of two variables has two valleys, and gradient descent from a random start often ends in the shallower one. This notebook minimizes it with NWQLib's quantum Hamiltonian descent (QHD), which moves probability across the barrier, and checks the answer against every grid point and against gradient descent.
#
# Install with `python -m pip install "nwqlib[aer,notebook]"`. To work on NWQLib itself, run `python -m pip install -e ".[aer,notebook]"` in a clone of the repository instead.
#
# The notebook simulates at most 12 qubits. A timed run took about 26 s on an Apple M3 Max with 36 GiB of memory (Python 3.12.14, Qiskit 2.6.0, Aer 0.18.0).
#
# > **How to read this notebook.** The next cells minimize the function and show the answer with its cost.
# >
# > - Sections 1 to 5: will it run, what it costs, how accurate, how large, what it assumes
# > - Sections 6 and 7: your own objective, and constraints
# > - Section 8 and Go deeper A to D: what NWQLib adds, the method in detail
# > - Appendix A and B: the full resource estimate and a saved result

# %%
## Setup: imports
from time import perf_counter

import sympy as sp

from nwqlib import Optimization, plan, solve
from nwqlib.algorithms import QHD
from nwqlib.algorithms.qhd import QuadraticSchedule

## Problem: the two-valley objective and its box
x, y = sp.symbols("x y", real=True)
# A double well (2x² - 1)² with minima near x = ±0.71, tilted by 3x/5 so that the valley at negative x is deeper.
# The coupling 6xy/5 moves the two valleys to different y, so the function does not split into two 1D problems.
OBJECTIVE = (2 * x**2 - 1) ** 2 + sp.Rational(3, 5) * x + 2 * (y - sp.Rational(3, 10)) ** 2 + sp.Rational(6, 5) * x * y
BOUNDS = ((-1.2, 1.2), (-1.2, 1.2))  # contains both valleys, and a grid point lies 0.08 from the global minimum

## NWQLib: grid size, evolution time, schedule and step count of QHD
GRID_POINTS = 6                       # per variable, one qubit each: 12 qubits for two variables
TOTAL_TIME = 10.0                     # long enough to concentrate the probability (Go deeper C)
SCHEDULE = QuadraticSchedule(gamma=0.3)  # weights 1/(1+γt²) and 1+γt², see Go deeper C
STEPS = 80                            # product-formula steps over the whole evolution, eight per unit time

## NWQLib: plan and solve, timed
started = perf_counter()
problem = Optimization(objective=OBJECTIVE, variables=(x, y), bounds=BOUNDS)
method = QHD(num_grid_points=GRID_POINTS, num_steps=STEPS, total_time=TOTAL_TIME, schedule=SCHEDULE)
selected = plan(problem, method=method, seed=7)  # builds the grid Hamiltonian and schedule, runs nothing
result = solve(selected, progress=False)         # simulates the circuit and returns probabilities without shots
seconds = perf_counter() - started

# %% jupyter={"source_hidden": true}
# Helpers for tables, figures, the result card, peak memory, the grid decoding of the result and the classical
# gradient-descent baseline. The display helpers format values read from the records passed to them. No helper
# calls plan or solve itself, but traced_peak runs the call it is given.
## Setup: imports and plot style, which the visible cells also use
from html import escape
import tracemalloc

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
    """Show a byte count in bytes and in megabytes or gigabytes."""
    if count >= 1e9:
        return f"{count:,} bytes ({count / 1e9:.3g} GB)"
    return f"{count:,} bytes" + (f" ({count / 1e6:.3g} MB)" if count >= 1e6 else "")


def show_table(rows, headers=("Quantity", "Value", "Meaning"), *, digits=3, details=None):
    """Display rows of computed quantities as a table, optionally collapsed under a summary line."""
    body = "".join("<tr>" + "".join('<td style="text-align:left">' + escape(format_value(value, digits)) + "</td>"
                                    for value in row) + "</tr>" for row in rows)
    table = ("<table><thead><tr>" + "".join("<th>" + escape(label) + "</th>" for label in headers)
             + "</tr></thead><tbody>" + body + "</tbody></table>")
    if details is not None:
        table = "<details><summary>" + escape(details) + "</summary>" + table + "</details>"
    display(HTML(table))


## Setup: measure peak memory
def traced_peak(call):
    """Run ``call()`` and return the peak bytes of Python allocations that tracemalloc saw during it."""
    tracemalloc.start()
    try:
        call()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


## Setup: decode the one-hot outcomes into grid probabilities, and the marginal of the initial state
def grid_probabilities(outcome, points):
    """Probability of each grid point of two variables, from the one-hot bit strings of the exact readout.

    Go deeper A explains the decoding. Outcomes without exactly one excited qubit per variable are left out.
    """
    table = np.zeros((points, points))
    histogram = outcome.data.observations.chunks[0].histogram()
    for index, value in zip(histogram.index_list(), histogram.weights.tolist()):
        bits = format(index, f"0{histogram.width}b")[::-1]  # position q is qubit q
        first, second = bits[:points], bits[points:]
        if first.count("1") == 1 and second.count("1") == 1:
            table[first.index("1"), second.index("1")] += value
    return table


def initial_marginal(points):
    """Probability of each grid value of one variable in the state that QHD starts from (Go deeper C).

    For K = points, the kinetic ground state has amplitude proportional to sin(pi (i+1)/(K+1)) at grid point i.
    """
    amplitude = np.sin(np.pi * np.arange(1, points + 1) / (points + 1))
    return amplitude**2 / np.sum(amplitude**2)


## Setup: projected gradient descent, the classical baseline of the result card
def descent_baseline(objective, variables, bounds, points, starts=500, rate=0.01, iterations=2000):
    """Projected gradient descent: the distinct minima, the random-start success rate, the budget and the grid's valley."""
    clock = perf_counter()
    f = sp.lambdify(variables, objective)
    gradient = sp.lambdify(variables, [sp.diff(objective, v) for v in variables])
    lower, upper = np.array(bounds).T
    budget = {"runs": 0, "evaluations": 0}

    def descend(start):
        point = np.array(start, dtype=float)
        budget["runs"] += 1
        for _ in range(iterations):
            point = np.clip(point - rate * np.array(gradient(*point)), lower, upper)
            budget["evaluations"] += 1
        return point

    coarse = np.stack(np.meshgrid(*(np.linspace(lo, hi, 3) for lo, hi in bounds), indexing="ij"), axis=-1)
    minima = []  # distinct end points from a 3 x 3 set of starts, lowest objective first
    for end in sorted((descend(start) for start in coarse.reshape(-1, 2)), key=lambda p: f(*p)):
        if all(np.linalg.norm(end - point) > 0.05 for point in minima):
            minima.append(end)
    random_starts = np.random.default_rng(1).uniform(lower, upper, size=(starts, 2))
    ends = np.array([descend(start) for start in random_starts])
    grid = [np.linspace(lo, hi, points + 2)[1:-1] for lo, hi in bounds]  # the interior grid points of QHD
    grid_ends = np.array([[descend((gx, gy)) for gy in grid[1]] for gx in grid[0]])
    return dict(f=f, minima=minima, starts=random_starts, grid=grid, iterations=iterations, rate=rate,
                fraction=np.mean(np.linalg.norm(ends - minima[0], axis=1) < 0.05),
                basin=np.linalg.norm(grid_ends - minima[0], axis=-1) < 0.05,
                seconds=perf_counter() - clock, **budget)


## Display only: the result card with its text, maps and steps
def show_card(result, baseline, probability, values, predicted, seconds, peak_bytes):
    """Show the result card: the answer against the references, the quantum and classical cost, the maps and the steps."""
    grid = baseline["grid"]
    start = np.outer(initial_marginal(len(grid[0])), initial_marginal(len(grid[1])))
    best = np.unravel_index(values.argmin(), values.shape)
    point = ", ".join(f"{value:.3g}" for value in result.most_probable_coordinates)
    event = (f"That point is the best of all {values.size} grid points, found by evaluating each one."
             if tuple(result.most_probable_indices) == best else
             f"The best of all {values.size} grid points, found by evaluating each one, holds {probability[best]:.0%}.")
    shots = predicted.quantity("shots").fact.value.numerator
    display(HTML(
        f"<p><strong>Result.</strong> QHD puts {result.most_probable_probability:.0%} of the probability on its most "
        f"probable grid point ({point}). {event} The valley of the global minimum holds "
        f"{probability[baseline['basin']].sum():.0%} of the probability, against "
        f"{start[baseline['basin']].sum():.0%} in the state QHD starts from. Gradient descent reaches the global minimum "
        f"from {baseline['fraction']:.0%} of {len(baseline['starts'])} random starts, because each run stays in the "
        f"valley where it starts. The circuit ran on the <code>{result.data.receipts[0].target.name}</code> simulator, "
        f"with exact readout of every probability. The output is the probability of each grid point, summarized by the "
        f"most probable point and the candidate, not a continuous minimizer.</p>"
        f"<p><strong>Cost.</strong> Quantum: {result.plan.reconstruction.width} qubits, "
        f"{format_value(predicted.quantity('cx').fact.value.numerator)} CX gates predicted before building (an upper bound), "
        f"{'no shots (exact readout)' if shots == 0 else f'{shots:,} shots'}. Classical: peak memory "
        f"{format_bytes(peak_bytes)} of traced Python allocations, planning work "
        f"{result.data.trace.construction_work_reserved:,} units (a planning quantity, not seconds), "
        f"{seconds:.1f} s on this computer. Gradient-descent baseline: {baseline['runs']} runs of "
        f"{baseline['iterations']:,} steps, {baseline['evaluations']:,} gradient evaluations, "
        f"{baseline['seconds']:.1f} s.</p>"))
    spacing = grid[0][1] - grid[0][0], grid[1][1] - grid[1][0]
    extent = (grid[0][0] - spacing[0] / 2, grid[0][-1] + spacing[0] / 2,
              grid[1][0] - spacing[1] / 2, grid[1][-1] + spacing[1] / 2)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    for ax, field, title, cmap in ((axes[0], values, "Objective on the grid", "viridis"),
                                   (axes[1], probability, "QHD probability, exact readout", "magma")):
        image = ax.imshow(field.T, origin="lower", cmap=cmap, extent=extent)
        ax.set(xlabel="x", ylabel="y", title=title)
        fig.colorbar(image, ax=ax)
        for index, minimum in enumerate(baseline["minima"]):
            ax.plot(*minimum, "*" if index == 0 else "X", color="#56B4E9", markersize=14 if index == 0 else 10)
    plt.show()
    steps = (
        f"Tabulated the objective on the {len(grid[0])} interior grid points of each variable and built the grid "
        f"Hamiltonian, with a one-hot register of {len(grid[0])} qubits per variable.",
        f"Built the time-dependent schedule and the {result.plan.method.num_steps}-step product-formula circuit on "
        f"{result.plan.reconstruction.width} qubits, and simulated it on the Aer statevector simulator.",
        "Decoded the outcomes into grid points, set aside the outcomes that encode no grid point, and returned the most "
        "probable grid point and the candidate, the observed grid point with the least evaluated objective.",
    )
    display(HTML("<p><strong>What NWQLib did for you.</strong></p><ol>"
                 + "".join(f"<li>{step}</li>" for step in steps) + "</ol>"
                 + "<p>The stars mark the global minimum, the crosses the local minimum, both found by gradient "
                 "descent.</p>"))

# %%
## Setup: imports
from nwqlib import estimate
from nwqlib.resources import ResourceContext

## Check: gradient descent from many starts, and the objective at every grid point
baseline = descent_baseline(OBJECTIVE, (x, y), BOUNDS, GRID_POINTS)    # classical comparison, about 3 s
grid = baseline["grid"]
values = baseline["f"](*np.meshgrid(*grid, indexing="ij"))            # the objective at every grid point
best = np.unravel_index(values.argmin(), values.shape)                # the best grid point, by evaluating all

## NWQLib: read the joint probability of each grid point from the result
probability = grid_probabilities(result, GRID_POINTS)

## NWQLib: predict the counts from the resource formulas, with no circuit built
predicted = estimate(selected, context=ResourceContext(basis="cx"))

## NWQLib: plan and solve again while tracemalloc records the peak of Python allocations
peak_bytes = traced_peak(lambda: solve(plan(problem, method=method, seed=7), progress=False))

## Display only: the result card
show_card(result, baseline, probability, values, predicted, seconds, peak_bytes)

# %% [markdown]
# **Your own objective.** Section 6 has a template cell for any SymPy objective on a box, and Section 7 adds constraints.
#
# ## 1. Will it run?
#
# **The grid fixes the circuit's size before anything is built, and a run that does not fit is refused with the limit to change.**
#
# - **Input.** The input is a SymPy expression that is real everywhere in a box, the tuple of its variables, and one `(lower, upper)` interval per variable.
# - **Output.** The output is the probability of each grid point. The main solve uses exact readout, in which the simulator computes these probabilities without shot sampling, subject to numerical rounding. `result.most_probable_coordinates` is where the probability concentrates, and `result.candidate` is the observed grid point with the least evaluated objective.
# - **Size.** Each variable takes `num_grid_points` interior grid points. The one-hot encoding uses one qubit per grid point and variable, so $d$ variables with $K$ points each need $dK$ qubits for $K^d$ grid points.
# - **Simulator memory.** The statevector of $w$ qubits takes $16 \cdot 2^w$ bytes. This notebook sets `simulator_memory_mb=16` for the refusal demonstration. The library default is the physical memory of the computer.
# - **Work and memory.** `plan` counts the work and the bytes of the objective tables and the evolution, checks them against `max_work` and `max_bytes` and refuses before forming them (Section 4).
#
#   Work is a nominal measure of classical computation that NWQLib derives from the problem sizes by formula ([work units](../docs/glossary.md#work-units)). It combines estimates such as one unit for each node of the symbolic expression evaluated at each table entry, and it is neither a uniform count of scalar operations nor a time.
#
# The cell asks for 11 grid points per variable, that is, 22 qubits whose state alone takes 64 MiB, and sets `simulator_memory_mb=16`. `solve` refuses before building the circuit, and the error names the limit and the bytes. The remedy here is `execution="classical"`, which evolves the 121 grid amplitudes classically. The solve takes under a second.

# %%
## Setup: imports
from nwqlib.execution import ExecutionLimits

## NWQLib: plan an 11-point grid, solve it with a 16 MiB simulator limit, and print the refusal
DEMONSTRATION_LIMITS = ExecutionLimits(simulator_memory_mb=16)
wide = QHD(num_grid_points=11, num_steps=STEPS, total_time=TOTAL_TIME, schedule=SCHEDULE)
wide_plan = plan(problem, method=wide, seed=7)  # tabulates the objective, builds no circuit
started = perf_counter()
try:
    solve(wide_plan, limits=DEMONSTRATION_LIMITS, progress=False)
except ValueError as refusal:
    print(f"Refused after {perf_counter() - started:.2f} s, before any circuit existed:\n{refusal}")

## NWQLib: plan and solve the 11-point grid classically
host_plan = plan(problem, method=wide, seed=7, execution="classical")  # the remedy: evolve the grid classically
host_result = solve(host_plan, progress=False)

## Check: the objective at every point of the 11-point grid
wide_grid = [np.linspace(lo, hi, 13)[1:-1] for lo, hi in BOUNDS]       # the 11 interior points per variable
wide_values = baseline["f"](*np.meshgrid(*wide_grid, indexing="ij"))

## Display only: grid, qubits, classical cost and the most probable point of the classical solve
# 16 << w equals 16 · 2**w, the bytes of a complex128 state of w qubits.
show_table([
    ("Grid points", host_plan.reconstruction.restricted_dimension, "11 per variable"),
    ("Qubits for circuit execution", wide_plan.reconstruction.width,
     f"Their {format_bytes(16 << wide_plan.reconstruction.width)} complex128 state exceeds the demonstration's "
     f"simulator_memory_mb = {DEMONSTRATION_LIMITS.simulator_memory_mb} MiB"),
    ("Classical workspace", format_bytes(host_plan.reconstruction.workspace_bytes), "Stated by plan before the run"),
    ("Classical work", host_plan.reconstruction.size_units, "Units, a planning quantity, not seconds"),
    ("Most probable grid point", host_result.most_probable_coordinates,
     f"Probability {format_value(host_result.most_probable_probability)}"),
    ("Its objective", host_result.most_probable_objective,
     f"Best of the {wide_values.size} grid points: {format_value(wide_values.min())}"),
], headers=('After switching to execution="classical"', "Value", "Meaning"))

# %% [markdown]
# Raising `simulator_memory_mb`, the remedy that the error message names, would simulate the 22-qubit circuit. That simulation lies beyond this notebook's time budget.
#
# ## 2. What it costs
#
# **`estimate` predicts the quantum cost before the circuit exists, and `plan` and the run record the classical cost.** Quantum cost means qubits, gates and shots, and classical cost means memory, work and time on this computer.
#
# Three functions are involved:
#
# - `estimate` adds up a gate-count formula for each block of the construction that `plan` chose, without building a circuit. The formulas of this construction give no depth, single-qubit or T count.
# - `prepare` builds the circuit without running it.
# - `inspect_resources` compiles a copy of the circuit with Qiskit.

# %%
## Setup: imports
from nwqlib import prepare

## NWQLib: build the circuit without running it, and compile a copy with Qiskit
prepared = prepare(selected, progress=False)
with prepared.run:  # the prepared Run holds the circuit until the block ends
    compiled = prepared.inspect_resources(
        transpile_options={"basis_gates": ["cx", "u"], "optimization_level": 1, "seed_transpiler": 7})

## NWQLib: read the predicted CX count from the estimate
# .fact.value.numerator reads a count that the estimate holds as an exact rational number.
predicted_cx = predicted.quantity("cx").fact.value.numerator

## Display only: predicted and compiled quantum cost
show_table([
    ("Qubits", predicted.quantity("logical_width", location="logical_device").fact.value.numerator,
     compiled["num_qubits"]),
    ("CX gates", f"{format_value(predicted_cx)}, an upper bound", compiled["operations"].get("cx", 0)),
    ("Shots", predicted.quantity("shots").fact.value.numerator, "None: exact readout"),
    ("Single-qubit gates", "not predicted", compiled["operations"].get("u", 0)),
    ("Depth", "not predicted", compiled["depth"]),
    ("T gates", "not predicted", "Not in the cx and u basis"),
], headers=("Quantum cost", "Predicted by estimate", "Compiled circuit"))
print(f"Compiled CX / predicted CX = {compiled['operations'].get('cx', 0) / predicted_cx:.2f} "
      f"(Qiskit optimization level 1).")

# %%
## NWQLib: read the run's record of its classical cost
trace = result.data.trace

## Display only: classical cost before and during the run, and the cost of the baseline
show_table([
    ("Peak memory", f"{format_bytes(predicted.quantity('known_memory', location='host').fact.value.numerator)} "
     "as a coarse circuit-memory estimate on Aer", format_bytes(peak_bytes)),
    ("Objective-table evaluations", selected.reconstruction.support_evaluations, "Done by plan"),
    ("Work [units, a planning quantity, not seconds]",
     f"{format_value(predicted.quantity('construction_work').fact.value.numerator)}, upper bound for the distinct definitions",
     trace.construction_work_reserved),
    ("Stored run data", "Not predicted", format_bytes(trace.data_bytes)),
    ("Time on this computer", "Not predicted", f"{seconds:.2f} s for plan and solve, "
     f"{sum(event.timing.seconds for event in trace.events):.3f} s of it in the simulator call"),
    ("Gradient-descent baseline", f"{baseline['runs']} runs of {baseline['iterations']:,} steps",
     f"{baseline['evaluations']:,} gradient evaluations, {baseline['seconds']:.1f} s"),
], headers=("Classical cost", "Before the run", "Measured or recorded by the run"))

# %% [markdown]
# - **Peak memory** is the largest total of Python allocations, traced with `tracemalloc` while the cell that shows the result card repeats plan and solve. Memory that Aer allocates in C++ is not traced.
#
#   `estimate` uses a coarse circuit-memory formula calibrated on Aer, together with derivation storage. A [Run](../docs/glossary.md#run) compares this estimate with `max_bytes` before building. The estimate is not a process-memory bound or a prediction of the traced peak.
# - **Work.** `estimate` bounds the work counted once for each distinct circuit definition. The run records that contribution plus the work counted for each use of a definition in circuit construction. Here the two contributions are equal, so the recorded total is twice the estimate.
#
#   These are nominal work counts, not measured CPU time. The estimate does not bound the total recorded preparation work.
# - **Baseline budget.** The baseline runs 500 descents from random starts, 9 from a 3 × 3 set of starts to locate the minima, and 36 from the grid points to mark the valley of each.
# - **Not estimated:** physical qubits, error correction, run time on hardware and price.
#
# ## 3. How accurate?
#
# **The answer is checked against a search of every grid point and against the minimum that gradient descent finds.** Each row says which kind of number it is: measured against reference, computed by the simulator, upper bound, or unavailable with its reason.

# %%
## Setup: imports, and the objective as a NumPy function from the baseline
from nwqlib.algorithms.qhd import QHDVerification

f = baseline["f"]

## NWQLib: verify the result against the minimum over every grid point, and read the checked values
check, _ = result.verify(checks=QHDVerification(comparisons=("grid_minimum",)))  # evaluates every grid point
# Each fact of the check names its quantity (item.frame.quantity) and holds its value (item.fact.value.value).
checked = {item.frame.quantity: item.fact.value.value for application in check.applications for item in application.facts}

## NWQLib: read the roundoff bound of the simulated state and the first error term of the Plan
# result.data.receipts[0] is the preparation record of the simulated circuit. Its state_error() returns
# (bound, None), or (None, reason) when no roundoff bound is available.
roundoff, roundoff_reason = result.data.receipts[0].state_error()
# selected.error_model.terms[0] is the first error term of the Plan. Its formula is the text form of the bound, and
# gap_term.fact.fact.reason says why the value is unavailable.
gap_term = selected.error_model.terms[0]

## Analysis: the probability of each grid point in the state that QHD starts from
start = np.outer(initial_marginal(GRID_POINTS), initial_marginal(GRID_POINTS))

## Check: the candidate's objective minus the minimum that gradient descent found
candidate_descent_gap = result.objective - f(*baseline["minima"][0])

## Display only: accuracy table with the kind of each number
show_table([
    ("Best grid point and its objective", ((grid[0][best[0]], grid[1][best[1]]), checked["reference_minimum"]),
     "Reference: every grid point evaluated"),
    ("Most probable point and its objective", (result.most_probable_coordinates, result.most_probable_objective),
     "From the simulated probabilities"),
    ("Most probable point's objective − grid minimum", checked["most_probable_gap"],
     "Measured against reference: every grid point evaluated"),
    ("Candidate's objective − grid minimum", checked["grid_minimum"], "Measured against reference"),
    ("Candidate's objective − continuous minimum", candidate_descent_gap,
     f"Measured against gradient descent. Grid spacing {format_value(grid[0][1] - grid[0][0])}"),
    ("Probability at the best grid point", probability[best],
     f"Computed by the simulator, exact readout. Initial state: {format_value(start[best], 2)}"),
    ("Probability in the global minimum's valley", probability[baseline["basin"]].sum(),
     f"Computed by the simulator. Initial state: {format_value(start[baseline['basin']].sum(), 2)}"),
    ("Probability of an outcome that encodes a grid point", result.valid_probability, "Computed by the simulator"),
    ("Roundoff of the simulated state", roundoff,
     "Upper bound" if roundoff is not None else "Unavailable: " + roundoff_reason),
    ("Objective gap from all error sources", None,
     f"Unavailable: {gap_term.formula}, {gap_term.fact.fact.reason}"),
], headers=("Quantity", "Value", "Kind of number"))

# %% [markdown]
# A grid of 36 points can be searched exhaustively on a classical computer, so the search is the reference here and not a competitor. The comparison with gradient descent concerns the mechanism. QHD moves probability across the barrier, while each descent stays in the valley where it starts.
#
# **The total evolution time trades accuracy for circuit size.** At eight steps per unit time, a shorter evolution has fewer steps and fewer CX gates, and leaves less probability at the best grid point.
#
# The cell solves once more at $T=2$. The solve takes under a second. Go deeper C sweeps the time and the schedule.

# %%
## NWQLib: solve again with total time 2 and 16 steps
short = solve(plan(problem, method=QHD(num_grid_points=GRID_POINTS, num_steps=16, total_time=2.0, schedule=SCHEDULE),
                   seed=7), progress=False)

## NWQLib: predicted CX count and probability at the best grid point, for the short and the main solve
short_rows = [(run.plan.method.total_time, run.plan.method.num_steps,
               estimate(run.plan, context=ResourceContext(basis="cx")).quantity("cx").fact.value.numerator,
               grid_probabilities(run, GRID_POINTS)[best])
              for run in (short, result)]

## Display only: the two solves side by side
show_table(short_rows,
           headers=("Total time T", "Steps", "Predicted CX, upper bound", "Probability at the best grid point"))

# %% [markdown]
# ## 4. How large can I go?
#
# **The local simulator sets the limit for the circuit. Beyond it, `plan` and `estimate` still give the cost.** The table lists the limits this run had and the grid's use of them.
#
# `execution="classical"` evolves the $K^d$ grid amplitudes classically, as in Section 1. Its plan states the workspace and the work before anything runs. The size of this classical evaluation grows as $K^d$, so it suits a few variables. [Planning at scale](resource_estimation_at_scale.ipynb) plans circuits far beyond any simulator.

# %%
## NWQLib: read this run's limits, and plan the classical evaluation of the same grid
limits = trace.limits
host_main = plan(problem, method=method, seed=7, execution="classical")  # nothing runs yet

## Display only: the limits and the cost of the classical evaluation
show_table([
    ("Simulator memory limit", "Physical memory (default)" if limits.simulator_memory_mb is None else f"{limits.simulator_memory_mb:,} MiB",
     f"Default simulator_memory_mb. The {selected.reconstruction.width} qubits of this grid hold a complex128 "
     f"state of {format_bytes(16 << selected.reconstruction.width)}"),
    ("QHD work limit", "No limit (default)" if method.max_work is None else f"{method.max_work:,} work units",
     "max_work, on the counted work of objective tables, products and classical evolution"),
    ("QHD memory limit", "Physical memory (default)" if method.max_bytes is None else format_bytes(method.max_bytes),
     "max_bytes, on the tables, state and workspace that planning counts. The default is the physical memory "
     "that this computer reports, and planning makes no memory check where none is reported"),
    ("Classical evaluation of this grid: workspace", format_bytes(host_main.reconstruction.workspace_bytes),
     "Stated by plan before it runs"),
    ("Classical evaluation of this grid: work", host_main.reconstruction.size_units, "Units, a planning quantity, not seconds"),
], headers=("Limit or cost", "Value", "Meaning"))

# %% [markdown]
# ## 5. What does it assume?
#
# **The runs are noiseless, every count is a logical count, and the answer is a grid point.**
#
# The circuit uses exact readout or is sampled with finite shots without noise (Go deeper B). The same finite-shot request runs with a noise model on the local simulator ([Local Aer](../docs/aer.md)). [Choose a backend](../docs/backends.md) lists the other backends.
#
# The library gives no bound on how far the best grid point lies from the continuous minimum (Section 3). A finer grid lowers the spacing and adds one qubit per point and variable. The grids need not be nested, so the best objective need not improve at every increase.
#
# ## 6. Your own objective
#
# The cell below is the whole workflow without the two valleys. It minimizes a function of three variables on 4 grid points each, and compares the candidate with a search of every grid point. Replace `my_objective`, `my_variables`, `my_bounds` and `my_points` with your own.
#
# - **Input.** The input is a SymPy expression, the tuple of its variables in the order you want them reported, and one `(lower, upper)` interval per variable. The expression must be real everywhere in the box.
# - **Grid.** Each variable takes `num_grid_points` interior points of its interval, spaced `(upper - lower) / (num_grid_points + 1)` apart, so the grid never touches the bounds.
# - **Size limits.** The cell uses $d=3$ variables and $K=4$ points, which give 12 qubits and 64 grid points. Keep $dK$ small enough for the local simulator's memory and the intended runtime, or use `execution="classical"` (Section 1).
# - **Output.** `my_result.most_probable_coordinates` is the most probable grid point, in the order of `my_variables`, and `my_result.most_probable_probability` is its probability. `my_result.candidate` is the observed grid point with the least evaluated objective, and `my_result.objective` is its value. `my_result.marginals.array` holds one row of grid-value probabilities per variable.

# %%
## Setup: imports
import numpy as np
import sympy as sp

from nwqlib import Optimization, plan, solve
from nwqlib.algorithms import QHD
from nwqlib.algorithms.qhd import QuadraticSchedule

## Problem: your objective, its variables, one interval per variable and the grid size
a, b, c = sp.symbols("a b c", real=True)
my_objective = ((a**2 - 1) ** 2 + sp.Rational(3, 10) * a + (b - sp.Rational(1, 2)) ** 2
                + (c + sp.Rational(3, 10)) ** 2 + sp.Rational(1, 2) * a * c)  # your objective
my_variables = (a, b, c)                                                     # its variables, in order
my_bounds = ((-1.5, 1.5), (-1.5, 1.5), (-1.5, 1.5))                          # one interval per variable
my_points = 4                                                                # grid points per variable

## NWQLib: plan and solve
my_plan = plan(Optimization(objective=my_objective, variables=my_variables, bounds=my_bounds),
               method=QHD(num_grid_points=my_points, num_steps=80, total_time=10.0,
                          schedule=QuadraticSchedule(gamma=0.3)), seed=7)  # runs nothing
my_result = solve(my_plan, progress=False)

## Display only: the most probable point and the candidate
print(f"most probable point {np.round(my_result.most_probable_coordinates, 3)}, "
      f"objective {my_result.most_probable_objective:.3g}, probability {my_result.most_probable_probability:.2f} "
      f"(uniform {1 / my_points ** len(my_variables):.3f})")
print(f"candidate {np.round(my_result.candidate, 3)}, objective {my_result.objective:.3g}")

## Check: search of every grid point
my_grid = [np.linspace(lo, hi, my_points + 2)[1:-1] for lo, hi in my_bounds]  # the interior grid points
my_values = sp.lambdify(my_variables, my_objective)(*np.meshgrid(*my_grid, indexing="ij"))
print(f"search of all {my_values.size} grid points: smallest objective {my_values.min():.3g}")

# %% [markdown]
# ## 7. Adding constraints
#
# **A `ConstrainedOptimization` adds equalities $h_i(x)=0$ and inequalities $g_j(x)\le 0$, and `solve_augmented_lagrangian` solves it by a sequence of ordinary QHD solves, called rounds.**
#
# Each round adds multiplier and penalty terms to the objective, runs QHD on that effective objective, reads one point and updates the multipliers and the penalty there. The [QHD guide](../docs/algorithms/qhd_constrained.md#constrained-problems) gives the formulas and their sources.
#
# The cell minimizes $(x-1)^2+(y-1)^2$ on the unit disk $x^2+y^2\le 1$. The continuous solution is $x^\star=(1/\sqrt2,1/\sqrt2)$ with $f^\star=3-2\sqrt2$, where the constraint is active with multiplier $\sqrt2-1$.
#
# On the box $[0,1]^2$ with 4 grid points per variable, the grid has 16 points on 8 qubits. Two of them, $(0.6,0.8)$ and $(0.8,0.6)$, lie on the circle. Every round uses the schedule, steps and total time of the two-valley example.

# %%
## Setup: imports
import sympy as sp

from nwqlib import ConstrainedOptimization
from nwqlib.algorithms import QHD
from nwqlib.algorithms.qhd import QuadraticSchedule, constrained_grid_minimum, solve_augmented_lagrangian

## Problem: the variables, the box and the grid size
x, y = sp.symbols("x y", real=True)
DISK_BOUNDS = ((0.0, 1.0), (0.0, 1.0))  # contains x*, and the grid points (0.6, 0.8) and (0.8, 0.6) lie on the circle
DISK_POINTS = 4                         # per variable: 16 grid points on 8 qubits

## NWQLib: the constrained problem, the QHD settings of every round, and the solve by rounds evolved classically
disk_problem = ConstrainedOptimization(objective=(x - 1) ** 2 + (y - 1) ** 2, variables=(x, y), bounds=DISK_BOUNDS,
                                       inequalities=(x**2 + y**2 - 1,))  # each entry g means g(x, y) <= 0
disk_method = QHD(num_grid_points=DISK_POINTS, num_steps=80, total_time=10.0, schedule=QuadraticSchedule(gamma=0.3))
disk = solve_augmented_lagrangian(disk_problem, qhd=disk_method, execution="classical", seed=7, progress=False)

## NWQLib: the least objective among the feasible grid points, as the reference
disk_reference = constrained_grid_minimum(disk)  # evaluates f and g at all 16 grid points

# %% [markdown]
# With `execution="classical"` the rounds evolve the finite-difference grid model classically and simulate no circuit. A circuit for a round's effective objective also splits the potential, the kinetic operator and the one-hot [links](../docs/algorithms/qhd_guide.md#terms), so its distribution can differ from that of the classical round at the same step count.
#
# The next cell therefore estimates the cost of that circuit for each round and runs it at the same 80 steps. Its table sets the classical work beside the circuit cost and each round's point beside the circuit's probability there.
#
# Compare the two distributions before reading the circuit cost as the cost of reproducing the classical rounds.

# %%
## Setup: imports
from nwqlib import estimate, plan, solve
from nwqlib.resources import ResourceContext

## Check: the continuous solution x* and its objective f(x*)
corner = np.full(2, 1 / np.sqrt(2))  # the continuous solution x*
optimum = 3 - 2 * np.sqrt(2)         # f(x*)

## NWQLib: read the constraint value g at the best point, and compute the point's distance from x*
disk_g = disk.best.evaluation.inequality_residuals[0]
disk_distance = np.linalg.norm(np.array(disk.candidate) - corner)

## NWQLib: plan each round's effective objective for quantum execution, estimate its CX count and run its circuit
# Classical rounds build no circuit. Each circuit here has 8 qubits and uses exact readout.
round_plans = [plan(inner.plan.problem, method=disk_method, seed=7) for inner in disk.results]
round_cx = [estimate(p, context=ResourceContext(basis="cx")).quantity("cx").fact.value.numerator for p in round_plans]
round_circuits = [solve(p, progress=False) for p in round_plans]

## Check: each circuit against its classical round, at the round's point and by the most probable point
round_circuit_p = [grid_probabilities(circuit, DISK_POINTS)[tuple(inner.most_probable_indices)]
                   for circuit, inner in zip(round_circuits, disk.results)]
round_same_point = sum(tuple(circuit.most_probable_indices) == tuple(inner.most_probable_indices)
                       for circuit, inner in zip(round_circuits, disk.results))

## Display only: the result sentence
if disk_reference.gap is None:
    found = "No feasible grid point or no best point is available for this comparison."
elif disk_reference.gap == 0:
    found = (f"The objective at its best point ({format_value(disk.candidate)}) equals the least evaluated objective "
             "among the feasible grid points.")
else:
    found = (f"The objective at its best point ({format_value(disk.candidate)}) has a signed difference of "
             f"{format_value(disk_reference.gap)} from the least evaluated objective among the feasible grid points, "
             f"found at ({format_value(disk_reference.point)}).")
display(HTML(
    f"<p><strong>Result.</strong> The run stopped after {len(disk.iterations)} rounds with status "
    f"<code>{disk.termination}</code>. {found} <code>constrained_grid_minimum</code> evaluates f and g at every grid "
    f"point for this comparison. The best point lies {format_value(disk_distance)} from the continuous solution, with "
    f"an objective {format_value(disk.objective - optimum)} above f*.</p>"))

## Check: f − f* from the identity (1 − √2) g + √2 |p − x*|², with p the best point
disk_identity_gap = (1 - np.sqrt(2)) * disk_g + np.sqrt(2) * disk_distance**2

## Display only: the result table, the meaning of the stopping status and every round
# disk.multipliers() returns the (equality, inequality) multipliers in original units. [1][0] is the multiplier of
# the one inequality.
show_table([
    ("Best point", disk.candidate, f"Round {disk.best.iteration + 1}. x* = {format_value(tuple(corner))}"),
    ("Objective f", disk.objective, f"f* = {format_value(optimum)}"),
    ("Constraint value g", disk_g,
     f"Feasible when g ≤ {format_value(disk.record.feasibility_tolerance)}, on the circle g = 0"),
    ("Least evaluated feasible objective", disk_reference.objective,
     f"{disk_reference.feasible_points} of {disk_reference.grid_points} grid points pass the computed feasibility test"),
    ("Distance to x*", disk_distance,
     f"Grid spacing {format_value((DISK_BOUNDS[0][1] - DISK_BOUNDS[0][0]) / (DISK_POINTS + 1))}"),
    ("f − f*", disk.objective - optimum, f"(1 − √2) g + √2 |p − x*|² = "
     f"{format_value(disk_identity_gap)}"),
    ("Multiplier iterate", disk.multipliers()[1][0],
     f"The method's multiplier after its last round on the {disk_reference.grid_points}-point grid"),
    ("Final penalty", disk.penalty, "Of the last round"),
    ("Point rule, stopping rule", f"{disk.record.options.inner_point}, {disk.record.options.termination}",
     "Defaults of AugmentedLagrangian"),
    ("Classical work", f"{disk.resources.table_evaluations} objective-table evaluations, "
     f"{disk.resources.evolution_work:,} units of classical-evolution work (a planning quantity, not seconds)",
     "QHD planning checks each counted part of a round's work against max_work before running it, here "
     + ("no limit (the default)" if disk_method.max_work is None else f"{disk_method.max_work:,}")),
    ("Circuit cost of a quantum run", f"{len(round_cx)} circuits of {disk.resources.width} qubits, at most "
     f"{sum(round_cx):,} CX gates", f"Per round {' / '.join(format_value(cx) for cx in round_cx)}, upper bounds from a "
     f"Plan built for quantum execution of each round's effective objective with {disk_method.num_steps} steps"),
    ("Probability of each round's point, classical round",
     " / ".join(format_value(inner.most_probable_probability) for inner in disk.results),
     f"Circuit of that round at {disk_method.num_steps} steps: "
     + " / ".join(format_value(p) for p in round_circuit_p)
     + f". The circuit's most probable point is the round's point in {round_same_point} of {len(round_circuits)} rounds"),
])
# disk.report()["statements"][0] is the first statement of the run's report, which explains its status.
display(HTML("<p><strong>What the status means.</strong> " + escape(disk.report()["statements"][0]) + "</p>"))
show_table([(item.iteration + 1, item.penalty, item.inequality_multipliers[0], item.evaluation.point,
             item.evaluation.probability, item.evaluation.inequality_residuals[0], p, circuit.most_probable_coordinates)
            for item, p, circuit in zip(disk.iterations, round_circuit_p, round_circuits)],
           headers=("Round", "Penalty", "Multiplier used", "Point read", "Its probability", "g at the point",
                    "Circuit's probability there", "Circuit's most probable point"),
           details="Every round")

# %% [markdown]
# **The stopping status says why the run ended, and it is not an optimality certificate, even on the grid.** `constrained_grid_minimum` evaluates $f$, $h$ and $g$ on all $K^d$ grid points and finds the least evaluated objective among those that pass the computed feasibility test. It suits small grids.
#
# <details><summary>The returned point against the continuous solution, and what the grid check establishes</summary>
#
# For every point $p$,
#
# $$f(p)-f^\star=(1-\sqrt2)\,g(p)+\sqrt2\,\lVert p-x^\star\rVert^2.$$
#
# This holds because the Lagrangian $f+(\sqrt2-1)\,g$ is a quadratic that equals $f^\star$ at $x^\star$, where $g=0$, has a vanishing gradient there and has a Hessian equal to $2\sqrt2$ times the identity.
#
# A point on the circle, where $g=0$, lies above $f^\star$ by $\sqrt2$ times its squared distance from $x^\star$. A point inside the disk, where $g<0$, adds $(\sqrt2-1)\lvert g\rvert$.
#
# The grid points $(0.6,0.8)$ and $(0.8,0.6)$ have $g=0$ in exact arithmetic, so a computed $g$ of order $10^{-16}$ at either one is rounding.
#
# The multiplier that the run reports is the method's iterate after its last round on the 16-point grid. Nothing requires it to equal the continuous multiplier $\sqrt2-1$.
#
# The signed difference of `constrained_grid_minimum(result)` subtracts the freshly evaluated minimum from the best objective recorded in the result.
#
# That difference can be negative, including when the result's best point belongs to the evaluated feasible grid, because the two values can have different rounding errors. An off-grid or infeasible best point gives no conclusion about optimality on the grid.
#
# The signed difference compares evaluated values. A bound for the mathematical objective requires bounds for objective-evaluation error and an appropriate feasible comparison set, and no conclusion about the continuous problem follows.
#
# If no grid point passes computed feasibility, the point, objective and gap that `constrained_grid_minimum(result)` returns are `None`. The gap is also `None` when the result has no best point.
#
# `constrained_grid_minimum(result)` checks the memory that its evaluation needs before evaluating, and its work when you pass `max_work`.
#
# </details>
#
# ### Your own constraints
#
# - **Constraints.** Each entry of `equalities` is a SymPy expression $h$ with $h=0$, and each entry of `inequalities` is an expression $g$ with $g\le 0$. A problem with an equality must set `feasibility_tolerance`, because a grid seldom contains a point where $h=0$ exactly.
# - **Options.** `options=AugmentedLagrangian(...)`, imported from `nwqlib.algorithms.qhd`, sets the penalty, the tolerances, scales for constraints in different units, the [point rule](../docs/algorithms/qhd_guide.md#terms) and the stopping rule. Go deeper D covers slack variables for inequalities.
# - **Cost.** Each round is one QHD solve on the same grid, and a run makes at most `max_iterations` of them. A larger penalty can increase the effective objective's range and the counted work of classical evolution. The range need not increase monotonically, because the objective, multiplier term and penalty can cancel.
# - **Refusal.** A later round whose planning exceeds `max_work` ends the run with status `inner_failed`.
#
# ## 8. What NWQLib adds
#
# - **Planning beyond simulation.** `plan` and `estimate` work at sizes no simulator holds ([Planning at scale](resource_estimation_at_scale.ipynb)).
# - **The formula behind every number.** Each predicted count comes from a gate-count formula per block ([Mathematics](../docs/mathematics.md)). Section 2 sets the CX upper bound beside the compiled circuit, and [Planning at scale](resource_estimation_at_scale.ipynb) compares the formulas with compiled circuits at small sizes.
# - **One argument switches the execution or the encoding.** `execution="classical"` evolves the grid classically instead of simulating the circuit (Sections 1 and 7). `QHD(encoding="binary")` uses $\log_2 K$ qubits per variable on a periodic grid (Go deeper D).
# - **Saved and reloaded.** A saved result reloads with its plan, and its numbers can be recomputed from it (Appendix B).
#
# [Why NWQLib](../docs/why_nwqlib.md) compares this workflow with other packages.
#
# ## Go deeper
#
# ### A. The probability of every grid point
#
# **How do the outcome bit strings become grid points, and how much probability lies in each valley?** This section decodes the exact readout of the main solve and runs no new solve.
#
# Each outcome of the 12-qubit register is a bit string. Qubits 0 to 5, the six rightmost characters, encode $x$, and qubits 6 to 11 encode $y$. A valid outcome has exactly one excited qubit in each group, whose position in the group is the grid index.
#
# For each variable, `result.marginals` gives its probability at each grid value after summing the joint probabilities over all the other variables. The map in the result card shows the joint probability of each grid point. Computing that probability needs the bit strings of `result.data.observations`, and the helper `grid_probabilities` in the collapsed cell above the result card decodes them. The table lists the five most probable outcomes.

# %%
## NWQLib: read the histogram of the exact readout, and its five most probable outcomes
# result.data.observations.chunks[0] is the first part of the observations, here the probabilities of the exact
# readout. Its histogram() lists the outcome indices with their weights.
histogram = result.data.observations.chunks[0].histogram()
outcomes = sorted(zip((format(index, f"0{histogram.width}b") for index in histogram.index_list()),
                      histogram.weights.tolist()), key=lambda item: -item[1])[:5]

## Analysis: decode the grid indices of each outcome, reading the bit string from qubit 0
top_outcome_rows = [(bits, tuple(bits[::-1][j * GRID_POINTS:(j + 1) * GRID_POINTS].index("1") for j in range(2)),
                     value) for bits, value in outcomes]

## Display only: the five most probable outcomes
show_table(top_outcome_rows,
           headers=("Bit string, qubit 0 rightmost", "Grid index (x, y)", "Probability"))

## Check: row sums of the joint probability against the marginal of x in result.marginals
marginal_x_difference = np.abs(probability.sum(axis=1) - result.marginals.array[0]).max()

## Display only: probability in each valley, and how the most probable point is selected
show_table([
    ("Probability in the valley of the global minimum", probability[baseline["basin"]].sum(),
     f"{baseline['basin'].sum()} grid points from which gradient descent reaches it"),
    ("Probability in the other valley", probability[~baseline["basin"]].sum(), "The remaining grid points"),
    ("Largest difference from result.marginals", marginal_x_difference,
     "Row sums of the joint probability against the marginal of x"),
])
show_table([
    ("Computed probability maximizer", result.probability_maximizer_coordinates,
     "Largest computed probability, lexicographically first on exact ties"),
    ("Tie representative", result.most_probable_coordinates, "The most probable point that the result reports"),
    ("Tie window and deficit", (result.most_probable_tie_window, result.most_probable_deficit),
     "Numerical window of the selection, and how far the point lies below the computed maximum"),
    ("Mode status", result.mode_status, "Unresolved when another positive observed valid point passes the tie test"),
    ("Expected objective", result.expected_objective, f"Initial state: {format_value((start * values).sum())}"),
], details="How the most probable point is selected")

## Display only: the marginal of each variable against that of the initial state
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), layout="constrained")
for ax, name, points, marginal in zip(axes, ("x", "y"), grid, result.marginals.array, strict=True):
    ax.bar(points, marginal, width=0.8 * (points[1] - points[0]), color="#0072B2")
    ax.plot(points, initial_marginal(len(points)), "o:", color="0.5", label="Initial state")
    ax.set(xlabel=name, ylabel="Probability", ylim=(0, 1), title=f"Marginal of {name}, exact readout")
    ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# ### B. A finite number of measurements
#
# **What does a run on hardware return, and how often does it miss the best grid point?** The cell runs one solve with 20 shots on the noiseless Aer simulator. The solve takes under 2 s.
#
# Each shot measures the encoded register. An outcome of the one-hot register can encode no grid point, and the analysis reports the probability of such invalid outcomes separately. The sampled candidate has the least evaluated objective among the valid outcomes observed at least once and is unavailable if none was observed.
#
# For a fixed circuit and a success event with unconditional probability $p$, $S$ independent repetitions all miss it with probability $(1-p)^S$. The table takes as the event a shot at the best grid point, with $p$ its probability from the exact readout of Go deeper A, and $S=20$.

# %%
## NWQLib: plan and solve with 20 shots
sampled = solve(plan(problem, method=method, shots=20, seed=7), progress=False)

## Display only: the sampled candidate, and the chance that 20 shots all miss the best grid point
show_table([
    ("Candidate", sampled.candidate, "Least evaluated objective among the sampled valid outcomes"),
    ("Objective at the candidate", sampled.objective, f"Best grid value {format_value(values[best])}"),
    ("Fraction of samples at the candidate", sampled.candidate_probability, "Empirical"),
    ("Valid one-hot fraction", sampled.valid_probability, "Fraction of samples that encode a grid point"),
    ("Chance that 20 shots all miss the best grid point", (1 - probability[best]) ** 20,
     f"(1 − p)^20 with p = {format_value(probability[best])}, its exact probability"),
])

# %% [markdown]
# **On an IBM device.** The QHD run on an IBM device minimized $(x-0.2)^2$ on a four-point periodic grid of $[-1,1)$ with the binary encoding, two qubits and two steps, and sampled one circuit 2,000 times.
#
# The run measured how much probability the device kept on the best grid point, compared with the exact final state, rather than the full probability plot of Go deeper A. [Runs on IBM hardware](../docs/ibm.md#runs-on-ibm-hardware) gives the result of that run beside the exact value.
#
# The [IBM hardware workflow notebook](ibm_hardware_run.ipynb) goes through the steps of such a run, from the plan and its limits to reopening it after an interruption, with your own saved IBM account.
#
# ### C. The Hamiltonian and how the schedule decides success
#
# **How do the total time and the schedule strength $\gamma$ change the probability at the best grid point?** The cell repeats the solve for five total times and three schedule strengths, keeping eight product-formula steps per unit time. The 15 solves take about 12 s.
#
# QHD evolves a wavefunction $\psi(x,y,t)$ under the time-dependent Hamiltonian
#
# $$H(t)=\frac{1}{1+\gamma t^2}\left(-\frac{\nabla^2}{2}\right)+\left(1+\gamma t^2\right)f(x,y).$$
#
# The kinetic term moves amplitude between neighboring points. Both schedule weights start at 1. For $\gamma>0$, the kinetic weight decreases relative to the potential weight as time passes. The plot below shows how this changes the probability at the lowest grid point for this objective.
#
# On the grid, the kinetic term becomes hopping between neighboring grid points. The evolution uses `STEPS` steps of a second-order product formula, with each step's schedule weights taken at its midpoint time.
#
# The example starts from the ground state of the kinetic term on the interior Dirichlet grid. Its amplitude at grid point $i$ of each variable is proportional to $\sin\bigl(\pi(i+1)/(K+1)\bigr)$ for $K$ grid points. `QHD(initial_state=UniformState())` starts from the uniform superposition of [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1) instead.
#
# <details><summary>Sources of the Hamiltonian, the schedule and the encoding</summary>
#
# QHD is due to [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1). The Hamiltonian is their Eq. (1), with the weights $e^{\varphi_t}=1/(1+\gamma t^2)$ and $e^{\chi_t}=1+\gamma t^2$. The ratio of the weights, $(1+\gamma t^2)^{-2}$, tends to zero for $\gamma>0$, as the paper requires after Eq. (1).
#
# This quadratic schedule, NWQLib's default `QuadraticSchedule`, is the one recommended for general nonconvex problems by [Kushnir et al. (2025)](https://arxiv.org/abs/2409.03121v1), Sec. 2.1. [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1) use the cubic schedule of Eq. (C.4) for the numerical experiments of App. C.2.1. `CubicSchedule` provides that schedule.
#
# The hopping term uses the central-difference stencil of [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1), Eq. (F.7). The potential follows the occupation-operator encoding of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Sec. IV.A, Eqs. (9)–(10). The source map of the [QHD guide](../docs/algorithms/qhd_guide.md) gives the source of each step, with the paper location and page where one exists.
#
# </details>

# %%
## Setup: five total times and three schedule strengths
times, gammas = (1.0, 2.0, 5.0, 10.0, 20.0), (0.0, 0.3, 1.0)

## NWQLib: one solve for each total time and schedule strength, eight steps per unit time
sweep = [[solve(problem, method=QHD(num_grid_points=GRID_POINTS, num_steps=int(8 * time), total_time=time,
                                    schedule=QuadraticSchedule(gamma=gamma)), seed=7, progress=False)
          for gamma in gammas] for time in times]

## NWQLib: read the probability at the best grid point from each solve
success = np.array([[grid_probabilities(item, GRID_POINTS)[best] for item in row] for row in sweep])

## Display only: probability at the best grid point against the total time
fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
for column, gamma in enumerate(gammas):
    ax.plot(times, success[:, column], "o-", label=f"γ = {gamma:g}")
ax.axhline(start[best], color="0.5", linestyle=":", label="Initial state")
ax.set(xscale="log", xticks=times, xticklabels=[format_value(t) for t in times], xlabel="Total time T",
       ylabel="Probability at the best grid point", ylim=(0, 1), title="Effect of the schedule, exact readout")
ax.legend(fontsize=9)
plt.show()

# %% [markdown]
# With $\gamma=0$ both weights remain constant. Among the five sampled durations, $\gamma=1$ concentrates probability at the best grid point sooner than $\gamma=0.3$, but gives a lower probability there at the final sampled time $T=20$.
#
# ### D. Slack variables for inequality constraints
#
# **When does an inequality become an extra grid variable, and what does it cost?** The first cell plans round 0 of three options and runs nothing. The second solves the disk problem of Section 7 with a slack variable, classically.
#
# #### The three inequality forms
#
# The three options of `inequality_form` are:
#
# - `AugmentedLagrangian(inequality_form="phr")` is the default. It uses the Powell–Hestenes–Rockafellar (PHR) term for every kept inequality, that is, every inequality that preprocessing has not turned into a box bound (`absorb_bounds=True`).
# - `inequality_form="slack"` requests explicit slack coordinates, except where a test on the grid shows that the PHR term equals its quadratic or its constant branch.
# - `inequality_form="auto"` selects a representation by the execution rule under *Automatic selection* below.
#
# Each round of Section 7 solves an inner problem, the QHD problem of its effective objective, and the outer iteration updates the multipliers and the penalty between rounds.
#
# Each converted inequality $g_j\le0$ appends one slack coordinate to the inner problem, after the original variables and in constraint order. The slack belongs to the normalized inequality $G_j=g_j/s_{g,j}$, where $s_{g,j}$ is the scale of that inequality (`inequality_scales`, 1 by default).
#
# An unsimplified PHR term involving $r$ variables needs a [support table](../docs/algorithms/qhd_guide.md#terms) with $K^r$ entries. If the normalized inequality is additively separable after grouping by variable, expanding its slack term produces supports of at most two variables.
#
# #### Planning round 0 of each form
#
# The cell plans the three options for the affine family of the [QHD guide](../docs/algorithms/qhd_constrained.md#slack-variables-for-inequality-constraints), $f=\sum_i(x_i-1/2)^2$ and $g=\sum_i x_i-3\le 0$ on $[0,1]^8$. It uses the binary periodic grid with $K=4$ points per variable, one step and total time 0.001.
#
# `plan_augmented_lagrangian(problem, *, qhd, options, execution, shots, seed)` returns `(preprocessing, representation, plan)` for an unrefined round 0. It performs preprocessing, representation selection and QHD planning, with no Run, circuit preparation, evolution or grid-reference solve. Its counts are planning and resource-formula results, not runtime measurements.

# %%
## Setup: imports
from nwqlib.algorithms.qhd import AugmentedLagrangian, plan_augmented_lagrangian

## NWQLib: the 8-variable affine problem, planned for round 0 in each of the three forms
xs = sp.symbols("x0:8", real=True)
affine = ConstrainedOptimization(objective=sum((v - sp.Rational(1, 2)) ** 2 for v in xs), variables=xs,
                                 bounds=((0.0, 1.0),) * 8, inequalities=(sum(xs) - 3,))  # g <= 0
binary_qhd = QHD(num_grid_points=4, encoding="binary", boundary="periodic", num_steps=1, total_time=0.001)
round0 = {form: plan_augmented_lagrangian(affine, qhd=binary_qhd, options=AugmentedLagrangian(inequality_form=form),
                                          execution="quantum", seed=7)  # plans round 0 only and runs nothing
          for form in ("phr", "slack", "auto")}

## NWQLib: read the size of each form's plan, and estimate its CX count per circuit
rows = []
for form, (_, representation, round_plan) in round0.items():
    tables = round_plan.reconstruction.support_values  # one table of objective values per support
    form_cx_estimate = estimate(round_plan, context=ResourceContext(basis="cx"))
    rows.append((form, "no representation" if representation is None else ", ".join(representation.forms),
                 len(round_plan.problem.variables), round_plan.reconstruction.width,
                 max(len(table.support) for table in tables), sum(len(table.values) for table in tables),
                 form_cx_estimate.quantity("cx").fact.value.numerator))

## Display only: the three forms side by side
show_table(rows, headers=("inequality_form", "Form of g", "Inner variables", "Qubits", "Largest support",
                          "Table entries", "CX per circuit, planned"))

## NWQLib: read the one trial conversion of automatic selection
# round0["auto"] is (preprocessing, representation, plan). The representation records the one trial in .trials.
trial, = round0["auto"][1].trials

## Display only: the costs of the trial, and whether automatic selection accepted it
show_table([("Planned classical work", trial.current_work, trial.trial_work),
            ("CX per circuit", trial.current_cx, trial.trial_cx)],
           headers=("Automatic selection, planning only", "Current form: PHR", "Trial: one slack variable"))
display(HTML(f"<p>Trial accepted: {trial.accepted}, {escape(trial.reason)}.</p>"))

# %% [markdown]
# #### Automatic selection
#
# Automatic conversion is enabled only for `execution="quantum"`. This includes [Plans](../docs/glossary.md#plan) that will run on Aer and quantum planning without execution. Automatic conversion makes one deterministic pass through the kept inequalities in their original order.
#
# Each trial adds one slack to the representation accepted so far. When planning refuses neither Plan, the rule accepts the trial only if both of these hold:
#
# - the planned classical work and the CX count per circuit are both no larger,
# - at least one of them is strictly smaller.
#
# The classical work compared is the work counted by QHD's symbolic and table checks plus the circuit construction work. It is a planning quantity, not a runtime measurement or a sum of the work of all trials.
#
# Quantum Plans use this circuit-cost rule even when their eventual backend is a statevector simulator, so a lower CX count alone does not promise a faster Aer run.
#
# For 14 original variables of the same family, the [QHD guide](../docs/algorithms/qhd_constrained.md#slack-variables-for-inequality-constraints) reports that PHR was refused before its table was formed, while forced slack required 1,830 CX per circuit. These are planning numbers from the guide, not runs of this notebook.
#
# #### Classical execution
#
# Under `execution="classical"`, automatic selection keeps every inequality in PHR form for both classical evaluations:
#
# - `theory_flavor="schrodinger"`, the default, applies the exponential of each step's grid Hamiltonian.
# - `theory_flavor="split_step"` is a symmetric split-step product.
#
# The state of either evaluation, restricted to the grid points, has $K^d$ amplitudes and becomes $K^{d+m_s}$ with $m_s$ added slack axes.
#
# Forced slack remains available under both executions. The next cell therefore solves the disk problem of Section 7 again with `inequality_form="slack"` and `execution="classical"`, and compares its result with `constrained_grid_minimum`.

# %%
## NWQLib: solve the disk problem with a slack variable, classically
slack_disk = solve_augmented_lagrangian(disk_problem, qhd=disk_method, execution="classical", seed=7, progress=False,
                                        options=AugmentedLagrangian(inequality_form="slack"))

## NWQLib: compare with the least feasible objective on the grid, and read the form of each inequality per round
slack_check = constrained_grid_minimum(slack_disk)  # the same 16-point comparison as for the PHR run
slack_forms = slack_disk.report()["inequality_forms"]  # per round, the form of each inequality by problem position

## Display only: the result sentence and a table of every round
display(HTML(
    f"<p><strong>Result with a slack variable.</strong> The run stopped after {len(slack_disk.iterations)} rounds "
    f"with status <code>{slack_disk.termination}</code> at the point ({format_value(slack_disk.candidate)}) with "
    f"objective {format_value(slack_disk.objective)}. Its signed difference from the least evaluated feasible "
    f"objective of <code>constrained_grid_minimum</code> is {format_value(slack_check.gap)}. The PHR run of Section 7 "
    f"stopped after {len(disk.iterations)} rounds at ({format_value(disk.candidate)}).</p>"))
show_table([(item.iteration + 1, ", ".join(slack_forms[item.iteration]["forms"].values()),
             [(axis.upper, axis.spacing) for axis in item.representation.slacks],
             slack_forms[item.iteration]["slack_error_bound"], item.evaluation.point, item.evaluation.slack_point,
             item.evaluation.probability, item.evaluation.inequality_residuals[0],
             (item.evaluation.effective_value, item.evaluation.effective_value_source),
             (item.evaluation.inner_value, item.evaluation.inner_value_source))
            for item in slack_disk.iterations],
           headers=("Round", "Form of g", "Slack box end U and spacing h", "Slack-grid bound", "Projected point x",
                    "Slack coordinate s", "Probability of the joint point", "g at x", "effective_value, source",
                    "inner_value, source"))

# %% [markdown]
# #### Point and multiplier update with a slack variable
#
# The slack changes the inner problem, and the outer iteration remains that of the PHR algorithm. The round selects a [joint inner point](../docs/algorithms/qhd_guide.md#terms), projects it to $x$, and evaluates the original $f$, $h$ and kept $g$ there.
#
# The tentative multipliers are `lambda+ = lambda_bar + rho H(x)` and `mu+ = max(0, mu_bar + rho G(x))`, where:
#
# - H and G are the equality and inequality residuals divided by their scales,
# - lambda_bar and mu_bar are the multipliers that the round entered with,
# - rho is the round's penalty.
#
# The safeguard, penalty rule, stopping tests and stationarity diagnostic use those projected original residuals. The sampled slack and $G_j(x)+s_j$ do not replace them.
#
# The slack coordinate has the units of normalized $G_j$, so the corresponding original-unit expression is $g_j(x)+s_{g,j}s_j$.
#
# <details><summary>The slack minimizer and the PHR term</summary>
#
# For $G_j=g_j/s_{g,j}$, entering multiplier $\bar\mu_j\ge 0$ and penalty $\rho>0$, define the PHR term $P_j$. The continuous slack minimizer and its value satisfy
#
# $$P_j(t)=\frac{[\bar\mu_j+\rho t]_+^2-\bar\mu_j^2}{2\rho},\qquad s_j^*(x)=[-G_j(x)-\bar\mu_j/\rho]_+,\qquad \min_{s_j\ge0}\left\{\bar\mu_j(G_j(x)+s_j)+\frac\rho2(G_j(x)+s_j)^2\right\}=P_j(G_j(x)).$$
#
# The identity also holds with an upper cap containing this minimizer. [Proposition 54](../docs/mathematics.md#r54) proves the partial-minimization identity and distinguishes it from the dynamics of a joint QHD evolution.
#
# </details>
#
# #### Reading the table
#
# For any round with an [`InnerRepresentation`](../docs/algorithms/qhd_guide.md#terms), including one with no added slack, `effective_value` is the PHR value $L_k$, the effective objective of round $k$, evaluated from the original $f$, $h$ and kept $g$ at the projected point. Its `effective_value_source` is `evaluated`.
#
# `inner_value` and `inner_value_source` record separately the value of the inner objective at the selected joint point and its `table` or `evaluated` source. `most_probable` selects a joint grid mode, whose projection need not be the mode of the marginal distribution on $x$.
#
# The recorded probability, tie deficit and [tie window](../docs/algorithms/qhd_guide.md#terms) belong to the selected joint inner grid point. They are not marginal probabilities or tie diagnostics after summing over the slack coordinates.
#
# #### The slack grid and its bound
#
# Each slack uses the common `num_grid_points`, `boundary` and `boundary_points` of the QHD [Method](../docs/glossary.md#method), with no separate slack-grid setting. A Dirichlet slack box has upper end $U=U_0$.
#
# The cap $U_0=\max(0,-\ell)$ contains every required continuous slack on the grid of the original preprocessed box, for every nonnegative entering multiplier and positive penalty. Here $\ell$ is a lower bound of the normalized inequality on the grid.
#
# For each converted inequality, `SlackAxis.error_bound` holds an upward-rounded evaluation of the slack-grid excess formula, using this round's entering multiplier and penalty.
#
# Read as a bound on the excess from finite-grid rather than continuous slack minimization, `SlackAxis.error_bound` requires the cap and mesh assumptions stated in the [QHD guide](../docs/algorithms/qhd_constrained.md#slack-variables-for-inequality-constraints). It establishes no bound on the quality of a point that QHD selects, on the error of the probability distribution or on the continuous constrained optimum.
#
# `InnerRepresentation.error_bound` is the sum of the per-axis bounds, rounded upward again. `report()` includes this total slack-grid bound, which the table shows.
#
# #### Limits and recommended use
#
# A finite slack grid, its additional kinetic operator and the selected point can change the projected distribution and multiplier trajectory. They do not establish the inner-minimization assumptions of the convergence or objective-gap statements in [Result 46 and Proposition 47](../docs/mathematics.md#r46).
#
# The default is `phr`, and `auto` and `slack` are explicit choices, because the automatic rule has no criterion of solution quality.
#
# If you choose `auto` or `slack`, compare the best feasible objective with `constrained_grid_minimum` when the unrefined original grid can be enumerated within its work and memory limits. A comparison with PHR alone can miss a gap shared by both formulations.
#
# ## Appendix
#
# ### A. The full resource estimate
#
# The table lists every quantity that the resource formulas of this construction determine, and the last line names the gate metrics they leave unknown.

# %% jupyter={"source_hidden": true}
## Display only: labels of the resource metrics for Appendix A
RESOURCE_LABELS = {
    "logical_width": "Qubits", "system": "System qubits", "clean_ancilla": "Ancilla qubits",
    "cx": "CX gates", "calls": "Block invocations", "preparation_components": "Single-qubit factors of product-state loading",
    "known_memory": "Coarse circuit-memory estimate on Aer [bytes]",
    "construction_work": "Classical construction work [size units]",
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
## Display only: the full resource estimate of the main solve
show_estimate(predicted)

# %% [markdown]
# The CX and rotation counts add up the blocks of every step. `step_blocks` lists the blocks of one step in the order the circuit applies them, each with its qubits, angle, construction and CX count.

# %%
## Setup: imports
from collections import Counter

from nwqlib.algorithms.qhd import step_blocks

## NWQLib: list the blocks of step 0
first_step = step_blocks(selected, 0)

## Display only: the first six blocks, and the number of blocks of each kind
show_table([(block.kind, block.support, block.angle, block.provider, block.cx) for block in first_step[:6]],
           headers=("Block", "Qubits", "Angle [rad]", "Construction", "CX"), digits=6)
print(", ".join(f"{count} {kind}" for kind, count in Counter(block.kind for block in first_step).items())
      + f" blocks in step 0 of {selected.method.num_steps}.")

# %% [markdown]
# ### B. A saved result, reloaded and recomputed
#
# `result.save` saves the plan, the tabulated objective and the probabilities of the readout. Loading restores them without evaluating the objective or repeating the evolution. The cell recomputes the grid probabilities and the candidate from the loaded result and compares them with those of the result card.

# %%
## Setup: imports
from pathlib import Path
from tempfile import mkdtemp

from nwqlib import load_result

## NWQLib: save the result to a temporary folder and load it back
restored = load_result(result.save(Path(mkdtemp()) / "two-valleys-qhd"))

## Check: grid probabilities recomputed from the loaded result against those of the result card
restored_difference = np.abs(grid_probabilities(restored, GRID_POINTS) - probability).max()

## Display only: the comparison, and the identifiers of the saved records
show_table([
    ("Largest probability difference, recomputed from the loaded result", restored_difference,
     "Equal to the card's probabilities" if restored_difference == 0 else "Differs from the card's probabilities"),
    ("Candidate of the loaded result", restored.candidate,
     "Equal to the card's candidate" if restored.candidate == result.candidate else "Differs"),
])
show_table([
    ("Plan identifier", result.plan_id, "The objective, the configured method and the requested output"),
    ("Result identifier", result.content_id, "This result and the observations it used"),
], details="Identifiers of the saved records")

# %% [markdown]
# ## References
#
# Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.
#
# - Kushnir, S., Leng, J., Peng, Y., Fan, L., & Wu, X. (2025). QHDOPT: A Software for Nonlinear Optimization with Quantum Hamiltonian Descent. INFORMS Journal on Computing, 37(1), 107–124. [arXiv:2409.03121v1](https://arxiv.org/abs/2409.03121v1) [doi:10.1287/ijoc.2024.0587](https://doi.org/10.1287/ijoc.2024.0587)
# - Leng, J., Hickman, E., Li, J., & Wu, X. (2023). Quantum Hamiltonian Descent. [arXiv:2303.01471v1](https://arxiv.org/abs/2303.01471v1)
# - Wu, Z., Li, M., Zheng, M., Wang, M., Liu, J., Stein, S., Li, A., Chen, Y., & Liu, C. (2026). Benchmarking and Resource Analysis for Augmented-Lagrangian Quantum Hamiltonian Descent. [arXiv:2605.12066v1](https://arxiv.org/abs/2605.12066v1)
