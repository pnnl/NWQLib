# %% [markdown]
# # Solve Ax = b on a quantum circuit: steady heat in a plate
#
# A metal plate with cold edges is warmed by two small heaters. On a $4\times4$ grid, its steady temperature solves a 16-unknown linear system $Ax=b$. This notebook solves it with NWQLib's quantum linear system solver (QLS) and checks the answer against `numpy.linalg.solve`.
#
# Install with `python -m pip install "nwqlib[aer,notebook]"`. To work on NWQLib itself, run `python -m pip install -e ".[aer,notebook]"` in a clone of the repository instead.
#
# The notebook simulates at most 12 qubits and runs in about 12 s on an Apple M3 Max with 36 GiB of memory (Python 3.12.14, Qiskit 2.6.2, Aer 0.18.2).
#
# > **How to read this notebook.** The next cells solve the plate and show the answer with its cost.
# >
# > - Sections 1 to 5: will it run, what it costs, how accurate, how large, what it assumes
# > - Section 6: your own $A$ and $b$
# > - Section 7 and Go deeper A to E: what NWQLib adds, the method in detail
# > - Appendix A and B: the full resource estimate and a saved result

# %%
## Setup: imports
from time import perf_counter

import numpy as np

from nwqlib import LinearSystem, plan, solve
from nwqlib.algorithms import QLS

## Problem: plate grid, heaters and requested accuracy
GRID = 4                              # interior points per side: 16 unknowns on 4 system qubits
HEATERS = {(1, 1): 1.0, (2, 3): 0.5}  # grid point (row, column) -> heating power, arbitrary units
EPSILON = 0.01                        # requested accuracy of the inverse polynomial

## Problem: assemble A and b for the plate
# The steady heat equation -∇²u = f with u = 0 on the edges gives the 5-point Laplacian A and b = h² f.
h = 1 / (GRID + 1)
chain = 2 * np.eye(GRID) - np.eye(GRID, k=1) - np.eye(GRID, k=-1)
A = np.kron(chain, np.eye(GRID)) + np.kron(np.eye(GRID), chain)
source = np.zeros((GRID, GRID))
for (row, column), power in HEATERS.items():
    source[row, column] = power
b = h**2 * source.ravel()

## NWQLib: plan and solve the plate, timed
started = perf_counter()
problem = LinearSystem(A=A, b=b)
selected = plan(problem, method=QLS(epsilon_inv=EPSILON), seed=7)  # selects the construction, runs nothing
result = solve(selected, progress=False)                           # builds and simulates the circuit
seconds = perf_counter() - started
x = np.asarray(result.x).real                                      # temperatures, physical scale restored

## Check: classical reference and relative error
reference = np.linalg.solve(A, b)                                  # the classical answer, for comparison only
plate_error = np.linalg.norm(x - reference) / np.linalg.norm(reference)

## Display only: one summary line
# selected.reconstruction records what plan chose and computed, such as the encoding, κ, the polynomial
# and the circuit width.
print(f"Hottest point {x.max():.4g}, relative error {plate_error:.2%} "
      f"against numpy.linalg.solve, on {selected.reconstruction.width} qubits with exact readout")

# %% jupyter={"source_hidden": true}
# Helpers for tables, figures, the result card, peak memory and the values of a reference check. The display
# helpers format values read from the records passed to them. No helper calls plan or solve itself, but
# traced_peak runs the call it is given.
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
    """Show a byte count in bytes and in megabytes."""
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


## Setup: measure peak memory and read the values of a reference check
def traced_peak(call):
    """Run ``call()`` and return the peak bytes of Python allocations that tracemalloc saw during it."""
    tracemalloc.start()
    try:
        call()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def checked_values(check):
    """Collect the named values of a reference check by metric name."""
    return {item.frame.metric: item.fact.value.value for application in check.applications for item in application.facts}


## Display only: the result card with its text, maps and steps
def show_card(result, reference, check, predicted, seconds, peak_bytes):
    """Show the result card: the answer against the reference, the quantum and classical cost, the maps and the steps."""
    rec, x = result.plan.reconstruction, np.asarray(result.x).real
    grid = round(len(x) ** 0.5)
    error = np.linalg.norm(x - reference) / np.linalg.norm(reference)
    ratio = checked_values(check)["relative_error_over_method_allowance"]
    target = result.data.receipts[0].target.name
    shots = predicted.quantity("shots").fact.value.numerator
    display(HTML(
        f"<p><strong>Result.</strong> QLS solved the {len(x)}-unknown plate on a {rec.width}-qubit circuit. Its "
        f"temperatures agree with <code>numpy.linalg.solve</code> to a relative error of {error:.2%}, "
        f"{'within' if ratio < 1 else 'outside'} the nominal allowance of its polynomial and phases (error / allowance = "
        f"{ratio:.2f}). The circuit ran on the <code>{target}</code> simulator, with exact readout of every amplitude. "
        f"<code>result.x</code> is the physical solution with its scale, not a unit vector.</p>"
        f"<p><strong>Cost.</strong> Quantum: {rec.width} qubits, "
        f"{format_value(predicted.quantity('cx').fact.value.value)} CX gates predicted before building, "
        f"{'no shots (exact readout)' if shots == 0 else f'{shots:,} shots'}. Classical: peak memory "
        f"{format_bytes(peak_bytes)} of traced Python allocations, circuit construction work "
        f"{result.data.trace.construction_work_reserved:,} units counted by the run, against "
        f"{predicted.quantity('construction_work').fact.value.numerator:,} estimated before it (work units, not seconds), "
        f"{seconds:.1f} s on this computer.</p>"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), layout="constrained")
    limits = dict(cmap="inferno", vmin=0, vmax=reference.max())
    difference = dict(cmap="RdBu_r", vmin=-np.abs(x - reference).max(), vmax=np.abs(x - reference).max())
    for ax, field, title, options in ((axes[0], reference, "numpy.linalg.solve", limits),
                                      (axes[1], x, "QLS, exact readout", limits),
                                      (axes[2], x - reference, "QLS − reference", difference)):
        image = ax.imshow(field.reshape(grid, grid), origin="lower", **options)
        ax.set(title=title, xlabel="Grid column", ylabel="Grid row", xticks=range(grid), yticks=range(grid))
        fig.colorbar(image, ax=ax)
    plt.show()
    steps = (
        f"Chose a block encoding of A (<code>{rec.encoding_family}</code>, normalization α = {format_value(rec.alpha)}), "
        f"which makes the encoded inverse-gap parameter κ = α/σ<sub>min</sub>(A) = {format_value(rec.kappa_be)}.",
        f"Selected an odd polynomial of degree {rec.degree} that matches 1/(κx) to relative error ε = "
        f"{result.plan.method.epsilon_inv:g} on [1/κ, 1].",
        f"Computed its {rec.phase_recipe.degree + 1} phase angles for quantum singular value transformation (QSVT) "
        f"when it built the {rec.width}-qubit circuit, "
        f"with residual {result.phase_error:.2g} against a target of {rec.phase_recipe.tolerance:.2g}, and simulated "
        f"the circuit on the Aer statevector simulator.",
        "Kept the outcome in which the ancilla qubits signal success and restored the physical scale.",
    )
    display(HTML("<p><strong>What NWQLib did for you.</strong></p><ol>"
                 + "".join(f"<li>{step}</li>" for step in steps) + "</ol>"))

# %%
## Setup: imports
from nwqlib import estimate
from nwqlib.algorithms.qls import QLSVerification
from nwqlib.resources import ResourceContext

## NWQLib: verify the error against the nominal allowance of the polynomial and phases
check, _ = result.verify(checks=QLSVerification(
    comparisons=("spectral_domain", "inverse_relative_error", "inverse_success")))

## NWQLib: predict the counts from the resource formulas, with no circuit built
predicted = estimate(selected, context=ResourceContext(basis="cx"))

## NWQLib: plan and solve again while tracemalloc records the peak of Python allocations
peak_bytes = traced_peak(
    lambda: solve(plan(problem, method=QLS(epsilon_inv=EPSILON), seed=7), progress=False))

## Display only: the result card
show_card(result, reference, check, predicted, seconds, peak_bytes)

# %% [markdown]
# **Your own system.** Section 6 has a template cell for any square invertible matrix within the limits listed next to it.
#
# ## 1. Will it run?
#
# **`plan` decides whether your problem fits before anything is built, and a refusal names the limit to change.**
#
# - **Input.** The input is a square invertible NumPy array with real or complex entries, a Qiskit `SparsePauliOp` with a supplied `QLS(kappa=K)` bound on the encoded inverse gap, or a periodic stencil. Planning refuses a SciPy CSR matrix with an `ApplicabilityError`. For a small matrix, `.toarray()` converts it ([Supply inputs](../docs/inputs.md)).
# - **Output.** `result.x` is the physical solution, that is, the solution in the problem's own scale and units. It is available from exact readout, in which the simulator computes the amplitudes without shot sampling, subject to numerical rounding. Finite-shot runs return one requested quantity instead (Go deeper B).
# - **Size.** A dimension that is not a power of two is padded and uses a dense block encoding, which costs many more CX gates. `plan` reports the qubits before anything runs.
# - **Conditioning.** With automatic dense spectral selection, the encoded inverse-gap parameter is $\kappa_{\rm be}=\alpha/\sigma_{\min}(A)$ for block normalization $\alpha$. The polynomial domain parameter $\kappa$ covers this ratio and has a floor of 1.01 ([QLS guide](../docs/algorithms/qls_guide.md)).
#
#   The parameter $\kappa$ is at least the condition number of $A$, and Go deeper A compares the two. For large $\kappa$ the degree is about $\kappa\ln(2/\epsilon)$ for the requested accuracy $\epsilon$, and the CX count and the run time grow with the degree.
#
# The cell plans and solves a 10-unknown 1D Poisson matrix, whose $\kappa$ is larger than the plate's.

# %%
## Problem: a 1D Poisson matrix with 10 unknowns, more ill-conditioned than the plate
n = 10
poisson = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)

## NWQLib: plan and solve the Poisson system, timed
steep = LinearSystem(A=poisson, b=np.ones(n))
started = perf_counter()
steep_plan = plan(steep, method=QLS(epsilon_inv=EPSILON), seed=7)
steep_x = np.asarray(solve(steep_plan, progress=False).x).real
steep_seconds = perf_counter() - started

## Check: reference solution with numpy.linalg.solve
steep_reference = np.linalg.solve(poisson, np.ones(n))

## NWQLib: predict the CX count before building the circuit
steep_estimate = estimate(steep_plan, context=ResourceContext(basis="cx"))

## Check: relative error against the reference
steep_error = np.linalg.norm(steep_x - steep_reference) / np.linalg.norm(steep_reference)

## Display only: the Poisson matrix beside the plate
show_table([
    ("Encoded inverse-gap parameter κ", steep_plan.reconstruction.kappa_be,
     f"The plate's is {format_value(selected.reconstruction.kappa_be)}"),
    ("Polynomial degree", steep_plan.reconstruction.degree, f"The plate's is {selected.reconstruction.degree}"),
    ("Qubits", steep_plan.reconstruction.width,
     f"{n} unknowns padded to {steep_plan.reconstruction.padded_dimension} amplitudes"),
    # .quantity("cx").fact.value.value reads the predicted CX count from the estimate.
    ("Predicted CX gates", steep_estimate.quantity("cx").fact.value.value,
     "Predicted by estimate, before building"),
    ("Relative error against numpy.linalg.solve", steep_error,
     f"Requested ε = {EPSILON}"),
    ("Plan and solve time", f"{steep_seconds:.1f} s", "On this computer"),
], headers=("10-unknown Poisson matrix", "Value", "Meaning"))

# %% [markdown]
# **A refusal.** `max_work` limits the classical [work](../docs/glossary.md#work-units) of each planning stage and defaults to no limit. The cell sets one too small for the plate, then a larger one. If a stage exceeds the limit, the message gives that stage's requirement. Raising the limit lets planning continue to later stages, which may require more work.

# %%
## NWQLib: plan with a work limit too small for the plate, and print the refusal
started = perf_counter()
try:
    plan(problem, method=QLS(epsilon_inv=EPSILON, max_work=10_000), seed=7)
except ValueError as refusal:
    print(f"Refused after {(perf_counter() - started) * 1e3:.1f} ms, before any circuit existed:\n{refusal}")

## NWQLib: plan again with a larger work limit
remedied = plan(problem, method=QLS(epsilon_inv=EPSILON, max_work=100_000), seed=7)  # above what every stage needs

## Display only: the degree of the accepted plan
print("With max_work=100,000, plan selects polynomial degree", remedied.reconstruction.degree)

# %% [markdown]
# ## 2. What it costs
#
# **`estimate` predicts the quantum cost before the circuit exists, and the run records the classical cost.** Quantum cost means qubits, gates and shots, and classical cost means memory, work and time on this computer.
#
# Four functions are involved:
#
# - `plan` fixes the polynomial, and with it the number of phase angles and the target for their residual.
# - `estimate` adds up a gate-count formula for each block of the construction that `plan` chose, without computing a phase angle or building a circuit. The formulas of this construction give no depth or T count.
# - `prepare` computes the phase angles, once per run, and builds the circuit without running it.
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
predicted_cx = predicted.quantity("cx").fact.value.value

## Display only: predicted and compiled quantum cost
show_table([
    # .fact.value.numerator reads a count that the estimate holds as an exact rational number.
    ("Qubits", predicted.quantity("logical_width", location="logical_device").fact.value.numerator,
     compiled["num_qubits"]),
    ("CX gates", predicted_cx, compiled["operations"].get("cx", 0)),
    ("Shots", predicted.quantity("shots").fact.value.numerator, "None: exact readout"),
    ("Single-qubit gates", "not predicted", compiled["operations"].get("u", 0)),
    ("Depth", "not predicted", compiled["depth"]),
    ("T gates", "not predicted", "Not in the cx and u basis"),
], headers=("Quantum cost", "Predicted by estimate", "Compiled circuit"))
print(f"Compiled CX / predicted CX = {compiled['operations'].get('cx', 0) / predicted_cx:.2f} "
      f"(Qiskit optimization level 1).")

## NWQLib: read the phase angles of the solved circuit
phases = result.data.method_context["qls_phases"][rec.phase_recipe.content_id]

## Display only: phase angles fixed by plan and computed by the solve
show_table([
    ("Number of phase angles", rec.phase_recipe.degree + 1, len(phases.phases)),
    ("Residual of the angles against the rescaled polynomial",
     f"{format_value(rec.phase_recipe.tolerance)} requested. A synthesis that cannot meet it stops the preparation",
     f"{format_value(result.phase_error)} achieved"),
], headers=("Phase angles", "Fixed by plan, before any circuit", "Computed when the solve built its circuit"))

# %%
## NWQLib: read the run's record of its classical cost
trace = result.data.trace

## Display only: classical cost before and during the run
show_table([
    ("Peak memory", "Not predicted for circuit execution", format_bytes(peak_bytes)),
    ("Circuit construction work [work units, not seconds]",
     predicted.quantity("construction_work").fact.value.numerator, trace.construction_work_reserved),
    ("Stored run data", "Not predicted", format_bytes(trace.data_bytes)),
    ("Time on this computer", "Not predicted", f"{seconds:.2f} s for plan and solve, "
     f"{sum(event.timing.seconds for event in trace.events):.3f} s of it in the simulator call"),
], headers=("Classical cost", "Before the run", "Measured or recorded by the run"))

# %% [markdown]
# - **Peak memory** is the largest total of Python allocations, traced with `tracemalloc` while the cell that shows the result card repeats plan and solve. Memory that Aer allocates in C++ is not traced.
# - **Work** is a nominal measure of classical computation that NWQLib derives from the problem sizes by formula and compares with limits such as `max_work` ([work units](../docs/glossary.md#work-units)). Its units combine estimates of arithmetic and of circuit construction, and they are neither a uniform count of scalar operations nor a time.
#
#   `estimate` counts the work of each distinct block definition once, and the run records the work it counted for the Qiskit definitions it built, so the two differ.
# - **Not estimated:** physical qubits, error correction, run time on hardware and price.
#
# ## 3. How accurate?
#
# **The error is measured against `numpy.linalg.solve` and set beside the nominal allowance of the selected polynomial and phases.** Each row says which kind of number it is: measured against reference, nominal, upper bound, or unavailable with its reason.

# %%
## NWQLib: read the values of the reference check and the roundoff of the simulated state
values = checked_values(check)
# result.data.receipts[0] is the preparation record of the simulated circuit. Its state_error() returns
# (bound, None), or (None, reason) when no roundoff bound is available.
roundoff, roundoff_reason = result.data.receipts[0].state_error()

## Check: largest temperature error against the reference
largest_temperature_error = np.max(np.abs(x - reference))

## Display only: accuracy table with the kind of each number
show_table([
    ("Relative error ‖x − x_ref‖ / ‖x_ref‖", values["raw_relative_error"], "Measured against reference"),
    ("Largest temperature error", largest_temperature_error, "Measured against reference"),
    ("Nominal allowance of the polynomial and phases", values["method_allowance"],
     "Nominal: the polynomial's check value plus the phase term, if every eigenvalue is covered. "
     "It leaves out circuit, reference and rounding contributions"),
    ("Eigenvalues outside the polynomial's interval", values["spectral_domain_deficit"],
     "Measured against reference. Zero: every eigenvalue is covered"),
    ("Error / allowance", values["relative_error_over_method_allowance"],
     "Below one: within the nominal allowance. Above one: outside it, without saying which contribution is responsible"),
    ("Success probability", result.algorithm_success_mass,
     f"Measured. Predicted from the polynomial: {format_value(values['predicted_mass'])}. On hardware it sets the shots"),
    ("Roundoff of the simulated state", roundoff,
     "Upper bound" if roundoff is not None else "Unavailable: " + roundoff_reason),
    # selected.error_model.terms[0].formula is the text form of the first error term of the Plan.
    ("Total error of x from all sources", None, "Unavailable: " + selected.error_model.terms[0].formula),
], headers=("Quantity", "Value", "Kind of number"))

# %% [markdown]
# The allowance and its two parts, the polynomial's check value and the phase term, are numerical values without an arithmetic enclosure, so a ratio above one would say only that the measured error exceeds them. It would not show that the polynomial missed $\epsilon$, and the total error of $x$ stays unknown either way.
#
# To compare the measured error with a number of your choice, pass `relative_tolerance` to `QLSVerification` ([error components](../docs/algorithms/qls_guide.md#error-budget)).
#
# With the default parameters, the error map in the result card has one sign and resembles the smoothest temperature mode of the plate. That mode belongs to the smallest eigenvalue, at the edge of the interval the polynomial must cover, where the polynomial's error is largest.
#
# **The requested accuracy $\epsilon$ trades accuracy for circuit size.** A larger $\epsilon$ gives a lower polynomial degree and fewer CX gates. The cell solves the plate once more at $\epsilon=0.1$. The solve takes under a second. Go deeper E sweeps six values.

# %%
## NWQLib: solve the plate again at ε = 0.1
coarse = solve(plan(problem, method=QLS(epsilon_inv=0.1), seed=7), progress=False)

## NWQLib: estimate the CX count and compute the relative error of the coarse and the default solve
coarse_rows = [(run.plan.method.epsilon_inv, run.plan.reconstruction.degree,
                estimate(run.plan, context=ResourceContext(basis="cx")).quantity("cx").fact.value.value,
                np.linalg.norm(np.asarray(run.x).real - reference) / np.linalg.norm(reference))
               for run in (coarse, result)]

## Display only: the two solves side by side
show_table(coarse_rows, headers=("Requested ε", "Polynomial degree", "Predicted CX", "Relative error"))

# %% [markdown]
# ## 4. How large can I go?
#
# **The local simulator sets the limit. Beyond it, `plan` and `estimate` still give the cost.** The table gives the simulator memory limit and the costs of the classical calculation for this plate.
#
# `solve(..., execution="classical")` evaluates the same polynomial classically, for systems too large to simulate. Its plan states the peak memory and work before anything runs. [Planning at scale](resource_estimation_at_scale.ipynb) plans circuits far beyond any simulator.

# %%
## NWQLib: read this run's limits, and plan the classical evaluation
limits = result.data.trace.limits
host_plan = plan(problem, method=QLS(epsilon_inv=EPSILON), seed=7, execution="classical")  # nothing runs yet

## Display only: the simulator limit and the cost of the classical evaluation
show_table([
    ("Simulator memory limit",
     "Physical memory (default)" if limits.simulator_memory_mb is None else f"{limits.simulator_memory_mb:,} MiB",
     f"Default simulator_memory_mb. The {rec.width} qubits of this plate hold a {format_bytes(16 << rec.width)} complex128 state"),
    ("Polynomial degree", rec.degree, f"Smallest odd degree that meets ε = {EPSILON}"),
    ("Classical evaluation: peak memory", format_bytes(host_plan.reconstruction.work.workspace_bytes),
     "Stated by plan before it runs"),
    ("Classical evaluation: work", host_plan.reconstruction.work.size_units, "Units, a planning quantity, not seconds"),
], headers=("Limit or cost", "Value", "Meaning"))

# %% [markdown]
# ## 5. What does it assume?
#
# **The runs are noiseless, and every count is a logical count.** The circuit uses exact readout or is sampled with finite shots without noise. The same finite-shot request runs with a noise model on the local simulator ([Local Aer](../docs/aer.md)). [Choose a backend](../docs/backends.md) lists the other backends.
#
# ## 6. Your own system
#
# The cell below is the whole workflow without the plate. Replace `my_A` and `my_b` to solve your own system.
#
# - **Input.** `my_A` is a square invertible NumPy array, real or complex, and `my_b` a vector of the same length. A non-Hermitian matrix is embedded in a Hermitian matrix of twice the size.
# - **SciPy sparse matrices.** Convert a small one with `.toarray()`, as the cell does. This conversion is not an option for large sparse matrices.
# - **Size limits.** The polynomial degree, about $\kappa\ln(2/\epsilon)$ for large $\kappa$, sets the circuit's length, and the circuit must fit within the simulator's memory and the intended runtime.
# - **A Qiskit `SparsePauliOp`** works as $A$ when you also pass `QLS(kappa=K)` with $K\ge\alpha/\sigma_{\min}(A)$. Here $\alpha$ is the sum of the absolute Pauli coefficients.
# - **Output.** `my_result.x` is the physical solution, from exact readout by the simulator, and `my_result.algorithm_success_mass` the success probability.

# %%
## Setup: imports
import numpy as np
import scipy.sparse as sparse

from nwqlib import LinearSystem, plan, solve
from nwqlib.algorithms import QLS

## Problem: your matrix and right-hand side
my_A = sparse.diags([-np.ones(7), 2 * np.ones(8), -np.ones(7)], [-1, 0, 1], format="csr").toarray()  # your matrix
my_b = np.ones(8)                                                                                      # your right-hand side

## NWQLib: plan, and read what plan chose
my_plan = plan(LinearSystem(A=my_A, b=my_b), method=QLS(epsilon_inv=0.01), seed=7)  # nothing runs yet
my_rec = my_plan.reconstruction

## Display only: κ, degree and qubits of the plan
print(f"encoded inverse-gap parameter {my_rec.kappa_be:.3g}, polynomial degree {my_rec.degree}, {my_rec.width} qubits")

## NWQLib: solve
my_result = solve(my_plan, progress=False)
my_x = np.asarray(my_result.x)

## Check: reference solution and relative error
my_reference = np.linalg.solve(my_A, my_b)
my_error = np.linalg.norm(my_x - my_reference) / np.linalg.norm(my_reference)

## Display only: success probability and relative error
print(f"success probability {my_result.algorithm_success_mass:.2f}, "
      f"relative error {my_error:.2%}")

# %% [markdown]
# ## 7. What NWQLib adds
#
# - **Planning beyond simulation.** `plan` and `estimate` work at sizes no simulator holds ([Planning at scale](resource_estimation_at_scale.ipynb)).
# - **The formula behind every number.** Each predicted count comes from a gate-count formula per block ([Mathematics](../docs/mathematics.md)). Section 2 sets the predicted counts beside the compiled circuit, and [Planning at scale](resource_estimation_at_scale.ipynb) compares the formulas with compiled circuits at small sizes.
# - **One argument switches the method.** `QLS(solver="shortcut_native_svp", ...)` returns the unit direction with the Dalzell kernel shortcut instead of the inverse polynomial (Go deeper C).
# - **Saved and reloaded.** A saved result reloads with its plan, and its numbers can be recomputed from it (Appendix B).
#
# [Why NWQLib](../docs/why_nwqlib.md) compares this workflow with other packages.
#
# ## Go deeper
#
# ### A. The plate as a linear system, and what `plan` selected
#
# **How does the plate become $Ax=b$, and what did `plan` choose?** This section draws the inputs and reads the [Plan](../docs/glossary.md#plan), and runs no solve.
#
# Let $u$ be the temperature above the edge temperature, $f$ the heating power and $h$ the grid spacing. At every interior grid point, the steady heat equation $-\nabla^2u=f$ becomes
#
# $$4u_{i,j}-u_{i-1,j}-u_{i+1,j}-u_{i,j-1}-u_{i,j+1}=h^2f_{i,j},$$
#
# with $u=0$ on the edges. Each row of $A$ couples one point to its four neighbors, so $A$ is sparse, symmetric and positive definite. The same graph Laplacian appears in electrostatics, groundwater flow and resistor networks.
#
# The vector $b$ has a component in all 9 eigenspaces of $A$, so the solve uses the inverse polynomial at every eigenvalue. Equal heaters at the mirror points (1, 1) and (2, 2) would make $b$ symmetric about the plate's center and reach only 6 of them.

# %%
## Display only: sparsity of A, heating power and reference temperature
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
axes[0].spy(A, markersize=5, color="#0072B2")
axes[0].set(title=f"A: {A.shape[0]} × {A.shape[1]}, {np.count_nonzero(A)} nonzeros")
for ax, field, title, cmap in ((axes[1], source, "Heating power f", "Oranges"),
                               (axes[2], reference.reshape(GRID, GRID), "Reference temperature u", "inferno")):
    image = ax.imshow(field, cmap=cmap, origin="lower")
    ax.set(title=title, xlabel="Grid column", ylabel="Grid row", xticks=range(GRID), yticks=range(GRID))
    fig.colorbar(image, ax=ax)
plt.show()

# %% [markdown]
# QLS applies an odd polynomial $P$ to $A/\alpha$, where the block normalization $\alpha$ puts this positive-definite plate matrix's eigenvalues in $(0,1]$. The encoded inverse gap is $\kappa_{\rm be}=\alpha/\sigma_{\min}(A)$. The polynomial domain parameter $\kappa$ (`polynomial_kappa`) is at least $\kappa_{\rm be}$ and at least 1.01. Its target on $[1/\kappa,1]$ is $1/(\kappa x)$, with requested relative tolerance $\epsilon$.
#
# The circuit queries the block encoding as many times as the polynomial degree, so the degree sets most of the cost. The degree grows with $\kappa$ and with $\log(1/\epsilon)$. The table reads these choices from the Plan.
#
# <details><summary>Why κ is at least the condition number of A</summary>
#
# The condition number $\kappa_A=\sigma_{\max}/\sigma_{\min}$ of $A$ itself is at most $\kappa$, because $\alpha\ge\sigma_{\max}$. For this plate it is smaller, as the table below shows.
#
# The block encoding writes $A$ as a combination of Pauli operators and loads it into a larger unitary, and $\alpha$ is the normalization of that combination.
#
# Quantum singular value transformation (QSVT) alternates the block-encoding unitary and its adjoint with projector-controlled phase rotations, which places the rescaled polynomial $P(A/\alpha)/s$ in the block where the ancilla qubits signal success (Go deeper D gives the rescale $s$).
#
# Following $1/(\kappa x)$ on $[1/\kappa,1]$ gives the inverse of $A/\alpha$ up to the known factor $1/\kappa$ ([Gilyén et al. (2019)](https://arxiv.org/abs/1806.01838v1), Corollary 18).
#
# </details>

# %%
## Display only: what plan chose for the plate
show_table([
    ("Unknowns", rec.original_dimension,
     f"{rec.padded_dimension} amplitudes on {int(np.log2(rec.padded_dimension))} system qubits"),
    ("Block encoding", rec.encoding_family, f"Normalization α = {format_value(rec.alpha)}"),
    ("Condition number κ_A of A", rec.condition_number, "Largest / smallest singular value of A"),
    ("Encoded inverse-gap parameter κ_be", rec.kappa_be, "α / smallest singular value. The polynomial domain covers this gap"),
    ("Polynomial degree", rec.degree, "Block-encoding queries in the circuit"),
    ("Qubits", rec.width, "System qubits plus encoding and QSVT ancillas"),
])

# %% [markdown]
# ### B. A finite-shot measurement
#
# **What does a run with finite shots return?** Hardware returns bit strings, so you request each quantity separately, with its own shots. Only exact readout gives `result.x` itself.
#
# | Output request | Quantity | Needs the magnitude of $x$ |
# | --- | --- | --- |
# | `Solution()`, the default | $x$ itself, from exact readout only | yes |
# | `QuadraticForm(observable=O)` | $x^\dagger Ox$ | yes |
# | `NormSquared()` | $x^\dagger x$ | yes |
# | `NormalizedExpectation(observable=O)` | $x^\dagger Ox/x^\dagger x$ | no |
# | `Samples()` | grid points drawn with probability $\lvert x_i\rvert^2/\lVert x\rVert^2$ | no |
#
# The cell requests the quadratic form $x^\top Ax$ and divides it by the total heater power, which gives the power-weighted mean heater temperature.
#
# NWQLib splits $A$ into Pauli terms and groups the qubit-wise commuting ones into shared measurement bases. It runs each group on the Aer sampler, keeps the shots in which the ancilla qubits succeed and restores the physical scale.
#
# The cell uses 10,000 shots per measured group and five seeds. The five solves take about 2 s.
#
# <details><summary>Why the quadratic form x<sup>T</sup>Ax gives a heater temperature</summary>
#
# None of the finite-shot requests gives a general linear function of $x$, such as the arithmetic mean temperature. Because $Ax=b$, one linear quantity is a quadratic form all the same:
#
# $$x^\top Ax=b^\top x=h^2\sum_{i,j}f_{i,j}u_{i,j},$$
#
# the heating power weighted by the temperature where it is delivered. Divided by the total power $h^2\sum_{i,j}f_{i,j}$, it is the power-weighted mean temperature of the heaters. A study that compares heater layouts by how hot the heaters run needs only this number.
#
# The same $x^\top Ax$ equals the sum of squared temperature differences across all grid edges, with $u=0$ at the edge points. This is the discrete form of $\int|\nabla u|^2\,dA$.
#
# </details>

# %%
## Setup: imports
from nwqlib import QuadraticForm

## Setup: shots per measured group and the total heater power
SHOTS = 10_000                       # per measured group
heater_power = h**2 * source.sum()   # x^T A x / heater_power is the power-weighted mean heater temperature

## NWQLib: five finite-shot solves of the quadratic form, one per seed
estimates = []
for seed in range(1, 6):
    sampled = solve(problem, method=QLS(epsilon_inv=EPSILON), output=QuadraticForm(observable=A),
                    shots=SHOTS, seed=seed, progress=False)
    estimates.append(sampled.value / heater_power)
estimates = np.array(estimates)

## Analysis: power-weighted mean heater temperature from the exact-readout solution x
exact_readout = x @ A @ x / heater_power

## Check: power-weighted mean heater temperature from the classical reference
reference_heater_temperature = b @ reference / heater_power

## Display only: reference, exact-readout and finite-shot values
show_table([
    ("Classical reference, b · x_ref / power", reference_heater_temperature, "numpy.linalg.solve"),
    ("QLS circuit, exact readout", exact_readout, "All amplitudes, as in the card"),
    ("QLS circuit, finite shots, mean of 5 runs", estimates.mean(),
     f"{len(sampled.plan.experiments)} groups × {SHOTS:,} shots in each run"),
    ("Standard deviation of one run", estimates.std(ddof=1), "Spread over the 5 seeds"),
], headers=("Power-weighted mean heater temperature", "Value", "How it was obtained"))

## Analysis: spread of one run relative to the exact-readout value
spread = estimates.std(ddof=1) / exact_readout

## Display only: spread, offset of the mean and the shots that a 1% spread would take
display(HTML(
    f"<p>Single runs of {len(sampled.plan.experiments) * SHOTS:,} shots spread by {spread:.1%} around the "
    f"exact-readout value, and the mean of five runs differs from it by {abs(estimates.mean() / exact_readout - 1):.1%}. The "
    f"spread falls as one over the square root of the shots, so a 1% spread would take about "
    f"{float(f'{SHOTS * (spread / 0.01) ** 2:.2g}'):,.0f} shots per group.</p>"))

# %% [markdown]
# **On an IBM device.** A device returns bit strings, so a QLS run there requests one sampled quantity, as this section does, rather than the vector of the result card.
#
# The QLS run on an IBM device solved a $2\times2$ system, $A=[[1.1,0.1],[0.1,0.9]]$ and $b=(1,0.25)$, and measured the normalized expectation $x^\dagger Zx/x^\dagger x$ in one circuit of 4,000 shots. [Runs on IBM hardware](../docs/ibm.md#runs-on-ibm-hardware) gives the result of that run beside the exact value.
#
# The [IBM hardware workflow notebook](ibm_hardware_run.ipynb) goes through the steps of such a run, from the plan and its limits to reopening it after an interruption, with your own saved IBM account.
#
# ### C. Physical solution or unit direction
#
# **What if you need only the direction $x/\|x\|$?** One argument switches QLS to the Dalzell kernel shortcut ([Dalzell (2024)](https://arxiv.org/abs/2406.12086v2), Algorithm 1), which returns the unit direction. The cell compares four norm guesses. The four solves take about 3 s.
#
# The shortcut needs a guess $t$ for the encoded solution norm $\nu=\alpha\|x\|/\|b\|$. The guess changes the direction only slightly, but it sets the success probability, which is highest when $t$ is close to $\nu$.
#
# The cell computes the true $\nu$ from the reference only to show where the best guess lies. In practice a physical estimate of the solution size, or a short scan, supplies $t$.

# %%
## Setup: imports
from nwqlib import StateVector

## NWQLib: request the unit direction, up to a global phase, as the output
unit = StateVector(normalization="unit", global_phase="modulo_global_phase")

## Check: unit direction of the reference
reference_direction = reference / np.linalg.norm(reference)

## NWQLib: one shortcut solve per norm guess, each compared with the reference direction
rows = []
for guess in (1.0, 2.0, 3.0, 5.0):
    shortcut = solve(problem, method=QLS(solver="shortcut_native_svp", norm_estimate=guess),
                     output=unit, seed=7, progress=False)
    direction_infidelity = 1 - abs(np.vdot(reference_direction, np.asarray(shortcut.value))) ** 2
    rows.append((guess, direction_infidelity,
                 shortcut.algorithm_success_mass, shortcut.plan.reconstruction.width,
                 shortcut.plan.reconstruction.degree))

## Display only: infidelity, success probability and size for each guess
show_table(rows, headers=("Norm guess t", "Infidelity with the reference direction", "Success probability",
                          "Qubits", "Polynomial degree"))

## Check: encoded solution norm ν from the reference
encoded_solution_norm = rec.alpha * np.linalg.norm(reference) / np.linalg.norm(b)

## Display only: print ν
print(f"Encoded solution norm ν = {encoded_solution_norm:.3g}")

# %% [markdown]
# The shortcut uses more qubits than the inverse polynomial and returns no magnitude. Its success probability approaches one for a good guess, which reduces the repetitions on hardware. For an ideal inverse, the success probability is $[\|(A/\alpha)^{-1}(b/\|b\|)\|/(\kappa s)]^2$. The advantage of a good shortcut guess therefore depends on the right-hand side, the polynomial's inverse-gap parameter $\kappa$ and its rescale $s$.
#
# ### D. The selected polynomial
#
# **What does the inverse polynomial look like, and why is it rescaled?** This section plots the Plan's polynomial and runs no solve.
#
# The polynomial only needs to match $1/(\kappa x)$ where eigenvalues of $A/\alpha$ lie, so it is free to turn around inside the grey gap. Its peak slightly exceeds one, and the circuit implements $P/s$ with the rescale $s$ from the table, which keeps every value within $[-1,1]$.
#
# In exact arithmetic the minimax polynomial minimizes the maximum of $|\kappa xP(x)-1|$ over $[1/\kappa,1]$ for its degree. Planning starts at the smallest odd degree whose ideal residual meets $\epsilon$ and can increase it to allow for rounding in the coefficients.
#
# The reported check value is the ideal minimax residual plus $2F+R$. The code estimates the coefficient-formation contribution $F$ from values at Chebyshev zeros using a polynomial norming inequality. The evaluation-resolution term $R$ depends on machine epsilon and the size of that grid.
#
# Planning computes the residual check value in binary64, without interval arithmetic, and requires it to be at most $\epsilon$. It is a numerical check and not a bound.

# %%
## Display only: degree, residual check value and rescale of the polynomial
show_table([
    ("Polynomial degree", rec.degree, f"Odd, selected for ε = {EPSILON}"),
    ("Polynomial residual check value", rec.polynomial.residual_check_value, "Binary64 check of |κ x P(x) − 1| over [1/κ, 1]"),
    ("Polynomial rescale s", rec.polynomial.rescale, "The circuit implements P/s, whose values stay within [−1, 1]"),
])

## Check: eigenvalues of A/α with NumPy
eigenvalues = np.linalg.eigvalsh(A) / rec.alpha

## Analysis: the Plan's polynomial at 801 points of [-1, 1]
grid = np.linspace(-1, 1, 801)
polynomial = np.polynomial.chebyshev.chebval(grid, rec.polynomial.coefficients)

## Display only: the polynomial, its target 1/(κx), the eigenvalues and the excluded gap
fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
ax.plot(grid, polynomial, color="#0072B2", label="Selected polynomial P(x)")
inside = np.abs(grid) >= 1 / rec.polynomial_kappa
ax.plot(grid[inside & (grid > 0)], 1 / (rec.polynomial_kappa * grid[inside & (grid > 0)]), "--", color="#D55E00",
        label="Target 1/(κx)")
ax.plot(grid[inside & (grid < 0)], 1 / (rec.polynomial_kappa * grid[inside & (grid < 0)]), "--", color="#D55E00")
ax.plot(eigenvalues, np.zeros_like(eigenvalues), "|", color="k", markersize=14, label="Eigenvalues of A/α")
ax.axvspan(-1 / rec.polynomial_kappa, 1 / rec.polynomial_kappa, color="0.9", label="Excluded gap")
ax.set(xlabel="x", ylabel="Value", title=f"Degree-{rec.degree} odd polynomial", ylim=(-1.3, 1.3))
ax.legend(fontsize=8, loc="lower right")
plt.show()

# %% [markdown]
# ### E. Accuracy against circuit size
#
# **How does the requested accuracy $\epsilon$ set the polynomial degree, the CX count and the error?** The cell plans and solves the plate for six values of $\epsilon$, each with exact readout. The six solves take about 2 s.
#
# A smaller $\epsilon$ raises the degree, and with it the queries and CX gates that `plan` and `estimate` give before any circuit runs. The measured error follows $\epsilon$ closely. The success probability falls slowly, because a more accurate polynomial must be rescaled more strongly to stay bounded.

# %%
## NWQLib: plan, solve and estimate the plate for six values of ε, with the relative error of each solve
rows = []
for epsilon in (0.1, 0.05, 0.02, 0.01, 0.005, 0.002):
    candidate = plan(problem, method=QLS(epsilon_inv=epsilon), seed=7)
    run = solve(candidate, progress=False)
    sweep_estimate = estimate(candidate, context=ResourceContext(basis="cx"))
    sweep_error = np.linalg.norm(np.asarray(run.x) - reference) / np.linalg.norm(reference)  # against the reference
    rows.append((epsilon, candidate.reconstruction.degree, sweep_estimate.quantity("cx").fact.value.value,
                 sweep_error, run.algorithm_success_mass))

## Display only: the sweep as a table
show_table(rows, headers=("ε", "Polynomial degree", "Predicted CX", "Relative error", "Success probability"))

## Analysis: the columns of the sweep as arrays for the figure
epsilons, degrees, cx, errors, success = map(np.array, zip(*rows, strict=True))

## Display only: error against ε and against the predicted CX count
fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8), layout="constrained")
axes[0].loglog(epsilons, errors, "o-", color="#0072B2", label="Measured error")
axes[0].loglog(epsilons, epsilons, "--", color="0.5", label="Error = ε")
axes[0].set(xlabel="Requested ε", ylabel="Relative error", title="Accuracy follows the request")
axes[0].legend(fontsize=9)
axes[1].plot(cx, errors, "o-", color="#0072B2")
axes[1].set(yscale="log", xlabel="Predicted CX gates", ylabel="Relative error", title="Cost of accuracy")
for value, count, err in zip(epsilons, cx, errors, strict=True):
    axes[1].annotate(f"ε={value:g}", (count, err), textcoords="offset points", xytext=(5, 4), fontsize=8)
plt.show()

# %% [markdown]
# ## Appendix
#
# ### A. The full resource estimate
#
# Block invocations count every call of a building block, such as the preparation of $b$, the steps of each block-encoding query and the phase rotations, so they exceed the polynomial degree. The last line names the gate counts that the formulas of this construction leave unknown.

# %% jupyter={"source_hidden": true}
## Display only: labels of the resource metrics for Appendix A
RESOURCE_LABELS = {
    "logical_width": "Qubits", "system": "System qubits", "clean_ancilla": "Ancilla qubits",
    "cx": "CX gates", "calls": "Block invocations", "preparation_components": "State-preparation components",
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
## Display only: the full resource estimate of the plate
show_estimate(predicted)

# %% [markdown]
# ### B. A saved result, reloaded and recomputed
#
# `result.save` saves the plan, the polynomial and its phases, and the solution. Loading restores them without repeating the singular-value computation, the phase synthesis or the circuit run. The cell recomputes the card's relative error from the loaded solution and compares the two.

# %%
## Setup: imports
from pathlib import Path
from tempfile import mkdtemp

from nwqlib import load_result

## NWQLib: save the result to a temporary folder and load it back
restored = load_result(result.save(Path(mkdtemp()) / "plate-qls"))

## Check: relative error of the card's solution and of the loaded solution
card_error = np.linalg.norm(x - reference) / np.linalg.norm(reference)
restored_error = np.linalg.norm(np.asarray(restored.x).real - reference) / np.linalg.norm(reference)

## Display only: the loaded values against the card, and the identifiers of the saved records
show_table([
    ("Relative error, recomputed from the loaded solution", restored_error,
     "Equal to the card's value" if restored_error == card_error else "Differs from the card's value"),
    ("Polynomial degree of the loaded plan", restored.plan.reconstruction.degree,
     "Equal to the selected degree" if restored.plan.reconstruction.degree == rec.degree else "Differs"),
])
show_table([
    ("Plan identifier", result.plan_id, "The system, the configured method and the requested output"),
    ("Result identifier", result.content_id, "This solution and the observations it used"),
], details="Identifiers of the saved records")

# %% [markdown]
# ## References
#
# Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.
#
# - Dalzell, A. M. (2024). A shortcut to an optimal quantum linear system solver. [arXiv:2406.12086v2](https://arxiv.org/abs/2406.12086v2)
# - Gilyén, A., Su, Y., Low, G. H., & Wiebe, N. (2019). Quantum singular value transformation and beyond: exponential improvements for quantum matrix arithmetics. STOC 2019. [arXiv:1806.01838v1](https://arxiv.org/abs/1806.01838v1)
