# %% [markdown]
# # Ground-state energy of a stretched hydrogen chain
#
# Four hydrogen atoms in a row, 2 Å apart, form a strongly correlated molecule, represented by an 8-qubit Pauli-sum Hamiltonian. ADAPT-GCiM, the adaptive generator-coordinate-inspired method, estimates the ground energy in the four-electron sector by diagonalizing the Hamiltonian in a small basis of many-electron states. This example keeps the generator angles fixed and compares the estimate with full configuration interaction (FCI) in the same active space.
#
# Install with `python -m pip install "nwqlib[aer,notebook,chemistry]"`. To work on NWQLib itself, run `python -m pip install -e ".[aer,notebook,chemistry]"` in a clone of the repository instead.
#
# The notebook simulates circuits of at most 9 qubits. A timed run took about 15 s on an Apple M3 Max with 36 GiB of memory (Python 3.12.14, Qiskit 2.6.2, Aer 0.18.2). The saved outputs use Python 3.14.10, Qiskit 2.6.2 and Aer 0.18.4.
#
# > **How to read this notebook.** The next cells compute the energy and show it with its cost.
# >
# > - Sections 1 to 5: will it run, what it costs, how accurate, how large, what it assumes
# > - Section 6: your own Hamiltonian and how to repeat one measurement on H₂
# > - Section 7 and Go deeper A to D: what NWQLib adds, the method in detail
# > - Appendix A and B: the circuit counts and a saved result

# %%
## Setup: imports
from math import pi
from time import perf_counter

from nwqlib import solve
from nwqlib.algorithms.gcim import build_gcim_chemistry_problem

## Problem: the H₄ chain, its orbital basis and active space, and the ADAPT-GCiM settings
BOND_LENGTH = 2.0         # angstrom, stretched so that CCSD falls below the exact energy
GEOMETRY = "; ".join(f"H 0 0 {index * BOND_LENGTH}" for index in range(4))
BASIS = "sto-3g"          # one orbital per atom: 8 spin orbitals, 8 qubits
ACTIVE_SPACE = (4, 4)     # (electrons, spatial orbitals), all active, so CASCI is the exact (FCI) energy
POOL = "spin_adapted_sd"  # spin-adapted generalized singles and doubles (Zheng et al. (2024), Appendix E)
THETA = pi / 4            # fixed angle of every generator, as in all ADAPT-GCiM runs of Zheng et al. (2024)
MAX_ITERATIONS = 8        # the eighth generator brings the error to roundoff (Section 3)

## NWQLib: Hartree–Fock with PySCF, the qubit Hamiltonian, three classical reference energies and the solve, timed
started = perf_counter()
molecule = build_gcim_chemistry_problem(GEOMETRY, basis=BASIS, active_space=ACTIVE_SPACE,
                                        reference_methods=("mp2", "ccsd", "casci"))
problem = molecule.eigenproblem()
method = molecule.adapt_method(pool=POOL, theta=THETA, max_iterations=MAX_ITERATIONS)
result = solve(problem, method=method, execution="classical", seed=7, progress=False)  # exact matrix elements
seconds = perf_counter() - started

## Check: the exact (FCI) energy and the distance of the ADAPT-GCiM energy from it
E_FCI = molecule.reference_panel["e_casci"]  # exact energy in this basis, hartree
adapt_distance_mha = 1e3 * abs(result.eigenvalue - E_FCI)

## Display only: energy, iterations and distance from the exact energy
print(f"ADAPT-GCiM energy {result.eigenvalue:.6f} Ha after {result.history[-1].iteration} iterations, "
      f"{adapt_distance_mha:.2g} mHa from the exact (FCI) energy, matrix elements evaluated exactly")

# %% jupyter={"source_hidden": true}
# Helpers for tables, figures and the result card, the circuit counts of Appendix A and the Krylov dimension of
# Go deeper C. They read the records passed to them and run no plan or solve.
## Setup: imports, plot style and energy units, which the visible cells also use
from html import escape

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML, display

plt.rcParams.update({"figure.dpi": 110, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
MILLIHARTREE = 1e3          # hartree to millihartree
CHEMICAL_ACCURACY = 1.6e-3  # hartree, about 1 kcal/mol


## Display only: format numbers and byte counts, and show tables
def format_value(value, digits=3):
    """Round only the display to ``digits`` significant digits. Calculations keep full precision."""
    if value is None:
        return "not available"
    if isinstance(value, (bool, np.bool_, str)):
        return str(value)
    if isinstance(value, (int, np.integer)) or isinstance(value, (float, np.floating)) and float(value).is_integer():
        return f"{int(value):,}"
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


## Setup: read one quantity of a resource estimate
def amount(estimate, metric, location=None):
    """The value of one quantity of a resource estimate, or None when the estimate leaves it unknown."""
    quantity = estimate.quantity(metric) if location is None else estimate.quantity(metric, location=location)
    if quantity.fact.availability != "concrete":
        return None
    value = quantity.fact.value
    return value.numerator if value.kind == "rational" else value.value


## Setup: circuit and setting counts of Appendix A
def pair_circuits(basis_states):
    """Circuits of a run with exact probabilities, one per pair of basis states, gradients included (Appendix A)."""
    return basis_states * (basis_states + 1) // 2


def grouped_settings(basis_states, groups):
    """Measurement settings of all overlap and Hamiltonian matrix elements of a run with finite shots, under the
    default grouped real-only measurement (Appendix A)."""
    return basis_states * (basis_states + 1) // 2 * groups


def hadamard_tests(basis_states, terms):
    """Hadamard tests of all overlap and Hamiltonian matrix elements of a termwise real-only run with finite shots
    (Appendix A)."""
    return basis_states * terms + basis_states * (basis_states - 1) // 2 * (terms + 1)


## Display only: readable name of a pool generator
def excitation(result, index):
    """Readable name of one pool member in terms of spatial molecular orbitals."""
    member = result.plan.reconstruction.pool[index]
    orbitals = member.spatial_indices
    if member.family == "single":
        return f"single {orbitals[0]} ↔ {orbitals[1]}"
    return f"{member.family.replace('double_', '')} double {orbitals[0]},{orbitals[1]} ↔ {orbitals[2]},{orbitals[3]}"


## Setup: numerical Krylov dimension of Go deeper C, computed with NumPy
def krylov_dimension(hamiltonian, occupations, *, rtol=1e-10, max_vectors=64):
    """Numerical Krylov dimension of H from a basis state, and whether the space was exhausted.

    Two-pass Gram–Schmidt on H − trace(H) I/n scaled by its infinity norm, stopped when the relative residual
    falls to ``rtol`` or after ``max_vectors`` vectors.
    """
    n = len(hamiltonian)
    a = np.array(hamiltonian, dtype=np.complex128)
    a[np.diag_indices(n)] -= np.trace(a).real / n
    scale = float(np.linalg.norm(a, ord=np.inf))
    if scale == 0:
        return 1, True
    a /= scale
    basis = np.zeros((n, min(n, max_vectors)), dtype=np.complex128)
    basis[sum(1 << mode for mode, occupied in enumerate(occupations) if occupied), 0] = 1.0
    for j in range(basis.shape[1]):
        w = a @ basis[:, j]
        for _ in range(2):
            for i in range(j + 1):
                w -= np.vdot(basis[:, i], w) * basis[:, i]
        residual = float(np.linalg.norm(w))
        if residual <= rtol or j + 1 == n:
            return j + 1, True
        if j + 1 == basis.shape[1]:
            return j + 1, False
        basis[:, j + 1] = w / residual


## Display only: the result card with its text, figure and steps
def show_card(result, exact, references, molecule, host_cost, circuit_cost, seconds):
    """Show the result card: the answer against the exact energy, the quantum and classical cost, the figure and steps."""
    errors = np.array([MILLIHARTREE * (step.energy - exact) for step in result.history])
    closest = min(references, key=lambda name: abs(references[name] - exact))
    gap = MILLIHARTREE * (references[closest] - exact)
    verdict = "within" if abs(errors[-1]) < MILLIHARTREE * CHEMICAL_ACCURACY else "outside"
    cx = amount(circuit_cost, "cx")
    display(HTML(
        f"<p><strong>Result.</strong> After {result.history[-1].iteration} iterations, without optimizing any angle, "
        f"the ADAPT-GCiM energy lies {abs(errors[-1]):.2g} mHa from the exact full configuration interaction (FCI) "
        f"energy, {verdict} chemical "
        f"accuracy (1.6 mHa). The closest classical approximation, {closest}, lies {abs(gap):.2g} mHa "
        f"{'below' if gap < 0 else 'above'} it. With <code>execution=\"classical\"</code>, every matrix "
        f"element was evaluated exactly from state vectors on this computer. <code>result.eigenvalue</code> is "
        f"the energy in hartree.</p>"
        f"<p><strong>Cost.</strong> Quantum, if run as circuits: {molecule.num_qubits + 1} qubits per circuit, "
        f"{pair_circuits(len(result.pencil.overlap))} circuits with exact readout and no shots, "
        f"{'CX gates not given before the run (ADAPT chooses each circuit from earlier results)' if cx is None else f'{cx:,} CX gates'}. "
        f"Classical: {format_bytes(amount(host_cost, 'known_memory', 'host'))} of known buffers declared for one "
        f"evaluation (Section 2), {result.data.trace.host_work_reserved:,} units of classical work (a planning quantity, "
        f"not seconds), and {seconds:.1f} s on this computer, chemistry setup included.</p>"))
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    iterations = [step.iteration for step in result.history]
    ax.semilogy(iterations, np.maximum(np.abs(errors), 1e-9), "o-", color="#0072B2", label="ADAPT-GCiM")
    ax.axhspan(1e-9, MILLIHARTREE * CHEMICAL_ACCURACY, color="#009E73", alpha=0.12, label="Chemical accuracy")
    for (name, energy), color in zip(references.items(), ("#999999", "#E69F00", "#D55E00"), strict=True):
        ax.axhline(MILLIHARTREE * abs(energy - exact), linestyle="--", color=color, label=f"|{name} error|")
    ax.set(xlabel="ADAPT iteration", ylabel="|E − E_FCI| [mHa]", ylim=(1e-9, 1e3), xticks=iterations,
           title="Energy error, matrix elements evaluated exactly (floored at 1e-9 mHa)")
    ax.legend(fontsize=8, loc="lower left")
    plt.show()
    steps = (
        f"Ran Hartree–Fock with PySCF, fixed the sign of every molecular orbital, mapped the electronic Hamiltonian "
        f"to {len(molecule.hamiltonian)} Pauli strings on {molecule.num_qubits} qubits with the Jordan–Wigner "
        f"transformation and computed the MP2, CCSD and FCI reference energies.",
        f"Built the pool of {len(result.plan.reconstruction.pool)} spin-adapted excitation generators and, in each "
        f"iteration, selected the one with the largest absolute energy gradient at the current state.",
        f"Evaluated the overlaps and Hamiltonian matrix elements between all {len(result.pencil.overlap)} basis "
        f"states, dropped directions whose overlap eigenvalues were at or below the cutoff and solved the generalized "
        f"eigenvalue problem Hc = ESc.",
        "Kept every matrix element in the result, so another overlap cutoff needs no new evaluation (Go deeper C).",
    )
    display(HTML("<p><strong>What NWQLib did for you.</strong></p><ol>"
                 + "".join(f"<li>{step}</li>" for step in steps) + "</ol>"))

# %%
## Setup: imports
from nwqlib import estimate, plan

## Check: the Hartree–Fock, MP2 and CCSD energies of the chemistry setup, for comparison
references = {name: molecule.reference_panel[key] for name, key in
              (("Hartree–Fock", "e_hf"), ("MP2", "e_mp2"), ("CCSD", "e_ccsd"))}  # classical methods, for comparison

## NWQLib: estimate the memory footprint of one classical evaluation, with no run totals for ADAPT (Section 2)
host_cost = estimate(result.plan)

## NWQLib: plan the chain as circuits without running them, timed, and estimate the circuits
started = perf_counter()
circuit_plan = plan(problem, method=molecule.adapt_method(pool=POOL, theta=THETA, max_iterations=MAX_ITERATIONS),
                    execution="quantum", seed=7)  # planned as circuits, not run
circuit_plan_seconds = perf_counter() - started
circuit_cost = estimate(circuit_plan)

## Display only: the result card
show_card(result, E_FCI, references, molecule, host_cost, circuit_cost, seconds)

# %% [markdown]
# **Your own problem.** Section 6 has a template cell for a Pauli sum you supply, and explains how to change the molecule.
#
# ## 1. Will it run?
#
# **`plan` checks your problem against the limits before anything is evaluated, and a refusal names the limit and the amount.**
#
# - **Input.** The input is a Qiskit `SparsePauliOp`, or a dense or sparse matrix for exact evaluation with `execution="classical"`. The chemistry helper builds the Pauli sum from a geometry with PySCF and OpenFermion.
# - **Initial state.** The methods start from a state with a sizable overlap with the ground state, here the Hartree–Fock state.
# - **Output.** `result.eigenvalue` is the smallest eigenvalue of a projected problem, in the unit of the `Eigenproblem`.
# - **Size.** Exact evaluation holds state vectors of the full Hamiltonian in classical memory. When the method runs as circuits, local simulation must fit the computer's memory (Section 4).
#
# The cell plans QCELS (quantum complex exponential least-squares), a quantum phase estimation (QPE) method for the same eigenvalue problem (Go deeper D), on the dense 256 × 256 matrix of the chain.
#
# `max_work` limits the classical work of QCELS. Work is a nominal measure of classical computation that NWQLib derives from the problem sizes by formula ([work units](../docs/glossary.md#work-units)). Its units combine estimates of arithmetic and of circuit construction, and they are neither a uniform count of scalar operations nor a time.
#
# With `max_work` set to 100,000,000 for this demonstration (the default sets no limit), planning refuses the QCELS plan before any evaluation. The remedy is the default `max_work`, and the solve takes under a second.

# %%
## Setup: imports
from nwqlib import Eigenproblem
from nwqlib.algorithms import QCELS

## Problem: the chain's Hamiltonian as a dense matrix, and the Hartree–Fock basis state
hamiltonian = molecule.hamiltonian.to_matrix()  # dense 256 × 256 matrix, hartree
initial_vector = np.zeros(len(hamiltonian))     # the Hartree–Fock basis state
initial_vector[sum(1 << mode for mode, occupied in enumerate(molecule.reference_occupations) if occupied)] = 1.0
dense_problem = Eigenproblem(A=hamiltonian, unit="Hartree")

## NWQLib: plan QCELS with a work limit too small for it, and print the refusal
DEMONSTRATION_MAX_WORK = 100_000_000  # below what this plan needs, to show the refusal
started = perf_counter()
try:
    plan(dense_problem, method=QCELS(initial_state=initial_vector, max_time=40.0, num_times=64,
                                     max_work=DEMONSTRATION_MAX_WORK), execution="classical", seed=7)
except ValueError as refusal:
    print(f"Refused after {perf_counter() - started:.4f} s, before any evaluation:\n{refusal}")

## NWQLib: plan again with the default max_work, estimate the plan and solve it
qcels_plan = plan(dense_problem, method=QCELS(initial_state=initial_vector, max_time=40.0, num_times=64),
                  execution="classical", seed=7)  # the remedy: the default max_work
qcels_cost = estimate(qcels_plan)
qcels_long = solve(qcels_plan, progress=False)

## Check: error of the QCELS energy against FCI
qcels_long_error_mha = MILLIHARTREE * (qcels_long.eigenvalue - E_FCI)

## Display only: memory, work and error at the default max_work
show_table([
    ("Peak memory of known buffers", format_bytes(amount(qcels_cost, "known_memory", "host")),
     "Stated by estimate before the run"),
    ("Work of the evaluation", amount(qcels_cost, "classical_work"),
     "Units, a planning quantity, not seconds. Estimate"),
    ("Error against FCI [mHa]", qcels_long_error_mha, "Measured against reference"),
], headers=("At the default max_work", "Value", "Meaning"))

# %% [markdown]
# Planning checks the work in stages, and the message names the amount of the stage it was checking.
#
# A later stage of this plan needs more than that named amount and more than the estimate in the table. A limit raised only to the named amount would therefore bring a second refusal, which names the later stage's amount. The default leaves room for both stages.
#
# ## 2. What it costs
#
# **When the chain runs as circuits, the quantum cost is circuits, qubits and shots. The classical cost is memory, work and time on this computer.**
#
# `estimate` leaves the circuit and gate counts of ADAPT unavailable. The circuit count therefore comes from the pair rule of Appendix A, one circuit for each pair of basis states, and the count of finite-shot settings comes from its grouped rule.
#
# The cell that shows the result card planned the chain as circuits without running them. Counts marked exact readout assume that the simulator evaluates the matrix elements directly from the complex state amplitudes, without shot sampling. These calculations still use floating-point arithmetic.
#
# ADAPT chooses the generators, and with them the circuits, from earlier results, while every angle stays fixed at `THETA`. The number of circuits also depends on those results, so `estimate` leaves the circuit, gate and work counts unavailable. It reports zero only where no evaluation can contribute, such as the shots with exact readout.
#
# For the same reason, `estimate` treats each kind of evaluation of the plan, such as the gradient screening, the matrix elements of a pair of basis states or an energy, as a template that the iteration fills in.
#
# Qubits and memory are the footprint of these templates, given at the parameter values that the plan declares. They are neither measured peaks nor the peak over the evaluations of a run.
#
# The pair rule counts the whole run, and Go deeper B checks it against executed circuits on H₂.

# %%
## NWQLib: read the number of basis states of the run, and count the non-identity Pauli terms of H
# result.pencil holds the overlap matrix S, the projected Hamiltonian H and their diagnostics.
basis_states = len(result.pencil.overlap)
pauli_terms = sum(1 for label, _ in molecule.hamiltonian.to_list() if set(label) != {"I"})

## NWQLib: plan the chain with 1,000 shots without running it, timed, and read its measurement groups
started = perf_counter()
sampled_plan = plan(problem, method=molecule.adapt_method(pool=POOL, theta=THETA, max_iterations=MAX_ITERATIONS),
                    shots=1000, seed=7)  # planned with finite shots, not run
sampled_plan_seconds = perf_counter() - started
# plan.reconstruction holds what planning chose and computed for the method, here the measurement groups.
energy_groups = len(sampled_plan.reconstruction.energy_groups)  # qubit-wise commuting groups of the Pauli terms

## Display only: quantum cost of the chain as circuits, from estimate and the rules of Appendix A
show_table([
    ("System qubits", amount(circuit_cost, "system", "logical_device"), "Footprint from estimate"),
    ("Qubits per pair circuit", molecule.num_qubits + 1, "System qubits and one ancilla"),
    ("Circuits of the whole run, exact readout", pair_circuits(basis_states),
     f"Pair rule, {basis_states} basis states. The gradients reuse these circuits"),
    ("Shots, exact readout", amount(circuit_cost, "shots"), "Zero in estimate, because exact readout samples no shots"),
    ("Settings with finite shots", grouped_settings(basis_states, energy_groups),
     f"Grouped rule, {energy_groups} groups of qubit-wise commuting Pauli terms, real parts only. "
     "The gradient screening adds more"),
    ("Settings with finite shots, termwise", hadamard_tests(basis_states, pauli_terms),
     f'Hadamard tests, one per Pauli term of each pair and one per off-diagonal overlap, {pauli_terms} Pauli '
     'terms, matrix_measurement="termwise", real parts only'),
    *[(label, "not available", "Not given by estimate, because ADAPT chooses each circuit from earlier results")
      for label, metric in (("CX gates", "cx"), ("Depth", "logical_depth"), ("T gates", "t"))
      if amount(circuit_cost, metric) is None],
], headers=("Quantum cost, the chain as circuits", "Count", "Source"))

# %% [markdown]
# **Planning as circuits.** Before any circuit runs, `plan` forms the commutator $[H, A_i]$ of every pool generator $A_i$. Its expectation in the current state is the energy gradient that selects the next generator.
#
# Planning keeps the Pauli terms above the cutoff and stores each distinct Pauli string once for all generators, with the terms of each generator as positions in that list and their coefficients.
#
# A gradient screening measures each string of the generators not yet selected once and sums, for each generator, its coefficients times those expectations. With shots, the strings are measured in groups of qubit-wise commuting strings. The table reads both plans of the chain.

# %%
## Setup: sizes of the shared commutator table of a quantum ADAPT plan
def commutator_table(planned):
    """Sizes of the shared commutator table of a quantum ADAPT plan, read from its records."""
    rec = planned.reconstruction
    words = -(-rec.num_qubits // 32)  # 64-bit words per Pauli string, two bits per qubit
    return dict(generators=len(rec.pool), terms=rec.commutators.rows, strings=rec.commutators.labels,
                largest=max(member.commutator_rows for member in rec.pool), groups=len(rec.groups),
                bytes=16 * rec.commutators.rows + 8 * words * rec.commutators.labels + 8 * (len(rec.pool) + 1))


## NWQLib: read the commutator tables of both plans of the chain
exact_table, sampled_table = commutator_table(circuit_plan), commutator_table(sampled_plan)

## Display only: the two plans side by side
show_table([
    ("Pool generators", exact_table["generators"], sampled_table["generators"], "One commutator each"),
    ("Pauli terms of all commutators", exact_table["terms"], sampled_table["terms"],
     f"Kept above the cutoff {circuit_plan.reconstruction.pauli_cutoff:.1g}"),
    ("Pauli terms of the largest commutator", exact_table["largest"], sampled_table["largest"], "Of one generator"),
    ("Distinct Pauli strings", exact_table["strings"], sampled_table["strings"],
     "Each measured once per screening and shared by the generators"),
    ("Arrays of the commutator table", format_bytes(exact_table["bytes"]), format_bytes(sampled_table["bytes"]),
     "16 bytes per term, 8 per string up to 32 qubits and 8 per generator. A saved plan stores them once"),
    ("Measurement groups of a screening", "Not grouped", sampled_table["groups"],
     "Qubit-wise commuting strings measured together"),
    ("Planning time on this computer", f"{circuit_plan_seconds:.2f} s", f"{sampled_plan_seconds:.2f} s",
     "Measured, chemistry setup not included"),
], headers=("Planning the chain as circuits", "Exact readout", "1,000 shots", "Meaning"))

# %%
## NWQLib: read the run's record of its classical cost
trace = result.data.trace

## Display only: classical cost before and during the run
show_table([
    ("Memory of known buffers, one evaluation", format_bytes(amount(host_cost, "known_memory", "host")),
     "Not measured"),
    ("Work [units, a planning quantity, not seconds]", "Not predicted",
     f"{trace.host_work_reserved:,} counted for the evaluation"),
    ("Stored run data", "Not predicted", format_bytes(trace.data_bytes)),
    ("Time on this computer", "Not predicted", f"{seconds:.1f} s for the chemistry setup and the solve, "
     f"{sum(event.timing.seconds for event in trace.events):.2f} s of it in its {len(trace.events)} classical evaluations"),
], headers=("Classical cost", "Before the run", "Recorded by the run"))

# %% [markdown]
# - **Memory** is the footprint that `estimate` gives for one classical evaluation. It counts the known buffers of the cached state vectors, the action tables and the Hamiltonian, sized for the largest basis that `max_iterations` allows. Python, PySCF and the rest of the process add to it.
# - **Work.** Each evaluation is checked against `max_products`, the limit on scalar products per evaluation, before it starts, because ADAPT chooses the next evaluations from earlier results. No total is therefore stated before the run.
# - **Not estimated:** physical qubits, error correction, run time on hardware and price.
#
# ## 3. How accurate?
#
# **The energy is measured against the exact full configuration interaction (FCI) energy, and each row says which kind of number it is.** With exact matrix elements the energy is a Rayleigh–Ritz value, which in exact arithmetic cannot fall below the exact energy.

# %%
## NWQLib: read the projected eigenvalue problem and the summary of the result's report
pencil = result.pencil
report_summary_line = result.report()["summary"].splitlines()[1]  # the second line of the report's summary

## Check: errors of ADAPT-GCiM and CCSD against FCI
adapt_error_mha = MILLIHARTREE * (result.eigenvalue - E_FCI)
ccsd_error_mha = MILLIHARTREE * (references["CCSD"] - E_FCI)

## Display only: accuracy table with the kind of each number
show_table([
    ("Error against FCI [mHa]", adapt_error_mha,
     "Measured against reference, the CASCI energy over all orbitals"),
    ("Lower bound on the energy", f"{E_FCI:.6f} Ha, the FCI energy",
     "Proven for exact matrix elements in exact arithmetic (Rayleigh–Ritz). Floating-point roundoff can move the "
     "computed energy slightly below it"),
    ("CCSD error [mHa]", ccsd_error_mha, "Measured against reference, for comparison"),
    ("Projected residual ‖Hc − ESc‖", pencil.projected_residual, "Measured: accuracy of the small eigensolve"),
    ("Overlap condition number", pencil.overlap_condition_number, "Measured: sensitivity to errors in S and H"),
    ("Ground state established by the run alone", None,
     "Unavailable. The result's report says: " + report_summary_line),
], headers=("Quantity", "Value", "Kind of number"))

# %% [markdown]
# **The number of iterations trades accuracy for circuits.** Each iteration adds two basis states, so the error falls in steps while the circuits grow with the square of the basis. The table reads both from this run.

# %%
## Check: error against FCI and cumulative pair circuits after each iteration
iteration_rows = [(step.iteration, "Hartree–Fock state" if step.iteration == 0 else excitation(result, step.selected[-1]),
                   MILLIHARTREE * (step.energy - E_FCI), pair_circuits(2 * step.iteration))
                  for step in result.history]

## Display only: the iteration table
show_table(iteration_rows,
           headers=("Iteration", "Generator added", "Error [mHa]", "Circuits, exact readout, cumulative"))

# %% [markdown]
# With the default parameters the first three generators leave the error above 200 mHa, and a double excitation at iteration 4 brings it to about 27 mHa. The eighth generator brings it to the level of floating-point roundoff.
#
# ## 4. How large can I go?
#
# **The memory of the local simulator sets the size, and other limits apply only where you or the backend set them.** For ADAPT, `plan` and `estimate` give only the footprint of one evaluation, because ADAPT chooses its circuits from earlier results. The table lists the limits this run had and the chain's use of them.
#
# [Planning at scale](resource_estimation_at_scale.ipynb) plans a fixed GCiM trial basis at 80 to 100 qubits, sizes no simulator holds, and there `estimate` gives the total settings, shots and CX gates.

# %%
## NWQLib: read the limits of this run
limits = trace.limits

## Display only: the limits this run had and the chain's use of them
show_table([
    ("Simulator memory limit", "Physical memory (default)" if limits.simulator_memory_mb is None else f"{limits.simulator_memory_mb:,} MiB",
     f"Default simulator_memory_mb. The {molecule.num_qubits + 1} qubits of a pair circuit hold a "
     f"{format_bytes(16 << (molecule.num_qubits + 1))} complex128 state"),
    ("Circuits per run", "No limit on Aer (default)" if limits.max_total_circuits is None else f"{limits.max_total_circuits:,}",
     f"Default max_total_circuits, which is 512 on a backend that may charge. This run as circuits needs {pair_circuits(basis_states)}"),
    ("Basis states", 2 * method.max_iterations, f"At most two per iteration of max_iterations. This run uses {basis_states}"),
    ("Scalar products per evaluation", "No limit (default)" if method.max_products is None else f"{method.max_products:,}",
     "Default max_products. It also covers planning the chain as circuits"),
    ("Exact evaluation: memory of known buffers", format_bytes(amount(host_cost, "known_memory", "host")),
     "Footprint of one evaluation from estimate, not measured"),
], headers=("Limit or cost", "Value", "Meaning"))

# %% [markdown]
# ## 5. What does it assume?
#
# **The runs are noiseless, and every circuit count is a logical count.** Exact evaluation computes states and matrix elements directly. For the ADAPT-GCiM circuits the simulator computes the matrix elements from the final state amplitudes without shot sampling. Finite-shot runs sample outcomes without a noise model.
#
# The same finite-shot request runs with a noise model on the local simulator ([Local Aer](../docs/aer.md)). [Choose a backend](../docs/backends.md) lists the other backends.
#
# The FCI reference is exact only within the STO-3G basis and the active space, so every energy here describes that model of the molecule.
#
# ## 6. Another molecule, or your own Hamiltonian
#
# The cell below is the eigenvalue workflow without the chemistry helper. It writes H₂ at 0.74 Å in the STO-3G basis as 15 Pauli strings and compares Lanczos and ADAPT-GCiM with exact diagonalization. Replace `my_H` and `my_initial_state` with your own.
#
# - **Another molecule.** Change `GEOMETRY`, `BASIS` and `ACTIVE_SPACE` in the first cell and run the notebook again. For example, `"Li 0 0 0; H 0 0 1.6"` with `ACTIVE_SPACE = (2, 5)` is a 10-qubit LiH problem.
# - **Active space.** When the active space leaves orbitals out, complete-active-space configuration interaction (CASCI) is exact only within it, while MP2 and coupled-cluster singles and doubles (CCSD) use all orbitals.
# - **Hamiltonian.** The Hamiltonian is a Qiskit `SparsePauliOp`, in which qubit 0 is the rightmost character of each label. The 15 coefficients are the Jordan–Wigner coefficients rounded to eight decimals, in the spin-orbital order of `build_gcim_chemistry_problem`. A dense or sparse matrix works for exact evaluation ([Supply inputs](../docs/inputs.md)).
# - **Initial state.** `ingest_occupation("1100", num_qubits=4)` prepares the basis state with qubits 0 and 1 occupied, listing qubit 0 first. A product state, a vector or a Qiskit circuit also works.
# - **Pool.** `pool="spin_adapted_sd"` with `n_spatial_orbitals=2` assumes the interleaved order of the chemistry helper, with the two spins of orbital $p$ on qubits $2p$ and $2p+1$. For a Hamiltonian that is not molecular, start with Lanczos or QCELS, or pass your own generators ([GCiM guide](../docs/algorithms/gcim_guide.md)).
# - **Size limits.** Both solves run as circuits on the Aer simulator. Lanczos adds qubits that address the Pauli terms, and each ADAPT pair circuit adds one ancilla. Aer sets no circuit limit by default. On a backend that may charge, the default limit of 512 circuits allows 15 ADAPT iterations with exact readout.
# - **Output.** The outputs are `my_lanczos.eigenvalue` and `my_adapt.eigenvalue`, in hartree here. With exact matrix elements each lies at or above the ground-state energy but does not certify it.

# %%
## Setup: imports
import numpy as np
from qiskit.quantum_info import SparsePauliOp

from nwqlib import Eigenproblem, plan, solve
from nwqlib.algorithms import ADAPT, Lanczos
from nwqlib.problems import ingest_occupation

## Problem: your Hamiltonian and initial state
my_H = SparsePauliOp.from_list([  # your Hamiltonian, here H2 at 0.74 Å in hartree
    ("IIII", -0.09706627), ("IIIZ", 0.17141283), ("IIZI", 0.17141283), ("IZII", -0.22343154),
    ("ZIII", -0.22343154), ("IIZZ", 0.16868898), ("IZIZ", 0.12062523), ("ZIIZ", 0.16592785),
    ("IZZI", 0.16592785), ("ZIZI", 0.12062523), ("ZZII", 0.17441288), ("XXYY", -0.04530262),
    ("YYXX", -0.04530262), ("XYYX", 0.04530262), ("YXXY", 0.04530262),
])
my_initial_state = ingest_occupation("1100", num_qubits=4)  # your initial state, here the Hartree–Fock state

## NWQLib: solve with Lanczos and with ADAPT-GCiM
my_problem = Eigenproblem(A=my_H, unit="Hartree")
my_lanczos = solve(my_problem, method=Lanczos(initial_state=my_initial_state, krylov_dimension=2), seed=7,
                   progress=False)
my_adapt = solve(my_problem, method=ADAPT(initial_state=my_initial_state, pool="spin_adapted_sd", n_spatial_orbitals=2),
                 seed=7, progress=False)

## Check: exact diagonalization with NumPy, and the error of each method
my_exact = np.linalg.eigvalsh(my_H.to_matrix())[0]
my_lanczos_error = my_lanczos.eigenvalue - my_exact
my_adapt_error = my_adapt.eigenvalue - my_exact

## Display only: the exact energy and both errors
print(f"exact diagonalization {my_exact:.6f} Ha, error of Lanczos {my_lanczos_error:.1e} Ha, "
      f"of ADAPT-GCiM {my_adapt_error:.1e} Ha")

# %% [markdown]
# ### Repeat one measurement and compare the two analyses
#
# The H₂ calculation above used exact matrix elements. To see what another measurement buys, run Lanczos on Aer with a budget of 1,200 shots. The first 300 shots guide the allocation of the other 900 among three moments. The final count table measures the third moment. Use it to request 100 more shots for that moment alone.

# %%
from nwqlib.algorithms.lanczos import SensitivitySampling
from nwqlib.execution import Run

sampling = SensitivitySampling(total_shots=1200, pilot_fraction=0.25)
sampled_method = Lanczos(initial_state=my_initial_state, krylov_dimension=2, sampling=sampling)
with Run(plan(my_problem, method=sampled_method, seed=7), progress=False) as moment_run:
    original = moment_run.wait()
    source = original.data.observations.chunks[-1]
    extra = moment_run.measure_extra(source, shots=100)
    combined = moment_run.analyze(additional=[extra])

print(f"{source.experiment} on Aer: {source.returned_shots} main shots + {extra.returned_shots} extra")
print(f"Original energy {original.eigenvalue:.6f} Ha, combined energy {combined.eigenvalue:.6f} Ha")
print(f"Exact diagonalization {my_exact:.6f} Ha")

# %% [markdown]
# The estimated energy can fall below the exact ground energy because shot noise changes the measured moments. The Rayleigh–Ritz upper bound assumes exact projected matrices.
#
# To compare several selections of completed measurements, call `analyze` again inside the `with` block, while the Run is open. Only `measure_extra` buys more shots. The [original result and shot allocation](../docs/run_archives.md#additional-measurements) stay available. A decision to continue based on the measured values can invalidate a fixed-sample bound.
#
# **Which measurements can you repeat in Fourier phase estimation?** Randomized Fourier estimation (RFE) and statistical phase estimation (SPE) draw powers of the evolution operator. Each query measures a real or imaginary part for one power. When a power occurs $m$ times, its query requests $64m$ shots here. Calling `measure_extra(source)` repeats that request. It increases the number of shots for that query and leaves the number of draws of the power unchanged. For SPE, `overlap_lower_bound=0.4` assumes the initial state has at least 40% probability in the ground state. Check that assumption when changing the input.

# %%
from nwqlib.algorithms import RFE, SPE

for fourier in (RFE(initial_state=my_initial_state, num_samples=8, num_frequencies=9),
                SPE(initial_state=my_initial_state, num_samples=8, fourier_degree=4,
                    grid_size=64, overlap_lower_bound=0.4)):
    fourier_plan = plan(my_problem, method=fourier, shots=64, seed=7)
    with Run(fourier_plan, progress=False) as phase_run:
        first = phase_run.wait()
        query = first.data.observations.chunks[-1]
        more = phase_run.measure_extra(query)
        updated = phase_run.analyze(additional=[more])
    counts = next(row for row in updated.exposure if row.experiment == query.experiment)
    print(f"{type(fourier).__name__} on Aer, {counts.experiment}: {counts.multiplicity} draws, "
          f"{counts.requested} original shots, {counts.selected_requested} requested for this query, "
          f"{counts.received} received")

# %% [markdown]
# These small examples show how shots are counted. The number of powers and the resolution of the energy grid also limit what a phase estimate can resolve.
#
# ## 7. What NWQLib adds
#
# - **Planning beyond simulation.** `plan` and `estimate` work at sizes no simulator holds ([Planning at scale](resource_estimation_at_scale.ipynb)).
# - **The formula behind every number.** The circuit counts follow the pair rule of Appendix A, which Go deeper B checks against executed circuits. [Mathematics](../docs/mathematics.md) gives the resource formulas, and [Planning at scale](resource_estimation_at_scale.ipynb) compares them with compiled circuits at small sizes.
# - **One argument switches the method.** `method=Lanczos(...)`, `method=QCELS(...)` or `method=QFD(...)` in the same `solve` call replaces ADAPT-GCiM (Go deeper D).
# - **Measurement and basis options.** `acquisition=PencilAcquisition(...)` changes only how the matrix elements are measured, and `basis_growth=BoundedRitzGrowth(...)` grows a basis of short generator products. The [GCiM guide](../docs/algorithms/gcim_guide.md#choose-the-measurement-and-the-basis) says which to choose for common inputs, and the [shallow-circuit notebook](gcim_qfd_shallow_workflows.ipynb) compares them on H₂ and this chain.
# - **Reanalysis without new evaluation.** The result keeps every matrix element, so `result.analyze` solves again with another overlap cutoff (Go deeper C).
# - **Saved and reloaded.** A saved result reloads with its matrix elements, and its numbers can be recomputed (Appendix B).
#
# [Why NWQLib](../docs/why_nwqlib.md) compares this workflow with other packages.
#
# ## Go deeper
#
# ### A. The chain, its reference energies and ADAPT-GCiM step by step
#
# **Why is this chain hard for classical methods, and what does each ADAPT-GCiM iteration do?** This section reads the references and the run, and runs no solve.
#
# The minimal STO-3G basis gives each hydrogen atom one orbital. Four spatial orbitals hold four electrons, and each spin orbital becomes one qubit. `ACTIVE_SPACE = (4, 4)` keeps every orbital active, so complete-active-space CI (CASCI) is exact diagonalization, the full configuration interaction (FCI) reference.
#
# Errors are in millihartree (mHa). A negative error means an energy below the exact value, which a variational method can never produce. CCSD, widely used in quantum chemistry, is not variational, and at this bond length its error has the wrong sign.

# %%
## Check: error of each classical method against FCI
reference_error_rows = [(name + " error", MILLIHARTREE * (energy - E_FCI), "mHa relative to FCI")
                        for name, energy in references.items()]

## Display only: size of the chain, its FCI energy and the errors of the classical methods
show_table([
    ("Qubits", molecule.num_qubits, f"{molecule.n_spatial_orbitals} spatial orbitals, {molecule.num_electrons} electrons"),
    ("Pauli terms", len(molecule.hamiltonian), "Including the constant nuclear-repulsion term"),
    ("FCI energy", f"{E_FCI:.2f}", "Hartree, exact in this basis"),
    *reference_error_rows,
])

# %% [markdown]
# Every member $A_k$ of the operator pool is an anti-Hermitian excitation operator, a single excitation between two spatial orbitals or a spin-adapted double excitation. It defines a unitary *generating function* $G_k(\theta)=e^{\theta A_k}$, whose angle stays at $\pi/4$. Starting from the Hartree–Fock state $|\phi_0\rangle$, each iteration does three things:
#
# 1. **Select.** Evaluate the energy gradient $\langle\psi|[H,A_k]|\psi\rangle$ for every pool member at the current product state $|\psi\rangle=G_{k_m}(\theta)\cdots G_{k_1}(\theta)|\phi_0\rangle$, and pick the largest in magnitude.
# 2. **Expand.** Add new basis states built from the selected generator, including its product with the earlier ones.
# 3. **Diagonalize.** Evaluate $H_{ij}=\langle\psi_i|H|\psi_j\rangle$ and $S_{ij}=\langle\psi_i|\psi_j\rangle$ for the new basis states and solve the generalized eigenvalue problem $Hc=ESc$.
#
# The lowest generalized eigenvalue is the ADAPT-GCiM energy. It comes from a subspace, so in exact arithmetic it cannot fall below the exact energy when $H_{ij}$ and $S_{ij}$ are exact (the Rayleigh–Ritz principle).
#
# With `execution="classical"` the gradients and matrix elements are exact, and the selection rule and eigenvalue problem are those of the quantum algorithm.
#
# <details><summary>Sources, orbital signs and the stopping rule</summary>
#
# ADAPT-GCiM comes from [Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3). Its Figure 4 follows the same algorithm on linear and square H₄, LiH, BeH₂ and H₆. This notebook uses a linear H₄ chain at a longer bond length than the paper's H₄ panels.
#
# The selection rule is steps 5–7 of ADAPT-VQE ([Grimsley et al. (2019)](https://arxiv.org/abs/1812.11173v2), Sec. II.B). The fixed angle and the basis growth follow the METHODS section of [Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3), p. 9. $Hc=ESc$ is the discretized Hill–Wheeler equation, Eq. (13) of [Zheng et al. (2023)](https://arxiv.org/abs/2212.09205v1).
#
# The [GCiM guide](../docs/algorithms/gcim_guide.md) links each step to its code.
#
# The iterations depend on the signs of the molecular orbitals. Every generating function uses the same fixed angle, and replacing $A_k$ by $-A_k$ changes the states $e^{\theta A_k}\cdots|\phi_0\rangle$ that the basis spans.
#
# NWQLib fixes each arbitrary orbital sign when it builds the Hamiltonian, which removes the dependence on the eigensolver's sign choices. A rotation within a subspace of degenerate orbitals, or rounding that decides between generators whose gradients tie in exact arithmetic, can still change the sequence of iterations.
#
# `MAX_ITERATIONS` limits the run. [Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3) stop a run once the energy has changed by less than $10^{-6}$ Ha in ten consecutive iterations, their setting for H₄, or in fewer iterations when 20% of the unselected pool members, rounded up, is smaller.
#
# NWQLib applies this rule within the limit set by `MAX_ITERATIONS`, with the tolerance set to $10^{-6}$ of the operator's [energy scale](../docs/algorithms/gcim_adapt.md#energy-thresholds-and-units).
#
# </details>
#
# ### B. The same algorithm as quantum circuits
#
# **Do quantum circuits give the same energies as the exact evaluation, and how many circuits does ADAPT-GCiM need?** The cell builds H₂ at 0.74 Å with the chemistry helper and runs ADAPT-GCiM once as circuits and once with exact evaluation. The two solves take under a second.
#
# With exact readout each pair of basis states $\psi_i,\psi_j$ is prepared once, as the joint state of one ancilla qubit and the system:
#
# $$(|0\rangle|\psi_i\rangle+|1\rangle|\psi_j\rangle)/\sqrt2$$
#
# The simulator computes the overlap $\langle\psi_i|\psi_j\rangle$ and $\langle\psi_i|H_0|\psi_j\rangle$ from the final state, where $H_0$ is $H$ without its identity term.
#
# A diagonal element needs only the system state $\psi_i$. The circuit of the current full product state also returns the commutator gradients that the selection step uses, so that step adds no circuit.
#
# <details><summary>Measurement settings for finite shots</summary>
#
# With finite shots the default `PencilAcquisition()` measures the same joint state in several settings. Each setting measures one group of qubit-wise commuting Pauli terms of $H$ in their common eigenbasis, together with the ancilla in the X basis. The counts give the real parts of $\langle\psi_i|P_k|\psi_j\rangle$ for every term $P_k$ of the group and of the overlap.
#
# The molecular Hamiltonian, the Hartree–Fock state and the spin-adapted generators are real, so the projected Hamiltonian $H$ and overlap $S$ have real entries for the ideal preparations. NWQLib recognizes this structure and omits the ancilla Y settings for their imaginary parts ([GCiM guide](../docs/algorithms/gcim_measurements.md#how-matrix-elements-are-obtained)).
#
# `PencilAcquisition(matrix_measurement="termwise", pair_preparation="controlled")` instead measures one Hadamard test per Pauli term, whose ancilla outcome probabilities are $\tfrac12\pm\tfrac12\,\mathrm{Re}\langle\psi_i|P_k|\psi_j\rangle$ ([Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3), Appendix G, Eqs. (G4)–(G5)).
#
# </details>

# %%
## NWQLib: build H₂ at 0.74 Å, then solve it as circuits and with exact evaluation
h2 = build_gcim_chemistry_problem("H 0 0 0; H 0 0 0.74", basis="sto-3g")
h2_method = h2.adapt_method(pool=POOL, theta=THETA)
h2_circuits = solve(h2.eigenproblem(), method=h2_method, execution="quantum", seed=7, progress=False)
h2_exact = solve(h2.eigenproblem(), method=h2_method, execution="classical", seed=7, progress=False)

## NWQLib: count the Pauli terms, the executed circuits and the instructions of each prepared circuit
h2_terms = sum(1 for label, _ in h2.hamiltonian.to_list() if set(label) != {"I"})
# The chunks of the observations that one circuit execution returned share its attempt, so the distinct
# attempts count the executed circuits.
h2_executed = len({chunk.attempt for chunk in h2_circuits.data.observations.chunks})
# data.receipts holds one preparation record per prepared circuit, with its operation count.
instructions = [receipt.native_operations for receipt in h2_circuits.data.receipts]

## Check: the circuit energy and the selected generators against the exact evaluation
h2_difference = abs(h2_circuits.eigenvalue - h2_exact.eigenvalue)
h2_same_selection = h2_circuits.selected == h2_exact.selected

## Display only: both energies, the circuits executed and their size
show_table([
    ("Energy from circuits", h2_circuits.eigenvalue, "Hartree"),
    ("Energy from exact evaluation", h2_exact.eigenvalue, "Hartree, the evaluation used for the chain"),
    ("Difference", h2_difference, "Hartree"),
    ("Generator added in iteration 1", excitation(h2_circuits, h2_circuits.selected[0]),
     f"The same in both runs: {h2_same_selection}"),
    ("Iterations", h2_circuits.history[-1].iteration, f"Stop reason: {h2_circuits.stop_reason}"),
    ("Circuits executed", h2_executed,
     f"Pair rule for {len(h2_circuits.pencil.overlap)} basis states: {pair_circuits(len(h2_circuits.pencil.overlap))}, "
     f"for any number of Pauli terms ({h2_terms} here)"),
    ("Qubits per circuit (at most)", h2.num_qubits + 1, f"{h2.num_qubits} system qubits and one ancilla"),
    ("Instructions per prepared circuit (min / median / max)",
     (min(instructions), int(np.median(instructions)), max(instructions)),
     "Recorded when each circuit was prepared, before compilation for a device"),
])

# %% [markdown]
# The two runs agree to rounding and select the same generator. For H₂ one iteration is exact, because the ground state lies in the span of the Hartree–Fock state and the doubly excited state that the first generator adds. This run checks the circuits, not the convergence.
#
# The default `max_products=None` sets no work limit, and the default `ExecutionLimits` set no circuit limit on Aer. The chain's 136 circuits also fit the default of 512 on a backend that may charge.
#
# With `shots=1000` the matrix elements are measured in the grouped settings of Appendix A, and each gradient screening needs one setting per group of qubit-wise commuting terms of its commutators.
#
# On Aer such a run of the chain with `shots=1000` has no default circuit or shot limit. A backend that may charge has defaults of 512 circuits and 1,000,000 shots. The reference needs 69 circuits and the first gradient screening needs 570 more. Their total of 639 exceeds the circuit limit, so the Run stops before preparing a circuit or spending any shots.
#
# `limits=ExecutionLimits(max_total_circuits=..., max_total_shots=...)`, with `ExecutionLimits` from `nwqlib.execution`, must then cover the larger totals.
#
# **On an IBM device.** The ADAPT-GCiM run on an IBM device was one iteration on a one-qubit operator, the operator $Z$ started from $\lvert+\rangle$ with the one-generator pool $\{iY\}$. It was measured with 2,000 shots per setting in four jobs: the reference energy, one gradient screening, one basis pair and the new diagonal element.
#
# The run checks the measured loop of one ADAPT iteration on a device, not a molecular energy like that of the chain. [Runs on IBM hardware](../docs/ibm.md#runs-on-ibm-hardware) gives the result of that run beside the exact value.
#
# The [IBM hardware workflow notebook](ibm_hardware_run.ipynb) goes through the steps of such a run, from the plan and its limits to reopening it after an interruption, with your own saved IBM account.
#
# ### C. When the energy becomes exact, and another overlap cutoff
#
# **Which directions does the final eigenvalue problem keep, and what changes with the overlap cutoff?** This section reads the result and solves four small eigenvalue problems. The four solves take under a second.
#
# The basis states overlap strongly, so some eigenvalues of the overlap matrix $S$ are tiny. NWQLib drops the directions whose overlap eigenvalues are at or below the cutoff, $10^{-12}$ by default, before it solves $Hc=ESc$.

# %%
## Check: numerical Krylov dimension of H from the Hartree–Fock state, computed with NumPy
reachable, exhausted = krylov_dimension(hamiltonian, molecule.reference_occupations)

## Display only: overlap spectrum of the final basis states
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.semilogy(np.abs(pencil.overlap_eigenvalues[::-1]), "o", color="#0072B2")
ax.axhline(pencil.overlap_cutoff, color="0.5", linestyle=":", label="Cutoff")
ax.set(xlabel="Index, largest first", ylabel="|Eigenvalue of S|",
       title=f"Overlap spectrum of the final {len(pencil.overlap)} basis states")
ax.legend(fontsize=8)
plt.show()

## Display only: kept rank, Krylov dimension and stop reason
show_table([
    ("Basis states / kept rank", (len(pencil.overlap), pencil.kept_rank), "Directions kept after the overlap cutoff"),
    ("Numerical Krylov dimension by two-pass reorthogonalization",
     f"{reachable} (exhaustion flag True)" if exhausted else f"constructed {reachable} directions, vector limit reached",
     "Relative tolerance 1e-10 on the residual, relative to ||H - trace(H) I/n||_inf. The flag is True when the "
     "Krylov space was exhausted within the 64-vector budget. The dimension is compared with the kept ADAPT rank as "
     "a separate diagnostic."),
    ("Stop reason", result.stop_reason, "max_iterations: the iteration budget was used"),
])

# %% [markdown]
# The Krylov count is the numerical dimension at the displayed tolerance. An equal number of kept ADAPT-GCiM directions does not establish that the two spaces coincide or contain the ground state.
#
# Exact Rayleigh–Ritz recovers the ground energy when its trial space contains a ground-state eigenvector. Here the independently computed FCI energy establishes the accuracy. For another molecule, inspect the energy error and the overlap spectrum separately from the Krylov dimension and the kept rank.
#
# A small energy error does not by itself certify the ground state. For larger molecules, where FCI is out of reach, the convergence of the energy with iterations and the overlap diagnostics are the available evidence.
#
# `result.analyze(overlap_cutoff=...)` solves the final eigenvalue problem again from the matrix elements kept in the result, with no new evaluation, as one would for noisy matrix elements from finite shots. The table repeats the solve with larger cutoffs.

# %%
## NWQLib: solve the final eigenvalue problem again at four overlap cutoffs, with the error of each against FCI
rows = []
for cutoff in (1e-12, 1e-4, 1e-3, 1e-2):
    reanalyzed = result.analyze(overlap_cutoff=cutoff)
    cutoff_error_mha = MILLIHARTREE * (reanalyzed.eigenvalue - E_FCI)
    rows.append((f"{cutoff:.0e}", reanalyzed.pencil.kept_rank, reanalyzed.pencil.overlap_condition_number,
                 cutoff_error_mha))

## Display only: kept directions, condition number and error for each cutoff
show_table(rows, headers=("Overlap cutoff", "Kept directions", "Overlap condition number", "Error [mHa]"))

# %% [markdown]
# Discarding more nearly dependent directions lowers the condition number of $S$ by four orders of magnitude, which protects the solve against errors in the matrix elements. It also removes part of the ground state, and the energy error grows to tens of mHa.
#
# The cutoff is therefore an analysis parameter to choose from the accuracy of the matrix elements, and the result lets you try several without repeating the evaluation.
#
# ### D. Other eigenvalue methods on the chain
#
# **How do Chebyshev Lanczos, QCELS and QFD, started from the same Hartree–Fock state, compare with ADAPT-GCiM on H₄?** The cell does three things:
#
# - It makes ten solves with exact evaluation, in about 1 s.
# - It makes one QFD solve as six 9-qubit circuits with exact readout, in a few seconds.
# - It plans the Lanczos and QCELS circuits without running them.
#
# **Chebyshev Lanczos** ([Kirby et al. (2023)](https://arxiv.org/abs/2208.00567v4)) builds a Krylov space from Chebyshev polynomials of $H$ applied to the initial state. Each extra Krylov dimension adds higher polynomial moments, measured through a block encoding of $H$.
#
# **QCELS** ([Ding and Lin (2023)](https://arxiv.org/abs/2211.11973v2)) measures the signal $\langle\phi_0|e^{-iHt}|\phi_0\rangle$ at times up to `max_time` and fits one complex exponential to it, whose frequency is the energy estimate.
#
# **QFD**, quantum filter diagonalization ([Parrish and McMahon (2019)](https://arxiv.org/abs/1909.08925v1), Sec. II.C), projects $H$ onto the states $V^p|\phi_0\rangle$ for a few integer powers $p$ of one fixed product-formula step $V$, here built from the number-conserving fermionic blocks of the same integrals ([QFD guide](../docs/algorithms/qfd_guide.md)). It runs as circuits only.
#
# Two quantities decide how well QCELS works. The squared overlap $p_0$ of the initial state with the ground state sets how strongly the ground-state frequency dominates the signal. `max_time` sets the longest coherent evolution, and with it the circuit depth.
#
# <details><summary>What the theorems of <a href="https://arxiv.org/abs/2211.11973v2">Ding and Lin (2023)</a> cover, and how NWQLib chooses the times</summary>
#
# **What the theorems cover.** At this bond length the Hartree–Fock state has $p_0=0.48$. This is below the 0.71 that the accuracy guarantee of [Ding and Lin (2023)](https://arxiv.org/abs/2211.11973v2) for a single fit assumes, so the QCELS errors below are empirical results for this Hamiltonian.
#
# QCELS measures $\langle\phi_0|U^p|\phi_0\rangle$ for integer powers $p$ of $U = e^{-i\tau H}$, that is at times $t = p\tau$, and fits a single complex exponential to these values by least squares ([Ding and Lin (2023)](https://arxiv.org/abs/2211.11973v2), Eqs. (9)–(13), p. 9). NWQLib makes this fit once, on one schedule of powers.
#
# [Ding and Lin (2023)](https://arxiv.org/abs/2211.11973v2) repeat the fit in their multi-level Algorithm 1 (p. 13) while doubling the time step. Their Theorem 2 (p. 14), which gives the Heisenberg-limited total cost, concerns that algorithm.
#
# Theorem 1 of [Ding and Lin (2023)](https://arxiv.org/abs/2211.11973v2), p. 14, covers a single fit on the consecutive times $t_n = n\tau$, $n = 0, \dots, N-1$, of their Eq. (6).
#
# If $p_0$ exceeds 0.71 and $N\tau$ is of order $\sqrt{1-p_0}/\epsilon$, the fitted energy then lies within $\epsilon$ of the ground-state energy, modulo $2\pi/\tau$, with high probability once enough samples are taken.
#
# For smaller overlaps, the procedure in Sec. IV of [Ding and Lin (2023)](https://arxiv.org/abs/2211.11973v2), p. 15, first finds a rough interval for the ground-state energy and applies a Fourier filter to the signal. A relative overlap above 0.71 then takes the place of $p_0$. NWQLib does not implement that step.
#
# **How NWQLib chooses the times.** We use $\hbar=1$, so time is in inverse hartree when energy is in hartree. NWQLib chooses the time step $\tau=0.9\pi/R$, where $R\ge|E|$ for every eigenvalue $E$. For a dense input $R$ is the largest absolute row sum of $H$. Every phase $\tau E$ then lies inside $(-\pi,\pi)$, so the fitted phase gives the energy without wrapping around.
#
# The largest power $P$ is `max_time` divided by $\tau$, rounded down. The schedule of powers depends on `num_times`:
#
# - When $P$ is at most `num_times`, the schedule holds every power from 0 to $P$.
# - Otherwise it keeps power 0 and spreads `num_times` integer powers over 1 to $P$.
#
# The cell sets `num_times=64`, more than the largest $P$ it reaches. Every value of `max_time` in the sweep therefore gives the consecutive powers of Eq. (6) of [Ding and Lin (2023)](https://arxiv.org/abs/2211.11973v2), the data set of Theorem 1.
#
# Spread powers with nearly equal gaps $g$ would make the fit nearly periodic in energy with the shorter period $2\pi/(g\tau)$, and for some longest times a replica of the ground-state peak can then win the fit.
#
# Exact evaluation removes the sampling error that Theorem 1 controls, but the overlap condition of Theorem 1 fails.
#
# </details>
#
# Lanczos and QCELS use exact evaluation here. QCELS evaluates the time signal from the dense matrix of Section 1. When they run as quantum circuits, either method accepts the Pauli sum directly.

# %%
## Setup: imports
from nwqlib.algorithms import QCELS, Lanczos
from nwqlib.algorithms import QFD
from nwqlib.algorithms.qfd import chemistry_evolution_terms
from nwqlib.problems import ingest_occupation

## Problem: the Hartree–Fock state, the initial state of every method
initial_state = ingest_occupation(molecule.reference_occupations, num_qubits=molecule.num_qubits)  # Hartree–Fock

## Check: squared overlap p₀ of the Hartree–Fock state with the exact ground state, from NumPy
overlap = abs(np.vdot(np.linalg.eigh(hamiltonian)[1][:, 0], initial_vector)) ** 2

## NWQLib: Lanczos at Krylov dimensions 2 to 6 with exact evaluation, and the error of each against FCI
krylov_dimensions = (2, 3, 4, 5, 6)  # brackets dimension 4, where Lanczos reaches chemical accuracy
lanczos_errors = [MILLIHARTREE * (solve(problem, method=Lanczos(initial_state=initial_state, krylov_dimension=k),
                                        execution="classical", seed=7, progress=False).eigenvalue - E_FCI)
                  for k in krylov_dimensions]

## NWQLib: QCELS at five longest times with exact evaluation, the error of each, and the schedule of the last
# Longest times in 1/hartree. At 2 the fit mixes eigenvalues, and at 40 it lies within chemical accuracy.
longest_times = (2.0, 10.0, 20.0, 30.0, 40.0)
qcels_runs = [solve(dense_problem, method=QCELS(initial_state=initial_vector, max_time=t, num_times=64),
                    execution="classical", seed=7, progress=False) for t in longest_times]
qcels_errors = [MILLIHARTREE * (run.eigenvalue - E_FCI) for run in qcels_runs]
# plan.reconstruction holds what QCELS planning chose: the time step, the powers and the bound R.
qcels_selection = qcels_runs[-1].plan.reconstruction

## Display only: error against the Krylov dimension and against the longest time
fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
for ax, values, errors, xlabel, title in (
    (axes[0], krylov_dimensions, lanczos_errors, "Krylov dimension", "Lanczos from Hartree–Fock"),
    (axes[1], longest_times, qcels_errors, "Longest evolution time [1/Ha]", "QCELS from Hartree–Fock"),
):
    ax.semilogy(values, np.abs(errors), "o-", color="#0072B2")
    ax.axhspan(1e-6, MILLIHARTREE * CHEMICAL_ACCURACY, color="#009E73", alpha=0.12, label="Chemical accuracy")
    ax.axhline(MILLIHARTREE * abs(references["CCSD"] - E_FCI), linestyle="--", color="#D55E00", label="|CCSD error|")
    ax.set(xlabel=xlabel, xticks=values, ylabel="|E − E_FCI| [mHa]", title=title + ", exact evaluation",
           ylim=(1e-3, 1e3))
    ax.legend(fontsize=8)
plt.show()

## NWQLib: QFD with the powers 0, 1 and 2 of one step V, as six pair circuits on Aer with exact readout
qfd_terms, qfd_diagnostics = chemistry_evolution_terms(molecule)  # fermionic generator of V, from the same integrals
qfd_run = solve(problem, method=QFD(initial_state=initial_state, time_step=0.5, powers=(0, 1, 2),
                                    evolution="fermionic_blocks", evolution_terms=qfd_terms,
                                    evolution_diagnostics=qfd_diagnostics),
                seed=7, progress=False)  # six pair circuits on Aer, exact readout

## NWQLib: plan the Lanczos and QCELS circuits without running them, and estimate them
lanczos_plan = plan(problem, method=Lanczos(initial_state=initial_state, krylov_dimension=krylov_dimensions[2]),
                    execution="quantum", seed=7)
qcels_plan = plan(problem, method=QCELS(initial_state=initial_state), execution="quantum", seed=7)
lanczos_circuit_cost = estimate(lanczos_plan)
qcels_circuit_cost = estimate(qcels_plan)

## Check: errors of ADAPT-GCiM and QFD against FCI
adapt_final_error_mha = MILLIHARTREE * (result.eigenvalue - E_FCI)
qfd_error_mha = MILLIHARTREE * (qfd_run.eigenvalue - E_FCI)

## Display only: the four methods side by side, then p₀ and the QCELS time step
show_table([
    ("ADAPT-GCiM", f"{result.history[-1].iteration} iterations", adapt_final_error_mha,
     molecule.num_qubits + 1, "Pair circuits of fixed-angle excitations. The circuit count grows with the basis size."),
    ("QFD", "powers 0, 1, 2 of one step of 0.5/Ha", qfd_error_mha,
     molecule.num_qubits + 1, "Pair circuits of controlled powers of one product-formula step V."),
    ("Lanczos", f"Krylov dimension {krylov_dimensions[2]}", lanczos_errors[2],
     amount(lanczos_circuit_cost, "logical_width", "logical_device"),
     "Repeated applications of a block encoding of H. Extra qubits address the Pauli terms."),
    ("QCELS", f"longest time {longest_times[-1]:g}/Ha", qcels_errors[-1],
     amount(qcels_circuit_cost, "logical_width", "logical_device"),
     f"Controlled time evolution up to t = {longest_times[-1]:g}/Ha, that is {qcels_selection.powers[-1].power} steps of τ."),
], headers=("Method", "Parameter", "Error [mHa], exact matrix elements", "Qubits of the planned circuit",
            "What the circuits contain"))
display(HTML(f"<p>Squared overlap p<sub>0</sub> of the Hartree–Fock state with the exact ground state: {overlap:.2f}. "
             f"QCELS time step τ = {qcels_selection.tau:.3g}/Ha, from the row-sum bound R = "
             f"{qcels_selection.spectral_radius_bound:.3g} Ha.</p>"))

# %% [markdown]
# With the default parameters, Lanczos reaches chemical accuracy with a four-dimensional Krylov space. Its circuits need more qubits, because the block encoding addresses each Pauli term with extra qubits.
#
# QCELS keeps the 9-qubit width of ADAPT-GCiM but needs long coherent evolution. At the shortest time the fit locks onto a mixture of eigenvalues and the error is hundreds of mHa.
#
# In this example, extending the longest time to 40/Ha separates the ground-state frequency, although the overlap stays below the 0.71 that the guarantee of [Ding and Lin (2023)](https://arxiv.org/abs/2211.11973v2) assumes.
#
# The plot compares five choices of the longest evolution time. Excited-state components of the Hartree–Fock state also contribute to the fitted signal, so these five points do not establish that increasing the longest time always lowers the error.
#
# `QCELS(max_time=...)` limits the evolution time and hence the circuit depth. The Krylov dimension of Lanczos sets the number of measured moments.
#
# QFD with three powers lies a few mHa above FCI. Its energy comes from six 9-qubit pair circuits with exact readout. Its basis comes from the time evolution of the Hartree–Fock state, with no generator pool, and more powers or another time step change that basis. The [shallow-circuit notebook](gcim_qfd_shallow_workflows.ipynb) compares three and five powers on this chain.

# %% [markdown]
# ## Appendix
#
# ### A. Circuit count of a quantum run of the chain
#
# With exact readout each pair $i\le j$ of the $b$ basis states is one circuit. The simulator computes $S_{ij}$ and the matrix element of $H$ without its identity term from the final state of that circuit.
#
# A diagonal pair prepares one basis state, and the circuit of each full product state also returns the gradients of that iteration's selection step. Together,
#
# $$N_{\rm exact}(b)=\frac{b(b+1)}{2},$$
#
# for any number of Pauli terms. With finite shots and real-only measurement, let $G$ be the number of groups of qubit-wise commuting non-identity Pauli terms. The default grouped measurement then uses $G$ settings for each pair, diagonal or not, so
#
# $$N_{\rm grouped}(b)=\frac{b(b+1)}{2}\,G.$$
#
# Measuring both the real and imaginary parts doubles the settings of each off-diagonal pair.
#
# Termwise real-only measurement with $P$ non-identity Pauli terms needs $P$ Hadamard tests for each diagonal element $H_{ii}$, since $S_{ii}=1$ needs none, and the real parts of $S_{ij}$ and of every Pauli term of $H_{ij}$ for each off-diagonal pair $i<j$, so
#
# $$N_{\rm termwise}(b)=bP+\frac{b(b-1)}{2}\,(P+1).$$
#
# The gradients add one setting per group of commuting terms of their commutators at each selection step. Circuits from earlier iterations are reused, so these are cumulative counts. The helper functions `pair_circuits`, `grouped_settings` and `hadamard_tests` implement them, and the table evaluates them for the basis sizes of this run.

# %%
## Display only: the three counts for the basis size after each iteration
show_table([(step.iteration, 2 * step.iteration, pair_circuits(2 * step.iteration),
             grouped_settings(2 * step.iteration, energy_groups), hadamard_tests(2 * step.iteration, pauli_terms))
            for step in result.history[1:]],
           headers=("Iteration", "Basis states", "Exact circuits", "Grouped settings (shots)",
                    "Termwise Hadamard tests (shots)"))

## Display only: the pair rule for H₂ beside the circuits executed in Go deeper B
print(f"H2 check: the pair rule gives {pair_circuits(len(h2_circuits.pencil.overlap))} circuits, "
      f"and Go deeper B executed {h2_executed}.")

# %% [markdown]
# ### B. A saved result, reloaded and recomputed
#
# `result.save` writes the plan, the result and every evaluated matrix element to a directory. Loading restores them without repeating any evaluation. The cell recomputes the energy error of the result card and a reanalysis from the loaded result and compares them with the original.

# %%
## Setup: imports
from pathlib import Path
from tempfile import mkdtemp

from nwqlib import load_result

## NWQLib: save the result to a temporary folder and load it back
restored = load_result(result.save(Path(mkdtemp()) / "h4-adapt-gcim"))

## NWQLib: recompute the error against FCI and reanalyze at overlap cutoff 1e-4 from the loaded result
card_error = MILLIHARTREE * (result.eigenvalue - E_FCI)
restored_error = MILLIHARTREE * (restored.eigenvalue - E_FCI)
restored_cutoff = restored.analyze(overlap_cutoff=1e-4).eigenvalue

## NWQLib: compare with the original, whose reanalysis at cutoff 1e-4 runs inside the table
show_table([
    ("Error against FCI [mHa], recomputed from the loaded result", restored_error,
     "Equal to the value in the result card" if restored_error == card_error
     else "Differs from the value in the result card"),
    ("Energy at overlap cutoff 1e-4 [Ha], reanalyzed after loading", restored_cutoff,
     "Equal to the reanalysis of the original"
     if restored_cutoff == result.analyze(overlap_cutoff=1e-4).eigenvalue else "Differs"),
])

# %% [markdown]
# ## References
#
# Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.
#
# - Ding, Z., & Lin, L. (2023). Even Shorter Quantum Circuit for Phase Estimation on Early Fault-Tolerant Quantum Computers with Applications to Ground-State Energy Estimation. PRX Quantum, 4(2), 020331. [arXiv:2211.11973v2](https://arxiv.org/abs/2211.11973v2) [doi:10.1103/PRXQuantum.4.020331](https://doi.org/10.1103/PRXQuantum.4.020331)
# - Grimsley, H. R., Economou, S. E., Barnes, E., & Mayhall, N. J. (2019). An adaptive variational algorithm for exact molecular simulations on a quantum computer. Nature Communications, 10(1), 3007. [arXiv:1812.11173v2](https://arxiv.org/abs/1812.11173v2) [doi:10.1038/s41467-019-10988-2](https://doi.org/10.1038/s41467-019-10988-2)
# - Kirby, W., Motta, M., & Mezzacapo, A. (2023). Exact and efficient Lanczos method on a quantum computer. Quantum, 7, 1018. [arXiv:2208.00567v4](https://arxiv.org/abs/2208.00567v4) [doi:10.22331/q-2023-05-23-1018](https://doi.org/10.22331/q-2023-05-23-1018)
# - Parrish, R. M., & McMahon, P. L. (2019). Quantum Filter Diagonalization: Quantum Eigendecomposition without Full Quantum Phase Estimation. [arXiv:1909.08925v1](https://arxiv.org/abs/1909.08925v1)
# - Zheng, M., Peng, B., Li, A., Yang, X., & Kowalski, K. (2024). Unleashed from constrained optimization: quantum computing for quantum chemistry employing generator coordinate inspired method. npj Quantum Information, 10, 127. [arXiv:2312.07691v3](https://arxiv.org/abs/2312.07691v3) [doi:10.1038/s41534-024-00916-8](https://doi.org/10.1038/s41534-024-00916-8)
# - Zheng, M., Peng, B., Wiebe, N., Li, A., Yang, X., & Kowalski, K. (2023). Quantum algorithms for generator coordinate methods. Physical Review Research, 5(2), 023200. [arXiv:2212.09205v1](https://arxiv.org/abs/2212.09205v1) [doi:10.1103/PhysRevResearch.5.023200](https://doi.org/10.1103/PhysRevResearch.5.023200)
