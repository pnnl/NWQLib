# %% [markdown]
# # Ground energies from occupation measurements with QSCI
#
# Given an active-space Hamiltonian and a reference determinant, quantum-selected configuration interaction (QSCI, [Kanno et al. (2023)](https://arxiv.org/abs/2302.11320v1)) uses sampled occupations to choose determinants for a classical ground-energy calculation. Start with a two-site Hubbard model on four qubits. The example uses 400,000 shots in total on the local Aer simulator.
#
# From the repository root, install this checkout with `python -m pip install -e ".[aer,notebook]"`. Keep `qsci_design.py`, `ibm_hardware_data.py` and the `data` folder alongside this notebook for the six-site example and the recorded eight-site IBM data. The full notebook takes about 15 s on an Apple M3 Max (Python 3.14.10, Qiskit 2.6.2, Aer 0.18.4).
#
# > **Choose your starting point**
# >
# > - Hamiltonian and reference: run the next cell.
# > - Your own circuits, external counts, a saved Result or IBM hardware: use Section 4.
# > - For the selection comparison, see the six-site calculation and Sections 1–3. Section 5 uses recorded IBM counts and the appendix derives the reference energies.

# %%
from nwqlib import ActiveSpaceProblem, solve
from nwqlib.algorithms import QSCI
from nwqlib.operators import ingest_fermion

# Two sites with hopping -1 Ha for each spin and on-site repulsion 2 Ha.
site_terms = []
for i, j in ((0, 1), (2, 3)):
    site_terms.extend([(-1.0, ((i, 1), (j, 0))), (-1.0, ((j, 1), (i, 0)))])
for a, b in ((0, 2), (1, 3)):
    site_terms.append((2.0, ((a, 1), (b, 1), (b, 0), (a, 0))))

site_problem = ActiveSpaceProblem(
    H=ingest_fermion(site_terms, num_modes=4),
    alpha_modes=(0, 1), beta_modes=(2, 3), n_alpha=1, n_beta=1,
    spin_orbitals="restricted", orbital_basis="site orbitals", unit="Hartree",
)
site_reference = (0, 2)  # both electrons on the first site
guided = solve(site_problem, method=QSCI(reference=site_reference), shots=400_000, seed=7, progress=False)
print(f"Ground energy: {guided.eigenvalue:.12f} Ha on Aer")
print(f"Before enrichment: {guided.enrichment.measured_energy:.12f} Ha")
print(f"{guided.enrichment.added} added determinants, {len(guided.settings):,} settings, "
      f"{guided.pools.returned_shots:,} returned shots in total")

# %% [markdown]
# The two-site model has exact ground energy $1-\sqrt{5}$ Ha. Two distinct gate sequences cover the 1,280 guided allocations. Each produces one histogram on Aer. The energy in the optimized orbitals agrees with the exact value to the precision shown before enrichment. Section 4 uses the same Hamiltonian with different occupations measured in the site orbitals.
#
# To substitute your integrals, set the spin-mode indices, electron numbers and occupied reference modes in the same cell. The automatic workflow takes a real one- and two-body Hamiltonian and a paired reference. It prepares the measurement orbitals, divides the shot budget among the guided circuits, then corrects the measured-space state and tests coupled products of spin strings in a final Ritz solve. To use the input orbitals directly, pass `optimize_orbitals=False` to `QSCI`.
#
# ## Compare determinant selections on a six-site chain
#
# The next calculation supplies six circuits for a six-site Hubbard chain with two electrons of each spin, hopping $t=-1$ Ha and on-site repulsion $U=4$ Ha. It uses the nested eigensolver to isolate the effect of determinant selection. The measured rule starts from observed determinants and their verified spin partners. The spin-string rule also admits products of alpha and beta strings taken from different outcomes. Both energies below use the same 3,000 Aer shots.

# %%
## Setup: imports, with the design helpers of qsci_design.py next to this notebook
import numpy as np

from nwqlib import solve
from nwqlib.algorithms import QSCI
from nwqlib.algorithms.qsci import quartet_preparations
from qsci_design import reference_modes, rotated_problem, window_preparations  # next to this notebook

## Problem: Hubbard chain integrals in the site basis, and the shots per prepared state
SITES, T, U, SHOTS = 6, -1.0, 4.0, 500  # orbitals per spin, hopping, repulsion (Ha), shots per state
k = np.arange(SITES)  # mode k: alpha orbital k, mode SITES + k: beta orbital k, one qubit each
h = np.kron(np.eye(2), T * (np.eye(SITES, k=1) + np.eye(SITES, k=-1)))  # h[p, q] multiplies a+_p a_q
w = np.zeros((2 * SITES,) * 4)
w[k, k + SITES, k + SITES, k] = U  # w[p, q, r, s] multiplies a+_p a+_q a_r a_s, here U n(k, alpha) n(k, beta)

## Problem: measurement design, and the Hamiltonian rotated into the chain's Hückel orbitals
huckel = np.sqrt(2 / (SITES + 1)) * np.sin(np.pi * np.outer(k + 1, k + 1) / (SITES + 1))  # [site, orbital]
# The design holds the reference determinant, the rotation, the mixing windows A and B, their path and the
# phases. The docstring of qsci_design.py defines each key.
design = dict(n=SITES, ref=0b11 | 0b11 << SITES, spatial_rotation=huckel.tolist(), A=[0, 1, 2, 3, 4],
              B=[0, 1, 3, 4, 5], path=[0, 2, 1, 3, 5, 4], phase=[-np.pi / 2] * SITES)
problem = rotated_problem(0.0, h, w, design, orbital_basis="Hückel orbitals", hermitian_tol=1e-12)
reference = reference_modes(design)  # the two lowest orbitals of each spin

## NWQLib: two excitation groups from the Hamiltonian, and the QSCI Method with the window orderings
groups = quartet_preparations(problem, reference=reference, groups=2)
method = QSCI.from_preparations(groups + window_preparations(design), reference=reference, candidates="measured",
                                solver="nested", caps=(8, 16, 32, 64))

## NWQLib: sample on Aer and select with the measured rule
measured = solve(problem, method=method, shots=SHOTS, seed=7, progress=False)

## NWQLib: the same counts with the spin-string rule, without new shots
spin_strings = method.revise(candidates="spin_strings").analyze_counts(
    problem, acquisition=measured.acquisition)

## Display only: the energy of each rule
for rule, selection in (("Measured rule, including spin partners", measured), ("Spin-string rule", spin_strings)):
    print(f"{rule + ':':<40}E = {selection.eigenvalue:.4f} Ha on {selection.dimension} determinants")
print(f"Both from the same {measured.pools.returned_shots:,} shots. Each E is the lowest eigenvalue of the Hermitian H "
      "on its determinants, so lower is closer to the exact energy")

# %% jupyter={"source_hidden": true}
# Helpers for tables, the figure and the result card, the exact reference of the Appendix, and the shots and
# seconds that a run recorded. The exact reference builds Hamiltonian matrices from dense integrals by its own
# Jordan–Wigner action, without NWQLib.
## Setup: imports and plot style
from html import escape
from itertools import combinations

import matplotlib.pyplot as plt
from IPython.display import HTML, display

plt.rcParams.update({"figure.dpi": 110, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


## Display only: format values and show tables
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


## Check: the exact reference, Hamiltonian matrices from a Jordan–Wigner action written here, without NWQLib
def apply_string(modes, actions, state):
    """Apply a+/a operators (rightmost first) to a determinant whose bit k is the occupation of mode k.

    Returns (sign, new state), or None when the string annihilates the determinant. Each operator on mode p
    takes the sign (-1)**(number of occupied modes below p), the convention of an ascending product of
    creation operators.
    """
    sign = 1
    for mode, create in zip(reversed(modes), reversed(actions)):
        bit = 1 << mode
        if bool(state & bit) == create:
            return None
        if bin(state & (bit - 1)).count("1") % 2:
            sign = -sign
        state ^= bit
    return sign, state


def sector_matrix(h, w, labels):
    """The matrix of sum h[p,q] a+_p a_q + sum w[p,q,r,s] a+_p a+_q a_r a_s on the given determinants."""
    index = {label: row for row, label in enumerate(labels)}
    strings = [((int(p), int(q)), (True, False), h[p, q]) for p, q in zip(*np.nonzero(h))]
    strings += [((int(p), int(q), int(r), int(s)), (True, True, False, False), w[p, q, r, s])
                for p, q, r, s in zip(*np.nonzero(w))]
    matrix = np.zeros((len(labels), len(labels)))
    for modes, actions, coefficient in strings:
        for column, label in enumerate(labels):
            hit = apply_string(modes, actions, label)
            if hit is not None and hit[1] in index:
                matrix[index[hit[1]], column] += hit[0] * coefficient
    return matrix


def lowest(matrix):
    """Lowest eigenvalue of the Hermitian part of a real matrix."""
    return float(np.linalg.eigvalsh(0.5 * (matrix + matrix.T))[0])


def sector_labels(sites, electrons):
    """All determinants with ``electrons`` alpha and ``electrons`` beta electrons, as integers."""
    alphas = [sum(1 << p for p in occupied) for occupied in combinations(range(sites), electrons)]
    return sorted(a | b << sites for a in alphas for b in alphas)


## Setup: shots and seconds that a result's run recorded
def recorded_shots(result):
    """Shots that the result's run submitted, zero for an analysis of saved counts."""
    return sum(event.shots for event in result.data.trace.events)


def recorded_seconds(result):
    """Seconds of the computations that the result's run recorded: simulator calls, or the analysis of saved counts."""
    return sum(event.timing.seconds for event in result.data.trace.events)


## Display only: the result card with its text, figure and steps
def show_card(measured, spin_strings, exact, reference_energy, sector, cost):
    """Show the result card: both energies against the exact one, the cost, the figure and the steps."""
    pools, products = measured.pools, spin_strings.pools
    shots, reanalysis_shots = recorded_shots(measured), recorded_shots(spin_strings)
    sizes = (f"Both bases hold {measured.dimension}" if measured.dimension == spin_strings.dimension
             else f"The two bases hold {measured.dimension} and {spin_strings.dimension}")
    display(HTML(
        f"<p><strong>Result.</strong> From the same {shots:,} shots sampled on the local Aer simulator, the measured "
        f"rule, including spin partners, gives an energy {measured.eigenvalue - exact:.3g} Ha above the exact lowest "
        f"energy {exact:.4f} Ha. The spin-string rule gives {spin_strings.eigenvalue - exact:.3g} Ha above it. "
        f"{sizes} of the {sector} determinants of the sector, and the reference determinant alone lies "
        f"{reference_energy - exact:.3g} Ha above. The circuits ran with finite shots on Aer without noise, followed "
        f"by classical selection and diagonalization. The output is <code>result.eigenvalue</code>, in hartree.</p>"
        f"<p><strong>Cost.</strong> Quantum: {amount(cost, 'logical_width', 'logical_device')} qubits, "
        f"{len(measured.settings)} prepared states, {shots:,} shots, {amount(cost, 'two_qubit'):,} two-qubit gates "
        f"over all shots, of which {amount(cost, 'cx'):,} CX. Classical: a worst-case upper limit of "
        f"{measured.plan.reconstruction.workspace_bytes:,} bytes, set before the first shot, on the largest "
        f"allocation that the analysis checks at the largest allowed dimension. The analysis applied "
        f"{measured.string_applications:,} operator strings of H to determinants. The runs record "
        f"{recorded_seconds(measured):.2f} s of simulator calls and {recorded_seconds(spin_strings):.2f} s for the "
        f"second analysis, which used {reanalysis_shots} shots.</p>"))
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    for result, label, color, marker in ((measured, "Measured rule, including spin partners", "#0072B2", "o"),
                                         (spin_strings, "Spin-string rule", "#D55E00", "s")):
        ax.semilogy([step.dimension for step in result.curve], [step.energy - exact for step in result.curve],
                    marker=marker, color=color, label=label)
    ax.axhline(reference_energy - exact, linestyle="--", color="0.5", label="Reference determinant")
    ax.set_xscale("log", base=2)
    dimensions = sorted({step.dimension for result in (measured, spin_strings) for step in result.curve})
    ax.set(xlabel="Determinants in the basis", ylabel="E − E_exact [Ha]", xticks=dimensions,
           xticklabels=[str(d) for d in dimensions], ylim=(None, 2 * (reference_energy - exact)),
           title=f"Same {shots:,} Aer shots, two candidate rules (finite shots, no noise)")
    ax.legend(fontsize=8, loc="lower left")
    plt.show()
    problem = measured.plan.problem
    steps = (
        f"Checked that H, written in the Hückel orbitals, is Hermitian within {problem.hermitian_tol:g} Ha and keeps "
        f"the electrons of each spin, from its {len(problem.H.fermion_terms()):,} operator strings without building "
        f"a matrix.",
        f"Sampled the occupations of {len(measured.settings)} prepared states, two excitation groups built from the "
        f"reference's double excitations and the four window orderings AB, AA, BA and BB, "
        f"{measured.settings[0].shots} times each. Kept the {pools.sector_shots:,} outcomes with "
        f"{problem.n_alpha} electrons of each spin.",
        f"Admitted the {pools.measured_distinct} distinct measured determinants and {pools.spin_partners} spin "
        f"partners. Grew the basis from the reference by the two-state energy gain of each candidate to "
        f"{', '.join(str(step.cap) for step in measured.curve)} determinants, and diagonalized H at each size.",
        f"Analyzed the same counts, without a new shot, with every product of the {products.alpha_strings} measured "
        f"alpha strings and {products.beta_strings} beta strings, {products.eligible} candidates.",
    )
    display(HTML("<p><strong>What NWQLib did for you.</strong></p><ol>"
                 + "".join(f"<li>{escape(step)}</li>" for step in steps) + "</ol>"))

# %%
## Setup: import estimate
from nwqlib import estimate

## Check: exact lowest energy in the sector, from the site-basis matrix built here
labels = sector_labels(SITES, 2)
E_exact = lowest(sector_matrix(h, w, labels))  # hartree, site basis

## Check: the same matrix in the measured orbitals, and the energy of the reference determinant
u = np.kron(np.eye(2), np.array(design["spatial_rotation"]))  # the design's rotation for both spins
h_rotated = u.T @ h @ u
w_rotated = np.einsum("pqrs,pi,qj,rk,sl->ijkl", w, u, u, u, u, optimize=True)
rotated_matrix = sector_matrix(h_rotated, w_rotated, labels)  # the same H in the measured orbitals
E_reference = rotated_matrix[labels.index(design["ref"]), labels.index(design["ref"])]

## NWQLib: estimate the cost of the sampling Plan
card_cost = estimate(measured.plan)

## Display only: the result card
show_card(measured, spin_strings, E_exact, E_reference, len(labels), card_cost)

# %% [markdown]
# Section 4 returns to the two-site input from the first cell for custom preparations, imported counts, replay and hardware.
#
# ## 1. Will it run?
#
# **`plan` checks the Hamiltonian, the preparations and the memory of the Hamiltonian's action before any circuit is built, and a refusal names what to change.**
#
# - **Input.** The input is an `ActiveSpaceProblem`, which holds:
#     - an ordered fermionic operator, such as the rows that `nwqlib.operators.ingest_fermion` reads or the integrals that `qsci_design.rotated_problem` rotates
#     - its alpha and beta modes
#     - the electron number of each spin
#     - the name of the orbital basis and the energy unit
#
#   The operator must be Hermitian within `hermitian_tol` and keep the electrons of each spin.
# - **Preparations.** Preparations are Qiskit circuits without measurements, or `LogicalPreparation` gate lists such as the excitation groups and windows here. Both preparation formats use one qubit per mode. Qubit $k$ represents mode $k$, with $|1\rangle$ occupied and $|0\rangle$ empty. QSCI adds the measurement of every qubit.
# - **Output.** For these six-site nested calculations, `result.eigenvalue` is the lowest eigenvalue of $H$ in the selected determinants. The default enrichment instead varies the coefficient of the whole measured-space state together with the coefficients of the added determinants. In both cases `result.determinants` and `result.coefficients` give the expansion in the measurement orbitals and the energy is in the Problem's unit.
# - **Caps.** Each cap is one selection round. The round adds, up to the cap, the candidates of highest [two-state energy gain](../docs/algorithms/qsci_selection.md#selection) among those coupled by $H$ to the current basis, and then diagonalizes. The default schedule is 32, 64, 128, 256 and 512.
#
#   A candidate coupled only to determinants added in the same round waits for the next cap, so a schedule of several caps can reach more determinants than a single cap of the same size.
#
#   The schedule and the single cap reach equally many determinants when enough candidates couple to the reference to fill the cap, or when a single round already admits every candidate.
# - **Memory.** Memory is checked against `max_bytes`, by default the physical memory, before and after the shots.
#     - Before any shot, planning checks the memory of the action of $H$ and of the reference determinant's projection against `max_bytes`.
#     - Planning also records `plan.reconstruction.workspace_bytes`, a worst-case upper limit on the largest allocation that the analysis checks. This upper limit is computed for `max_dimension`, the largest dimension that the caps and the possible candidates allow. Planning refuses nothing on it, because the counts decide the dimension reached.
#     - After the shots, the analysis checks `max_bytes` again at the sizes it reaches. When that check fails, `run_counts` returns the counts of the [Run](../docs/glossary.md#run) for `analyze_counts` with smaller caps or a larger `max_bytes`, without new shots.
#
# **The minimum guided shot budget.** QSCI allocates at least one shot to each of four preparations per excitation group before it combines identical circuits. Three shots cannot cover the first group.

# %%
## NWQLib: try planning the four guided allocations with only three total shots
from nwqlib import plan

try:
    plan(problem, method=QSCI(reference=reference), shots=3, seed=7)
except ValueError as refusal:
    print(f"Insufficient total shots: {refusal}")

# %% [markdown]
# ## 2. What it costs
#
# **`estimate` gives the qubits, shots and gates before any shot, and the run records what each prepared state returned.** The first table lists the gates of each prepared state, read from the gate lists that the [Plan](../docs/glossary.md#plan) records, and the shots that each state returned.

# %%
## Display only: gates and shots of each prepared state
show_table([(preparation.label, ", ".join(f"{gate} {count}" for gate, count in sorted(preparation.logical_counts.items())),
             counts.shots, counts.sector_shots, counts.distinct)
            for preparation, counts in zip(method.preparations, measured.settings, strict=True)],
           headers=("Prepared state", "Gates before compilation", "Shots", "Shots in the sector", "Distinct outcomes"))

## NWQLib: estimate the cost of the sampling Plan
cost = estimate(measured.plan)

## Display only: the estimate beside what the runs recorded
show_table([
    ("Qubits", amount(cost, "logical_width", "logical_device"), "Estimate before the run. One per spin orbital"),
    ("Shots", amount(cost, "shots"), f"Estimate before the run. {SHOTS} per prepared state"),
    ("Two-qubit gates over all shots", amount(cost, "two_qubit"), "Estimate before the run, exact for these gate lists"),
    ("CX gates over all shots", amount(cost, "cx"), "Estimate before the run. The exchange and phase gates are not CX"),
    ("Upper limit on the largest allocation that the analysis checks",
     f"{measured.plan.reconstruction.workspace_bytes:,} bytes",
     f"Worst case before the run, at the largest allowed dimension, {measured.plan.reconstruction.max_dimension} "
     f"determinants of at most {measured.plan.reconstruction.eligible_bound} candidates. "
     "The analysis checks max_bytes at the sizes it reaches"),
    ("Operator strings of H applied to determinants", measured.string_applications,
     f"Counted by the analysis. At most {measured.plan.reconstruction.string_applications:,} before the run. "
     "Eigensolves and other arithmetic are not included"),
    ("Time recorded by the runs", (f"{recorded_seconds(measured):.2f} s", f"{recorded_seconds(spin_strings):.2f} s"),
     "Simulator calls of the sampling run, and the classical analysis of the same counts. "
     "Planning and the selection after the sampling are not included"),
], headers=("Cost", "Value", "Source"))

# %% [markdown]
# - **Gates** are counted before compilation. A device compiles the exchange gate XX+YY and the controlled phase into its own gates.
# - **The second analysis** is a classical computation on the saved counts. Its record lists one computation on this computer and no shots.
# - **Not estimated:** depth after compilation, physical qubits, run time on hardware and price.
#
# ## 3. How accurate?
#
# **Both energies are compared with exact diagonalization, and each row says which kind of number it is.** The selected basis is a subset of the sector, so in exact arithmetic its lowest eigenvalue lies at or above the exact energy.

# %%
## Check: lowest eigenvalue of the matrix built here, on each result's determinants
def projected_energy(result):
    """Lowest eigenvalue of the matrix built here, restricted to the result's determinants."""
    rows = [labels.index(label) for label in result.determinants]
    return lowest(rotated_matrix[np.ix_(rows, rows)])


projected = {"measured": projected_energy(measured), "spin strings": projected_energy(spin_strings)}

## Check: largest difference between each rule's energy and that projection
largest_projection_difference = max(abs(measured.eigenvalue - projected["measured"]),
                                    abs(spin_strings.eigenvalue - projected["spin strings"]))

## Display only: accuracy table with the kind of each number
show_table([
    ("Exact lowest energy [Ha]", E_exact,
     f"Reference: lowest eigenvalue of the {len(labels)} × {len(labels)} sector matrix built here (Appendix)"),
    ("Reference determinant − exact [Ha]", E_reference - E_exact, "Measured against reference"),
    ("Measured rule, including spin partners − exact [Ha]", measured.eigenvalue - E_exact,
     f"Measured against reference, {measured.dimension} determinants"),
    ("Spin-string rule − exact [Ha]", spin_strings.eigenvalue - E_exact,
     f"Measured against reference, {spin_strings.dimension} determinants"),
    ("Largest difference from a projection built here [Ha]", largest_projection_difference,
     "Measured: the lowest eigenvalue of the matrix built here on each result's determinants"),
    ("Residual of the projected eigenvector [Ha]", max(measured.curve[-1].residual_norm, spin_strings.curve[-1].residual_norm),
     "Measured: accuracy of the small eigensolve"),
    ("Error bound on the missing correlation", None,
     "Unavailable. A projected energy lies above the exact energy, and the shots give no confidence interval for it"),
], headers=("Quantity", "Value", "Kind of number"))

# %% [markdown]
# **The number of determinants trades accuracy for classical work.** Here each cap doubles the basis, and the memory of the projected matrix grows with the square of its size. The table reads both rules from this run.

# %%
## Display only: determinants and error of both rules at each cap
show_table([(m.cap, m.dimension, m.energy - E_exact, s.dimension, s.energy - E_exact)
            for m, s in zip(measured.curve, spin_strings.curve, strict=True)],
           headers=("Cap", "Measured rule: determinants", "Measured rule: E − E_exact [Ha]",
                    "Spin-string rule: determinants", "Spin-string rule: E − E_exact [Ha]"))

## Analysis: number of caps at which the spin-string rule gives the lower energy
closer = sum(s.energy < m.energy for m, s in zip(measured.curve, spin_strings.curve, strict=True))

## Display only: that number, and the candidates of each rule
print(f"In this run the spin-string rule gives the lower energy at {closer} of {len(measured.curve)} caps. "
      f"The measured rule admitted {measured.pools.eligible} candidates and the spin-string rule "
      f"{spin_strings.pools.eligible}, of the {len(labels)} determinants of the sector.")

# %% [markdown]
# The spin-string rule admits determinants that no shot returned, so how much it gains depends on the measured strings and is not a property of the rule. Both rules admit fewer candidates than the sector holds, so the counts decide which determinants can enter the basis.
#
# ## 4. Choose how to obtain the counts
#
# The following cells use the two-site `site_problem` and `site_reference` defined in the first cell. The default classical analysis is the same for guided circuits, supplied circuits and imported counts. The orbitals and the occupations sampled from each preparation determine which determinants enter the calculation.
#
# ### Inspect a guided Plan before measuring
#
# `plan` builds the same circuit schedule as the direct `solve` call. To execute an inspected Plan, call `solve(preview)`. The first cell already measured this example on Aer.

# %%
from nwqlib import estimate, plan

preview = plan(site_problem, method=QSCI(reference=site_reference), shots=400_000, seed=7)
preview_cost = estimate(preview)
print(preview)
print(f"Estimated circuit shots: {preview_cost.quantity('shots').fact.value.numerator:,}")

# %% [markdown]
# ### Supply preparation circuits
#
# Each circuit uses one qubit per mode in `site_problem`. QSCI adds the occupation measurement. The first circuit prepares both electrons on site 0. The second prepares an equal superposition with both electrons on site 0 or both on site 1. Here `shots=256` applies to **each** supplied circuit.

# %%
from qiskit import QuantumCircuit

hf = QuantumCircuit(4)
hf.x([0, 2])                     # |0101>

pair = QuantumCircuit(4)
pair.h(0)
pair.cx(0, 2)
pair.x([1, 3])
pair.cx(0, 1)
pair.cx(0, 3)                    # (|0101> + |1010>)/sqrt(2)

supplied = QSCI.from_preparations((hf, pair), reference=site_reference)
custom = solve(site_problem, method=supplied, shots=256, seed=7, progress=False)
print(f"Ground energy: {custom.eigenvalue:.12f} Ha")
print(f"Shots per circuit: {[setting.shots for setting in custom.settings]}, total: {custom.pools.returned_shots}")

# %% [markdown]
# ### Import an external histogram
#
# This illustrative histogram contains 100 occupations in the site orbitals. For data from several settings, pass one `CountStratum` and one histogram per setting, in the same order. `modes[k]` identifies the Hamiltonian mode recorded by classical bit $k$. Qiskit prints bit 0 on the right, so `"0101"` with this mapping occupies modes 0 and 2. The supplied Hamiltonian and histogram must use the same orbital basis.

# %%
from nwqlib.algorithms.qsci import CountStratum, occupation_counts

histogram = {"0101": 52, "1010": 48}
setting = CountStratum(setting="pair", modes=(0, 1, 2, 3), shots=100)
external_counts = occupation_counts([setting], [histogram], orbital_basis=site_problem.orbital_basis)
external = QSCI(reference=site_reference).analyze_counts(site_problem, acquisition=external_counts)

print(f"Measured-space energy: {external.enrichment.measured_energy:.12f} Ha")
print(f"Enriched energy: {external.eigenvalue:.12f} Ha, {external.enrichment.added} added determinants")
print(f"{external.pools.returned_shots} input shots, {sum(e.shots for e in external.data.trace.events)} new shots")

# %% [markdown]
# The supplied circuits and the histogram both give only the two doubly occupied sites in the measurement data. Each has energy 2 Ha, and a single hop couples the reference to two split-site determinants. The default Ritz solve on the corrected reference state and those two additions gives $1-\sqrt{3}$ Ha.
#
# ### Replay a live or saved Result
#
# The guided calculation rotates the site orbitals before measurement. Its bit strings label determinants in those new orbitals. Use the measured Hamiltonian from the Plan with the Result's counts. This also works after reopening a Result with `load_result`. The save/load example uses the two-circuit Result to keep the archive small. To save the guided measurement instead, use `guided.save(path)` and pass `load_result(path)` to the same `replay` function.

# %%
from pathlib import Path
from tempfile import TemporaryDirectory
from nwqlib import load_result

def replay(result):
    measured_problem = result.plan.reconstruction.measurement_problem
    return result.plan.method.analyze_counts(measured_problem, acquisition=result.acquisition)

guided_replay = replay(guided)
with TemporaryDirectory() as folder:
    saved = custom.save(Path(folder) / "custom-qsci")
    saved_replay = replay(load_result(saved))

for label, original, repeated in (("Guided", guided, guided_replay), ("Saved custom", custom, saved_replay)):
    print(f"{label}: {original.eigenvalue:.12f} Ha originally, {repeated.eigenvalue:.12f} Ha on replay, "
          f"{sum(e.shots for e in repeated.data.trace.events)} new shots")

# %% [markdown]
# ### Run the guided calculation on IBM hardware
#
# The function below submits IBM jobs when called. It needs the `ibm` extra, a saved IBM SDK account, a device name and an instance CRN. For the two-site problem, both exchange matchings are empty. In all 320 groups, the three identical preparations receive 312 + 312 + 313 shots per group and the orbital window receives 313. The resulting two circuits request 299,840 and 100,160 shots. IBM Runtime groups circuits by shot count, so these requests use two jobs. Check the device limits first. If a circuit requests too many shots, pass the device limit as `max_guided_shots` to the function below. For example, a limit of 100,000 gives five settings with 100,000, 100,000, 99,840, 100,000 and 160 shots.

# %%
def solve_on_ibm(problem, reference, *, device, instance, account_name, max_guided_shots=None):
    from nwqlib.backends import IBMRuntimeBackend
    from nwqlib.execution import ExecutionLimits

    backend = IBMRuntimeBackend(device=device, instance=instance, account_name=account_name)
    return solve(
        problem, method=QSCI(reference=reference, max_guided_shots=max_guided_shots),
        shots=400_000, seed=7, backend=backend,
        limits=ExecutionLimits(max_total_circuits=1_280, max_total_shots=400_000),
    )

# %% [markdown]
# With the device name, instance CRN and saved account name in the indicated environment variables, this call runs the two-site example and saves the returned Result:
#
# ```python
# import os
#
# hardware = solve_on_ibm(site_problem, site_reference,
#                         device=os.environ["IBM_DEVICE"], instance=os.environ["IBM_INSTANCE_CRN"],
#                         account_name=os.environ["IBM_ACCOUNT_NAME"])
# hardware.save("my-ibm-qsci-result")
# ```
#
# ## 5. Compare determinant selections on recorded IBM counts
#
# **What changes when the two rules analyze counts from a device?** The same QSCI [Method](../docs/glossary.md#method) runs on an IBM device, and the device's counts reach `analyze_counts` as the Aer counts above do.
#
# The cell below analyzes with both rules, without new shots, the counts that QSCI returned on the IBM device `ibm_boston`. They come from a larger problem than the rest of this notebook, an eight-site Hubbard chain, also with $t=-1$ Ha and $U=4$ Ha and two electrons of each spin, on 16 qubits in its own Hückel orbitals.
#
# Two excitation groups and one two-window preparation were measured 2000 times each. The cell reads these recorded counts with `ibm_hardware_data.py` and the `data` folder next to the notebook. Its names start with `device_`, so the six-site results used in the later sections stay as they are.

# %%
## Setup: import the device data helpers, next to this notebook
from ibm_hardware_data import SECTOR_GROUND_ENERGY_HA, boston_hubbard, read_boston_counts  # next to this notebook

## Problem: the eight-site Problem, the QSCI Method of the device run and its recorded counts
device_problem, device_rule = boston_hubbard()  # the eight-site Problem and the QSCI Method of the device run
device_counts, device_info = read_boston_counts(device_problem.orbital_basis)  # the returned counts, unchanged

## NWQLib: analyze the recorded counts with both rules, without new shots, and read the number of sites
device_measured = device_rule.analyze_counts(device_problem, acquisition=device_counts)
device_strings = device_rule.revise(candidates="spin_strings").analyze_counts(device_problem, acquisition=device_counts)
device_sites = len(device_problem.alpha_modes)

## Analysis: number of determinants in the sector of the eight-site chain
device_sector_size = len(sector_labels(device_sites, 2))

## Display only: what was recorded, both analyses side by side, and their difference
print(f"Recorded on {device_info['device']}, {device_info['date']}: {device_sites} sites, "
      f"{device_sites + len(device_problem.beta_modes)} qubits, {device_sector_size} determinants in "
      f"the sector, {len(device_counts.strata)} settings of {device_info['shots_per_setting']:,} shots, caps "
      f"{', '.join(str(step.cap) for step in device_measured.curve)}")
show_table([
    ("Shots with two electrons of each spin",
     *[f"{r.pools.sector_shots:,} of {r.pools.returned_shots:,}" for r in (device_measured, device_strings)]),
    ("Candidates, reference included", device_measured.pools.eligible, device_strings.pools.eligible),
    ("Selected determinants", *[f"{r.dimension}, of which {int(np.sum(r.returned_counts == 0))} returned by no shot"
                                for r in (device_measured, device_strings)]),
    ("E [Ha]", device_measured.eigenvalue, device_strings.eigenvalue),
    ("E − exact lowest energy [Ha]", device_measured.eigenvalue - SECTOR_GROUND_ENERGY_HA,
     device_strings.eigenvalue - SECTOR_GROUND_ENERGY_HA),
], headers=("8 sites, recorded counts", "Measured rule, including spin partners", "Spin-string rule"), digits=5)
print(f"Spin-string rule − measured rule: {device_strings.eigenvalue - device_measured.eigenvalue:+.4f} Ha, with "
      f"{recorded_shots(device_measured) + recorded_shots(device_strings)} additional shots. Exact lowest energy "
      f"{SECTOR_GROUND_ENERGY_HA:.4f} Ha, computed for this chain, not measured")

# %% [markdown]
# On these counts with these caps, the two energies differ because the counts admit different candidates to the two rules. The difference does not rank the rules in general.
#
# The [IBM hardware workflow notebook](ibm_hardware_run.ipynb) compares the same counts with a run of the same Plan on the simulator and goes through collecting a new sample with your own saved IBM account. [Runs on IBM hardware](../docs/ibm.md#runs-on-ibm-hardware) lists the IBM runs of every Method.
#
# If the analysis of a device run fails after the shots return, `run_counts` from `nwqlib.algorithms.qsci` reads the counts of the saved Run for `analyze_counts`, without new shots.
#
# ## Go deeper
#
# ### A. The measurement design
#
# **What do the excitation groups and the four window orderings prepare, and what do the phases change?** The cell evaluates the ideal outcome probabilities of the six prepared states from their state vectors, without shots, and runs no solve.
#
# **Groups of double excitations.** An excitation group starts from the reference $f$. For each of several double excitations $x$ on disjoint modes, it prepares $\cos\theta\,|f\rangle+\sin\theta\,|x\rangle$ on the four modes that $x$ changes, with the sign of $\theta$ opposite to that of $\langle x|H|f\rangle$.
#
# With $k>1$ disjoint excitations, each has probability $1/k$, giving one excitation per shot on average. A singleton group uses probability $1/2$ so both the reference and the excited determinant can be observed. `quartet_preparations` ranks the double excitations by their two-state energy gain and fills each group with excitations that the earlier groups have not used.
#
# **Windows.** A window applies the exchange gate XX+YY at angle $\pi/3$ to the neighboring orbitals of the window along `path`, first the even pairs and then the odd pairs, on each spin.
#
# On a pair of orbitals that holds exactly one electron in a definite occupation, the gate moves the electron with probability $\sin^2(\pi/6)=1/4$. The gate leaves an empty or doubly occupied pair unchanged. Later gates act on the superposition that earlier gates leave, so their outcome probabilities depend on its amplitudes.
#
# Between the first and the second window, each orbital in both windows of the design, $A\cap B$, gets the phase $e^{i\varphi}$ on its doubly occupied state, also in the orderings AA and BB.

# %%
## Setup: imports
from qiskit.quantum_info import Statevector

from nwqlib.algorithms.qsci.quartets import circuit_of


## NWQLib: ideal outcome probabilities of each prepared state from its state vector, and the ordering AB without phases
def ideal_probabilities(preparation):
    """Exact outcome probabilities of a gate list, index bit k = qubit k = mode k."""
    return Statevector.from_instruction(circuit_of(preparation.operations, 2 * SITES)).probabilities()


ideal = {preparation.label: ideal_probabilities(preparation) for preparation in method.preparations}
(no_phase,) = window_preparations(dict(design, phase=[0.0] * SITES), arms=("AB",))

## Display only: determinants of nonzero ideal probability against the distinct outcomes sampled
show_table([(label, int(np.count_nonzero(p > 1e-12)), counts.distinct)
            for (label, p), counts in zip(ideal.items(), measured.settings, strict=True)],
           headers=("Prepared state", "Determinants of nonzero ideal probability", f"Distinct outcomes in {SHOTS} shots"))

## Analysis: total variation distances between ideal distributions, for the ordering and for the phases
ordering_distance = 0.5 * np.abs(ideal["window_AB"] - ideal["window_BA"]).sum()
phase_distance = 0.5 * np.abs(ideal["window_AB"] - ideal_probabilities(no_phase)).sum()

## Display only: the two distances
show_table([
    ("AB against BA", ordering_distance),
    ("AB against AB without phases", phase_distance),
], headers=("Ideal outcome distributions", "Total variation distance"))

# %% [markdown]
# A total variation distance of zero would mean that the two orderings, or the phases, leave the outcome probabilities unchanged, and a distance of one that they share no outcome.
#
# The design is read as given. `qsci_design.py` reads the windows, the path and the phases, as well as excitation groups stored in a design file (`excitation_preparations`), and builds their gate lists with NWQLib using the supplied values unchanged.
#
# ### B. Two candidate rules on the same counts
#
# **Which determinants does each rule admit?** This section reads the two [Results](../docs/glossary.md#result) and runs no solve.
#
# The two rules admit these determinants:
#
# - **Measured rule,** `candidates="measured"`. It admits every measured determinant with the requested electron numbers and, when the default `spin_partners="if_verified"` accepts the exchange, its partner with the alpha and beta orbitals exchanged.
# - **Spin-string rule,** `candidates="spin_strings"`. It admits every product of an alpha string and a beta string that some outcome contained, including products that no shot returned. When it admits spin partners, as here, a string measured for one spin also counts for the other, so the two string sets are equal.
#
# NWQLib admits partners only in a restricted basis with equal electron numbers of the two spins, when the coefficients of $H$ are unchanged under the exchange or change by at most $10^{-9}$ Ha in a recognized energy unit. This example uses hartree.
#
# Both rules then grow the basis by the same two-state energy gain and diagonalize the same $H$.
#
# A Result reports the selection in three fields:
#
# - `result.membership` lists each determinant of a final basis once, under the first of these that applies:
#     1. measured
#     2. spin partner
#     3. admitted only by the spin-string rule
#     4. reference
# - `result.origins` keeps every reason.
# - `result.returned_counts` gives how often the counts contain each determinant.

# %%
## NWQLib: labels of the membership codes, and the spin-partner check of the measured rule
names = ("measured", "spin partner", "spin-string rule only", "reference")  # codes 0, 1, 2 and 3, in this order
check = measured.spin_partners

## Display only: the selection of both rules, and the spin-partner check
show_table([
    ("Shots, all and with two electrons of each spin", (measured.pools.returned_shots, measured.pools.sector_shots),
     (spin_strings.pools.returned_shots, spin_strings.pools.sector_shots)),
    ("Distinct measured determinants", measured.pools.measured_distinct, spin_strings.pools.measured_distinct),
    ("Spin partners of measured determinants", measured.pools.spin_partners, spin_strings.pools.spin_partners),
    ("Alpha strings, beta strings", "not used", (spin_strings.pools.alpha_strings, spin_strings.pools.beta_strings)),
    ("Candidates, reference included", measured.pools.eligible, spin_strings.pools.eligible),
    ("Final basis", measured.dimension, spin_strings.dimension),
    *[(f"Final basis: {name}", int(np.sum(measured.membership == code)), int(np.sum(spin_strings.membership == code)))
      for code, name in enumerate(names)],
    ("Final basis: determinants that no shot returned", int(np.sum(measured.returned_counts == 0)),
     int(np.sum(spin_strings.returned_counts == 0))),
    ("E − E_exact [Ha]", measured.eigenvalue - E_exact, spin_strings.eigenvalue - E_exact),
], headers=("Same counts", "Measured rule, including spin partners", "Spin-string rule"))
print(f"Spin partners {check.realized}: largest coefficient change under the exchange {format_value(check.skew)} Ha, "
      f"allowance {format_value(check.tolerance)} Ha.")

# %% [markdown]
# The spin partners and the products that only the spin-string rule admits have no shot of their own, so their measured frequency is zero. The second analysis is a separate Plan with its own content hash, and its Result records the counts it read.
#
# ### C. A saved result, reloaded and analyzed again
#
# **Can the counts be analyzed again later?** `result.save` stores the Plan, the counts and the selected basis, and `load_result` restores them without sampling. The cell saves the Result of the measured rule and reloads it. It then analyzes the reloaded counts again with the spin-string rule, in one classical analysis.

# %%
## Setup: imports
from pathlib import Path
from tempfile import TemporaryDirectory

from nwqlib import load_result

## NWQLib: save the Result of the measured rule, reload it, and analyze its counts with the spin-string rule
with TemporaryDirectory() as folder:
    restored = load_result(measured.save(Path(folder) / "hubbard-qsci"))
    again = method.revise(candidates="spin_strings").analyze_counts(
        restored.plan.reconstruction.measurement_problem, acquisition=restored.acquisition)

## Display only: the reloaded energies against the first analyses
show_table([
    ("Energy of the reloaded Result [Ha]", restored.eigenvalue,
     "Equal to the first analysis" if restored.eigenvalue == measured.eigenvalue else "Differs"),
    ("Spin-string energy from the reloaded counts [Ha]", again.eigenvalue,
     "Equal to the value in the result card" if again.eigenvalue == spin_strings.eigenvalue else "Differs"),
    ("Shots of that analysis", recorded_shots(again), "Recorded by its run"),
])

# %% [markdown]
# ## Appendix. The exact reference and the rotation
#
# The exact energy comes from the 225 × 225 matrix of $H$ on all determinants with two electrons of each spin, diagonalized with NumPy.
#
# The helper function `sector_matrix` builds this matrix from the site integrals by its own Jordan–Wigner action, $a^\dagger_p$ and $a_p$ with the sign $(-1)$ to the number of occupied modes below $p$. The exact reference uses no NWQLib code.
#
# The Hückel orbitals are $b^\dagger_i=\sum_p C_{pi}a^\dagger_p$, whose coefficients are the design's `spatial_rotation`:
#
# $$C_{pi}=\sqrt{2/7}\,\sin(\pi(p+1)(i+1)/7)$$
#
# They form an orthogonal rotation, which leaves the spectrum unchanged. The same matrix built from the rotated integrals therefore has the same lowest eigenvalue.
#
# The diagonal entry of that rotated matrix at the reference has the closed form
#
# $$2(\varepsilon_0+\varepsilon_1)+U\sum_p\bigl(C_{p0}^2+C_{p1}^2\bigr)^2$$
#
# with orbital energies $\varepsilon_i=2t\cos(\pi(i+1)/7)$.

# %%
## Check: closed form of the reference energy from the orbital energies and densities
epsilon = 2 * T * np.cos(np.pi * (np.arange(SITES) + 1) / (SITES + 1))
rotation = np.array(design["spatial_rotation"])
closed_form = 2 * (epsilon[0] + epsilon[1]) + U * np.sum((rotation[:, 0] ** 2 + rotation[:, 1] ** 2) ** 2)

## Check: lowest eigenvalue of the rotated matrix, and orthogonality of the rotation
rotated_lowest = lowest(rotated_matrix)
orthogonality_error = np.max(np.abs(rotation.T @ rotation - np.eye(SITES)))

## Display only: the exact reference against the rotated matrix and the closed form
show_table([
    ("Lowest energy, site integrals [Ha]", E_exact, "NumPy eigvalsh of the matrix built here"),
    ("Lowest energy, rotated integrals [Ha]", rotated_lowest, "The same, in the Hückel orbitals"),
    ("Reference energy, rotated matrix [Ha]", E_reference, "Diagonal entry at the reference"),
    ("Reference energy, closed form [Ha]", closed_form, "From the orbital energies and densities"),
    ("Largest |C^T C − I|", orthogonality_error, "Orthogonality of the rotation"),
], digits=12)

# %% [markdown]
# <details><summary>Why <code>hermitian_tol=1e-12</code></summary>
#
# The rounding of the rotated coefficients is bounded in four steps:
#
# 1. The rotated two-body coefficients are sums of products of four orbital coefficients $C_{pi}$ with $U=4$ Ha, and each coefficient and that of its adjoint string are computed by different sums.
# 2. In binary64, to first order in $u=2^{-53}$, the error of a contraction in four stages over 12 indices each is at most $48u$ times the sum of the absolute values of its products.
# 3. By the Cauchy–Schwarz inequality over the orthonormal columns of $C$, that sum is at most $U\max_{p,i}C_{pi}^2\le4\cdot2/7\approx1.15$ Ha, so a coefficient and its adjoint partner differ by at most about $2\cdot48u\cdot1.15\approx1.2\times10^{-14}$ Ha.
# 4. Up to four written strings add into one normal-ordered coefficient, which gives at most about $5\times10^{-14}$ Ha.
#
# The allowance $10^{-12}$ Ha lies above this bound and far below the energy differences of the chain.
#
# </details>

# %% [markdown]
# ## References
#
# Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.
#
# - Kanno, K., Kohda, M., Imai, R., Koh, S., Mitarai, K., Mizukami, W., & Nakagawa, Y. O. (2023). Quantum-Selected Configuration Interaction: classical diagonalization of Hamiltonians in subspaces selected by quantum computers. [arXiv:2302.11320v1](https://arxiv.org/abs/2302.11320v1)
