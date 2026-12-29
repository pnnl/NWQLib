# QSCI guide {#qsci}

[Compute an energy from occupations](qsci.md) · [API](../api/algorithms/qsci.md)

<a id="quantum-selected-configuration-interaction"></a>QSCI (quantum-selected configuration interaction) estimates the lowest energy of a fermionic Hamiltonian $H$ at fixed numbers of alpha and beta electrons. Start with the data you have.

| Input | Next step | New shots |
| --- | --- | --- |
| A real electronic Hamiltonian and a paired reference | [Plan guided measurements](#guided-ground-state) with `QSCI(reference=...)` | `shots` is the total across all settings, at least 4 |
| Circuits in the orbitals of your `ActiveSpaceProblem` | [Measure your preparations](#prepare-the-states-to-measure) with `QSCI.from_preparations(...)` | `shots` per entry, including repeated circuits |
| Counts from another experiment | [Map classical bits to modes](#analyze-counts-measured-elsewhere) and call `analyze_counts` | None |
| A QSCI Result | [Use its measurement Hamiltonian and counts](#reuse-a-measurement-with-different-caps) to change the selection or solver | None |
| A quantum QSCI Run with all measurements but no Result | [Export its counts](#recover-counts-after-an-analysis-limit) with `run_counts` | None |

[`pauli_qsci` for a Pauli Hamiltonian](qsci_pauli.md) accepts computational-basis counts and can include bitstrings of different Hamming weights.

QSCI uses occupation measurements to select a determinant basis for a classical energy calculation ([Kanno et al. (2023)](https://arxiv.org/abs/2302.11320v1), Sec. II.B). NWQLib selects a core by the two-state energy gain of adaptive configuration interaction (ACI) ([Schriber and Evangelista (2016)](https://arxiv.org/abs/1603.08063v1), Eqs. 4–5). By default it corrects the state over the measured determinant space and then tests additional products of alpha and beta occupation strings. The notebook [`examples/qsci_active_space_intro.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/qsci_active_space_intro.ipynb) applies QSCI to a six-site Hubbard chain on the Aer simulator and compares the measured and spin-string rules with exact diagonalization.

For an exactly Hermitian $H$, the energy is a variational upper bound on the lowest eigenvalue of $H$ in the requested electron sector, in exact arithmetic, for the determinants that were selected. The nested eigensolver reads the lower triangle of the projected matrix, in the order of the determinant labels. For a [Problem](../glossary.md#problem) accepted with a positive `hermitian_tol` ([Write the Problem](#write-the-problem)), the bound therefore holds for the Hermitian operator that this triangle defines. The [measured-space correction](qsci_selection.md#measured-space-correction) uses the Hermitian part of its restriction to the search space it builds.

The counts decide which determinants are selected, so the shots give no confidence interval for the ground energy. QSCI does not bound the correlation energy that the selected determinants miss.

## Choose how to go from counts to energy {#analysis-paths}

Use `solver` and `candidates` to compare four analyses of the same occupation counts. The measured set $M$ contains the reference and the measured determinants in the requested electron sector. When the spin-partner check passes and the option is enabled, the set also includes the determinants obtained by exchanging the two spins.

| Path and `QSCI` options | From counts to energy |
| --- | --- |
| ① Nested ACI · `solver="nested"` | Starting from the reference, select determinants and perform a Ritz solve at each cap. Return the last energy. Choose `candidates="measured"` to draw the core from measured determinants and their verified partners, or `"spin_strings"` to allow products of spin strings. |
| ② Measured-only Davidson · `solver="measured_space", candidates="measured"` | Select a core in the measured set $M$, which includes the reference and any verified spin partners. Correct the core state over $M$ with Davidson and return its energy. |
| ③ Davidson + spin-product frontier (default) · `solver="measured_space", candidates="spin_strings"` | Perform the correction in ②. For the final Ritz solve, rank coupled determinants outside $M$ whose alpha and beta strings both belong to the chosen half-sets. |
| ④ Davidson + unrestricted frontier · `solver="measured_space", candidates="unrestricted_frontier"` | Perform the same correction. Rank every determinant outside $M$ in the requested electron sector with nonzero coupling to the core state, then perform the same final Ritz solve. |

[The QSCI selection guide](qsci_selection.md) explains which coefficients can vary in each [trial space](qsci_selection.md#measured-space-correction). The [two-site example](#measure-a-state-and-select-determinants) compares three energies from the same counts.

## Ground energy from a Hamiltonian {#guided-ground-state}

With `method=QSCI(reference=...)`, `solve` builds the states to measure and distributes `shots` across all settings. To inspect the terms, gates and shot allocation before measurement, use `plan(problem, method=QSCI(reference=...), shots=...)`. After measurement, the solver uses the observed occupations to select determinants for the ground-energy calculation. The input may contain a scalar, one-body terms $a_p^\dagger a_q$ and two-body terms $a_p^\dagger a_q^\dagger a_r a_s$, with the creation operators written first. The alpha and beta reference occupations must identify the same spatial orbitals. The default orbital optimization requires restricted spin orbitals. The [complete Aer example](https://github.com/pnnl/NWQLib/blob/main/examples/qsci_ground_state.py) includes a five-spatial-orbital Hamiltonian with a pair excitation and spectator-dependent hopping. Substitute your own `ActiveSpaceProblem` and its occupied native mode indices in the same call. For energy units other than hartree, pass `hartree_in_unit` to `QSCI`, for example `hartree_in_unit=27.211386245981` for electronvolts.

```python
from nwqlib import ActiveSpaceProblem, solve
from nwqlib.algorithms import QSCI
from nwqlib.operators import ingest_fermion

# Two spatial orbitals of energies -1 and +1 Ha, with a pair hopping between them.
terms = [(e, ((p, 1), (p, 0))) for p, e in enumerate((-1, 1, -1, 1))]
terms += [(-0.25, ((1, 1), (3, 1), (2, 0), (0, 0))),
          (-0.25, ((0, 1), (2, 1), (3, 0), (1, 0)))]
problem = ActiveSpaceProblem(H=ingest_fermion(terms, num_modes=4), alpha_modes=(0, 1),
                             beta_modes=(2, 3), n_alpha=1, n_beta=1, spin_orbitals="restricted",
                             orbital_basis="two model orbitals", unit="Ha")
result = solve(problem, method=QSCI(reference=(0, 2)), shots=64, seed=7)
print(result.eigenvalue, result.plan.problem.unit.symbol)
print(result.pools.returned_shots, result.pools.sector_shots)
```

Planning first relaxes the restricted determinant by rotating occupied into virtual orbitals. It diagonalizes the common spatial Fock matrix separately within the occupied and virtual subspaces. The resulting orbital energies supply the denominators of the first-order double-excitation amplitudes for both spins. Their spin-summed virtual density determines the final virtual orbitals. This last step requires a positive occupied–virtual Fock gap when both subspaces are nonempty. In `plan = result.plan`, `plan.problem` and `plan.method` describe the original inputs. The columns of `plan.reconstruction.spatial_rotation` express the measured spatial orbitals in the input basis. `plan.reconstruction.measurement_problem` gives the Hamiltonian in those orbitals, and `plan.reconstruction.guided_preparations` lists the generated preparations in allocation order. Pass this measured-basis Problem when reanalyzing `result.acquisition`.

For a sparse lattice Hamiltonian, rotating the site orbitals can turn an on-site interaction into many nonzero two-body terms, increasing the number of ladder strings in the classical analysis. Use `QSCI(reference=..., optimize_orbitals=False)` to measure in the supplied orbitals and preserve that sparsity.

For occupied spin orbitals $i,j$ and virtual spin orbitals $a,b$, the double-substitution amplitude is the antisymmetrized coupling divided by $\epsilon_i+\epsilon_j-\epsilon_a-\epsilon_b$. If $|\Psi^{(1)}_{\rm D}\rangle$ is the resulting linear combination of double excitations, the virtual density has entries $\sum_\sigma\langle a_{p\sigma}\Psi^{(1)}_{\rm D}\mid a_{q\sigma}\Psi^{(1)}_{\rm D}\rangle$. Diagonalizing this spatial matrix orders the virtual orbitals by decreasing population.

The Plan ranks double excitations of the reference by their [two-state energy gain](qsci_selection.md#selection) and groups excitations that act on disjoint modes. Four circuits per group prepare the following states.

| Circuit | Gates following the double excitations |
| --- | --- |
| Double excitations alone | None |
| Orbital window | One sweep of $XX+YY$ exchanges with angle $\pi/3$ within one of two orbital windows, alternating windows between groups |
| First matching | A maximum-weight set of disjoint occupied–virtual exchanges for each spin |
| Second matching | A second maximum-weight set using the edges left after removing the first matching |

Each window keeps two thirds of the occupied orbitals and two thirds of the virtual orbitals, rounding each count up. Starting with every orbital, the first window drops the orbital whose removal loses the least total squared coupling from the reference to the transitions still covered. The second window includes the orbitals omitted by the first and uses the transitions the first window missed. Both windows follow one orbital order. Orbitals exclusive to the first window precede their common orbitals, followed by the orbitals exclusive to the second. Swaps within each of these three segments reduce a weighted sum of squared distances along the common order. Each weight comes from the reference transitions connecting that hole and particle.

For a single substitution $i\to a$, the edge weight is $\sum_D q_D |\langle D_i^a|H|D\rangle|^2$. The sum runs over double excitations $D$ in the group for which $i$ is occupied and $a$ is empty in both the reference and $D$. The population $q_D$ is the squared amplitude of $D$ in the lower eigenstate of the two-determinant Hamiltonian on the reference and $D$. Within one matching, let $S$ be the sum of the selected edge weights over both spins. The exchange on an edge of weight $w>0$ uses angle $2\arcsin\sqrt{w/(S+w)}$, so its transfer probability on a singly occupied pair is $w/(S+w)$. Each matching acts on a separate copy of the double-excitation state.

For the guided measurement, `shots` is the budget across all four circuits in every group. The Plan uses up to 320 groups and at least one shot per circuit. At 400,000 shots each group receives 312, 313, 312 and 313 shots in table order.

By default, QSCI adds the allocations of identical gate sequences and requests one histogram per distinct sequence. The gates, qubits and angles must agree in order. For example, when both matchings are empty, each group assigns 312 + 312 + 313 shots to the double excitations alone and 313 to the orbital window. Identical sequences in different groups combine too. For each setting in `plan.reconstruction.settings`, `setting.guided_shots` lists the index of each contributing preparation in `guided_preparations` and its allocated shots. The individual allocations have no separate counts.

For independent shots from the same distribution, pooling before or after measurement gives the same count distribution. The simulator draws a seed for each setting, so regrouping can change a particular sample. Device conditions can also change between submissions. To keep a separate histogram for every original allocation, set `combine_guided=False`. `QSCI.from_preparations` always measures each entry separately.

`max_guided_shots` limits each combined request and must accommodate the largest **individual** allocation. For example, suppose 42 shots are divided into allocations of one or two shots each. If one gate sequence accounts for 31 shots and a second sequence for 11, `max_guided_shots=10` splits the first total into 10, 10, 10 and 1 and the second into 10 and 1. The six requests still total 42 shots. An allocation that crosses a request boundary appears in both settings. A limit of 1 would be refused because some original allocations have two shots.

The measured determinants in the requested electron sector, their spin partners when the Hamiltonian passes the [exchange check](qsci_selection.md#candidate-rules-and-spin-partners), and the reference enter the [measured-space correction](qsci_selection.md#measured-space-correction). The last entry in `caps` limits the core to 512 determinants by default. The corrected state can have support on every determinant in the measured space.

By default, QSCI uses the Hamiltonian to select up to 512 additional determinants from the spin strings allowed by the [candidate rule](qsci_selection.md#candidate-rules-and-spin-partners). A [final Ritz solve](qsci_selection.md#frontier-enrichment) combines them with the corrected state. Its energy is `result.eigenvalue`, and the energy before this step is `result.enrichment.measured_energy`. Pass `candidates="measured"` to stop after the measured-space correction.

## Measure a state and select determinants {#measure-a-state-and-select-determinants}

The example below takes the two-site Hubbard model with hopping $t=1$ and on-site repulsion $U=2$, in hartree, with one electron of each spin. Modes 0 and 1 are the alpha spin orbitals of sites 0 and 1, and modes 2 and 3 the beta ones. If you already have counts, run only this first block and then [import your counts](#analyze-counts-measured-elsewhere).

```python
from nwqlib import ActiveSpaceProblem, solve
from nwqlib.algorithms import QSCI
from nwqlib.operators import ingest_fermion

t, U = 1.0, 2.0
rows = []
for a, b in ((0, 1), (2, 3)):  # hopping of each spin between sites 0 and 1
    rows += [(-t, ((a, 1), (b, 0))), (-t, ((b, 1), (a, 0)))]
for alpha, beta in ((0, 2), (1, 3)):  # U n_alpha n_beta on each site
    rows.append((U, ((alpha, 1), (alpha, 0), (beta, 1), (beta, 0))))
problem = ActiveSpaceProblem(
    H=ingest_fermion(rows, num_modes=4), alpha_modes=(0, 1), beta_modes=(2, 3),
    n_alpha=1, n_beta=1, spin_orbitals="restricted",
    orbital_basis="two-site Hubbard model, site orbitals", unit="Hartree")
```

The circuit prepares an equal superposition of the two determinants with both electrons on one site. QSCI measures it 100 times on the local Aer simulator and selects from the measured determinants.

```python
from qiskit import QuantumCircuit

pair = QuantumCircuit(4)  # (|both on site 0> + |both on site 1>)/sqrt(2)
pair.h(0)
pair.cx(0, 2)
pair.x([1, 3])
pair.cx(0, 1)
pair.cx(0, 3)

method = QSCI.from_preparations((pair,), reference=(0, 2), candidates="measured", solver="nested", caps=(1, 2, 4))
result = solve(problem, method=method, shots=100, seed=7)
print(result.eigenvalue, result.determinants, result.stop_reason)
```

```text
2.0 [5] frontier_exhausted
```

A `rows` entry `(c, ((p, 1), (q, 0)))` is $c\,a_p^\dagger a_q$, with action 1 for creation and 0 for annihilation and the rightmost operator acting first. `reference` lists the occupied modes of the reference determinant, here both electrons on site 0. Each entry in `caps` limits the number of determinants for one selection round. The basis can be smaller when the remaining determinants have zero coupling.

Both measured determinants have energy $U=2$, but they differ by two hops and the Hamiltonian moves one electron at a time, so neither couples to the other. The selection therefore stops at the reference with energy 2, and `stop_reason` says that no further candidate coupled to the selected basis.

QSCI labels a determinant by an integer whose bit $i$ is alpha orbital $i$ of `alpha_modes` and whose bit $m+i$ is beta orbital $i$ of `beta_modes`, with $m$ alpha orbitals. Label 5 is alpha and beta on site 0, and label 10 is both on site 1.

The same counts can be analyzed with the spin-string rule, which combines every measured alpha half with every measured beta half. `result.acquisition` returns the counts, and `analyze_counts` analyzes them on this computer without a new measurement:

```python
spin_strings = QSCI(reference=(0, 2), candidates="spin_strings", solver="nested", caps=(1, 2, 4))
product = spin_strings.analyze_counts(problem, acquisition=result.acquisition)
print(product.eigenvalue, product.determinants)
print(product.origins.tolist(), product.returned_counts.tolist())
```

```text
-1.2360679774997898 [5, 6, 9, 10]
[17, 8, 8, 1] [48, 0, 0, 52]
```

The two measured alpha halves and the two measured beta halves form all four determinants of this sector, including the two with one electron on each site, which no shot showed. The energy is the exact ground energy of the dimer, $(U-\sqrt{U^2+16t^2})/2=1-\sqrt5$.

The default `QSCI(reference=(0, 2))` combines the measured halves too, but its final solve uses a smaller trial space:

```python
default_result = QSCI(reference=(0, 2)).analyze_counts(problem, acquisition=result.acquisition)
print(default_result.eigenvalue, default_result.determinants, default_result.enrichment.trial_dimension)
```

```text
-0.7320508075688772 [5, 6, 9, 10] 3
```

It first corrects the state over the measured determinants 5 and 10. They do not couple, so the corrected state stays at the reference, label 5, with energy 2. It then adds the products 6 and 9 and solves with one coefficient for the corrected state and one for each added determinant. The trial space is therefore spanned by labels 5, 6 and 9, and its lowest energy is $(U-\sqrt{U^2+8t^2})/2=1-\sqrt3$. Label 10 stays among the returned determinants with coefficient 0, because this solve gives it no weight of its own ([Enrich the corrected state with spin strings](qsci_selection.md#frontier-enrichment)).

`returned_counts` gives how often each determinant was measured, and `origins` adds one flag for each reason it was a candidate:

| Flag | Reason |
| --- | --- |
| 1 | Measured with the requested electron numbers |
| 2 | The spin partner of a measured determinant |
| 4 | An outcome corrected by configuration recovery |
| 8 | A product of measured halves with no other reason |
| 16 | The reference |
| 32 | An external determinant selected by the unrestricted frontier |

Flags 2 and 4 mark only determinants that were not measured themselves. Label 5 was measured and is the reference, $1+16=17$, and labels 6 and 9 are products of halves. `membership` gives one reason per determinant as an index into `("measured", "spin_partner", "spin_string_rule", "reference", "hamiltonian_frontier")`. Index 4 marks a determinant added outside $M$ by path ④.

The comparison holds the counts fixed, so it shows what each rule does with the same data. It says nothing about which rule a given preparation favors.

## Analyze counts measured elsewhere {#analyze-counts-measured-elsewhere}

Use `occupation_counts` with one `CountStratum` per measurement [setting](../glossary.md#setting). The example needs only the `problem` and imports from the first block of the [two-site model](#measure-a-state-and-select-determinants). Replace that Hamiltonian and the two count values together with the mode map, reference and orbital basis for your experiment.

```python
from nwqlib.algorithms.qsci import CountStratum, occupation_counts

stratum = CountStratum(setting="run_17", modes=(0, 1, 2, 3), shots=100,
                       provenance=(("backend", "my-device"), ("date", "2026-11-30")))
imported = occupation_counts([stratum], [{"0101": 52, "1010": 48}],
                             orbital_basis="two-site Hubbard model, site orbitals")
print(imported)
analysis = QSCI(reference=(0, 2), candidates="spin_strings", solver="nested", caps=(1, 2, 4))
print(analysis.analyze_counts(problem, acquisition=imported).eigenvalue)
```

```text
OccupationCounts(1 settings, 2 outcomes, 100 shots, orbital_basis='two-site Hubbard model, site orbitals')
-1.2360679774997898
```

`modes[k]` is the mode of $H$ whose occupation classical bit $k$ reports. A key is a bit string as Qiskit prints counts, with classical bit 0 as the rightmost character, so `"0101"` has bits 0 and 2 set, which with this map are modes 0 and 2. This order is the reverse of the [occupation strings](../conventions.md#occupation-strings) that `ingest_occupation` reads. An integer key is also accepted, its bit $k$ being classical bit $k$.

When `shots` is given, the counts of the setting must add up to it. Outcomes with a zero count are left out. Outcomes with other electron numbers are kept, because the spin-string rule can use one valid half of such an outcome.

`provenance` holds text pairs that record where the counts came from, such as a job ID and a circuit position, and the analysis does not read them. `orbital_basis` must equal that of the Problem, because the same occupations in another orbital basis are other determinants.

`analyze_counts` runs one classical computation in a [Run](../glossary.md#run) of its own, with no circuit and no shots. Each call of `occupation_counts` gives the counts a new name, so the same numbers imported twice give two different [Plans](../glossary.md#plan). Passing one `OccupationCounts` object to several [Methods](../glossary.md#method) compares them on identical data.

## Build the Problem from a molecule {#build-the-problem-from-a-molecule}

`build_gcim_chemistry_problem` from `nwqlib.algorithms.gcim` runs one closed-shell RHF calculation with PySCF, which needs the `chemistry` extra (`pip install "nwqlib[chemistry]"`). Its result gives the QSCI Problem and the matching reference:

```python
from nwqlib import plan
from nwqlib.algorithms.gcim import build_gcim_chemistry_problem

data = build_gcim_chemistry_problem("H 0 0 0; H 0 0 0.74", basis="sto-3g", reference_methods=())
h2_problem = data.active_space_problem()
h2_method = data.qsci_method()
h2_plan = plan(h2_problem, method=h2_method, shots=400, seed=7)
print(h2_method.reference, h2_problem.n_alpha, h2_problem.n_beta, h2_problem.unit.symbol)
print(h2_plan)
```

```text
(0, 1) 1 1 Hartree
Plan(method=QSCI, problem=ActiveSpaceProblem, output=Eigenvalue, execution=quantum, requested_shots=400, visits=2, shots_per_point=varies, experiments=2)
Shots per point: the visits request from 100 to 300 shots
QSCI from 2 measured preparations after combining 400 guided shot allocations. At most 4 candidate determinants, with dense projected dimension at most 4.
Planning checked the Hamiltonian action and the reference projection. Further workspace depends on the occupations in the counts. The analysis checks max_bytes at the sizes it reaches. See plan.reconstruction.workspace_bytes for the worst-case ceiling on a checked allocation.
```

`active_space_problem()` writes $H$ from the stored spatial integrals, in hartree, with mode $2p$ for the alpha and mode $2p+1$ for the beta spin orbital of spatial orbital $p$. It normal-orders the terms, replaces each pair of adjoint coefficients by their midpoint, rounded once, and removes only exact zeros, so its `hermitian_tol` is 0. Its `assumptions` state the largest difference between adjoint coefficients before this step and the total change of the coefficients. `qsci_method()` sets `reference` to the occupied modes of the RHF determinant, here (0, 1), and passes its keyword arguments to `QSCI`. With `active_space=(n_electrons, n_orbitals)` the builder freezes the lowest doubly occupied orbitals and adds their energy to the constant of $H$.

`h2_problem.orbital_basis` names the formula, basis, active space and an identifier computed from the exact bits of the geometry, the atomic-orbital order and the molecular-orbital coefficients, which together fix the orbitals. Another geometry therefore gets another name, and `analyze_counts` refuses counts measured at another geometry. A new build of the same geometry can also get another name, because the eigensolver can return another rotation of degenerate orbitals, and another version of PySCF, NumPy or LAPACK, another solver or another computer can change the last bits of the coefficients. To reanalyze counts, pass the measurement Problem saved with them, `plan.reconstruction.measurement_problem` of the saved Result or Run, instead of a Problem built again. This holds after moving to another computer or updating software, and for counts measured in orbitals that QSCI optimized, whose name in that Problem comes from the bits of the applied rotation.

The same data gives `data.eigenproblem()` and `data.reference_state()` for [ADAPT, Lanczos and QFD](gcim_guide.md#chemistry-inputs-and-reference-energies). The two Problems differ in their operators and their targets. `eigenproblem()` holds the Jordan–Wigner Pauli Hamiltonian, from which coefficient cutoffs can remove small terms that $H$ keeps, and its lowest eigenvalue is taken over all electron numbers. QSCI targets the lowest energy of $H$ with `n_alpha` alpha and `n_beta` beta electrons. For one operator the sector minimum lies at or above the minimum over all electron numbers, but the two operators can differ, so these two values need not be ordered. For an exactly Hermitian $H$ in exact arithmetic, a QSCI energy is an upper bound on the sector minimum of $H$ and equals it only when the trial space of the final solve contains a ground state of the sector. With the default enrichment that space can be smaller than the span of the returned determinants, as the [two-site example](#measure-a-state-and-select-determinants) shows.

## Write the Problem {#write-the-problem}

`ActiveSpaceProblem` holds $H$ as an ordered fermionic operator from `ingest_fermion`, the modes of each spin and the electron numbers. A determinant with occupied modes $p_1<p_2<\dots<p_N$ of $H$ is

```math
a_{p_1}^\dagger a_{p_2}^\dagger\cdots a_{p_N}^\dagger|\mathrm{vac}\rangle
```

so the signs of the coefficients follow the mode order of $H$.

The Problem normal-orders every string, refuses one that changes the number of alpha or beta electrons, and compares each coefficient with the conjugate of the coefficient of its adjoint string. `hermitian_tol`, default 0, is the largest difference it accepts, in the Problem's unit. Integrals that were rounded when printed, or rotated in floating point, need a small positive value that matches how they were made.

`spin_orbitals="restricted"` states that alpha orbital $i$ and beta orbital $i$ are the same spatial orbital, and `"unrestricted"` that each spin has its own orbitals.

The coefficients of $H$ and all returned energies are in the Problem's unit. In that unit QSCI applies three absolute tolerances, $10^{-9}$ hartree for a coefficient change under spin exchange, $10^{-4}$ hartree for the measured-space residual norm and $2\times10^{-9}$ hartree for the largest entry of a projected matrix minus its adjoint. Orbital relaxation divides the determinant energy change by the value of one hartree before applying its two gradient tolerances, $10^{-7}$ and $10^{-8}$ hartree per radian. The two optimization passes each allow up to 100 iterations and keep the lowest of their finite endpoints and the initial determinant.

A Problem whose unit is `"Hartree"`, `"Ha"`, `"Eh"` or `"E_h"` supplies the conversion factor 1. For another unit, pass the value of one hartree in that unit as `QSCI(hartree_in_unit=...)`, such as `27.211386245981` for electronvolts. Without either, the nested selection works unchanged, spin partners need coefficients that are exactly invariant under the exchange of spins, and `solver="measured_space"` is refused.

The module `nwqlib.algorithms.qsci.integrals` reads integrals into the rows that `ingest_fermion` takes:

| Function | What it does |
| --- | --- |
| `xacc_rows(text, num_modes=...)` | Rows of an XACC operator text, `(real,imag)` followed by mode operators with `p^` for creation, in written order |
| `integral_arrays(rows, num_modes=...)` | Dense `(c0, h, w)` of rows that hold only a scalar, $a_p^\dagger a_q$ and $a_p^\dagger a_q^\dagger a_r a_s$ strings |
| `rotate_integrals(h, w, u)` | Coefficients in the orbitals $b_i^\dagger=\sum_p U_{pi}a_p^\dagger$, that is $U^\dagger hU$ and the two creation factors conjugated, with the largest entry of $\lvert U^\dagger U-I\rvert$. To apply one spatial rotation $U$ to both spins, pass `block_diag(U, U)` when all alpha modes precede all beta modes, and `np.kron(U, np.eye(2))` when they alternate, alpha mode $2p$ and beta mode $2p+1$ as in `active_space_problem()` |
| `integral_rows(c0, h, w)` | Rows of dense arrays: the scalar, then the nonzero one-body and two-body entries |
| `read_uhf_fcidump(path)` and `uhf_rows(integrals)` | An unrestricted FCIDUMP with interleaved spin orbitals, read into alpha modes $0,\dots,n-1$ and beta modes $n,\dots,2n-1$. Orbital-energy records `e i 0 0 0` are skipped, because they are not terms of the Hamiltonian |

Rotate $H$ into the basis in which the counts were measured, given as a fixed matrix. Rotating it after the counts were taken in another basis poses another problem. The dense arrays take $(2n)^4$ entries for $n$ spatial orbitals and are compared with `max_bytes` before they are formed. The Hamiltonian that QSCI applies to determinants never forms them.

## Prepare the states to measure {#prepare-the-states-to-measure}

Use `QSCI.from_preparations(preparations, reference=...)` to measure states in the orbitals of your supplied Hamiltonian. With this Method, `shots` in `plan` or `solve` is the number per setting. Each preparation acts on one qubit per mode of $H$, with $|1\rangle$ for occupied, and has no measurement, which QSCI adds. A preparation can be a Qiskit circuit or another input that `StateData` accepts, whose qubit $k$ holds mode $k$ of $H$. It can also be a `LogicalPreparation` that lists its gates on determinant bits, numbered by spin as in the [determinant labels](#measure-a-state-and-select-determinants), with bit $i$ for alpha orbital $i$ of `alpha_modes` and bit $m+i$ for beta orbital $i$ of `beta_modes`, where $m$ is the number of alpha orbitals. QSCI places each bit on the qubit of its mode. A state listed twice is measured twice as two settings. The resource estimate reports the gates of a `LogicalPreparation` exactly, before compilation, and it reports as unavailable the operations of a circuit that it cannot count.

The two numberings agree only when `alpha_modes` lists the first $m$ modes in order and `beta_modes` the rest. The H₂ Problem of [Build the Problem from a molecule](#build-the-problem-from-a-molecule) alternates them, alpha mode $2p$ and beta mode $2p+1$ for spatial orbital $p$, so both electrons in spatial orbital 1 are qubits 2 and 3 of a circuit and bits 1 and 3 of a `LogicalPreparation`:

| Spin orbital of H₂ | Mode of $H$ and qubit of a circuit | Bit of a `LogicalPreparation` |
| --- | --- | --- |
| alpha, spatial orbital 0 | 0 | 0 |
| beta, spatial orbital 0 | 1 | 2 |
| alpha, spatial orbital 1 | 2 | 1 |
| beta, spatial orbital 1 | 3 | 3 |

```python
from qiskit import QuantumCircuit
from nwqlib import solve
from nwqlib.algorithms import QSCI
from nwqlib.algorithms.qsci import LogicalPreparation

# h2_problem and h2_method come from Build the Problem from a molecule.
circuit_pair = QuantumCircuit(4)
circuit_pair.x([2, 3])  # alpha mode 2 and beta mode 3
logical_pair = LogicalPreparation(label="orbital_1_pair", operations=(("x", (1,), None), ("x", (3,), None)))
pair_results = [solve(h2_problem, method=QSCI.from_preparations((preparation,), reference=h2_method.reference),
                      shots=8, seed=7) for preparation in (circuit_pair, logical_pair)]
for pair_result in pair_results:
    print(pair_result.pools.sector_shots, pair_result.eigenvalue)
```

```text
8 -1.1372838344885012
8 -1.1372838344885012
```

All 8 shots of both preparations have one alpha and one beta electron. With the bits 2 and 3, a `LogicalPreparation` would prepare two beta electrons instead, none of its shots would lie in that sector, and the energy would be that of the reference alone, −1.116759 Ha. Check `result.pools.sector_shots` when the energy of supplied preparations is not lower than that of the reference.

### Groups of double excitations {#double-excitation-groups}

`quartet_preparations` builds preparations from the double excitations of the reference that couple to it, $H_{xf}\ne0$, for a real Hamiltonian. It ranks them by the energy gain defined under [Selection](qsci_selection.md#selection) and fills each group with excitations on disjoint modes whose target no earlier group used.

On the four modes of an excitation it prepares $\cos\theta\,|f\rangle+\sin\theta\,|x\rangle$ with one RY and three CX gates after the X gates of the reference, $\theta=-\operatorname{sign}(H_{xf})\arcsin\sqrt p$. A group of $k>1$ excitations uses $p=1/k$, which maximizes the probability $kp(1-p)^{k-1}$ of exactly one excitation, and a single excitation uses $p=1/2$. In a group, each excitation's amplitude has the sign of $-H_{xf}$ relative to the reference with the other excitations absent. Their gates act on disjoint qubits, so a component with several excitations has the product of their amplitudes, without the fermionic sign of the combined excitation. With `recycle=True`, the default, targets are used again once all have been used.

In its bonding and antibonding orbitals, the Hubbard dimer has one such excitation, from both electrons in the bonding orbital to both in the antibonding one. This example writes the dimer's integrals, rotates them with a fixed orbital matrix and measures one group:

```python
import numpy as np
from nwqlib import estimate, plan
from nwqlib.algorithms.qsci import quartet_preparations
from nwqlib.algorithms.qsci.integrals import integral_rows, rotate_integrals

h = np.zeros((4, 4))
h[0, 1] = h[1, 0] = h[2, 3] = h[3, 2] = -t
w = np.zeros((4, 4, 4, 4))
w[0, 2, 2, 0] = w[1, 3, 3, 1] = U  # U a+_alpha a+_beta a_beta a_alpha on each site
orbitals = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)  # [site, orbital]
rotation = np.zeros((4, 4))
rotation[:2, :2] = rotation[2:, 2:] = orbitals
rotated_h, rotated_w, unitarity = rotate_integrals(h, w, rotation)
orbital_problem = ActiveSpaceProblem(
    H=ingest_fermion(integral_rows(0.0, rotated_h, rotated_w), num_modes=4),
    alpha_modes=(0, 1), beta_modes=(2, 3), n_alpha=1, n_beta=1,
    spin_orbitals="restricted", unit="Hartree", hermitian_tol=1e-12,
    orbital_basis="two-site Hubbard model, bonding and antibonding orbitals")

groups = quartet_preparations(orbital_problem, reference=(0, 2), groups=1)
group_method = QSCI.from_preparations(groups, reference=(0, 2), candidates="measured", solver="nested", caps=(1, 2))
selected = plan(orbital_problem, method=group_method, shots=100, seed=7)
print(selected.reconstruction.settings[0].logical_counts)
print(estimate(selected).quantity("cx").fact.value.numerator)
group_result = solve(selected)
print(group_result.eigenvalue, group_result.determinants)
```

```text
(('cx', 3), ('ry', 1), ('x', 2))
300
-1.2360679774997894 [5, 10]
```

The circuit uses three CX gates per preparation. The estimate of 300 counts all three gates on each of the 100 shots. The ground state of the dimer combines only the two determinants with both electrons in one orbital, because the open-shell determinants have the opposite parity under exchange of the sites. Two determinants therefore give the exact energy $1-\sqrt5$ here. `hermitian_tol=1e-12` allows for the rounding of the rotated coefficients, whose magnitudes are at most 2, so that their binary64 rounding lies far below it.

### Two-window orbital mixing {#two-window-orbital-mixing}

`nwqlib.algorithms.qsci.quartets.window_operations(design, arm)` returns the gate list of a preparation from two windows of spatial orbitals, A and B, applied in the order of `arm`, such as `"AB"`, `"AA"`, `"BA"` or `"BB"`.

Each window applies two layers of XX+YY exchanges at angle $\pi/3$ to adjacent orbitals of the window along `path`, even pairs and then odd pairs, on both spins. On a pair of orbitals of one spin that holds one electron, an exchange moves the electron to the other orbital with probability 1/4. It leaves an empty or doubly occupied pair unchanged, so each spin keeps its electron number. On a superposition, the amplitudes that reach the same configuration interfere, so the outcome probabilities of a layer do not follow from this per-gate value.

After the first window, each orbital $i$ that belongs to both A and B of the design gets the controlled phase $\mathrm{diag}(1,1,1,e^{i\phi_i})$ between its alpha and beta modes. The phase is applied also on the arms `"AA"` and `"BB"`, and it changes the interference in the second window.

The design is read as given, and no window, path or phase is optimized. This is the design of the [IBM run](#a-run-on-ibm-hardware), on eight spatial orbitals:

```python
from math import pi
from nwqlib.algorithms.qsci import LogicalPreparation
from nwqlib.algorithms.qsci.quartets import window_operations

design = dict(n=8, ref=0b11 | (0b11 << 8), A=[0, 1, 2, 3, 4], B=[1, 2, 5, 6, 7],
              path=[0, 2, 1, 3, 5, 4, 6, 7], phase=[-pi / 2] * 8)
window = LogicalPreparation(label="window_AB", operations=tuple(window_operations(design, "AB")))
print(window.logical_counts)
```

```text
{'x': 4, 'xx_plus_yy': 16, 'cp': 2}
```

`ref` is the reference label, here two alpha and two beta electrons in orbitals 0 and 1, and `phase` holds one angle per spatial orbital, used only for orbitals in both windows. A `LogicalPreparation` with these operations can be supplied alongside a group to `QSCI.from_preparations`.

The file [`examples/qsci_design.py`](https://github.com/pnnl/NWQLib/blob/main/examples/qsci_design.py) of the NWQLib repository reads a design kept in a file, with the rotation that defines the measured orbitals and optionally excitation groups. Copy that file next to your script or notebook and import it as `qsci_design`. It needs NWQLib, and building the circuits needs the `aer` extra. It provides these functions:

- `load_design(path)` reads a design stored as a JSON object with the keys of the example's `design` dictionary, the key `spatial_rotation` and optionally `groups`. `spatial_rotation` is the matrix $U$ with $b_i^\dagger=\sum_pU_{pi}a_p^\dagger$, which gives the measured orbitals in terms of the orbitals of your integrals. The file's docstring lists every key.
- `rotated_problem(c0, h, w, design, orbital_basis=...)` takes spin-orbital integrals with the alpha modes first, such as those of `integral_arrays`, rotates them into the design's orbitals and returns the `ActiveSpaceProblem`. It refuses a matrix $U$ that is not orthogonal.
- `reference_modes(design)` gives the occupied mode indices for `reference=...`.
- `window_preparations(design)` and `excitation_preparations(design)` give the preparations of the four window orders and of the stored groups for `QSCI.from_preparations`.

## Reuse a measurement with different caps

Start with a completed QSCI Result, such as `result` from the [two-site measurement](#measure-a-state-and-select-determinants). To isolate the effect of the cap schedule, change only `caps` on the Method that produced `result`. This keeps the candidate rule, solver, unit conversion and memory limit. Guided preparation can rotate the orbitals, so the same bits can describe different determinants in the original `result.plan.problem`. Use `measurement_problem`, which holds the Hamiltonian in the measured orbitals.

```python
original = result.plan.method
measured = result.plan.reconstruction.measurement_problem
counts = result.acquisition
larger = original.revise(caps=(32, 64, 128, 256, 512, 1024))
revised = larger.analyze_counts(measured, acquisition=counts)
print(result.eigenvalue, revised.eigenvalue)
```

For that two-site input, both energies are 2 hartree. The two measured determinants still have zero coupling, so increasing the cap cannot add the second one. The counts and the original Result stay unchanged.

To test [enrichment](qsci_selection.md#frontier-enrichment) separately, keep the new caps and switch to the default solver and candidate rule. They extend the corrected measured-space state $|\psi_M\rangle$ at energy $E_M$ with external determinants. This solver needs the value of one hartree in the [Problem's energy unit](#write-the-problem).

```python
enrichment_method = larger.revise(solver="measured_space", candidates="spin_strings")
enriched = enrichment_method.analyze_counts(measured, acquisition=counts)
print(enriched.enrichment.measured_energy, enriched.eigenvalue)
print(enriched.enrichment.added, enriched.enrichment.residual)
```

For the two-site model, the measured-space energy is still 2 hartree. The two added determinants lower the energy to $1-\sqrt{3}$ hartree. The last cap allows up to 1024 determinants in the core and up to 1024 external determinants in the final Ritz solve. Read the actual sizes from `enriched.measured_space.core_dimension` and `enriched.enrichment.added`. Each dense matrix requires [memory](#cost-accuracy-and-limits) proportional to the square of its dimension.

For fewer [selection steps](qsci_selection.md#selection) with the same limits, use `caps=(128, 1024)`. The first step selects only determinants coupled to the reference. The second step ranks the remaining coupled determinants by their two-state energy gain relative to the updated core state. With `caps=(1024,)`, only the first step runs, so the core can fall short of 1024 even when more determinants are available in the measured space. Changing the schedule can change both the corrected state and the ranking of external determinants, so the final energy need not decrease.

## Read the result {#read-the-result}

| Field | Meaning |
| --- | --- |
| `eigenvalue` | Energy of the returned vector in the Problem's unit, including frontier enrichment when requested |
| `dimension` | Number of determinants of the final basis |
| `curve` | One `QSCIStep` per cap: requested cap, dimension reached, energy, residual norm of the projected problem and the largest difference between the projected matrix and its adjoint |
| `pools` | Returned shots, shots with the requested electron numbers, distinct outcomes, spin partners added, number of candidates and, for spin strings, the numbers of alpha and beta halves |
| `settings` | Counted shots, shots with the requested electron numbers and distinct outcomes of each setting |
| `spin_partners` | The requested and applied partner choice, the reason, the largest change of a normal-ordered coefficient under the exchange and the tolerance used |
| `recovery` | Seed, processed outcomes, number of corrected outcomes and the name and revision of the recovery routine, for `halves="recovered"` |
| `recovered_outcomes` | The corrected outcomes with their shares of the counts, for `halves="recovered"` |
| `stop_reason` | Reason nested selection or measured-space correction stopped, or `"frontier_enriched"` when the final trial included a new determinant |
| `determinants` | Labels of the basis in increasing order |
| `coefficients` | The normalized coefficients, in the order of `determinants` |
| `membership` | For each determinant, the first reason it was a candidate |
| `origins` | For each determinant, the flags of every reason it was a candidate |
| `returned_counts` | For each determinant, how often it was measured |
| `string_applications` | Strings of $H$ that the analysis applied to determinants ([Cost, accuracy and limits](#cost-accuracy-and-limits)) |
| `measured_space` | The correction on the measured set, otherwise `None` |
| `enrichment` | For paths ③ and ④, the measured energy and stop reason, number of added determinants, and final residual on their union with the measured set. Otherwise `None` |
| `core_determinants` | The determinants of the nested core of `solver="measured_space"`, otherwise `None` |
| `core_coefficients` | The coefficients of the nested core of `solver="measured_space"`, otherwise `None` |
| `acquisition` | The analyzed counts as `OccupationCounts`, with each setting's bit map and record of origin |

For both the final vector and its nested core, determinant labels give occupations of the orbitals in `result.plan.reconstruction.measurement_problem`. The coefficients multiply determinants built from the creation operators in that Hamiltonian's mode order, as defined under [Write the Problem](#write-the-problem), and carry the global phase of the eigensolver. If QSCI rotated the orbitals, `result.plan.reconstruction.spatial_rotation` relates them to the input orbitals in `result.plan.problem`. `determinant_words` gives the labels as rows of 64-bit words for bases wider than 64 modes. The nested eigensolver reads one triangle of each projected matrix, and `hermiticity_error` reports its largest entrywise difference from its adjoint.

## Cost, accuracy and limits {#cost-accuracy-and-limits}

### Memory checks and forecast

Nested selection and frontier enrichment apply the ladder strings of the Hamiltonian directly to determinants. QSCI checks spin-string membership from the two half-sets. Planning the classical analysis requires no sector matrix. Constructing Hamiltonian-guided preparations also computes the reference couplings and, when optimizing orbitals, rotates the integral tensors.

Before any shot, planning checks the two allocations that every analysis makes against `max_bytes`, which defaults to the physical memory of the computer. These allocations are the action of $H$ on determinants and the projection of the reference determinant. Planning refuses the Plan if either exceeds `max_bytes`. The counts decide how many candidates and determinants the analysis reaches, so the Plan records in `plan.reconstruction` a forecast of the largest sizes the counts allow:

| Field | Forecast |
| --- | --- |
| `eligible_bound` | Upper bound $E$ on the candidates, the reference included, from the number of distinct outcomes that the shots or the supplied counts can contain and from the size of the sector |
| `max_dimension` | Upper bound on the dense projected dimension. With enrichment it covers both the measured core and the trial of at most one plus the last cap |
| `workspace_bytes` | Upper bound on the largest workspace checked by the classical analysis. Before measurement it uses the maximum connectivity allowed by $H$ and the electron numbers. With supplied counts the measured set is known. Process RSS also includes the inputs, libraries and other allocations |
| `string_applications` | Upper bound on the strings of $H$ that the analysis applies to determinants |

The analysis checks the Hamiltonian, projection, ACI selection and measured-space solver workspaces against `max_bytes` at the sizes it reaches. Pooling counts and recovering occupations also use memory outside this forecast. If a workspace exceeds the limit after measurement, [`run_counts`](#save-reopen-and-reanalyze) returns the measured counts.

For a one- and two-body Hamiltonian in integral form, a core determinant can reach at most $d$ other determinants in the spin sector, where $d$ counts the allowed single and double substitutions. A core of size $c$ can therefore nominate at most $cd$ distinct determinants in the enrichment search. Several Hamiltonian terms can contribute to the same target. [Slater–Condon rules, Eqs. 3–4](https://arxiv.org/pdf/1311.6244v1#page=1)

With supplied counts, the measured set includes the distinct outcomes of the requested sector, the reference and any verified spin partners. Let $N$ be the electron number and $E_1,E_2$ the numbers of unordered pairs in this set differing by one and two substitutions. A directed single substitution receives at most one one-body term and $N-1$ occupied-spectator terms. A double receives at most one canonical two-body term. The strings construction therefore stores at most $2(NE_1+E_2)$ off-diagonal contributions before summing terms for the same matrix element.

Residue assembly sums the spectator terms before storing a single substitution, so it stores at most $2(E_1+E_2)$ directed entries. Its workspace also includes the sorted residue arrays, the integral tables and a block of determinant pairs.

To bound the contributions, delete one or two occupied bits from each determinant. Among the resulting bitstrings, count pairs with equal values, once for each unordered pair of occurrences. One deletion gives $A=E_1$. Two deletions give $B=(N-1)E_1+E_2$, because a singly substituted pair has $N-1$ shared occupied orbitals that can supply the second deletion. The strings construction can store up to $2(A+B)$ contributions. Subtracting the $(N-1)A$ repeated matches gives at most $2[A+B-(N-1)A]$ distinct directed entries for residue assembly. Counting uses $|M|[N+\binom{N}{2}]$ bitstrings for a measured set $M$. Planning counts residues on labels of up to 64 bits when the estimated sorting work fits one pass over the Hamiltonian strings and the temporary arrays fit within both one connection tile and the workspace for measured-space vectors. An explicit `max_bytes` also limits these temporary arrays. Outside these conditions the Plan uses the sector connectivity bound. The memory forecast covers the workspaces checked during reduction. [Tubman et al., residue arrays, Algorithm 5](https://arxiv.org/pdf/1807.00821#page=8)

The measured two-site example allows for all four determinants of the sector, and its analysis reached one:

```python
forecast = result.plan.reconstruction
print(forecast.max_dimension, forecast.string_applications)
print(result.dimension, result.string_applications)
```

```text
4 60
1 12
```

### String applications

One string application is one written string of $H$, such as $a_p^\dagger a_q$, applied to one determinant in a projection, in a pass that finds the candidates coupled to the selected determinants or in measured-space assembly with `assembly="strings"`.

Let $B$ be the upper bound on the set from which the nested core is drawn. For `solver="measured_space"` this is the bound on the measured set, including the reference and possible spin partners. For `solver="nested"` it is `eligible_bound` for the selected candidate rule. With $K$ written strings, $u_0=1$ and $u_i=\min(\mathrm{cap}_i,B)$, the bound for the core is

```math
K\,[1+\sum_{\mathrm{cap}_i>1}(u_{i-1}+u_i)]
```

Building the measured-space operator adds at most $BK$ string applications with `assembly="strings"`. With `assembly="residue"` the contribution to this count is zero. Residue sorting and matrix-element evaluation still take CPU time. For enrichment, the residual search applies $H$ to the reached core of size $|C|$. Two passes over $|T|$ added determinants form the projected problem and the final residual. A Hamiltonian with nonzero coefficient skew needs one more pass over $T$ for the adjoint orientation. The counted additional work is therefore $K(|C|+2|T|)$ for exactly Hermitian integrals, or $K(|C|+3|T|)$ for nonzero skew, using the number of strings in the action for the executed count. `workspace_bytes` includes the search over coupled determinants and the contracted trial. The product bound counts possible occupations, while the measured correction stores connections among the explicit measured determinants.

For the measured two-site example, $K=6$ and $B=4$, so the bound is $6\times10=60$. Determinant 10 does not couple to the reference, so the analysis applied the six strings to the reference only, once to project it and once to search for coupled candidates.

Diagonal evaluations, candidate construction, dense eigensolves, sparse matrix products and other CPU time are not counted. For counts analyzed with `analyze_counts`, the resource estimate reports the bound as `classical_work`, an upper bound with these exclusions in its conditions. It reports `workspace_bytes` as host memory, labeled `estimate` because a declared size is not an observed allocation.

For a Plan that measures preparations, the resource estimate counts the settings and shots, and the gates of each `LogicalPreparation` once for every shot, before compilation and routing. Each gate occupies the first layer after the previous gates on its qubits. The maximum layer gives the depth of one preparation. Workload depth also includes the measurement layer and repetitions across settings. Classical analysis runs after the measurements, and `plan.reconstruction` holds its forecast.

A Hamiltonian whose terms cancel to zero is accepted. It has no string to apply, so its forecast and count are zero, and its energy is 0 at the reference determinant. For a Hamiltonian of a scalar alone, the analysis also applies no string and counts zero, but the scalar, written as the empty string, is one of the $K$ written strings, so the forecast is positive.

### Limits

- For exactly Hermitian $H$, each solver's Ritz value bounds the electron-sector ground energy from above in exact arithmetic. The distance to that ground energy depends on the selected trial space and has no reported upper bound.
- The shots select determinants and give no statistical interval for the energy. Pooled counts of several settings are a mixture of the outcome distributions of different preparations, weighted by their shots.
- A determinant label pairs alpha orbital $i$ with beta orbital $i$, so planning refuses a Problem with different numbers of alpha and beta modes. The electron numbers of the two spins can differ.
- An excitation group needs a real Hamiltonian, and its preparation of each excitation is exact before compilation.
- `hermitian_tol` controls how much coefficient skew the Problem accepts. If the input has nonzero skew, the nested and measured-space solvers use the matrix conventions in [Selection](qsci_selection.md#selection). Their reported energies need not bound the spectrum of the input operator.
- Analysis takes no options after the measurement, so `result.analyze(...)` refuses every name. Another selection rule or set of caps is another Method, analyzed with `analyze_counts` on the same counts.

## Save, reopen and reanalyze {#save-reopen-and-reanalyze}

`result.save(path)` stores the counts with the Result, and its basis, coefficients and per-determinant arrays once as NPY files beside the JSON record. `load_result(path)` reopens them without selecting or diagonalizing again. A Run of measured preparations saves its counts with its observations, and `load_run` continues it as for any Method ([Continue an interrupted run](../run_archives.md)). `result.acquisition` of a reopened Result gives the same counts, ready for `analyze_counts` with another rule.

The Run records the selected determinants and their coefficients and then calls the Method's `analyze` once. A subclass of `QSCI` can therefore publish a Result class of its own, such as one that keeps only the eigenvalue or a `QSCIResult` with added fields. Name that class in `result_type`, and let the subclass's `analyze` build and return an instance of it, for example from the fields of the `QSCIResult` that `super().analyze(...)` returns ([Optional hooks](../algorithm_protocol.md#optional-hooks)). To reopen the Run or load the saved Result, pass the subclass, as in `nwqlib.load_run(path, method=MyQSCI)` and `nwqlib.load_result(path, method=MyQSCI)`. A Result derived from `QSCIResult` also prints and gives its determinants and coefficients.

### Recover counts after an analysis limit

A quantum QSCI Run can collect all the counts and then raise `ResourceLimitError` in `submit` or `run.wait()` because the measured space needs more memory than allowed. If you have that Run folder, **start at the second block**. Repeating `prepare` and `submit` would spend shots again.

The first block creates a local example folder by repeating the [two-site measurement](#measure-a-state-and-select-determinants) on Aer for 100 new shots.

```python
import nwqlib

prepared = nwqlib.prepare(result.plan, directory="qsci-run")
with prepared.run:
    nwqlib.submit(prepared)
```

The second block exports one count table per setting and the Hamiltonian in the measurement orbitals. Supply your Run folder in place of `"qsci-run"` and [pass the matching backend](../run_archives.md#reopen-the-saved-run) for a provider Run. If the Run is still open, use it directly inside its existing context.

```python
import nwqlib
from nwqlib.algorithms.qsci import run_counts

with nwqlib.load_run("qsci-run") as run:
    counts = run_counts(run)
    measured = run.plan.reconstruction.measurement_problem
    original = run.plan.method
print(counts)
print([name for name, value in counts.strata[0].provenance])
```

```text
OccupationCounts(1 settings, 2 outcomes, 100 shots, orbital_basis='two-site Hubbard model, site orbitals')
['run', 'attempt', 'job', 'chunk', 'prepared', 'target', 'requested_shots']
```

For each setting the counts include the Run, the attempt, the job, the position of the counts among the job's results (`chunk`), the [preparation record](../glossary.md#preparation-record) of the circuit, the target and the requested shots. The settings are listed in the order of the Plan, whichever order their counts were collected in. To change the analysis budget, use `original.revise(max_bytes=budget_in_bytes).analyze_counts(measured, acquisition=counts)` with your new byte limit. The analysis runs locally without another measurement. Keep the folder available while using the restored inputs.

If a table is missing, `run_counts` lists the completed attempts for that setting. If several measurements match an unassigned setting, `run_counts` asks you to choose even if you collected only one. Select the completed measurement with `run.collect(run.completed_observation(attempt), primary=True)` and export the counts again. Once a measurement is assigned, the Run keeps that choice. [Choosing a measurement](../run_archives.md#settings-submitted-directly) and exporting the counts submit no jobs.

The identity of the exported counts includes the Run ID and the attempt and chunk for each setting, in Plan order. Exporting the same tables after reopening gives the same identity as `result.acquisition`. For the same Method and seed those counts produce the same Plan. A different choice for an unassigned setting identifies a different data set. To analyze existing counts with a new Method, construct `QSCI(reference=..., ...)` with your selection and solver options. No preparation circuits are required.

## A run on IBM hardware {#a-run-on-ibm-hardware}

The template below measures the [supplied two-site preparation](#measure-a-state-and-select-determinants) on an IBM device with a saved IBM SDK account. It is not run here and needs your own account. Save the account once with the SDK and pass its name as `account_name`. For example, save it with `QiskitRuntimeService.save_account(token=..., instance=..., name="my-account")`. `ExecutionLimits` caps the circuits and shots of the Run:

```python
import nwqlib
from nwqlib.backends import IBMRuntimeBackend
from nwqlib.execution import ExecutionLimits

backend = IBMRuntimeBackend(device="YOUR-IBM-DEVICE",
                            instance="crn:v1:bluemix:public:quantum-computing:REGION:a/ACCOUNT-ID:INSTANCE-ID::",
                            account_name="my-account")
hardware_plan = nwqlib.plan(problem, method=method, shots=2000, seed=7)
prepared = nwqlib.prepare(hardware_plan, backend=backend, directory="qsci-ibm-run",
                          limits=ExecutionLimits(max_total_circuits=1, max_total_shots=2000))
with prepared.run as run:
    nwqlib.submit(prepared)
    hardware_result = run.wait(timeout=3600)
    hardware_result.save("qsci-ibm-result")
```

If the job has not finished when the timeout expires, `run.wait` raises `TimeoutError`. `nwqlib.load_run("qsci-ibm-run", backend=backend)` reopens the Run later to collect the same job without submitting it again. The counts of `hardware_result.acquisition` then go to `analyze_counts` with the other rule at no further cost. If the analysis fails after the job has returned, `run_counts` of the reopened Run gives the measured counts ([Save, reopen and reanalyze](#save-reopen-and-reanalyze)). [IBM Runtime](../ibm.md) describes the options, retrieval and what NWQLib's error budget excludes.

### Recorded run on ibm_boston

QSCI ran on `ibm_boston` on 2026-12-01 through this backend with NWQLib 1.0.5, in job mode with the client-side Sampler and no dynamical decoupling, twirling or error mitigation.

The Problem was an open chain of eight Hubbard sites with $t=1$ and $U=4$ hartree in the convention of the [two-site Hubbard example](#measure-a-state-and-select-determinants), with two electrons of each spin. In that convention, $t=1$ means a coefficient of $-1$ hartree on each hop $a_i^\dagger a_j$, which the QSCI notebook writes as hopping $t=-1$ hartree. The Problem used the orbitals of the one-electron chain, applied once to the site integrals with `rotate_integrals`:

```math
\phi_k(j)=\sqrt{2/9}\,\sin(\pi(k+1)(j+1)/9)
```

The Problem has 16 qubits and 784 determinants in the sector.

Three settings, one job of 2000 shots each, measured two excitation groups from `quartet_preparations` and the `"AB"` arm of the design under [Two-window orbital mixing](#two-window-orbital-mixing), with caps 8, 16 and 32 and the reference of orbitals 0 and 1 of each spin. The preparation names in the recorded counts identify those three settings in the same order. The Run and its Results, reopened in a new process, gave the same counts, jobs and energies.

The table compares the device's counts with two sets of counts of the noise-free states of the same three settings, computed classically, all analyzed with the measured rule:

| Counts | Shots with the requested electron numbers | Distinct determinants in the counts | Candidates | Energy at 32 determinants (Ha) |
| --- | --- | --- | --- | --- |
| Expected counts of the noise-free states, rounded down, with the remaining shots of each setting given to its most probable outcome | 6000 of 6000 | 101 | 101 | $-5.27590685329576$ |
| One sample of the noise-free states on the Aer simulator | 6000 of 6000 | 114 | 132 | $-5.291422429607581$ |
| `ibm_boston` | 4896 of 6000 | 113 | 141 | $-5.300313431619677$ |

The energy of the reference determinant is $-4.600726033397322$ Ha and the lowest energy of the sector $-5.634426758449097$ Ha, both computed classically from the same Hamiltonian. With the caps below the number of candidates, each energy depends on which determinants the counts contain. The two noise-free rows already accept different determinants as candidates, so finite sampling alone changes the candidates and the energy. Neither the device's energy nor its differences from the other rows identify an effect of the device's noise.

The device's counts do show an imperfection of the device. Of its 6000 shots, 1104, with 348 distinct outcomes, have other electron numbers than those requested. In exact arithmetic each preparation gives a state with two electrons of each spin, so such an outcome comes from an error of the device, such as a gate or readout error. The Aer sample returned none.

The 141 candidates of the measured rule are the 113 measured determinants and 28 spin partners. The spin-string rule on the device's counts, with 19 alpha and 19 beta halves and so 361 candidates, gave $-5.322749342515924$ Ha at 32 determinants. This analysis read the saved counts and submitted nothing. Both energies agree within $4.5\times10^{-15}$ Ha with an independent diagonalization of $H$ projected onto the 32 selected determinants. Both rules read identical counts, so the difference between their energies comes from the choice of candidates for these counts and says nothing about which rule does better on other counts.

This single run shows that the hardware workflow ran on this device. It is not a benchmark of QSCI or of the device. [Runs on IBM hardware](../ibm.md#runs-on-ibm-hardware) lists the runs on IBM devices and what each checked.

## Sources and code map {#sources-and-code-map}

| Step | Source | Code |
| --- | --- | --- |
| Projected energy of measured determinants and its variational bound | [Kanno et al. (2023)](https://arxiv.org/abs/2302.11320v1), Sec. II.B, Eqs. 2–4 and 6 | `algorithms/qsci/kernels.py` module docstring, `projected_matrix`, `lowest` |
| Two-state energy gain and nested selection | [Schriber and Evangelista (2016)](https://arxiv.org/abs/1603.08063v1), Eqs. 4–5 | `algorithms/qsci/kernels.py` `two_state_gain`, `nested_aci` |
| Determinant labels, ladder signs and the native phase of the coefficients | NWQLib | `algorithms/qsci/kernels.py` module docstring, `native_phase`, `FermionAction` |
| Spin-string products, spin partners and the unit conversion of their tolerances | Products of spin strings in [Robledo-Moreno et al. (2024)](https://arxiv.org/html/2405.05068v3#Sx3.E11), Eq. (11). NWQLib defines the half-set choices and exchange test | `algorithms/qsci/selection.py` module docstring, `reduce_counts` |
| Configuration recovery of wrong halves | [Robledo-Moreno et al. (2024)](https://arxiv.org/abs/2405.05068v3), Eq. (18), for the weights. NWQLib for the filling of one spin, the breakpoint for emptying and the draw without replacement, which uses Theorem 1 of [Kool et al. (2019)](https://arxiv.org/abs/1903.06059v2) | `algorithms/qsci/recovery.py` module docstring, `recover` |
| Measured-space off-diagonal matrix | [Residue arrays, Algorithm 5](https://arxiv.org/pdf/1807.00821#page=8) and Slater–Condon rules | `algorithms/qsci/residue.py` `offdiagonal`, or `kernels.py` `_offdiagonal` for ladder strings |
| Correction over all measured candidates | NWQLib, derivation in the docstring | `algorithms/qsci/kernels.py` `measured_space` |
| Enrichment outside the measured set | NWQLib, [projected matrix and variational bound](qsci_selection.md#frontier-enrichment) | `algorithms/qsci/kernels.py` `enrich_frontier` |
| Relaxed reference orbitals and virtual density from first-order doubles | NWQLib, [orbital construction](#guided-ground-state) | `algorithms/qsci/orbitals.py` `_optimized_rotation`, `_virtual_density`, `prepare_orbitals` |
| Selection of the two exchange windows and their orbital order | NWQLib, [window construction](#guided-ground-state) | `algorithms/qsci/orbitals.py` `exchange_windows` |
| Hamiltonian-guided exchange weights, matchings and flip angles | NWQLib, [single substitutions from double excitations](#guided-ground-state) | `algorithms/qsci/guided.py` `_spectator_integrals`, `_exchange_matchings`, `guided_measurements` |
| Quartet amplitudes, angle rule and group construction | NWQLib, derivation in the docstrings | `algorithms/qsci/quartets.py` `reference_quartets`, `group_excitations`, `excitation_operations` |
| Two-window exchange layers and phases | NWQLib | `algorithms/qsci/quartets.py` `window_layers`, `window_operations` |
| Orbital rotation of integrals and the UHF FCIDUMP convention | NWQLib, derivations in the docstrings | `algorithms/qsci/integrals.py` `rotate_integrals`, `read_uhf_fcidump`, `uhf_rows` |
| Counts, bit maps and their mapping to determinants | NWQLib | `algorithms/qsci/acquisition.py` `occupation_counts`, `canonical_counts`, `run_counts` |
| Forecast of candidates, dimension, memory and string applications | NWQLib, derivations in the docstrings | `algorithms/qsci/method.py` `_eligible_bound`, `_string_applications`, `algorithms/qsci/kernels.py` `action_bytes`, `reference_projection_bytes`, `stage_bytes` |

[Engineering constants](../ENGINEERING_CONSTANTS.md#qsci-selection-tolerances-and-limits) gives the tolerances and fixed sizes with their reasons. The [QSCI API](../api/algorithms/qsci.md) documents every option and field.

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Kanno, K., Kohda, M., Imai, R., Koh, S., Mitarai, K., Mizukami, W., & Nakagawa, Y. O. (2023). Quantum-Selected Configuration Interaction: classical diagonalization of Hamiltonians in subspaces selected by quantum computers. [arXiv:2302.11320v1](https://arxiv.org/abs/2302.11320v1)
- Kool, W., van Hoof, H., & Welling, M. (2019). Stochastic Beams and Where to Find Them: The Gumbel-Top-k Trick for Sampling Sequences Without Replacement. ICML 2019. [arXiv:1903.06059v2](https://arxiv.org/abs/1903.06059v2)
- Robledo-Moreno, J., Motta, M., Haas, H., Javadi-Abhari, A., Jurcevic, P., Kirby, W., Martiel, S., Sharma, K., Sharma, S., Shirakawa, T., Sitdikov, I., Sun, R.-Y., Sung, K. J., Takita, M., Tran, M. C., Yunoki, S., & Mezzacapo, A. (2024). Chemistry Beyond the Scale of Exact Diagonalization on a Quantum-Centric Supercomputer. [arXiv:2405.05068v3](https://arxiv.org/abs/2405.05068v3)
- Schriber, J. B., & Evangelista, F. A. (2016). An adaptive configuration interaction approach for strongly correlated electrons with tunable accuracy. [arXiv:1603.08063v1](https://arxiv.org/abs/1603.08063v1)
