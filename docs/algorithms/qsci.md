# QSCI

<a id="quantum-selected-configuration-interaction"></a>QSCI (quantum-selected configuration interaction) estimates the lowest energy of a fermionic Hamiltonian $H$ with fixed numbers of alpha and beta electrons. Use it when you have an active-space Hamiltonian, as integrals or as ordered ladder operators, and either a state preparation to measure or occupation counts measured elsewhere.

QSCI measures prepared states in the occupation-number basis, uses the measured Slater determinants as candidates, selects a basis among them by the energy each one would add, and by default returns the lowest eigenvalue of $H$ projected onto that basis ([Kanno et al. (2023)](https://arxiv.org/abs/2302.11320v1), Sec. II.B). The selection follows the adaptive configuration interaction (ACI) of [Schriber and Evangelista (2016)](https://arxiv.org/abs/1603.08063v1), Eqs. 4–5. The notebook [`examples/qsci_active_space_intro.ipynb`](https://github.com/pnnl/NWQLib/blob/develop/examples/qsci_active_space_intro.ipynb) applies QSCI to a six-site Hubbard chain on the Aer simulator and compares both candidate rules with exact diagonalization.

For an exactly Hermitian $H$, the energy is a variational upper bound on the lowest eigenvalue of $H$ in the requested electron sector, in exact arithmetic, for the determinants that were selected. The default nested eigensolver reads the lower triangle of the projected matrix, in the order of the determinant labels. For a [Problem](../glossary.md#problem) accepted with a positive `hermitian_tol` ([Write the Problem](#write-the-problem)), the bound therefore holds for the Hermitian operator that this triangle defines. The optional [measured-space correction](#measured-space-correction) uses the Hermitian part of its restriction to the search space it builds.

The counts decide which determinants are selected, so the shots give no confidence interval for the ground energy. QSCI does not bound the correlation energy that the selected determinants miss.

## Measure a state and select determinants {#measure-a-state-and-select-determinants}

The example below takes the two-site Hubbard model with hopping $t=1$ and on-site repulsion $U=2$, in hartree, with one electron of each spin. Modes 0 and 1 are the alpha spin orbitals of sites 0 and 1, and modes 2 and 3 the beta ones. The circuit prepares an equal superposition of the two determinants with both electrons on one site. QSCI measures it 100 times on the local Aer simulator and selects from the measured determinants:

```python
from qiskit import QuantumCircuit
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

pair = QuantumCircuit(4)  # (|both on site 0> + |both on site 1>)/sqrt(2)
pair.h(0)
pair.cx(0, 2)
pair.x([1, 3])
pair.cx(0, 1)
pair.cx(0, 3)

method = QSCI(reference=(0, 2), preparations=(pair,), caps=(1, 2, 4))
result = solve(problem, method=method, shots=100, seed=7)
print(result.eigenvalue, result.determinants, result.stop_reason)
```

```text
2.0 [5] frontier_exhausted
```

A `rows` entry `(c, ((p, 1), (q, 0)))` is $c\,a_p^\dagger a_q$, with action 1 for creation and 0 for annihilation and the rightmost operator acting first. `reference` lists the occupied modes of the reference determinant, here both electrons on site 0. `caps` are the numbers of determinants at which the basis is diagonalized.

Both measured determinants have energy $U=2$, but they differ by two hops and the Hamiltonian moves one electron at a time, so neither couples to the other. The selection therefore stops at the reference with energy 2, and `stop_reason` says that no further candidate coupled to the selected basis.

QSCI labels a determinant by an integer whose bit $i$ is alpha orbital $i$ of `alpha_modes` and whose bit $m+i$ is beta orbital $i$ of `beta_modes`, with $m$ alpha orbitals. Label 5 is alpha and beta on site 0, and label 10 is both on site 1.

The same counts can be analyzed with the spin-string rule, which combines every measured alpha half with every measured beta half. `result.acquisition` returns the counts, and `analyze_counts` analyzes them on this computer without a new measurement:

```python
spin_strings = QSCI(reference=(0, 2), candidates="spin_strings", caps=(1, 2, 4))
product = spin_strings.analyze_counts(problem, acquisition=result.acquisition)
print(product.eigenvalue, product.determinants)
print(product.origins.tolist(), product.returned_counts.tolist())
```

```text
-1.2360679774997898 [5, 6, 9, 10]
[17, 8, 8, 1] [48, 0, 0, 52]
```

The two measured alpha halves and the two measured beta halves form all four determinants of this sector, including the two with one electron on each site, which no shot showed. The energy is the exact ground energy of the dimer, $(U-\sqrt{U^2+16t^2})/2=1-\sqrt5$.

`returned_counts` gives how often each determinant was measured, and `origins` adds one flag for each reason it was a candidate:

| Flag | Reason |
| --- | --- |
| 1 | Measured with the requested electron numbers |
| 2 | The spin partner of a measured determinant |
| 4 | An outcome corrected by configuration recovery |
| 8 | A product of measured halves with no other reason |
| 16 | The reference |

Flags 2 and 4 mark only determinants that were not measured themselves. Label 5 was measured and is the reference, $1+16=17$, and labels 6 and 9 are products of halves. `membership` keeps one reason per determinant, the first that applies in the order `("measured", "spin_partner", "spin_string_rule", "reference")`, as an index into that tuple.

The comparison holds the counts fixed, so it shows what each rule does with the same data. It says nothing about which rule a given preparation favors.

## Analyze counts measured elsewhere {#analyze-counts-measured-elsewhere}

Counts from another device, an earlier experiment or a file enter through `occupation_counts`, one `CountStratum` per measurement [setting](../glossary.md#setting):

```python
from nwqlib.algorithms.qsci import CountStratum, occupation_counts

stratum = CountStratum(setting="run_17", modes=(0, 1, 2, 3), shots=100,
                       provenance=(("backend", "my-device"), ("date", "2026-11-30")))
imported = occupation_counts([stratum], [{"0101": 52, "1010": 48}],
                             orbital_basis="two-site Hubbard model, site orbitals")
print(imported)
print(spin_strings.analyze_counts(problem, acquisition=imported).eigenvalue)
```

```text
OccupationCounts(1 settings, 2 outcomes, 100 shots, orbital_basis='two-site Hubbard model, site orbitals')
-1.2360679774997898
```

`modes[k]` is the mode of $H$ whose occupation classical bit $k$ reports. A key is a bit string as Qiskit prints counts, with classical bit 0 as the rightmost character, so `"0101"` has bits 0 and 2 set, which with this map are modes 0 and 2. This order is the reverse of the [occupation strings](../conventions.md#occupation-strings) that `ingest_occupation` reads. An integer key is also accepted, its bit $k$ being classical bit $k$.

When `shots` is given, the counts of the setting must add up to it. Outcomes with a zero count are left out. Outcomes with other electron numbers are kept, because the spin-string rule can use one valid half of such an outcome.

`provenance` holds text pairs that record where the counts came from, such as a job ID and a circuit position, and the analysis does not read them. `orbital_basis` must equal that of the Problem, because the same occupations in another orbital basis are other determinants.

`analyze_counts` runs one classical computation in a [Run](../glossary.md#run) of its own, with no circuit and no shots. Each call of `occupation_counts` gives the counts a new name, so the same numbers imported twice give two different [Plans](../glossary.md#plan). Passing one `OccupationCounts` object to several [Methods](../glossary.md#method) compares them on identical data.

## Write the Problem {#write-the-problem}

`ActiveSpaceProblem` holds $H$ as an ordered fermionic operator from `ingest_fermion`, the modes of each spin and the electron numbers. A determinant with occupied modes $p_1<p_2<\dots<p_N$ of $H$ is

```math
a_{p_1}^\dagger a_{p_2}^\dagger\cdots a_{p_N}^\dagger|\mathrm{vac}\rangle
```

so the signs of the coefficients follow the mode order of $H$.

The Problem normal-orders every string, refuses one that changes the number of alpha or beta electrons, and compares each coefficient with the conjugate of the coefficient of its adjoint string. `hermitian_tol`, default 0, is the largest difference it accepts, in the Problem's unit. Integrals that were rounded when printed, or rotated in floating point, need a small positive value that matches how they were made.

`spin_orbitals="restricted"` states that alpha orbital $i$ and beta orbital $i$ are the same spatial orbital, and `"unrestricted"` that each spin has its own orbitals.

`unit` is a label, and NWQLib does not convert $H$. Two QSCI checks use tolerances stated in hartree: the spin-partner check at $10^{-9}$ hartree and the stop of `solver="measured_space"` at a residual of $10^{-4}$ hartree.

A Problem whose unit is `"Hartree"`, `"Ha"`, `"Eh"` or `"E_h"` supplies the conversion factor 1. For another unit, pass the value of one hartree in that unit as `QSCI(hartree_in_unit=...)`, such as `27.211386245981` for electronvolts. Without either, the nested selection works unchanged, spin partners need coefficients that are exactly invariant under the exchange of spins, and `solver="measured_space"` is refused.

The module `nwqlib.algorithms.qsci.integrals` reads integrals into the rows that `ingest_fermion` takes:

| Function | What it does |
| --- | --- |
| `xacc_rows(text, num_modes=...)` | Rows of an XACC operator text, `(real,imag)` followed by mode operators with `p^` for creation, in written order |
| `integral_arrays(rows, num_modes=...)` | Dense `(c0, h, w)` of rows that hold only a scalar, $a_p^\dagger a_q$ and $a_p^\dagger a_q^\dagger a_r a_s$ strings |
| `rotate_integrals(h, w, u)` | Coefficients in the orbitals $b_i^\dagger=\sum_p U_{pi}a_p^\dagger$, that is $U^\dagger hU$ and the two creation factors conjugated, with the largest entry of $\lvert U^\dagger U-I\rvert$. Pass `block_diag(U, U)` for spin orbitals |
| `integral_rows(c0, h, w)` | Rows of dense arrays: the scalar, then the nonzero one-body and two-body entries |
| `read_uhf_fcidump(path)` and `uhf_rows(integrals)` | An unrestricted FCIDUMP with interleaved spin orbitals, read into alpha modes $0,\dots,n-1$ and beta modes $n,\dots,2n-1$. Orbital-energy records `e i 0 0 0` are skipped, because they are not terms of the Hamiltonian |

Rotate $H$ into the basis in which the counts were measured, given as a fixed matrix. Rotating it after the counts were taken in another basis poses another problem. The dense arrays take $(2n)^4$ entries for $n$ spatial orbitals and are compared with `max_bytes` before they are formed. The Hamiltonian that QSCI applies to determinants never forms them.

## Prepare the states to measure {#prepare-the-states-to-measure}

`QSCI.preparations` takes the states to measure. Each acts on one qubit per mode of $H$, with qubit $k$ holding mode $k$ and $|1\rangle$ for occupied. It has no measurement, which QSCI adds. A preparation can be a Qiskit circuit, another input that `StateData` accepts, or a `LogicalPreparation` that lists its gates. A state listed twice is measured twice as two settings. The resource estimate reports the gates of a `LogicalPreparation` exactly, before compilation, and it reports as unavailable the operations of a circuit that it cannot count.

### Quartet banks {#quartet-banks}

`quartet_preparations` builds preparations from the double excitations of the reference that couple to it, $H_{xf}\ne0$, for a real Hamiltonian. It ranks them by the energy gain defined under [Selection](#selection) and fills each bank with excitations on disjoint modes whose target no earlier bank used.

On the four modes of an excitation it prepares $\cos\theta\,|f\rangle+\sin\theta\,|x\rangle$ with one RY and three CX gates after the X gates of the reference, $\theta=-\operatorname{sign}(H_{xf})\arcsin\sqrt p$. A bank of $k>1$ excitations uses $p=1/k$, which maximizes the probability $kp(1-p)^{k-1}$ of exactly one excitation, and a single excitation uses $p=1/2$. In a bank, each excitation's amplitude has the sign of $-H_{xf}$ relative to the reference with the other excitations absent. Their gates act on disjoint qubits, so a component with several excitations has the product of their amplitudes, without the fermionic sign of the combined excitation. With `recycle=True`, the default, targets are used again once all have been used.

In its bonding and antibonding orbitals, the Hubbard dimer has one such excitation, from both electrons in the bonding orbital to both in the antibonding one. This example writes the dimer's integrals, rotates them with a fixed orbital matrix and measures one bank:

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

banks = quartet_preparations(orbital_problem, reference=(0, 2), banks=1)
selected = plan(orbital_problem, method=QSCI(reference=(0, 2), preparations=banks, caps=(1, 2)),
                shots=100, seed=7)
print(selected.reconstruction.settings[0].logical_counts)
print(estimate(selected).quantity("cx").fact.value.numerator)
bank_result = solve(selected)
print(bank_result.eigenvalue, bank_result.determinants)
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

`ref` is the reference label, here two alpha and two beta electrons in orbitals 0 and 1, and `phase` holds one angle per spatial orbital, used only for orbitals in both windows. A `LogicalPreparation` with these operations is passed in `QSCI.preparations` like a bank.

The file [`examples/qsci_design.py`](https://github.com/pnnl/NWQLib/blob/develop/examples/qsci_design.py) of the NWQLib repository reads a design kept in a file, with the rotation that defines the measured orbitals and optionally quartet banks. Copy that file next to your script or notebook and import it as `qsci_design`. It needs NWQLib, and building the circuits needs the `aer` extra. It provides these functions:

- `load_design(path)` reads a design stored as a JSON object with the keys of the example's `design` dictionary, the key `spatial_rotation` and optionally `banks`. `spatial_rotation` is the matrix $U$ with $b_i^\dagger=\sum_pU_{pi}a_p^\dagger$, which gives the measured orbitals in terms of the orbitals of your integrals. The file's docstring lists every key.
- `rotated_problem(c0, h, w, design, orbital_basis=...)` takes spin-orbital integrals with the alpha modes first, such as those of `integral_arrays`, rotates them into the design's orbitals and returns the `ActiveSpaceProblem`. It refuses a matrix $U$ that is not orthogonal.
- `reference_modes(design)` gives `QSCI(reference=...)`.
- `window_preparations(design)` and `bank_preparations(design)` give the preparations of the four window orders and of the stored banks for `QSCI(preparations=...)`.

## Selection {#selection}

Let $S$ be the selected determinants and $c$ the normalized lowest eigenvector of $H$ projected onto them, with energy $E$. For a candidate $x$ outside $S$, $r_x=\sum_{j\in S}H_{xj}c_j$ is its coupling to that vector and $\Delta_x=H_{xx}-E$. The two-state problem of $x$ and the current vector lowers the energy by

```math
g_x=\frac{\sqrt{\Delta_x^2+4\lvert r_x\rvert^2}-\Delta_x}{2},
```

computed in a form without cancellation for $\Delta_x\ge0$. Candidates with $r_x=0$ are dropped. Each step adds the candidates of largest $g_x$, ties broken by the smaller label, until the next cap, diagonalizes again and records the energy. When no candidate couples to the selected determinants, the remaining caps keep the dimension and energy reached, and no uncoupled determinant is added to fill them.

A uniform shift of $H$ shifts $E$ and every $H_{xx}$ alike, so the selection does not change. Each $g_x$ is the gain of one candidate alone, and the gains of a step do not add up to its energy change.

### Candidate rules and spin partners

`candidates` sets which determinants can be selected. In each case the reference determinant is a candidate. The docstrings and the field `MeasuredSpaceRecord.admitted` call the candidates admitted determinants. `QSCIPools.eligible` counts them.

| Option | Candidates |
| --- | --- |
| `"measured"`, the default | The distinct measured outcomes with the requested electron numbers |
| `SpinStrings(halves="individual")`, or `"spin_strings"` | Every product of an alpha half with `n_alpha` electrons and a beta half with `n_beta` electrons from any measured outcome, including outcomes whose other half has the wrong number |
| `SpinStrings(halves="joint")` | Products of the halves of outcomes in which both halves have the right numbers |
| `SpinStrings(halves="recovered", prior=(alpha, beta), seed=...)` | Products of the halves after one pass of configuration recovery has corrected the electron number of each wrong half |

The spin-string rule keeps the set of alpha halves and the set of beta halves and tests a determinant for membership in both, so it never lists their products, whose number is the product of the two set sizes.

The recovery pass corrects each distinct measured outcome once, filling or emptying orbitals at random with weights set by `prior`, the occupation probabilities of the alpha and beta orbitals in the Problem's orbital basis, such as the diagonal of a one-particle density matrix ([Configuration recovery](#configuration-recovery)).

`spin_partners` adds, for each measured determinant, the one with alpha and beta orbitals exchanged. It takes these values:

- `"if_verified"`, the default, adds them only for a restricted basis with `n_alpha == n_beta` whose coefficients are unchanged by the exchange, exactly or within $10^{-9}$ hartree, and otherwise records why it did not. The coefficients compared are those of the normal-ordered $H$ that the Problem forms ([Write the Problem](#write-the-problem)), so the decision does not depend on the order in which the strings of $H$ are written.
- `"on"` refuses the Plan before any shot when these conditions fail.
- `"off"` never adds partners.

Partners change only which determinants are candidates. The energy comes from the full $H$, so no equality of partner coefficients or spin symmetry of the vector is assumed.

### Measured-space correction

`solver="measured_space"` continues from the vector of the last cap, at most 512 determinants, within the set $M$ of all candidates of the `"measured"` rule. Let $v$ be the current vector and $E$ its energy. For exactly Hermitian $H$, each round computes the residual $r=(P_MHP_M-E)v$ on every candidate, where $P_M$ projects onto $M$. The residual is orthogonal to the earlier search directions, but after the first round it need not vanish on the determinants where $v$ is nonzero. Each entry becomes an update

```math
u_x=\frac{-2r_x}{\Delta_x+\operatorname{sgn}(\Delta_x)\sqrt{\Delta_x^2+4\lvert r_x\rvert^2}},\qquad \Delta_x=H_{xx}-E,\quad \operatorname{sgn}(0)=1,
```

with $u_x=0$ where $r_x=0$. This form has no cancellation and gives $\lvert u_x\rvert\le1$. For a determinant $x$ on which $v$ vanishes and with $\Delta_x\ge0$, $u_x$ is the amplitude of $x$ relative to $v$ in the lower eigenvector of their two-state problem, the problem whose energy lowering is $g_x$ ([Selection](#selection)). For other determinants it is only a bounded scaling of the residual.

The update is split by excitation rank from the reference (at most double, triple, and higher) into up to three directions, each orthogonalized against the earlier directions. The next vector is the lowest eigenvector of $H$ in the space of all directions kept so far. Because no direction is dropped, for an exactly Hermitian $H$ each energy is a Rayleigh quotient of $H$ restricted to $M$, which in exact arithmetic does not increase from round to round, lies at or below the energy of the last cap and lies at or above the lowest eigenvalue of $H$ restricted to $M$.

If `hermitian_tol` admits a departure from Hermiticity, the nested solver uses the lower triangle to form its Hermitian matrix. The measured-space correction uses the real diagonal and the original off-diagonal entries. In each search space it checks the maximum entry magnitude of the difference between its projected matrix and its adjoint against $2\times10^{-9}$ hartree, and raises `ArithmeticError` if that tolerance is exceeded. Otherwise it diagonalizes their average. The first corrected energy is the real part of the starting vector's Rayleigh quotient for the action with real diagonal and original off-diagonal entries. Equivalently, it is the Rayleigh quotient of the Hermitian part of that action. It can exceed the separately reported nested energy. As the search space grows, the corrected energies are nonincreasing from that first value in exact arithmetic. The reported residual uses the action with the real diagonal and original off-diagonal entries.

The correction stops in one of these cases, which `stop_reason` names:

- the norm of $r$ falls below $10^{-4}$ hartree (`"residual_below_cutoff"`)
- four rounds are done (`"four_rounds"`)
- no direction is independent of the earlier ones (`"no_independent_direction"`)

The correction can stop above the lowest eigenvalue of $H$ restricted to $M$, so the returned vector need not be an eigenvector of $H$ restricted to $M$. The residual leaves out the coupling to determinants that are not candidates. For an exactly Hermitian $H$ and the normalized vector, a residual norm $\lVert r\rVert$ shows that some eigenvalue of $H$ restricted to $M$ lies within $\lVert r\rVert$ of $E$, not necessarily the lowest ([Result 17](../mathematics.md#r17)). A bound on the distance of the vector from an eigenvector also needs a gap between that eigenvalue and the rest of the spectrum.

The [Result](../glossary.md#result) then holds both the corrected vector and the nested core it started from:

- `eigenvalue`, `determinants`, `coefficients` and `stop_reason` belong to the corrected vector.
- The nested core keeps its `curve`.
- `result.core_determinants` and `result.core_coefficients` hold the determinants and coefficients of the nested core.
- `result.measured_space.core_energy`, `core_dimension` and `core_stop_reason` hold the energy, dimension and stop of the nested core.
- `result.measured_space` also gives the rounds and the residual of the correction.

### Configuration recovery {#configuration-recovery}

`SpinStrings(halves="recovered", prior=(alpha, beta), seed=...)` corrects each distinct measured outcome once, one spin at a time. For one spin, let $m$ be its number of orbitals, $N$ its number of electrons and $p_i$ the occupation of its orbital $i$ in `prior`. A half with $N$ electrons is kept. For $N=0$ or $N=m$ only one half is possible, and every outcome receives it.

Otherwise, with $\eta=N/m$, a half with $d$ electrons too few has $d$ of its empty orbitals filled, and a half with $e$ electrons too many has $e$ of its occupied orbitals emptied. An empty orbital is filled with weight $w_\eta(p_i)$ and an occupied orbital emptied with weight $w_{1-\eta}(1-p_i)$, where

```math
w_h(y)=\begin{cases}\delta\,y/h, & 0\le y\le h,\\ \delta+(1-\delta)\,\dfrac{y-h}{1-h}, & h\lt y\le 1,\end{cases}\qquad \delta=0.01 .
```

This is the weight of [Robledo-Moreno et al. (2024)](https://arxiv.org/abs/2405.05068v3), Eq. (18), whose argument is the distance between an orbital's bit and its occupation. The paper sets $h=N_{\mathrm{tot}}/M$, the number of electrons of both spins over the number of spin-orbitals, and uses it for both filling and emptying. NWQLib fills with the breakpoint $\eta$ of the spin being corrected and empties with the breakpoint $1-\eta$, the image of filling under the exchange of particles and holes. When the two spins hold equal numbers of electrons, $\eta=N_{\mathrm{tot}}/M$, so the filling weights are the paper's. If in addition each spin is half filled, $\eta=1/2$, the emptying weights are the paper's too. Otherwise the weights can differ.

The orbitals to fill or empty are drawn without replacement, one at a time, each with probability proportional to its weight among the eligible orbitals not yet drawn. [Robledo-Moreno et al. (2024)](https://arxiv.org/abs/2405.05068v3) does not specify the draw. An orbital of weight zero, which is an empty orbital with $p_i=0$ or an occupied orbital with $p_i=1$, is never drawn. If a half has fewer orbitals of positive weight than its correction needs, the analysis raises `ValueError`. `halves="individual"` and `halves="joint"` take no prior and remain available.

Each distinct outcome is corrected with one draw and keeps all of its counts. Corrected outcomes that coincide add their counts, and `result.recovered_outcomes` gives the corrected outcomes with their shares of the counts. `seed` is passed to `numpy.random.default_rng`, so the same counts, prior, electron numbers and seed give the same corrected outcomes.

`result.recovery.algorithm` names the routine and its revision. NWQLib's routine, `"nwqlib.algorithms.qsci.recovery 1"`, returns the corrected outcomes in increasing label order. A saved Result keeps the corrected outcomes, in the order it was saved with, and the name of the routine that computed them. Reopening it or calling `result.analyze()` draws nothing again. A Run saved before its counts were analyzed uses the installed routine when it continues.

## Read the result {#read-the-result}

| Field | Meaning |
| --- | --- |
| `eigenvalue` | The energy in the Problem's unit, the projected energy at the last cap or, with `"measured_space"`, the energy of the corrected vector |
| `dimension` | Number of determinants of the final basis |
| `curve` | One `QSCIStep` per cap: requested cap, dimension reached, energy, residual norm of the projected problem and the largest difference between the projected matrix and its adjoint |
| `pools` | Returned shots, shots with the requested electron numbers, distinct outcomes, spin partners added, number of candidates and, for spin strings, the numbers of alpha and beta halves |
| `settings` | Counted shots, shots with the requested electron numbers and distinct outcomes of each setting |
| `spin_partners` | The requested and applied partner choice, the reason, the largest change of a normal-ordered coefficient under the exchange and the tolerance used |
| `recovery` | Seed, processed outcomes, number of corrected outcomes and the name and revision of the recovery routine, for `halves="recovered"` |
| `recovered_outcomes` | The corrected outcomes with their shares of the counts, for `halves="recovered"` |
| `stop_reason` | Stop of the solver that gave `eigenvalue`: `"caps_reached"`, `"frontier_exhausted"` when no further candidate coupled to the selected determinants, or the stop of the `"measured_space"` correction |
| `determinants` | Labels of the basis in increasing order |
| `coefficients` | The normalized coefficients, in the order of `determinants` |
| `membership` | For each determinant, the first reason it was a candidate |
| `origins` | For each determinant, the flags of every reason it was a candidate |
| `returned_counts` | For each determinant, how often it was measured |
| `string_applications` | Strings of $H$ that the analysis applied to determinants ([Cost, accuracy and limits](#cost-accuracy-and-limits)) |
| `measured_space` | The correction of `solver="measured_space"`, otherwise `None` |
| `core_determinants` | The determinants of the nested core of `solver="measured_space"`, otherwise `None` |
| `core_coefficients` | The coefficients of the nested core of `solver="measured_space"`, otherwise `None` |
| `acquisition` | The analyzed counts as `OccupationCounts`, with each setting's bit map and record of origin |

The coefficients belong to the determinants as defined under [Write the Problem](#write-the-problem), in the mode order of $H$, and carry the global phase of the eigensolver. `determinant_words` gives the labels as rows of 64-bit words for bases wider than 64 modes. The eigensolver reads one triangle of the matrix, and the `hermiticity_error` of a step measures the part of the input that the eigensolver does not see.

## Cost, accuracy and limits {#cost-accuracy-and-limits}

### Memory checks and forecast

The Hamiltonian is applied to determinants through its ladder strings, so neither the sector matrix nor the full Fock space is formed, and the spin-string rule never lists its products. Planning forms no determinant or matrix.

Before any shot, planning checks the two allocations that every analysis makes against `max_bytes`, which defaults to the physical memory of the computer. These allocations are the action of $H$ on determinants and the projection of the reference determinant. Planning refuses the Plan if either exceeds `max_bytes`. The counts decide how many candidates and determinants the analysis reaches, so the Plan records in `plan.reconstruction` a forecast of the largest sizes the counts allow:

| Field | Forecast |
| --- | --- |
| `eligible_bound` | Upper bound $E$ on the candidates, the reference included, from the number of distinct outcomes that the shots or the supplied counts can contain and from the size of the sector |
| `max_dimension` | Largest projected dimension, the last cap or $E$ if smaller |
| `workspace_bytes` | Worst-case upper limit on the largest allocation that the analysis checks at those sizes. It assumes the most connections between determinants that $H$ and the electron numbers allow, so it is not an expected allocation |
| `string_applications` | Upper bound on the strings of $H$ that the analysis applies to determinants |

The analysis checks the Hamiltonian, projection, ACI selection and measured-space solver workspaces against `max_bytes` at the sizes it reaches. Pooling counts and recovering occupations also use memory outside this forecast. If a workspace exceeds the limit after measurement, [`run_counts`](#save-reopen-and-reanalyze) returns the measured counts.

The first example's Plan allows for all four determinants of the sector, and its analysis reached one:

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

One string application is one written string of $H$, such as $a_p^\dagger a_q$, applied to one determinant in a projection, in a pass that finds the candidates coupled to the selected determinants or in the operator of `solver="measured_space"`.

Here $E$ is the upper bound `eligible_bound` on the candidates. With $K$ written strings, $u_0=1$ and $u_i=\min(\mathrm{cap}_i,E)$, the bound is

```math
K\,[1+\sum_{\mathrm{cap}_i>1}(u_{i-1}+u_i)]
```

plus $EK$ for `"measured_space"`.

In the first example, $K=6$ and $E=4$, so the bound is $6\times10=60$. Determinant 10 does not couple to the reference, so the analysis applied the six strings to the reference only, once to project it and once to search for coupled candidates.

Diagonal evaluations, candidate construction, dense eigensolves, sparse matrix products and other CPU time are not counted. For counts analyzed with `analyze_counts`, the resource estimate reports the bound as `classical_work`, an upper bound with these exclusions in its conditions. It reports `workspace_bytes` as host memory, labeled `estimate` because a declared size is not an observed allocation.

For a Plan that measures preparations, the resource estimate counts the settings and shots, and the gates of each `LogicalPreparation` once for every shot, before compilation and routing. Its analysis runs after the measurements, outside the planned program, so the estimate does not include it and `plan.reconstruction` holds the forecast.

A Hamiltonian whose terms cancel to zero is accepted. It has no string to apply, so its forecast and count are zero, and its energy is 0 at the reference determinant. For a Hamiltonian of a scalar alone, the analysis also applies no string and counts zero, but the scalar, written as the empty string, is one of the $K$ written strings, so the forecast is positive.

### Limits

- For exactly Hermitian $H$, each solver's Ritz value bounds the electron-sector ground energy from above in exact arithmetic. The distance to that ground energy depends on the selected trial space and has no reported upper bound.
- The shots select determinants and give no statistical interval for the energy. Pooled counts of several settings are a mixture of the outcome distributions of different preparations, weighted by their shots.
- A determinant label pairs alpha orbital $i$ with beta orbital $i$, so planning refuses a Problem with different numbers of alpha and beta modes. The electron numbers of the two spins can differ.
- A quartet bank needs a real Hamiltonian, and its preparation of each excitation is exact before compilation.
- `hermitian_tol` controls how much coefficient skew the Problem accepts. If the input has nonzero skew, the nested and measured-space solvers use the matrix conventions in [Selection](#selection). Their reported energies need not bound the spectrum of the input operator.
- Analysis takes no options after the measurement, so `result.analyze(...)` refuses every name. Another selection rule or set of caps is another Method, analyzed with `analyze_counts` on the same counts.

## Save, reopen and reanalyze {#save-reopen-and-reanalyze}

`result.save(path)` stores the counts with the Result, and its basis, coefficients and per-determinant arrays once as NPY files beside the JSON record. `load_result(path)` reopens them without selecting or diagonalizing again. A Run of measured preparations saves its counts with its observations, and `load_run` continues it as for any Method ([Continue an interrupted run](../run_archives.md)). `result.acquisition` of a reopened Result gives the same counts, ready for `analyze_counts` with another rule.

`run_counts(run)` returns the counts of a quantum QSCI Run once each of its settings has returned, with or without a Result, for example after `submit` or `run.wait` raised `ResourceLimitError` at a size that the analysis reached:

```python
import nwqlib
from nwqlib.algorithms.qsci import run_counts

prepared = nwqlib.prepare(result.plan, directory="qsci-run")
with prepared.run:
    nwqlib.submit(prepared)
with nwqlib.load_run("qsci-run") as run:
    counts = run_counts(run)
print(counts)
print([name for name, value in counts.strata[0].provenance])
```

```text
OccupationCounts(1 settings, 2 outcomes, 100 shots, orbital_basis='two-site Hubbard model, site orbitals')
['run', 'attempt', 'job', 'chunk', 'prepared', 'target', 'requested_shots']
```

Each setting records where its counts came from: the Run, the attempt, the job, the position of the counts among the job's results (`chunk`), the [preparation record](../glossary.md#preparation-record) of the circuit, the target and the requested shots. The settings are listed in the order of the Plan, whichever order their counts were collected in. `analyze_counts` of a Method with a larger `max_bytes` or another rule then analyzes them without a new measurement. `run_counts` refuses a Run in which a setting has not returned exactly one set of counts.

The counts of one Run, from `run_counts` or `result.acquisition`, carry the name of that Run, so the same Method and seed give the same Plan for them each time. `analyze_counts` does not read the Method's `preparations`, but they are part of the Plan. `method.revise(preparations=())` therefore gives one Plan for the same counts whatever preparations the Method lists.

## A run on IBM hardware {#a-run-on-ibm-hardware}

The template below runs the first example on an IBM device with a saved IBM SDK account. It is not run here and needs your own account. Save the account once with the SDK and pass its name as `account_name`. For example, save it with `QiskitRuntimeService.save_account(token=..., instance=..., name="my-account")`. `ExecutionLimits` caps the circuits and shots of the Run:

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

The Problem was an open chain of eight Hubbard sites with $t=1$ and $U=4$ hartree in the convention of the first example, with two electrons of each spin. In that convention, $t=1$ means a coefficient of $-1$ hartree on each hop $a_i^\dagger a_j$, which the QSCI notebook writes as hopping $t=-1$ hartree. The Problem used the orbitals of the one-electron chain, applied once to the site integrals with `rotate_integrals`:

```math
\phi_k(j)=\sqrt{2/9}\,\sin(\pi(k+1)(j+1)/9)
```

The Problem has 16 qubits and 784 determinants in the sector.

Three settings, one job of 2000 shots each, measured two quartet banks from `quartet_preparations` and the `"AB"` arm of the design under [Two-window orbital mixing](#two-window-orbital-mixing), with caps 8, 16 and 32 and the reference of orbitals 0 and 1 of each spin. The Run and its Results, reopened in a new process, gave the same counts, jobs and energies.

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
| Candidate rules, spin partners and the unit conversion of their tolerances | NWQLib | `algorithms/qsci/selection.py` module docstring, `reduce_counts` |
| Configuration recovery of wrong halves | [Robledo-Moreno et al. (2024)](https://arxiv.org/abs/2405.05068v3), Eq. (18), for the weights. NWQLib for the filling of one spin, the breakpoint for emptying and the draw without replacement, which uses Theorem 1 of [Kool et al. (2019)](https://arxiv.org/abs/1903.06059v2) | `algorithms/qsci/recovery.py` module docstring, `recover` |
| Correction over all measured candidates | NWQLib, derivation in the docstring | `algorithms/qsci/kernels.py` `measured_space` |
| Quartet amplitudes, angle rule and bank construction | NWQLib, derivation in the docstrings | `algorithms/qsci/quartets.py` `reference_quartets`, `quartet_banks`, `bank_operations` |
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
