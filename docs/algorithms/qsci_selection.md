# QSCI determinant selection and energy correction {#selection}

In [quantum-selected configuration interaction (QSCI)](qsci.md), the same occupation counts can give different energies. The candidate rule determines which determinants can enter. The solver determines which coefficients can vary independently. The [two-site example](qsci_guide.md#measure-a-state-and-select-determinants) shows why two solves can list the same determinants and give different energies. Here $M$ is the set of measured determinants in the requested electron sector, the reference and any included spin partners. The Hamiltonian $H$ must be expressed in the orbitals used for measurement.

The [four analyses](qsci_guide.md#analysis-paths) start with adaptive configuration interaction (ACI). Path ① returns the nested ACI energy. Path ② corrects the state over $M$. Paths ③ and ④ then add determinants outside $M$ using products of spin strings or an unrestricted search, respectively.

## Energy gain of one determinant

Let $S$ be the selected determinants and $c$ the normalized lowest eigenvector of $H$ projected onto them, with energy $E$. For a candidate $x$ outside $S$, $r_x=\sum_{j\in S}H_{xj}c_j$ is its coupling to that vector and $\Delta_x=H_{xx}-E$. The two-state problem of $x$ and the current vector lowers the energy by

```math
g_x=\frac{\sqrt{\Delta_x^2+4\lvert r_x\rvert^2}-\Delta_x}{2},
```

computed in a form without cancellation for $\Delta_x\ge0$. Candidates with $r_x=0$ are dropped. Each cap allows one round of additions. The solver takes the largest gains that fit, breaking ties by smaller label, then diagonalizes again and records the energy.

The nested solver reports `caps_reached` if the dimension reaches the final cap. It reports `schedule_completed` if the last round added determinants but left room under that cap. Another round can then find new candidates. If every eligible outside residual vanishes, the solver reports `frontier_exhausted` and repeats the dimension and energy for the remaining caps. This test concerns the current Ritz vector and does not establish that the selected space contains the ground state.

A uniform shift of $H$ shifts $E$ and every $H_{xx}$ alike, so the selection does not change. Each $g_x$ is the gain of one candidate alone, and the gains of a step do not add up to its energy change.

## Candidate rules and spin partners

With `solver="nested"`, `candidates` sets which determinants the nested selection can add to the reference. With `solver="measured_space"`, the core and its first correction always use the measured rule. Paths ③ and ④ then [extend the corrected state](#frontier-enrichment) outside the measured space.

| Option | Candidates |
| --- | --- |
| `"measured"` | The distinct measured outcomes with the requested electron numbers |
| `SpinStrings(halves="individual")`, or `"spin_strings"`, the default | Every product of an alpha half with `n_alpha` electrons and a beta half with `n_beta` electrons from any measured outcome, including outcomes whose other half has the wrong number |
| `SpinStrings(halves="joint")` | Products of the halves of outcomes in which both halves have the right numbers |
| `SpinStrings(halves="recovered", prior=(alpha, beta), seed=...)` | Products of the halves after one pass of configuration recovery has corrected the electron number of each wrong half |
| `"unrestricted_frontier"` (path ④) | All determinants in the requested electron sector are eligible. Only external determinants with nonzero coupling to the core state enter the final ranking. |

The spin-string rule adds the reference halves to the respective alpha and beta sets. When spin partners are included, both sets become their union. The solver tests a proposed determinant by looking up each half in its set. `result.pools.eligible` counts all such products by multiplying the two set sizes. With `candidates="measured"` it counts the distinct measured candidates, including the reference and any added partners.

The recovery pass corrects each distinct measured outcome once, filling or emptying orbitals at random with weights set by `prior`, the occupation probabilities of the alpha and beta orbitals in the Problem's orbital basis, such as the diagonal of a one-particle density matrix ([Configuration recovery](#configuration-recovery)).

`spin_partners` adds, for each measured determinant, the one with alpha and beta orbitals exchanged. It takes these values:

- `"if_verified"`, the default, adds them only for a restricted basis with `n_alpha == n_beta` whose coefficients are unchanged by the exchange, exactly or within $10^{-9}$ hartree, and otherwise records why it did not. The coefficients compared are those of the normal-ordered $H$ that the Problem forms ([Write the Problem](qsci_guide.md#write-the-problem)), so the decision does not depend on the order in which the strings of $H$ are written.
- `"on"` refuses the Plan before any shot when these conditions fail.
- `"off"` never adds partners.

Partners change only which determinants are candidates. The energy comes from the full $H$, so no equality of partner coefficients or spin symmetry of the vector is assumed.

## Measured-space correction

Let $C$ be the final nested ACI core. In paths ②–④, $C$ lies in $M$. The paths differ in the space used for the returned energy.

| Level | Where is the final energy computed? |
| --- | --- |
| ① | Diagonalize $H$ on the span of the individual determinants in $C$. |
| ② | Starting from the core state, Davidson builds search directions supported on $M$. Return the energy of the corrected state $\psi_M$ in that search space. |
| ③ and ④ | Use $\psi_M$ as **one** basis vector and add individual determinants outside $M$ for a final Ritz solve. Path ③ restricts the ranking by spin-string membership. Path ④ uses the same ranking over the unrestricted frontier. |

`solver="measured_space"` starts from the final core vector and searches within the set $M$ of all candidates of the `"measured"` rule. Let $v$ be the current vector and $E$ its energy. For exactly Hermitian $H$, each round computes the residual $r=(P_MHP_M-E)v$ on every candidate, where $P_M$ projects onto $M$. The residual is orthogonal to the earlier search directions, but after the first round it need not vanish on the determinants where $v$ is nonzero. Each entry becomes an update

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

With `candidates="measured"`, the [Result](../glossary.md#result) holds the corrected vector and the nested core it started from:

- `eigenvalue`, `determinants`, `coefficients` and `stop_reason` belong to the corrected vector.
- The nested core keeps its `curve`.
- `result.core_determinants` and `result.core_coefficients` hold the determinants and coefficients of the nested core.
- `result.measured_space.core_energy`, `core_dimension` and `core_stop_reason` hold the energy, dimension and stop of the nested core.
- `result.measured_space` also gives the rounds and the residual of the correction.

## Measured-space assembly {#measured-space-assembly}

`assembly` chooses how `solver="measured_space"` constructs the off-diagonal entries of $P_M H P_M$. Both choices use the same determinants $M$, diagonal, Davidson updates and frontier rule. They give the same matrix in exact arithmetic. Summing terms in a different order can change floating-point results.

The optional `assembly="residue"` accepts up to 64 modes and a Hamiltonian written as a sum of scalar, one-body and two-body terms with the creation operators first. Removing the differing occupied orbital from each parent determinant of a single substitution gives the same bitstring, called a residue. For a double substitution, removing both differing orbitals gives a shared residue. QSCI sorts the residues, finds pairs of parents that share one, and evaluates each distinct single or double substitution using the Slater–Condon rules. Davidson reuses the resulting sparse matrix in each round. [Tubman et al., Algorithm 5](https://arxiv.org/pdf/1807.00821#page=8)

The default `assembly="strings"` also works for wider labels and other supported ladder-string orderings. QSCI applies the Hamiltonian strings to each determinant in $M$, keeps targets in $M$, and sums the contributions to each matrix element. This can also be faster for sparse Hamiltonians. For example, a Hubbard Hamiltonian with local hopping connects only a few of the single and double substitutions that share residues in a large measured space. String assembly visits only the hoppings and on-site terms present in the Hamiltonian. The [two-site Hubbard model](qsci_guide.md#measure-a-state-and-select-determinants) writes the on-site interaction as a product of number operators and uses this option.

Read the choice from `plan.method.assembly` and, after correction, from `result.measured_space.assembly`. The nested solver stops at the core and skips measured-space assembly.

## Enrich the corrected state with external determinants {#frontier-enrichment}

The [reanalysis example](qsci_guide.md#reuse-a-measurement-with-different-caps) compares the corrected energy with the energy after adding external determinants. Paths ③ and ④ use the same ranking but differ in which determinants are eligible.

Let $c_j$ and $E_C$ be the coefficients and energy of the nested core. Both paths consider determinants $t$ outside $M$ with nonzero coupling $r_t=\sum_{j\in C}H_{tj}c_j$. The default spin-product rule requires both spin strings of $t$ to belong to the chosen half-sets. With `candidates="unrestricted_frontier"`, a determinant in the electron sector can enter even when a spin string never appeared in the counts. This can increase the work and memory needed to rank candidates. Both paths rank by the [two-state gain](#selection) with $\Delta_t=H_{tt}-E_C$. Take the largest gains up to the last requested cap, breaking ties by increasing determinant label. Call the resulting set $T$. A cut can select one member of a spin-exchanged pair. Each added determinant has zero joint measurement count.

The final trial space is spanned by $|\psi_M\rangle$ and one independent direction $|t\rangle$ for each $t\in T$. The cross couplings $h_t=\langle t|H|\psi_M\rangle$ use the entire measured-space vector. The matrix $H_{TT}$ includes couplings between different added determinants. For Hermitian $H$ the projected matrix in this orthonormal basis is

```math
\begin{pmatrix}
E_M & h^\dagger \\
h & H_{TT}
\end{pmatrix}.
```

The lowest eigenpair gives the energy and the coefficients of $a_0|\psi_M\rangle+\sum_{t\in T}a_t|t\rangle$. Since $|\psi_M\rangle$ belongs to the trial space, its lowest energy in exact arithmetic is at most $E_M$ and at least the sector ground energy for Hermitian $H$. With accepted coefficient skew, the energy is for the Hermitian part of the action defined in [Measured-space correction](#measured-space-correction). If $T$ is empty, the solver returns the measured-space state and energy.

`result.enrichment.measured_energy` and `measured_stop_reason` describe the starting state. `result.enrichment.added` gives $|T|$. The Ritz problem has `result.enrichment.trial_dimension` equal to $1+|T|$. The returned determinant basis has `result.dimension` equal to $|M|+|T|$. `result.measured_space.residual` is the starting residual on $M$. `result.enrichment.residual` is the final residual norm on $M\cup T$, computed with the real diagonal and original off-diagonal entries. When $T$ is nonempty, only the second residual includes the couplings to those added determinants. The energy can therefore fall while the residual grows. With no added determinants both residuals refer to $M$.

## Configuration recovery {#configuration-recovery}

`SpinStrings(halves="recovered", prior=(alpha, beta), seed=...)` requires occupation probabilities in the measurement orbitals. If QSCI optimizes these orbitals, supply the prior to `analyze_counts` on the completed measurement. To supply it at planning, provide the Hamiltonian and prior in the same measurement orbitals and set `optimize_orbitals=False`. Recovery corrects each distinct measured outcome once, one spin at a time. For one spin, let $m$ be its number of orbitals, $N$ its number of electrons and $p_i$ the occupation of its orbital $i$ in `prior`. A half with $N$ electrons is kept. For $N=0$ or $N=m$ only one half is possible, and every outcome receives it.

Otherwise, with $\eta=N/m$, a half with $d$ electrons too few has $d$ of its empty orbitals filled, and a half with $e$ electrons too many has $e$ of its occupied orbitals emptied. An empty orbital is filled with weight $w_\eta(p_i)$ and an occupied orbital emptied with weight $w_{1-\eta}(1-p_i)$, where

```math
w_h(y)=\begin{cases}\delta\,y/h, & 0\le y\le h,\\ \delta+(1-\delta)\,\dfrac{y-h}{1-h}, & h\lt y\le 1,\end{cases}\qquad \delta=0.01 .
```

This is the weight of [Robledo-Moreno et al. (2024)](https://arxiv.org/abs/2405.05068v3), Eq. (18), whose argument is the distance between an orbital's bit and its occupation. The paper sets $h=N_{\mathrm{tot}}/M$, the number of electrons of both spins over the number of spin-orbitals, and uses it for both filling and emptying. NWQLib fills with the breakpoint $\eta$ of the spin being corrected and empties with the breakpoint $1-\eta$, the image of filling under the exchange of particles and holes. When the two spins hold equal numbers of electrons, $\eta=N_{\mathrm{tot}}/M$, so the filling weights are the paper's. If in addition each spin is half filled, $\eta=1/2$, the emptying weights are the paper's too. Otherwise the weights can differ.

The orbitals to fill or empty are drawn without replacement, one at a time, each with probability proportional to its weight among the eligible orbitals not yet drawn. [Robledo-Moreno et al. (2024)](https://arxiv.org/abs/2405.05068v3) does not specify the draw. An orbital of weight zero, which is an empty orbital with $p_i=0$ or an occupied orbital with $p_i=1$, is never drawn. If a half has fewer orbitals of positive weight than its correction needs, the analysis raises `ValueError`. `halves="individual"` and `halves="joint"` take no prior and remain available.

Each distinct outcome is corrected with one draw and keeps all of its counts. Corrected outcomes that coincide add their counts, and `result.recovered_outcomes` gives the corrected outcomes with their shares of the counts. `seed` is passed to `numpy.random.default_rng`, so the same counts, prior, electron numbers and seed give the same corrected outcomes.

`result.recovery.algorithm` names the routine and its revision. NWQLib's routine, `"nwqlib.algorithms.qsci.recovery 1"`, returns the corrected outcomes in increasing label order. A saved Result keeps the corrected outcomes, in the order it was saved with, and the name of the routine that computed them. Reopening it or calling `result.analyze()` draws nothing again. A Run saved before its counts were analyzed uses the installed routine when it continues.
