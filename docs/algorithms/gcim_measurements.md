# GCiM matrix elements and shot allocation {#how-matrix-elements-are-obtained}

For normalized trial states $\phi_i$ and a Hermitian operator $A$, the [generator-coordinate-inspired method (GCiM)](gcim.md) solves $Hf=ESf$ with $H_{ij}=\langle\phi_i|A|\phi_j\rangle$ and $S_{ij}=\langle\phi_i|\phi_j\rangle$. The basis fixes these ideal matrices. The measurement scheme determines the circuits, their shot cost and the uncertainty in the estimated entries. For the effect on the projected energy, see [Read the result](gcim_guide.md#inspect-numerical-diagnostics-and-error-bounds).

With exact readout, the simulator computes the entries without shot sampling, subject to numerical rounding. `FixedGCIM` uses supplied trial states, and [ADAPT](gcim_adapt.md) grows the basis from a reference state. Both obtain $H_{ij}$ and $S_{ij}$ once per basis pair. By default the simulator reduces the state of each pair to the offset-free Hamiltonian entry and the overlap entry as soon as it produces the state. Sampled FixedGCIM and ADAPT both measure them with grouped joint-state counts unless ADAPT's `acquisition=PencilAcquisition(...)` option selects termwise Hadamard tests. Every path then uses the shared generalized Hermitian eigensolver.

- **Off-diagonal pair, exact readout.** One joint preparation holds $\phi_i$ and $\phi_j$ on the two branches of an ancilla, with their relative phase. The pair computation applies the offset-free Hamiltonian $H_0$ once to the right branch with the grouped Pauli routine and contracts with the left branch. It computes the overlap directly from the two branches. The Hamiltonian entry's error combines preparation error, rounding in the grouped Pauli action and rounding in the complex dot product. The overlap entry has only preparation error and dot-product rounding.
- **Diagonal pair, exact readout.** One system preparation returns its raw squared norm as the obtained overlap. Assembling the pencil uses unit diagonal overlap under the normalized-basis convention. The raw obtained scalars and the padded coordinates remain recorded with the pair computation that produced them.
- **Sampled, grouped.** `shots=N` gives $N$ shots per measurement setting. A setting measures the system qubits in the common eigenbasis of one qubit-wise commuting group of Hamiltonian terms. On an off-diagonal pair it prepares the same joint state as the exact computation and also measures the ancilla, in the X basis for the real parts of the pair's matrix elements or in the Y basis for their imaginary parts. The ancilla outcome alone in the first group's settings gives the overlap. A group that supplies the overlap also records its overlap–Hamiltonian cross-moment, so the variance of the physical Hamiltonian includes the covariance of their shared shots. A diagonal pair prepares its state alone, with one system setting per group.
- **Sampled ADAPT, termwise.** For comparison with the grouped measurement, `acquisition=PencilAcquisition(matrix_measurement="termwise", pair_preparation="controlled")` measures the matrix elements with Hadamard tests. Each test controls both complete preparations and the Pauli term on the ancilla and therefore needs `pair_preparation="controlled"`. Each pair uses $N$ shots for every Hadamard test it needs, one test per Pauli term or overlap and per real or imaginary part. FixedGCIM measures grouped joint states only and raises `ValueError` for this option. ADAPT planning raises `ValueError` for this option together with shots and [bounded Ritz growth](gcim_adapt.md#bounded-ritz-growth).
- **Classical.** `execution="classical"` obtains $V^\dagger(A-cI)V$ and $V^\dagger V$ directly from the input, with $c=\operatorname{tr}(A)/d$, or the identity coefficient of a Pauli input. It removes $c$ from the Pauli table or from the stored diagonal before any matrix–vector product, and it performs no reference eigensolve or unnecessary Pauli conversion.

Exact quantum FixedGCIM and ADAPT therefore need a target that runs these pair computations, such as Aer's statevector target or NWQ-Sim's CPU/SV target. On other targets, use `shots=N` or `execution="classical"`. All paths share the projected analysis. Missing data for any real or imaginary part that the Plan measures leaves the pencil incomplete.

## ADAPT, joint states that control only the reference

Write $\phi_i=Q_iB|0\rangle$, where $B$ is the reference preparation, $B|0\rangle=|\phi_{\rm ref}\rangle$, $|0\rangle$ is the all-zero state of the system, the vacuum with no occupied spin orbital, and $Q_i$ is the generator chain of basis state $i$, the product of its generator exponentials in the order they act. The values of `pair_preparation` differ in which of these preparations an ADAPT joint state controls on the ancilla:

- `"prefix"`, the default, runs $B$, and the generators at equal angles that both chains start with, once without control. It controls the remaining generators of each chain on the ancilla.
- `"controlled"` controls both complete preparations.
- `"vacuum_reference"` and `"vacuum_restore"` control only $B$ and run every generator without control. They require that the exponential of every pool generator maps $|0\rangle$ to itself up to a known phase, so that $Q_i|0\rangle=e^{i\gamma_i}|0\rangle$ with the vacuum phase $\gamma_i$. They adapt the controlled reference preparation of [Yoshioka et al. (2025)](https://arxiv.org/abs/2407.14431v3), Fig. 1b and pp. 2–3, to generator chains.

`"vacuum_reference"` prepares the pair of the reference and a state $\phi_j$ with these gates, in order:

1. a Hadamard gate on the ancilla,
2. $B$ controlled on ancilla value 1,
3. $Q_j$,
4. $B$ controlled on ancilla value 0.

The zero branch keeps $|0\rangle$, with the phase $e^{i\gamma_j}$, until the second $B$ prepares the reference on it. Every other pair is prepared as under `"prefix"`.

`"vacuum_restore"` orders the two chains of each pair lexicographically by their `(pool index, angle)` items, as Python compares tuples. This order can reverse their basis order. Write $Q_L$ for the chain that comes first and $Q_R$ for the other, with the states $\phi_L$, $\phi_R$ and the vacuum phases $\gamma_L$, $\gamma_R$. `"vacuum_restore"` then applies these gates, in order:

1. the Hadamard gate,
2. $B$ controlled on 1,
3. $Q_R$,
4. $Q_L^\dagger$,
5. $B$ controlled on 0,
6. $Q_L$.

Under $Q_R$ and $Q_L^\dagger$ the zero branch stays at $|0\rangle$ and gains the phase $e^{i(\gamma_R-\gamma_L)}$. Then $B$ prepares the reference on it and $Q_L$ makes it $\phi_L$. The other branch holds $Q_L^\dagger\phi_R$ until the final $Q_L$ restores $\phi_R$. For this restoration, $Q_L^\dagger$ is the adjoint of the circuit already built for $Q_L$, its gates inverted in reverse order. When the tuple order reverses the basis order, the pair's entries of $H$ and $S$ are conjugated back to basis order.

Under `"vacuum_reference"` and `"vacuum_restore"`, phase gates on the ancilla, one per component of the vacuum phases, then give the other branch the phase that the zero branch gained, so that only a global phase remains. These phase gates act before any measurement basis change of the ancilla. Both values therefore prepare the same joint state as `"controlled"`, for complex and real-only measurement alike, with the same settings and shots, and $H$ and $S$ follow from it in the same way. Under real-only measurement every vacuum phase is zero and no phase gate is added, because a real generator has neither an identity term nor a term of only I and Z letters.

Without cancellations or qubit routing, a pair of the reference costs two controlled $B$ and one uncontrolled $Q_j$. A restored pair also applies $Q_L$ twice, once as its adjoint. A restored pair whose chains $Q_L$ and $Q_R$ hold $m_L$ and $m_R$ generators therefore runs $m_R+2m_L$ uncontrolled generator exponentials, even where `"prefix"` would run their shared leading generators once for both branches.

For example, with $g_0$ and $g_1$ the items of pool generators 0 and 1 at one angle, in the basis of the chains $()$, $(g_0)$, $(g_1)$ and $(g_0,g_1)$, the pair at basis positions 2 and 3, counted from 0, takes $(g_0,g_1)$ as $Q_L$ and $(g_1)$ as $Q_R$ and runs 5 exponentials.

`"vacuum_reference"` changes only the $b-1$ pairs of the reference in a basis of $b$ states. Whether controlling only $B$ costs less or adds less noise than controlling the generators depends on the circuits and the device. `ADAPTResult.pair_preparations` records the construction of each pair.

## ADAPT, pools that allow controlling only the reference

When the circuits run on a backend, with exact readout or with grouped shots, planning accepts `"vacuum_reference"` and `"vacuum_restore"` only when it shows that the exponential of every pool generator maps $|0\rangle$ to itself up to a phase. It shows this from the Pauli terms of every pool generator after the anti-Hermitian correction that [Generator pools](gcim_adapt.md#generator-pools) describes. The whole pool is checked, not only the generators a run selects.

[Yoshioka et al. (2025)](https://arxiv.org/abs/2407.14431v3) base their construction on particle-number conservation, which keeps $|0\rangle$ up to a phase because the vacuum is the only state with no particle. The library shows directly that the complete generator circuits it builds, including their rounded angles, keep $|0\rangle$ up to a phase. It does so with the vacuum rule at planning and with checks on each built circuit, both described below. The library reads no pool name or conservation label, so the rule decides for built-in and supplied pools alike.

**Vacuum rule.** A generator whose terms commute passes the vacuum rule when, for each coefficient magnitude and each nonempty set of X and Y positions, its terms with that magnitude and those positions cancel on $|0\rangle$.

For example, the two terms of $ic(XX+YY)$ map $|00\rangle$ to $|11\rangle$ with amplitudes $1$ and $-1$, so this generator passes, while $icX$ does not.

For a generator with commuting terms that passes, the vacuum phase comes from its identity term and its terms of only I and Z letters. A double excitation whose terms do not commute, which planning accepts only in the form the built-in pools build, passes with phase 0.

The vacuum rule is a sufficient condition, so a generator that fails it may still keep $|0\rangle$, and planning refuses the two vacuum values all the same. Every generator of the four built-in pools passes the vacuum rule with `n_spatial_orbitals` of 2, 3 and 4 and, for the pools that need an occupation-number reference, a half-filled one. With a failing generator, planning raises `ApplicabilityError` naming the first such generator by its pool index.

`"prefix"` and `"controlled"` control the generators and need no vacuum phase. The rule concerns the generators after $B$. Any reference preparation can serve as $B$. When $B$ is a supplied circuit, planning counts the synthesis of its controlled form against `max_products` and `max_bytes`, as for `"controlled"`.

Classical execution and a Plan that measures nothing prepare no joint state. For them both vacuum values are inactive, the vacuum rule is not required and the request is kept.

**Checks on each built circuit.** The vacuum phase itself is read from each generator circuit when a [query](gcim_adapt.md#adaptive-generator-coordinates) builds it. Before the query runs, the library checks these conditions:

- The angles and global phases of its generator circuits are finite.
- Half of each rotation angle of a term of only I and Z letters, which enters the vacuum phase, is exactly a binary64 number.
- Under `"vacuum_restore"`, the adjoints can be formed from the existing circuit definitions.

A query that fails these checks raises `ApplicabilityError` before it is measured, and the data already obtained stay in the [Run](../glossary.md#run).

FixedGCIM and QFD have no generator chain from which planning reads a vacuum phase. A FixedGCIM basis state is one supplied preparation. QFD records and computes no vacuum phase for its time-evolution step. Both methods therefore raise `ApplicabilityError` for both vacuum values when the circuits run on a backend, with exact readout or with shots, unless the Plan measures nothing. For these two methods, the Plan measures nothing when $A$ is a multiple of the identity.

The upper bound on appended circuit instructions that ADAPT checks before any query ([ADAPT queries](gcim_guide.md#adapt-queries)) includes the adjoint circuits and phase gates of these constructions. This bound counts instructions, not the [native two-qubit depth](../ibm.md#native-two-qubit-depth) that `max_2q_depth` limits for each submitted circuit.

## Sampled, real-only

With shots, the default `acquisition=PencilAcquisition(quadratures="auto")` of FixedGCIM and ADAPT leaves out the ancilla Y settings and the imaginary Hadamard tests of the off-diagonal pairs when the library proves that $A$ and every state the method can prepare are real in the computational basis, so that $H$ and $S$ are real. The library proves this from the form of the supplied inputs, without forming any state. The unmeasured imaginary parts are then recorded as exact zeros. The proof concerns the ideal states. On a noisy device, real-only measurement does not show that the imaginary parts are zero.

The proof needs all of the following:

- Every nonzero Pauli coefficient of $A$ is real, and its Pauli word contains an even number of Y letters.
- Every FixedGCIM basis state, and the ADAPT reference, is an occupation-number state, a tensor product of one-qubit states or a vector. The supplied amplitudes of the last two all have zero imaginary part.
- For ADAPT, every pool generator has purely imaginary Pauli coefficients on words with an odd number of Y letters, so that each exponential $\exp(\theta A_j)$ at a real angle $\theta$ is a real matrix.

A supplied circuit never meets these conditions. ADAPT measures $A$ after its `pauli_cutoff` has removed the Pauli terms whose coefficients have magnitude at or below the cutoff. Its proof therefore says nothing about imaginary parts that those terms contribute.

`quadratures="complex"` measures both parts. `quadratures="real"` makes planning raise `ApplicabilityError` when the proof fails. `plan.reconstruction.acquisition` records the choice in `quadratures` and the first input that failed the proof in `reason`. Exact readout and classical execution compute both parts whatever `quadratures` requests. A Plan that measures nothing makes no proof, keeps the request unused and raises no error for `"real"`. FixedGCIM, QFD and ADAPT measure nothing when $A$ is a multiple of the identity.

## Identity offset in the projected solve

For $A=cI+A_0$, where $c$ is the identity coefficient, $I$ the identity and $A_0$ the remaining operator, the same overlap observations supply $H=cS+H_0$, with no separately measured identity term and no coordinate-identity substitution. The solve uses $H_0$ and adds $c$ to the Ritz values afterwards. `result.pencil` records $H$ ([Proposition 14](../mathematics.md#r14)). The reason is that a small overlap eigenvalue amplifies every perturbation of the matrices, and solving with $cS$ inside would put the offset into those perturbations.

On one fixed kept subspace, let $H_0$ and $S$ be the exact matrices, and let $\mu>0$ be the smallest eigenvalue of this $S$. If the solve uses the Hermitian matrices $H_0+\Delta H_0$ and $S+\Delta S$ on the same subspace, with $\delta_{H_0}=\lVert\Delta H_0\rVert_2$ and $\delta_S=\lVert\Delta S\rVert_2\lt\mu$, then for every nonzero coefficient vector $z$ the quotient $z^\dagger H_0z/z^\dagger Sz$ changes by at most

```math
\frac{\delta_{H_0}+\Lambda\delta_S}{\mu-\delta_S},\qquad \Lambda\ge\sup_z\left\lvert\frac{z^\dagger H_0z}{z^\dagger Sz}\right\rvert,
```

where an upper bound on $\lVert A_0\rVert_2$ is a valid $\Lambda$. The lowest Ritz values of the two pencils differ by at most the same amount. For $\delta_S\ge\mu$ the formula establishes nothing.

The relation has these limits:

- It does not cover directions that the overlap cutoff removes and does not show that a Ritz value is the ground energy.
- Rounding in the solve itself counts only through an actual backward-stability statement for these two perturbations. The dimensionless `projected_backward_error` cannot be added to this amount as an energy error.
- The library computes neither $\delta_{H_0}$ nor $\delta_S$, and a computed overlap eigenvalue is not automatically $\mu$. The relation is therefore conditional and gives no energy certificate.
- Knowing only that $\delta_{H_0}$ and $\delta_S$ are of order $u\lVert H_0\rVert$ and $u\lVert S\rVert$, for unit roundoff $u$, shows how $1/\mu$ amplifies them without giving a bound with a known constant.
- `overlap_noise`, an empirical diagnostic, is not a realized bound on $\delta_S$.

Like classical FixedGCIM, classical ADAPT removes the identity component $c=\operatorname{tr}(A)/d$ from the Pauli table or from the stored diagonal of a dense or sparse matrix before it projects, where $d$ is the original dimension of $A$. The solve adds $c$ back, so an identity offset of $A$ does not enter the rounding of the projected entries.

## Number of circuits and shots {#number-of-circuits-and-shots}

A complete pencil on $b$ basis states has $b(b+1)/2$ pairs $i\le j$, of which $b$ are diagonal. Quantum execution with exact readout uses one preparation per pair. ADAPT measures in each round only the pairs of basis states that no earlier round measured.

For $G$ nonempty qubit-wise commuting groups, grouped measurement uses $G$ settings on each diagonal pair and $2G$ on each off-diagonal pair, $b^2G$ in total, each with `shots` shots. Real-only measurement halves only the off-diagonal settings, to $b(b+1)G/2$ in total.

For example, three basis states with $G=2$ need 12 settings under real-only measurement and 18 otherwise.

Termwise measurement uses one Hadamard test per scalar matrix element, counted before any pair or setting expansion. For $M$ pairs, $D$ of them diagonal, and $L$ nonidentity Pauli terms, the number of these elements is $2(M-D)(1+L)+DL$ with both parts measured, because an off-diagonal pair needs the real and imaginary parts of the overlap and of every term, while a diagonal pair needs only the real part of each term. Real-only measurement gives $(M-D)(1+L)+DL$. For a complete pencil the two counts are $b^2L+b(b-1)$ and $bL+b(b-1)(L+1)/2$ (`pencil.py::matrix_element_count`).

## Pilot and main shot allocation {#pilot-and-main-shot-allocation}

`FixedGCIM(sampling=PencilSampling(total_shots=12000, pilot_fraction=.2))` replaces `shots=N` with a budget of `total_shots` shots that two stages share. `QFD(sampling=...)` does the same for its basis of evolved states. Both `total_shots` and `pilot_fraction` are required. The basis, the grouped settings and their circuits, and the projected pencil and its solve are those of `shots=`. Only the number of shots of each setting changes.

The two stages run in this order:

1. A pilot stage measures every setting with uniform shots.
2. The solve of the pilot pencil decides the main-stage shots of every setting once.
3. The main stage then measures every setting again with fresh shots.

Only the main-stage measurements form the final $H$ and $S$, and with them `result.eigenvalue` and `result.pencil`. The pilot measurements stay in the Run, and the pilot shots count toward the Run's shot total and cost like the main ones.

### How the shot budget is divided

For a pencil with $m>0$ settings and $B$ = `total_shots`, the pilot stage takes $B_p$ shots and the main stage the remaining $B-B_p$, where

```math
B_p=\min(B-2m,\max(2m,\lfloor fB\rfloor))
```

and $f$ is the exact rational value of the binary64 number `pilot_fraction`. Each stage can therefore give every setting at least two shots. One setting can request at most $2^{63}-1$ shots, the most that a counts readout holds, so FixedGCIM and QFD check at planning for a budget whose pilot or main stage exceeds $m(2^{63}-1)$ shots. ADAPT checks this limit after growth. For FixedGCIM and QFD, $m$ equals `len(plan.experiments)`, and planning states $m$ when it refuses a budget below $4m$.

The pilot gives every setting $\lfloor B_p/m\rfloor$ shots and the first $B_p-m\lfloor B_p/m\rfloor$ settings in the pencil's setting order one more. For FixedGCIM and QFD this is Plan order. ADAPT uses the grouped settings of its final basis, as described in [Pilot and main stages in ADAPT](#pilot-and-main-stages-in-adapt).

From the pilot pencil, solved at `overlap_cutoff`, the method estimates for each setting $s$ the per-shot variance $v_s$ of the first-order change that one shot of $s$ makes in the lowest Ritz value, including the covariance of the overlap and Hamiltonian parts of the same shots. For main-stage shot numbers $N_s$ that sum to $B-B_p$, a linear model at the pilot solution predicts the energy variance $\sum_sv_s/N_s$, and by Cauchy–Schwarz

```math
\sum_s\frac{v_s}{N_s}\ge\frac{\left(\sum_s\sqrt{v_s}\right)^2}{B-B_p},
```

with equality when $N_s$ is proportional to $\sqrt{v_s}$. With at least two shots per setting, the minimum over real-valued $N_s$ is at $N_s=\max(2,\sqrt{v_s/\lambda})$, with $\lambda>0$ chosen so that the $N_s$ sum to $B-B_p$.

The method rounds this solution deterministically to main-stage shot numbers, integers of at least two that spend $B-B_p$ exactly, in these steps:

1. Settings at the two-shot floor get two shots.
2. The others get their real-valued $N_s$ rounded down.
3. The remaining shots go one each to the settings above the floor where one more shot lowers the local variance $\sum_sv_s/N_s$ the most, with ties in setting order.

These integers need not give the smallest local variance over integer shot numbers. The allocation counts every shot at the same cost, whatever its circuit.

The allocation uses the coefficients and the offset-free Ritz values $e_0\le e_1$ of the pilot solve (`ProjectedPencil.offset_free_eigenvalues`). These are the shifted Ritz values of [Read the result](gcim_guide.md#inspect-numerical-diagnostics-and-error-bounds), which the solve computes from $H_0$ and $S$ before it adds $c$. For the same pilot measurements, in the same order and with the same budgets, changing only the identity coefficient $c$ of $A$ therefore leaves every main-stage shot number unchanged, provided every physical quantity that the pilot analysis forms stays valid and finite.

These quantities include the physical $H$ and Ritz values of the pilot pencil. They also include the variance of each entry of the physical Hamiltonian $H=H_0+cS$, formed before the pilot solve and computed as the `physical_h` field of a `SampledPairVariance` record that the allocation does not keep. That variance contains $c^2$ times the overlap variance, so it can stop being finite while $H$ and the Ritz values are still finite. If one of these quantities fails this condition, the allocation raises an error, which can come when the variances are formed, before a pilot pencil exists. The [Source and code map](gcim_guide.md#source-and-code-map) locates the derivation of $v_s$ and of the integer rounding.

### Fallback to uniform shots

The main stage takes the uniform split of $B-B_p$ instead, without another pilot, in the cases below. `fallback_reason` records the first of them that applies:

- `"pilot_solve_failed"`: the pilot solve fails.
- `"pilot_solution_nonfinite"`: a pilot Ritz value or coefficient is not finite.
- `"pilot_lowest_ritz_degenerate"`: the two lowest offset-free pilot Ritz values are equal.
- `"pilot_variance_unusable"`: a required $v_s$ is unavailable, not finite or negative.
- `"pilot_variances_all_zero"`: every $v_s$ is zero, which does not mean that the uncertainty is zero.

A pilot Ritz value outside the sampled enclosure of [Read the result](gcim_guide.md#inspect-numerical-diagnostics-and-error-bounds) is recorded with the pilot pencil and does not change the allocation. A failed measurement follows the Run's failure and resume rules instead.

### What the Result records

`result.shot_allocation` (`ShotAllocation`) records these items:

- the two stage budgets,
- the shots of every setting in the setting order of the pencil,
- the estimates $v_s$,
- the fallback reason,
- the predicted local variance $\sum_sv_s/N_s$,
- the rounded gap $e_1-e_0$ of the two lowest offset-free pilot Ritz values,
- the pilot pencil.

`print(result)` of a FixedGCIM or QFD Result summarizes the allocation in one line. A subclass of `FixedGCIM` or `QFD` whose `result_type` names a Result class of its own gets that class, with the fields its `analyze` fills, from a two-stage run, from the reopened Run and from `load_result` ([Optional hooks](../algorithm_protocol.md#optional-hooks)).

The decision is saved with the Run before the first main-stage measurement. Resuming or loading the Run and calling `result.analyze(overlap_cutoff=...)` use the saved decision, so a new cutoff changes only the main pencil. After an interrupted allocation, `run.resume(reanalyze=True)` uses the pilot data to decide the allocation and submits any missing main measurements. After an interrupted final analysis, the same call measures nothing. The retry reads only the saved measurements of the interrupted stage, so a measurement you submitted separately whose outcome is uncertain does not stop it and stays among the Run's costs.

### Accuracy of the allocation

The local variance describes the linear model at the pilot solution, and the gap describes the pilot solve. Neither is a confidence bound. The local variance leaves out the noise of the pilot estimates, a change of kept rank at the cutoff, near-degenerate Ritz values and device bias. No tolerance is applied to the gap, and a nonzero gap does not show that the lowest Ritz value is simple.

Given the pilot, the main-stage shot numbers are fixed, so the fresh main-stage measurements support the usual fixed-sample analysis of their moments. The lowest Ritz value of the main pencil is still a nonlinear estimate that is not shown to be unbiased. A nominal Gaussian interval around it is not shown to have exact coverage.

To compare with `shots=`, match total shots including the pilot. A pilot can lower the main-stage budget enough to change the kept rank, so the allocation alone does not show a more accurate eigenvalue at a fixed total budget.

The local variance can also understate the error by a large factor when the kept rank does not change. Only the first group's settings form an entry of $S$, and a small first-order sensitivity can leave those settings with few shots. The lowest Ritz value depends nonlinearly on $S$, which the linear model does not describe.

For example, take

```math
A=ZI+0.7\,IZ+0.4\,XX+0.25\,YY+0.3\,XZ-2\,II+0.2\,YX
```

with the normalized basis $(1,0,0,0.2)$, $(0,1,0.1i,0)$, $(0.1,0,1,0)$, which has 45 settings, and `PencilSampling(total_shots=60000, pilot_fraction=0.3)`. At seed 24, the first group's setting of the imaginary part of $S_{02}$, the only one that forms this entry, received 7 main-stage shots, out of 18 across all groups of that part. At seed 30 it received 3, out of 11. At both seeds the kept rank stayed 3 and the gap was about 1.5. The error of the lowest Ritz value was −0.719 at seed 24, against a predicted standard deviation $\sqrt{\sum_sv_s/N_s}$ of 0.031, and −0.346 at seed 30, against 0.038.

With the same total shots the allocation can lower the typical error and raise the large ones. These errors are relative to exact readout of the same basis, over 300 seeds. The intervals resample the two arms of each seed together.

| Input | Total shots | Pilot fraction | Allocation | RMS | Median | 99th percentile | Largest |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FixedGCIM input of the example | 60,000 | 0.3 | Uniform | 0.0413 | 0.0274 | 0.109 | 0.153 |
| FixedGCIM input of the example | 60,000 | 0.3 | `PencilSampling` | 0.0867 | 0.0236 | 0.347 | 0.902 |
| FixedGCIM input of the example | 12,000 | 0.2 | Uniform | 0.106 | 0.0786 | 0.250 | 0.335 |
| FixedGCIM input of the example | 12,000 | 0.2 | `PencilSampling` | 0.171 | 0.0573 | 0.654 | 0.820 |
| QFD on the same $A$ | 60,000 | 0.3 | Uniform | 0.542 | 0.186 | 2.41 | 3.22 |
| QFD on the same $A$ | 60,000 | 0.3 | `PencilSampling` | 3.07 | 0.170 | 8.86 | 33.5 |

| Input | Total shots | Pilot fraction | RMS ratio [95%] | Median ratio [95%] |
| --- | --- | --- | --- | --- |
| FixedGCIM input of the example | 60,000 | 0.3 | 2.10 [1.16, 3.04] | 0.86 [0.74, 1.05] |
| FixedGCIM input of the example | 12,000 | 0.2 | 1.61 [1.32, 1.90] | 0.73 [0.61, 0.93] |
| QFD on the same $A$ | 60,000 | 0.3 | 5.65 [1.77, 9.00] | 0.91 [0.73, 1.10] |

At 12,000 shots the median error is 27% lower and the RMS 61% larger. At this total the errors stayed within twice the predicted standard deviation in 82% of the seeds, and at 60,000 shots in 87%. On H2 and H4 the intervals of the RMS ratio include one, for QFD 4.86 [0.65, 10.0] on H2 and 0.58 [0.17, 2.85] on H4, the latter over 40 seeds. The median error of H2 QFD is 40% larger, 1.40 [1.15, 1.82]. These comparisons are finite samples of heavy tails on a few inputs, each with one pilot fraction, so they recommend neither allocation ([Measured evidence](gcim_guide.md#measured-evidence)). `result.assess(absolute_tolerance=0.05)` stayed `INCONCLUSIVE` on all 300 seeds of each comparison in these tables.

### Planning checks for FixedGCIM and QFD

For FixedGCIM and QFD with `PencilSampling`, planning requires at least $4m$ shots, two pilot and two main shots per setting. Every complete grouped measurement needs at least one populated histogram bin per setting. FixedGCIM and QFD check `max_analysis_work` and `max_bytes` at planning using this minimum. Before each new batch, the Run updates the minimum using the bins already received for that stage. The pilot and main stages have separate analysis costs. Each analysis checks the actual number of bins before decoding. If the analysis exceeds a limit, the Run keeps the counts. A job already sent can contain several settings. The Run collects all of them before stopping. Increasing a Method limit requires a new Plan and new measurements.

Before the first pilot circuit is prepared, the Run's `ExecutionLimits` must also leave room for $2m$ more circuit preparations and $2m$ more circuit runs, each counted against `max_total_circuits`, and for $B$ more shots within `max_total_shots`.

The counts of the planned circuit description in `nwqlib.estimate(plan)`, such as its settings, shots, CX gates and depth, are unavailable, because every setting is measured in a pilot stage and again in a main stage whose shots the pilot decides. Only counts that are exactly zero and the qubit and register widths keep a value. They give the reason that `plan.method.query_catalog_reason()` returns. One setting is counted without preparing it by binding its stage, 0 for the pilot and 1 for the main stage, and its shots, as for [Lanczos](lanczos_guide.md#allocate-shots-by-sensitivity): `nwqlib.resources.estimate(plan.resolve(name, bindings=(Binding(parameter="stage", value=0), Binding(parameter="shots", value=10))).selected_construction(plan))`, with `Binding` from `nwqlib.ir` and `name` the name of a setting in `plan.experiments`.

A FixedGCIM or QFD Plan with `sampling` has no single number of shots per setting, so `plan.shots` is `None`. Its [requested shots](../resources.md#requested-shots-of-a-plan), which `print(plan)` shows and `nwqlib.estimate(plan)` keeps, are the budget $B$ over $2m$ measurement visits when $m>0$, with a pilot stage of $B_p$ shots and a main stage of $B-B_p$ shots. When $A$ is a multiple of the identity, $m=0$ and the Plan requests no shots and no visits, whatever $B$. `result.shot_allocation` holds the shots of every setting after the run.

For FixedGCIM and QFD, when $A$ is a multiple of the identity, no setting is measured, both stages have zero shots, `effective_fraction` is `"not_applicable"` and the eigenvalue is the identity coefficient. FixedGCIM and QFD planning refuses `sampling` together with `shots=` or with `execution="classical"`. For these two methods, `prepare(plan, settings="all")` is refused too, because the main-stage shots depend on the pilot. `prepare(plan)` prepares the next setting.

For a second estimate, choose a [main-stage measurement](../run_archives.md#additional-measurements) from `result.data.observations.chunks` after `result = run.wait()`. With that measurement as `source`, `extra = run.measure_extra(source, shots=100)` requests 100 more shots in the same Run. `combined = run.analyze(additional=[extra])` includes that table in a new analysis. The pilot, the allocation and the original Result stay unchanged. For example, if the original setting returned 900 shots and the extra table returned 100, the weights in the mean are 0.9 and 0.1. Both measurements count against the Run limits. For fixed shots without `PencilSampling`, `run.measure_extra(source)` repeats the setting's original request.

Each analysis checks `max_analysis_work` and `max_bytes` for the tables it uses, including their actual numbers of bins. An extra measurement can therefore fit the shot budget while the new analysis exceeds its limit. You can still read the original Result and the extra counts. The variance and covariance formulas for independent repeats require fresh samples and a choice of tables and sample sizes independent of the outcomes being analyzed.

### Pilot and main stages in ADAPT

`ADAPT(sampling=PencilSampling(total_shots=B, pilot_fraction=f))` keeps `shots=N` for every circuit that grows the basis and adds the pilot and main stages of `PencilSampling` once growth has stopped. The stages measure the basis that growth ended with again, with the separate budget $B$. For ADAPT, $m$ is the number of grouped settings of that basis, counted as in [Number of circuits and shots](#number-of-circuits-and-shots). This number depends on the basis, not only on $A$. The settings are ordered by the pairs $i\le j$ of basis states, row by row, then by quadrature and group. `result.group_moments` lists the main-stage records in the same order.

When $m>0$ and both stages complete, the Run spends $B$ shots in addition to those of the growth. A Run that ends during the stages counts the shots already submitted, up to $B$ stage shots. A basis with $m=0$ adds no shots.

After a successful main stage, `result.stop_reason` remains the reason that ended growth. After the main stage, only its measurements form `result.eigenvalue`, `result.pencil` and `result.group_moments`, while `result.history` keeps the analyses of the growth. `result.shot_allocation` records the decision, and the measurements of the growth and of the pilot stay in the Run. The allocation reads the Run's own pilot measurement of each setting, and the main pencil the Run's own main-stage measurement. A measurement of a stage setting that code submits and collects itself stays in the Run and changes neither, in whatever order it was collected ([Settings submitted directly](../run_archives.md#settings-submitted-directly)).

The main-stage measurements are new, but the growth chose the basis from the earlier measurements, so the estimate is conditional on that basis. Without `sampling`, a run with shots takes the eigenvalue from the same measurements that chose the basis, with the default growth and with `BoundedRitzGrowth`. Selecting from those measurements can bias the value low, and the `population` field of `result.overlap_noise` reports these measurements as `"adaptive_reuse"`. `sampling` removes that reuse. Removing it does not guarantee a smaller error, and the limits of the local variance in [Accuracy of the allocation](#accuracy-of-the-allocation) apply to its main stage.

`print(plan)` of a quantum ADAPT Plan shows `requested_shots=unknown`, because the outcomes decide the number of growth queries. With exact readout the Plan requests exactly zero shots in visits whose number the growth decides, and its first line reads `readout=exact simulator, requested_shots=0, visits=unknown`. For an operator that is a multiple of the identity, and under the default growth for an operator whose `pauli_cutoff` leaves only its identity term, the requested shots and visits are zero and `shots_per_point` reads `not applicable`, because the run measures nothing. Bounded Ritz growth still measures the overlaps of its candidate chains for such a truncated operator when its basis can grow beyond the reference, so its counts stay unknown. With `max_basis_size=1` it measures nothing either. Without `sampling`, `shots_per_point` gives the `N` shots of each growth query. With `sampling` it is unknown, because the final pilot observations decide the final main-stage shots, and a growth stage line and a final stage line follow. `plan.measurements.stages[0].shots_per_point` then gives the `N` shots of each growth query, and the final line gives the budget $B$, conditional on the final basis having a setting to measure. `print(result)` shows no allocation line. `prepare(plan)` prepares the first query of the growth, if there is one, and never a stage setting.

The stages follow every scientific stop of the growth, `invalid_sampled_evidence` included. The main stage can still end without an eigenvalue, for example when its solve fails. The Run ends without completing the stages in these cases:

- **Refused circuit or cancellation.** A circuit that `max_2q_depth` refuses, or a cancellation with `run.cancel()`, ends the Run without the remaining stages. The Result then reports the last pencil that the growth solved, if there is one, together with the decision if it was made. The Run counts every shot already submitted, those of an unfinished stage included.
- **No projected analysis started.** If no projected analysis has started, as when a circuit needed for the first pencil is refused, `result.eigenvalue` is None and `result.analysis_attempts` is 0.
- **Cancellation during the stages.** A cancellation during the stages returns at once a Result built from the measurements that the Run had collected, without waiting for a submitted stage job. For such a job, data that the Run has retrieved and saved can be read with `run.completed_observation(attempt)`, including data obtained by a later explicit refresh. These data are not added to that Result. Once the Result exists, `run.resume()` returns without asking the backend about its jobs again, so a job that completes later enters neither the Run nor the Result by itself.

### Planning checks for ADAPT

For ADAPT, planning checks how `sampling` combines with the other options:

- With `execution="classical"`, planning refuses `sampling`.
- When the Plan measures anything, ADAPT supports `sampling` with a positive `shots=` and the default grouped measurement. Planning refuses `sampling` with `shots=None` or with `matrix_measurement="termwise"`.
- A quantum Plan that measures nothing, such as the default growth for a multiple of the identity or for an operator whose `pauli_cutoff` leaves only its identity term, accepts `sampling` with `shots=None` or termwise measurement. It runs no stage and records zero pilot and main shots.
- With `BoundedRitzGrowth` and a positive `shots=`, planning refuses `matrix_measurement="termwise"` even for such a Plan, because bounded growth chooses its extensions from grouped overlap moments.

Before requesting more grouped measurements during growth or either final stage, ADAPT checks the current basis against `max_products` and `max_bytes`. It counts the bins of existing measurements and one bin for each missing setting. It checks the actual bins before decoding.

During growth each measurement uses `shots` shots. When growth stops, the selected basis fixes the number $m$ of final settings. Each needs two pilot and two main shots. If `total_shots` is below $4m$, the Result reports `insufficient_final_shots`. Any energy it reports comes from growth. The Run has spent no pilot or main shots. A different `total_shots` requires a new Plan.

For example, a real pencil with five measurement groups has five settings for the reference alone. Adding a second basis state gives three pairs per group, hence 15 settings. A budget of 40 final shots covers the first case. The second needs at least 60.

Before the pilot, the Run checks the $2m$ preparations, $2m$ circuit runs and $B$ shots against the remaining execution limits. You can extend a Run limit with `run.extend_limits(...)` and continue with `run.resume()`. The Run checks each pilot request and whether the main-stage total fits the backend’s shot range across all settings. After the pilot, it checks each main allocation. If the backend cannot accept those shots, choose a compatible backend configuration or a new Plan.

Before decoding each grouped measurement, ADAPT uses the actual histogram sizes to check the analysis against `max_products` and `max_bytes`. The Run keeps the measurements even if this analysis exceeds a limit. An explicit Method limit belongs to the Plan.

## When the overlap matrix is refused {#when-the-overlap-matrix-is-refused}

A valid rank-deficient trial space is distinguished from an invalid deterministic overlap matrix. The solve refuses a deterministic overlap matrix only when an overlap eigenvalue lies below minus the sum of two terms, the derived error of the matrix entries and the eigensolver roundoff. For a sampled overlap, the projected problem is instead solved on the span of overlap eigenvectors whose eigenvalues are strictly greater than the positive `overlap_cutoff`. The solve does not reject a sampled overlap matrix on the ground that other overlap eigenvalues are negative ([canonical orthogonalization](gcim_guide.md#source-and-code-map)).

The entry error is as follows, with unit roundoff $u=2^{-53}$ and $\gamma_n=nu/(1-nu)$ ([Higham (2002)](https://doi.org/10.1137/1.9780898718027), Lemma 3.1).

- **Classical entries.** The error comes from the inner products of length $d$, $\sqrt2\,\gamma_{2d}\operatorname{tr}(S)$ to first order.
- **Quantum FixedGCIM and ADAPT with exact readout.** The error is the largest row sum of the off-diagonal overlap entry bounds, each from the saved-state error (`saved_state_error`) of its own pair's preparation record ([Engineering constants](../ENGINEERING_CONSTANTS.md)). Only off-diagonal overlap bounds enter this error. An unresolved preparation record leaves the bound unavailable, and the solve then allows no input error beyond its own roundoff.

With exact readout, FixedGCIM pairs use X gates in the circuit for the ancilla flips. Their preparation records supply a first-order state-error budget when the executed circuit operations and parameters satisfy the backend's roundoff model. The pair computation accounts for the classical contractions. Supplied matrix gates are synthesized when controlled for off-diagonal pairs, whose finite bounds assume the library's exact-to-rounding synthesis convention. An uncontrolled matrix in a diagonal pair can leave that pair's bound unavailable. Unresolved [roundoff exclusions](../glossary.md#roundoff-exclusion) of gate parameters, such as an excessive U-gate phase sum, can also leave off-diagonal bounds unavailable.
