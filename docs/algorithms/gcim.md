# GCiM

Use `FixedGCIM` when you have trial states and want the lowest energy in their span, and `ADAPT` when you have a reference state and a generator pool, such as the spin-adapted fermionic pool for [chemistry](#chemistry-inputs-and-reference-energies), and want the basis chosen for you. [Chebyshev Lanczos](lanczos.md) instead builds its trial space from one initial state and powers of the operator, and [QPE](qpe.md) estimates an eigenphase or energy from controlled time evolution of a prepared state.

<a id="gcim-and-adapt"></a>GCiM, the generator-coordinate-inspired method, computes the smallest eigenvalue of the projected generalized eigenproblem $Hf=ESf$, where $E$ is the projected eigenvalue, $f$ its coefficient vector, $H_{ij}=\langle\phi_i|A|\phi_j\rangle$ and $S_{ij}=\langle\phi_i|\phi_j\rangle$ for normalized basis states $\phi_i$ and the Hermitian operator $A$. This eigenproblem is the projected Hill–Wheeler equation of [Zheng et al. (2023)](https://arxiv.org/abs/2212.09205v1), Eq. (13). `result.eigenvalue` is the smallest projected value after the overlap directions whose eigenvalues are at or below a cutoff are removed, and it does not establish the full-space ground energy.

`FixedGCIM` uses basis states you supply. `ADAPT` grows the basis from a reference state and a pool of anti-Hermitian generators. By default it adds in each round the unselected generator $A_j$ with the largest absolute gradient $\langle[A,A_j]\rangle$ on the current product state ([Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3), main text p. 4 and Methods p. 9). Here the product state after $k$ selections is

```math
|\chi_k\rangle=\exp(\theta_k A_{j_k})\cdots\exp(\theta_1 A_{j_1})|\phi_{\rm ref}\rangle
```

where $|\phi_{\rm ref}\rangle$ is the normalized reference, $j_1,\ldots,j_k$ are the selected pool indices in order and $\theta_\ell$ is the real angle of the $\ell$th selected generator.

```python
from nwqlib import Eigenproblem, solve
from nwqlib.algorithms.gcim import FixedGCIM

problem = Eigenproblem(A=[[1, 0], [0, -1]])
result = solve(problem, method=FixedGCIM(basis=([1, 1], [1, 1j])), seed=7)
print(result.eigenvalue)
```

```text
-0.9999999999999983
```

The two basis states span the whole two-dimensional space, so the projected value is the lowest eigenvalue $-1$ of $A=\operatorname{diag}(1,-1)$, up to roundoff. Replace `A` and the basis columns to treat your own operator. The eigenvalue notebook (`examples/gcim_lanczos_qpe_eigenvalue_intro.ipynb`) applies ADAPT-GCiM to a stretched H4 chain and compares Lanczos and quantum complex exponential least-squares (QCELS) on the same problem. The [API](../api/algorithms/gcim.md) lists every option.

## Inputs and matrix access {#matrix-access-and-repeated-basis-inputs}

`Eigenproblem` holds the Hermitian operator. `FixedGCIM` holds the basis columns and uses each one normalized, and `ADAPT` holds the reference state, the generator pool and the stopping controls. Each supplied column is read in the original coordinates of $A$. In classical execution, FixedGCIM keeps dense, CSR and CSC inputs and all basis columns in their original dimension. In quantum execution, the conversions of dense and sparse inputs fill any added diagonal entries with $\operatorname{tr}(A)/d$, where $d$ is the original dimension of $A$.

Quantum FixedGCIM and ADAPT use the same `input_conversion="auto"|"dense_pauli"` option as [Lanczos](lanczos.md#choose-input-access-and-understand-its-cost). Automatic conversion accepts only explicit dense matrices of original dimension at most 16. This limit does not apply to compact Pauli inputs. Choose `dense_pauli` explicitly for a sparse matrix in quantum execution or for a sparse custom ADAPT generator. For example, a finite custom generator is accepted under the same byte limit in `ADAPT(initial_state=[1, 1], pool=(csr_matrix([[0., 1.], [-1., 0.]]),), input_conversion="dense_pauli")`.

Classical ADAPT applies a sparse Hamiltonian in sparse form and never converts it to a dense matrix. When the original Hamiltonian dimension $d$ is not a power of two, classical ADAPT pads the matrix to the next power of two with dummy diagonal entries $\operatorname{tr}(A)/d$, keeps CSR and CSC input sparse, and zero-pads the reference state.

A [`Plan`](../glossary.md#plan) is the construction and its costs, computed before any circuit exists. During planning, a quantum ADAPT Plan counts the exact synthesis of the dense unitaries of a supplied reference circuit, and Qiskit's control of them in the Hadamard-test and joint-state circuits, against `max_products` and `max_bytes` ([exact synthesis](../development/dense_synthesis.md#admission-of-the-exact-synthesis)).

Within one classical evaluation, a state object that appears more than once in the basis has its vector and `(A-cI)@vector` computed once and shared. Distinct state objects are not merged, even when they agree in shape, declared name or circuit. Saving and loading keep this sharing. The known preparation products are counted against the projected-work limit before any state is computed. The simulation work of a custom circuit whose cost the library cannot count remains unknown.

## Read the result {#inspect-numerical-diagnostics-and-error-bounds}

`result.eigenvalue` is the smallest obtained projected value and does not establish the full-space ground energy. `result.analyze(overlap_cutoff=...)` uses the same $H$ and $S$ with a new absolute cutoff, whose default is `1e-12`. `print(result)` of a FixedGCIM Result shows the cutoff and the kept rank of its completed solve. With shots, a FixedGCIM Result solves its saved group moments again without decoding the counts ([Settings that `analyze` accepts](../saved_evidence.md#settings-that-analyze-accepts)). `overlap_cutoff` is the only reanalysis option of FixedGCIM and ADAPT, and an option of another name is refused.

`result.pencil` contains the complex overlap matrix, the projected Hamiltonian, the kept spectrum and the numerical diagnostics below. Both matrices hold the obtained upper-triangle entries, completed by complex conjugation, except that quantum execution sets every diagonal overlap entry to one under the normalized-basis convention. In classical execution, FixedGCIM first averages its two independently computed triangles. No diagonal jitter or positive-semidefinite repair is applied. These fields describe the projected problem and can be examined after loading a saved [Result](../glossary.md#result), without obtaining its matrix elements again.

| Field | Meaning |
| --- | --- |
| `overlap_eigenvalues` | Full spectrum of the overlap matrix before the cutoff. |
| `overlap_cutoff` | Absolute cutoff. |
| `kept_rank` | Number of positive directions used in the solve. |
| `eigenvalues` | Ascending Ritz values of the kept subspace. |
| `offset_free_eigenvalues` | The lowest one or two Ritz values of the kept subspace as the solve computed them from $H_0$ and $S$, before $c$ is added back. It is empty when the solve failed. |
| `overlap_condition_number` | Largest divided by smallest overlap eigenvalue among the directions above the cutoff. |
| `projected_residual` | Computed $\lVert Hf-ESf\rVert_2$ for the lowest returned projected eigenpair, evaluated on the shifted pencil as $\lVert H_0f-(E-c)Sf\rVert_2$, which gives the same value in exact arithmetic. |
| `projected_backward_error` | Computed residual divided by $(\lVert H\rVert_F+\lvert E\rvert\,\lVert S\rVert_F)\lVert f\rVert_2$, with the physical $H=H_0+cS$ and $E$. |
| `overlap_normalization_error` | Computed $\lvert f^\dagger Sf-1\rvert$ for the lowest returned coefficient vector. |

Here $H$ and $S$ are the projected matrices, $f$ is the corresponding coefficient vector and $c$ is the identity coefficient in $A=cI+A_0$, so $H_0=H-cS$. The expression $E-c$ denotes the shifted Ritz value computed before $c$ is added back. $\lVert\cdot\rVert_2$ is the Euclidean vector norm and $\lVert\cdot\rVert_F$ the Frobenius matrix norm.

The first one or two `eigenvalues` are the `offset_free_eigenvalues` plus $c$, rounded once each, so two Ritz values that round to the same physical value stay distinct in `offset_free_eigenvalues`. [Pilot and main shot allocation](#pilot-and-main-shot-allocation) and the score of [bounded Ritz growth](#bounded-ritz-growth) use these offset-free values.

`projected_backward_error` is dimensionless and unchanged by a rescaled energy unit, but adding an identity term to the operator changes it. Lanczos states its value on a normalized pencil instead ([Projected quantities](../verification.md#projected-quantities)). The reported value is zero when the computed residual is zero, and None when the denominator or the quotient is not a finite positive binary64 number.

The diagnostics are floating-point evaluations. Their sizes help explain the solve and its conditioning, but they do not by themselves bound trial-space approximation or full-space ground-energy error. A zero Hermiticity defect in a matrix assembled by conjugate completion describes that representation, not an independent validation of its obtained entries. [Projected verification](../verification.md#projected-quantities) reports chosen saved diagnostics as numerical [error evidence](../glossary.md#error-evidence) attached to the Result, without obtaining the entries again or running another eigensolve.

### Sampled Ritz enclosure diagnostic

For sampled quantum FixedGCIM and ADAPT, the current pencil also records these fields:

- `sampled_enclosure` is the spectral enclosure from the Pauli L1 norm of the processed operator.
- `sampled_enclosure_violation` is the Ritz estimate's distance outside that enclosure.
- `sampled_enclosure_passed` records whether that distance lies within the relative window of the numerical comparison.
- `sampled_enclosure_rtol` is that window.

A noisy pencil need not obey the exact operator's Rayleigh–Ritz enclosure even when its own eigensolve has small backward error. These fields form a physical plausibility diagnostic, not a joint sampling bound, a proven accuracy bound or a ground-state test. The raw estimate is kept, and no clipping, resampling or additional full-space eigensolve is performed. An enclosure that is not representable stays unavailable.

The summary describes the current pencil's enclosure diagnostic, including after cutoff reanalysis. Solver failure and ADAPT's stop reason remain separate from this diagnostic. An enclosure excursion does not change generator selection, stopping or previous-energy updates.

### Error bounds and assessment

A numerical error bound must identify both the quantity it bounds and its assumptions.

For example, if $S$ is exactly the identity and two Hermitian projected Hamiltonians have a justified difference bound $\lVert\hat H-H_\star\rVert_F\le\delta$, their minimum eigenvalues differ by at most $\delta$ by the [Hermitian eigenvalue perturbation bound](https://nhigham.com/2021/03/09/eigenvalue-inequalities-for-hermitian-matrices/). This bounds the matrix-perturbation contribution to the projected energy. It does not include error in the subsequent eigensolve or error from the chosen trial space. With a perturbed or ill-conditioned $S$, a bound on $H$ alone is insufficient.

FixedGCIM's default total-error model declares six unresolved sources (`native_preparation`, `native_simulation`, `sampling`, `projected_solve`, `ground_identification` and `physical_model`). Its analysis does not automatically produce the corresponding physical-output error bounds. The default total `result.assess(absolute_tolerance=...)` therefore remains `INCONCLUSIVE` even for a full trial basis. Additional compatible error evidence passed as `facts=` can supply established bounds, but a reference energy alone does not fill the missing contributions. The absolute-error criterion does not require a known ground energy. [Limitations and open work](../ROADMAP.md#gcim-physical-output-error-bounds-and-automatic-assessment) tracks the work on these bounds.

### Size of the sampling noise in the overlap {#overlap-noise}

For a sampled FixedGCIM, quantum filter diagonalization (QFD) or ADAPT result, `result.overlap_noise` returns an [`OverlapNoiseEstimate`](../api/algorithms/gcim.md#nwqlib.algorithms.gcim.fixed_basis.OverlapNoiseEstimate), an empirical size of the sampling noise in $S$. It reads the saved `group_moments` and `sampled_pair_variances` and needs no new measurement. Compare its `frobenius_rms` with `result.pencil.overlap_eigenvalues`, because an overlap direction whose eigenvalue lies below that value may be dominated by noise. To cut at this size, pass a positive `frobenius_rms` to `result.analyze(overlap_cutoff=...)`, which is a tradeoff and not a repair, because discarding a real direction adds bias. The value is 0 for the `"algebraic"` status, and with `status="available"` when every measured quadrature has an observed variance of 0 (`observed_zero_quadratures`). Zero observed variance does not show that the noise is zero, and `analyze` refuses a cutoff of 0, so for such a Result keep the Method's cutoff or choose a positive one.

#### How the size is computed

For $N$ shots of one [setting](../glossary.md#setting) with ancilla mean $m$, $V=(1-m^2)/(N-1)$ is the unbiased estimate of the variance of that sample mean when the shots are independent and share one expected ancilla value, that is, for independent and identically distributed $\pm1$ outcomes. Independence alone is not enough, since two independent shots, one that always gives $+1$ and one that always gives $-1$, have a sample mean of 0 with variance 0 while $V=1$. $V$ is unavailable at $N=1$. Independent repeats of a setting are pooled as $\sum_aw_a^2V_a$ with $w_a=N_a/\sum_bN_b$. Two copies of the same data would contribute $(w_1+w_2)^2V$ rather than $(w_1^2+w_2^2)V$, and a simulator with a fixed sampler seed, such as Aer, returns the same draws for the same seed. FixedGCIM, QFD and ADAPT therefore check for reuse of a fixed sampling stream before submitting a circuit. ADAPT reuses its own measurements during growth. A separate measurement of the same query does not increase the sample size of its estimate ([Settings submitted directly](../run_archives.md#settings-submitted-directly)). With $V_{ij,q}$ the pooled value for the measured [quadrature](../glossary.md#quadrature) $q$ of the entry at $i<j$, `frobenius_rms` is

```math
\sigma_F=\sqrt{2\sum_{i\lt j}\sum_qV_{ij,q}}.
```

The diagonal of $S$ is algebraically one, and each entry above it also fills its conjugate entry below, which gives the factor 2 in

```math
\mathbb E\lVert\hat S-S\rVert_F^2=2\sum_{i\lt j}\left(\operatorname{Var}\operatorname{Re}\hat S_{ij}+\operatorname{Var}\operatorname{Im}\hat S_{ij}\right)+\lVert\operatorname{Bias}\rVert_F^2.
```

This identity has no cross terms between entries, so it needs no independence between pairs. $\sigma_F$ leaves out the bias term. The square root of an estimated variance is not an unbiased RMS. $\sigma_F$ is also not a bound on the perturbation of one run, a confidence interval for the energy or an accuracy statement.

#### Fields of the estimate

| Field | Meaning |
| --- | --- |
| `status` | One of the four values listed below the table. |
| `population` | The measurements to which the estimate refers, or `None` in the cases below. |
| `measured_quadratures` | Off-diagonal quadratures that were measured, decided by the settings rather than by the mean, so a measured mean of exactly 0 counts. |
| `structural_zero_quadratures` | Imaginary quadratures of measured pairs that a real-only Plan does not measure. It is 0 on a Plan that measures both parts, where an imaginary setting with no data yet is pending. |
| `observed_zero_quadratures` | Measured quadratures whose estimated variance is 0, for example when every shot gives $m=\pm1$, also before the pencil is complete. This does not show that the true variance is 0, so a small value at few shots can understate the noise. |
| `minimum_shots` | Fewest pooled shots of a measured quadrature. |
| `maximum_shots` | Most pooled shots of a measured quadrature. |

`status` takes one of these values:

- `"available"` when `frobenius_rms` is computed.
- `"algebraic"` for a one-dimensional pencil, whose overlap has no measured entry, with value 0.
- `"unavailable"` when a measured entry has no variance estimate or the data are incomplete, with `reason`.
- `"not_applicable"` when no overlap was sampled, as for exact readout (without shot sampling, subject to numerical rounding) or classical execution.

`population` is `None` when the estimate does not apply. In ADAPT it is also `None` if the Run has yet to solve a pencil or if the pencil needs no measured entry. For example, growth can measure and reject a candidate while the final pencil consists of the reference alone with a scalar processed Hamiltonian. A termwise ADAPT measurement of a basis with two or more states supplies no grouped variance records, so `status` is `"unavailable"` and `population` is `None`. With one state the overlap is 1 by construction, and `population` still identifies any measurements used for the energy.

When `population` identifies a measurement design, it has one of the following values.

- `"fixed_design"` is a basis fixed in advance, where each measurement's variance estimate is unbiased for independent shots that share one expected value. `frobenius_rms`, the square root of their weighted sum, is not.
- `"main_after_pilot"` is the main stage of `PencilSampling`, without the pilot, and for ADAPT conditional on the basis that other measurements selected.
- `"adaptive_reuse"` is ADAPT measurements that also selected the basis or stopped its growth, so selection bias is possible and the fixed-basis reading does not apply.

With partial data `frobenius_rms` stays None, never 0. Each measurement's variance stays in `group_moments[*].overlap_variance`, and the pooled values appear in `sampled_pair_variances` once every planned setting has data. A measurement's variance is not a pooled entry. Repeats of a setting are pooled with the weights $w_a$ rather than by a plain sum.

#### Scope of the estimate

The diagnostic changes no energy, kept rank, cutoff, stopping decision or assessment. The default `overlap_cutoff` of `1e-12` does not use it, and a changed cutoff changes neither the value nor what it reads.

In one observation on H2 ([Measured evidence](#measured-evidence)), the median `frobenius_rms` over 40 seeds was 1.08 times the RMS of the realized $\lVert\hat S-S\rVert_F$. This ratio is neither a bound on one run nor the calibration of a threshold.

## How matrix elements are obtained

With exact readout, quantum FixedGCIM and ADAPT obtain $H_{ij}$ and $S_{ij}$ once per basis pair. By default each pair's exact saved state is reduced, as soon as it is produced, to the offset-free Hamiltonian entry and the overlap entry. Sampled FixedGCIM and ADAPT both measure them with grouped joint-state counts unless ADAPT's `acquisition=PencilAcquisition(...)` option selects termwise Hadamard tests. Every path then uses the shared generalized Hermitian eigensolver.

- **Off-diagonal pair, exact readout.** One joint preparation holds $\phi_i$ and $\phi_j$ on the two branches of an ancilla, with their relative phase. The pair computation applies the offset-free Hamiltonian $H_0$ once to the right branch with the grouped Pauli routine and contracts with the left branch. It computes the overlap directly from the two branches. The Hamiltonian entry's error combines preparation error, rounding in the grouped Pauli action and rounding in the complex dot product. The overlap entry has only preparation error and dot-product rounding.
- **Diagonal pair, exact readout.** One system preparation returns its raw squared norm as the obtained overlap. Assembling the pencil uses unit diagonal overlap under the normalized-basis convention. The raw obtained scalars and the padded coordinates remain recorded with the pair computation that produced them.
- **Sampled, grouped.** `shots=N` gives $N$ shots per measurement setting. A setting measures the system qubits in the common eigenbasis of one qubit-wise commuting group of Hamiltonian terms. On an off-diagonal pair it prepares the same joint state as the exact computation and also measures the ancilla, in the X basis for the real parts of the pair's matrix elements or in the Y basis for their imaginary parts. The ancilla outcome alone in the first group's settings gives the overlap. A group that supplies the overlap also records its overlap–Hamiltonian cross-moment, so the variance of the physical Hamiltonian includes the covariance of their shared shots. A diagonal pair prepares its state alone, with one system setting per group.
- **Sampled ADAPT, termwise.** For comparison with the grouped measurement, `acquisition=PencilAcquisition(matrix_measurement="termwise", pair_preparation="controlled")` measures the matrix elements with Hadamard tests. Each test controls both complete preparations and the Pauli term on the ancilla and therefore needs `pair_preparation="controlled"`. Each pair uses $N$ shots for every Hadamard test it needs, one test per Pauli term or overlap and per real or imaginary part. FixedGCIM measures grouped joint states only and raises `ValueError` for this option. ADAPT planning raises `ValueError` for this option together with shots and [bounded Ritz growth](#bounded-ritz-growth).
- **Classical.** `execution="classical"` obtains $V^\dagger(A-cI)V$ and $V^\dagger V$ directly from the input, with $c=\operatorname{tr}(A)/d$, or the identity coefficient of a Pauli input. It removes $c$ from the Pauli table or from the stored diagonal before any matrix–vector product, and it performs no reference eigensolve or unnecessary Pauli conversion.

Exact quantum FixedGCIM and ADAPT therefore need a target that runs these pair computations, such as Aer's statevector target or NWQ-Sim's CPU/SV target. On other targets, use `shots=N` or `execution="classical"`. All paths share the projected analysis. Missing data for any real or imaginary part that the Plan measures leaves the pencil incomplete.

### ADAPT, joint states that control only the reference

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

### ADAPT, pools that allow controlling only the reference

When the circuits run on a backend, with exact readout or with grouped shots, planning accepts `"vacuum_reference"` and `"vacuum_restore"` only when it shows that the exponential of every pool generator maps $|0\rangle$ to itself up to a phase. It shows this from the Pauli terms of every pool generator after the anti-Hermitian correction that [Generator pools](#generator-pools) describes. The whole pool is checked, not only the generators a run selects.

[Yoshioka et al. (2025)](https://arxiv.org/abs/2407.14431v3) base their construction on particle-number conservation, which keeps $|0\rangle$ up to a phase because the vacuum is the only state with no particle. The library shows directly that the complete generator circuits it builds, including their rounded angles, keep $|0\rangle$ up to a phase. It does so with the vacuum rule at planning and with checks on each built circuit, both described below. The library reads no pool name or conservation label, so the rule decides for built-in and supplied pools alike.

**Vacuum rule.** A generator whose terms commute passes the vacuum rule when, for each coefficient magnitude and each nonempty set of X and Y positions, its terms with that magnitude and those positions cancel on $|0\rangle$.

For example, the two terms of $ic(XX+YY)$ map $|00\rangle$ to $|11\rangle$ with amplitudes $1$ and $-1$, so this generator passes, while $icX$ does not.

For a generator with commuting terms that passes, the vacuum phase comes from its identity term and its terms of only I and Z letters. A double excitation whose terms do not commute, which planning accepts only in the form the built-in pools build, passes with phase 0.

The vacuum rule is a sufficient condition, so a generator that fails it may still keep $|0\rangle$, and planning refuses the two vacuum values all the same. Every generator of the four built-in pools passes the vacuum rule with `n_spatial_orbitals` of 2, 3 and 4 and, for the pools that need an occupation-number reference, a half-filled one. With a failing generator, planning raises `ApplicabilityError` naming the first such generator by its pool index.

`"prefix"` and `"controlled"` control the generators and need no vacuum phase. The rule concerns the generators after $B$. Any reference preparation can serve as $B$. When $B$ is a supplied circuit, planning counts the synthesis of its controlled form against `max_products` and `max_bytes`, as for `"controlled"`.

Classical execution and a Plan that measures nothing prepare no joint state. For them both vacuum values are inactive, the vacuum rule is not required and the request is kept.

**Checks on each built circuit.** The vacuum phase itself is read from each generator circuit when a [query](#adaptive-generator-coordinates) builds it. Before the query runs, the library checks these conditions:

- The angles and global phases of its generator circuits are finite.
- Half of each rotation angle of a term of only I and Z letters, which enters the vacuum phase, is exactly a binary64 number.
- Under `"vacuum_restore"`, the adjoints can be formed from the existing circuit definitions.

A query that fails these checks raises `ApplicabilityError` before it is measured, and the data already obtained stay in the [Run](../glossary.md#run).

FixedGCIM and QFD have no generator chain from which planning reads a vacuum phase. A FixedGCIM basis state is one supplied preparation. QFD records and computes no vacuum phase for its time-evolution step. Both methods therefore raise `ApplicabilityError` for both vacuum values when the circuits run on a backend, with exact readout or with shots, unless the Plan measures nothing. For these two methods, the Plan measures nothing when $A$ is a multiple of the identity.

The upper bound on appended circuit instructions that ADAPT checks before any query ([ADAPT queries](#adapt-queries)) includes the adjoint circuits and phase gates of these constructions. This bound counts instructions, not the [native two-qubit depth](../ibm.md#native-two-qubit-depth) that `max_2q_depth` limits for each submitted circuit.

### Sampled, real-only

With shots, the default `acquisition=PencilAcquisition(quadratures="auto")` of FixedGCIM and ADAPT leaves out the ancilla Y settings and the imaginary Hadamard tests of the off-diagonal pairs when the library proves that $A$ and every state the method can prepare are real in the computational basis, so that $H$ and $S$ are real. The library proves this from the form of the supplied inputs, without forming any state. The unmeasured imaginary parts are then recorded as exact zeros. The proof concerns the ideal states. On a noisy device, real-only measurement does not show that the imaginary parts are zero.

The proof needs all of the following:

- Every nonzero Pauli coefficient of $A$ is real, and its Pauli word contains an even number of Y letters.
- Every FixedGCIM basis state, and the ADAPT reference, is an occupation-number state, a tensor product of one-qubit states or a vector. The supplied amplitudes of the last two all have zero imaginary part.
- For ADAPT, every pool generator has purely imaginary Pauli coefficients on words with an odd number of Y letters, so that each exponential $\exp(\theta A_j)$ at a real angle $\theta$ is a real matrix.

A supplied circuit never meets these conditions. ADAPT measures $A$ after its `pauli_cutoff` has removed the Pauli terms whose coefficients have magnitude at or below the cutoff. Its proof therefore says nothing about imaginary parts that those terms contribute.

`quadratures="complex"` measures both parts. `quadratures="real"` makes planning raise `ApplicabilityError` when the proof fails. `plan.reconstruction.acquisition` records the choice in `quadratures` and the first input that failed the proof in `reason`. Exact readout and classical execution compute both parts whatever `quadratures` requests. A Plan that measures nothing makes no proof, keeps the request unused and raises no error for `"real"`. FixedGCIM, QFD and ADAPT measure nothing when $A$ is a multiple of the identity.

### Identity offset in the projected solve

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

### Number of circuits and shots {#number-of-circuits-and-shots}

A complete pencil on $b$ basis states has $b(b+1)/2$ pairs $i\le j$, of which $b$ are diagonal. Quantum execution with exact readout uses one preparation per pair. ADAPT measures in each round only the pairs of basis states that no earlier round measured.

For $G$ nonempty qubit-wise commuting groups, grouped measurement uses $G$ settings on each diagonal pair and $2G$ on each off-diagonal pair, $b^2G$ in total, each with `shots` shots. Real-only measurement halves only the off-diagonal settings, to $b(b+1)G/2$ in total.

For example, three basis states with $G=2$ need 12 settings under real-only measurement and 18 otherwise.

Termwise measurement uses one Hadamard test per scalar matrix element, counted before any pair or setting expansion. For $M$ pairs, $D$ of them diagonal, and $L$ nonidentity Pauli terms, the number of these elements is $2(M-D)(1+L)+DL$ with both parts measured, because an off-diagonal pair needs the real and imaginary parts of the overlap and of every term, while a diagonal pair needs only the real part of each term. Real-only measurement gives $(M-D)(1+L)+DL$. For a complete pencil the two counts are $b^2L+b(b-1)$ and $bL+b(b-1)(L+1)/2$ (`pencil.py::matrix_element_count`).

### Pilot and main shot allocation {#pilot-and-main-shot-allocation}

`FixedGCIM(sampling=PencilSampling(total_shots=12000, pilot_fraction=.2))` replaces `shots=N` with a budget of `total_shots` shots that two stages share. `QFD(sampling=...)` does the same for its basis of evolved states. Both `total_shots` and `pilot_fraction` are required. The basis, the grouped settings and their circuits, and the projected pencil and its solve are those of `shots=`. Only the number of shots of each setting changes.

The two stages run in this order:

1. A pilot stage measures every setting with uniform shots.
2. The solve of the pilot pencil decides the main-stage shots of every setting once.
3. The main stage then measures every setting again with fresh shots.

Only the main-stage measurements form the final $H$ and $S$, and with them `result.eigenvalue` and `result.pencil`. The pilot measurements stay in the Run, and the pilot shots count toward the Run's shot total and cost like the main ones.

#### How the shot budget is divided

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

The allocation uses the coefficients and the offset-free Ritz values $e_0\le e_1$ of the pilot solve (`ProjectedPencil.offset_free_eigenvalues`). These are the shifted Ritz values of [Read the result](#inspect-numerical-diagnostics-and-error-bounds), which the solve computes from $H_0$ and $S$ before it adds $c$. For the same pilot measurements, in the same order and with the same budgets, changing only the identity coefficient $c$ of $A$ therefore leaves every main-stage shot number unchanged, provided every physical quantity that the pilot analysis forms stays valid and finite.

These quantities include the physical $H$ and Ritz values of the pilot pencil. They also include the variance of each entry of the physical Hamiltonian $H=H_0+cS$, formed before the pilot solve and computed as the `physical_h` field of a `SampledPairVariance` record that the allocation does not keep. That variance contains $c^2$ times the overlap variance, so it can stop being finite while $H$ and the Ritz values are still finite. If one of these quantities fails this condition, the allocation raises an error, which can come when the variances are formed, before a pilot pencil exists. The [Source and code map](#source-and-code-map) locates the derivation of $v_s$ and of the integer rounding.

#### Fallback to uniform shots

The main stage takes the uniform split of $B-B_p$ instead, without another pilot, in the cases below. `fallback_reason` records the first of them that applies:

- `"pilot_solve_failed"`: the pilot solve fails.
- `"pilot_solution_nonfinite"`: a pilot Ritz value or coefficient is not finite.
- `"pilot_lowest_ritz_degenerate"`: the two lowest offset-free pilot Ritz values are equal.
- `"pilot_variance_unusable"`: a required $v_s$ is unavailable, not finite or negative.
- `"pilot_variances_all_zero"`: every $v_s$ is zero, which does not mean that the uncertainty is zero.

A pilot Ritz value outside the sampled enclosure of [Read the result](#inspect-numerical-diagnostics-and-error-bounds) is recorded with the pilot pencil and does not change the allocation. A failed measurement follows the Run's failure and resume rules instead.

#### What the Result records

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

#### Accuracy of the allocation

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

At 12,000 shots the median error is 27% lower and the RMS 61% larger. At this total the errors stayed within twice the predicted standard deviation in 82% of the seeds, and at 60,000 shots in 87%. On H2 and H4 the intervals of the RMS ratio include one, for QFD 4.86 [0.65, 10.0] on H2 and 0.58 [0.17, 2.85] on H4, the latter over 40 seeds. The median error of H2 QFD is 40% larger, 1.40 [1.15, 1.82]. These comparisons are finite samples of heavy tails on a few inputs, each with one pilot fraction, so they recommend neither allocation ([Measured evidence](#measured-evidence)). `result.assess(absolute_tolerance=0.05)` stayed `INCONCLUSIVE` on all 300 seeds of each comparison in these tables.

#### Planning checks for FixedGCIM and QFD

For FixedGCIM and QFD with `PencilSampling`, planning requires at least $4m$ shots, two pilot and two main shots per setting. Every complete grouped measurement needs at least one populated histogram bin per setting. FixedGCIM and QFD check `max_analysis_work` and `max_bytes` at planning using this minimum. Before each new batch, the Run updates the minimum using the bins already received for that stage. The pilot and main stages have separate analysis costs. Each analysis checks the actual number of bins before decoding. If the analysis exceeds a limit, the Run keeps the counts. A job already sent can contain several settings. The Run collects all of them before stopping. Increasing a Method limit requires a new Plan and new measurements.

Before the first pilot circuit is prepared, the Run's `ExecutionLimits` must also leave room for $2m$ more circuit preparations and $2m$ more circuit runs, each counted against `max_total_circuits`, and for $B$ more shots within `max_total_shots`.

The counts of the planned circuit description in `nwqlib.estimate(plan)`, such as its settings, shots, CX gates and depth, are unavailable, because every setting is measured in a pilot stage and again in a main stage whose shots the pilot decides. Only counts that are exactly zero and the qubit and register widths keep a value. They give the reason that `plan.method.query_catalog_reason()` returns. One setting is counted without preparing it by binding its stage, 0 for the pilot and 1 for the main stage, and its shots, as for [Lanczos](lanczos.md#allocate-shots-by-sensitivity): `nwqlib.resources.estimate(plan.resolve(name, bindings=(Binding(parameter="stage", value=0), Binding(parameter="shots", value=10))).selected_construction(plan))`, with `Binding` from `nwqlib.ir` and `name` the name of a setting in `plan.experiments`.

A FixedGCIM or QFD Plan with `sampling` has no single number of shots per setting, so `plan.shots` is `None`. Its [requested shots](../resources.md#requested-shots-of-a-plan), which `print(plan)` shows and `nwqlib.estimate(plan)` keeps, are the budget $B$ over $2m$ measurement visits when $m>0$, with a pilot stage of $B_p$ shots and a main stage of $B-B_p$ shots. When $A$ is a multiple of the identity, $m=0$ and the Plan requests no shots and no visits, whatever $B$. `result.shot_allocation` holds the shots of every setting after the run.

For FixedGCIM and QFD, when $A$ is a multiple of the identity, no setting is measured, both stages have zero shots, `effective_fraction` is `"not_applicable"` and the eigenvalue is the identity coefficient. FixedGCIM and QFD planning refuses `sampling` together with `shots=` or with `execution="classical"`. For these two methods, `prepare(plan, settings="all")` is refused too, because the main-stage shots depend on the pilot. `prepare(plan)` prepares the next setting.

For a second estimate, choose a [main-stage measurement](../run_archives.md#additional-measurements) from `result.data.observations.chunks` after `result = run.wait()`. With that measurement as `source`, `extra = run.measure_extra(source, shots=100)` requests 100 more shots in the same Run. `combined = run.analyze(additional=[extra])` includes that table in a new analysis. The pilot, the allocation and the original Result stay unchanged. For example, if the original setting returned 900 shots and the extra table returned 100, the weights in the mean are 0.9 and 0.1. Both measurements count against the Run limits. For fixed shots without `PencilSampling`, `run.measure_extra(source)` repeats the setting's original request.

Each analysis checks `max_analysis_work` and `max_bytes` for the tables it uses, including their actual numbers of bins. An extra measurement can therefore fit the shot budget while the new analysis exceeds its limit. You can still read the original Result and the extra counts. The variance and covariance formulas for independent repeats require fresh samples and a choice of tables and sample sizes independent of the outcomes being analyzed.

#### Pilot and main stages in ADAPT

`ADAPT(sampling=PencilSampling(total_shots=B, pilot_fraction=f))` keeps `shots=N` for every circuit that grows the basis and adds the pilot and main stages of `PencilSampling` once growth has stopped. The stages measure the basis that growth ended with again, with the separate budget $B$. For ADAPT, $m$ is the number of grouped settings of that basis, counted as in [Number of circuits and shots](#number-of-circuits-and-shots). This number depends on the basis, not only on $A$. The settings are ordered by the pairs $i\le j$ of basis states, row by row, then by quadrature and group. `result.group_moments` lists the main-stage records in the same order.

When $m>0$ and both stages complete, the Run spends $B$ shots in addition to those of the growth. A Run that ends during the stages counts the shots already submitted, up to $B$ stage shots. A basis with $m=0$ adds no shots.

After a successful main stage, `result.stop_reason` remains the reason that ended growth. After the main stage, only its measurements form `result.eigenvalue`, `result.pencil` and `result.group_moments`, while `result.history` keeps the analyses of the growth. `result.shot_allocation` records the decision, and the measurements of the growth and of the pilot stay in the Run. The allocation reads the Run's own pilot measurement of each setting, and the main pencil the Run's own main-stage measurement. A measurement of a stage setting that code submits and collects itself stays in the Run and changes neither, in whatever order it was collected ([Settings submitted directly](../run_archives.md#settings-submitted-directly)).

The main-stage measurements are new, but the growth chose the basis from the earlier measurements, so the estimate is conditional on that basis. Without `sampling`, a run with shots takes the eigenvalue from the same measurements that chose the basis, with the default growth and with `BoundedRitzGrowth`. Selecting from those measurements can bias the value low, and the `population` field of `result.overlap_noise` reports these measurements as `"adaptive_reuse"`. `sampling` removes that reuse. Removing it does not guarantee a smaller error, and the limits of the local variance in [Accuracy of the allocation](#accuracy-of-the-allocation) apply to its main stage.

`print(plan)` of a quantum ADAPT Plan shows `requested_shots=unknown`, because the outcomes decide the number of growth queries. With exact readout the Plan requests exactly zero shots in visits whose number the growth decides, and its first line reads `readout=exact simulator, requested_shots=0, visits=unknown`. For an operator that is a multiple of the identity, and under the default growth for an operator whose `pauli_cutoff` leaves only its identity term, the requested shots and visits are zero and `shots_per_point` reads `not applicable`, because the run measures nothing. Bounded Ritz growth still measures the overlaps of its candidate chains for such a truncated operator when its basis can grow beyond the reference, so its counts stay unknown. With `max_basis_size=1` it measures nothing either. Without `sampling`, `shots_per_point` gives the `N` shots of each growth query. With `sampling` it is unknown, because the final pilot observations decide the final main-stage shots, and a growth stage line and a final stage line follow. `plan.measurements.stages[0].shots_per_point` then gives the `N` shots of each growth query, and the final line gives the budget $B$, conditional on the final basis having a setting to measure. `print(result)` shows no allocation line. `prepare(plan)` prepares the first query of the growth, if there is one, and never a stage setting.

The stages follow every scientific stop of the growth, `invalid_sampled_evidence` included. The main stage can still end without an eigenvalue, for example when its solve fails. The Run ends without completing the stages in these cases:

- **Refused circuit or cancellation.** A circuit that `max_2q_depth` refuses, or a cancellation with `run.cancel()`, ends the Run without the remaining stages. The Result then reports the last pencil that the growth solved, if there is one, together with the decision if it was made. The Run counts every shot already submitted, those of an unfinished stage included.
- **No projected analysis started.** If no projected analysis has started, as when a circuit needed for the first pencil is refused, `result.eigenvalue` is None and `result.analysis_attempts` is 0.
- **Cancellation during the stages.** A cancellation during the stages returns at once a Result built from the measurements that the Run had collected, without waiting for a submitted stage job. For such a job, data that the Run has retrieved and saved can be read with `run.completed_observation(attempt)`, including data obtained by a later explicit refresh. These data are not added to that Result. Once the Result exists, `run.resume()` returns without asking the backend about its jobs again, so a job that completes later enters neither the Run nor the Result by itself.

#### Planning checks for ADAPT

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

### When the overlap matrix is refused {#when-the-overlap-matrix-is-refused}

A valid rank-deficient trial space is distinguished from an invalid deterministic overlap matrix. The solve refuses a deterministic overlap matrix only when an overlap eigenvalue lies below minus the sum of two terms, the derived error of the matrix entries and the eigensolver roundoff. For a sampled overlap, the projected problem is instead solved on the span of overlap eigenvectors whose eigenvalues are strictly greater than the positive `overlap_cutoff`. The solve does not reject a sampled overlap matrix on the ground that other overlap eigenvalues are negative ([canonical orthogonalization](#source-and-code-map)).

The entry error is as follows, with unit roundoff $u=2^{-53}$ and $\gamma_n=nu/(1-nu)$ ([Higham (2002)](https://doi.org/10.1137/1.9780898718027), Lemma 3.1).

- **Classical entries.** The error comes from the inner products of length $d$, $\sqrt2\,\gamma_{2d}\operatorname{tr}(S)$ to first order.
- **Quantum FixedGCIM and ADAPT with exact readout.** The error is the largest row sum of the off-diagonal overlap entry bounds, each from the saved-state error (`saved_state_error`) of its own pair's preparation record ([Engineering constants](../ENGINEERING_CONSTANTS.md)). Only off-diagonal overlap bounds enter this error. An unresolved preparation record leaves the bound unavailable, and the solve then allows no input error beyond its own roundoff.

With exact readout, FixedGCIM pairs use X gates in the circuit for the ancilla flips. Their preparation records supply a first-order state-error budget when the executed circuit operations and parameters satisfy the backend's roundoff model. The pair computation accounts for the classical contractions. Supplied matrix gates are synthesized when controlled for off-diagonal pairs, whose finite bounds assume the library's exact-to-rounding synthesis convention. An uncontrolled matrix in a diagonal pair can leave that pair's bound unavailable. Unresolved [roundoff exclusions](../glossary.md#roundoff-exclusion) of gate parameters, such as an excessive U-gate phase sum, can also leave off-diagonal bounds unavailable.

## Choose the measurement and the basis {#choose-the-measurement-and-the-basis}

The rows that choose `quadratures`, `pair_preparation` or `matrix_measurement` change only how the matrix elements of a fixed basis are measured. They keep the ideal $H$ and $S$, so with exact readout they give the same Ritz values up to rounding. The circuits, the settings, the shots and the finite-shot covariance differ between these rows. `PencilSampling` keeps the basis and the settings and chooses the shots of each setting from a pilot stage. Bounded Ritz growth builds a different basis and therefore solves a different projected problem.

| Input or construction | Recommended or default | Evidence |
| --- | --- | --- |
| Real $A$, occupation, product or real-vector states and, for ADAPT, generators whose exponentials are real at real angles, as for chemistry with the built-in pools | `quadratures="auto"`, the default, which resolves to real-only measurement ([Sampled, real-only](#how-matrix-elements-are-obtained)) | E1 |
| Complex amplitudes, a supplied circuit or a QFD basis | `quadratures="auto"`, which resolves to complex measurement | E2 |
| Basis states whose preparations begin with the same blocks, such as nested ADAPT chains and their common reference | `pair_preparation="prefix"`, the default | E3 |
| Supplied states with no common leading block | The same `"prefix"` request, which then controls both preparations of the pair | E4 |
| A Pauli Hamiltonian with fewer qubit-wise commuting groups than terms | `matrix_measurement="grouped"`, the default | E5 |
| ADAPT with an occupation reference and a pool that passes the vacuum rule, when controlled generators are costly | Try `pair_preparation="vacuum_reference"` | E3 |
| ADAPT with shallow chains and a pool that passes the vacuum rule | Compare `pair_preparation="vacuum_restore"` on your circuits | E3 |
| Settings whose contributions to the energy variance differ widely, with enough shots for a pilot stage | Compare `sampling=PencilSampling(...)` with uniform shots at the same total, because it can lower the median error and raise the large errors ([Pilot and main shot allocation](#pilot-and-main-shot-allocation)) | E6 |
| ADAPT whose product chain would exceed the circuit depth you can run | `basis_growth=BoundedRitzGrowth(...)`, which changes the basis | E7 |

Each row rests on one comparison on one input of one or two system qubits, run with NWQLib 1.0.3.post2, Python 3.12.14, Qiskit 2.6.0 and Aer 0.18.0 on macOS arm64. A sampled comparison is one run with seed 7, so its energies carry a sampling error that one run does not measure. These energies rank no option. No comparison used a noisy device or a noise model, so none shows a smaller device error. Gate counts and depths are those of the circuits compiled for Aer's statevector target. Qubit routing and the gate set of another target can change them.

- **E1.** FixedGCIM on $A=0.5\,ZZ+ZI+0.7\,IZ+0.3\,XX+0.2\,XI$ of [Bounded Ritz growth](#bounded-ritz-growth), whose terms the library places in $G=3$ groups. The basis is `ingest_occupation(bits, num_qubits=2)` for `bits` (0, 0), (0, 1) and (1, 1), with 4096 shots per setting on Aer's counts simulator. `"auto"` resolves to real-only measurement with 18 settings and 73,728 shots, and `quadratures="complex"` measures 27 settings with 110,592 shots. For $b=3$, $b(b+1)G/2$ gives the 18 settings and $b^2G$ the 27. The two sampled values, −1.2320 and −1.2231, lie on either side of the value −1.2270 that exact readout gives for the same basis.
- **E2.** FixedGCIM on $A=\operatorname{diag}(1,-1)$ with the basis $(1,1)/\sqrt2$, $(1,i)/\sqrt2$ of the first example and 1000 shots. Planning resolves complex measurement and names, in `reason`, the vector with a complex amplitude. Here $H_{01}=(1-i)/2$ has the imaginary part $-1/2$, which real-only measurement would record as zero. QFD always measures both parts ([QFD](qfd.md#measure-h-and-s)).
- **E3.** ADAPT with exact readout on $A=0.5\,ZI+0.25\,XX+0.375\,IY$ from the occupation reference with qubit 0 occupied, with the pool $i(0.5\,II+0.5\,XX+0.5\,YY+0.25\,ZZ)$ and $0.5\,i(XY-YX)$, both of which pass the vacuum rule. With $g_1$ generator 0 at the angle 0.3, $g_2$ generator 0 at the angle 0.9 and $h$ generator 1 at the angle 0.6, the table gives the two-qubit gates and the depth of the compiled circuit of four pairs, including its final save instruction. The two-qubit depth equals the two-qubit gate count in every cell. The counts include the phase gates on the ancilla, and they show no inequality for other circuits or devices.

    | Pair of chains | Construction | Two-qubit gate count and total circuit depth |
    | --- | --- | --- |
    | $()$, $(g_1)$ | `"prefix"` | 9, depth 16 |
    | $()$, $(g_1)$ | `"controlled"` | 11, depth 20 |
    | $()$, $(g_1)$ | `"vacuum_reference"` | 5, depth 9 |
    | $()$, $(g_1)$ | `"vacuum_restore"` | 5, depth 9 |
    | $()$, $(g_1,h)$ | `"prefix"` | 15, depth 29 |
    | $()$, $(g_1,h)$ | `"controlled"` | 17, depth 33 |
    | $()$, $(g_1,h)$ | `"vacuum_reference"` | 9, depth 21 |
    | $()$, $(g_1,h)$ | `"vacuum_restore"` | 9, depth 21 |
    | $(g_1)$, $(g_2,h)$ | `"prefix"` | 24, depth 44 |
    | $(g_1)$, $(g_2,h)$ | `"controlled"` | 26, depth 47 |
    | $(g_1)$, $(g_2,h)$ | `"vacuum_reference"` | 24, depth 44, as `"prefix"` |
    | $(g_1)$, $(g_2,h)$ | `"vacuum_restore"` | 15, depth 27 |
    | $(g_1,h)$, $(g_2)$ | `"prefix"` | 24, depth 44 |
    | $(g_1,h)$, $(g_2)$ | `"controlled"` | 26, depth 46 |
    | $(g_1,h)$, $(g_2)$ | `"vacuum_reference"` | 24, depth 44, as `"prefix"` |
    | $(g_1,h)$, $(g_2)$ | `"vacuum_restore"` | 19, depth 38 |

- **E4.** FixedGCIM on $A=0.5\,ZZ+ZI+0.7\,IZ+0.3\,XX+0.2\,XI$, as in E1, with the basis `ingest_occupation((1, 0), num_qubits=2)`, the vector $(0.6,0,0,0.8)$ and the same occupation state again, with 64 shots and the default `"prefix"`. `plan.reconstruction.acquisition.pairs` records the `"prefix"` construction with one shared block for the pair of the two identical occupation states and the `"controlled"` construction for the other two pairs. Each supplied state is one block, so only identical preparations share a prefix.
- **E5.** ADAPT on $A=ZI+IZ+0.5\,XX$, with $L=3$ terms in $G=2$ groups, from $|00\rangle$ with the pool $iXY$, $iYX$, $\theta=\pi/8$, one selection and 256 shots per setting on Aer's counts simulator. Both measurements select the same generator and end with a basis of two states. Grouped measurement used 9 settings and 2,304 shots in all, and termwise measurement 13 settings and 3,328 shots. On the final basis alone, real-only grouped measurement needs $b(b+1)G/2=6$ settings and termwise measurement $bL+b(b-1)(L+1)/2=10$ Hadamard tests.

    The sampled values, −1.117 with grouped and −2.468 with termwise measurement, are both far from the exact-readout value −2.0616 of the same method. The termwise value lies below the lowest eigenvalue of $A$, as a sampled pencil can. One run at this shot count compares no accuracy. Grouped measurement estimates the terms of one group from the same shots, so their covariances enter the energy variance. Fewer settings do not show a smaller error under every noise model.

- **E6.** FixedGCIM on the $A$ and basis of E1 with `PencilSampling(total_shots=12000, pilot_fraction=0.2)`. The pilot stage gives its 2,400 shots to the 18 settings as 133 or 134 each. The main stage gives each setting between 2 and 2,316 of its 9,600 shots, with no fallback. The two stages ran 36 circuits, one per setting and stage. Uniform measurement of the same 18 settings with 666 shots each, 11,988 shots in all, ran 18 circuits.

    The two values, −1.2329 and −1.2348, against −1.2270 from exact readout of the same basis, come from one run each and show no difference in accuracy. The pilot shots count toward the total. The local variance that the allocation predicts, 2.7e-4 in squared energy units, is not a confidence bound. [Pilot and main shot allocation](#pilot-and-main-shot-allocation) repeats this total and pilot fraction over 300 seeds on another two-qubit input.

- **E7.** The example of [Bounded Ritz growth](#bounded-ritz-growth), with exact readout on Aer, against the default growth with the same pool, $\theta=\pi/8$ and `max_iterations=3`. Bounded growth ends with four chains whose CX count bounds are at most 2, and gives −1.2769679189111813. The default growth selects all three generators and ends with six basis states, and gives −1.2769679189111725. Both runs prepared 21 queries.

    Both values equal the lowest eigenvalue −1.2769679 of $A$ up to roundoff, because both bases span the two-qubit space. The default product chain here also needs at most two CX gates, so the example shows the two bases and their cost, not a depth saving. On a larger problem the two methods solve different projected problems and can give different energies.

## Adaptive generator coordinates

```python
from nwqlib import Eigenproblem, solve
from nwqlib.algorithms.gcim import ADAPT
from nwqlib.operators import ingest_pauli

problem = Eigenproblem(A=[[1, 0], [0, -1]])
pool = (ingest_pauli((("Y", 1j),), num_qubits=1),)
method = ADAPT(initial_state=[1, 1], pool=pool)
result = solve(problem, method=method, seed=7)
print(result.selected, result.stop_reason, result.eigenvalue)
```

```text
(0,) pool_exhausted -0.999999999999999
```

ADAPT screens the current product state with $\langle[A,A_j]\rangle$, chooses the largest absolute gradient, then expands the generator-coordinate basis. The gradients are evaluated on the product state, not on the projected Ritz state. In the example, the full operator is $A=Z$ and the sole pool generator is $A_j=iY$, where $X$, $Y$ and $Z$ are the one-qubit Pauli matrices. This gives $[Z,iY]=2X$, so the gradient on the initial state $|+\rangle$ is 2. The expanded basis reaches the eigenvalue $-1$ before the one-generator pool is exhausted.

For $k\ge2$ selections, write $U_\ell=\exp(\theta_\ell A_{j_\ell})$ with the selected pool indices and angles of the product state $|\chi_k\rangle$ defined in the [introduction](#gcim-and-adapt). The ordered basis then lists these states:

1. the reference $|\phi_{\rm ref}\rangle$,
2. the $k$ individual states $U_\ell|\phi_{\rm ref}\rangle$, in selection order,
3. the full product $U_k\cdots U_1|\phi_{\rm ref}\rangle$,
4. the prefixes $U_r\cdots U_1|\phi_{\rm ref}\rangle$ for $r=2,\ldots,k-1$, in increasing order.

This gives $1+k+1+(k-2)=2k$ entries. At $k=1$ the basis contains the reference and $U_1|\phi_{\rm ref}\rangle$, and at $k=0$ it contains only the reference. The count is the number of listed states, not their rank.

ADAPT obtains every number it needs through queries. A query is one evaluation at fixed generators and angles, on the backend or by the classical routine. Examples are the screening gradients of one product state, the matrix elements of one pair of basis states and one product-state energy. With `shots`, the queries cover these measurements:

- A matrix-element query covers one grouped measurement setting, for one pair of basis states, one group of Hamiltonian terms and one real or imaginary part. Under termwise measurement it covers one Hadamard test of a pair, for one Pauli term or the overlap and one real or imaginary part.
- A screening or energy query covers one measurement group of its labels.

Pool order decides only between absolute gradients that are equal as binary64 numbers, and the lowest index wins. Gradients that are equal in exact arithmetic, for example because a symmetry of $A$, the reference and the pool maps one generator to another, usually differ in binary64 by roundoff. The summation order, such as the order of the Hamiltonian's Pauli terms, can therefore decide which of them wins. When a symmetry relates the tied generators, each choice gives the same energies in exact arithmetic.

For example, take six qubits on a ring with $A=\sum_j(h_1Z_j+h_2X_jX_{j+1}+h_3X_j)$, where $h_1=\sqrt2/3$, $h_2=\pi/7$ and $h_3=e/5$ on every site. The reference is the product state with $\cos(0.3)|0\rangle+\sin(0.3)|1\rangle$ on every qubit, and the pool holds the generators $iY_j$. The six gradients agree to 50 digits. Classical screening gives five different binary64 values and selects $iY_5$ when the Pauli terms are passed through `ingest_pauli` in the order of this sum for $j=0,\ldots,5$, with qubit 0 as the rightmost character of each label. Reversing the order of the terms gives four values and selects $iY_3$ ([Measured evidence](#measured-evidence)).

### Defaults and stopping {#defaults-and-stopping}

Defaults are `theta=pi/4`, `overlap_cutoff=1e-12`, `stop_criterion="flat_counter"` and `max_iterations=8`, with the energy thresholds of [Energy thresholds and units](#energy-thresholds-and-units). With `execution="classical"`, `stop_criterion="residual_norm"` instead tests whether the normalized Ritz state $\psi$ of the current basis satisfies $\lVert(A-EI)\psi\rVert_2\le\texttt{residual_tol}$ after at least one selection. The residual has the energy unit of $A$, so this rule needs an explicit `residual_tol` in that unit, and `ADAPT` raises `ValueError` without one. These defaults and stopping criteria are operational settings, not guarantees of convergence or of ground-state coverage.

With a fixed angle, the selected generators and the energy after a given iteration depend on the sign of each generator. Replacing a generator $A_j$ by $-A_j$ replaces the factor $\exp(\theta A_j)$ by $\exp(-\theta A_j)$ in the product state $|\chi_k\rangle$ of the [introduction](#gcim-and-adapt), where $\theta$ is the fixed angle. The spanned subspace and the later screening can therefore differ.

#### Flat-counter stopping rule {#flat-counter-stopping-rule}

The default flat-counter stopping rule takes its form from [Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3), Methods. It compares consecutive projected-energy changes with `energy_tol` and stops after the following number of flat rounds:

```text
min(t_auto_fraction * unselected_count, t_user)
```

The defaults are `t_auto_fraction=.2` and `t_user=10`. The threshold $T$ of flat rounds is recomputed after each selection from the current number of unselected generators, and because the flat count is an integer, the rule stops as soon as it is at least $\lceil T\rceil$. Counting starts with the change from the reference energy to the energy of the first basis, and it resets after a large or unavailable change.

The flat counter is a heuristic and does not prove a bound on the physical energy error. [Replacing it with better-supported stopping evidence](../ROADMAP.md#adapt-gcim-stopping-beyond-the-flat-counter) is planned research work.

[Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3) set $T_{\mathrm{usr}}$ to 10 for H4 and to 25 for the other molecules, so reproducing another molecule also needs `t_user=25`. The paper's tolerance is the absolute value $10^{-6}$ Ha, which you reach for a Hamiltonian in Hartree by passing `energy_tol=1e-6`. The default is $10^{-6}\Omega$ ([Energy thresholds and units](#energy-thresholds-and-units)), so the two differ by the factor $\Omega$ in Hartree. That factor is 0.486 for H4 at 2 Å in STO-3G, and for hydrogen fluoride in STO-3G it is 4.47 with a frozen core and 23.79 with all electrons ([Measured evidence](#measured-evidence)).

With both default limits, `max_iterations=8` and `t_user=10`, the flat counter can fire only if the original pool has at most 42 generators. After $k$ selections a pool of $P$ generators has $P-k$ unselected members and a flat count of at most $k$, so the stop needs $k\ge.2(P-k)$. The iteration cap is checked first and ends the run at step 8. Step 7 is therefore the last step at which this stop can fire, which gives $P\le42$. Larger pools reach the iteration cap before this particular stop can fire. The limit of 42 generators does not affect the other stopping conditions.

The [QuGCM implementation, `adapt_gcim.py`, lines 303–398](https://github.com/pnnl/QuGCM/blob/c5efcb0171eaed8a51b75b2dff78440a820f903c/ADAPT-GCIM/adapt_gcim.py#L303-L398) that accompanies [Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3) selects each pool index at most once, and NWQLib follows this selection convention. Reusing a fixed-angle generator would repeat its single-generator reference basis vector, although its cumulative product vector could be new. Allowing reuse would therefore change the trial-space construction and the pool-exhaustion rule. Step 7 of ADAPT-VQE in [Grimsley et al. (2019)](https://arxiv.org/abs/1812.11173v2) addresses a different ansatz with optimized parameters. The same QuGCM source uses `max(10, floor(.1*unselected))` and an initial warmup for stopping, which differs from the published Methods rule of [Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3). NWQLib's flat counter has the form of the published rule.

### Energy thresholds and units {#energy-thresholds-and-units}

`pauli_cutoff`, `gradient_norm_floor` and `energy_tol` have the energy unit of $A$. Their default `None` stands for these values:

| Threshold | Value of the default `None` |
| --- | --- |
| `pauli_cutoff` | $10^{-14}\Omega$ |
| `gradient_norm_floor` | $10^{-8}\Omega$ |
| `energy_tol` | $10^{-6}\Omega$ |

Here the energy scale $\Omega$ is

```math
\Omega=\frac{\lVert A-cI\rVert_F}{\sqrt d},\qquad c=\frac{\operatorname{tr}(A)}{d},
```

and $d$ is the dimension of the `Eigenproblem`, before any padding to a power of two.

A number that you pass is used as given, as an absolute value in the unit of $A$, so convert it when you change the unit.

For a Pauli sum, $\Omega$ is the 2-norm of the nonidentity coefficients $c_P$. Planning computes $\Omega$ once from the operator as you gave it, by a scan of the $J$ Pauli coefficients of a Pauli sum, the $d^2$ entries of a dense matrix, or the $d$ lines and stored entries of a sparse matrix. It uses no Pauli decomposition or eigensolve, so the three forms of one operator give the same $\Omega$ up to rounding. `plan.reconstruction` records `energy_scale` and the three values in use, and `plan.method` keeps what you passed.

$\Omega$ defines a scale for these defaults, and the constants are heuristic. It is neither a bound on an energy error nor an optimal tolerance. It lies between $\max\lvert c_P\rvert$ and $\sqrt J\max\lvert c_P\rvert$, so it can grow with the system. For example, $J$ equal orthogonal terms of coefficient $c_P$ give $\Omega=\lvert c_P\rvert\sqrt J$.

An operator that is a multiple of the identity has $\Omega=0$, and this holds only for such an operator. Its energy is the same on every state, so the run ends after the reference with `stop_reason="constant_hamiltonian"`, under the default growth and under [bounded Ritz growth](#bounded-ritz-growth) alike. Thresholds left at their default are recorded as zero.

#### Change of energy unit or offset

For $a>0$ and real $b$, replacing $A$ by $aA+bI$ multiplies $\Omega$, the three defaults, the gradients and the energy changes by $a$, and [product-state optimization](#optional-product-state-optimization) receives the same dimensionless function. The run then selects the same generators in the same order and returns $aE+b$ in place of $E$ under these conditions:

- identical ordered numerical generators and identical dimensionless angle coordinates,
- the same reference and other dimensionless options,
- any threshold you passed converted with the unit,
- exact arithmetic,
- with shots, also the corresponding measured outcomes, not only the same seed.

Rescaling the numerical generators with the unit changes the parameterization, which is outside this relation. Rounding, runs with separately drawn shots, ties, degenerate eigenspaces and a restart with a different history are also outside it. A scale $a<0$ exchanges the minimum and the maximum. A large identity offset can still lose information in floating point. The relation covers the selected generators and the energy, not every diagnostic. The window of the sampled enclosure diagnostic is not centered, so an identity shift can change its flag.

#### Pauli coefficient cutoff

For Pauli input, and for quantum execution of a dense or sparse matrix, which is first converted to Pauli terms, the cutoff `pauli_cutoff` removes the nonidentity coefficients of $A$ at or below it. The identity coefficient stays whole, so a shift by $bI$ moves the energy by $b$ on either side of the cutoff. A classical run of a dense or sparse matrix removes nothing, so the operators processed from different forms can differ even when their $\Omega$ is equal.

The sum $\delta_H$ of the removed magnitudes is `plan.reconstruction.hamiltonian_dropped_l1`, and `print(result)` shows it when it is nonzero. Each Pauli word has norm 1, so the removed operator has norm at most $\delta_H$. The energy of a fixed normalized state, the lowest eigenvalue of $A$ and the lowest Ritz value in one fixed trial subspace therefore each change by at most $\delta_H$, and the gradient of $A_j$ on a fixed state by at most $2\delta_H\lVert A_j\rVert_2$. ADAPT can choose another trial space because of the removal, so $\delta_H$ does not bound the error of the final energy. The small size of a coefficient does not show that it is only rounding.

Quantum execution of the default growth also applies the cutoff to the coefficients of each commutator $[A,A_j]$. Each pool member records its removed sum as `commutator_dropped_l1`, which adds at most that amount to the gradient of $A_j$ on a fixed state and is not added to $\delta_H$.

### Generator pools {#generator-pools}

Pass a named pool to `pool` as one of the strings `"spin_adapted_sd"`, `"uccsd_sd"`, `"qeb_sd"` or `"ceo_ovp"` (the OVP-CEO pool). A named pool needs `n_spatial_orbitals`, and pools other than `"spin_adapted_sd"` need an occupation-number reference state. The named pools keep their established ordering and preparation restrictions ([Source and code map](#source-and-code-map)). The Pauli coefficient cutoffs and any anti-Hermitian correction of a pool generator within `symmetry_tol` are recorded with the size of what they removed and the identifier of the original input.

For a named pool, `max_products` limits the cumulative work of mapping ladder operators to Pauli terms. NWQLib counts the strings it is about to map before each conversion. The `max_bytes` check includes the generators already built and the current mapping arrays.

The default spin-adapted pool uses the signed operators of [Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3), Appendix E.1, Eqs. (E1)–(E3). It enumerates spatial pairs with $p\le q$, $r\le s$ and the first pair no later than the second in lexicographic order. NWQLib builds each double excitation from interleaved ladder operators, so its signs follow from anticommutation, subtraction of the adjoint and normalization with a positive coefficient together. NWQLib's tests compare every operator in Table V (Table 5 in the npj version) with the pool, including signs and repeated indices. The $q<p$ convention of Eq. (E4) describes elementary circuit decomposition and does not prescribe the spin-adapted pool's enumeration.

### Bounded Ritz growth {#bounded-ritz-growth}

Bounded Ritz growth replaces the default gradient screening and basis of [Adaptive generator coordinates](#adaptive-generator-coordinates) with a basis of short generator products. The basis grows by one product per round, chosen by a score computed from the current Ritz pair. Select it with `ADAPT(basis_growth=BoundedRitzGrowth(max_chain_length=L))`. Every basis state then needs at most $L$ generator exponentials after the reference, and `basis_depth_limit` can also bound their CX count. The Result records what each round examined and what it obtained.

In the following example, $A=0.5\,ZZ+ZI+0.7\,IZ+0.3\,XX+0.2\,XI$, with qubit 0 as the rightmost character of each label. The reference is $|00\rangle$, and the pool holds $iYI$, $iIY$ and $iXY$ with indices 0, 1 and 2:

```python
from math import pi

from nwqlib import Eigenproblem, solve
from nwqlib.algorithms.gcim import ADAPT, BoundedRitzGrowth
from nwqlib.operators import ingest_pauli
from nwqlib.problems import ingest_occupation

terms = (("ZZ", .5), ("ZI", 1.0), ("IZ", .7), ("XX", .3), ("XI", .2))
pool = tuple(ingest_pauli(((p, 1j),), num_qubits=2) for p in ("YI", "IY", "XY"))
growth = BoundedRitzGrowth(max_chain_length=3, basis_depth_limit=2)
method = ADAPT(initial_state=ingest_occupation((0, 0), num_qubits=2), pool=pool, theta=pi / 8,
               max_iterations=3, basis_growth=growth)
result = solve(Eigenproblem(A=ingest_pauli(terms, num_qubits=2)), method=method, seed=7)
print([[index for index, _ in chain] for chain in result.basis])
for row in result.history[:-1]:
    print([([index for index, _ in c.chain], c.reason, c.depth_bound) for c in row.candidates])
print(result.stop_reason, result.eigenvalue)
```

```text
[[], [2], [2, 1], [2, 1, 0]]
[([0], 'ranked', 0), ([1], 'ranked', 0), ([2], 'accepted', 2)]
[([2, 0], 'ranked', 2), ([2, 1], 'accepted', 2), ([2, 2], 'above_depth_limit', 4)]
[([2, 1, 0], 'accepted', 2), ([2, 1, 1], 'below_independence_cutoff', 2), ([2, 1, 2], 'above_depth_limit', 4)]
max_iterations -1.2769679189111813
```

#### Basis chains and rounds {#basis-chains-and-rounds}

Each basis state is a chain $\exp(\theta A_{g_k})\cdots\exp(\theta A_{g_1})|\phi_{\rm ref}\rangle$ of $k\le L$ pool generators at the fixed angle $\theta$, and the reference is the empty chain. `result.basis` lists the chains in basis order, each as a tuple of `(pool index, theta)` items, with the generator that acts first listed first. The example prints only their pool indices.

A round extends one chain of the basis, its parent, by one more generator, which acts last, and the resulting chain is an extension of that parent. The parents of a round are the reference and the `parent_window - 1` chains added last (default `parent_window=4`), except chains that already have $L$ generators. A round proceeds in these steps:

1. The round visits the parents in turn, repeatedly, in order of basis position. Each visit extends the parent by its next pool generator, so each parent continues through the pool in pool order from where it stopped. The turn also continues across rounds, because a round starts with the first parent after the one whose extension the previous round examined last, and wraps to the reference when no later parent remains.
2. The examination stops after `candidates_per_round` (default 4) extensions that are new to the basis and within the depth limit, after `max_candidate_scans` (default 256) examined extensions, or when no parent has a generator left.
3. The round evaluates each of these extensions $v$. It obtains the matrix elements of $v$ with the $b$ current basis states and its diagonal element, and computes its score ([Score of an extension](#score-of-an-extension)).
4. The round adds the extension with the largest score, the earliest examined one among equal scores, and the enlarged basis is solved with ADAPT's `overlap_cutoff`.

The default basis holds the reference, the single-generator states and the prefixes of one product, while a bounded basis can hold products that start from different parents, so its states need not be prefixes of one another.

In the example, $\exp(\theta\,iYI)$ and $\exp(\theta\,iIY)$ are one-qubit rotations without CX gates, and $\exp(\theta\,iXY)$ has a decomposition into one-qubit gates and two CX gates. Therefore `basis_depth_limit=2` excludes every chain with two $iXY$ factors, whose CX count bound is 4 ([CX count limit](#cx-count-limit)). The first round examines the three single generators, all from the reference. The reference then has no generator left, so the second round extends only `[2]` and the third only `[2, 1]`.

The adjacent repeat `[2, 1, 1]` is the state $\exp(2\theta\,iIY)\exp(\theta\,iXY)|00\rangle$. It lies in the span of the three basis states in exact arithmetic, because the rotations $\exp(\varphi\,iIY)$ of $\exp(\theta\,iXY)|00\rangle$ stay in one plane. Its part outside that span is therefore at rounding level, and it is not scored. The four chains span the two-qubit space, and the final value is the lowest eigenvalue of $A$ up to roundoff.

#### Score of an extension {#score-of-an-extension}

The score uses the current lowest Ritz value $E$ and Ritz state $\psi$. Let $q$ be the normalized part of $v$ outside the kept overlap subspace, and $\eta$ the squared norm of that part before normalization. The kept overlap subspace is the span of the overlap directions that the current solve keeps above its cutoff. With $\delta=\langle q|A|q\rangle-E$ and $\rho=\lvert\langle q|A-E|\psi\rangle\rvert$, the score is

```math
(\sqrt{\delta^2+4\rho^2}-\delta)/2
```

The score is the amount by which the lowest eigenvalue of $A$ projected on $\psi$ and $q$ lies below $E$. The kept subspace together with $q$ contains both states, so by Rayleigh–Ritz its lowest Ritz value is at or below that eigenvalue. The score is therefore a lower bound on the decrease that an exact solve of the current kept subspace together with $q$ would give.

The score does not rank the extensions by the energy that a solve of each enlarged basis would give. The solve that follows can keep a different overlap subspace. The decrease it gives, recorded as `energy_decrease` in the next entry of `result.history`, can therefore differ from the score, and is negative when the energy rose.

A score of zero does not show that an extension cannot lower the energy, because an extension coupled only to an excited Ritz state has $\rho=0$ while adding it can lower the lowest Ritz value. The score is formed from $A_0=A-cI$ and the Ritz value before $c$ is added, as in the solve ([How matrix elements are obtained](#how-matrix-elements-are-obtained)), so a large identity coefficient cannot round it away. An extension is scored only when $\eta$ exceeds `independence_cutoff`, whose default is ADAPT's `overlap_cutoff`. This floor does not guard against sampling noise, so with `shots` the [sampled eligibility rule](#sampled-eligibility-rule) decides which extensions are scored.

#### Sampled eligibility rule {#sampled-eligibility-rule}

With `shots`, the matrix elements of the extension and of the current basis are sample means. The division by $\sqrt\eta$ and $\eta$ in the score can enlarge their noise without bound, also when the sampled $\eta$ exceeds `independence_cutoff`. Each evaluated extension is then scored only when it passes a sampled eligibility rule, which uses only overlap settings already measured, among the current basis states and between them and the extension. The rule uses these definitions:

- $T$ maps coordinates of the kept overlap subspace to the basis, with $T^\dagger ST=I$.
- $s_i=\langle\phi_i|v\rangle$ are the sampled overlaps of the extension $v$ with the basis states, $t=T^\dagger s$ and $a=Tt$.
- $\hat\eta=1-t^\dagger t$ is the sampled squared norm of the part of $v$ outside the kept subspace. It can be negative and is not clipped.

Each measured real or imaginary part of an overlap, with sample-mean variance $V$ from the $N$ shots of its setting, enters as $\tilde V=\max\{V,(N+1)^{-2}\}$. Here $1/(N+1)$ is a chosen scale for the resolution of one count among outcomes in $[-1,1]$, and its square keeps a part whose $N$ outcomes were all equal from counting as noise-free. This square is not a lower bound on the true variance. The diagonal entries $S_{ii}=1$ and the imaginary parts that real-only measurement leaves out are exact and contribute nothing. With the fixed multiplier $k=3$, the rule forms the following quantities:

- The first-order spread $\sigma$ of $\hat\eta$, from the first-order change $a^\dagger(\delta S)a-2\operatorname{Re}(a^\dagger\delta s)$ of $\eta$ under errors $\delta S$ of the current overlap matrix and $\delta s$ of the extension's overlaps. $\sigma^2$ sums, over the measured parts, the squared derivative of this change with respect to the part times its $\tilde V$.
- The ratio $\epsilon=k\sqrt{\nu_S}/\lambda_*$, where $\nu_S$ is the largest, over the rows of $S$, of the sum of $\tilde V$ over the measured parts of the row's off-diagonal entries, and $\lambda_*$ the smallest overlap eigenvalue that the current solve keeps.
- $d=k\sqrt{b_s}$, where $b_s=\sum_i\lVert T_{i,:}\rVert^2(\tilde V_{i,\mathrm{re}}+\tilde V_{i,\mathrm{im}})$ collects the extension's overlap terms, and $x=\lVert t\rVert$.

An extension passes the rule when $\epsilon<1/2$ and the margin $\hat\eta-R$ exceeds `independence_cutoff`, with the resolution

```math
R=k\sigma+(d+\epsilon x)^2/(1-\epsilon)
```

For $\epsilon<1$, the second term of $R$ bounds the change of $\eta$ beyond first order whenever $\lVert T^\dagger(\delta S)T\rVert\le\epsilon$ and $\lVert T^\dagger\delta s\rVert\le d$. It also accounts for the noise at $t=0$, where the first-order spread vanishes.

The rule computes $\epsilon$ and $d$ from variance estimates rather than from such norm bounds, and it assumes independently measured settings. It is therefore an empirical rule, not a confidence interval or a proof that the extension is linearly independent. The rule does not cover the rotation of the kept subspace by the noise of $S$, the choice of the extension from earlier data, or device bias and drift.

An extension that fails the rule has one of these reasons:

| Reason | When it is given |
| --- | --- |
| `screening_noise_unknown` | A setting has fewer than two shots or no finite nonnegative variance, or one set of counts serves two different overlap entries. |
| `screening_metric_unresolved` | $\epsilon\ge1/2$, or a needed quantity is not finite. |
| `screening_independence_unresolved` | The margin is at most `independence_cutoff`. This reason does not show that the extension depends on the basis. |

The rule's work is of order $b^2$ for each extension, and the rule adds no shot or repeated measurement and no full-state computation. It does not control the noise of the Hamiltonian elements or of the current Ritz pair, so the score of an extension that passes is a raw estimate, not a validated energy decrease. The round ranks the extensions that pass by this score, as with exact elements.

More basis states add terms to the row sums $\nu_S$, and a small $\lambda_*$ enlarges $\epsilon$. As a rough planning estimate, not a recommended shot count, real-only overlaps with $\tilde V\approx1/N$ give $\epsilon<1/2$ only when each setting has $N>36(b-1)/\lambda_*^2$ shots. For $\lambda_*\approx1$ this is $N>540$ at $b=16$ and $N>1116$ at $b=32$, and measuring both parts doubles these numbers. Each extension's margin still decides whether it is scored.

When no evaluated extension of a round passes the rule, growth stops with `noise_inconclusive` on the current basis. Without `sampling` the run then reports the energy of that basis's last solve and adds no shots. With `ADAPT.sampling` the pilot and main stages of [Pilot and main shot allocation](#pilot-and-main-shot-allocation) measure that basis again, and a completed main stage gives the reported energy.

#### Repeated generators {#repeated-generators}

A generator can occur several times in a chain, also twice in a row, because applying $\exp(\theta A_g)$ twice to a parent state gives $\exp(2\theta A_g)|\psi\rangle$, which can differ from the once-transformed state $\exp(\theta A_g)|\psi\rangle$. Each occurrence counts toward $L$ and toward the CX count. For a generator with $A_g^2=-I$, such as $i$ times one Pauli word, like $iXY$ in the example, $\exp(\theta A_g)^2=2\cos\theta\,\exp(\theta A_g)-I$. So if a basis chain $\beta$ extends a basis chain $\alpha$ by $g$, repeating $g$ gives the state $2\cos\theta\,|\beta\rangle-|\alpha\rangle$, which adds no direction to the span of the basis. Its part outside the kept overlap subspace is zero whenever that subspace contains both states.

A round ends the growth in these cases, according to what happens to its only evaluated extension:

| Setting | Only evaluated extension | Stop reason |
| --- | --- | --- |
| `candidates_per_round=1`, without `shots` | Does not pass `independence_cutoff` with a finite score | `no_admissible_candidate` |
| With `shots` | Fails the sampled eligibility rule | `noise_inconclusive` |
| With `shots` | Passes the rule without a finite score | `no_admissible_candidate` |

A new parent starts at pool generator 0. So after a first added chain of generator 0, the second round examines the repeat of generator 0 first only when that round is reached, `max_chain_length` is at least 2 and `parent_window` is at least 2. The reason is that a chain that already has `max_chain_length` generators, or one outside the window, is not a parent. The round evaluates the repeat only when the repeat is within the depth limit.

A larger `candidates_per_round` lets a round evaluate other extensions as well, but does not guarantee that one of them passes `independence_cutoff`, or with `shots` the sampled eligibility rule, with a finite score. An extension equal to a chain of the basis is not examined further.

#### Cost of a round {#cost-of-a-round}

Each evaluated extension needs $b$ off-diagonal pairs and one diagonal pair, so with $b$ basis states a round obtains the matrix elements of at most `candidates_per_round * (b + 1)` new pairs of states. With nonidentity Hamiltonian terms, each pair takes one query under exact readout. For $G\ge1$ measurement groups with shots, each extension takes $G(b+1)$ grouped settings under real-only measurement and $G(2b+1)$ otherwise. When the processed Hamiltonian has only an identity term ($G=0$), only the $b$ off-diagonal overlaps need measurements. These take $b$ exact queries, or $b$ real-only settings or $2b$ settings with both quadratures under sampled measurement ([Number of circuits and shots](#number-of-circuits-and-shots)).

When the next round obtains the matrix elements of its basis, it finds those of the added chain already obtained. The other evaluated extensions are not used again, while their work stays counted in the Run and their observations stay in its data. In the example the three rounds obtain 7, 6 and 8 pairs, the 7 including the reference's diagonal element.

Without `basis_depth_limit`, examining an extension only compares chains. With it, the CX count of each examined generator is read from the compiler data of its circuit, without building the circuit, and the count is kept for later rounds. Bounded growth screens no gradients and forms no commutators $[A,A_j]$, so `gradient_norm_floor` has no effect.

#### CX count limit {#cx-count-limit}

`basis_depth_limit=D` excludes every extension whose CX count bound exceeds $D$, and a bound equal to $D$ is allowed. The bound adds the CX counts of the reference preparation and of every generator occurrence of the chain. Each of these is decomposed into one-qubit gates and CX before routing, with no cancellation between them, so the sum bounds the CX depth of the chain's preparation. An occupation or product reference counts 0. Every direct vector on $n$ qubits counts $2(2^n-2)$, including a computational basis state given as a vector, because the amplitudes are not read.

With the limit, planning raises these errors:

- `ResourceLimitError` for a supplied or matrix-product-state reference, whose count is unknown, and for a reference whose count exceeds $D$,
- `ValueError` for classical execution.

The counts are read from the generator circuits that quantum execution builds, so the limit is supported for quantum execution only. Classical bounded growth without a limit is unaffected. An extension whose generator circuit contains an instruction without a known CX count is excluded like one above $D$.

The limit changes the basis that ADAPT can reach. It is not the [native two-qubit depth](../ibm.md#native-two-qubit-depth) of the executed circuits, which `ADAPT.max_2q_depth` limits. Joint-state preparation and routing add to that depth.

#### Stop reasons {#stop-reasons}

These operational limits end bounded growth:

- `max_basis_size` or `max_iterations`: the basis reached `max_basis_size` states or `max_iterations` rounds each added a chain. A round that adds no chain ends the run with one of the reasons below, so the basis holds at most `min(max_basis_size, max_iterations + 1)` states.
- `flat_counter`: the energy changes stayed below `energy_tol` as in [Defaults and stopping](#defaults-and-stopping), with the pool size as a fixed scale in place of the number of unselected generators.
- `basis_depth_limit`: the round examined at least one extension that is not already in the basis, and every such extension exceeds `basis_depth_limit` or has no CX count.
- `parent_window_exhausted`: no parent of the round has a generator left, and every extension the round examined was already in the basis.
- `candidate_scans_exhausted`: the round examined `max_candidate_scans` extensions, all already in the basis.
- `no_admissible_candidate`: without `shots`, no evaluated extension has $\eta$ above `independence_cutoff` and a finite score. With `shots`, at least one evaluated extension passed the sampled eligibility rule and none of these has a finite score.
- `noise_inconclusive`: with `shots`, no evaluated extension passed the sampled eligibility rule.

None of these limits shows that the energy has converged or reached a requested accuracy. A small score among the examined extensions says nothing about the extensions that no round examined. An operator that is a multiple of the identity ends the run earlier, with `constant_hamiltonian` ([Energy thresholds and units](#energy-thresholds-and-units)).

When a round finds no extension to evaluate, `basis_depth_limit` takes precedence over `parent_window_exhausted`, and `parent_window_exhausted` over `candidate_scans_exhausted`. Each of these three reasons describes only the extensions the round examined. Without `shots`, a solve that keeps no overlap direction also stops the run with `no_usable_overlap_subspace`. With `shots`, a solve that the eigensolver rejects, including one that keeps no overlap direction, stops it with `invalid_sampled_evidence`. `result.stop_reason` can also hold execution states such as `pending_acquisition`, `cancelled` and `native_depth_refused`.

#### Recorded fields {#recorded-fields}

`result.history[k].candidates` lists the extensions that the round after analysis $k$ examined, in examination order. Each entry has these fields:

- `chain`, `reason`, `depth_bound` and `score`.
- `eta`, which is $\eta$, or the unclipped $\hat\eta$ with `shots`.
- `coupling`, which is $\rho$, and `gap`, which is $\delta$.
- With `shots`, also the quantities of the eligibility rule, such as `eta_sigma` ($\sigma$), `metric_epsilon` ($\epsilon$), `eta_resolution` ($R$) and `eta_margin`.

The added extension has reason `"accepted"`. `history[k].energy_decrease` and `history[k].kept_rank` give the decrease and the kept overlap rank of each solve, without clipping a rise. `result.frontier_cursor` holds, for each parent of the last round, its basis position and the next pool index it would take. Its entries are ordered so that the parent whose extension the round examined last comes last, and the next round starts after it.

Saving, loading, `run.resume()` and reanalysis at another cutoff keep the chains, the cursor and these records, examine no completed round again and obtain no matrix element twice. `result.verify` raises `ValueError` for residual and sector checks, which rebuild the default basis, while supplied-reference-energy checks and `ProjectedVerificationOptions` apply to a bounded basis.

#### Unsupported combinations {#unsupported-combinations}

`ADAPT` raises `ValueError` for `BoundedRitzGrowth` together with product-state optimization or `stop_criterion="residual_norm"`, because bounded growth keeps every angle at $\theta$ and computes no full-space residual. With `shots`, bounded growth is implemented for the default grouped measurement, whose first group's settings supply the overlap variances of the eligibility rule, and planning raises `ValueError` when termwise measurement is requested with `acquisition=PencilAcquisition(matrix_measurement="termwise", pair_preparation="controlled")`. Use the grouped measurement, or the default growth `basis_growth=None` for a termwise comparison.

#### Run limits and resume {#run-limits-and-resume}

Each round of bounded Ritz growth adds at most one chain. Including the reference, the basis has at most `min(max_basis_size, max_iterations + 1)` states. The Run checks the work of the current round once it knows which extensions to measure.

- Each new query needs one preparation and one circuit run.
- With shots, each new query also needs `shots` shots.
- With exact readout, the work of the [pair reductions](#how-matrix-elements-are-obtained) must fit `max_products`.

If a round exceeds a circuit or shot limit, the Run stops before its first new query. When you call `run.resume()`, the Run checks all the remaining queries of the round together, as it does for a [matrix stage](#continue-and-reanalyze).

### Optional product-state optimization {#optional-product-state-optimization}

Optional optimization requires a period, an iteration count and a finite limit on total energy evaluations. The limit counts the distinct inputs that the optimizer evaluates. An input consists of the selected generators in order with their angles and, for a Pauli-insertion derivative, the position, Pauli term and sign of the insertion. All energy groups of one input, and a classical energy with its gradient, count as one evaluation. Quantum optimization uses the bounded generalized or Pauli-insertion shift rules ([Proposition 15](../mathematics.md#r15)). Classical product optimization evaluates energy and gradient together with a forward and backward sweep, sharing one Hamiltonian action per parameter point. The derivative is taken of the same generator action and normalization that build the product state.

BFGS minimizes the surrogate product energy $\langle\chi_k|A|\chi_k\rangle$ over the angles of the product state $|\chi_k\rangle$ defined in the [introduction](#gcim-and-adapt). BFGS receives this energy in the dimensionless form $(E-c)/\Omega$, with its gradient divided by $\Omega$, where $c$ is the identity component and $\Omega$ the energy scale of [Energy thresholds and units](#energy-thresholds-and-units), the same $\Omega$ in every round. The recorded energies stay in the unit of $A$, and the angles are never rescaled. BFGS stops when every derivative of this energy in the selected angles is at most $10^{-5}\Omega$ in magnitude, unless an iteration or evaluation limit or a failed line search ends it first.

This test is a stationarity heuristic. It does not bound the residual or the ground-energy error. Because the threshold grows with $\Omega$, the test is not a local precision independent of system size. With shots it applies to the estimated gradient and gives no confidence statement about the true one.

The [Method](../glossary.md#method) saved in `result.plan.method` records these settings:

- `optimize_every_m`, the optimization period in selected generators,
- `optimize_rounds_n`, the largest number of iterations of one BFGS run,
- `max_evals`, the largest total number of energy evaluations.

`result.optimizer_rounds` counts completed BFGS iterations. `result.energy_queries` counts distinct optimizer inputs against `max_evals` across all rounds. Each input counts once, even if it needs several measurement groups or the Run stops after recording the request but before completing the evaluation. `result.history` records both counters at each projected analysis.

After optimization, the projected GCiM energy is obtained by solving the pencil for the basis at the optimized angles. An input that the optimizer has already evaluated is reused without new seeds and without counting again. Different sampled energies can still lead the optimizer to different angles. SciPy's BFGS keeps no internal state that a resumed Run could restore, so after a resume it restarts from the best completed point. The result records the restart, because the search path may then differ.

### Continue and reanalyze {#continue-and-reanalyze}

`result.history` keeps the settings, choices and observations that drove each decision. Post-hoc cutoff analysis cannot rewrite that history. `run.resume()` retrieves the jobs already submitted before it starts new work, and `run.resume(reanalyze=True)` explicitly recovers an interrupted projected analysis from complete saved data. A job whose state is unknown is not submitted again.

`result.history[k].contribution_ids` lists the measurements first used in round $k$. These include the optimizer's energy evaluations since the previous selection, the matrix elements of the round's basis and the residual and screen queries that follow its analysis. With `BoundedRitzGrowth`, the round includes the new matrix elements of each extension it evaluated. Unless a main stage has been analyzed, `result.contribution_ids` lists the measurements of all rounds.

ADAPT reuses only measurements that the iteration itself requested. A [measurement submitted directly](../run_archives.md#settings-submitted-directly) stays readable in the Run and counts against its limits. If ADAPT later needs the same setting, it measures it again at additional cost. A separate submission can use a seed that would otherwise go to ADAPT, so subsequent samples can differ. Reopening keeps the choices and measurements that ADAPT has already made.

If you cancel after a preparation starts but before submission, `run.cancel().wait()` returns the last solved pencil without submitting the circuit. The preparation stays counted. To continue after an interrupted local preparation that left no saved circuit, call `run.resume(rebuild_preparations=True)`. A remote compilation that failed or was cancelled stops the Run with that status.

The first Result of a Run, a Result after `run.cancel()` and a reanalysis all come from the `analyze` of the Plan's Method. A subclass of `ADAPT` whose `analyze` sets another default, such as `overlap_cutoff`, therefore reports all of them in the same way, while the selections, the history and the allocation stay as the Run decided them at the Method's own `overlap_cutoff`.

Each ADAPT round begins with its matrix stage, which obtains the matrix elements of the current basis. Before the matrix stage of quantum ADAPT starts its first query, the Run checks a lower bound on the stage's new queries against its preparation, circuit and shot limits. It counts one preparation and one circuit for each query, and with shots `shots` shots for each query. What a query is depends on the execution:

- With exact readout, a query is one pair reduction (`pencil.pair_count`). The classical work of reducing these pairs is also checked against `max_products`.
- With shots a query is one grouped setting under the default grouped measurement (`fixed_basis.sampled_setting_count`). A query is one scalar Hadamard test only under `PencilAcquisition(matrix_measurement="termwise")` (`pencil.matrix_element_count`).

The bound leaves out the pairs of basis states that earlier stages obtained. When $s$ of the $b$ current basis states belong to earlier bases, it is the count for a complete pencil on $b$ states minus the count on $s$ states, both as given in [Number of circuits and shots](#number-of-circuits-and-shots). Without product-state optimization each basis contains the one before it. For example, the stage that grows the basis from four to six states then has a bound of $20G$ grouped settings for $G$ measurement groups, or $11G$ under real-only measurement. When resuming a partly measured stage, ADAPT counts the queries it still needs.

If the bound exceeds a limit, the Run stops before the first query of the stage. A Run limit refusal gives the counted, requested and needed totals. Raise the limit with `run.extend_limits(...)` and continue with `run.resume()`. Before starting more work, `run.resume()` checks all remaining queries of the stage together. It excludes observations already obtained and counts an existing preparation or submitted query only once. Retrying an unchanged budget refusal therefore spends no more shots. The Run also checks the work of the remaining exact pair reductions against `ADAPT.max_products`. That limit belongs to the Method, so changing it requires a new Plan.

A gradient screen checks the missing groups needed to compare the remaining generators. An energy evaluation checks its missing groups at the current angles. The next matrix stage depends on the selected generators and angles, so the Run checks it when it starts. An energy evaluation counts against `max_evals` once even if a Run limit interrupts it. After `run.cancel()`, `run.wait()` returns the last solved pencil, if any.

`result.save(...)` and loading in the current format keep the pool, the compiler data of the selected generators (the angle-independent data from which their circuits are built) and enough observations to analyze the Result again, without planning again.

## Verify an ADAPT result {#verify-an-adapt-result}

The verification options are:

- `AdaptVerificationOptions`, passed to `result.verify(checks=...)`, selects residual, sector or supplied-reference-energy checks.
- `ProjectedVerificationOptions` checks only the saved projected data.
- For FixedGCIM, `EnergyShiftOptions.for_result` uses the original dense, CSR or CSC matrix in both classical and quantum execution. The [energy-shift check](../verification.md#two-result-energy-shift) compares complex entries and implicit zeros without a Pauli conversion or a new solve. If you change `overlap_cutoff` in one analysis, the two Ritz values may refer to different subspaces even with the same preparations.

A zero residual can belong to an excited eigenstate ([Result 17](../mathematics.md#r17)). Sector expectations are not membership proofs. The signed spin contamination keeps its sign. A sampled result carries no joint statistical coverage or ground-state claim that was not supplied with it.

The residual check of a non-sampled result reports $\sigma=\lVert(A_{\rm p}-EI)\psi\rVert_2$, where $A_{\rm p}$ is the processed Hamiltonian, $A$ after the cutoff, and $\psi$ is its normalized Ritz state. For any real $E$, some eigenvalue of $A_{\rm p}$ lies in $[E-\sigma,E+\sigma]$. The interval does not identify which eigenvalue. It is a conditional reading of the computed number in exact arithmetic, not a rigorously rounded enclosure. For the original operator it widens to $\sigma+\delta_H$, with $\delta_H$ the sum of the removed magnitudes of [Energy thresholds and units](#energy-thresholds-and-units).

`residual_tolerance` is an absolute tolerance in the unit of $A$, and it has no default, because no number suits every energy unit. With it, the check also reports `residual_threshold_met`, `pool_limited` and `stalled`. Without it, these three are reported as unavailable with a reason that names the option, and the residual and its interval are still reported. `pool_limited` and `stalled` are labels derived from the stop reason when the tolerance is not met, and do not show that the pool cannot improve the answer. A sampled result leaves the three unavailable in either case.

### Cost of verification {#cost-of-verification}

Circuit-level residual and sector checks rebuild each basis state as a full statevector of $2^n$ amplitudes on $n$ qubits. Circuit-level verification builds one Qiskit circuit for each selected generator, applied after the reference preparation, and records that construction work. Classical verification reuses the prefix states $U_r\cdots U_1|\phi_{\rm ref}\rangle$ saved with the Result, also after the Result is loaded from a file. Both accumulate the Ritz state in basis order, and both keep a basis or prefix state only until it has contributed to the sum and the next state has been evolved from it. Their check against `max_bytes` covers these states, the arrays the saved Result already holds and, for circuit-level verification, the largest gate matrix applied at once.

Before any state is computed, verification builds and decomposes, once, each circuit it will simulate. Each dense unitary in a supplied reference circuit is first replaced by its exact synthesis, whose work is counted against `max_products` and `max_bytes` before it starts and adds to the total (`_dense_synthesis.dense_synthesis_size`). The limit check then counts each decomposed $k$-qubit gate as $1+4^k+2^n(2^k+2)$ operations, for its instruction copy, its matrix, its application and two state copies. It adds $2^n$ for the reference's zero state and for each nonzero global phase. The decomposition itself and Qiskit's workspace are outside this count. With an occupation reference, the count gives these sizes:

| Check | Qubits | Operations |
| --- | --- | --- |
| Circuit-level check on the spin-adapted pool, any selection of up to eight generators | 8 | at most 91.1 million, plus the shared Pauli action of the Hamiltonian for a residual |
| One shared-index double | 12 | up to 104 million |
| One four-distinct double | 12 | up to 56.7 million |
| One pair-split double | 12 | up to 10.3 million |
| A direct-vector reference alone | 12 | about 335 million |

These counts depend on Qiskit's decomposition of the circuits. The Qiskit version and the circuits of each row, including the generator selection that gives the maximum in the row for the spin-adapted pool, were not recorded. The counts indicate the size of a check, and another Qiskit version can decompose the circuits into other gates and give other counts.

`AdaptVerificationOptions.max_products` optionally limits the counted state and operator work of verification, including the exact synthesis of dense unitaries in a supplied reference circuit. Its default `None` sets no limit on this work.

## Chemistry inputs and reference energies {#chemistry-inputs-and-reference-energies}

`build_gcim_chemistry_problem(...)` returns the molecular Hamiltonian, the occupation ordering and an explicit set of reference energies, which holds the RHF energy and the energy or status of each requested MP2, CCSD and CASCI reference. Its `eigenproblem()` keeps Hartree units and the recorded constant offset, `reference_state()` returns the RHF occupation state, and `adapt_method(...)` starts from it. MP2, CCSD and CASCI run only when requested. `reference_methods` takes one name, as in `reference_methods="mp2"`, or a tuple of names, as in `("mp2", "ccsd")`, in any letter case, and CASCI needs `active_space`.

Give the geometry in Angstrom, the default, or in Bohr with `unit="Bohr"`, either name in any letter case. The builder refuses any other unit, such as nm, and any reference method other than MP2, CCSD and CASCI, before PySCF reads the geometry. It records the parsed atom labels and coordinates in `metadata["geometry"]` and their unit in `metadata["unit"]`. These coordinates remain available if the input file changes. `to_dict()` returns copies of the metadata and the reference energies, which you can edit or export without changing the result.

Use a finite, nonnegative `coefficient_cutoff` in Hartree for the fermionic and Pauli coefficients. For `active_space=(n, m)` in a molecule with $N$ electrons, the frozen core occupies $(N-n)/2$ doubly occupied orbitals. The core and the $m$ active orbitals must fit in the atomic orbital basis. The builder checks that upper bound before RHF and then checks the actual number of molecular orbitals, which can be smaller if the atomic orbitals are linearly dependent.

One build serves several methods without another RHF calculation. Pass `data.reference_state()` as the `initial_state` of `Lanczos` or `QFD` with `data.eigenproblem()` as the target, and [`chemistry_evolution_terms(data)`](qfd.md#evolve-with-fermionic-blocks-from-chemistry-integrals) for the fermionic evolution of QFD. For QSCI, `data.active_space_problem()` and `data.qsci_method()` give the Problem with fixed alpha and beta electron numbers and the matching reference ([Build the Problem from a molecule](qsci.md#build-the-problem-from-a-molecule)). `metadata["coefficient_cutoff"]` and `metadata["mapping"]` record how `hamiltonian` was formed, and `metadata["orbital_basis"]` names the orbitals by their coordinates.

Molecular-orbital signs from the eigensolver are arbitrary and can differ between LAPACK builds, and each orbital's sign fixes the sign of the generators that contain it. The builder therefore makes the first AO coefficient of each orbital above `ORBITAL_PHASE_RELATIVE_THRESHOLD` of its largest magnitude positive. This removes the dependence on the eigensolver's sign choice and the generator sign flips that choice could cause. The convention fixes signs only. Degenerate orbitals can still be returned in another rotation of their subspace. Binary64 rounding can still decide between generators whose gradients tie in exact arithmetic ([Adaptive generator coordinates](#adaptive-generator-coordinates)).

To show the stored reference energies next to an obtained energy, build a `ReportSection` titled "Chemistry References" from the chemistry input's `metadata` and the Result's `eigenvalue`:

```python
from nwqlib import solve
from nwqlib.algorithms.gcim import (
    build_gcim_chemistry_problem,
    chemistry_reference_diagnostic,
    chemistry_reference_report_section,
)

data = build_gcim_chemistry_problem("H 0 0 0; H 0 0 0.74", basis="sto-3g",
                                    reference_methods=("mp2", "ccsd"))
result = solve(data.eigenproblem(), method=data.adapt_method(),
               execution="classical", seed=7)
print(result.eigenvalue)
diagnostic = chemistry_reference_diagnostic(data.metadata,
                                            energy=result.eigenvalue)
section = chemistry_reference_report_section(diagnostic)
print("\n".join(section.lines))
```

```text
-1.1372838344885012
label: application context, not a validation gate
E_HF: -1.1167593074
E_MP2: -1.12989738099
E_CCSD: -1.13728399861
full-space CCSD correlation fraction: 0.999992003683
```

The first line is the ADAPT energy estimate `result.eigenvalue` in Hartree. The diagnostic reads only the stored reference energies and the supplied energy $E$, and the section only formats that diagnostic. Neither starts an RHF, MP2, CCSD or CASCI calculation or a simulation. These references give application context. They neither prove a bound on the total error nor identify the ground state.

The section lists E_HF, E_MP2 and E_CCSD, plus E_CASCI for an active space. A missing value shows its recorded status and reason, such as `not_requested`, `failed` or `non_converged`, or `unavailable` when no status is stored. When the needed energies are present, separate lines give the full-space CCSD correlation fraction $(E-E_{HF})/(E_{CCSD}-E_{HF})$ and the active-space CASCI fraction $(E-E_{HF})/(E_{CASCI}-E_{HF})$. A zero denominator is reported as `undefined: E_CCSD == E_HF`, or `undefined: E_CASCI == E_HF` for the CASCI fraction.

`section.data` holds the same diagnostic as a mapping, and `correlation_fraction(E, E_HF, E_CCSD)` evaluates one ratio directly, raising `ValueError` for a zero denominator. `result.report()` does not include this section, so print or store it next to the report.

## Measured evidence

| Example and section | Settings | Software and platform |
| --- | --- | --- |
| Six-qubit ring tie ([Adaptive generator coordinates](#adaptive-generator-coordinates)) | Classical ADAPT with `max_iterations=1` and seed 7, the Hamiltonian passed through `ingest_pauli` as stated, read from the first round's gradients in `result.history`. | Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1, Qiskit 2.5.2 and Aer 0.17.2 on macOS arm64. |
| Chemistry reference energies ([Chemistry inputs and reference energies](#chemistry-inputs-and-reference-energies)) | The example as shown. | PySCF 2.14.0, with Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1, Qiskit 2.5.2 and Aer 0.17.2. |
| Overlap noise on H2 ([Size of the sampling noise in the overlap](#overlap-noise)) | QFD on H2 at 0.74 Å in STO-3G with `time_step=0.5`, powers 0, 1 and 2, 4096 shots per setting and 40 seeds, compared with exact readout of the same basis. Results in the note below the table. | Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1, Qiskit 2.6.0 and Aer 0.18.0 on macOS arm64. |
| `PencilSampling` against uniform shots ([Pilot and main shot allocation](#pilot-and-main-shot-allocation)) | Aer's counts simulator without a noise model, one pilot fraction per row and no tuning, with `OMP_NUM_THREADS=1`. Inputs in the note below the table. | Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1, Qiskit 2.6.0 and Aer 0.18.0 on macOS arm64. |
| ADAPT planning scale ([ADAPT queries](#adapt-queries)) | Hydrogen chains with 1.5 Å spacing in STO-3G, `adapt_method(pool="spin_adapted_sd", theta=pi/4, max_iterations=8)`, seed 1, planning only. | Two sets of versions, in the note below the table. |
| Energy scale of three molecular Hamiltonians ([Defaults and stopping](#defaults-and-stopping)) | `plan.reconstruction.energy_scale` of classical ADAPT with `pool="spin_adapted_sd"`, from `build_gcim_chemistry_problem` in STO-3G, planning only. Molecules in the note below the table. | PySCF 2.14.0, Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1, Qiskit 2.6.0 and Aer 0.18.0, `OMP_NUM_THREADS=1`, macOS arm64. |

**Overlap noise on H2.** Every estimate was `"available"` with population `"fixed_design"`. The RMS of the realized $\lVert\hat S-S\rVert_F$ was 0.0356 and the median `frobenius_rms` 0.0385.

**`PencilSampling` against uniform shots.** Uniform shots round down to whole shots per setting, 15 to 30 shots below the total. The QFD row uses `time_step=1.3`, powers 0, 1 and 2 and the reference $(0.8,0.2,0.5i,0.1)$ before normalization. H2 and H4 are the molecular inputs of [QFD](qfd.md) at 184,320 and 2,543,616 total shots.

**ADAPT planning scale.** Pool, term and row counts from H6 to H10 used Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1, Qiskit 2.6.0 and Aer 0.18.0. The H6 table, its distinct labels, groups, memory, times and saved size used Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1, Qiskit 2.6.2 and Aer 0.18.2, one process per measurement. Footprint is the macOS physical footprint, and the reopening peak is the traced Python and NumPy allocation. `OMP_NUM_THREADS=1`, on macOS arm64 with 36 GiB of memory.

**Energy scale of three molecular Hamiltonians.** H4 is a chain with 2 Å spacing. Hydrogen fluoride has a bond length of 0.917 Å, with `active_space=(8, 5)` for the frozen core and no active space for all electrons.

## Limits

- The eigenvalue is a projected value and does not establish the full-space ground energy ([Read the result](#inspect-numerical-diagnostics-and-error-bounds)).
- The default total-error assessment remains `INCONCLUSIVE`, because six error sources have no automatic bound.
- The sampled enclosure diagnostic is not a sampling or accuracy bound. `overlap_noise` is a variance diagnostic that changes no cutoff, kept rank or assessment ([Size of the sampling noise in the overlap](#overlap-noise)).
- The local variance of `PencilSampling` is a linear model that can understate the error at an unchanged kept rank. At the same total shots the allocation can raise the large errors while it lowers the median ([Pilot and main shot allocation](#pilot-and-main-shot-allocation)).
- Quantum ADAPT planning with a named pool forms a commutator table that grows quickly with the qubits, and only the checks made while the table is built bound it ([ADAPT queries](#adapt-queries)). ADAPT supports at most 64 qubits.
- ADAPT's defaults and flat-counter stopping are operational settings, not convergence guarantees, and fixed-angle results depend on the sign of each generator ([Defaults and stopping](#defaults-and-stopping)).
- The bounded Ritz growth score is a lower bound on the decrease of an exact solve of the current kept subspace together with the extension's part outside it, not a ranking by the energy of the next solve. Its stop reasons are operational. With shots its eligibility rule is empirical and assumes independently measured settings, not a confidence interval or an independence proof, and the sampled score is not a validated energy decrease ([Bounded Ritz growth](#bounded-ritz-growth)).
- A zero residual can belong to an excited state, and sector expectations are not membership proofs ([Verify an ADAPT result](#verify-an-adapt-result)).
- Quantum execution with exact readout needs a target that runs the pair computations, such as Aer's statevector target or NWQ-Sim's CPU/SV target.
- Chemistry reference energies give context and no error bound.

[Limitations and open work](../ROADMAP.md#gcim) lists the open items for this method.

## Numerical scope and planning limits

Classical GCiM fills normalized trial columns $V$ and shifted actions $W=(A-cI)V$ in two preallocated complex arrays, which together hold at most $32bd$ bytes for $b$ trial columns of length $d$, the original operator dimension. Here $A$, $c$ and $I$ are as in [How matrix elements are obtained](#how-matrix-elements-are-obtained). A state object that appears more than once in the basis shares one stored column and action.

Conjugating inner products form $H_0=V^\dagger W$ and $S=V^\dagger V$ without an additional state block. The projection's byte count adds the $b$-by-$b$ matrices and the preparation, operator and action workspace. The stored physical Hamiltonian is $H=H_0+cS$.

Each input form acts on the columns in its own way:

- Pauli input acts on all columns with one grouped Pauli action.
- Dense input is shifted in row blocks, each copied into the same buffer.
- CSR and CSC input is shifted once per Run into one read-only sparse matrix, which holds a full copy of the stored values. It shares the index pattern of the input only when every diagonal entry is stored. Its bytes are given in [Engineering constants](../ENGINEERING_CONSTANTS.md).

The ordered columns and their complete pencil $(V^\dagger(A-cI)V,\,V^\dagger V)$ are kept, also when the columns are linearly dependent.

ADAPT checks each projected solve on its current basis. Default growth starts from the reference and lists $2k$ states after $k\ge1$ selections. With [bounded Ritz growth](#run-limits-and-resume), each accepted extension adds one state.

Planning raises `ApplicabilityError` for a [Problem](../glossary.md#problem) that names a fixed subspace, because the basis of ADAPT changes from round to round. ADAPT supports at most 64 qubits, because its Hamiltonian action reads each Pauli mask as one 64-bit word, and no ADAPT option changes this width.

### ADAPT queries {#adapt-queries}

Classical ADAPT screening reuses the action of $A-cI$ on the current normalized product state when the matrix-element computation has already produced it. In quantum execution with exact readout, one query on the full product state $|\chi_k\rangle$ supplies both its diagonal Hamiltonian entry and the commutator expectations of the unselected generators. The matrix stage runs this query before the projected analysis, and the screening that follows reuses its values. The diagonal overlap is one under the normalized-preparation convention. Both kinds of value come from one simulation, whose labels, preparation record and data content hash are kept through continuation and loading. A round that stops after its matrix stage has therefore already incurred the cost of the screening values of that query.

Quantum queries use the compiler data of the generators, the pool indices and angles of the product states, the ancilla control and phase, and the measured register. Before any query runs, ADAPT checks against the limits an upper bound on the number of circuit instructions that building the generators can append. That bound uses the system width, the Pauli term count and the supported circuit family of the generators. A generator's compiler data is constructed when that generator is selected and reused across its later angles. The count of appended instructions and the later cost of synthesizing them into backend gates are reported separately.

Classical queries use the same processed input and iteration state, with explicit state and action accounting. Only a quantum `Plan` forms the commutators $[A,A_j]$ whose Pauli labels its screening queries measure. Only a quantum `Plan` with shots also groups those labels and the Hamiltonian's into qubit-wise commuting measurement groups, whose comparisons are counted against `max_products`.

#### Commutator table {#commutator-table}

The commutator table is the largest known cost of planning quantum ADAPT with a named pool. Planning stores it once for all $M$ pool members. It keeps the $U$ distinct Pauli labels of all commutators once, sorted, each packed in $K=\lceil q/32\rceil$ 64-bit words with two bits per qubit. For each member it keeps the member's rows in label order as int64 label indices and float64 coefficients, $T$ rows in all. A label that several members share is therefore stored once, and the table takes $16T+8KU+8(M+1)$ bytes. The rows are the same as those of the commutator expansion in label order, so the gradients, the chosen generators and the measurement groups do not depend on this storage.

A saved Plan holds the table as four NPY arrays, and reopening it maps them read-only without reading them. `plan.reconstruction.commutators` gives $U$ and $T$. `commutator_rows` of each pool member gives its own row count, `None` when no commutator was formed and 0 when it is empty. These hydrogen chains were planned without running a circuit ([Measured evidence](#measured-evidence)):

| System | Qubits | Pool $M$ | Terms | Commutator rows $T$ | Distinct labels $U$ | Table |
| --- | --- | --- | --- | --- | --- | --- |
| H6 | 12 | 330 | 919 | 1,821,684 | 36,474 | 29.4 MB |
| H8 | 16 | 1,036 | 2,913 | 20,455,824 | Not measured | At least 327 MB |
| H10 | 20 | 2,520 | 7,151 | 123,450,860 | Not measured | At least 1.98 GB |

The H8 and H10 entries give $16T$ alone, because $U$ was not measured there. Planning H6 in a fresh process raised the process footprint by 59 MB for exact readout and by 64 to 66 MB with 1000 shots. With the PySCF calculation of the integrals included, the whole process peaked at 319 to 341 MB of footprint for exact readout and at 320 to 331 MB with shots, over three processes each. Planning took 2.33 to 2.38 s for exact readout and 3.19 to 3.20 s with shots.

The saved Run with its Plan took 38 MB, 29.5 MB of them the table's arrays. Reopening it in a fresh process and printing the Plan reached a traced allocation peak of 68 to 70 MB. With shots, planning also grouped the labels of H6 into 7,020 screening groups and 310 energy groups. How the table behaves at H10 and beyond was not measured.

Planning checks each block of pairs before testing it and sets aside the bytes of the surviving products before appending them, against `max_bytes` and `max_products`. It compares no total with memory at the start, because terms that commute or cancel are known only after the expansion, and an upper bound from the pool and term counts can refuse inputs that fit. A refusal can therefore come after a long expansion. Classical planning and `BoundedRitzGrowth` form no such table.

#### Resource estimates of a query {#resource-estimates-of-a-query}

`nwqlib.estimate(plan)` treats the experiments of an ADAPT Plan in `plan.experiments`, such as `screen`, `pair` and `energy`, as query templates, because the iteration sets the generators, angles, Pauli term or measurement group and register widths of each query, and the number of queries depends on the outcomes. A count is reported as zero only when the steps and measurement batches of the templates show that no query can contribute to it. These zero counts are:

- the exact evaluations with `shots`,
- the shots with exact readout,
- in classical execution, every count of circuit operations and measurements, including settings, shots and exact evaluations.

Every other count is unavailable, with the reason that `plan.method.query_catalog_reason()` returns. Such counts include the settings, gate counts, measurements and resets of quantum execution, the classical work and the construction work.

In quantum execution the qubit and bit widths are formulas in the ancilla and readout widths that the iteration sets for each query. Each width and memory peak describes the templates at their declared parameter values rather than the largest query of a Run ([Adaptive Methods](../algorithm_protocol.md#adaptive-methods)). The resources of one query are estimated from its own construction, which its preparation record gives, as here for the first query that `prepare` builds:

```python
from nwqlib import Eigenproblem, plan, prepare
from nwqlib.algorithms.gcim import ADAPT
from nwqlib.operators import ingest_pauli
from nwqlib.resources import estimate as estimate_construction

problem = Eigenproblem(A=ingest_pauli((("Z", 1.0),), num_qubits=1))
method = ADAPT(initial_state=[1, 1], pool=(ingest_pauli((("Y", 1j),), num_qubits=1),))
adapt_plan = plan(problem, method=method, shots=100, seed=7)
with prepare(adapt_plan).run as run:
    record = run.data.receipts[0]
query_estimate = estimate_construction(record.realization.selected_construction(adapt_plan))
print(query_estimate.quantity("settings"))
print(query_estimate.quantity("shots"))
```

```text
settings: 1 count [exact]
  basis=selected_logical; lifecycle=planned; population=dynamic terminal MeasurementBatch setting visits
shots: 100 count [exact]
  basis=selected_logical; lifecycle=planned; population=terminal MeasurementBatch sampled shots
```

`run.data.receipts` holds the preparation record of each query that the Run has prepared, so the same call estimates any later query. For a query of a Plan with exact readout, the estimate gives one exact evaluation instead of the shots. Gate counts without a counting formula stay unavailable ([Estimate resources](../resources.md)).

Reanalysis and saving check the saved parts of each query's observations against the obtained data and do not run the quantum circuits again ([saved run mechanics](../development/execution.md#adapt-reanalysis-of-saved-chunks)).

## Source and code map

The projected Hill–Wheeler equation is from [Zheng et al. (2023)](https://arxiv.org/abs/2212.09205v1), Eq. (13). The adaptive method is from [Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3). Equation, section and page numbers refer to the arXiv version that each row cites. Rows marked NWQLib have no paper source, and the docstring of the code in the last column states the derivation or rule. A bare file name in the Code column is in `src/nwqlib/algorithms/gcim/`, except `_projected_eigensolver.py`, which is in `src/nwqlib/`, and `fermionic_pool.py` and `fermionic_circuits.py`, which are in `src/nwqlib/subroutines/`.

| Step | Source | Location | Code |
| --- | --- | --- | --- |
| Projected Hill–Wheeler problem $Hf=ESf$ | [Zheng et al. (2023)](https://arxiv.org/abs/2212.09205v1) | Eq. (13), p. 2 | `_projected_eigensolver.py` |
| Matrix elements and their Pauli-sum form | [Zheng et al. (2023)](https://arxiv.org/abs/2212.09205v1) | Eqs. (14)–(15), p. 3<br>Eqs. (33)–(34), p. 5 | `pencil.py`: `matrix_elements`, `assemble_pencil` |
| Hadamard-test amplitudes and per-shot variance | [Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3) | App. G, Eqs. (G4)–(G5) and (G8), pp. 14–15 | `adapt_acquisition.py`: `construct_adapt` |
| Grouped measurement in sampled FixedGCIM and ADAPT: joint-state ancilla X/Y quadratures, qubit-wise-commuting system groups, weighted group moments with their pooled variances and covariance, and the byte and work formula of one grouped analysis pass | NWQLib | Derivation in the docstrings of `sampled_settings`, `reduce_group`, `pooled_statistics` and `_GroupedPass`, which both methods call, and of `_joint_state_blocks`, `_sampled_construction` and `read_groups`, which build the FixedGCIM circuits and reduce their counts | `fixed_basis.py`: `sampled_settings`, `reduce_group`, `pooled_statistics`, `_GroupedPass`, `FixedGCIM.plan`, `_analyze_groups` |
| Grouped measurement in sampled ADAPT: the joint-state circuit of each grouped setting and the orientation and pooling of its counts | NWQLib | Derivation in the docstrings of `construct_adapt`, `_grouped_moments` and `_grouped_statistics`, which pool through the FixedGCIM functions of the row above | `adapt_acquisition.py`: `construct_adapt`, `_grouped_moments`, `_grouped_statistics`, `_matrix_entries` |
| Structural proof of real $H$ and $S$ for real-only measurement | NWQLib | Conditions on the Pauli coefficients, the stored state amplitudes and the generator terms, in the docstrings of the functions in the last column | `fixed_basis.py`: `real_hamiltonian_reason`, `real_state_reason`, `real_generator_reason`, `resolve_acquisition` |
| Pilot and main shot allocation (`PencilSampling`) | NWQLib | Derivation of $v_s$, the floored proportional rule and its integer rounding in the module docstring of `pencil_sampling.py`, and the two stages in the docstrings of `pilot_decision` and `advance_stages` | `pencil_sampling.py`: `influence_variances`, `pilot_split`, `floored_allocation`, `pilot_fallback_reason`<br>`pencil_workflow.py`: `pilot_decision`, `advance_stages` |
| Joint-state pair identity and weighted-pencil reduction | NWQLib | One joint preparation per pair, with the ancilla on qubit 0, its zero branch holding $\phi_i$ and its one branch $\phi_j$. Entry bounds and pooling are in the `pair_reducer` docstrings | `pair_reducer.py`: `entry_bounds`, `pooled_bound`, `pair_work`, `pair_bytes`<br>`fixed_basis.py`: `_exact_pair_construction`, `_exact_overlap_allowance` |
| ADAPT joint states that control only the reference (`pair_preparation="vacuum_reference"` and `"vacuum_restore"`) | [Yoshioka et al. (2025)](https://arxiv.org/abs/2407.14431v3), for the controlled reference preparation<br>NWQLib for the vacuum rule, the vacuum phase and its correction, the restoration with the adjoint and the instruction bounds | Fig. 1b and main text, pp. 2–3<br>Derivations in the docstrings of `_admit_generator_routes`, `_vacuum_phase`, `_realized_adjoint` and `_append_vacuum_pair` and the comment above the bound in `_construction` | `adapt.py`: `_admit_generator_routes`, `_construction`<br>`adapt_acquisition.py`: `pair_route`, `_vacuum_phase`, `_realized_adjoint`, `_append_vacuum_pair` |
| Positive-overlap truncation (canonical orthogonalization) | [Epperly et al. (2022)](https://arxiv.org/abs/2110.07492v2)<br>[Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3) | [Epperly et al. (2022)](https://arxiv.org/abs/2110.07492v2), Algorithm 1.1, Sec. 1.2, p. 5, and Theorem 2.7, p. 14<br>[Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3), App. F, Eqs. (F1)–(F3), p. 14 | `_projected_eigensolver.py` |
| Identity offset removed before the projected solve | NWQLib ([Proposition 14](../mathematics.md#r14)) | Exact shift covariance of the pencil | `fixed_basis.py`: `solve_pencil` |
| Sampled Ritz enclosure diagnostic | NWQLib | Pauli L1 bound and Rayleigh–Ritz interlacing | `fixed_basis.py`: `processed_pauli_enclosure` |
| Gradient screening with $\langle[A,A_i]\rangle$ | [Grimsley et al. (2019)](https://arxiv.org/abs/1812.11173v2)<br>[Anastasiou et al. (2023)](https://arxiv.org/abs/2306.03227v3)<br>NWQLib screens only unselected generators, while step 7 of [Grimsley et al. (2019)](https://arxiv.org/abs/1812.11173v2) keeps selected operators in the pool. | [Grimsley et al. (2019)](https://arxiv.org/abs/1812.11173v2), Sec. II.B, steps 5–7, pp. 3–4<br>[Anastasiou et al. (2023)](https://arxiv.org/abs/2306.03227v3), Eq. (2), p. 3 | `adapt_inputs.py`: `prepare_adapt_inputs`<br>`adapt_acquisition.py`: `drive_adapt`, `_screen_gradients`, `_offset_free_column` |
| Commutator table shared by the pool: sorted distinct labels, member rows in label order, its byte count and the equality of its rows, gradients and groups with the per-member expansion | NWQLib | Derivation in the docstrings of `CommutatorTable` and `commutator_table` | `adapt_inputs.py`: `commutator_table`, `CommutatorTable`, `_label_keys`, `_commutator_arrays` |
| Surrogate product state, fixed angle and two new basis states per selection | [Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3) | Main text, p. 4<br>METHODS, p. 9 | `adapt_acquisition.py`: `basis_chains`<br>`adapt.py`: `ADAPT` |
| Bounded Ritz growth: examined extensions, CX count bound, score $(\sqrt{\delta^2+4\rho^2}-\delta)/2$ and sampled eligibility | NWQLib | Round-robin examination, whole-chain comparison, the CX table, the two-state Rayleigh–Ritz bound and the first- and second-order change of $\eta$ in the docstrings of `frontier`, `generator_cx_count`, `reference_cx_bound`, `candidate_score`, `ritz_gain`, `overlap_proxy`, `eta_gradients`, `sampled_metric` and `sampled_eligibility` | `bounded_growth.py`: `frontier`, `reference_cx_bound`, `current_projection`, `candidate_score`, `ritz_gain`, `overlap_proxy`, `eta_gradients`, `sampled_metric`, `sampled_eligibility`<br>`fermionic_circuits.py`: `generator_cx_count`<br>`adapt.py`: `BoundedRitzGrowth`<br>`adapt_acquisition.py`: `drive_adapt` |
| Flat-counter stop | [Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3) | METHODS, p. 9, $T=\min(T_{\mathrm{auto}},T_{\mathrm{usr}})$, with $T_{\mathrm{auto}}$ equal to 20% of the unselected operators | `adapt.py`: `ADAPT`<br>`adapt_acquisition.py`: `drive_adapt` |
| Intermittent, truncated BFGS optimization | [Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3) | App. H, p. 17<br>Table III caption, p. 8 | `optimization.py`: `optimize_product` |
| Distinct optimizer inputs and the measurements needed for the current step | NWQLib | [Continue and reanalyze](#continue-and-reanalyze) | `adapt_acquisition.py`: `drive_adapt` |
| Classical product energy and its Taylor-model gradient | NWQLib | Normalized adjoint of the fixed-step Taylor factors, derivation in the `normalized_taylor_energy_gradient` docstring | `optimization.py`: `normalized_taylor_energy_gradient`, `taylor_action_derivative`<br>`adapt_acquisition.py`: `_classical_energy_gradient` |
| Generalized parameter-shift rule | [Wierichs et al. (2022)](https://arxiv.org/abs/2107.12390v3) | Sec. 2.1, Eqs. (1)–(3)<br>Sec. 3.2, Eqs. (16)–(18)<br>Sec. 3.4, Eq. (24)<br>App. B.1 | `optimization.py`: `_generator_shift_rule` |
| Pauli insertion derivative | [Schuld et al. (2019)](https://arxiv.org/abs/1811.11184v1), for the two-eigenvalue identity<br>NWQLib for inserting after the complete exponential ([Proposition 15](../mathematics.md#r15)) | Sec. III.A, Theorem 1, Eq. (8), and Eqs. (13)–(14), pp. 3–4<br>Sec. III.B, Eqs. (16)–(17), p. 5 | `optimization.py`: `_generator_shift_rule`<br>`adapt_acquisition.py`: `construct_adapt` |
| Spin-orbital order and default spin-adapted GSD pool | [Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3)<br>[Magoulas and Evangelista (2026)](https://arxiv.org/abs/2511.13485v2) | [Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3), App. E, Eqs. (E1)–(E3), p. 13<br>[Magoulas and Evangelista (2026)](https://arxiv.org/abs/2511.13485v2), Sec. III, Eqs. (3), (6), (7) | `fermionic_pool.py`: `enumerate_spin_adapted_gsd_pool` |
| UCCSD-SD, QEB-SD and OVP-CEO pools | [Romero et al. (2019)](https://arxiv.org/abs/1701.02691v2)<br>[Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3)<br>[Yordanov et al. (2021)](https://arxiv.org/abs/2011.10540v2)<br>[Ramôa et al. (2025)](https://arxiv.org/abs/2407.08696v3) | [Romero et al. (2019)](https://arxiv.org/abs/1701.02691v2), Eqs. (8)–(9), p. 3, and Eq. (17), p. 4<br>[Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3), App. E, Eqs. (E4)–(E5), p. 13<br>[Yordanov et al. (2021)](https://arxiv.org/abs/2011.10540v2), Eqs. (17)–(18), p. 6<br>[Ramôa et al. (2025)](https://arxiv.org/abs/2407.08696v3), Sec. II.B.3, Eqs. (23)–(24), p. 8 | `fermionic_pool.py`: `enumerate_uccsd_sd_pool`, `enumerate_qeb_sd_pool`, `enumerate_ceo_ovp_pool` |
| Orientation, $\sqrt{2}$ normalization, factor order and signs of the compact circuits | [Magoulas and Evangelista (2026)](https://arxiv.org/abs/2511.13485v2)<br>[Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3) | [Magoulas and Evangelista (2026)](https://arxiv.org/abs/2511.13485v2), Sec. III, Eqs. (2), (5)–(7), p. 4, and Sec. V, text after Eq. (15), p. 6<br>[Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3), App. E, Eqs. (E2), (E3) and (E8), p. 13 | `fermionic_circuits.py`: module docstring, `_append_excitation` |
| Pair/split double circuit | [Magoulas and Evangelista (2026)](https://arxiv.org/abs/2511.13485v2) | Sec. V, Eqs. (14)–(15), (21), (22), (25)–(27), pp. 6–7 | `fermionic_circuits.py`: `build_generator_circuit` |
| Four-distinct double circuits | [Magoulas and Evangelista (2026)](https://arxiv.org/abs/2511.13485v2) | Sec. VI, Table I, p. 13, and Table II, p. 14<br>Supplemental Tables SI–SII, pp. S16–S18 | `fermionic_circuits.py`: `build_generator_circuit` |
| Shared-index double circuits | NWQLib ([Proposition 16](../mathematics.md#r16)) | Exact block synthesis with fermionic swaps and Givens rotations | `fermionic_circuits.py`: `_append_shared_index` |
| Classical generator exponential $\exp(\theta A)$ | NWQLib | Scaled degree-18 Taylor steps with `||step A|| <= 1/2`, derivation beside `GENERATOR_TAYLOR_DEGREE` | `fermionic_pool.py`: `apply_generator_exponential`, `_taylor_steps`<br>`adapt_actions.py`: `packed_exponential`, the same steps on the classical Plan's packed tables |
| Residual nearness interval and Kato–Temple heuristic | NWQLib, from standard Hermitian residual bounds ([Result 17](../mathematics.md#r17)) | Derivation in the residual-metrics docstring | `adapt_verification.py`: `_residual_metrics`, `verify` |
| Sector expectations with $S^2=S_{-}S_{+}+S_z(S_z+1)$ | NWQLib | Interleaved spin-orbital order of the default pool | `sector.py`: `sector_expectations`<br>`fermionic_pool.py`: `apply_spin_squared` |
| Byte and work formulas | NWQLib | Units in [Byte and work budgets](../CODE_TOUR.md#byte-and-work-budgets). Each function maps every term of its formula to the arrays or passes it counts and names any untuned limit term | `pencil.py`: `_projected_solve_bytes`, `_projected_solve_work`<br>`fixed_basis.py`: `FixedGCIM.plan`, `_plan_classical`, `_GroupedPass`, `group_requirements`, `read_groups`<br>`adapt.py`: `_construction`, `selected_kernels`, `generator_pool_slot_bound`<br>`adapt_records.py`: `_exponential_action_work`, `_energy_gradient_work`<br>`adapt_actions.py`: `action_requirements`, `build_action_tables`, `action_sizes`, `query_work`<br>`adapt_inputs.py`: `_pool_enumeration_requirements`, `_commutator_arrays`<br>`adapt_acquisition.py`: `bind_classical`<br>`adapt_verification.py`: `verify`, `_state_frontier`<br>`sector.py`: `_sector_work`<br>`fermionic_pool.py`: `_reference_pool_size` |
| Molecular Hamiltonian and RHF orbital signs | NWQLib, with PySCF RHF and integrals | `ORBITAL_PHASE_RELATIVE_THRESHOLD` convention | `chemistry.py`: `build_gcim_chemistry_problem` |

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Anastasiou, P. G., Mayhall, N. J., Barnes, E., & Economou, S. E. (2023). How to really measure operator gradients in ADAPT-VQE. [arXiv:2306.03227v3](https://arxiv.org/abs/2306.03227v3)
- Epperly, E. N., Lin, L., & Nakatsukasa, Y. (2022). A theory of quantum subspace diagonalization. SIAM Journal on Matrix Analysis and Applications, 43(3), 1263–1290. [arXiv:2110.07492v2](https://arxiv.org/abs/2110.07492v2)
- Grimsley, H. R., Economou, S. E., Barnes, E., & Mayhall, N. J. (2019). An adaptive variational algorithm for exact molecular simulations on a quantum computer. Nature Communications, 10(1), 3007. [arXiv:1812.11173v2](https://arxiv.org/abs/1812.11173v2) [doi:10.1038/s41467-019-10988-2](https://doi.org/10.1038/s41467-019-10988-2)
- Higham, N. J. (2002). Accuracy and Stability of Numerical Algorithms (2nd ed.). SIAM. [doi:10.1137/1.9780898718027](https://doi.org/10.1137/1.9780898718027)
- Magoulas, I., & Evangelista, F. A. (2026). Spin-Adapted Fermionic Unitaries: From Lie Algebras to Compact Quantum Circuits. [arXiv:2511.13485v2](https://arxiv.org/abs/2511.13485v2)
- Ramôa, M., Anastasiou, P. G., Santos, L. P., Mayhall, N. J., Barnes, E., & Economou, S. E. (2025). Reducing the Resources Required by ADAPT-VQE Using Coupled Exchange Operators and Improved Subroutines. npj Quantum Information, 11, 86. [arXiv:2407.08696v3](https://arxiv.org/abs/2407.08696v3)
- Romero, J., Babbush, R., McClean, J. R., Hempel, C., Love, P. J., & Aspuru-Guzik, A. (2019). Strategies for quantum computing molecular energies using the unitary coupled cluster ansatz. Quantum Science and Technology, 4(1), 014008. [arXiv:1701.02691v2](https://arxiv.org/abs/1701.02691v2)
- Schuld, M., Bergholm, V., Gogolin, C., Izaac, J., & Killoran, N. (2019). Evaluating analytic gradients on quantum hardware. Physical Review A, 99, 032331. [arXiv:1811.11184v1](https://arxiv.org/abs/1811.11184v1)
- Wierichs, D., Izaac, J., Wang, C., & Lin, C. Y.-Y. (2022). General parameter-shift rules for quantum gradients. Quantum, 6, 677. [arXiv:2107.12390v3](https://arxiv.org/abs/2107.12390v3)
- Yordanov, Y. S., Armaos, V., Barnes, C. H. W., & Arvidsson-Shukur, D. R. M. (2021). Qubit-excitation-based adaptive variational quantum eigensolver. Communications Physics, 4, 228. [arXiv:2011.10540v2](https://arxiv.org/abs/2011.10540v2)
- Yoshioka, N., Amico, M., Kirby, W., Jurcevic, P., Dutt, A., Fuller, B., Garion, S., Haas, H., Hamamura, I., Ivrii, A., Majumdar, R., Minev, Z., Motta, M., Pokharel, B., Rivero, P., Sharma, K., Wood, C. J., Javadi-Abhari, A., & Mezzacapo, A. (2025). Diagonalization of large many-body Hamiltonians on a quantum processor. Nature Communications, 16(1), 5014. [arXiv:2407.14431v3](https://arxiv.org/abs/2407.14431v3) [doi:10.1038/s41467-025-59716-z](https://doi.org/10.1038/s41467-025-59716-z)
- Zheng, M., Peng, B., Li, A., Yang, X., & Kowalski, K. (2024). Unleashed from constrained optimization: quantum computing for quantum chemistry employing generator coordinate inspired method. npj Quantum Information, 10, 127. [arXiv:2312.07691v3](https://arxiv.org/abs/2312.07691v3) [doi:10.1038/s41534-024-00916-8](https://doi.org/10.1038/s41534-024-00916-8)
- Zheng, M., Peng, B., Wiebe, N., Li, A., Yang, X., & Kowalski, K. (2023). Quantum algorithms for generator coordinate methods. Physical Review Research, 5(2), 023200. [arXiv:2212.09205v1](https://arxiv.org/abs/2212.09205v1) [doi:10.1103/PhysRevResearch.5.023200](https://doi.org/10.1103/PhysRevResearch.5.023200)
