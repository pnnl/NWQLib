# GCiM guide {#gcim}

[Choose a basis and read the energy](gcim.md) · [API](../api/algorithms/gcim.md)

Use `FixedGCIM` when you have trial states and want the lowest energy in their span, and `ADAPT` when you have a reference state and a generator pool, such as the spin-adapted fermionic pool for [chemistry](#chemistry-inputs-and-reference-energies), and want the basis chosen for you. [Chebyshev Lanczos](lanczos.md) instead builds its trial space from one initial state and powers of the operator, and [QPE](qpe.md) estimates an eigenphase or energy from controlled time evolution of a prepared state.

<a id="gcim-and-adapt"></a>GCiM, the generator-coordinate-inspired method, computes the smallest eigenvalue of the projected generalized eigenproblem $Hf=ESf$, where $E$ is the projected eigenvalue, $f$ its coefficient vector, $H_{ij}=\langle\phi_i|A|\phi_j\rangle$ and $S_{ij}=\langle\phi_i|\phi_j\rangle$ for normalized basis states $\phi_i$ and the Hermitian operator $A$. This eigenproblem is the projected Hill–Wheeler equation of [Zheng et al. (2023)](https://arxiv.org/abs/2212.09205v1), Eq. (13). `result.eigenvalue` is the smallest projected value after the overlap directions whose eigenvalues are at or below a cutoff are removed, and it does not establish the full-space ground energy.

`FixedGCIM` uses basis states you supply. `ADAPT` grows the basis from a reference state and a pool of anti-Hermitian generators. By default it adds in each round the unselected generator $A_j$ with the largest absolute gradient $\langle[A,A_j]\rangle$ on the current product state ([Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3), main text p. 4 and Methods p. 9). Here the product state after $k$ selections is

```math
|\chi_k\rangle=\exp(\theta_k A_{j_k})\cdots\exp(\theta_1 A_{j_1})|\phi_{\rm ref}\rangle
```

where $|\phi_{\rm ref}\rangle$ is the normalized reference, $j_1,\ldots,j_k$ are the selected pool indices in order and $\theta_\ell$ is the real angle of the $\ell$th selected generator.

| Guide | What to look up |
| --- | --- |
| [GCiM matrix elements and shot allocation](gcim_measurements.md) | Count [circuits and shots](gcim_measurements.md#number-of-circuits-and-shots), divide a [pilot and main budget](gcim_measurements.md#pilot-and-main-shot-allocation) or diagnose a [refused overlap matrix](gcim_measurements.md#when-the-overlap-matrix-is-refused). |
| [ADAPT-GCiM basis growth and verification](gcim_adapt.md) | Choose [generators](gcim_adapt.md#generator-pools), compare [bounded Ritz growth](gcim_adapt.md#bounded-ritz-growth) with gradient selection, [resume](gcim_adapt.md#continue-and-reanalyze) or [verify](gcim_adapt.md#verify-an-adapt-result). |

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

Quantum FixedGCIM and ADAPT use the same `input_conversion="auto"|"dense_pauli"` option as [Lanczos](lanczos_guide.md#choose-input-access-and-understand-its-cost). Automatic conversion accepts only explicit dense matrices of original dimension at most 16. This limit does not apply to compact Pauli inputs. Choose `dense_pauli` explicitly for a sparse matrix in quantum execution or for a sparse custom ADAPT generator. For example, a finite custom generator is accepted under the same byte limit in `ADAPT(initial_state=[1, 1], pool=(csr_matrix([[0., 1.], [-1., 0.]]),), input_conversion="dense_pauli")`.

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

The first one or two `eigenvalues` are the `offset_free_eigenvalues` plus $c$, rounded once each, so two Ritz values that round to the same physical value stay distinct in `offset_free_eigenvalues`. [Pilot and main shot allocation](gcim_measurements.md#pilot-and-main-shot-allocation) and the score of [bounded Ritz growth](gcim_adapt.md#bounded-ritz-growth) use these offset-free values.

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

## Choose the measurement and the basis {#choose-the-measurement-and-the-basis}

The rows that choose `quadratures`, `pair_preparation` or `matrix_measurement` change only how the matrix elements of a fixed basis are measured. They keep the ideal $H$ and $S$, so with exact readout they give the same Ritz values up to rounding. The circuits, the settings, the shots and the finite-shot covariance differ between these rows. `PencilSampling` keeps the basis and the settings and chooses the shots of each setting from a pilot stage. Bounded Ritz growth builds a different basis and therefore solves a different projected problem.

| Input or construction | Recommended or default | Evidence |
| --- | --- | --- |
| Real $A$, occupation, product or real-vector states and, for ADAPT, generators whose exponentials are real at real angles, as for chemistry with the built-in pools | `quadratures="auto"`, the default, which resolves to real-only measurement ([Sampled, real-only](gcim_measurements.md#how-matrix-elements-are-obtained)) | E1 |
| Complex amplitudes, a supplied circuit or a QFD basis | `quadratures="auto"`, which resolves to complex measurement | E2 |
| Basis states whose preparations begin with the same blocks, such as nested ADAPT chains and their common reference | `pair_preparation="prefix"`, the default | E3 |
| Supplied states with no common leading block | The same `"prefix"` request, which then controls both preparations of the pair | E4 |
| A Pauli Hamiltonian with fewer qubit-wise commuting groups than terms | `matrix_measurement="grouped"`, the default | E5 |
| ADAPT with an occupation reference and a pool that passes the vacuum rule, when controlled generators are costly | Try `pair_preparation="vacuum_reference"` | E3 |
| ADAPT with shallow chains and a pool that passes the vacuum rule | Compare `pair_preparation="vacuum_restore"` on your circuits | E3 |
| Settings whose contributions to the energy variance differ widely, with enough shots for a pilot stage | Compare `sampling=PencilSampling(...)` with uniform shots at the same total, because it can lower the median error and raise the large errors ([Pilot and main shot allocation](gcim_measurements.md#pilot-and-main-shot-allocation)) | E6 |
| ADAPT whose product chain would exceed the circuit depth you can run | `basis_growth=BoundedRitzGrowth(...)`, which changes the basis | E7 |

Each row rests on one comparison on one input of one or two system qubits, run with NWQLib 1.0.3.post2, Python 3.12.14, Qiskit 2.6.0 and Aer 0.18.0 on macOS arm64. A sampled comparison is one run with seed 7, so its energies carry a sampling error that one run does not measure. These energies rank no option. No comparison used a noisy device or a noise model, so none shows a smaller device error. Gate counts and depths are those of the circuits compiled for Aer's statevector target. Qubit routing and the gate set of another target can change them.

- **E1.** FixedGCIM on $A=0.5\,ZZ+ZI+0.7\,IZ+0.3\,XX+0.2\,XI$ of [Bounded Ritz growth](gcim_adapt.md#bounded-ritz-growth), whose terms the library places in $G=3$ groups. The basis is `ingest_occupation(bits, num_qubits=2)` for `bits` (0, 0), (0, 1) and (1, 1), with 4096 shots per setting on Aer's counts simulator. `"auto"` resolves to real-only measurement with 18 settings and 73,728 shots, and `quadratures="complex"` measures 27 settings with 110,592 shots. For $b=3$, $b(b+1)G/2$ gives the 18 settings and $b^2G$ the 27. The two sampled values, −1.2320 and −1.2231, lie on either side of the value −1.2270 that exact readout gives for the same basis.
- **E2.** FixedGCIM on $A=\operatorname{diag}(1,-1)$ with the basis $(1,1)/\sqrt2$, $(1,i)/\sqrt2$ of the first example and 1000 shots. Planning resolves complex measurement and names, in `reason`, the vector with a complex amplitude. Here $H_{01}=(1-i)/2$ has the imaginary part $-1/2$, which real-only measurement would record as zero. QFD always measures both parts ([QFD](qfd_guide.md#measure-h-and-s)).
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

    The two values, −1.2329 and −1.2348, against −1.2270 from exact readout of the same basis, come from one run each and show no difference in accuracy. The pilot shots count toward the total. The local variance that the allocation predicts, 2.7e-4 in squared energy units, is not a confidence bound. [Pilot and main shot allocation](gcim_measurements.md#pilot-and-main-shot-allocation) repeats this total and pilot fraction over 300 seeds on another two-qubit input.

- **E7.** The example of [Bounded Ritz growth](gcim_adapt.md#bounded-ritz-growth), with exact readout on Aer, against the default growth with the same pool, $\theta=\pi/8$ and `max_iterations=3`. Bounded growth ends with four chains whose CX count bounds are at most 2, and gives −1.2769679189111813. The default growth selects all three generators and ends with six basis states, and gives −1.2769679189111725. Both runs prepared 21 queries.

    Both values equal the lowest eigenvalue −1.2769679 of $A$ up to roundoff, because both bases span the two-qubit space. The default product chain here also needs at most two CX gates, so the example shows the two bases and their cost, not a depth saving. On a larger problem the two methods solve different projected problems and can give different energies.

## Chemistry inputs and reference energies {#chemistry-inputs-and-reference-energies}

`build_gcim_chemistry_problem(...)` returns the molecular Hamiltonian, the occupation ordering and an explicit set of reference energies, which holds the RHF energy and the energy or status of each requested MP2, CCSD and CASCI reference. Its `eigenproblem()` keeps Hartree units and the recorded constant offset, `reference_state()` returns the RHF occupation state, and `adapt_method(...)` starts from it. MP2, CCSD and CASCI run only when requested. `reference_methods` takes one name, as in `reference_methods="mp2"`, or a tuple of names, as in `("mp2", "ccsd")`, in any letter case, and CASCI needs `active_space`.

Give the geometry in Angstrom, the default, or in Bohr with `unit="Bohr"`, either name in any letter case. The builder refuses any other unit, such as nm, and any reference method other than MP2, CCSD and CASCI, before PySCF reads the geometry. It records the parsed atom labels and coordinates in `metadata["geometry"]` and their unit in `metadata["unit"]`. These coordinates remain available if the input file changes. `to_dict()` returns copies of the metadata and the reference energies, which you can edit or export without changing the result.

Use a finite, nonnegative `coefficient_cutoff` in Hartree for the fermionic and Pauli coefficients. For `active_space=(n, m)` in a molecule with $N$ electrons, the frozen core occupies $(N-n)/2$ doubly occupied orbitals. The core and the $m$ active orbitals must fit in the atomic orbital basis. The builder checks that upper bound before RHF and then checks the actual number of molecular orbitals, which can be smaller if the atomic orbitals are linearly dependent.

One build serves several methods without another RHF calculation. Pass `data.reference_state()` as the `initial_state` of `Lanczos` or `QFD` with `data.eigenproblem()` as the target, and [`chemistry_evolution_terms(data)`](qfd_guide.md#evolve-with-fermionic-blocks-from-chemistry-integrals) for the fermionic evolution of QFD. For QSCI, `data.active_space_problem()` and `data.qsci_method()` give the Problem with fixed alpha and beta electron numbers and the matching reference ([Build the Problem from a molecule](qsci_guide.md#build-the-problem-from-a-molecule)). `metadata["coefficient_cutoff"]` and `metadata["mapping"]` record how `hamiltonian` was formed, and `metadata["orbital_basis"]` names the orbitals by their coordinates.

Molecular-orbital signs from the eigensolver are arbitrary and can differ between LAPACK builds, and each orbital's sign fixes the sign of the generators that contain it. The builder therefore makes the first AO coefficient of each orbital above `ORBITAL_PHASE_RELATIVE_THRESHOLD` of its largest magnitude positive. This removes the dependence on the eigensolver's sign choice and the generator sign flips that choice could cause. The convention fixes signs only. Degenerate orbitals can still be returned in another rotation of their subspace. Binary64 rounding can still decide between generators whose gradients tie in exact arithmetic ([Adaptive generator coordinates](gcim_adapt.md#adaptive-generator-coordinates)).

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
| Six-qubit ring tie ([Adaptive generator coordinates](gcim_adapt.md#adaptive-generator-coordinates)) | Classical ADAPT with `max_iterations=1` and seed 7, the Hamiltonian passed through `ingest_pauli` as stated, read from the first round's gradients in `result.history`. | Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1, Qiskit 2.5.2 and Aer 0.17.2 on macOS arm64. |
| Chemistry reference energies ([Chemistry inputs and reference energies](#chemistry-inputs-and-reference-energies)) | The example as shown. | PySCF 2.14.0, with Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1, Qiskit 2.5.2 and Aer 0.17.2. |
| Overlap noise on H2 ([Size of the sampling noise in the overlap](#overlap-noise)) | QFD on H2 at 0.74 Å in STO-3G with `time_step=0.5`, powers 0, 1 and 2, 4096 shots per setting and 40 seeds, compared with exact readout of the same basis. Results in the note below the table. | Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1, Qiskit 2.6.0 and Aer 0.18.0 on macOS arm64. |
| `PencilSampling` against uniform shots ([Pilot and main shot allocation](gcim_measurements.md#pilot-and-main-shot-allocation)) | Aer's counts simulator without a noise model, one pilot fraction per row and no tuning, with `OMP_NUM_THREADS=1`. Inputs in the note below the table. | Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1, Qiskit 2.6.0 and Aer 0.18.0 on macOS arm64. |
| ADAPT planning scale ([ADAPT queries](#adapt-queries)) | Hydrogen chains with 1.5 Å spacing in STO-3G, `adapt_method(pool="spin_adapted_sd", theta=pi/4, max_iterations=8)`, seed 1, planning only. | Two sets of versions, in the note below the table. |
| Energy scale of three molecular Hamiltonians ([Defaults and stopping](gcim_adapt.md#defaults-and-stopping)) | `plan.reconstruction.energy_scale` of classical ADAPT with `pool="spin_adapted_sd"`, from `build_gcim_chemistry_problem` in STO-3G, planning only. Molecules in the note below the table. | PySCF 2.14.0, Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1, Qiskit 2.6.0 and Aer 0.18.0, `OMP_NUM_THREADS=1`, macOS arm64. |

**Overlap noise on H2.** Every estimate was `"available"` with population `"fixed_design"`. The RMS of the realized $\lVert\hat S-S\rVert_F$ was 0.0356 and the median `frobenius_rms` 0.0385.

**`PencilSampling` against uniform shots.** Uniform shots round down to whole shots per setting, 15 to 30 shots below the total. The QFD row uses `time_step=1.3`, powers 0, 1 and 2 and the reference $(0.8,0.2,0.5i,0.1)$ before normalization. H2 and H4 are the molecular inputs of [QFD](qfd.md) at 184,320 and 2,543,616 total shots.

**ADAPT planning scale.** Pool, term and row counts from H6 to H10 used Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1, Qiskit 2.6.0 and Aer 0.18.0. The H6 table, its distinct labels, groups, memory, times and saved size used Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1, Qiskit 2.6.2 and Aer 0.18.2, one process per measurement. Footprint is the macOS physical footprint, and the reopening peak is the traced Python and NumPy allocation. `OMP_NUM_THREADS=1`, on macOS arm64 with 36 GiB of memory.

**Energy scale of three molecular Hamiltonians.** H4 is a chain with 2 Å spacing. Hydrogen fluoride has a bond length of 0.917 Å, with `active_space=(8, 5)` for the frozen core and no active space for all electrons.

## Limits

- The eigenvalue is a projected value and does not establish the full-space ground energy ([Read the result](#inspect-numerical-diagnostics-and-error-bounds)).
- The default total-error assessment remains `INCONCLUSIVE`, because six error sources have no automatic bound.
- The sampled enclosure diagnostic is not a sampling or accuracy bound. `overlap_noise` is a variance diagnostic that changes no cutoff, kept rank or assessment ([Size of the sampling noise in the overlap](#overlap-noise)).
- The local variance of `PencilSampling` is a linear model that can understate the error at an unchanged kept rank. At the same total shots the allocation can raise the large errors while it lowers the median ([Pilot and main shot allocation](gcim_measurements.md#pilot-and-main-shot-allocation)).
- Quantum ADAPT planning with a named pool forms a commutator table that grows quickly with the qubits, and only the checks made while the table is built bound it ([ADAPT queries](#adapt-queries)). ADAPT supports at most 64 qubits.
- ADAPT's defaults and flat-counter stopping are operational settings, not convergence guarantees, and fixed-angle results depend on the sign of each generator ([Defaults and stopping](gcim_adapt.md#defaults-and-stopping)).
- The bounded Ritz growth score is a lower bound on the decrease of an exact solve of the current kept subspace together with the extension's part outside it, not a ranking by the energy of the next solve. Its stop reasons are operational. With shots its eligibility rule is empirical and assumes independently measured settings, not a confidence interval or an independence proof, and the sampled score is not a validated energy decrease ([Bounded Ritz growth](gcim_adapt.md#bounded-ritz-growth)).
- A zero residual can belong to an excited state, and sector expectations are not membership proofs ([Verify an ADAPT result](gcim_adapt.md#verify-an-adapt-result)).
- Quantum execution with exact readout needs a target that runs the pair computations, such as Aer's statevector target or NWQ-Sim's CPU/SV target.
- Chemistry reference energies give context and no error bound.

[Limitations and open work](../ROADMAP.md#gcim) lists the open items for this method.

## Numerical scope and planning limits

Classical GCiM fills normalized trial columns $V$ and shifted actions $W=(A-cI)V$ in two preallocated complex arrays, which together hold at most $32bd$ bytes for $b$ trial columns of length $d$, the original operator dimension. Here $A$, $c$ and $I$ are as in [How matrix elements are obtained](gcim_measurements.md#how-matrix-elements-are-obtained). A state object that appears more than once in the basis shares one stored column and action.

Conjugating inner products form $H_0=V^\dagger W$ and $S=V^\dagger V$ without an additional state block. The projection's byte count adds the $b$-by-$b$ matrices and the preparation, operator and action workspace. The stored physical Hamiltonian is $H=H_0+cS$.

Each input form acts on the columns in its own way:

- Pauli input acts on all columns with one grouped Pauli action.
- Dense input is shifted in row blocks, each copied into the same buffer.
- CSR and CSC input is shifted once per Run into one read-only sparse matrix, which holds a full copy of the stored values. It shares the index pattern of the input only when every diagonal entry is stored. Its bytes are given in [Engineering constants](../ENGINEERING_CONSTANTS.md).

The ordered columns and their complete pencil $(V^\dagger(A-cI)V,\,V^\dagger V)$ are kept, also when the columns are linearly dependent.

ADAPT checks each projected solve on its current basis. Default growth starts from the reference and lists $2k$ states after $k\ge1$ selections. With [bounded Ritz growth](gcim_adapt.md#run-limits-and-resume), each accepted extension adds one state.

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

Reanalysis and saving check the saved parts of each query's observations against the obtained data and do not run the quantum circuits again ([saved run mechanics](../development/archives.md#adapt-reanalysis-of-saved-chunks)).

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
| Distinct optimizer inputs and the measurements needed for the current step | NWQLib | [Continue and reanalyze](gcim_adapt.md#continue-and-reanalyze) | `adapt_acquisition.py`: `drive_adapt` |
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
