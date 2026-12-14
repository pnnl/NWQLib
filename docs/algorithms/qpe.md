# QPE

<a id="quantum-phase-and-energy-estimation"></a>The quantum phase estimation (QPE) methods estimate an eigenvalue of a Hamiltonian $H$, or an eigenphase of a unitary $U$, from the signal $z_p=\langle\psi|U^p|\psi\rangle$ of a prepared state $\psi$. For a Hamiltonian, $U=e^{-i\tau H}$ with the time step $\tau$ in inverse energy units ($\hbar=1$) from [Time step and energy range](#time-step-and-energy-range). Real and imaginary Hadamard tests give $z_p$ ([Ding and Lin (2023)](https://arxiv.org/abs/2211.11973v2), Fig. 1 and Eqs. (4)–(5)). Each method estimates a different quantity.

- `QCELS` fits one complex exponential $z_p\approx ae^{-ip\theta}$ at integer powers $p$ and returns the energy $\theta/\tau$ ([Ding and Lin (2023)](https://arxiv.org/abs/2211.11973v2), Eqs. (2) and (9)–(12), [Result 3](../mathematics.md#r3)).
- `SPE`, statistical phase estimation, estimates the lowest energy in the prepared spectral support from the first point where a filtered estimate of the spectral cumulative distribution crosses half a declared lower bound $\eta$ on the target component's probability ([Wan et al. (2022)](https://arxiv.org/abs/2110.12071v2), Eqs. (2) and (6) and Algorithm 1, [Result 4](../mathematics.md#r4)).
- `RFE`, randomized Fourier estimation, draws powers uniformly, forms sampled Fourier coefficients of the signal at $K$ frequencies $j=0,\dots,K-1$ and returns the grid angle $2\pi j/K$ of the frequency whose sampled coefficient has the largest magnitude ([Kshirsagar et al. (2024)](https://arxiv.org/abs/2209.11322v3), Eqs. (5)–(7) and Algorithm 1, [Result 4](../mathematics.md#r4)). If the sampled powers force equivalent peaks on that grid, [RFE](#rfe) reports the ambiguity.
- `RWPE`, random-walk phase estimation, updates a Gaussian estimate of the phase from one measured bit per step and reports its mean with a Gaussian interval ([Granade and Wiebe (2022)](https://arxiv.org/abs/2208.04526v1), Eq. (7) and Algorithm 1, [Result 5](../mathematics.md#r5)).

The preparation determines which part of the spectrum is observed. A single-mode estimate establishes neither that the value is the ground energy nor that it covers the dominant component. The four methods share the controlled-power construction and the execution steps. For the lowest eigenvalue in a trial space built from one initial state, use [Chebyshev Lanczos](lanczos.md), and for supplied or adaptively grown trial states, use [GCiM](gcim.md).

```python
from nwqlib import Eigenproblem, solve
from nwqlib.algorithms.qpe import QCELS, SPE, RFE, RWPE

problem = Eigenproblem(A=[[0.2, 0.0], [0.0, 0.7]])
result = solve(problem, method=QCELS(initial_state=[1, 0]), seed=7)
print(result.eigenvalue, result.phase)
```

```text
0.20000000000000012 0.8714285714285713
```

The prepared state $(1,0)$ is the eigenvector of eigenvalue 0.2, and `result.phase` reports its estimated phase for $U=e^{-i\tau H}$ as $(-0.2\tau/(2\pi))\bmod 1$ turns, up to estimation error ([Read the result](#meaning-of-the-result)). This default QCELS example runs a two-qubit circuit on the Aer simulator.

Replace `A` and `initial_state` to treat your own problem. Other method choices include `SPE(initial_state=[1, 0], overlap_lower_bound=1.)`, `RFE(initial_state=[1, 0])` and `RWPE(initial_state=[1, 0])`. The eigenvalue notebook (`examples/gcim_lanczos_qpe_eigenvalue_intro.ipynb`) applies QCELS to a stretched H4 chain together with ADAPT-GCiM and Lanczos.

## Choose an estimator

| Method | Returns | What its accuracy statement assumes | Interval | Default measurement work |
| --- | --- | --- | --- | --- |
| `QCELS` | Energy of a one-frequency least-squares fit to $z_p$ | The accuracy results of [Ding and Lin (2023)](https://arxiv.org/abs/2211.11973v2), Theorems 1–2, p. 14, assume $p_0>0.71$, the squared overlap of the preparation with the target eigenvector, and their data set uses consecutive powers (Eq. (6)). NWQLib does not check $p_0$ ([When the accuracy theorems apply](#qcels-validity)). | None | 22 elementary settings, two quadratures at each of 11 powers |
| `SPE` | First threshold crossing of a filtered cumulative distribution, used to estimate the lowest populated energy | A declared lower bound $\eta$ on the target component's probability, which planning does not verify. The search guarantee of [Wan et al. (2022)](https://arxiv.org/abs/2110.12071v2), Theorem 1 with Eq. (11), does not transfer to NWQLib's grid scan ([SPE](#spe)). | None | 32 paired draws, 64 quadrature draws |
| `RFE` | Grid angle $2\pi j/K$ of the frequency, among $K$ frequencies $j=0,\dots,K-1$, with the largest-magnitude sampled Fourier coefficient | For an eigenstate, Theorem 2.1 of [Kshirsagar et al. (2024)](https://arxiv.org/abs/2209.11322v3), p. 6, needs more than 1100 single-shot draws for any phase tolerance $\epsilon<\pi/2$ and failure probability $\delta_{\mathrm{RFE}}<1$. The default number of random power draws, $M=97$, is a finite workload without that guarantee ([RFE](#rfe)). | None | 97 paired draws, 194 quadrature draws |
| `RWPE` | Mean of a Gaussian phase estimate | The basic Gaussian walk of [Granade and Wiebe (2022)](https://arxiv.org/abs/2208.04526v1), Eq. (7), whose mean can move at most about 2.96 prior widths ([RWPE](#rwpe)). | Nominal 95-percent interval of the moment-matched Gaussian model | 14 one-shot steps |

The RWPE interval is neither a frequentist coverage interval nor a total physical-error bound ([Intervals and sampling error](#intervals-and-verification)).

## Inputs

The input is either an `Eigenproblem` together with `initial_state` on the method, or a `SpectralEstimation`, which holds its Hamiltonian or unitary and its initial state. With an `Eigenproblem`, each method requires `initial_state` and evolves the full operator. For an explicit trial subspace, use `FixedGCIM` with the corresponding basis. A `SpectralEstimation` already holds its initial state, so the method then rejects an `initial_state` of its own.

Changing the method's `initial_state` does not change the target of the `Eigenproblem`. With an initial state that is an excited eigenstate, the method can return that excited energy while the problem still asks for the smallest eigenvalue, and the [Result](../glossary.md#result), the analyzed output, states this limitation. RWPE needs a Hamiltonian, because its evolution times are not integer powers of a unitary ([RWPE](#rwpe)).

A small dense Hamiltonian $A$ whose dimension $D$ is not a power of two is padded to the next power of two with a Hermitian dummy block with diagonal entries $\operatorname{tr}(A)/D$, and the initial state is padded with zeros. The Result still refers to the original problem and initial state. A unitary is padded with an identity block. The eigendecomposition acts on the original block. Verification groups only those eigenvalues, including any physical eigenvalue that equals a padding value. Scalar targets use one control qubit and no system register or state-preparation block.

Dense input uses `ctrl_power="dense_exact"` by default. A Hamiltonian power is the exact spectral power, formed from one eigendecomposition shared by all powers, so the algorithmic error recorded for its controlled block is 0.

For a dense unitary input $A$, the powers are built from its unitary polar factor $V$. Every requested power, and every gap between consecutive powers of the controlled trajectory ([How the signal is measured](#how-the-signal-is-measured)), is a power of this same $V$, so the target operator at power $p$ is $V^p$.

A supplied dense unitary $A$ of dimension $D$ is checked with the computed singular values of the one SVD that also forms $V$. The check has three cases:

- $A$ is accepted when $\|A^\dagger A-I\|_2\le10^{-8}$.
- $A$ is refused when $\|A^\dagger A-I\|_2>D\cdot10^{-8}$.
- In between, $A$ is accepted exactly when every entry of $A^\dagger A-I$ is at most $10^{-8}$ in magnitude.

Every entry of a matrix is at most its spectral norm, which is at most $D$ times its largest entry, so the decision is that of the entrywise rule, except for an input whose defect lies within the rounding error of $10^{-8}$ or $D\cdot10^{-8}$. The value $10^{-8}$ is a screening window for matrices that are not unitary.

The accuracy statement concerns $V$. QPE estimates the eigenphases of $V$, and for $\eta=\|A^\dagger A-I\|_2<1$ the distance from $A$ to $V$ satisfies $\|A-V\|_2\le\eta/(1+\sqrt{1-\eta})$. The polar decomposition, the floating-point matrix powers and the synthesis of the controlled gates contribute numerical error. Each controlled matrix is synthesized as its unitary polar factor to binary64 rounding ([Controlled dense unitaries](../development/dense_synthesis.md#controlled-dense-unitaries)).

With an explicit `max_work=1_000_000_000`, each dense block fits on up to seven system qubits ([Numerical scope and planning limits](#numerical-scope-and-planning-limits)).

## Read the result {#meaning-of-the-result}

`result.phase` is in turns, in $[0,1)$, with $Uv=e^{2\pi i\,\mathrm{phase}}v$. For a Hamiltonian, $U=e^{-i\tau H}$, so `result.eigenvalue` is in the original matrix units and includes the minus sign of the conversion. Unitary-only input has no Hamiltonian eigenvalue without a chosen logarithm branch, and accessing that field raises `AttributeError`. `result.value` is `phase` for an `Eigenphase` output and `eigenvalue` otherwise.

SPE estimates a spectral edge from a threshold crossing on a finite grid. For a Hamiltonian it targets the lowest energy with weight in the preparation. For a supplied unitary it searches signed eigenangles $\theta$ in $[-\pi/2,\pi/2)$, where $Uv=e^{i\theta}v$. Suppose $U=e^{-i\tau H}$, $\tau>0$ and $\tau\lvert E\rvert<\pi/2$ for every populated energy $E$. Then $\theta=-\tau E$, so the lowest signed angle belongs to the **highest** populated energy. Supplying $H$ targets the lowest populated energy directly. Supplying $U^\dagger=e^{i\tau H}$ targets the corresponding angle $+\tau E$. The [overlap and filter conditions](#overlap-bound-and-filter-domain) govern how accurately the crossing locates that edge.

`estimator_value` is the value the estimator computes, an energy for a Hamiltonian and a signed eigenangle in $[-\pi,\pi)$ radians for a unitary. For the latter, `phase` is $(\texttt{estimator\_value}/(2\pi))\bmod 1$ turns. The phase and the interval are converted from it once. For an `Eigenphase` output from a Hamiltonian, the energy endpoints of the interval are multiplied by $-\tau/(2\pi)$, which reverses their order, and the interval is recentered around the reported phase. For an `Eigenvalue` output, the interval stays in energy units. The interval is not wrapped, because wrapping each endpoint separately would change its meaning. It is the estimator's own interval and neither bounds the total error nor identifies the ground state.

Exact readout computes each ancilla expectation without shot sampling, on the simulator or by classical execution, subject to numerical rounding. It is the default of QCELS, SPE and RFE when `shots` is not given.

For quantum execution with exact readout, each saved ancilla expectation of the executed trajectory must have magnitude at most 1 up to a binary64 roundoff window, or the observation is rejected. The window bounds roundoff in the saved expectation and is not an accuracy bound for the estimate ([Readout tolerance branches](../error_evidence.md#readout-tolerance-branches)). The circuit's [preparation record](../glossary.md#preparation-record) is the saved record of the circuit as it was built, with its operation counts. The window does not cover the operations or conditions that this record lists as [roundoff exclusions](../glossary.md#roundoff-exclusion), because the roundoff derivation does not treat them.

| Field | Meaning |
| --- | --- |
| `eigenvalue` | The energy in the original units. |
| `phase` | The eigenphase of $U$ in turns. |
| `value` | The requested output. |
| `estimator_value` | Energy in operator units for a Hamiltonian, or principal eigenphase in radians for a unitary. `None` when no estimate was identified. |
| `interval` | RWPE's nominal model interval, `None` for the other estimators ([Intervals and sampling error](#intervals-and-verification)). |
| `fit` | QCELS search record: effective grid, objective evaluations, residual and interval method. |
| `gaussian` | RWPE's Gaussian phase mean and standard deviation. |
| `exposure` | One `QPEExposure` per sampled SPE or RFE query (power and quadrature). It records the draw `multiplicity`, shots `requested` for one table, `selected_requested` for all tables in this analysis and `received` from those tables. |
| `requested_exposure_complete` | Whether `received` equals `selected_requested` for every sampled SPE or RFE query. |
| `minimum_effective_shots_per_draw` | The smallest `received/multiplicity` over the queries, as an exact (numerator, denominator) pair. |
| `rfe_coordinate_variance_upper` | Conditional shot variance bound in squared ancilla expectation units for each real and imaginary Fourier coordinate, under the assumptions below. It excludes uncertainty from drawing powers and gives no energy confidence interval. |
| `stop_reason` | Why measurement stopped or no estimate is identified. Also reports a QCELS alias or an RFE tie. |
| `missing` | The planned queries without data. |
| `complete` | Whether all planned data and an estimate are present (for RWPE, whether every planned step was processed). |

For QCELS, SPE and RFE with counts, `result = run.wait()` uses one measurement per setting. To [repeat one](../run_archives.md#additional-measurements), take its measurement as `source` from `result.data.observations.chunks` and call `extra = run.measure_extra(source)`. This repeats the original shot request. `run.analyze(additional=[extra])` computes a new estimate from the original tables and the one you added. It checks the analysis limits on all those tables. For each setting, subtract the total ones from the total zeros and divide the difference by the shots received to obtain the mean. QCELS keeps the same powers and grid.

Each additional table for an existing query costs 64 work units for pooling. It adds 256 bytes for QCELS or 128 bytes for RFE and SPE. For RFE and SPE, $T$ tables covering $Q$ distinct quadratures on a grid of $G$ points cost $64T+16GQ$ work units. Each quadrature enters the grid calculation once. Here $G$ is `num_frequencies` for RFE or `grid_size` for SPE. These counts apply to `max_work` and `max_bytes`. They do not measure elapsed time or total process memory.

For SPE and RFE, let $s$ be `plan.shots` and $m$ the number of draws of a power. Each table for one quadrature requests $P=sm$ shots and must return between 1 and $P$. Selecting $t$ tables gives `selected_requested` $=tP$. For example, two full tables of 8 shots each give `requested=8`, `selected_requested=16` and `received=16`. These extra shots leave the draw multiplicity at $m$.

Conditional on the drawn schedule, assume independent shots with the same mean $\mu$ for that setting. Suppose the choice of tables and the number $n$ of shots received are independent of their outcomes. A single $\pm1$ shot has variance $1-\mu^2$, so the mean of $n$ shots weighted by $m$ has expectation $m\mu$ and variance $m^2(1-\mu^2)/n$. Selecting a table because of the observed values can bias that mean and invalidate the variance bound.

Under those assumptions, when $n/m$ equals the same positive integer for every query, each query's shots can be divided equally among its draws. The pooled means then have the distribution obtained by measuring the draws separately with equal shots. A full extra table for just one quadrature changes its $n/m$ even when `requested_exposure_complete` is true.

NWQLib's two-qubit tests count the circuit submissions to Aer and their shots, verify multiplicities and check dense synthesis reuse without computing reference spectral weights. They do not establish mixed-spectrum accuracy or interval coverage.

## Intervals and sampling error {#intervals-and-verification}

QCELS returns `interval=None`, because the finite complex fit has no matched uncertainty model for the measurement. `result.fit` keeps its residual, effective grid and objective-evaluation count, and a flat objective has no identified estimate. SPE and RFE also return `interval=None`, because a cumulative-distribution crossing or a Fourier peak does not supply a confidence interval. RWPE reports the nominal 95-percent interval of its moment-matched Gaussian model, with its phase mean and standard deviation in `result.gaussian`. The Gaussian approximation, the prepared spectral weights and controlled-evolution error limit its interpretation. The interval is not a frequentist coverage or total physical-error guarantee.

A [`Plan`](../glossary.md#plan) is the construction and its costs, computed before any circuit exists. Its error model lists every QPE error source as unknown ([How a PASS is reached](../verification.md#how-a-pass-is-reached)).

`result.facts` holds the Result's [error evidence](../glossary.md#error-evidence), its error bounds, reference comparisons and check results. When QCELS returns an estimate from exact readout, the fixed schedule gives zero `sampling` error. If analysis returns no estimate, the Result gives no zero-error claim. It states the same zero for an RWPE Result that reports its prior without an update, with or without shots, because the prior uses no observation. A bit that the Run collected for an update it never applied, for example before a cancellation, enters neither the estimate nor this fact, and the Run still counts its shot. SPE and RFE average over randomly drawn frequencies or powers, and each RWPE update uses one random bit, which classical execution emulates from the exact signal. Their estimates can therefore change with the seed even with exact readout.

The sample-count conditions of [Wan et al. (2022)](https://arxiv.org/abs/2110.12071v2), Eq. (11), and of [Kshirsagar et al. (2024)](https://arxiv.org/abs/2209.11322v3), Theorem 2.1, control the sampling error. NWQLib attaches no bound derived from them, so `result.assess(component="sampling", ...)` stays INCONCLUSIVE with `sampling` among the remaining sources.

## Settings and measurement work {#scientific-choices-and-actual-cost}

| Method | Estimator controls and defaults | Meaning |
| --- | --- | --- |
| `QCELS` | `num_times=16`, `max_time=None`, `grid_size=4096` | Paired quadratures at power 0 and [positive integer powers](#qcels-schedule). The default window ends at 10. With `num_times=1`, the only positive power is 1. Complex least squares uses a finite grid with bounded bracket refinement. |
| `SPE` | Required `overlap_lower_bound`, `num_samples=32`, `fourier_degree=11`, `filter_beta=6`, `grid_size=4096` | Sample positive odd Fourier frequencies proportional to their coefficient magnitudes, measure paired quadratures, and locate the first crossing of $\eta/2$ by the approximate cumulative distribution. |
| `RFE` | `num_samples=97`, `num_frequencies=49` | Draw $M$ independent uniform powers from 0 through $K-1$, measure both quadratures for each draw, and select the largest sampled Fourier coefficient. |
| `RWPE` | `max_steps=14`, `prior_mean=0`, `prior_std=pi` | Basic Gaussian random walk with one datum per continuous-time experiment. Zero steps reports the prior without measurement. |

In the RFE row, $M$ is `num_samples` and $K$ is `num_frequencies`. SPE's maximum Fourier frequency is `2*fourier_degree+1`.

Each method also accepts these shared controls:

- `tau`, default `None`, chosen as [Time step and energy range](#time-step-and-energy-range) describes.
- `ctrl_power`, default `"auto"`, which picks `"trotter_error_budgeted"` for Pauli input and `"dense_exact"` otherwise.
- `ctrl_power_budget`, default `1e-3`, the operator-norm error allowed for each power.
- `pauli_pruning_rtol`, default `1e-12`.

`max_power` and `max_trotter_steps` default to `None`, no limit. When set, `max_power` caps the absolute evolution time in units of $\tau$, including RWPE's noninteger times, and `max_trotter_steps` caps the product-formula steps of each power ([Numerical scope and planning limits](#numerical-scope-and-planning-limits)).

QCELS, SPE and RFE fix their measurement schedule when the `Plan` is made, and by default they use exact readout of one controlled trajectory ([How the signal is measured](#how-the-signal-is-measured)). A positive `shots` sets the shots per elementary QCELS setting and per random SPE or RFE draw. An SPE or RFE setting drawn $m$ times therefore requests $m$ times `shots`, and backend limits on shots per circuit apply to that combined number. RWPE uses one shot per feedback step and defaults to 14 steps. It rejects a different requested shot count, because its update is defined for one Bernoulli datum.

The default shot workload is 22 elementary settings for QCELS and 14 one-shot measurements for RWPE. SPE draws 32 paired frequencies, so its 64 quadrature draws request 64 times `shots` coherent shots. RFE draws 97 paired frequencies, so its 194 quadrature draws request 194 times `shots` coherent shots. SPE and RFE make one query per distinct drawn (power, quadrature), so U distinct drawn powers give 2U queries. At RFE's defaults the expected number of distinct settings is about 84.7. With quantum execution and exact readout, every query is observed once, on one controlled trajectory. Each sampled query requests the combined shots of its draws.

Each quantum RWPE step uses one circuit and one shot. A [Run](../glossary.md#run) checks its remaining limits before preparing the next feedback query. The feedback angle depends on preceding outcomes. You can cancel the Run before reaching `max_steps`.

When a trajectory repeats controlled applications of one base unitary, the number of applications is the largest requested power. A trajectory of dense gap powers has its own matrix-construction and gate costs. Resource reports name the construction and count each executed increment once. A quantum QCELS, SPE or RFE `Plan` with exact readout is therefore submitted to Aer once, and the operation count in its preparation record counts the executed circuit operations through the last measurement point once.

### Classical execution {#classical-execution}

`execution="classical"` evaluates the estimator signal from an exact eigendecomposition and the prepared spectral weights. Classical execution expands neither a supplied preparation circuit nor Pauli input into dense form, and it rejects both.

The signals of QCELS, SPE and RFE take one eigendecomposition, one projection of the initial state and $O(D)$ scalar work per distinct power. Classical RWPE then emulates one Bernoulli datum from each exact signal with the seed saved for that step. The exact signal remains in the observation, and the emulated bit does not count as a quantum shot.

Within a Run, RWPE and the dense powers built for circuits reuse an eigendecomposition already computed for the same operator. The [classical routine](../glossary.md#host-kernel) records how many eigendecompositions and projections it performed, separately from the conservative estimate of its [work units](../glossary.md#work-units) declared before it runs.

For unitary input the signal at power $p$ is $z_p=\sum_jw_je^{ip\theta_j}$, where $w_j$ is the prepared spectral weight and $\theta_j$ the angle of the computed eigenvalue $\lambda_j$. A computed eigenvalue of a unitary has the form $\lambda_j=(1+\eta_j)e^{i\theta_j}$, and forming $\lambda_j^p$ would carry the rounding of its modulus as $(1+\eta_j)^p$, about $p\eta_j$ above one while that product is small. Using the angle alone removes this radial factor and gives $\lvert z_p\rvert\le1$ for $w_j\ge0$ and $\sum_jw_j=1$.

Rounding of the weight sum, of the phases and of the off-diagonal part of the Schur form remains, and so does any departure of the input from a unitary. This form therefore does not establish the accuracy of the signal at a large power. In particular, the window that [When a signal counts as zero](#qcels-zero-signal) uses for a classical signal is not established at a large power of a prepared state with several eigencomponents.

### Inspect the circuits and their resources {#inspect-the-circuits-and-their-resources}

`prepare(plan).circuits` exposes the circuit of the setting that the method submits first. `prepare(plan, settings="all")` exposes the circuits of every setting of a QCELS, SPE or RFE `Plan` on the local backends that [Run on a backend](../prepared_execution.md) names. RWPE rejects it, because each feedback angle depends on the outcomes before it. Printing or estimating does not build another circuit.

`estimate(plan)` returns the whole-workload operation count. The CX count comes from `estimate(plan, context=ResourceContext(basis="cx"))`. The whole-workload counts stay unavailable when the initial-state preparation has no counting formula. A dense power supplies neither an operation-count nor a CX-count formula, so its operation and CX counts are unavailable.

Each Suzuki step records its operation and CX counts for the Pauli terms kept after pruning and for its `step_time`. The two counting bases count one step as follows:

- In the `selected_logical` basis a step counts $2L$ operations for $L$ terms, one controlled Pauli rotation per term in the forward sweep of the symmetric formula and one in the reverse sweep.
- In the `cx` basis a step costs $4\sum_jw_j$ CX, where $w_j$ is the number of nonidentity symbols of term $j$ (`powers.suzuki_step_cx`, [Proposition 7](../mathematics.md#r7)). A controlled rotation of support $w$ becomes a parity chain and its inverse, $2(w-1)$ CX, around a controlled RZ of 2 CX.

The CX count is exact for Qiskit 2.6.0 decomposition into `cx` and one-qubit gates at optimization level 0 without a coupling map, before cancellation, rotation merging or routing. The identity phase P, the feedback RZ and the Hadamard gates are one operation each and cost no CX. With a preparation that has no CX, such as an occupation state, a Hamiltonian made only of the identity term therefore has an exact zero CX total.

On the common grid of an exact trajectory, each power position refers to that shared step and records its cumulative step count. The counts of a repeated step are multiplied by the number of times it is executed. A common-grid exact trajectory counts its increments through the final position once, while sampled experiments count their own preparations and shots.

## Time step and energy range {#time-step-and-energy-range}

For Hamiltonian queries of QCELS, SPE and RFE, integer powers identify energy only modulo $2\pi/\tau$. The automatic choice of $\tau$ uses a bound on the spectrum that needs no eigensolve. Without a supplied `tau`, planning chooses $\tau=0.9\,r/R$, where $r$ is the principal radius of the estimator and $R$ is the dense row-sum bound or the Pauli L1 norm. The factor 0.9 is an untuned default that sets a nominal target with a 10 percent margin against aliasing. A unitary has no $\tau$.

QCELS and RFE use a principal radius of $\pi$. SPE also needs a filter transition margin $\delta$, since its scan evaluates $F(x-\tau E)$ near the periodic wrap boundary. A sufficient condition is $\tau R+\delta\le\pi/2$, where $R$ bounds the spectrum, and SPE's automatic radius is $\min(\pi/3,\pi/2-\delta)$, followed by the common 0.9 interior margin.

Theorem 3 of [Wan et al. (2022)](https://arxiv.org/abs/2110.12071v2) supplies $\delta$ from $\beta$ and the declared overlap, and its degree assumption is checked separately. An unavailable assumption or a supplied time outside that domain appears in the Result. A crossing at the scan boundary is unidentified and is not reported as an endpoint energy. For raw-unitary input, SPE has no established interval that encloses the prepared spectrum.

RWPE uses continuous times and a Gaussian prior, whose finite exploration range ([RWPE](#rwpe)) is checked against the same spectral bound $R$.

For a dense Hamiltonian of dimension $D$, the computed row sums and the rounded quotient can put $\tau R$ above $0.9\,r$ by a relative $O(Du)$, with unit roundoff $u=2^{-53}$, and the margin keeps $\tau|E|<r$. When a dense row sum overflows binary64, $R$ is not recorded, $\tau$ is a finite positive planning value, and the `Plan` does not claim that aliasing is excluded (`aliasing_bound_sufficient` is `False`). Subnormal entries give a time above the binary64 maximum, which is clamped to that maximum. The clamped $\tau$ is smaller, so $\tau|E|$ stays within the margin, but the eigenphases need not be resolved.

## How the signal is measured {#how-the-signal-is-measured}

With quantum execution and exact readout, QCELS, SPE and RFE prepare the control and system once and then apply one controlled trajectory. A controlled trajectory is a sequence of controlled increments of $U$ whose cumulative powers reach each planned power in turn. The ancilla X and Y expectations at each power position give the real and imaginary parts of $z_p$, with $\langle Y_a\rangle=\operatorname{Im}z_p$.

Sampled X and Y settings use separate preparations. RWPE follows its feedback-dependent measurement schedule. SPE and RFE keep the draw multiplicity of each power.

Each query records the experiment that measures it and, on the trajectory, its measurement point, which the real and imaginary queries of one power share. When a point has no data, its queries remain missing, and neither analysis nor loading reruns part of the trajectory to replace them.

### Product-formula powers

For a Pauli-sum Hamiltonian the controlled powers are product formulas. Every power must fit its controlled-evolution error budget (`ctrl_power_budget`) after adding these errors:

- pruning,
- product-formula error at the represented step time,
- represented-time displacement,
- rotation-angle formation,
- identity-phase discrepancy.

Exact trajectories of QCELS, SPE and RFE use one ordered common Suzuki step on an integer time grid whose bounds meet every requested power's error budget. The `Plan` records their cumulative step counts and per-power errors. Sampled QCELS, SPE and RFE settings prepare separate circuits and choose a step count for each power independently. The `Plan` then records each power's count and block, with no common step. Both constructions reuse one count of Pauli commutators. The exact trajectory counts its step increments once, while resource estimates for sampled `Plan`s multiply each setting's own count by its requested shots.

On the exact trajectory, the nonnegative integer power $p$ targets the exact time $t_p=p\cdot\mathrm{val}(\tau)$, where $\mathrm{val}(\tau)$ is the real number that the binary64 time unit $\tau$ represents. A displayed evolution time may round this product. Each power records its cumulative step count and a bound that includes pruning, the product formula at the represented step time, represented-time displacement, and applicable phase and rotation-angle formation errors. Planning checks that subtotal at every queried power.

The identity term acts on the control through phase increments targeting $-c_I(p_k-p_{k-1})\,\mathrm{val}(\tau)$, because removing it would change the measured interference signal ([Proposition 7](../mathematics.md#r7)). The circuit description contains the shared controlled evolution and its X and Y measurement points. Each sampled Hadamard setting ends with its own phase gate and final Hadamard before measurement, and circuit construction, inspection and resource totals use these same gates.

### Step counts of RWPE and sampled settings

RWPE independently chooses a step count for each continuous power and checks the complete bound at the exact signed target time $\mathrm{val}(p)\,\mathrm{val}(\tau)$. Its `total_error` is the upward rounding of the exact sum of these terms:

- pruning,
- product-formula error at the represented step time,
- represented-time displacement,
- an a priori bound on rotation-angle formation,
- the discrepancy of the identity phase that the circuit uses.

The complete subtotal must fit the controlled-evolution error budget. The angle bound follows from the halving of the step and the one multiplication that form each angle, so it needs no per-angle rational arithmetic. The step block's epsilon includes its own product-formula and rotation-angle terms.

The first count inverts only the product-formula term, so the time and angle terms can push its subtotal above the budget once the margin is small. Planning then proposes two more counts from a conservative upper bound on the terms that do not depend on the step count. Proposing them takes at most two scalar evaluations and no new commutator count, and planning accepts a count only when its complete subtotal fits the budget.

When none of these counts fits, planning refuses. The message names the power and each contribution and asks for a larger `ctrl_power_budget`, or for rescaled units when a time or step falls below the normal binary64 range. Such a refusal shows that this rule confirmed no count, not that no count exists.

The powers of sampled QCELS, SPE and RFE settings follow the same rule. Circuit synthesis and execution roundoff remain outside this structural bound.

## QCELS

### How the fit works {#qcels-fit}

QCELS writes its model as $z_p\approx ae^{-ip\theta}$. Here $\theta$ is the fit parameter. For a Hamiltonian eigenstate with energy $E$ it equals $E\tau$, while the signed eigenangle of the evolution $e^{-i\tau H}$ is $-E\tau$. For a supplied unitary the signed angle is likewise $-\theta$ reduced to $[-\pi,\pi)$. Eliminating $a=\operatorname{mean}_p(z_pe^{ip\theta})$ as in Eqs. (11)–(12) of [Ding and Lin (2023)](https://arxiv.org/abs/2211.11973v2) reduces the complex least-squares objective of their [Eq. (2)](https://arxiv.org/html/2211.11973v2#S1.E2) to one variable ([Result 3](../mathematics.md#r3)).

`grid_size` is a requested minimum. The effective grid `G=max(grid_size, 8*(max(p)-min(p))+1)` covers one phase period with at least eight points per period of the fastest objective term. Every discrete local minimum receives `QCELS_BRACKET_EVALUATIONS=64` objective evaluations of golden-section search inside its adjacent periodic bracket, and the estimate is the best point among all grid points and all refined points. This finite search does not guarantee the global minimum.

### When the accuracy theorems apply {#qcels-validity}

The accuracy results of [Ding and Lin (2023)](https://arxiv.org/abs/2211.11973v2), Theorems 1 and 2, p. 14, assume $p_0>0.71$, where $p_0$ is the squared overlap of the preparation with the target eigenvector. NWQLib does not check $p_0$. Smaller overlaps need their Fourier-filtered variant (Sec. IV, p. 15), which this method does not implement. NWQLib fits one schedule rather than the multi-level schedule of their Algorithm 1, whose times double as in their Eq. (35). Their data set, Eq. (6), uses the consecutive powers $0,\ldots,N-1$. When the maximum power exceeds `num_times`, NWQLib spreads `num_times` integer powers over 1 through that maximum, a schedule their theorems do not describe.

### Choose num_times and max_time {#qcels-schedule}

The window ends at $A=10$ for `max_time=None`. A supplied `max_time` $T$ sets $A=\lfloor T/\tau\rfloor$ for a Hamiltonian or $A=\lfloor T\rfloor$ for a unitary. Planning requires $A\ge 1$. With `num_times=1`, the schedule uses powers 0 and 1. With `num_times` at least $A$, it uses all powers from 0 through $A$. Otherwise it uses power 0 and spreads `num_times` positive integer powers from 1 through $A$, including both endpoints. `max_power` limits the largest power used. Read `plan.reconstruction.queries` for the power and quadrature of each measurement.

The point estimator is dimensionless, so changing energy and time units together preserves its physical meaning for the same powers. The default integer schedule is independent of units. With a supplied `max_time`, the schedule is preserved when the floored dimensionless ratios agree. The strict floor has discontinuities, and binary64 unit conversion at an integer boundary can change the final power by one. Inputs immediately below that boundary must remain below it, since no near-integer snapping or decimal reinterpretation is applied.

!!! warning "A spread schedule can fit a replica of the energy"

    A spread schedule can make the objective nearly periodic, and the Result does not report that. For maximum power $P$ and $2\le N_t<P$, its positive powers are $p_j=\lfloor1+j\bar g\rfloor$ with $\bar g=(P-1)/(N_t-1)$, where $N_t$ is `num_times`. At $\theta+2\pi/\bar g$ each term $e^{ip_j\theta}$ turns by $2\pi(1-f_j)/\bar g$, where $f_j$ is the fractional part of $1+j\bar g$, and the power-0 term does not turn. Every turn lies in $[0,2\pi/\bar g]$, about one radian for $\bar g$ near 6, so the rotated terms stay nearly aligned and the objective there keeps most of the depth of the minimum at $\theta$.

    With a mixed spectrum, finite shots or evolution error, such a replica minimum can win the fit and move the energy by $2\pi/(\bar g\tau)$.

    For example, on the H4 problem of the eigenvalue example notebook (Hartree–Fock reference, $\tau=0.2$/Ha, `num_times=32`), `max_time=38`/Ha gives $P=190$ and $\bar g=6.10$. The fit then lands 5.156 Ha above the ground energy, next to the replica spacing $2\pi/(\bar g\tau)=5.153$ Ha, while 36 and 40/Ha stay within 7 mHa ([Measured evidence](#measured-evidence)).

    Consecutive powers 0 through $P$, which the schedule uses when `num_times` $\ge P$, have no such near period.

### Aliasing report {#qcels-aliasing}

If the powers with a nonzero summed signal share a common spacing $g>1$, the objective has period $2\pi/g$ and the Result reports the aliasing. The planned schedule always contains powers 0 and 1, so this happens only when the signal vanishes at some powers.

### When a signal counts as zero {#qcels-zero-signal}

A power's summed signal counts as zero when it lies within the error that its exact-readout means and the summation allow, `sqrt(2)*mean_window*W` plus the rounding of the sum for $W$ summed samples. The window `mean_window` depends on the data ([Engineering constants](../ENGINEERING_CONSTANTS.md)):

- For exact-readout probabilities it is the largest `probability_window` of the preparation records.
- For classical execution it is `NUMERICAL_RELATION_RTOL`, a dimensionless tolerance of the library's input checks.
- Count data use an exact-zero test instead.

Data from exact readout whose signal vanishes in exact arithmetic therefore report aliasing or a flat objective despite their roundoff. RFE uses the same test to identify the powers contributing to a flat or periodic Fourier spectrum.

### Reanalyze the fit {#qcels-reanalysis}

```python
import numpy as np
from nwqlib import Eigenproblem, solve
from nwqlib.algorithms.qpe import QCELS

result = solve(
    Eigenproblem(A=np.diag([.4, -.7])),
    method=QCELS(initial_state=[0, 1], tau=.2, num_times=16,
                 max_time=100),
    execution="classical", seed=7,
)
print(result.eigenvalue, result.fit.effective_grid, result.fit.evaluations)
refined = result.analyze(grid_size=8192)  # same observations
print(refined.eigenvalue)
```

```text
-0.7000000000000006 4096 31168
-0.7000000000000006
```

The prepared state $(0,1)$ is the eigenvector of eigenvalue $-0.7$. Post-hoc `result.analyze(grid_size=...)` changes the QCELS or SPE analysis grid using the existing observations, and no reanalysis measures new samples. `result.analyze(grid_size=8192)` reuses the current observations within this example's `max_work`.

`grid_size` is the only setting that reanalysis accepts, so `result.analyze(max_bytes=...)` is refused. A changed `grid_size` is checked against the limits of the original method, before the analysis runs. When a larger grid exceeds a limit, a smaller `grid_size` still works on the same observations, and a larger limit needs a new `Plan`, with new measurements.

RFE's $K$ defines both the power distribution and the Fourier frequencies, so changing it requires a new `Plan`, as do sample counts, the initial state and every RWPE setting. `seed` records separate PCG64 streams for the method and the backend, and reanalysis does not draw from them.

## SPE

SPE uses the Fourier filter of [Wan et al. (2022)](https://arxiv.org/abs/2110.12071v2), PDF Eqs. (A1)–(A3), corresponding to [HTML Eqs. (16)–(18)](https://arxiv.org/html/2110.12071v2). Write $F_j=-ia_j$ for its Fourier coefficient at each positive odd frequency $j$, where $a_j=|F_j|$, and let $S=\sum_ja_j$. Drawing $M$ frequencies $j_1,\ldots,j_M$ with probabilities $a_j/S$ and measuring their complex overlaps gives this estimate of the approximate cumulative distribution at the dimensionless threshold $x$:

```math
\widehat C(x)=1/2+(2S/M)\sum_{m=1}^M\operatorname{Im}(e^{ij_mx}z_{j_m})
```

For a Hamiltonian threshold energy $E$, $x=\tau E$ and $z_j$ estimates $\langle\psi|e^{-ij\tau H}|\psi\rangle$, with the Hamiltonian $H$, prepared state $\psi$ and time step $\tau$ defined at the start of this page. For raw-unitary input, $x$ is the phase threshold and the formula uses the complex conjugate of the measured overlap. Negative frequencies follow by conjugation. Grouping repeated draws multiplies each exact-readout or pooled contribution by its draw count.

The terminal coefficient at frequency $2d+1$ contains $I_d(\beta)$ alone, where $d$ is `fourier_degree`, $\beta$ is `filter_beta` and $I_d$ is the modified Bessel function of the first kind of order $d$, as specified by PDF Eq. (A2), HTML Eq. (17), of [Wan et al. (2022)](https://arxiv.org/abs/2110.12071v2). Algorithm 1 instead samples $j$ over all of $\{0,\pm1,\pm3,\ldots\}$ in proportion to $\lvert F_j\rvert$. NWQLib keeps $F_0=1/2$ exactly and pairs each positive draw with its conjugate, which also gives an unbiased estimate of the approximate cumulative distribution under unbiased overlap measurements.

### Overlap bound and filter domain

The declared overlap lower bound $\eta$ is an assumption supplied by the caller. Planning does not diagonalize an operator or expand a preparation to verify it.

For the filter domain, Theorem 3 of [Wan et al. (2022)](https://arxiv.org/abs/2110.12071v2) uses $\epsilon_1=\epsilon_2=\eta/8$ and $\epsilon_3=\eta/2$ in PDF Eqs. (A6)–(A7) and (A12), HTML Eqs. (21)–(22) and (27). This gives a conditional filter error of at most $3\eta/8$ away from a transition half-width $\delta$, leaving $\eta/8$ below the $\eta/2$ decision threshold for sampling error. The Result reports $\delta$ separately from the grid spacing. These analytic bounds are evaluated in binary64 and do not include coefficient roundoff or controlled-evolution error. The degree and $\beta$ are tested against Theorem 3, and a failed assumption appears in the Result.

### Grid scan and the search guarantee

NWQLib scans a fixed grid using one shared sample set, which permits reanalysis without measurement. [Wan et al. (2022)](https://arxiv.org/abs/2110.12071v2) also reuse one sample set, but they make only $s=O(\log(1/\delta))$ decisions chosen as in binary search (Sec. III, p. 4), where $\delta$ is the transition half-width of the filter. They give each decision failure probability $\xi/s$, where $\xi$ is their total failure probability, so a union bound limits the total failure probability of their Theorem 1 to $\xi$.

A scan over $G$ grid points would need failure probability $\xi/G$ per decision in Eq. (11) of [Wan et al. (2022)](https://arxiv.org/abs/2110.12071v2). The default sample count is not derived from Eq. (11), so the search guarantee does not transfer. The paper's randomized LCU (linear combination of unitaries) compiler and gate-complexity claim are also outside this controlled-evolution implementation.

## RFE

RFE uses the randomized Fourier estimator of [Kshirsagar et al. (2024)](https://arxiv.org/abs/2209.11322v3), [Sec. 2, Eqs. (5)–(7)](https://arxiv.org/html/2209.11322v3#S2). A draw $k$ contributes $z_ke^{-2\pi ikj/K}/M$ to frequency $j$. Grouping the identical draws of one power into one exact-readout or pooled observation replaces their terms by the draw multiplicity times that observation's term. Uniform draws make the result an unbiased estimate of the finite Fourier coefficient.

For an eigenstate with $U|\psi\rangle=e^{i\phi}|\psi\rangle$, where $\phi$ is the eigenphase angle in radians, the measured quadrature convention fixes the ideal signal $z_k=e^{ik\phi}$. Postprocessing returns the estimate $\widehat\phi$, the angle $2\pi j/K$ of the frequency $j$ of the largest-magnitude sampled coefficient reduced to $[-\pi,\pi)$. The reported `result.phase` is $j/K$ turns, so $\widehat\phi$ is $2\pi\,$`result.phase` reduced to $[-\pi,\pi)$, and the Hamiltonian energy estimate is $-\widehat\phi/\tau$.

The note on p. 1 of [Kshirsagar et al. (2024)](https://arxiv.org/abs/2209.11322v3) records that Eq. (4) and the output line of Algorithm 1 were corrected for a missing sign. With the paper's S gate before the final Hadamard, outcome 0 has probability $(1-\sin(k\phi))/2$, so the raw imaginary outcome has mean $-\sin(k\phi)$ and the printed output is $2\pi-2\pi j/K$. NWQLib's imaginary quadrature uses ancilla phase $-\pi/2$ and measures $+\operatorname{Im}z_k$ directly, so its output needs no reflection.

A finite set of powers can give several equivalent peaks even when $\tau R<\pi$ puts the entire spectrum on one phase branch. Take a power $k_0$ with nonzero summed signal and let $d$ be the greatest common divisor of $K$ and the differences $k-k_0$ over all such powers. Shifting $j$ by $K/d$ multiplies each contributing term by the same factor $e^{-2\pi i k_0/d}$. The magnitude therefore repeats every $K/d$ grid points.

Before measurement, `print(plan)` and `compare` report a periodicity forced by the planned powers alone. The field `aliasing_bound_sufficient` concerns the phase branch, so it can be true even when the grid has repeated peaks. Removing powers with vanishing signal can only preserve or increase their common divisor. For an energy estimate, the Plan also warns when $\tau R+\pi/K\ge\pi$. The nearest grid point can then reach the principal branch cut even if the underlying phase lies inside the branch. Here $\pi/K$ is half a grid spacing. This warning uses the bound $R$, so it need not apply to the eigenstate you prepared.

For $d>1$, `result.stop_reason` gives the equivalent peak indices, `result.complete` is false and the estimate is unavailable. For example, with $K=16$ and powers $10,8,2,6$, peaks at 6 and 14 have equal magnitude. With $\tau=\pi/2$ they correspond to energies $-1.5$ and $0.5$. Repeating those powers cannot break the symmetry. A different draw can. A flat spectrum also gives no estimate. Even with $d=1$, different eigenstates can give equal peaks.

For example, equal weights at phases $\pm\pi/4$ give $z_k=\cos(k\pi/4)$. Every term has a real amplitude, so $f_{K-j}=\overline{f_j}$ for any draw of powers. With $K=16$, a maximum at 2 also occurs at 14. If the powers are $15,11,7,13$, all are odd, so $f_{j+8}=-f_j$. The two symmetries together give maxima at 2, 6, 10 and 14. RFE compares the largest magnitude in each repeating group and reports both groups in `result.stop_reason`. When more than eight groups tie, the message shows the first eight and gives the total. Use the indices and `result.samples` with independent information about the target, such as an energy interval. The estimator alone cannot choose between these energies.

A single phase halfway between grid points can also give a tie ([Kshirsagar et al. (2024), Appendix A](https://arxiv.org/pdf/2209.11322v3#page=11)). If two adjacent points tie above the rest of the grid, RFE reports the lower grid index and names both in `stop_reason`. Adjacency wraps around at zero. For energy output the two sides of the principal branch cut are far apart, so a tie across that cut gives no estimate. The [numerical comparison](../ENGINEERING_CONSTANTS.md) allows for rounding. It does not test whether unequal measured peaks are statistically distinguishable.

Work is $O(UK)$ for the U distinct drawn powers, with $O(K)$ workspace. These sizes depend on the estimator budget, not the Hilbert-space dimension.

### Default workload and the sample bound

The default $K$ gives a grid spacing of $2\pi/49$ in $\widehat\phi$, or $1/49$ turn in `result.phase`, and maximum power 48. $M$ sets the random-draw count. The default 194 quadrature draws become one query per distinct (power, quadrature) with both exact and sampled readout, and sampled readout requests 194 times `shots` coherent shots.

The precision theorem of [Kshirsagar et al. (2024)](https://arxiv.org/abs/2209.11322v3) is their Theorem 2.1, p. 6. For an eigenstate it gives an $\epsilon$-accurate phase estimate with probability above $1-\delta_{\mathrm{RFE}}$ when $K\ge\lceil2\pi/\epsilon\rceil$ and the number of single-shot draws satisfies

```math
M\ge\lceil(81\pi^2/2)\ln(8\pi/(\delta_{\mathrm{RFE}}\epsilon))\rceil
```

Here $\epsilon>0$ is the phase tolerance and $0<\delta_{\mathrm{RFE}}<1$ is the theorem's failure probability. For any $\epsilon<\pi/2$ and $\delta_{\mathrm{RFE}}<1$ that bound exceeds 1100 draws, so the default $M=97$ is a finite workload without the theorem's guarantee.

A successful finite Fourier fit establishes neither the eigenstate assumption nor the sample budget and supplies no RFE uncertainty interval. A dominant peak in a mixed spectrum need not represent its ground energy.

## RWPE

RWPE implements the basic Gaussian update of [Granade and Wiebe (2022)](https://arxiv.org/abs/2208.04526v1), [Eq. (7) and Algorithm 1](https://arxiv.org/pdf/2208.04526v1). Its coordinate is the unwrapped phase $\phi=-\tau E$. At step $k$, $\sigma_k=\sigma_0((e-1)/e)^{k/2}$, where $\sigma_0$ is `prior_std`, the relative evolution time is $1/\sigma_k$, and one bit $d$ changes the mean by $(1-2d)\sigma_k/\sqrt e$. The physical evolution is $e^{-i\tau H/\sigma_k}$, so a bare unitary with integer-power access is insufficient. All times are known from the prior and the step count, while the feedback depends on previous bits. The update uses constant scalar workspace at every Hilbert-space dimension.

This implementation omits the consistency checks and unwinding of Algorithm 2 of [Granade and Wiebe (2022)](https://arxiv.org/abs/2208.04526v1). As discussed after Eq. (8), the basic walk has a finite exploration range. The mean can move at most $\sigma_0/(\sqrt e-\sqrt{e-1})$, about 2.96 prior widths (the paper prints 2.95), so a shrinking Gaussian width alone does not establish convergence. The Result reports when the scaled spectral radius and the prior mean reach that range.

RWPE's planned times do not determine its feedback angles. Each update uses the previous measurement.

`estimate(plan)` of a quantum RWPE `Plan` adds up its `max_steps` circuits. Its settings, its shots and, with product-formula powers, its operations do not depend on a feedback angle, so these totals are exact. The CX total comes in the same way from `estimate(plan, context=ResourceContext(basis="cx"))`. Dense powers leave the operation and CX totals unavailable.

T gates, logical depth and arbitrary rotations stay unavailable, and a feedback angle can change the T count of a circuit. With `max_steps=0` every total is zero. To count the T gates of one RWPE circuit, `compile_logical(prepared, index=...)` compiles that circuit at its current feedback angle ([Estimate fault-tolerant resources](../fault-tolerant-resources.md)), and another angle can give another T count.

`adaptive_rounds` and `classical_work` count only the `AdaptiveLoop` rounds and classical stages that the circuit description declares. The Gaussian update between circuits and the analysis run outside that description, so a zero in either total does not mean that RWPE has no feedback or classical computation.

### Feedback sign

The Hadamard circuit uses the feedback $-\mathrm{mean}/\sigma-\pi/2$, giving $P(0)=(1+\sin((\phi-\mathrm{mean})/\sigma))/2$. Integrating this likelihood against the Gaussian prior gives the positive $d=0$ mean shift in Eq. (7a) of [Granade and Wiebe (2022)](https://arxiv.org/abs/2208.04526v1), because $\mathbb E[x\sin x]=e^{-1/2}$ for a standard normal $x$. The paper's likelihood is its Eq. (2):

```math
P(d|\omega)=\cos^2(t(\omega-\omega_{\mathrm{inv}})/2+d\pi/2)
```

In this likelihood the circuit's feedback is $\omega_{\mathrm{inv}}=\mathrm{mean}+\pi\sigma/2$.

Algorithm 1 of [Granade and Wiebe (2022)](https://arxiv.org/abs/2208.04526v1) prints $\omega_{\mathrm{inv}}=\mathrm{mean}-\pi\sigma/2$ alongside the same update, which gives $P(0)=(1-\sin((\omega-\mathrm{mean})/\sigma))/2$ and would lower the mean after $d=0$. At $t=1/\sigma$ the paper's own exact update, Eq. (6a), p. 4, reproduces Eq. (7a) with $\omega_{\mathrm{inv}}=\mathrm{mean}+\pi\sigma/2$ and gives the opposite sign with $\omega_{\mathrm{inv}}=\mathrm{mean}-\pi\sigma/2$. The sentence that introduces Eq. (7) on p. 5 states $\omega_{\mathrm{inv}}=\mathrm{mean}$, for which Eq. (6a) leaves the mean unchanged. An independent Gaussian-integral check fixes the sign from the circuit probability.

## Verify a result {#verify-a-result}

`result.verify(checks=QPEVerification(tolerance=...))` explicitly computes a nominal comparison of the spectrum and its eigenvalue clusters with a QR projector. These dense comparisons run only on request and never expand Pauli input automatically. SPE compares the lowest cluster and uses its declared overlap bound unless `minimum_overlap` is supplied. The other estimators compare the largest prepared cluster, with default minimum overlap 0.9.

The comparison reports discrepancy, overlap, numerical adjustment, resolution and how many reference computations it performed or reused. It returns `(receipt, facts)`, a verification record and the [facts](../glossary.md#fact) of two checks, for `Certificate.with_verification` ([Check accuracy and verify a result](../verification.md#evidence-and-receipts)). The two checks compare these quantities:

- `component_error` against `tolerance`, in the output unit,
- `overlap_deficit = max(0, minimum_overlap - weight)` against zero.

For QCELS, RFE and RWPE, several clusters can tie for the largest weight within the [projector roundoff window](../ENGINEERING_CONSTANTS.md). In that case `component_error` is `unknown` and the corresponding check is `INCONCLUSIVE`. Read `facts[0].fact.reason` for the possible reference values in output units. The overlap check still compares the maximum weight with `minimum_overlap`. If rounding leaves that comparison undecided too, the overlap check is also `INCONCLUSIVE`.

For QCELS, SPE and RFE, `method_resolution` is the Result's grid spacing in output units. It includes a later supported `analyze(grid_size=...)` call and is not a fit-error bound. RWPE's method resolution is its current Gaussian standard deviation in output units. Neither quantity is a proven total-error bound. Verification leaves the original Result and `Plan` unchanged.

### Clustering tolerance

`group_atol` is the absolute tolerance for clustering eigenvalues. It is in the unit of the compared eigenvalues, the [Problem](../glossary.md#problem)'s energy unit for a Hamiltonian and radians of eigenphase angle for a unitary, whatever the output. Its default `None` uses $10^{-8}(E_{\max}-E_{\min})$ for a Hamiltonian, which in exact arithmetic follows the scale of $H$ and does not change under $H+cI$, and $10^{-8}$ radians of principal angle difference for a unitary. A spectrum with a single value has tolerance 0 and forms one cluster, and an explicit value is used as given.

The fact `group_tolerance` reports the tolerance used. The fact `estimated_resolved` is 0 when that tolerance is at or below $Du\max\lvert E\rvert$ for the $D$ eigenvalues and $u=2^{-53}$, where rounding may have split a degenerate eigenspace. An explicit `group_atol` then chooses the clusters. This scale is a heuristic and not a LAPACK error bound, so it changes no cluster, a 0 does not prove a split and a 1 does not prove the clusters right. No tolerance recovers a gap that was lost when the matrix was formed.

### Reference data and work limits

`reuse_only=True` requires spectral and reference data already computed for the same target and initial state, including data reloaded after save and load, instead of computing them. The saved arrays themselves are not rechecked ([Saved folders are read-only](../saved_evidence.md#saved-folders-are-read-only)). A reference for a supplied circuit is computed only with `materialize_preparation=True`.

`QPEVerification` has its own `max_work` and `max_bytes` and compares each of its steps with them before the step runs. Its steps are the eigendecomposition, counted only when it is computed rather than reused, and then the QR and projection of the eigenvalue clusters at their sizes. A refusal names the step, what it needs and, for an explicit limit, the value to increase it to.

## Continue and save {#continuation-and-saved-evidence}

For RWPE, `prepare` builds only the circuit of the next query. Before each new step, RWPE saves its iteration state in the Run. This state consists of:

- the Gaussian mean,
- the number of processed steps,
- the next evolution time, feedback angle and backend seed,
- the sequence number of the Run checkpoint of the pending step.

`submit` and `Run.wait` advance this state on the backend of the Run. Each measurement updates the Gaussian at most once, when the Run applies its step. A submitted measurement whose outcome is not yet known is not submitted again, and after cancellation its recorded cost remains visible. A Run can stop after a step's measurement was collected and before the new mean was saved. If it is then cancelled, that measurement stays in the Run's observations and its shot stays counted, but the Result's Gaussian, samples and contributions are those of the updates already saved, which is the prior when there are none. Without cancellation, the next `resume` or `wait` applies that measurement once, with the step's saved feedback angle and seed. A Run cancelled before its first step returns the prior, and its steps are not checked against the Run's limits.

A measurement made directly in a new Run before RWPE's first step updates nothing. Its shot stays counted and its data stay readable ([Settings submitted directly](../run_archives.md#settings-submitted-directly)), and RWPE then runs all its steps, so with one such measurement a three-step Run counts four measurements and uses three.

Before submission, the Run rejects a measurement whose fixed seed would repeat the sampling stream of a known measurement, whether completed, uncollected, uncertain or in the same batch. For a cloud backend the likelihood model treats distinct acquisitions as independent. A provider can supply the job and program-item identifiers without disclosing its random stream. Before each update, the last one included, NWQLib checks these identifiers on every saved measurement of the Run and refuses the update while one of them repeats the identifiers of another. During recovery the same completed measurement can be read again, but it gives no second posterior update.

`result.save(path)` and `load_result(path)` keep the concrete method, the evolutions it chose (including the polar factor of a unitary input), the observations, the Gaussian moments and the existing numerical caches. Loading rejects a conflicting method before it loads state data. [Saved formats](../development/execution.md#saved-formats) lists the archive format names and versions. `run.save(path)` and `load_run(path, backend=...)` keep the Run's progress, the random-number state and the circuit caches. Loading performs no schedule search, eigensolve, estimator replay or circuit construction, and reanalysis reuses the unchanged data.

`result.analyze(...)` measures nothing new. For RWPE it reads the Gaussian mean and the number of processed steps from the saved run state, and its width follows Eq. (7b) of [Granade and Wiebe (2022)](https://arxiv.org/abs/2208.04526v1), without replaying observations. Its samples and contributions are the measurements of the processed steps, each found through the attempt that the step's saved checkpoint started. Without saved run state, the RWPE estimate is reported as missing. Its stop reason is the one the run recorded when it ended.

## Measured evidence

| Measurement and section | Settings | Environment |
| --- | --- | --- |
| QCELS replica on H4 ([Choose num_times and max_time](#qcels-schedule)) | `QCELS(tau=0.2, num_times=32, max_time=36, 38 or 40)` with the default `grid_size`, `execution="classical"` and seed 7, on the H4 chain that the note below the table describes. | Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1, PySCF 2.14.0 and Qiskit 2.5.2 on macOS arm64 |
| Plan records per query ([Memory during planning and preparation](#memory-during-planning-and-preparation)) | `tracemalloc` around the whole of `plan(...)`, for sampled quantum RFE and QCELS with Pauli input, the product-formula construction, eight shots and seed 1, at $K=10^8$ for RFE. Peak and kept heap are divided by the logical query count $Q$, so they include everything else that planning holds. | Python 3.12.14, Qiskit 2.6.0 and Aer 0.18.0 on macOS |

**QCELS replica on H4.** The problem is the H4 chain of the eigenvalue notebook, with four hydrogen atoms 2.0 Å apart, STO-3G, all eight spin orbitals active, its dense 256-by-256 Hamiltonian and the Hartree–Fock basis state. The errors are relative to the CASCI (full CI) energy, −1.8977806 Ha. They are −6.4 mHa at 36/Ha, 5.156 Ha at 38/Ha and −0.073 mHa at 40/Ha.

## Limits

- A single-mode estimate establishes neither the ground energy nor coverage of the dominant component, and the preparation determines which part of the spectrum is observed.
- QCELS, SPE and RFE return no interval, and RWPE's interval is a nominal Gaussian model interval ([Intervals and sampling error](#intervals-and-verification)).
- The papers' accuracy theorems need conditions that NWQLib does not check or does not meet by default ([Choose an estimator](#choose-an-estimator)). The QCELS theorems of [Ding and Lin (2023)](https://arxiv.org/abs/2211.11973v2) assume $p_0>0.71$, which is not checked, and consecutive powers. The SPE search guarantee of [Wan et al. (2022)](https://arxiv.org/abs/2110.12071v2) assumes binary-search decisions, not a grid scan. The RFE theorem of [Kshirsagar et al. (2024)](https://arxiv.org/abs/2209.11322v3) needs more than 1100 draws, against a default of 97.
- A spread QCELS schedule can fit a replica of the energy, and the Result does not report it ([Choose num_times and max_time](#qcels-schedule)).
- The basic RWPE walk has a finite exploration range and omits the consistency checks and unwinding of Algorithm 2 of [Granade and Wiebe (2022)](https://arxiv.org/abs/2208.04526v1) ([RWPE](#rwpe)).
- Dense powers are explicit finite constructions, not scalable oracles. With an explicit `max_work=1_000_000_000`, each dense block fits on up to seven system qubits.
- The default sampling assessment stays INCONCLUSIVE, because NWQLib attaches no bound from the papers' sample-count conditions.
- `max_bytes` covers the schedule, the analysis arrays and a coarse estimate of each circuit, not the records of a `Plan`, so a very large number of distinct queries can exhaust memory during planning ([Memory during planning and preparation](#memory-during-planning-and-preparation)).
- For unitary input, the classical signal removes the radial rounding of each eigenvalue and no other rounding ([Classical execution](#classical-execution)).

[Limitations and open work](../ROADMAP.md#qpe) lists the open items for these methods.

## Numerical scope and planning limits

`max_power` and `max_trotter_steps` default to `None`. Planning checks `max_power` against the largest power in the QCELS or RWPE schedule and the largest power actually drawn for SPE or RFE. The [RWPE](#rwpe) times increase with the step index, so the last step fixes the maximum before the first measurement. A smaller `max_steps` requests a shorter walk. An explicit `max_trotter_steps` limits each power's product-formula steps. With `max_steps=0`, RWPE returns the prior. Both limits still apply if you request the template query directly.

`max_work`, when set, bounds the [work units](../glossary.md#work-units) of each planning stage whose work grows faster than its arrays. Each stage uses its own work formula, evaluated from the problem sizes before the stage runs. These stages are:

- the SVD that forms the polar factor of a dense unitary input,
- each dense block,
- the pair scan of the Pauli commutation table and the commutator count,
- the analysis of QCELS, SPE and RFE,
- the classical routine,
- the dense-to-Pauli conversion.

Each stage is compared with `max_work` on its own, and their sum is not. `max_work=None` is the default and sets no work cap.

`max_bytes`, by default the physical memory of this computer, bounds the arrays whose sizes are known in advance and a coarse estimate of each circuit's memory ([Memory during planning and preparation](#memory-during-planning-and-preparation)). For the power schedule, the padding of a non-power-of-two input, the automatic choice of $\tau$ and each Suzuki step, the work grows no faster than these arrays, so `max_bytes` alone bounds them. The RWPE update after each measured bit is scalar arithmetic, and `max_steps` bounds the number of updates.

Neither `max_work` nor `max_bytes` bounds the CPU time or memory of LAPACK or Qiskit. The `ExecutionLimits` shared by all methods cover circuit preparation, measurement and data. Symbolic evolutions and repeated steps remain compact until the Qiskit circuits are built explicitly.

When a limit check fails, the error names each exceeded limit with its current value and the value the step needs.

`NUMERICAL_RELATION_RTOL` is a dimensionless tolerance of the library's input checks and not an accuracy setting of the method (defined in `nwqlib._validation`).

### Work count of the QCELS analysis

The QCELS analysis limit check counts at most `(1 + QCELS_BRACKET_EVALUATIONS)*G = 65*G` objective evaluations, the $G$ grid points plus one bracket for each possible local minimum. Each evaluation counts 32 scalar size units per complex point, so the QCELS formula is $32\cdot65\cdot GN$ units plus 64 per scalar quadrature sample for the reduction. Here $N$ counts distinct complex points after quadrature reduction. These are conservative operation-size units, not measured CPU instructions.

Grid and scores use $O(G)$ storage and row temporaries $O(N)$, without a $G\times N$ matrix. Limits are checked before the schedule is built or measured and again before reanalysis. $\tau$ and the options already fix $N$ and $G$, so planning checks this analysis before the SVD of a unitary input and before the dense-to-Pauli conversion. Other planning stages have separate limit checks.

For example, the default has $N=11$, $G=4096$ and 22 quadrature queries, and its count in units is

```math
32\cdot65\cdot4096\cdot11+64\cdot22=93{,}717{,}888
```

A limit of 90 million rejects this analysis count before measurement, while 100 million and the uncapped default `max_work=None` accept this check.

### Memory during planning and preparation {#memory-during-planning-and-preparation}

Before it draws a schedule, planning compares the size of that schedule with `max_bytes`. For SPE and RFE, planning groups repeated draws before checking the analysis arrays. Two quadratures of each distinct power contribute to the query count $Q$. Each refusal names the stage, its bytes and the settings that set them. Here $S$ is `num_samples`, $K$ is `num_frequencies`, $d$ is `fourier_degree`, $P$ is the largest QCELS power from [Choose num_times and max_time](#qcels-schedule) and $Q$ is the number of logical queries.

| Estimator | Schedule size | Analysis size | Settings that lower them |
| --- | --- | --- | --- |
| `QCELS` | `64*2*(1 + min(num_times, P))` | `32*G + 256*Q + 128*N`, with `G = max(grid_size, 8*(max(p) - min(p)) + 1)` for the powers $p$ and $N$ complex points | `num_times`, `max_time/tau` while $P$ sets the minimum or the grid, `grid_size` while it sets `G` |
| `SPE` | `64*(2*S + 2*d + 1)` | `160*grid_size + 128*Q` | `num_samples`, `fourier_degree`, `grid_size` |
| `RFE` | `128*S` | `160*K + 128*Q` | `num_samples`, `num_frequencies` |
| `RWPE` | `64*max(1, max_steps)` | None | `max_steps` |

The schedule includes the drawn entries and, for SPE, its filter weights. RFE uses $K$ as the upper limit of the integer draw and allocates its frequency grid during analysis.

The analysis arrays are not allocated until the analysis runs. A `Plan` used only for its resource estimates can therefore set a larger `max_bytes` for an array it does not hold. A refusal against the physical memory offers this option, with the amount, when the part of the analysis size that follows the samples fits that memory. This covers the analysis of QCELS and SPE when the grid drives its size, and RFE when $K$ drives it.

A refusal driven by samples or schedule storage offers smaller settings instead, because planning holds those samples and entries. A refusal against an explicit `max_bytes` also names the size of its own check, so the next check can ask for more.

An explicit `max_bytes` takes the place of the physical memory in every later check of that `Plan`, including the circuit-memory check of `prepare`. A value chosen to make a large schedule plan therefore also lets those checks pass at sizes the computer may not hold, and it does not make execution affordable. Solving such a `Plan` still needs the analysis arrays.

`max_bytes` does not count the `Plan`, query, power and [`Program`](../glossary.md#program) records, and it does not bound them or the memory of the process. No check refuses a `Plan` because of these records, so a very large query count can exhaust memory during planning, while the limit stays satisfied.

The count of logical queries is at most `2*min(S, K)` for RFE, `2*min(S, d + 1)` for SPE and `2*(1 + min(num_times, P))` for QCELS, and it equals `max(1, max_steps)` for RWPE. These bounds hold before the schedule is drawn. Whole-plan measurements of sampled RFE and QCELS, with Pauli input and the product-formula construction, gave these traced heap totals divided by $Q$:

| Input | $Q$ | Peak during planning | Kept after planning |
| --- | --- | --- | --- |
| RFE, two qubits, $S=500$ | 1000 | 30,434 bytes | 23,488 bytes |
| RFE, two qubits, $S=2000$ | 4000 | 30,411 bytes | 23,370 bytes |
| QCELS, two qubits, `num_times=1000` | 2002 | 30,101 bytes | 23,368 bytes |
| RFE, ten qubits, $S=500$ | 1000 | 30,107 bytes | 23,545 bytes |

The measured totals are about 30 to 31 KB at the peak and 23 to 24 KB kept, per logical query, on these inputs ([Measured evidence](#measured-evidence)). They are not sizes of isolated objects or bounds on process memory, and they do not describe the exact trajectory, classical execution or RWPE. The process footprint of these runs gave no clean slope, and no exhaustion has been measured, so the query count at which memory runs out is not known. [Open work](../ROADMAP.md#qpe-plan-record-scale-on-the-query-count-axis) records this limit.

A schedule that passes planning can still be refused at `prepare`. When a circuit is prepared, and before it is built, the Run compares a coarse estimate of its memory with `max_bytes`. The estimate counts 200 bytes for each Aer native position, with each product-formula step counted through `powers.step_memory_bytes` and each dense power through `powers.dense_memory_bytes`. The estimate is calibrated on Aer only ([Prepared-circuit memory estimate](../ENGINEERING_CONSTANTS.md#prepared-circuit-memory-estimate)), and it does not bound process memory.

### Commutator count and common step {#commutator-count-and-common-step}

The pair scan of the Pauli commutation table counts the nested tests that the full Pauli-triangle expression would make for each anticommuting pair, every later term included. Planning uses the full expression when that count, times the number of 64-bit mask words, is at most 1,300,000,000 (`nwqlib.subroutines.trotterization.error_budget.EXACT_CENSUS_WORD_TESTS`). Otherwise it uses the second-order degree-capped suffix relaxation, with pair tests and weighted degrees only. The `Plan` names the expression it used ([Proposition 36](../mathematics.md#r36)). The work and byte limits are checked for that expression and refuse it with the amount it needs. QPE has no option to request the relaxation instead.

The work depends on the anticommuting pairs of the table, not on its number of terms alone. If all $L$ terms on $q\le64$ qubits anticommute pairwise, $N_{\rm pair}=L(L-1)/2$ and $N_{\rm nested}=L(L-1)(2L-1)/6$. Packed tests and magnitude visits then give the work $2Lq+2(N_{\rm pair}+N_{\rm nested})$ for the full expression and $2Lq+5N_{\rm pair}+2L$ for the relaxation.

Such a table has at most $2q+1$ terms. To see this, write each nonidentity Pauli string as a vector in $\mathbb F_2^{2q}$. The symplectic Gram matrix of $m$ pairwise anticommuting strings has a zero diagonal and ones elsewhere, so its rank over $\mathbb F_2$ is $m$ for even $m$ and $m-1$ for odd $m$, and that rank is at most $2q$.

At $q=20$ the bound and the formulas give at most 41 terms, 820 pairs, 22,140 nested tests and 47,560 work units for the full expression. A table with more terms has commuting pairs and makes no more tests than the formulas give at its $L$, so at a larger $L$ they are upper bounds on its counts and do not describe a real table. The limit checks use the counts of the table you supply.

An exact-trajectory `Plan` must also meet every power's error budget with one common step, within `max_trotter_steps` when that is set, so the commutator count does not set its term limit. Other planning work, storage and step limits also apply.

The exact trajectory's common-step selection computes the sum of the absolute values of the kept coefficients and the one-step rotation-angle discrepancy once for each step count it checks. It adds each identity phase that the circuit uses once to the exact running prefix. Each prefix is accepted only when its complete exact subtotal fits its error budget. The arithmetic reductions of each check take $O(L+K)$ visits for $L$ kept terms and $K$ requested powers. Neither these rechecks nor those of independent powers are compared with `max_work`.

The first step count inverts only the product-formula and pruning terms, so the rounding terms of the emitted step, phases and angles can exceed the margin those terms leave, as happens at tight budgets and long evolution times. Planning then checks the next count on the same grid and, if that also fails, one count from a conservative upper bound on the rounding terms. This takes at most two more checks and no new commutator count or circuit.

The count from the upper bound holds the product-formula term to at most half of the budget left after an upper bound on the terms that do not depend on the step count. It is a sufficient count, not the smallest one that fits.

For example, the default exact QCELS trajectory of $0.34\,ZI-0.11\,IZ+0.57\,ZZ+0.09\,XX+0.09\,YY$ at `ctrl_power_budget=1e-11` uses 5,350,300 steps, where the first count of 3,782,040 and the next count of 3,782,050 fail their checks.

The powers of one trajectory share one propagated state, so the correction changes their common grid and never one power's count alone. When no checked count fits, planning refuses, and the message names the power, each contribution and the margin. Such a refusal shows that this rule confirmed no count, not that the target error is unattainable. A larger `ctrl_power_budget` can be tried, with no guarantee that it passes, because each budget has its own counts and its own exact check.

### Dense powers {#dense-powers}

Let $d$ be the original dimension and $D$ the dimension of the system register after padding. Planning forms the polar factor $V$ of a unitary input once per `Plan` from one SVD of the original block, counted as $9d^3+8d^2$ units of planning work. The identity block stays unchanged. Classical execution and verification diagonalize $V$, not $A$. The exact trajectory constructs one block per distinct positive gap between consecutive powers, and a sampled `Plan` one block per distinct nonzero power. A gap of $k$ powers is constructed by repeated squaring of $V$ and built as a controlled dense block.

Each gap's limit check covers its matrix work, its synthesis and the cached matrices held in memory. Planning counts each block's matrix arithmetic in $D^3$ units per product of two $D$-square matrices:

- A unitary gap or power $k$ counts the $\mathrm{bit\_length}(k)+\mathrm{popcount}(k)-2$ products of an independent repeated squaring, although the squares of $V$ are shared within the `Plan` and a later block forms only the squares it lacks. Its bytes include every cached square, $16JD^2$ for the largest square index $J$ of the `Plan`'s exponents.
- A Hamiltonian power takes one product and also counts the eigendecomposition of the original block, $8d^3+32d^2$ units, because the first power that is constructed computes it and the others reuse it.

Planning adds $11\cdot8^m+(m^2+5m+256)\cdot4^m$ units for the synthesis on $m=n+1$ qubits with $n$ system qubits. Each block is checked against `max_work` on its own, so an explicit `max_work=1_000_000_000` accepts dense blocks on up to seven system qubits. The `Plan`'s total over its blocks is not compared with `max_work`.

<a id="implementation-map"></a>

## Source and code map

The code is in `src/nwqlib/algorithms/qpe/`:

- `method.py`: method settings, original inputs, the circuit description, readout and the reconstruction of the QCELS, SPE and RFE estimates.
- `records.py`: queries, powers and results, with their input, schedule and error-allowance associations.
- `powers.py`: the signed-power numerical and circuit constructors.
- `numerical.py`: the QCELS, SPE, RFE and RWPE scalar routines and their source conventions.
- `controller.py`: RWPE's iteration state between steps, its Gaussian mean and pending measurement point, saved in the Run.
- `archive.py`: saving and loading of the data and caches.
- `verification.py`: the nominal reference comparison of `result.verify`.
- `subroutines/trotterization/error_budget.py`: commutator bounds and the exact choice of an integer step count for a given evolution time. On the common grid, QPE uses those bounds to choose sufficient cumulative counts of the shared step and to check the represented steps against them.
- `subroutines/qpe/coherent.py`: the separate coherent phase-register circuit.

The QPE methods build their controlled product-formula steps in `powers.py` from Qiskit Pauli evolution gates. They use only the bounds of the Trotterization subroutine, not its circuit builders.

Each row below names the scientific step, paper version, equation and code in `algorithms/qpe` unless a subroutine path is given. Here $z_p$ is the Hadamard-test signal at evolution multiplier $p$, and $\sigma$ is RWPE's Gaussian phase width. The docstrings of the listed code derive implementation-specific formulas and state their assumptions.

| Step | Source | Location | Code |
| --- | --- | --- | --- |
| Real and imaginary Hadamard tests (W = I or S†) give $z_p$. The exact trajectory reads the same quadratures as ancilla X and Y at each power position | [Ding and Lin (2023)](https://arxiv.org/abs/2211.11973v2) | Fig. 1, p. 3. Eqs. (4)–(5), p. 8 | `method._quantum_program`, `method._trajectory_samples`, `method._static_estimate` |
| QCELS objective and eliminated amplitude | [Ding and Lin (2023)](https://arxiv.org/abs/2211.11973v2) | Eq. (2), p. 4. Eqs. (9)–(12), p. 9 | `numerical.qcels` |
| QCELS search | [Ding and Lin (2023)](https://arxiv.org/abs/2211.11973v2), with NWQLib grid | Sec. II.2, p. 10, suggests up to ceil(T_max) grid points with gradient ascent. NWQLib uses eight cells per unit of power span and golden-section brackets of `QCELS_BRACKET_EVALUATIONS` evaluations | `numerical.qcels`, `numerical.qcels_grid_size` |
| QCELS schedule and validity | [Ding and Lin (2023)](https://arxiv.org/abs/2211.11973v2) | Eq. (6), p. 8. Algorithm 1, p. 13, and its doubling times, Eq. (35), p. 14, not implemented. Theorems 1–2, p. 14, need $p_0>0.71$. Sec. IV, p. 15, not implemented | `numerical.planned_power_schedule`, `method.QCELS` |
| SPE random schedule and filter | [Wan et al. (2022)](https://arxiv.org/abs/2110.12071v2) | PDF Eqs. (A1)–(A2), p. 7, HTML Eqs. (16)–(17), Algorithm 1. Positive odd frequencies sampled by coefficient magnitude, with paired quadratures and conjugate negative-frequency contributions | `numerical.spe_fourier_weights`, `numerical.planned_power_schedule` |
| SPE estimator | [Wan et al. (2022)](https://arxiv.org/abs/2110.12071v2) | Eq. (2), p. 2. Eq. (6), p. 3. Algorithm 1, p. 4. First cumulative-distribution crossing of $\eta/2$ over a finite grid of decisions, in place of the $O(\log(1/\delta))$ binary-search decisions of Sec. III, p. 4. Theorem 3, p. 10, gives the filter domain. Controlled-evolution synthesis error is accounted for separately | `numerical.spe_cdf`, `numerical.spe`, `numerical.spe_filter_domain` |
| RFE signal | [Kshirsagar et al. (2024)](https://arxiv.org/abs/2209.11322v3) | Eqs. (1)–(6), p. 4 | `numerical.planned_power_schedule`, `method._static_estimate` |
| RFE estimator | [Kshirsagar et al. (2024)](https://arxiv.org/abs/2209.11322v3) | Algorithm 1 and Eq. (7), p. 5. Uniform powers in $[0,K)$, sampled Fourier coefficients, largest magnitude. Sign note, p. 1. Sample bound of Theorem 2.1, p. 6 | `numerical.rfe` |
| RWPE likelihood | [Granade and Wiebe (2022)](https://arxiv.org/abs/2208.04526v1) | Eq. (2), p. 2 | `numerical.rwpe_choose`, `numerical.rwpe_update` |
| RWPE experiment choice | [Granade and Wiebe (2022)](https://arxiv.org/abs/2208.04526v1) | Algorithm 1, p. 3. Time $1/\sigma$ and one Bernoulli datum. Feedback sign follows Eq. (2) and the positive $d=0$ shift in Eq. (7a) | `numerical.rwpe_choose`, `controller.run_rwpe` |
| RWPE posterior and estimate | [Granade and Wiebe (2022)](https://arxiv.org/abs/2208.04526v1) | Eqs. (5)–(7), pp. 4–5. Gaussian moment updates and mean estimate. Algorithm 2 unwinding is absent | `numerical.rwpe_scale`, `numerical.rwpe_update`, `numerical.rwpe_estimate` |
| Second-order Suzuki step and term order | [Childs et al. (2021)](https://doi.org/10.1103/PhysRevX.11.011020) | Prop. 10, p. 011020-22 ([arXiv:1912.08854v3](https://arxiv.org/abs/1912.08854v3) Prop. 16, p. 39) | `powers.rotation_schedule` |
| Commutator bounds | [Childs et al. (2021)](https://doi.org/10.1103/PhysRevX.11.011020), Phys. Rev. X version | Prop. 9, Eq. (120). Prop. 10, Eq. (121). p. 011020-22 ([arXiv:1912.08854v3](https://arxiv.org/abs/1912.08854v3) Sec. 5.1, Prop. 15, Eq. (145), p. 38, and Prop. 16, Eq. (152), p. 39) | `subroutines/trotterization/error_budget.py` |
| Step-count selection | [Childs et al. (2021)](https://doi.org/10.1103/PhysRevX.11.011020), with NWQLib's common-grid specialization | Sec. V B for the independent minimum-count rule. The common-grid derivation gives sufficient prefix counts, each checked against the represented-step bounds | `powers.select_powers`, `subroutines/trotterization/error_budget.py` |
| CX of a controlled Suzuki step | NWQLib, from Qiskit 2.6.0 `qiskit/circuit/library/pauli_evolution.py::PauliEvolutionGate.control` and `crates/synthesis/src/pauli_evolution.rs` ([Proposition 7](../mathematics.md#r7)) | Basis change, parity chain of $w-1$ CX and its inverse around a controlled RZ of 2 CX, derivation in the docstring | `powers.suzuki_step_cx`, `powers._make` |
| Pruning budget, controlled identity phase, automatic tau, non-power-of-two padding | NWQLib | Docstrings of the listed code | `method._split_pauli_terms`, `powers.select_powers`, `method._quantum_program`, `method._safe_time`, `method._QPEMethod.plan` (Pauli input), `method._QPEMethod._inputs` |
| Classical nominal signal | NWQLib | One dense eigendecomposition and the prepared spectral weights give the noiseless ancilla means | `method._bind_host`, `method._host_construction`, `numerical.overlap` |
| Coherent phase register and inverse QFT | [Cleve et al. (1998)](https://arxiv.org/abs/quant-ph/9708016v1) | Sec. 5. Fig. 6 and Eq. (5.1), p. 10. QFT of Eq. (4.1), p. 8. Readout and its $4/\pi^2$ bound, Eqs. (5.2)–(5.4), p. 11. The builder docstring maps the paper's bit order to Qiskit's | `subroutines/qpe/coherent.py` |

Independent checks cover two-level signed quadratures, the controlled global phase, physical-unit conversion, finite likelihoods, non-power-of-two coordinates, rejection of a reused sampling stream and recovery of an interrupted RWPE run. Circuit-level checks of the QPE methods use at most four qubits. The separate coherent QPE subroutine check uses seven, six phase qubits and one system qubit.

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Childs, A. M., Su, Y., Tran, M. C., Wiebe, N., & Zhu, S. (2021). Theory of Trotter error with commutator scaling. Physical Review X, 11, 011020. [doi:10.1103/PhysRevX.11.011020](https://doi.org/10.1103/PhysRevX.11.011020) [arXiv:1912.08854v3](https://arxiv.org/abs/1912.08854v3)
- Cleve, R., Ekert, A., Macchiavello, C., & Mosca, M. (1998). Quantum algorithms revisited. Proceedings of the Royal Society of London A, 454, 339–354. [arXiv:quant-ph/9708016v1](https://arxiv.org/abs/quant-ph/9708016v1) [doi:10.1098/rspa.1998.0164](https://doi.org/10.1098/rspa.1998.0164)
- Ding, Z., & Lin, L. (2023). Even Shorter Quantum Circuit for Phase Estimation on Early Fault-Tolerant Quantum Computers with Applications to Ground-State Energy Estimation. PRX Quantum, 4(2), 020331. [arXiv:2211.11973v2](https://arxiv.org/abs/2211.11973v2) [doi:10.1103/PRXQuantum.4.020331](https://doi.org/10.1103/PRXQuantum.4.020331)
- Granade, C., & Wiebe, N. (2022). Using random walks for iterative phase estimation. [arXiv:2208.04526v1](https://arxiv.org/abs/2208.04526v1)
- Kshirsagar, R., Katabarwa, A., & Johnson, P. D. (2024). On proving the robustness of algorithms for early fault-tolerant quantum computers. Quantum, 8, 1531. [arXiv:2209.11322v3](https://arxiv.org/abs/2209.11322v3) [doi:10.22331/q-2024-11-20-1531](https://doi.org/10.22331/q-2024-11-20-1531)
- Wan, K., Berta, M., & Campbell, E. T. (2022). Randomized quantum algorithm for statistical phase estimation. Physical Review Letters, 129, 030503. [arXiv:2110.12071v2](https://arxiv.org/abs/2110.12071v2)
