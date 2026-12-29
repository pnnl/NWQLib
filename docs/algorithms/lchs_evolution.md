# LCHS evolution and sampled branch pairs

For $du/dt=-Au+b$, [linear combination of Hamiltonian simulation (LCHS)](lchs.md) writes $A=L+iH$ with $L$ and $H$ Hermitian. Each branch evolves under $kL+H$ for one node $k$. The coherent circuit combines the branches to recover the solution vector or a quantity derived from it. If you need only the squared norm or an observable, you can also [sample pairs of branches](#sampled-branch-pairs).

## Evolution backends {#native-methods-and-physical-coordinates}

<a id="route-options"></a>Four fields of `LCHS` take named options or option records. `ham_evo` chooses the evolution, `init_prep` and `lcu_prep` choose how to prepare the initial and coefficient states, and `estimator` chooses how to obtain the requested output. A separate `lcu_select` option chooses how the coherent SELECT circuit implements the branches. A variant with default options can be named directly. Option records are imported from `nwqlib.algorithms.lchs`:

| Field | Names | Records with options |
| --- | --- | --- |
| `ham_evo` | `"auto"` (default), `"dense_exact"`, `"trotter"`, `"trotter_error_budgeted"`, `"qsp_block_encoding"` | `DenseExact`, `Trotter`, `TrotterErrorBudgeted`, `QSPBlockEncoding` |
| `init_prep` | `"direct"` (default), `"mps_circuit"` | `MPSCircuit` |
| `lcu_prep` | `"direct"` (default), `"mps_circuit"`, `"analytic"` | `MPSCircuit` |
| `estimator` | `"coherent"` (default), `"sampled_pairs"` | `Coherent`, `SampledPairs` |
| `product_formula` of `SampledPairs` | `"plain"` (default), `"richardson"`, `"mpf"` | `Richardson`, `PTSC` (paired Taylor-series compensation) |

```python
from nwqlib.algorithms.lchs import LCHS, Trotter

fixed_steps = LCHS(ham_evo=Trotter(steps=4))
print(fixed_steps)
print(LCHS(ham_evo="trotter") == LCHS(ham_evo=Trotter()))
```

```text
LCHS(ham_evo=Trotter(steps=4))
True
```

A name stands for its record with default options, so `"trotter"` and `Trotter()` give the same Method and the same content hash. `"auto"`, `"direct"`, `"analytic"`, `"plain"` and `"mpf"` carry no options and stay names. `PTSC` has three required options, so the name `"ptsc"` alone is refused.

`print(method)` shows constructor syntax for the non-default configuration values. The printed form omits revision ancestry, so copying it can create a Method with a different content hash. `model_dump()` includes the fields needed to preserve that ancestry. `nwqlib options lchs` lists every field and record option with its default ([command line](../cli.md#discover-methods)).

Each record checks its own options when it is built, and building the Method checks combinations across fields, such as `SampledPairs` with a backend it cannot run. To change one option of an existing Method, revise its record, as in `fixed_steps.revise(ham_evo=fixed_steps.ham_evo.revise(steps=8))`.

### Branch evolution backends

Select the branch evolution with `LCHS(ham_evo=...)`. The default `"auto"` chooses once, at planning, from how $A$ is given: `dense_exact` for a dense $A$ and `qsp_block_encoding` for a compact one. The Plan reports the choice as `reconstruction.selected_backend`. A periodic stencil needs an explicit `Trotter`.

| Backend | Branch evolution | Step count |
| --- | --- | --- |
| `dense_exact` (`"auto"` for a dense $A$) | Controlled dense branch matrix from the node's Hermitian eigensystem | None, no product formula |
| `trotter` | Sorted-Pauli product formula, or Strang splitting for a [periodic stencil](#periodic-stencils) | `Trotter.steps`, or `Trotter.synthesis_tol` for the periodic stencil |
| `trotter_error_budgeted` | Product formula with the smallest step count per node that fits an error budget | Chosen per node |
| `qsp_block_encoding` (`"auto"` for a compact $A$) | QSP polynomial of a joint generator built from block encodings of $L$ and $H$, or of one encoding of a general $A$ | None, no product formula. Needs quantum execution |

For sorted-Pauli evolution with coherent SELECT, classical evaluation or plain sampled pairs, `Trotter.order` and `TrotterErrorBudgeted.order` select Lie (1), Strang (2) or a higher even Suzuki order $p$. Each order-$p$ step uses $5^{p/2-1}$ Strang stages ([Trotterization](../api/subroutines/trotterization.md#fourth-and-higher-even-orders)). A periodic stencil requires order 2. Other [sampled-pair formulas](#sampled-branch-pairs) use the base order specified for each formula. `psd_tol` is the numerical PSD window. Kernel and $k$-grid choices use `lchs_kernel` and `k_quadrature`. The [LCHS API](../api/algorithms/lchs.md) explains the MPS state-preparation controls and the work and byte limits. Those limits do not bound the total physical error.

When you change the backend of an existing Method to `"trotter"`, give the step count in the same change, because the name alone stands for `Trotter()`, one step. With eight steps, the change is `method.revise(ham_evo=Trotter(steps=8))`. `trotter_error_budgeted` chooses per-node counts from its separate error budget, based on `approx_tol`.

- `dense_exact` computes each small branch matrix from its node's Hermitian eigensystem and controls the corresponding circuit on the address bits. [Controlled dense unitaries](../development/dense_synthesis.md#controlled-dense-unitaries) describes the construction, and [Dense SELECT construction](lchs_limits.md#dense-select-construction) its cost.
    - `DenseExact.control_route` selects how the address bits control a branch on two or more system qubits. The default `"auto"` synthesizes the whole controlled branch for one address bit and controls each synthesized gate for more ([dense control route](../development/dense_synthesis.md#dense-control-route)).
    - With gate-wise control, before adding the address controls, NWQLib replaces the dense branch unitary by a circuit of CX and one-qubit gates that equals it to rounding. Generic control would otherwise use Qiskit 2.6.0's own synthesis, which replaces a two-qubit unitary close to the identity by a local gate. A branch $e^{-it(kL+H)}$ is close to the identity when $t(kL+H)$ is small, for example after a short elapsed time. For such a branch, that replacement gave entry errors measured up to 4.2e-5 ([measured values](lchs_accuracy.md#measured-values)).
- `trotter` uses fixed-step sorted-Pauli evolution of the chosen order. Its order and per-node repetitions are saved, and it reports the [Pauli terms it removed](lchs_limits.md#pauli-pruning).
- `trotter_error_budgeted` gives each node the smallest step count $r$ for which $r$ one-step bounds at step length $t/r$, plus the reported pruning bound $tm$, fit the per-node error budget of 0.1 times `approx_tol` ([Childs et al. (2021)](https://doi.org/10.1103/PhysRevX.11.011020), Sec. V B). Here $t$ is the node's elapsed time and $m$ an upper bound on the summed magnitudes of the pruned Pauli coefficients. The budget bounds only the product-formula synthesis error of each node.
    - The one-step bound is Proposition 9, Eq. (120), of [Childs et al. (2021)](https://doi.org/10.1103/PhysRevX.11.011020) for `TrotterErrorBudgeted(order=1)` and Proposition 10, Eq. (121), for order 2, with each commutator norm replaced by its triangle-inequality sum over Pauli terms. At a higher even order, each node uses the smallest of the norm bound, the two-block bound at order 4 and the [connected-support bound](../api/subroutines/trotterization.md#connected-support-bound), each evaluated on the node's kept terms. Planning evaluates all of them for every node before it chooses, so a work or byte limit refuses the plan rather than changing the bound. The node record names the bound in `bound_variant`.
    - Each one-step bound of order $p$ is a constant times the power $p+1$ of the step length, so order-$p$ step counts grow as the inverse $p$-th root of the per-node error budget.
    - At even order $p$, one step of the SELECT applies $(2m-1)5^{p/2-1}$ rotations of its $m$ sorted labels. Planning checks the bytes of this rotation sequence and the work of its angle tables against `max_bytes` and `max_select_work` before forming it.
- `qsp_block_encoding` chooses the $L$ and $H$ block encodings, joint-generator diagonal weights, polynomial and phases once. Execution and loading a saved result reuse them. The success projector also covers its synthesis ancillas. An exactly zero joint generator gives the identity evolution directly, without a zero block-encoding scale or a phase synthesis.

### Routes of `qsp_block_encoding`

`QSPBlockEncoding.route` selects how the circuit approximates the evolution. Some choices use a single polynomial and others combine polynomial transformations. The default `"auto"` compares the costs for the requested output before phase synthesis. The available constructions include the following:

- shared real quantum singular value transformation (QSVT) of the cosine and sine, without (`"shared_raw"`) or with three-step oblivious amplitude amplification (`"shared_oaa"`), at a common cap of 0.999, 0.99, 0.9375 or 0.5,
- the two-sided (`"laurent"`) and one-sided (`"gqet"`) Jacobi–Anger polynomials of a qubitized walk at margin 1e-3, 1e-2 or 1/16,
- when $H$ is a multiple of the identity, the imaginary-time filter `"imaginary_gqet"`, a modified-Bessel polynomial of $L$ that needs no $k$ quadrature,
- when $L$ and $H$ are periodic band operators on one grid, which commute exactly, `"commuting_product"`, that filter of $L$ times a real-time route for $H$.

What the comparison weighs depends on the request:

- For `Samples`, each route's CX count is weighted by the square of its recovery factor, the factor that multiplies the measured success amplitudes.
- An `accuracy` request compares the predicted quantum cost of [accuracy requests](lchs_accuracy.md#accuracy-requests).
- For exact readout or fixed `shots`, the comparison uses the CX count alone. Exact readout omits shot sampling and is subject to numerical rounding. With fixed `shots`, `print(plan)` and `print(result)` report when a compared route has a smaller recovery factor ([Routes that do not gain](lchs_guide.md#routes-that-do-not-gain)).

Between the kernel sum and the filter, which approximate the solution differently, the comparison is nominal. It does not show which of the two needs less work for the same total error.

A named route, with optional `level`, `node` and `joint` parameters, restricts the choice. A request that no route meets is refused before any phase is synthesized. A failed synthesis raises an error without trying another route. Each phase synthesis doubles its transform length until the residual of the rebuilt polynomial meets its allowance. It fails when a length that an ideal-arithmetic bound calls sufficient still misses the allowance, or when the arrays of the next length would exceed `max_bytes` ([Canonical phase synthesis](qsp_phase_derivation.md)).

<a id="shared-route-phase-target"></a>A shared route solves the cosine and the sine under one common scale $s$. With coefficient residuals $\delta_c,\delta_s$ of the normalized polynomials and the Jacobi–Anger tail $\delta_T$, the recovered evolution of `"shared_raw"` has error at most $d=\delta_T+s(\delta_c+\delta_s)$. Here $A$ is an algorithmic allowance, which is 0.1 times `approx_tol` by default. `"shared_raw"` therefore asks each parity for the residual $(A-\delta_T)/(2s)$. `"shared_oaa"` applies $T(B)=3B-4BB^\dagger B$ with $a=1/(2s)$, whose recovered error, after division by $r=3a-4a^3$, is bounded by a nonlinear function of $d$:

```math
\Phi_a(d)=d+\frac{12a^2d^2+4a^2d^3}{3-4a^2}\le\Phi_{1/2}(d)=d+\frac{d^2(3+d)}2\quad\text{for }0\lt a\le\tfrac12,
```

so it asks each parity for $(\Phi_{1/2}^{-1}(A)-\delta_T)/(2s)$. Using the raw quotient under amplification would overshoot the allowance. For these two routes, `print(result)` adds one line with the saved residuals and this target:

```text
Phase synthesis (shared_raw): residuals cos=..., sin=... against target ... per parity for the normalized polynomials; nominal numerical estimates, not total physical-output error
```

The residuals are the coefficient one-norms that phase synthesis reconstructs, not sampled maxima. They have no arithmetic enclosure. The target and residuals are read from values saved with the Plan, so printing or reloading runs no phase solver. They refer to the normalized polynomials, so they do not bound the physical output. Other routes print no such line, because they have no common per-parity target. That includes `"commuting_product"`, even when its $H$ factor uses a shared route.

These comparisons rank only routes with known cost. An exact tie goes to the route with the lowest total degree of the polynomials whose phases it fits. When every eligible route of the kernel sum, of the filter or of the commuting product has unknown cost, planning chooses among the routes of that approach by these priorities:

- For `Samples` and `accuracy` requests, recovery, then query-call count, then phase degree.
- For other requests, query-call count, then that phase degree, then recovery.

With no known cost to compare between the kernel sum and the filter or the commuting product, planning takes the kernel sum. `lchs_kernel="auto"` likewise keeps the earliest pair in its list. The chosen route can therefore have more query calls and a larger recovery factor than another compared route. Unknown CX counts remain unknown, so this choice establishes no CX minimum.

Each calculation needed to compare the routes must fit within `max_bytes`, which defaults to the physical memory. If an array would exceed that limit, planning reports the number of bytes needed and stops. Given the same Method, inputs and seed, computers with enough memory compare the same routes and return the same Plan. A route is recorded as refused only for a mathematical or structural reason, such as a missing Hermitian assumption or an error allowance it cannot meet.

The `"gqet"` polynomial is normalized by $\sigma$, the larger of 1 and the one-norm of its Jacobi–Anger coefficients, divided by one minus the margin. By the triangle inequality, this one-norm bounds the polynomial's magnitude on the unit circle. It can be several times the largest magnitude there.

Sampled evaluations at margin 1e-3 give upper bounds on the ratio of this one-norm to the largest magnitude on the circle. The expanded function is $e^{-i\tau x}$, where $\tau=\alpha t$ is the product of the evolution time $t$ and the walk's normalization $\alpha$. Evaluated at the $2^{16}$ roots of unity, the polynomial divided by $\sigma$ had a largest sampled magnitude of 0.229 at $\tau=60$ and 0.168 at $\tau=120$, while its coefficients have one-norm 1 − 1e-3 = 0.999. A sampled maximum does not exceed the maximum on the circle. The one-norm is therefore at most about 4.4 times the largest magnitude on the circle at $\tau=60$ and about 6.0 times at $\tau=120$. The samples give no bound at other values.

The phases implement the polynomial divided by $\sigma$, which divides the success amplitude by $\sigma$ and multiplies the recovery factor by $\sigma$. A normalization by the largest magnitude on the circle would make $\sigma$ smaller by up to these ratios. At these values of $\tau$, the one-norm normalization may therefore account for a large part of the recovery cost of this route.

### Coefficient state and SELECT

The coefficient state $\sqrt{|c_j|/\alpha}$ weights the branches. `lcu_prep` chooses how it is prepared:

- `lcu_prep="direct"`, the default, prepares it directly.
- `"mps_circuit"`, or `MPSCircuit(...)` with its compression options, prepares it approximately with a layered MPS circuit, whose circuit error stays unevaluated until an explicit validation. On `qsp_block_encoding` with a constant source, it prepares the kernel factor and the application factor separately.
- `"analytic"` prepares the kernel factor of the `low_somma_f2` kernel on its trapezoid grid from the kernel's closed form, by QSP on the node register with amplitude amplification, instead of loading a table. It adds work qubits that must read zero. Its polynomial and aliasing errors share 0.1 times `approx_tol`. Its state-preparation error stays unknown, because the rounding of its gate angles and the synthesis of its gates have no bound. [Analytic Low–Somma preparation](lchs_derivations.md#analytic-preparation) derives the target, those two components and what the reported numerical state error covers.

The MPS options of `lcu_prep` and `init_prep` act only in quantum execution. Classical execution evaluates the finite sum of branches directly and prepares no state. These options therefore do not change a classical result, and that result carries no compression error. In classical execution with `ham_evo="auto"`, zero elapsed time or zero inputs take the exact no-evolution path, which does not use `lcu_prep`. Other classical requests with `"analytic"` are refused.

`lcu_select="auto"` uses only the SELECT implementations that apply to the problem, with their cost rules. An explicit `structured`, `multiplexor` or `branch_controlled` choice is refused where it does not apply, and the `lcu_select` entry of the [LCHS API](../api/algorithms/lchs.md) lists where each applies. `structured` requires proof of an eligible affine structure, computed from the $k$-node addresses and the generator's real Pauli coefficients.

### Periodic stencils {#periodic-stencils}

For $A$ given as a `PeriodicStencil`, planning keeps the compact input. A periodic stencil has a homogeneous Strang construction only, so a problem with a source is refused (`selection._route`). The Strang construction keeps the one-qubit double-wrap edge convention.

The stencil has $L=\mathrm{mass}\,I+\mathrm{diffusion}(2I-S-S^\dagger)$ and $H=\mathrm{potential}\,Z_0$, where $S$ shifts the grid by one site. For $a_j=|k_j|\,\mathrm{diffusion}$ and $p=|\mathrm{potential}|$, the weighted unit-input synthesis bound of the Strang construction is $B/r^2$, where

```math
B=T^3\sum_j\overline c_j W_q(a_j,p)
```

with $\overline c_j\ge|c_j|$ and $W_q(a,p)=g_q a^3/2+4a^2p/3+ap^2/3$. Here $g_q=0$ for $q=1,2$ and one for $q\ge3$. The proof follows the order in which the circuit applies the potential, even-matching and odd-matching factors ([Proposition 36](../mathematics.md#r36)). The weighted bound concerns the finite physical action on a unit input.

`Trotter(steps=r)` fixes $r$. `LCHS(ham_evo=Trotter(synthesis_tol=eps))` instead selects the smallest $r$ with $B/r^2\le$ `eps`. It then applies the limits `Trotter.max_steps` (when it is set), `max_bytes` and `max_select_work`. `Trotter` refuses a step count given together with a tolerance, and `steps=None` without one. Other operators refuse this tolerance because their fixed-step constructions have no planning bound to invert.

For example, for heat flow with `PeriodicStencil(q, mass=0.0, diffusion=0.25)`, $T=1$ and both tolerances `.005`, $q\ge3$ gives $B\approx2.62960$ and $r=23$. At $q=1,2$, the matchings commute and $B=0$, so automatic selection chooses one step. Nonzero potential keeps both cross terms at every width. Zero diffusion gives $W_q=0$ for every potential, while the step selection still requires `mass+4*diffusion>0`.

A zero ideal product error leaves numerical formation, execution and readout errors separate. The two tolerances together bound the ideal vector error of a unit input, before circuit rounding and sampling. [Error budget for heat flow on a ring](lchs_accuracy.md#error-budget) shows the three components against the `.01` target.

Planning refuses a periodic construction only on its work, and reports the requirement alongside `max_select_work`. `plan` and `estimate` therefore stay available at any size, and `prepare` compares `max_bytes` with the [circuit memory estimate](lchs_limits.md#circuit-memory-estimate) before it builds the circuit. To resolve a refusal, raise the limit or reduce the construction. A smaller fixed `Trotter.steps`, or a larger `Trotter.synthesis_tol` in automatic mode, can reduce the step count and construction cost, while increasing or preserving the Strang error bound. If even one step cannot fit, change the construction or its limits. In automatic mode, a step count above a set `Trotter.max_steps` is refused before the construction limits are checked.

## Sampled branch pairs {#sampled-branch-pairs}

Set `estimator="sampled_pairs"` together with an explicit `ham_evo` of `"trotter"`, `"trotter_error_budgeted"` or `"qsp_block_encoding"` to estimate a `NormSquared`, `QuadraticForm` or `NormalizedExpectation` output from random pairs of branches instead of one circuit of the whole sum. Each circuit holds two evolutions, so its size does not grow with the number of branches.

For each row, NWQLib draws two branches $x$ and $y$, with probabilities proportional to their coefficient magnitudes, and one observable term. The row's circuit prepares $(|0\rangle\chi_x+e^{i\theta}|1\rangle\chi_y)/\sqrt2$ on one extra qubit and the system, and it measures that qubit in the $X$ basis and the system in the term's basis ([An et al. (2023)](https://doi.org/10.1103/PhysRevLett.131.150603), [arXiv:2303.01029v2](https://arxiv.org/abs/2303.01029v2), Supplement IV, and [Chakraborty (2024)](https://arxiv.org/abs/2302.13555v4), Sec. 3.2). A branch starts from the initial state or, with a constant source, from the source state at a source time.

The mean of the signed scores estimates the requested physical quadratic form or norm squared. Evolution error and the difference between the chosen LCHS representation and the physical solution contribute separate deterministic bias bounds. [Sampled branch pairs](lchs_derivations.md#sampled-branch-pairs) on the derivations page gives the scores, the row variance and every bias relation.

This example estimates a quadratic form from 256 shots and compares it with the value from a matrix exponential.

```python
import numpy as np
from scipy.linalg import expm
from nwqlib import LinearDynamics, QuadraticForm, solve
from nwqlib.algorithms import LCHS
from nwqlib.operators import ingest_pauli

pair_A = ingest_pauli([("I", .3), ("X", .25), ("Z", .2j)], num_qubits=1)
pair_observable = ingest_pauli([("X", .7), ("Z", -.45)], num_qubits=1)
pair_problem = LinearDynamics(A=pair_A, initial_state=[.6, .8j], time=.7)
pairs = LCHS(estimator="sampled_pairs", ham_evo="trotter_error_budgeted")
pair_result = solve(pair_problem, method=pairs, output=QuadraticForm(observable=pair_observable),
                    shots=256, seed=7)
pair_estimate = pair_result.pair_estimate
print(pair_estimate.quadratic_form, pair_estimate.radius_q)

X, Z = np.array([[0, 1], [1, 0]]), np.diag([1., -1.])
u = expm(-.7 * (.3 * np.eye(2) + .25 * X + .2j * Z)) @ [.6, .8j]
print(np.vdot(u, (.7 * X - .45 * Z) @ u).real)
```

```text
-0.11553698317688679 0.3920412781679213
-0.20391497560877572
```

The 256 rows give the estimate −0.116 with covering radius 0.392 (Python 3.12.14, Qiskit 2.6.0 and Aer 0.18.0 on macOS arm64). The reference from `scipy.linalg.expm` is −0.204, within that radius.

`shots` is the number of rows times `SampledPairs.repeats`, the shots of each row, and the Plan draws `shots/repeats` independent rows.

### Sampled estimates and their confidence

`result.pair_estimate` holds the raw estimates of the physical quadratic form and norm squared. The estimate of the norm squared can be negative. Each covering radius adds the evolution and model bias bounds to the Hoeffding radius of the row means. The model contribution includes the kernel and $k$-quadrature error and, when present, source quadrature and finite random-bit effects. The covering radius therefore targets the physical quantity of $u(T)$.

If you [choose among repeated measurements](../run_archives.md#settings-submitted-directly), the choice must be independent of their outcomes for the confidence statement to apply. Choosing a table because its estimate is closer to an expected value can bias the row mean.

Under that condition, with independent row means, all planned shots and the stated bias bounds, the ideal-arithmetic probability that all requested quantities lie within their radii is at least $1-$`SampledPairs.fail_prob` (default 0.05). The failure probability is split equally over the quantities the output needs, which for a `NormalizedExpectation` are the quadratic form and the norm squared. An `accuracy` request supplies its own confidence instead. At zero elapsed time or zero inputs, no row is drawn, and the [no-evolution readout](lchs_guide.md#inputs) uses `SampledPairs.fail_prob` for its counts radius, split equally over its measurement settings by the rule of `Coherent.fail_prob`. These are numerical estimates of the bounds, with no complete enclosure of coefficient, phase, score or reduction arithmetic.

`SampledPairs` checks for reuse of a fixed sampler stream before submitting a row, both with explicit `shots` and with an `accuracy` request. For example, an Aer sampler that restarts at the same seed repeats its random draws. Different seeds alone cannot establish independence. When analysis finds rows that shared a fixed stream, the raw means and any deterministic bias bounds remain available, but the sampling and covering radii and the intervals are unavailable.

For independent rows with all shots returned, an unknown bias leaves the sampling radius available and the covering radius `None`. Only the Hoeffding part decreases as the inverse square root of the number of independent rows. Increasing `repeats` does not improve this bound ([rows, variance and confidence](lchs_derivations.md#sampled-confidence)).

A `NormalizedExpectation` reports the observed ratio when every row has measurements and the signed norm estimate is positive. If the norm interval reaches zero, a small change in the denominator can change the ratio arbitrarily. The raw ratio is still available, and `pair_estimate.ratio_interval` is `None`.

For a Run that stopped before every row was measured, `nwqlib.algorithms.lchs.sampled_pair_progress(run)` returns the raw sums of the measured rows without a confidence statement. Collect the data of a row you measured directly to include it in the sums. If an unassigned row has several measurements, the call lists them and asks you to [choose one](../run_archives.md#choose-between-several-measurements) with `primary=True`. The call changes nothing in the Run. Continuing the Run measures only the rows without a finished attempt.

When a finished row returns fewer shots than requested, its empirical mean divides the sum of its scores by the shots actually returned. Each nonempty row has equal weight in the reported raw means. Using a shortened row to estimate its intended mean assumes that the chance of returning a shot was independent of its outcome. If any row is shortened, the fixed-design confidence interval is unavailable. If an entire row is empty, the raw means describe the observed subset, and the requested output is unavailable. Reopening a Run reuses its finished attempts.

### Evolution of sampled branches

| Evolution of each branch | Options | Form of $A$ | Bias of the evolution |
| --- | --- | --- | --- |
| Product formula | `ham_evo` `"trotter"` or `"trotter_error_budgeted"`, `SampledPairs(product_formula="plain")` (the default), `SampledPairs.step_buckets` | Pauli sum or Pauli parts | Bounded at the planned steps. With the budgeted backend and one step bucket, every row runs the smallest common step count whose bound meets 0.1 times `approx_tol` |
| Richardson extrapolation of Strang steps ([Watson and Watkins (2024)](https://arxiv.org/abs/2408.14385v2), Sec. 5) | `SampledPairs(product_formula=Richardson())` with `Trotter` of `order=2`, or `Richardson(pf_allowance=...)` with `TrotterErrorBudgeted` of `order=2` | Pauli sum or Pauli parts | With several distinct nonidentity Pauli labels of $H$ and $L$ together (a label that occurs in both counts once), bounded when the step count meets the assumption in the API entry and unknown otherwise. With the budgeted backend, `Richardson.pf_allowance` sets the bound |
| Paired Taylor-series compensation ([Zeng et al. (2025)](https://arxiv.org/abs/2212.04566v2), Sec. IV.2) | `SampledPairs(product_formula=PTSC(pf_allowance=..., mu_cap=..., taylor_cutoff=...))` with `TrotterErrorBudgeted(order=1)` | Pauli sum or Pauli parts | Bounded by `PTSC.pf_allowance`. The score range grows as `PTSC.mu_cap**2` |
| Constant-depth multi-product formula ([Bark et al. (2026)](https://arxiv.org/abs/2607.12225v1), Sec. IV) | `SampledPairs(product_formula="mpf")` with `Trotter` of `order=2` and an even `steps` | Pauli sum or Pauli parts | With two or more distinct nonidentity Pauli labels of $H$ and $L$ together, no finite-step bound, so raw estimates and sampling radii only. With at most one distinct nonidentity Pauli label the evolution remainder is zero, and the covering radius is reported when the other biases are known |
| QSP polynomial from a finite phase bank | `ham_evo="qsp_block_encoding"`, `SampledPairs.qsp_bank` | Pauli sum, band operator, Cartesian parts with supplied Hermitian parts, or one supplied encoding of a general $A$ | Bounded by 0.1 times `approx_tol` for the mean polynomial, conditional on a supplied Hermitian assertion. Unknown when a supplied $H$ has no error bound |

**Product formula with step buckets.** With the budgeted backend and more than one step bucket, each bucket receives its own step count under the same bound, and a row uses the larger of its two branches' counts.

**Richardson extrapolation.** When at most one distinct nonidentity Pauli label occurs, or $T_e(\lambda_H+K\lambda_L)$ of the API entry is 0, the evolution remainder is zero.

#### Finite phase bank

With `ham_evo="qsp_block_encoding"`, planning first bounds $b_{\max}$, the largest product of an elapsed time and the normalization $|k|\alpha_L+\alpha_H$ of a branch's generator over every node and time, before any row is drawn. `SampledPairs.qsp_bank` (default `"deterministic"`) fixes the bank times $b_{\max}2^{b-K+1}$, $b=0,\dots,K-1$, for `buckets=K` (default 1). It then prepares the Jacobi–Anger Laurent targets at those times before drawing rows. A row uses the smallest bank time that covers both of its branches and scales each branch's encoding to it. The polynomial's recovery factor $\zeta$ multiplies the row's scores by $\zeta^2$. Shots whose QSP work qubits do not all return to zero score zero.

`"stochastic"` keeps the Laurent terms up to `cutoff` (default half the Jacobi–Anger degree) and replaces the rest by one randomly drawn higher term with a fixed weight, drawn separately for the two branches of every row. The allowance then bounds the error of the mean polynomial, which the measured cross term carries, while each drawn polynomial keeps a larger error of its own, recorded in the Plan. The stochastic bank prepares one polynomial for every supported higher term before drawing rows and can have a larger $\zeta$. A larger $\zeta$ enlarges the score range by $\zeta^2$ and the rows needed for a given radius by $\zeta^4$, so a lower average degree does not by itself make a run cheaper.

The polynomial error estimates are numerical, with coefficient and phase arithmetic outside a complete error enclosure. The inner bias does not depend on the drawn rows. It is the sum of three terms:

- the bank's largest mean polynomial error,
- the error bounds of the encodings of $L$ and $H$, scaled over the whole support and counted once,
- $2^{-48}b_{\max}+2^{-1074}(3b_{\max}+2T_e+1)$ for the binary64 rounding of each branch's normalization $|k|\alpha_L+\alpha_H$, its scaled time and its rotation angles, with $T_e$ the largest elapsed time, assuming that the math library's arccos and atan2 are within 2 ulp.

The coefficient arrays that the bank keeps for all its members, and the transform arrays of the first attempt of every member's phase synthesis, must fit `max_bytes` before any row is drawn or phase synthesized. Each phase synthesis checks the arrays of its later attempts. A failed phase synthesis refuses the Plan with its bucket, member, shell and the solver's transform lengths and residuals ([members and shells](lchs_derivations.md#sampled-recipes)). No other member replaces it.

A general $A$ given as one supplied encoding with normalization $\alpha_A$ is called through encodings of its Hermitian parts, each of normalization $\alpha_A$, so $\alpha_L=\alpha_H=\alpha_A$. Every call of either part calls $A$ once and its adjoint once.

### Continuous draws and resource counts

Three `SampledPairs` options change how a row is drawn or controlled:

- `SampledPairs(kernel="continuous")` draws $k$ from a truncated Cauchy distribution of the kernel itself, without a $k$ quadrature, for `lchs_kernel` `"apel_berntson"` or `"low_somma_f2"`.
- `SampledPairs(source_time="continuous")` draws the source's elapsed time with density proportional to $e^{st}$, for the signed shift $s$ of the solution, so no source-quadrature error arises.
- `SampledPairs(control_copies=r)` controls the product-formula rotations with $r$ copies of the sampled branch value, at $r-1$ extra qubits and $2(r-1)$ CX gates.

`sampled_pair_resources(plan)` in `nwqlib.algorithms.lchs.quantum_resources` counts the rows, shots and pair SELECT CX gates of a Plan without building a circuit. On the local Aer simulator, product-formula rows with the same circuit structure share one compiled template. `prepare` compares the [circuit memory estimate](lchs_limits.md#circuit-memory-estimate) with `max_bytes` before building any template.

### Rows of an accuracy request

When evolution draws pair rows, an [accuracy request](lchs_accuracy.md#accuracy-requests) chooses the number of independent rows

```math
B=\max(1,\lceil2(H/\epsilon)^2\log(2/\delta)\rceil)
```

with $\delta=1-c$. Here $H$ bounds the physical score of one row over every row the sampling law can draw. With this $B$, the Hoeffding part of the radius is at most $\epsilon$, and the shots are $B$ times `SampledPairs.repeats`. The reported covering radius adds both evolution and model bias to the Hoeffding part, so the request constrains `sampling_radius_q` or `sampling_radius_n`, not the full covering radius.

At zero elapsed time or zero inputs, no row is drawn. The no-evolution readout then takes the per-setting count of a `QuadraticForm` from [Accuracy requests](lchs_accuracy.md#accuracy-requests), which need not be a multiple of `SampledPairs.repeats`, or no shots when the output is known from the input.

The Plan describes the $B$ rows with one measurement setting whose row index runs from 0 to $B-1$. Its `Program`, NWQLib's description of a circuit run as named steps, therefore has the same size for every $B$. Only the arrays of the drawn rows grow with $B$. Planning refuses a $B$ whose arrays would exceed `max_bytes` before it draws any row.

Each row is one circuit of the Run. A Run on a backend that may charge for its use, such as IBM, sets `ExecutionLimits.max_total_circuits` to 512 unless it is given. A Plan with more rows therefore runs there only with a larger limit. Without it, preparation refuses the Run before any circuit runs and names the count it needs. To set the limit, import `ExecutionLimits` from `nwqlib.execution` and pass it as in `solve(plan, backend=backend, limits=ExecutionLimits(max_total_circuits=B))`.
