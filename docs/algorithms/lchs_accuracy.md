# LCHS selection and accuracy {#selection-and-accuracy}

[Linear combination of Hamiltonian simulation (LCHS)](lchs.md) approximates $e^{-AT}$ by a weighted sum of unitary evolutions. For $A=L+iH$ with $L$ and $H$ Hermitian and $L$ positive semidefinite (PSD), the branches evolve under $kL+H$. Increasing the cutoff $K$ extends the integration range $[-K,K]$ in $k$. Refining the quadrature changes how that range is sampled. The [heat-flow example](#error-budget) separates these two errors from the error of approximating each evolution.

## Default kernel and cutoff

The default kernel is `near_optimal_eq7` with `beta=.75`, composite Gauss quadrature, `truncation_multiplier=1` and `approx_tol=.01`. This value of $\beta$ lies in the practical range of [An et al. (2026)](https://arxiv.org/abs/2312.03916v2), [Sec. 2.2](https://arxiv.org/html/2312.03916v2#S2.SS2). With this kernel and quadrature, half the tolerance goes to the cutoff tail and half to the $k$ quadrature. The cutoff $K$ is chosen by inverting the finite tail bound of their Eq. (186), independently of the panel width. An explicit `truncation_multiplier` of at least one can enlarge this cutoff.

The closed tail bound is $2e^{-x}/(\beta C_\beta x)$, with $x=\cos(\beta\pi/2)K^\beta$ and the normalization constant $C_\beta=2\pi e^{-2^\beta}$ of the kernel $g_\beta$. It follows from [An et al. (2026)](https://arxiv.org/abs/2312.03916v2), Eq. (186), and the bound

```math
E_1(x)=\int_x^\infty e^{-v}\,dv/v\le e^{-x}/x
```

[Proposition 26](../mathematics.md#r26) gives the derivation. For $K\ge1$, Eq. (62) of [An et al. (2026)](https://arxiv.org/abs/2312.03916v2) may tighten the tail bound.

## Gauss panel bound

For the default kernel–quadrature pair, $Q$-point Gauss panels are selected with the Bernstein-ellipse bound of [Trefethen (2013)](https://people.maths.ox.ac.uk/trefethen/ATAP/), Theorem 19.3, Eq. (19.8) ([chapter source](https://www.chebfun.org/ATAP/chap19.m)), used with index $n=Q-1$. The panel prescription that [An et al. (2026)](https://arxiv.org/abs/2312.03916v2) give in Lemma 11, Eqs. (64)–(65), assumes $T\max\|L\|\ge32/e$. The [two-coordinate example](lchs_guide.md#solve-a-linear-ode) has $T\|L\|=.045$, so that assumption fails there, while the ellipse bound holds for every $T\|L\|\ge0$.

Let $m$ be the number of panels on each half of $[-K,K]$, so each panel has width $h=K/m$. With margin $d_0=.1$ from the boundaries of the analytic strip $|\operatorname{Im}k|<1$, the ellipse lies in $|\operatorname{Im}k|\le b_0$ with $b_0=1-d_0=.9$. Its parameter $\rho$ satisfies $\log\rho=\operatorname{asinh}(2b_0/h)$, and the bound is

```math
\frac{64K\,e^{b_0T\|L\|}}{15C_\beta d_0(\rho^2-1)\rho^{2(Q-1)}}.
```

The bound holds for noncommuting $L$ and $H$ and has no dimension factor ([Proposition 27](../mathematics.md#r27)).

The finite scalar search chooses the fewest nodes that satisfy this bound and builds only that grid. For each successive number $m$ of panels per half-axis, it chooses the least number $Q\ge2$ of Gauss nodes per panel that satisfies the bound, giving $2mQ\ge4m$ nodes in total. Once $4m$ exceeds the smallest total node count already found, neither this nor any larger $m$ can improve that count, so the search stops. The field `quadrature.h1` of the coefficient table that `resolve_lchs_coefficient_plan` returns is that grid's panel width. Rules other than Gauss have no panel width.

The bound is for the $Q$-point Gauss rule with exact nodes and weights. Errors from their floating-point construction and from the evaluation of the weighted sum lie outside this component. They belong to `native_floating_point`, which LCHS reports as unknown. Bounds are binary64 evaluations, not interval arithmetic. A positive bound that underflows is rounded upward and never reported as an exact zero.

## Bounds and observed discrepancies

For the [two-coordinate example](lchs_guide.md#solve-a-linear-ode), $K$ is about `27.51574`, the tail bound is `.005` and the quadrature bound is about `.00431140`. With this unit input and no PSD shift, the entries `kernel_approximation` and `k_quadrature` of `plan.facts` equal these unit-input bounds. The observed absolute L2 discrepancy is about `.000821472`.

Changing the tolerance to `.001` selects 396 branches, with tail bound about `.0005` and quadrature bound about `.000450744`. The classical finite sum at this tolerance has discrepancy about `.0000532605`. That finer dense SELECT needs 512 address slots and ten qubits and fits the construction limits. The two component bounds do not bound the total physical-output error, which also depends on input scaling, PSD recovery, preparation, evolution and numerical errors.

The quadrature bound can be conservative even when its numerical reference resolves the component error.

For example, for $L=.5I+.2Z$, $H=.3X$, $T=1$, $\beta=.75$ and tolerance `.01`, the 216-node rule uses $K=27.515743$, nine panels per half-axis and 12 points per panel. Its finite Gauss sum differs from an adaptive integral over $[-K,K]$ by about $1.41\times10^{-10}$ in operator norm, against the quadrature bound `.00416129`. The adaptive reference's error estimate is $1.65\times10^{-13}$, which is numerical resolution evidence rather than a deterministic enclosure. The same finite sum differs from $e^{-T(L+iH)}$ by `.000731460`, against the combined tail and quadrature bound `.00916129`. The finite-interval comparison isolates quadrature error, while the propagator comparison also includes the cutoff approximation.

## Coefficient one-norm and floating-point rounding

The component bounds describe the ideal finite sum, with exact nodes, weights and coefficients in exact arithmetic. The norms of its terms add up to $\alpha$ times the input norm, where $\alpha$ is the coefficient one-norm, while the exact solution of the shifted problem is no larger than the input norm. A large $\alpha$ therefore means cancellation. Binary64 evaluation carries rounding of order $u_{\rm fp}\alpha$ times the input norm, with unit roundoff $u_{\rm fp}=2^{-53}$.

Because LCHS reports floating-point error as unknown, planning refuses a coefficient table whose $u_{\rm fp}\alpha$ exceeds 0.1 times `approx_tol`. QSP synthesis and each node of `trotter_error_budgeted` receive the same fraction of `approx_tol`. This refusal is a scale check of the sum's evaluation. It does not bound the binary64 construction of the nodes, weights and coefficients.

This refusal affects the Low–Somma kernel with a large shift $c$, whose $\alpha$ is close to $e^c\operatorname{erfc}(1/(2\gamma))$, about 1.2e16 at $c=50$. Here $\gamma$ is the kernel width that [Low and Somma (2025)](https://arxiv.org/abs/2508.19238v2), [Theorem 2](https://arxiv.org/html/2508.19238v2) selects.

The node savings of the Low–Somma kernel can increase the coefficient one-norm $\alpha$. At the same $T=\|L\|=1$, tolerance $10^{-4}$ and symmetric trapezoidal rule, $c=1$ uses 203 nodes with $\alpha\approx2.26846$, while $c=5$ uses 79 with $\alpha\approx54.6904$. The $1/\alpha^2$ scale is `.194329` at $c=1$ and `.000334332` at $c=5$. For an ideal LCU with unit input and contractive target $x$, a finite vector error $\|\widehat x-x\|\le\eta$ implies $p_{\rm succ}\le\min(1,(1+\eta)^2/\alpha^2)$. The $1/\alpha^2$ scale is not an equality. Sampled scalar discrepancies do not establish the vector-error assumption uniformly over matrices.

## Error components

Error components fall into two classes. Discretization error (the kernel-integral error, $k$ quadrature and, with a source, Duhamel quadrature) separates the exact propagator from the ideal finite sum. The finite sum computed with the stored binary64 nodes, weights and coefficients differs from the ideal one by the error of their floating-point construction, which belongs to `native_floating_point`. Construction error (product-formula or QSP synthesis and approximate state preparation) separates that computed finite sum from the block the circuit applies.

Each stage becomes a physical-vector bound by its own rule:

- The kernel-integral, $k$-quadrature and product-formula stages are weighted per application by the input norm, the Duhamel weight and `exp(shift*elapsed)`.
- For QSP synthesis the physical error contribution is $\gamma$ times the error of the compensated QSP block. An error $\delta_{\rm lcu}$ in preparing the coefficient state contributes at most $2\gamma\delta_{\rm lcu}$, since the circuit uses both the preparation and its inverse. Here $\gamma$ is the physical coefficient-state recovery factor before the separate QSP block recovery.
- The Duhamel and input-preparation stages are already physical bounds.

Each component is reported with its own value or the reason it is unavailable. When every stage of the construction has a value, the stages are summed once. The Result reports this sum as `algorithmic_approximation` after converting it to the requested output, provided the norm and observable evidence required for that conversion are available and its conditions hold.

One missing stage leaves the sum unknown. Coherent scalar outputs estimated from finite-shot counts leave `algorithmic_approximation` unknown even when all stages have values, because a norm estimated from counts does not supply the conversion ([Accuracy requests](#accuracy-requests)). `native_floating_point` and sampling stay separate terms, so the sum does not bound the total physical-output error.

The synthesis and preparation stages take their values from the chosen construction, whichever kernel–quadrature pair supplies the grid. `low_somma_f2` gives a third of `approx_tol` to each of its kernel and $k$-quadrature components. Its coefficient table lists `trotter_synthesis` and the two preparation stages, which this split does not cover, in `unbudgeted_error_stages` of its `compatibility` field, with `certificate_status="incomplete"`. These entries describe the split and change no reported value.

With this pair as with the others, a direct preparation gives its stage the value zero, an ideal value that says nothing about rounding. With every pair, `trotter_error_budgeted`, `qsp_block_encoding` and the periodic Strang construction report their synthesis bounds. These stages stay unknown:

- the state-preparation errors of `"mps_circuit"`, for the coefficient or the initial state,
- the state-preparation errors of `lcu_prep="analytic"`,
- for a dense $A$, the synthesis stage of fixed-step `trotter` and the Duhamel stage of a nonzero constant source, until `LCHSRefinement` evaluates them.

Any stage that remains unknown leaves the sum unknown.

Exact readout computes the norm without shot sampling, subject to numerical rounding. For `NormalizedExpectation`, a complete physical L2 bound $\delta$, physical norm $r>\delta\ge0$ from exact readout and finite $w\ge\|O\|$ give the sharp bound $2w\delta/r$ for a Hermitian observable ([Proposition 30](../mathematics.md#r30)). Missing component, norm or observable evidence leaves that conversion unknown. A sampled norm estimate does not supply the radius required by this deterministic conversion. This exact-arithmetic relation is evaluated with ordinary scalar rounding. The floating-point errors of the computed vector are treated separately.

Planning fixes the inputs of the kernel-integral, $k$-quadrature and budgeted product-formula bounds, so `plan(...).facts` already holds their values. A classical `Plan` lists these stages, and its Result records the same values as sums over the executed applications. A quantum `Plan` also lists the preparation stages and, for QSP, the QSP synthesis stage.

For a dense $A$, the synthesis stage of fixed-step `trotter` and the Duhamel stage of a nonzero constant source stay unknown with both classical and quantum execution until `LCHSRefinement` evaluates them. Fixed-step `trotter` meanwhile lists `trotter_pruning`, the part of that unknown synthesis error that planning can bound. A refined `trotter_synthesis` contains `trotter_pruning`, so this part is counted once. To evaluate the Duhamel stage after the solve, call `result.verify(checks=LCHSRefinement(components=("duhamel",)))`. For the product-formula stage, use `components=("fixed_pf",)` instead. `LCHSRefinement` is imported from `nwqlib.algorithms.lchs`.

Refinement evaluates these stages at the saved nodes and step counts and chooses no new grid or step count. The Duhamel stage grows as $\|A\|^{2m}$, with $m$ the number `duhamel_nodes` of Duhamel nodes, so refinement evaluates it with $\|A\|$ itself. For a Hermitian $A$ this norm comes from the eigenvalues of $L$ that planning computed, and for another $A$ from one computation of its singular values without singular vectors. The norms that `components=("spectral_norms",)` reports follow the same rule, so a Hermitian $A$ is not decomposed again whether the two components are requested alone or together. For quantum `qsp_block_encoding`, if planning establishes $A=0$, the source integrand is constant. Its Duhamel quadrature error is already zero before refinement.

## Comparing Methods

The function `compare` plans several configured LCHS Methods for one [Problem](../glossary.md#problem) and estimates their resources before execution. Kernels compared on identical signed-binary nodes isolate the kernel change. The Low–Somma kernel selects its own symmetric trapezoidal grid from its tolerance, so a comparison that includes it changes the kernel–quadrature pair. Comparisons at fixed construction settings do not measure cost at matched accuracy. The [MPS analysis](lchs_guide.md#coefficient-mps-analysis) studies compression and circuit fitting for one kernel–quadrature pair.

## Automatic choice of the kernel and grid {#automatic-kernel-and-grid}

The kernel–quadrature pair stays the default pair unless you ask planning to choose it. `LCHS(lchs_kernel="auto", k_quadrature="auto")`, both without parameters, compares a fixed list of at most 12 pairs with the coherent estimator, the `qsp_block_encoding` backend and quantum execution:

- the default pair with `beta` 0.75 (`acl`), 0.7 (`acl_beta_0.7`) and 0.8 (`acl_beta_0.8`), and with `beta=0.75` on the narrower strip $|\operatorname{Im}k|\le0.5$ of its Gauss panel bound (`acl_strip_0.5`),
- `low_somma_f2` with its trapezoid rule for $c$ 1 (`low_somma`), 0.5 (`low_somma_c_0.5`) and 2 (`low_somma_c_2`), each also on the uniform grid of $J=2^p-1$ nodes per side when that differs (the same label followed by `_free_grid`),
- the Apel–Berntson kernel ([Apel and Berntson (2026)](https://arxiv.org/abs/2610.03669v1), a preprint) with its tanh–sinh rule at the paper's radius (`apel_berntson`),
- for `Samples` and `accuracy` requests, one more Apel–Berntson radius from the stationary point of a leading-cost model of the circuit's normalization ([the extra radius](lchs_derivations.md#apel-berntson-radius)), a heuristic proposal that this comparison then evaluates like the other pairs (`apel_berntson_kk6`).

The automatic choice is refused with another explicit backend, with classical execution or with `estimator="sampled_pairs"`. Building the Method refuses `"auto"` when it is given for only one of `lchs_kernel` and `k_quadrature`.

For each pair, planning builds the grid and chooses the route without fitting phases. It then keeps the grid whose route costs least for the requested output, with these costs:

- for exact or fixed-shot readout, the CX count per circuit,
- for `Samples`, that count times the squared recovery factor,
- for an `accuracy` request, the CX count times the shots.

Ties keep the earlier pair, so the default pair wins a tie. Only the chosen grid's phases are fitted. The list is an engineering choice, not an optimum over kernels, parameters or quadrature rules.

With fixed `shots`, `print(plan)` can report a route with a smaller recovery factor on another pair. It names that pair by the label that follows `on grid` in its output. To use that route, name it in `ham_evo=QSPBlockEncoding(route=...)` and the pair in `lchs_kernel` and `k_quadrature`.

For example, the pair `acl_beta_0.7` is named with `k_quadrature=ProviderConfig(implementation="composite_gauss")` and `lchs_kernel=ProviderConfig(implementation="near_optimal_eq7", parameters={"beta": .7})`.

The narrower strip and the `_free_grid` grids have no such parameters, so this report leaves them out and only `"auto"` can choose them. Naming a route without its pair keeps the comparison of pairs, by CX count. A particular commuting product ([Evolution backends](lchs_evolution.md#native-methods-and-physical-coordinates)) is reported but cannot be named, because `QSPBlockEncoding.route` has no parameter for its $H$ factor. `QSPBlockEncoding(route="commuting_product")` restricts the choice to that family. An `accuracy` request then chooses among its members by shots times CX, or by recovery factor first when their CX counts are unknown.

Planning checks `max_quadrature_work`, `max_bytes` and the applicable work limits for each pair separately. One planning pass can build up to 12 grids and compare their routes. If a calculation exceeds one of these limits, planning stops and reports the amount needed. These limits also apply to the search for the additional Apel–Berntson radius. Every computer with enough memory therefore compares the same pairs, and a pair is recorded as refused only for a mathematical or structural reason. Planning keeps at most two grids at a time, the best so far and the one being built.

The Plan records every pair with its parameters, outcome, route, cost and work, and the size, finite kernel mass and component error bounds of each grid it built.

## Accuracy requests {#accuracy-requests}

For a physical `NormSquared` or `QuadraticForm` output with quantum execution, `plan`, `solve` and `compare` accept `accuracy=Accuracy(absolute_tolerance=epsilon, component="sampling", confidence=c)` in place of `shots`. The library chooses a measurement budget for a sampling radius of at most $\epsilon$. The estimator determines what that radius covers. For either estimator, if you [choose a measurement](../run_archives.md#settings-submitted-directly) from several attempts at the same setting, the confidence statement assumes that your choice is independent of the outcomes.

- **Coherent readout.** With independent, stationary shots in each measurement setting, the estimated moment lies within the reported radius of its finite-circuit expectation with probability at least $c$. A setting that returns fewer shots than requested widens the radius when it still supplies a measurement. Using this confidence level assumes that the number of shots returned is independent of their outcomes.
- **Sampled branch pairs.** Each independent row samples a branch pair and, for a sum of observable terms, a term to measure. Its repeated shots give one row mean. With all planned rows complete, the estimate lies within the sampling radius of the expected row mean with probability at least $c$ under the [sampling model](lchs_evolution.md#sampled-branch-pairs). A shortened row makes this interval unavailable. At zero elapsed time there are no branch draws, and any required initial-state measurement uses ordinary grouped shots.

`Coherent.fail_prob` must keep its default or equal $1-c$, and the same holds for `SampledPairs.fail_prob`.

The sampling radius covers the randomness of the measurements and, for sampled pairs, the choice of rows. The Result reports the approximation error separately as `algorithmic_approximation`.

- With the coherent estimator that value is unknown for these finite-shot outputs, because converting the vector error bound into a bound on the norm or the quadratic form needs the norm of the computed state from an exact readout. An estimate of that norm from the counts does not replace it.
- With sampled branch pairs it holds the numerical estimate of the evolution and model bias bounds ([Sampled branch pairs](lchs_evolution.md#sampled-branch-pairs)) when both bounds are available, and is unknown otherwise.

The following are refused:

- a total or relative accuracy, which is not a sampling request,
- a `NormalizedExpectation`, whose positive denominator interval is unknown before the counts,
- vector outputs, which take no shots,
- `Samples`,
- classical execution.

With the coherent estimator the request needs the `qsp_block_encoding` backend. For each route, `LCHS.sampling_shots` finds the count of shots per measurement setting that inverts the radius the result reports. It then chooses the route with the smallest predicted quantum cost, the product of shots, settings and CX count per circuit. The CX count is an upper bound before routing, so the choice minimizes this predicted cost, not a measured cost. Routes whose CX count is unknown are not ranked by this predicted cost. [Evolution backends](lchs_evolution.md#native-methods-and-physical-coordinates) gives the order used when no eligible route has a known count.

Within one `plan`, `solve` or `compare` call, this choice is made once, and the phases are fitted once, for the chosen route. For sampled branch pairs, [Sampled branch pairs](lchs_evolution.md#sampled-branch-pairs) gives the count of independent rows.

## Error budget for heat flow on a ring {#error-budget}

For heat flow on a ring, `plan(...).facts` gives every error bound before anything runs, and only the cutoff tail, the $k$ quadrature and the Strang product have nonzero bounds.

The problem is $du/dt=-Lu$ with $L=\tfrac14(2I-S-S^\dagger)$ on $2^q$ sites, where $S$ shifts the site index by one. It starts from a unit point source at site 0 and runs until $T=1$, with $L$ given as a [periodic stencil](lchs_evolution.md#periodic-stencils). `approx_tol=0.005` is split equally between the cutoff tail and the $k$ quadrature, and `Trotter(synthesis_tol=0.005)` sets the Strang step count. With the default kernel–quadrature pair, the three bounds together bound the ideal L2 error of the physical solution by 0.01 for this unit input, before rounding in the circuit and sampling.

```python
import numpy as np
from scipy.linalg import expm
from math import fsum
from nwqlib import LinearDynamics, plan
from nwqlib.algorithms import LCHS
from nwqlib.algorithms.lchs import Trotter, resolve_lchs_coefficient_plan
from nwqlib.operators import PeriodicStencil
from nwqlib.problems import ingest_occupation

q = 3  # eight coordinates for the ideal finite-branch comparison
heat = LinearDynamics(A=PeriodicStencil(q, mass=0.0, diffusion=0.25),
                      initial_state=ingest_occupation("0" * q, num_qubits=q),
                      time=1.0)
method = LCHS(ham_evo=Trotter(synthesis_tol=0.005), approx_tol=0.005)
selected = plan(heat, method=method, seed=7)
for item in selected.facts:
    print(item.fact.quantity, item.fact.value.value)

coefficients = resolve_lchs_coefficient_plan(selected)
r = selected.reconstruction.step_counts[0]
n = 2**q
I = np.eye(n)
S = np.roll(I, 1, axis=0)
E = I[np.arange(n) ^ 1]
O = S @ E @ S.T
terms = []
for k, c in zip(coefficients.nodes, coefficients.coefficients, strict=True):
    angle = k * .25 / r
    half = np.cos(angle / 2) * I + 1j * np.sin(angle / 2) * E
    full = np.cos(angle) * I + 1j * np.sin(angle) * O
    step = half @ full @ half
    terms.append(c * np.exp(-.5j * k) * np.linalg.matrix_power(step, r)[:, 0])
ideal = np.array([complex(fsum(v[j].real for v in terms),
                         fsum(v[j].imag for v in terms)) for j in range(n)])
exact = expm(-(2 * I - S - S.T) / 4)[:, 0]
print(np.linalg.norm(ideal - exact))
```

```text
kernel_approximation 0.002499999999999994
k_quadrature 0.002304654032281964
trotter_synthesis 0.004970884480827643
lcu_coefficient_preparation 0.0
initial_state_preparation 0.0
0.00026603733009986357
```

The coefficient and initial-state preparation bounds are zero because both preparations are direct. The last printed line is the numerical L2 discrepancy of the ideal finite-branch construction from the heat-equation solution. The comparison sums the 270 planned branches with 8×8 matrices and compares the resulting physical solution with `scipy.linalg.expm(-L)[:, 0]`. The discrepancy includes finite kernel, quadrature and Strang approximations. Circuit formation, execution and sampling errors are outside this comparison. The value is about `.000266037` at 23 steps, evaluated with Python 3.12.14, NumPy 2.5.2 and SciPy 1.18.1 on macOS arm64.

| Quantity | Value | How it is obtained |
| --- | --- | --- |
| Kernel | Kernel of [An et al. (2026)](https://arxiv.org/abs/2312.03916v2), Eq. (7), `near_optimal_eq7`, $\beta=0.75$ | Default |
| Cutoff $K$ | 32.1994 | Inverts the tail bound of [An et al. (2026)](https://arxiv.org/abs/2312.03916v2), Eq. (186), at the tail's share, 0.0025 |
| Gauss rule | 18 panels of 15 points | Fewest nodes whose quadrature bound meets the quadrature's share, 0.0025 |
| Branches (address slots) | 270 (512) | One branch per node. Address slots are the branch count rounded up to a power of two |
| Coefficient 1-norm | 1.40522 | Sum of the branch-weight magnitudes, not a success probability |
| Cutoff tail bound, `kernel_approximation` | 0.0025 | Closed-form bound from [An et al. (2026)](https://arxiv.org/abs/2312.03916v2), Eq. (186), evaluated in binary64 |
| Quadrature bound, `k_quadrature` | 0.00230465 | Bernstein-ellipse bound of [Trefethen (2013)](https://people.maths.ox.ac.uk/trefethen/ATAP/), Theorem 19.3, for exact Gauss nodes and weights, evaluated in binary64 |
| Strang coefficient $B$ | 2.62960 | Weighted matching-commutator coefficient for $q\ge3$ |
| Strang steps $r$ | 23 | Smallest $r$ with $B/r^2\le0.005$ |
| Strang bound, `trotter_synthesis`, at $r-1=22$ and at $r$ | 0.00543305 and 0.00497088 | $B/r^2$ in exact rational arithmetic, recorded rounded upward. 22 steps exceed 0.005 |
| Coefficient and initial-state preparation bounds | 0 and 0 | Direct preparation |
| Sum of the bounds | 0.00977554 | Ideal L2 error bound of the physical solution for this unit input, against the target 0.01 |
| Numerical L2 discrepancy at $q=3$ | 0.000266037 | Ideal finite-branch action evaluated with 8×8 matrices, compared with $e^{-L}e_0$ |

![Stacked bounds for cutoff tail 0.0025, quadrature 0.002305 and Strang 0.004971, totaling 0.009776 against target 0.01. A diamond marks the numerical L2 discrepancy 0.0002660 of the ideal finite-branch action at q=3, evaluated with eight-by-eight matrices](../assets/lchs_error_budget.svg)

The diamond marks the numerical discrepancy of the ideal action above. `docs/scripts/error_budget_figures.py` draws the figure from this calculation. Its ordinary invocation runs only the LCHS calculation, and `--qls` separately requests the QLS examples.

For $q\ge3$, the branches, step count and bounds depend on $T\lVert L\rVert=1$ and the diffusion coefficient and are independent of ring size. The diffusion-only matchings commute at $q=1,2$, where the ideal synthesis component is zero and one step suffices. Planning and resource estimation build no circuit and extend the example to rings of up to $2^{100}$ sites:

| System qubits $q$ | Total qubits | Branches (address slots) | Strang steps $r$ | Sum of the bounds | CX upper bound per attempt |
| --- | --- | --- | --- | --- | --- |
| 3 | 12 | 270 (512) | 23 | 0.00977554 | 37,686 |
| 10 | 19 | 270 (512) | 23 | 0.00977554 | 46,518 |
| 20 | 29 | 270 (512) | 23 | 0.00977554 | 74,578 |
| 40 | 49 | 270 (512) | 23 | 0.00977554 | 185,898 |
| 100 | 109 | 270 (512) | 23 | 0.00977554 | 961,458 |

Each row plans the problem above at that $q$ and counts its CX gates ([Resource inspection](lchs_guide.md#resource-inspection)) with `estimate(selected, context=ResourceContext(basis="cx"))`. The CX upper bound counts the CX gates of one coherent attempt before gate cancellation or routing, with no repeat-until-success factor. `ResourceContext` is imported from `nwqlib.resources`.

`estimate` reports the T count of these plans as unavailable in the default, `cx` and `clifford_t` bases, because the coefficient preparation, its inverse and the periodic phase and step blocks have no T-count rule ([Choose the gate basis](../resources.md#selected-laws-and-logical-bases)). [Estimate fault-tolerant resources](../fault-tolerant-resources.md) gives T counts of small compiled circuits.

## Measured values {#measured-values}

| Value | Quantity | Problem and settings | Environment |
| --- | --- | --- | --- |
| `.000821472` | Absolute L2 discrepancy against `expm` | [Two-coordinate example](lchs_guide.md#solve-a-linear-ode), default `LCHS()`, quantum execution on the default local Aer statevector | Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1, Qiskit 2.6.0, Aer 0.18.0, macOS arm64 |
| `.0000532605` | Absolute L2 discrepancy against `expm` | [Two-coordinate example](lchs_guide.md#solve-a-linear-ode), `LCHS(approx_tol=.001)`, `execution="classical"` | Same |
| `.00110499` | Absolute L2 discrepancy against `closed_form` | [Constant-source example](lchs_guide.md#constant-source-example), default `LCHS()`, `execution="classical"` | Same |
| up to 4.2e-5 | Entry error of Qiskit's two-qubit synthesis of a unitary near the identity | 60 random generators ([dependency issues](../dependency_issues.md#two-qubit-synthesis-replaces-weyl-coordinates)) | Qiskit 2.5.2, mechanism reproduced with 2.6.0 |
