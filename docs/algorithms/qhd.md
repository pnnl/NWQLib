# QHD

Quantum Hamiltonian descent (QHD) searches for a low value of an objective inside a box. It evolves a state on a finite grid. The point where probability concentrates and the best point observed can differ, so QHD reports both.

[Check the grid](#separate-grid-error-from-search-error) · [Constraints and refinement](#extend-the-search) · <span class="section-links"><a id="qhd-guide"></a><a id="using-qhd"></a><a id="example-notebooks"></a><a id="what-a-plan-fixes"></a><a id="limits"></a><a id="readout"></a><a id="most-probable-point-and-tie-rule"></a><a id="printed-summary"></a><a id="large-or-missing-tie-windows"></a><a id="position-moments"></a><a id="marginals-histogram-and-consistency-checks"></a><a id="cost-and-existing-evidence"></a><a id="work-and-memory-limits"></a><a id="rejected-runs-and-remedies"></a><a id="cost-of-the-one-hot-potential"></a><a id="explicit-verification"></a><a id="grid-minimum-comparison"></a><a id="fidelity-comparisons"></a><a id="what-to-report-with-a-result"></a><a id="terms"></a><a id="notes-on-the-terms"></a><a id="measured-evidence"></a><a id="tests-against-independent-references"></a><a id="source-map"></a><a id="implementation-map"></a><a id="references"></a></span>[Full QHD guide](qhd_guide.md) · [API](../api/algorithms/qhd.md)

## Minimize a function on an interval

Supply a SymPy expression, its variables in coordinate order and a pair of bounds for every variable. This example runs locally with [Aer](../quickstart.md#install).

```python
import sympy as sp
from nwqlib import Optimization, estimate, plan, solve
from nwqlib.algorithms import QHD

x = sp.Symbol("x", real=True)
problem = Optimization(objective=(x - 0.2)**2,
                       variables=(x,), bounds=((-1., 1.),))
selected = plan(problem, method=QHD(), seed=7)
result = solve(selected)
answer = result.analyze()
print(answer.most_probable_coordinates, answer.candidate)
print(answer.objective, answer.valid_probability)
```

The continuous minimum is at $x=0.2$. The default grid contains only $-1/3$ and $1/3$. Both reported points are $1/3$, with objective $4/225\approx0.01778$ and valid probability 1. More shots on that grid cannot produce 0.2.

## Read the two points

| Question | Field on `answer` | Meaning |
| --- | --- | --- |
| Where did the evolution put the most probability? | `most_probable_coordinates` | A most probable grid point, subject to a numerical tie window. |
| Which observed point gave the lowest objective? | `candidate` and `objective` | The best valid point with positive observed weight and its objective. |
| How much probability represents valid points? | `valid_probability` | Probability of outcomes that encode a grid point, before conditioning on validity. |

By default the simulator computes probabilities without shot sampling, subject to numerical rounding. With `shots=N`, the candidate is the best valid sampled point. Neither point establishes a continuous global optimum.

## Choose where to spend more work

- **Resolve the grid.** With $d$ variables and $K$ points per variable, a one-hot circuit uses $dK$ qubits. <span class="section-links"><a id="scientific-model-and-ordering"></a><a id="grids"></a><a id="tabulating-the-objective"></a><a id="special-functions"></a><a id="time-stepping"></a><a id="rotation-threshold"></a><a id="classical-evaluation-of-the-model"></a><a id="objective-constant"></a><a id="schedules-and-coefficient-rule"></a><a id="coefficient-rule"></a><a id="work-of-the-classical-evaluations"></a><a id="split-step-classical-flavor"></a><a id="kinetic-operators"></a><a id="time-discretization-error"></a><a id="work-and-step-counts"></a><a id="mass-and-tie-windows"></a><a id="initial-states-and-preparation"></a><a id="kinetic-ground-state"></a><a id="gaussian-state"></a><a id="choosing-the-initial-state"></a><a id="preparation-circuits"></a><a id="binary-encoding"></a><a id="kinetic-models"></a><a id="circuit-synthesis"></a><a id="reproducing-published-counts"></a><a id="classical-reference-of-the-binary-circuit"></a></span>[Binary encoding](qhd_model.md#binary-encoding) uses $d\log_2 K$ and requires a periodic grid with $K$ a power of two. A change of boundary changes the finite model.
- **Resolve the evolution.** Change `num_steps` while holding the grid and `total_time` fixed. Compare the reported points and probabilities. The [schedule](qhd_model.md#schedules-and-coefficient-rule) sets how the kinetic and objective terms vary in time.
- **Budget the check.** Call `estimate(selected)` for the planned solve. A separate [grid-minimum comparison](qhd_guide.md#grid-minimum-comparison) evaluates the objective at all $K^d$ grid points.

## Separate grid error from search error

For this small example, compare two grids with the same evolution settings. The default interior grid on $[-1,1]$ has spacing $2/(K+1)$. With four points it includes 0.2. The following calculation uses the earlier Result for the two-point grid and runs one new circuit for the four-point grid.

```python
fine = solve(problem, method=QHD(num_grid_points=4), seed=7)
for trial in (result, fine):
    point = trial.analyze()
    print(point.candidate, point.objective)
```

| Points | Best point observed | Objective |
| ---: | ---: | ---: |
| 2 | $1/3$ | About 0.01778 |
| 4 | $0.2$ up to rounding | About 0 |

To check whether the search missed a better point **on the original grid**, request a reference on that grid alone.

```python
from nwqlib.algorithms.qhd import QHDVerification

check = QHDVerification(comparisons=("grid_minimum",))
receipt, facts = result.verify(checks=check)
for item in facts:
    print(item.fact.quantity, item.fact.value.value)
```

The candidate's gap to the two-point grid minimum is zero even though its objective exceeds the continuous minimum. The grid comparison checks the search within the chosen discretization. Comparing the two grids exposes the error from restricting the search to the original points.

## Extend the search

<span class="section-links"><a id="constrained-problems"></a><a id="inner-objective-and-outer-updates"></a><a id="scales-of-the-objective-and-constraints"></a><a id="point-rules-of-each-round"></a><a id="stopping-tests"></a><a id="checks-of-the-supplied-functions"></a><a id="best-point-and-grid-reference"></a><a id="feasibility-tolerance"></a><a id="penalty-and-planning-limits"></a><a id="bounds-absorbed-into-the-box"></a><a id="resource-accounting-and-saving"></a><a id="refinement-inside-each-round"></a><a id="slack-variables-for-inequality-constraints"></a><a id="choosing-the-inequality-form"></a><a id="slack-term-and-outer-update"></a><a id="slack-range-and-grid"></a><a id="slack-grid-error-bound"></a><a id="point-rules-and-recorded-values-with-slack"></a><a id="automatic-selection-of-the-inequality-form"></a><a id="records-saving-and-planning-of-a-constrained-run"></a><a id="comparison-of-the-three-forms"></a><a id="durable-constrained-runs"></a><a id="save-a-constrained-run-in-a-directory"></a><a id="resume-a-constrained-run"></a><a id="limits-of-recovery"></a><a id="archives-and-run-directories"></a></span>[Constrained problems](qhd_constrained.md) use `solve_augmented_lagrangian`. Check infeasibility alongside the objective. For equalities, set [`feasibility_tolerance`](qhd_constrained.md#feasibility-tolerance) explicitly. With a grid-point rule, check that some point on the grid can meet that tolerance.

To search smaller boxes with the same number of points per axis, use <span class="section-links"><a id="box-refinement"></a><a id="how-each-level-chooses-the-next-box"></a><a id="confidence-bounds-for-selected-regions"></a><a id="search-model-and-physical-model"></a><a id="point-rules-of-each-level"></a><a id="potential-gain"></a><a id="invariances-and-added-constants"></a><a id="initial-state-of-each-level"></a><a id="stall-splits"></a><a id="stopping-rules"></a><a id="resources-of-a-refinement"></a><a id="durable-refinement"></a></span>[`refine_box`](qhd_refinement.md). Each new box costs another solve and can exclude the global minimizer.

## Plan a larger search

| Task | Where to start |
| --- | --- |
| Choose boundary conditions and coordinates | [Grid spacing and endpoints](qhd_model.md#grids) |
| Compare classical evolution models | [Classical evaluation and step choices](qhd_model.md#classical-evaluation-of-the-model) |
| Understand a tie between two points | [Tie rule and reported point](qhd_guide.md#most-probable-point-and-tie-rule) |
| Identify which work or memory check failed | <span class="section-links"><a id="numerical-guarantees"></a><a id="objective-constant-and-running-phase-total"></a><a id="tie-window"></a><a id="state-budgets"></a><a id="schrodinger-evaluation"></a><a id="binary-ir_product-evaluation"></a><a id="one-hot-ir-product-reference"></a><a id="split-step-evaluation"></a><a id="recorded-budgets-and-initial-vectors"></a><a id="circuit-probabilities"></a><a id="window-sizes"></a><a id="normal-binary64-range"></a><a id="planning-limits"></a><a id="planning-tables-and-steps"></a><a id="classical-kernel-work-and-bytes"></a><a id="binary-construction-work"></a><a id="rotation-count-checks"></a><a id="planning-constrained-and-refinement"></a></span>[Stage costs and planning limits](qhd_limits.md#planning-limits) |
| Estimate rotations and T gates | <span class="section-links"><a id="fault-tolerant-resources"></a><a id="rotation-counts"></a><a id="clifford-replacement-and-synthesis-budget"></a><a id="t-estimate"></a><a id="comparison-with-published-and-compiled-counts"></a><a id="error-sources-of-one-circuit"></a><a id="evolution-bound"></a><a id="later-stages-of-a-one-hot-circuit"></a><a id="later-stages-of-a-binary-circuit"></a><a id="circuit-total-and-arithmetic-assumptions"></a><a id="totals-over-constrained-and-refinement-runs"></a></span>[Circuit costs and synthesis budget](qhd_resources.md#t-estimate) |
| Find the model equations and assumptions | [Source map](qhd_guide.md#source-map) and [code map](qhd_guide.md#implementation-map) |
