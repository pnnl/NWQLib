# QHD box refinement {#box-refinement}

Use refinement when you want to resolve a smaller region without increasing the number of grid points per variable. Each new box costs another [quantum Hamiltonian descent (QHD)](qhd.md) solve. The [probability of the selected region](#confidence-bounds-for-selected-regions) describes the state at that level. It gives no guarantee that the region contains the global minimizer. See [QHD terms](qhd_guide.md#terms) for the point rules and the two models of refinement.

`refine_box` repeats QHD on shrinking boxes, following [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Sec. V. Each level is one ordinary QHD `Plan`, run with `prepare` and `submit` as `solve` runs it. Each level result therefore keeps the `Plan`, the observations and the preparation records (the records of what was built and run) of a single solve. The [scientific notebook](https://github.com/pnnl/NWQLib/blob/main/examples/qhd_scientific.ipynb) refines the shifted Ackley function of that paper and compares the result with the known minimum.

The arguments `execution`, `shots`, `backend`, `seed` and `progress` have their `solve` meaning, and each level plans with its own child of `SeedSequence(seed)`. `limits` applies to the refinement as a whole, and each level Run receives what the earlier levels left of the circuits, shots and saved data.

```python
import sympy as sp

from nwqlib.algorithms.qhd import BoxRefinement, QHD, refine_box
from nwqlib.problems import Optimization

x = sp.Symbol("x", real=True)
problem = Optimization(
    objective=(x - sp.Rational(1, 5))**2,
    variables=(x,),
    bounds=((-1.0, 1.0),),
)
result = refine_box(
    problem,
    qhd=QHD(
        num_grid_points=4,
        num_steps=8,
        total_time=1.0,
        theory_flavor="split_step",
    ),
    options=BoxRefinement(),
    execution="classical",
    seed=7,
)
print(result.candidate, result.objective, result.termination)
```

```text
(0.20000000000000018,) 0.0 box_unchanged
```

The refinement stops with `box_unchanged`, which means that the next box equals the current one. It stops at a point within rounding of the minimizer 0.2.

These calls summarize, save and reload a refinement:

- `print(result)` summarizes a standalone `BoxRefinementResult` from its recorded levels, selected point, termination and resources.
- `result.report()` returns the corresponding structured report.
- `result.save(path)` saves the original problem, refinement record and completed level Results in a new archive.
- `load_box_refinement(path)` loads that archive without planning or execution.

To preserve an in-progress refinement, pass `directory=path` to `refine_box` and continue it from that directory with `resume_box_refinement(path, backend=...)`.

## How each level chooses the next box

Each level divides every marginal by the valid mass ([Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Eq. (12)) and keeps one index interval per variable. Following Eq. (13) of the same paper, the interval is built as follows:

1. It starts at the most probable index.
2. It adds the more probable neighbor until its conditional mass $m_j$ reaches `mass_threshold` or it covers the axis.

[Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1) break no ties. NWQLib starts at the smallest index among equal largest values and adds the lower neighbor on equal values, which makes the interval a deterministic function of the marginal.

Each kept grid point represents its centered cell, whose faces are the midpoints between its coordinate and those of its neighbors, $x_i - h/2$ and $x_i + h/2$ on a uniform grid of spacing $h$. An interval that reaches an end index keeps that face of the box. The next box is the product of the kept cells. Eq. (14) of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1) lets each point represent the cell to its right instead, which moves each bound by half a cell.

On a periodic grid the interval does not wrap from the last index to the first, so the next box is a sub-box that does not cross the identified faces of the level box. When the interval must include both end indices to reach the mass threshold, it spans the whole axis and the side keeps its full width, so the result can depend on where the period is cut. The next level keeps the periodic kinetic operator on its sub-box as a choice of the search, although the objective need not be periodic there.

## Confidence bounds for selected regions

With counts, `print(result)` and `result.report()` automatically give a lower bound on each selected region's mass in that level's backend-sampled distribution conditioned on valid decoding. The default total failure probability is the conventional 0.05, a chosen value rather than a derived one. It gives 95% confidence simultaneous over the configured run, and `result.report(failure_probability=...)` takes your own value.

For one-hot readout, the distribution is conditional on one excitation in every variable register. A bound of one for the full valid grid does not mean that every raw outcome decoded validly. Binary readout treats every complete register outcome as valid.

The [example](#box-refinement) uses classical execution without sampled counts, so `confidence` is `None`. For a refinement with counts, use the same calls to choose the failure probability.

```python
report = result.report()                     # total failure probability 0.05
confidence = report["confidence"]
result.report(failure_probability=0.01)      # total failure probability 0.01
result.report(failure_probability=None)      # omit the statistical report
```

To interpret the simultaneous confidence statement, fix the failure probability $\alpha$ before inspecting the counts. The configured horizon H is `max_levels` for standalone refinement and `max_iterations * max_levels` for a constrained run, even after early termination. Each level uses its own inner dimension, including slack coordinates.

The report gives `confidence=None` in these cases:

- exact readout (no shot sampling, subject to numerical rounding),
- no completed levels with counts,
- a constrained run without refinement,
- an explicit `None` failure probability.

The report allocates half of $\alpha$ to Hoeffding bounds over every axis interval that the rule could select, and half to one-sided Clopper–Pearson (CP) bounds over every joint box that it could select. It then selects the larger available lower bound. This correction covers the box chosen from the same samples. At a stall split, the selected region is the chosen side including the valley, with every other axis whole.

[Proposition 49](../mathematics.md#r49) gives the assumptions and proof of NWQLib's simultaneous selected-region coverage bound for adaptive box refinement. The refinement procedure is based on [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Sec. V. The coverage bound requires independent draws from the level's fixed conditional sampling distribution. It does not cover correlated shots, changes of sampling population within a batch or stopping shots according to the positions already observed.

Each `RefinementLevel` records these counts:

- `valid_count`, the integer number S of valid draws,
- `returned_shots`, the raw returned count,
- `region_axis_counts`, the selected region's axis hit counts,
- `region_count`, the selected region's joint hit count M.

The report uses $M/S$ for the selected region's empirical mass. Its `confidence["levels"]` entries give the region's indices, counts, both lower bounds, the selected bound and method, and any reason CP was unavailable. An augmented-Lagrangian entry also names the round. The report is computed from these saved scalars, without scanning observations or repeating a solve.

The fields `axis_masses`, `joint_mass_bound` and `joint_mass` describe the level's rounded observed distribution. `joint_mass_bound` evaluates the marginal union formula $\max(0, 1 - \sum_j (1 - m_j))$, while `joint_mass` uses the joint observations and can be larger because it includes their correlations. For counts, both describe the empirical distribution conditioned on valid decoding. At a split they still describe the ordinary interval box, which is the whole level box, and `split.region_masses` gives the two side masses. The coverage report instead uses the selected side's integer counts.

The displayed statistical bounds are binary64 approximations. CP can be unavailable outside its stated numerical range, in which case the report uses Hoeffding with its original half of the failure budget. Full-support mass is one by the definition of the conditional distribution. Neither a high empirical mass nor its population lower bound establishes that the global minimizer lies in the region. Bounds from different levels cannot be multiplied into coverage of the final box under the first level's distribution.

The [sufficient shot budgets](../mathematics.md#sufficient-valid-shot-budgets) help interpret a requested mass. The report uses the counts obtained and does not change the requested shots.

For example, with $K = 64$, $d = 2$, H = 60 and $\alpha = 0.05$, 2295 valid draws suffice for a CP lower bound of 0.99 when every valid draw hits the selected region. This statement is conditional on the observed all-hit event. It neither guarantees that a future batch will hit only that region nor gives a raw-shot budget for noisy one-hot readout.

## Search model and physical model

`scaling` selects what each level solves, `"search_model"` by default. With `"physical"`, a level solves the original objective on the level box. Its kinetic weight $1/h^2$ grows as the box shrinks, so the distribution can spread over the smaller box until an interval covers its whole axis and the box stops changing.

With `"search_model"`, a level solves on the unit box $u \in [0, 1]^d$ the normalized objective

```math
V(u) = \kappa (F(a + D u) - c)/E
```

where a is the lower corner and D the diagonal matrix of side lengths of the level box. Here $\kappa$ is the gain `BoxRefinement.gain`, which is `potential_gain` or 8 when that is left unset. The unit grid has the same spacing at every level, so QHD applies the same dimensionless kinetic operator at every level ([Proposition 48](../mathematics.md#r48)).

E is the sum of the ranges of the support tables of $F(a + D u)$, rounded up, an upper bound on its range over the grid, and c is its constant term plus the table minima, so $(F - c)/E$ lies in [0, 1] on the grid for these tables. Finding E and c takes one planning of the unscaled level objective before the planning of V, and `table_evaluations` in the level resources counts that extra table work.

V is formed from the support expressions of $F(a + D u)$ without its constant term, with the exact table minima and the exact $\kappa/E$. A large constant, as in `1e16 + x`, therefore leaves V unchanged whether SymPy holds it as an integer or as a binary64 number. The planning of V evaluates its tables anew, so a level Plan is the ordinary Plan of its recorded objective, and planning that objective again reproduces the same tables, rounding included.

The unscaled tables and the tables of V both carry rounding of about `u_fp kappa` times `conditioning` relative to the recorded objective. Here `u_fp = 2**-53` is the unit roundoff, and `conditioning = table_magnitude/energy_scale` is the sum of the largest absolute table values divided by E. For tables rounded once and simple expressions, each value of V lies within about `4 u_fp kappa conditioning` of the recorded objective's value. This estimate is not a bound for an arbitrary expression, and the classical evaluation rounds each potential value once more when it sums the terms. Rounding of this size can create or remove ties between grid points.

For example, on four unit grid points with the binary encoding, `exp(x/2**51)` has `conditioning` about 2.25e15. Its solved potential differs from the recorded objective by a quarter of $\kappa$, with a tie that the objective does not have.

A level with `4 u_fp conditioning >= 1`, the scale at which its whole normalized potential can be rounding, reports `numerically_unresolved`. `print(result)` and `report()` name such levels and flag a selected point that comes from one. The flag is a scale diagnostic, not an error bound in either direction. It neither stops the refinement nor changes the selection, and no stopping rule limits `conditioning`.

A level whose table ranges sum to zero has E = 0 and nothing to normalize, and it stops the refinement as `flat_objective`. A level whose table ranges sum to a positive value no larger than the units in the last place of the tables' largest absolute values stops as `unresolved_objective`.

The `unresolved_objective` stop is a resolution rule. The tables cannot tell such a variation from evaluation error, and dividing by E would turn that error into a potential of order one. The stop does not show that the objective is constant.

For example, `exp(2**-52 x)` on the endpoint grid `{0, 1}` is strictly increasing and stops there, as does `sin(x)**2 + cos(x)**2`, which equals 1, on `[-1, 1]` with $K = 6$. Unresolved levels can also appear at deep levels of an objective such as `cos(x)`, whose table values keep their size while their variation shrinks with the box. A polynomial objective keeps its variation, because the substitution $x = a + D u$ is exact and its value at the corner a goes into the constant term rather than the tables.

Search refinement uses a fixed unit-grid kinetic operator $T_u$ and a level-dependent normalized potential. Its Hamiltonian has the form $a(t) T_u + \kappa b(t) (F-c)/E$. The levels share this form, but their sampled potentials can differ. Physical refinement keeps physical coordinates, so shrinking a box can increase the kinetic scale through the inverse square of the grid spacing.

## Point rules of each level

`point_rule` selects the point each level reports. It takes three values:

- `most_probable`, the default, takes the grid point that [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Sec. V, call the candidate solution.
- `best_observed` takes the level result's `candidate`.
- `mode_or_mean` keeps whichever of the most probable point and the conditional mean position has the smaller recorded objective, compared as `relative_objective`, and keeps the most probable point on ties.

The mean is generally not a grid point, so its objective is evaluated off the grid. When that value is not finite and real, the level keeps the grid point and records why in `mean_unavailable`. The rules are shared with the augmented-Lagrangian layer.

For refinement within a constrained round, the inner objective is $L_k$ under the PHR policy and L(x, s) with an inequality representation. A search-model level solves its positive normalization, while a physical level solves the inner objective itself. Comparisons between levels use recorded relative values of the inner objective.

Each level copies its inner readout's `mode_status`. This status describes the joint grid-point tie rule independently of the marginal intervals that choose the next box. An unresolved mode leaves the ordinary refinement and stall-split rules unchanged. In an augmented-Lagrangian round, a selected mode representative carries the status of its inner Result, or of the selected best level with refinement. With slack variables, that status and the copied tie deficit describe the joint point before projection onto the original variables. They do not describe the mode or probability deficit of the marginalized original-variable distribution.

Every reported point and box face comes from the coordinates of the level's own grid, computed with the Method's boundary (`OneHotGrid.grid_value`). A physical level reports and evaluates the objective at its grid coordinate, the point whose probability QHD reports.

A search-model level evaluates $F(a + D u)$ at its unit coordinate u, in the expanded form that its tables evaluate, and records u as `unit_point`. For exact coefficients, this value is F at the exact image $a + D u$ of that point up to the evaluation's rounding. Its reported `point` is the image rounded once to binary64, a display value. F at the rounded point can differ from the recorded objective, or be undefined.

For example, for `-1/(x - c)` with c the binary64 number 1.2, on `[1, 2]` with $K = 4$, the first image is $c + 2^{-54}$, which rounds onto the pole c.

Each level records exactly the tabulated value at its grid point, because it sums the entries of its unscaled support tables and the constant with `fsum`, as the classical evaluation sums the tables. At an off-grid mean, it evaluates each expanded support term of the original objective separately and sums the terms and the constant with `fsum`. These values are taken at the grid coordinate or mean for the physical model and at the unit point for the search model.

The best point is the one whose level has the least recorded `relative_objective`, the objective minus one constant for the whole refinement (see [Invariances and added constants](#invariances-and-added-constants)). The earlier level wins ties. The best point is a finite-grid search result, not a continuous or global optimum.

With exact readout, whenever every grid point has positive probability, `best_observed` is the level's grid point with the least binary64 table value of the level objective, whatever the evolution did. Ties go to the smallest index. The added-constant example of [Invariances and added constants](#invariances-and-added-constants) shows how these values can tie. The most probable point shows where the evolution concentrated probability, and the mode rule does not establish a mathematical minimum of the level objective.

## Potential gain

`potential_gain` multiplies the normalized potential after E is formed, which gives the level Hamiltonian $a(t) T_u + \kappa b(t) (F - c)/E$ with the unit-grid kinetic operator $T_u$. Multiplying F itself would cancel in the normalization. A larger $\kappa$ narrows the ground state of a local well. However, a finite-time evolution need not follow the ground state, and for constant coefficients a larger potential difference also limits the transfer out of a basin in which the state starts. The gain therefore has no general monotone effect.

On the double well `(2 x**2 - 1)**2 + 3 x/5 + 2 (y - 3/10)**2 + 6 x y/5` on `[-1.2, 1.2]**2`, the gains 1, 8 and 64 gave these results ([measured evidence](qhd_guide.md#measured-evidence)):

- $\kappa = 1$ stopped after five levels with best-point error 0.0826 in the infinity norm. At its last level both end cells of each axis held more than 1% of the probability, so every interval of mass 0.99 covered the whole axis.
- $\kappa = 8$ kept shrinking for ten levels to error 0.00325.
- $\kappa = 64$ stopped after seven levels at 0.0791, or after six with 160 or 320 steps, where $\kappa = 1$ and 8 kept their results.

These runs used $K = 6$, $T = 10$, 80 steps, the quadratic schedule with $\gamma = 0.3$, the uniform initial state, threshold 0.99, the most probable point, classical execution, `max_levels=10` and `max_no_improve=10`. With the default `max_no_improve=2`, all three gains stop after three levels at 0.0826. No value is best for every problem.

The default gain 8 comes from a comparison of gains 1 and 8 on three standalone problems ([measured evidence](qhd_guide.md#measured-evidence)). Gain 8 gave the smaller infinity-norm distance of the best point after ten levels on all three. The distances were:

| Problem | $K$ | Gain 8 | Gain 1 |
| --- | --- | --- | --- |
| The same double well | 12 | 5.0e-6 | 2.2e-4 |
| The anisotropic quadratic `(x - 3/10)**2 + (y - 2/5)**2 + x y/2` on `[0, 1] x [-1/2, 3/2]` | 12 | 3.0e-6 | 3.9e-4 |
| The two-variable Ackley function of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Eq. (16), on `[-5, 5]**2` | 32 | 3.0e-8 | 1.4e-5 |

The comparison used two-variable Dirichlet grids with the classical Schrodinger model, $T = 10$, 200 steps, the quadratic schedule, the kinetic initial state, threshold 0.99, the most probable point, `max_levels=10`, `max_no_improve=10` and `max_work = max_bytes = 10**10`.

The Ackley minimizer is the binary64 point (0.961528396769231, 0.3696594771697266) of `examples/generators/qhd_scientific.py`. Sec. VI.A of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1) reports this seed-123 shift as x* ≈ (0.962, 0.370). The point is the fourth of the successive `uniform(-1, 1, size=2)` draws from `numpy.random.RandomState(123)` that the authors' experiment script makes, one per test function. The Ackley draw follows those of the quadratic, Rosenbrock and Rastrigin functions. The paper does not link that script.

The step count must resolve both the kinetic and potential evolution. A larger gain can increase potential phases and product-formula error, so the default gain does not establish that a chosen step count is adequate. The comparison that supports gain 8 uses classical Schrodinger evolution. For a circuit-product comparison, also check the product approximation and the numerical-reference limitations of `ir_product`.

`potential_gain` is configurable because, with `best_observed` and the uniform initial state, gain 1 did better on the double well with exact readout and on one of three sampled Ackley seeds, whose 256 outcomes per level were drawn from each computed distribution with `max_no_improve=2` ([measured evidence](qhd_guide.md#measured-evidence)). The physical model solves the original objective and has no gain, so it rejects an explicit `potential_gain`.

## Invariances and added constants

The search model is invariant under a translation of the box and objective, a positive scaling of each coordinate, a positive multiple of the objective and a constant added to it, for every fixed $\kappa$ ([Proposition 48](../mathematics.md#r48)). Two such runs agree bit for bit when SymPy's exact arithmetic reduces their level objectives to the same expression, the multiple is a power of two, and every level's coordinates and faces map exactly, as with dyadic data. Otherwise they agree to rounding, which can change the choice at a tie or at the threshold.

The search model is a different Hamiltonian at each level, not a change of variables of the original one. For side length $L_j$ of variable j, in u the original kinetic operator is $-1/2 \sum_j L_j^{-2} d^2/du_j^2$, so a box with sides (1, 2) has physical kinetic weights (1, 1/4), where the model uses (1, 1). Search-model results therefore make no claim about the dynamics of the original QHD Hamiltonian.

These invariances concern the problem each level solves. The refinement decides between levels by the recorded objective minus one exact constant C for the whole refinement, the constant term of the first level's expansion. These decisions concern the best level, the no-improvement count, the `mode_or_mean` choice and the split scores. The refinement records these values as `relative_objective` and `relative_scores`.

An added constant enters every level's constant term and C alike. It cancels exactly when the constant and every coefficient of the objective are exact SymPy numbers, such as integers and rationals, so for the same level results it changes none of these decisions, in either model.

In the physical model, the level results themselves can change with `point_rule="best_observed"`, whose level point is the QHD candidate. The candidate is the observed valid point with positive weight that has the least evaluated objective ([Readout](qhd_guide.md#readout)). QHD compares binary64 objective values that include the constant. Next to a large constant these values can therefore tie at every grid point, and the candidate is then the lexicographically smallest grid-index tuple.

For example, adding `2**60 + 1/7` to `(x - 2/7)**2 + 3 (y + 1/9)**2 + x y/5` on `[-0.9, 1.3] x [-1.1, 0.7]` made every physical level with `best_observed` report index (0, 0) ([measured evidence](qhd_guide.md#measured-evidence)). This run used $K = 4$, 10 steps over $T = 4$, mass threshold 0.7 and classical execution. In the same example, the other two point rules of the physical model and all three rules of the search model, whose V holds no constant, gave the same levels as without the constant.

A binary64 `Float` anywhere in the objective makes SymPy form each level's constant term in 53-bit arithmetic at the size of the constant. Next to a large constant, the compared values can then lose the objective's variation as the reported values do. To avoid this, write such coefficients with `sympy.Rational`, which keeps their exact binary64 values.

A positive multiple of the objective multiplies the compared values, exactly when it is a power of two. The reported `objective` is in original units and can lose the objective's variation next to a large constant. For example, `(x - 1/3)**2 + 2**54` rounds to `2**54` at every point of `[0, 1]`, where binary64 numbers are 4 apart.

## Initial state of each level

With the default `level_initial_state="configured"`, every level plans the level problem with the `qhd` argument, its initial state and state preparation included. A `GaussianState` given as `QHD.initial_state` is therefore read in the coordinates of the level problem. In the search model these are the unit coordinates u, so its `center` and `widths` are unit coordinates, not original ones, and the Gaussian keeps its place and widths relative to every level box. In the physical model they are the original coordinates, so the Gaussian stays at one point with fixed widths while the box shrinks, and a later box can exclude its center.

`level_initial_state="best_point_gaussian"` starts every level after the first from a Gaussian centered at the refinement's best point so far. The code behind the published refinement results of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1) does the same, apart from its clipping of the center. The Gaussian's width is `level_gaussian_width` times each side of the level box, 1/6 when left unset. In the search model the Gaussian therefore has width 1/6, and coordinate j of its center is $(p_j - a_j)/L_j$ for the new interval $[a_j, a_j + L_j]$, where $a_j$ is its lower endpoint, $L_j$ its length and $p_j$ coordinate j of the best point.

The center is not clipped. A best point outside the new box, for example in a region that a stall split gave up, gives a Gaussian centered outside it, which the state still normalizes on the grid. The first level starts from `QHD.initial_state`, and each later level records its Gaussian as `initial_state`.

The option helps on some problems and hurts on others. On `(x - 3/10)**2` over `[0, 1]`, a kinetic first level followed by best-point Gaussians ended at best-point error 0.00668, against 0.0534 with the kinetic ground state at every level ([measured evidence](qhd_guide.md#measured-evidence)). Both made six solves, and both results were the same at 128, 512 and 2048 steps. These runs used $K = 16$, `theory_flavor="split_step"`, $T = 1$, the quadratic schedule with $\gamma = 0.3$, gain 8, `max_levels=6` and `max_no_improve=6`. With the default `max_no_improve=2`, the Gaussians stopped after three levels at 0.112.

On the double well of [Potential gain](#potential-gain) at gain 1, the Gaussians after a uniform first level stopped after six levels at error 0.116, against 0.0062 with the uniform state and 0.00022 with the kinetic ground state at every level ([measured evidence](qhd_guide.md#measured-evidence)). After a kinetic first level, they reached 0.00137. These runs used $K = 12$, $T = 10$, 200 steps, `max_levels=10` and `max_no_improve=10`.

That two-variable comparison also covered the anisotropic quadratic and the Ackley function at gains 1 and 8. In all six cases, the kinetic ground state at every level gave the smallest error, whether the Gaussians followed a uniform or a kinetic first level, so `"configured"` is the default. Only the width 1/6 has been compared.

## Stall splits

`stall_split` decides what a level does when its next box equals its box. When both end cells of an axis hold more than $1 - \eta$ of its conditional marginal, every contiguous interval of mass at least $\eta$ contains both ends ([Proposition 50](../mathematics.md#r50)). No interval rule can then shrink that axis. When every axis of a level is kept whole, the default `stall_split="none"` stops the refinement with `box_unchanged`.

With `stall_split="best_region"`, such a level is split instead, at most `max_splits` times (default 1). It is not split when it is the last of `max_levels`, since no later level would solve a region, or when the next level could not run. The refinement stops without spending an evaluation on the split in three cases:

- When the no-improvement count reaches `max_no_improve`, it stops with `no_improvement` before any valley search.
- When the remaining limits cannot cover a level, it stops with `budget_exhausted` before any valley search.
- When neither region a split can keep passes the width floor, it stops with `width_floor`.

The split looks for an index v of an axis marginal p that lies below a larger value on each side. Among these it takes the one with the largest ratio `min(p_left, p_right)/p(v)`, where `p_left` and `p_right` are the largest values of p below and above v. The ratio measures the rise from the valley to the lower of its two peaks and does not change when the marginal is rescaled. It bounds neither the discarded mass nor the objective in either region.

Only resolved valleys take part. With exact readout, the gap between the smaller peak and the valley must exceed the level's point-difference window (`most_probable_tie_window`) divided by the valid mass, plus the rounding of the marginal sums.

With shots, the smaller peak's count must exceed the valley's count by more than $\sqrt{2 N \log(2 H d K/\alpha)}$, with N the valid shots, H `max_levels`, $d$ the number of variables, $K$ the number of grid points per variable and $\alpha = 0.01$. This threshold keeps the probability of accepting any valley that sampling cannot resolve at most 1% over the whole refinement when each level's shots are independent draws from one population. The threshold follows from Hoeffding's inequality for each cell's empirical mass ([Hoeffding (1963)](https://doi.org/10.1080/01621459.1963.10500830), Theorem 1, Eq. (2.3), p. 15, with the lower tail of Eq. (1.4), p. 13) and a union bound over the cells and levels.

The threshold concerns the population that the backend samples, so correlated shots, drift between pooled batches or a systematic device error against the ideal model need a different claim. The augmented-Lagrangian layer runs one refinement per round, so over R rounds the bound is R times 1%. A level without a resolved valley stops with `box_unchanged`, as without the option.

Each strict side of the valley is scored by the original objective at its most probable joint grid point, evaluated as the level's reported grid point is, which takes two objective evaluations. The next level solves the side with the lower score (compared as `relative_scores`) together with the valley cell. The cut is therefore the face of the valley's centered cell toward the other side, and the split discards only that side's probability. Both regions are unions of centered cells of the level grid and keep every other side of the box.

The level records the split in `split`, a `StallSplit` with the axis, the valley, the cut coordinate, both regions with their scored points, scores, relative scores and probabilities, and the discarded probability.

A classical level keeps its joint distribution only in a kept state, so a classical refinement with splits needs `keep_state=True`. A periodic grid with a positive split budget raises `ValueError`, because one cut opens a periodic axis but does not divide it into two regions. An unchanged box after the last split stops the refinement with `split_limit`, whether or not that level has a valley.

A stalled level that does not split states why in `split_declined`. The possible reasons are:

- the level is the last of `max_levels`,
- the split budget is spent,
- the next level cannot run,
- the readout has no tie window,
- no valley passes the resolution screen.

The field explains the stop reported in `termination` and is `None` without the option.

The split gives up the probability of the discarded region and with it the ordinary mass threshold. In exact arithmetic, each strict side of the selected valley holds at least the mass of the end cell that the greedy interval added last. Either region a split can keep therefore holds less than $\eta$ whenever exact greedy growth reached $\eta$ only with that cell ([Proposition 50](../mathematics.md#r50)). The greedy rule compares a running binary64 sum with $\eta$, so a kept region can hold slightly more than $\eta$.

The split replaces only the `box_unchanged` stop. For the same observations, the levels before it are therefore those of the run without it, and the best relative objective, taken over all levels, is never larger than that run's.

The risk lies in the continuation. Each side's score is one objective value at the point where the evolution put the most probability. Such a score is weak evidence about the side's minimum whenever the distribution is not concentrated near the minima. A narrow, deep minimum away from that point, for example in the discarded region, can make the discarded region the better one without changing any value the rule uses. A broad basin can do the same when the distribution is spread out, as on a coarse grid or at a small gain, because the most probable point of each side can then lie far from that side's minimum.

On the double well of [Potential gain](#potential-gain), with $K = 4$, 20 steps, $T = 10$, gain 1, the uniform initial state and exact quantum readout ([measured evidence](qhd_guide.md#measured-evidence)), the first level's sides scored 1.441 and 1.487. The split kept $y \le 0.48$, whose best grid value is -0.631, while the discarded region held the grid point (-0.72, 0.72) of value -0.700 and the continuous minimizer. A peak score therefore cannot justify discarding a region in general, which is why `"none"` is the default.

On the double well of [Potential gain](#potential-gain), the run without a split stops after five levels at best-point error 0.0826 ([measured evidence](qhd_guide.md#measured-evidence)). With `stall_split="best_region"` and `max_splits=1`, the fifth level splits x between its peaks near x = -0.66 and 0.42 and discards 2.4% of that level's distribution. The run then continues in the lower region to error 0.0108 after ten levels, against 0.00325 with $\kappa = 8$ and no split.

The runs with and without a split used the search model at $\kappa = 1$, `keep_state=True`, classical execution, at most ten levels and `max_no_improve=10`. The intervals, the split and the best point were the same with 160 and 320 steps.

A different trigger, which `refine_box` does not offer, would split as soon as one axis is kept whole. On the double well it would split x at level 1, and the same cut with the ordinary y interval reached error 0.000857 in ten solves after discarding 5.7% of that level's distribution. That trigger changes the run before any stall, so nothing bounds its best relative objective by the default run's.

## Stopping rules

Before each level, refinement stops, in this order, when

1. `max_levels` levels are complete (`level_limit`),
2. the next box equals the last one (`box_unchanged`, or `split_limit` after `max_splits` stall splits),
3. a side of the box is at its width floor (`width_floor`),
4. `max_no_improve` consecutive levels passed without a strict decrease of the best relative objective (`no_improvement`), or
5. the remaining limits cannot cover a level (`budget_exhausted`). A quantum level needs one circuit and the requested shots, and every other cumulative limit needs a positive remainder.

A level also stops the refinement in these cases:

- Its tables show no variation (`flat_objective`) or no resolvable variation (`unresolved_objective`).
- Its planning or Run raises an error (`inner_failed`, with the error recorded), for example because the data that the Run would save exceed what remains of the data limit.
- Its result has no valid point (`no_valid_point`).

Completed levels stay in the result, and the work of the stopping level's tables and Run is counted in its resources. When the planning or Run of the first level raises an error, nothing has completed, so the original error is raised, as in the augmented-Lagrangian layer, and a configuration that QHD rejects is reported at once.

The width floor is a resolution condition. A side is resolved while the rounded midpoint of each pair of adjacent grid coordinates lies strictly between them and the first and last midpoints lie strictly inside the faces. Every grid point of a resolved side then has its own binary64 coordinate, and the next box is not empty. A side of n grid intervals reaches the floor at a width of the order of `n ulp(M)`, with M the largest magnitude of its coordinates. Distinct coordinates need not give distinct objective values, which near a smooth minimum stop differing well before the floor.

The grid itself accepts a box only when every kinetic coefficient from $1/h^2$ to $1/(4 h^2)$ is a normal binary64 number with a finite denominator and its binary64 coordinates are strictly increasing. The physical model therefore raises an error for a box such as `[-1e308, 1e308]`, whose width overflows, or `[0, 1e-200]`, whose $h^2$ underflows, and stops with `width_floor` when a later level's box fails this check. The search model solves every level on the unit grid, where this check always passes, and maps the unit points into the box, for example into `[0, 1e-200]`.

## Resources of a refinement

The result's `resources` separate measurement work (circuit preparations and attempts, shots, saved Run data) from classical work (table evaluations, classical evolution, circuit construction, exact synthesis and the refinement's own objective evaluations). `max_plannings` is the largest number of QHD plannings the options allow, two per search-model level and one per physical level. Each operation of a planning is checked against `max_work` and `max_bytes` of the QHD configuration. The table, support, classical-evolution and construction work therefore each stay within `max_plannings` times `max_work`, a bound known before the first level.

## Continue an interrupted refinement {#durable-refinement}

`refine_box(..., directory=path)` saves a refinement in a run directory with each level's Run under `levels/<z>/run/`. `resume_box_refinement(path, backend=...)` reopens the refinement's recorded inner Run with its recorded `Plan` and run log. Each level also saves its table-stage data, which a resumed level reads instead of evaluating the tables again ([saved run mechanics](../development/archives.md#qhd-constrained-run-directories)).

The outer record, its checks, the continuation from the last completed level, the `progress` of the resume call and the interruption scope with `end_at_unfinishable` are those of the augmented-Lagrangian layer ([constrained problems](qhd_constrained.md#constrained-problems)). The level that follows the last completed one starts from the box, best level, no-improvement count, split count, spent limits and random stream of the uninterrupted refinement, and from a stop that the last completed level already decided.
