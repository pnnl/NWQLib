# QHD with equality and inequality constraints {#constrained-problems}

Use [quantum Hamiltonian descent (QHD)](qhd.md) with an augmented Lagrangian when a box alone cannot describe the feasible set. Check the returned point against the original constraints and read its infeasibility alongside its objective. Read `termination` to see [which test stopped the iteration](#stopping-tests).

`solve_augmented_lagrangian` solves a `ConstrainedOptimization`, the box problem with equalities $h_i(x) = 0$ and inequalities $g_j(x) \le 0$, by an augmented-Lagrangian sequence of QHD box problems. Each round selects an inner objective, obtains a point from its QHD solve or box refinement, projects that point to the original variables and updates multipliers and a penalty. Automatic selection of the inequality form can plan additional inner problems, which are compared before the chosen one is solved. The returned `ConstrainedQHDResult` holds the portable `AugmentedLagrangianRecord` and the inner QHD Results.

The rounds read points of the finite grid of the box, except that the `mode_or_mean` rule can take an off-grid mean position. A point that meets the stopping tests on this grid need not solve the continuous problem. [Li et al. (2025a)](https://arxiv.org/abs/2508.02969v1) also combine an augmented Lagrangian with QHD, and simulate the QHD dynamics on classical hardware with the simulated bifurcation algorithm.

```python
import sympy as sp
from nwqlib.problems import ConstrainedOptimization
from nwqlib.algorithms.qhd import (
    AugmentedLagrangian,
    QHD,
    constrained_grid_minimum,
    solve_augmented_lagrangian,
)

x, y = sp.symbols("x y", real=True)
problem = ConstrainedOptimization(
    objective=(x - 1)**2 + (y - 1)**2,
    variables=(x, y),
    bounds=((0.0, 1.0), (0.0, 1.0)),
    inequalities=(x**2 + y**2 - 1,),
)
result = solve_augmented_lagrangian(
    problem,
    qhd=QHD(num_grid_points=4, num_steps=80, total_time=10.0),
    options=AugmentedLagrangian(stationarity=True),
    execution="classical",
    seed=7,
)
print(result.termination, result.candidate, result.objective)
print(result.best.evaluation.infeasibility)
print(result.multipliers())
print(constrained_grid_minimum(result).gap)
if result.last is not None:
    evaluation = result.last.evaluation
    print(evaluation.stationarity, evaluation.stationarity_unavailable)
```

```text
feasible_complementary (0.6000000000000001, 0.8) 0.1999999999999999
2.220446049250313e-16
((), (0.5600000000000009,))
0.0
0.49600000000000166 None
```

The first two rounds read the infeasible point (0.8, 0.8), where g = 0.28, and raise the multiplier to 0.56 and the penalty to 2. The third round reads (0.6, 0.8) on the circle, and the run stops with status `feasible_complementary` at objective 0.2. Its infeasibility, `max(||h||_inf, ||g_+||_inf)` on normalized residuals, is the rounding residual g = 2.2e-16 of that point, which the default feasibility tolerance 1e-9 accepts. The explicit reference finds the same point as the least evaluated objective among feasible points of the stated grid, with a signed difference of 0. A stopping status does not assess optimality.

Changing only the QHD settings above to `QHD(num_grid_points=4)` gives a different run with one step and total time 1. Its first round's most probable point (0.6, 0.6) is feasible with a zero multiplier, so the run stops there with the same status, 0.12 above the least evaluated objective among feasible points of the stated grid. The [optimization notebook](https://github.com/pnnl/NWQLib/blob/main/examples/qhd_optimization_intro.ipynb), Section 7, runs this problem and compares the point with the continuous solution.

The signed difference of the explicit reference is an evaluated-value diagnostic. A bound for the mathematical objective requires bounds for objective-evaluation error and an appropriate feasible comparison set.

`result.termination` names why the run ended.

| `termination` | The run ended because |
| --- | --- |
| `feasible_complementary` | the default feasibility-and-complementarity test, described under [Stopping tests](#stopping-tests), passed |
| `feasible` | `termination="feasibility"` was set and the point passed the feasibility test alone |
| `iteration_limit` | `max_iterations` rounds completed |
| `no_valid_point` | an inner result had no valid grid point |
| `budget_exhausted` | the remaining cumulative `limits` cannot cover another round |
| `inner_failed` | an inner planning, preparation or execution failed with an error in a later round, or f, h or g was not finite and real at a later round's selected grid point or a point checked by its [refinement](qhd_refinement.md#box-refinement) |

A later round's inner planning, preparation or execution can fail, for example, because a larger penalty makes planning exceed `max_work` or a Run rejects a remaining budget that passed the round check.

In the first round no round has completed, so the original error is raised, and a configuration that QHD rejects is reported at once.

The statuses `no_valid_point`, `budget_exhausted` and `inner_failed` update nothing, and the completed rounds stay in the result. `best` is the feasible round with the least objective, or the round with the least violation when none is feasible. The multipliers and the penalty belong to `last`, the last round that chose a point, and do not form a KKT pair with `best`.

## Inner objective and outer updates

Round k keeps the normalized PHR effective objective $L_k$ for the outer update. With $F=f/s_f$, $H_i=h_i/s_{h_i}$, $G_j=g_j/s_{g_j}$, entering multipliers $\bar\lambda$ and $\bar\mu$, and penalty $\rho$, it is

```math
L_k(x)=F(x)+\sum_i\bar\lambda_iH_i(x)+\frac\rho2\sum_iH_i(x)^2
+\sum_j\frac{[\bar\mu_j+\rho G_j(x)]_+^2-\bar\mu_j^2}{2\rho}.
```

The scales $s_f$, $s_{h_i}$ and $s_{g_j}$ are `objective_scale`, `equality_scales` and `inequality_scales` ([Scales of the objective and constraints](#scales-of-the-objective-and-constraints)).

The equality part is Eq. (6) of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1). The inequality part is the Powell–Hestenes–Rockafellar (PHR) term ([Rockafellar (1973)](https://doi.org/10.1007/BF01580138)). Under `inequality_form="phr"`, the PHR term is used directly and adds no slack register. A converted inequality instead adds one explicit normalized slack coordinate to the inner problem, with the cap, finite-grid error and projected outer update of [Proposition 54](../mathematics.md#r54).

The PHR constant $-\bar\mu_j^2/(2 \rho)$ contributes only a global phase, and $L_k$ equals $F$ at an exactly feasible point complementary to the entering inequality multipliers. Term by term, $L_k$ is Eq. (10.3) of [Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365), Sec. 10.1, p. 114. Their Eq. (4.3) completes the squares and exceeds $L_k$ by the sums of $\bar\lambda_i^2/(2 \rho)$ and $\bar\mu_j^2/(2 \rho)$, which change neither its minimizer nor its multiplier update.

After the round, the tentative multipliers are `lambda+ = lambda + rho h(x)` and `mu+ = max(0, mu + rho g(x))` ([Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365), Eqs. (4.7)–(4.8), and [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Eq. (8)). With `multiplier_bounds` the next round uses them clipped to the bounds ([Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365), Algorithm 4.1, Step 4). Without bounds it uses them unchanged, and the result states that no safeguard was used.

A problem with equalities needs explicit `equality_multipliers` when the equality interval of `multiplier_bounds` excludes zero. Algorithm 4.1 of [Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365) also starts the multipliers inside the bounds, so in that case the default `None`, which starts every equality multiplier at 0, is rejected.

The penalty follows [Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365), Algorithm 4.1, Step 3, Eq. (4.9):

- The penalty stays after the first round and whenever `max(||h||_inf, ||V||_inf)`, with `V_j = min(-g_j, mu_j/rho)`, falls to at most `reduction_ratio` times its previous value.
- Otherwise it grows by `penalty_growth` up to `max_penalty`.

[Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1) keep $\rho$ fixed or increase it by the update rules of [Nocedal and Wright (2006)](https://doi.org/10.1007/978-0-387-40065-5). The code of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1) doubles it after every round, which `penalty_update="every_iteration"` reproduces. With the same growth factor, the test of Eq. (4.9) of [Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365) never gives a round a larger penalty than growth after every round does.

## Scales of the objective and constraints

Every test acts on the normalized quantities $f/s_f$, $h_i/s_{h_i}$ and $g_j/s_{g_j}$ with the scales `objective_scale`, `equality_scales` and `inequality_scales`. Their default 1 assumes a dimensionless problem. Writing a constraint as $c g \le 0$ with scale $c s_g$, $c > 0$, leaves every normalized quantity, and so every decision of the run, unchanged in exact arithmetic. An unscaled factor of 1000 instead multiplies the quadratic penalty by $10^6$.

In binary64 the tables and residuals of the two runs agree only up to rounding, even when $c$ is a power of two, and rounding can change a decision. The layer builds $L_k$ symbolically and divides each term whose scale is not 1 by that scale as a binary64 number before QHD planning expands $L_k$. SymPy therefore rounds the term's coefficients to 53 bits and rounds their products, while a term of scale 1 keeps exact numbers such as `1/5`. The tables of $L_k$ can then differ in their last bits and change a point chosen among nearly tied values.

For another $c$ the normalized residuals also differ by the rounding of $c g$ and of the division by $c s_g$. In either case a test that compares a value exactly at its threshold can go either way.

The record keeps original-unit residuals next to the normalized ones. `result.multipliers()` converts multipliers to original units with `lambda_i = (s_f/s_{h_i}) lambda~_i` and `mu_j = (s_f/s_{g_j}) mu~_j`. It forms each product exactly and rounds it once, and raises an error for a value outside the normal binary64 range, which the summary then reports instead of a number. Every decision uses the normalized multipliers, so an initial multiplier whose original-unit value lies outside that range does not stop the run. `result.multipliers(tentative=False)` raises an error for it in the same way when round 0 is the last round.

## Point rules of each round

`inner_point` selects the point that each round takes from its QHD result. The inner objective of a round is $L_k$ under the PHR policy and $L(x, s)$ with an [inequality representation](#slack-variables-for-inequality-constraints). The rules are:

- `most_probable`, the default, is the most probable valid grid point, where QHD concentrated probability, read from exact probabilities or from observed counts alike with the tie rule of [Readout](qhd_guide.md#readout).
- `best_observed` is the QHD candidate. Within a level, `best_observed` chooses the least observed table value of the objective that level solved. A search-model level solves its normalized search objective, while a physical level solves the round's inner objective. The added-constant example of [box refinement](qhd_refinement.md#box-refinement) shows how these values can tie.
- `mode_or_mean` compares the most probable joint point with the full mean position conditional on a valid outcome, using the round's inner objective.

In an unrefined round, `mode_or_mean` computes the mean's value from the original f, h and g at its projected $x$ and, when present, its mean slack coordinates. The mean replaces the grid point only when its value is strictly smaller, so an exact tie keeps the grid point. An invalid mean evaluation keeps the grid point and records why. The unrefined layer compares a grid table value with a separately evaluated mean value, so roundoff can affect their order. Refinement compares the two recorded relative values of its inner objective. On a periodic axis the coordinate mean depends on the box's cut, as the position moments of [Readout](qhd_guide.md#readout) do.

The code of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1) instead takes the mean unless the grid point's value is strictly smaller and evaluates both points with one function.

A refined round compares the recorded relative values of its inner objective at the completed levels and chooses the least one, with the earlier level winning an exact tie. Under every point rule the refinement boxes depend on the distribution.

`most_probable` is the default because it keeps a point that the computed distribution defines. The point rule, the initial state and the refinement defaults are the same for `theory_flavor="schrodinger"` and `theory_flavor="split_step"`. The measured comparisons of `most_probable` with `best_observed` gave these results:

- With the default kinetic initial state and `theory_flavor="schrodinger"` ([measured evidence](qhd_guide.md#measured-evidence)), `most_probable` matched `best_observed` on exact refined constrained Rastrigin and on the standalone double-well and Ackley comparisons. On sampled refined constrained Rastrigin it tied twice and gave a better point once in three seeds.
- With `theory_flavor="split_step"` and 3,200 steps ([measured evidence](qhd_guide.md#measured-evidence)), `most_probable` again matched `best_observed` on exact refined constrained Rastrigin. In three sampled seeds each rule gave the better point once, and they tied once.
- With the uniform initial state ([measured evidence](qhd_guide.md#measured-evidence)), `best_observed` gave better points on refined constrained Rastrigin and on sampled standalone Ackley, so it remains an explicit option.

No point rule proves inner minimization. Feasibility and complementarity describe the selected point and its multipliers, not the accuracy of the evolution.

## Stopping tests

The default stopping test, `termination="feasibility_and_complementarity"`, ends the run with status `feasible_complementary` when both of these conditions hold:

- `max(||h||_inf, max_j |min(-g_j, mu+_j)|) <= epsilon_c`
- `max(||h||_inf, ||g_+||_inf) <= epsilon_f`

These conditions are the normalized Eqs. (10.7)–(10.8) of Algencan in [Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365). The projected stationarity of its Eq. (10.6) is not a stopping condition, so the status is not convergence in Algencan's sense and does not assess optimality.

Even with exact inner minimization the run can stop away from the feasible grid minimum. For example, on the grid {0, 1} with $f = (x - 1)^2/10$, $g = x - 1 \le 0$, $\mu = 1/2$ and $\rho = 1$, $L(0) = -1/40 < L(1) = 0$, so the run stops at $x = 0$ with mu+ = 0, while the feasible grid minimum $x = 1$ has an objective 0.1 lower ([Proposition 47](../mathematics.md#r47)).

For a feasible inequality, let $s_j=-g_j(x)/s_{g,j}\ge0$ be its normalized slack and $\mu_j^+\ge0$ its tentative normalized multiplier. This complementarity slack is computed from the original residual at the projected point and is independent of the inner slack coordinate that a converted round sampled. The complementarity test compares $\min(s_j,\mu_j^+)$ with $\epsilon_c$, the resolved `complementarity_tolerance`. A strictly positive slack alone does not force a small multiplier. The test forces $\mu_j^+\le\epsilon_c$ only when $s_j>\epsilon_c$. When the slack itself is within tolerance, a larger multiplier can still pass that component. Finite-grid multipliers are dual iterates of the grid problem, not the continuous KKT multipliers.

The penalty measure of Eq. (4.9) of [Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365) is not offered as a stop. With the default kinetic initial state and the most probable or best observed point ([measured evidence](qhd_guide.md#measured-evidence)), continuing past the default stop to a stop on that measure found the same best feasible points on five exact refined problems and six sampled runs. Where the two stops differed, continuing took more rounds and a larger final penalty, for example 11 rounds and $\rho$ 512 against 10 rounds and $\rho$ 256 on constrained Rastrigin. With the uniform initial state or `mode_or_mean`, some runs did find better points by continuing. Neither test proves stationarity or optimality.

`termination="feasibility"` stops on feasibility alone with status `feasible`, and `penalty_update="every_iteration"` grows the penalty after every round. These are the two rules of the code of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), which stops when the violation is strictly below the tolerance, while NWQLib stops when it is at most the tolerance.

Request the stationarity diagnostic with `options=AugmentedLagrangian(stationarity=True)`. Read it from `result.last.evaluation.stationarity` when `result.last` is present. If the value is unavailable, `result.last.evaluation.stationarity_unavailable` gives the reason. Stationarity is optional and does not enter the default feasibility-and-complementarity stopping rule.

## Checks of the supplied functions

Before the first round, the layer checks the expanded support tables of f, h and g on the preprocessed grid. This is a numerical finiteness check. Some subexpressions of a supplied function can be undefined at a real point, such as `1/u`, `u**(1/2)` or `log(u)`. When such a subexpression does not appear unconditionally in the expanded terms, the layer also scans the term's original additive summands on their own support grids and checks a rounding-aware bound on their additions.

An inconclusive range of the expanded tables triggers the same check. If the addition bound is inconclusive, a scan of the whole term follows, counted against the limits. Terms checked only through their expanded tables can still fail in their original arithmetic.

The original expressions are evaluated at the selected round point and any attempted mean. A failed mean falls back to the grid point and records the reason. Refinement also checks every point compared at each level. Finite rounded values do not prove the exact real domain, equality of the original and expanded numerical evaluations, or finiteness throughout the continuous box. A mathematically singular expression can have a finite rounded value. An inactive `Piecewise` branch may produce a warning or a nonfinite intermediate during array evaluation without invalidating a finite real selected table value. A nonfinite or nonreal selected array value is rejected, and an error in a required original-expression scan or point evaluation can still cause rejection.

## Best point and grid reference

The summary labels the selected result as “Best feasible point” or “Least-violation point, no feasible round”, as appropriate. Read the best point separately from the last round's evaluation and tentative multiplier update. Unknown resource counts are reported with their reason.

The explicit grid reference evaluates the original objective and required constraints on the grid of the original variables. It chooses the lexicographically first point attaining the least computed feasible objective. Feasibility uses the normalized residual test at the recorded tolerance. All reported reference values come from the same evaluated table. The result describes this finite numerical grid and supplies neither a continuous optimum nor a proven expression-evaluation error bound.

`constrained_grid_minimum(result)` checks its work and bytes against its limits, evaluates `f`, `h` and `g` on all $K^d$ grid points in C-order slabs sized from its `max_bytes`, and keeps no table of all points. Its signed difference subtracts this freshly evaluated minimum from the result's recorded best objective. That difference can be negative, including when the recorded point belongs to the evaluated feasible grid, because the two values can have different rounding errors. An off-grid or infeasible recorded point gives no grid-optimality conclusion.

If no grid point passes computed feasibility, `indices`, `point`, `objective` and `gap` are `None`. The gap is also `None` when the result has no best point. `constrained_grid_minimum` does not support a result that uses box refinement. The solver never calls it. See [the evaluated-gap derivation](../mathematics.md#evaluated-grid-comparisons) and [the stationarity equations](../mathematics.md#r47).

## Feasibility tolerance

A problem with equalities must set `feasibility_tolerance` explicitly. A grid-point rule can satisfy an equality tolerance only if its grid contains a point whose computed normalized equality residual passes that tolerance. Increasing the penalty or updating multipliers does not add grid points. Failure of this condition prevents feasibility at that resolution, but does not imply that selected points oscillate or that the penalty grows without bound. Safeguards, stopping tests, work limits or an inner error can end the run.

A finer grid or a changed box can make a passing point available. A larger feasibility tolerance can permit a nonzero residual, which changes the acceptance criterion. A mean point rule can return an off-grid point, so the fixed-grid obstruction does not apply to it in the same way.

With inequalities only, the default is 1e-9 on normalized residuals. It classifies the residual of a returned point and does not claim nine-digit accuracy of its position. A grid point strictly inside the feasible set has zero violation however far the boundary lies from the grid. A grid point on the boundary can have a rounding residual, such as g = 2.2e-16 at (0.6, 0.8) in the example of [Constrained problems](#constrained-problems), which a positive tolerance accepts.

For example, for $x^2 + y^2 - 1 \le 0$ on the interior grids of [-1, 1]², the smallest positive residuals, 1/289 at $K = 16$, 1/1089 at 32 and 9/4225 at 64, lie far above both 1e-9 and 1e-6. Both values therefore classify these grids alike. With the default point rule, the tested refined runs on the disk and on constrained Rastrigin ([measured evidence](qhd_guide.md#measured-evidence)) stopped at the same points and rounds with either value under `theory_flavor="schrodinger"` and `theory_flavor="split_step"`.

The choice between tolerance values such as 1e-9 and 1e-6 matters where a point can have a small positive violation well above rounding, as the off-grid mean of `mode_or_mean` can. One such refined disk run ([measured evidence](qhd_guide.md#measured-evidence)) stopped after 11 rounds with violation 2.9e-7 at tolerance 1e-6, and reached the limit of 15 rounds with violation 1.04e-9 at 1e-9. A user who accepts a larger violation therefore sets `feasibility_tolerance` explicitly.

## Penalty and planning limits

The penalties at which planning rejects a round, reported here, belong to the stated example and configuration. Under `max_work = 100_000_000` and with zero multipliers ([measured evidence](qhd_guide.md#measured-evidence)), classical planning of the example of [Constrained problems](#constrained-problems) (4 grid points, 80 steps, total time 10) passes up to $\rho = 2^{14}$ and rejects $\rho = 2^{15}$. With one step and total time 1 it passes up to $\rho = 2^{21}$.

With the settings of the QHD optimization notebook (6 grid points, 80 steps, total time 10) on its double well restricted to the disk $x^2 + y^2 \le 1/2$, classical planning passes up to $\rho = 512$ and rejects $\rho = 1024$, where the largest projector angle of quantum planning is 923 rad. A rejected round ends the run with `inner_failed`.

## Bounds absorbed into the box

`absorb_bounds=True` turns a one-variable linear inequality `a x_j + b <= 0` into the box bound `x_j <= -b/a` for a > 0 or `x_j >= -b/a` for a < 0. On the Dirichlet grids the absorbed boundary becomes a Dirichlet boundary that the interior grid never reaches, so only `boundary_points=True` can represent an optimum on it.

With `boundary="periodic"` the tightened box becomes one period. Its lower edge is the grid point `x_0` and its upper edge is excluded, so an optimum on an absorbed lower bound is representable and one on an absorbed upper bound is not. The wrap link joins `x_0` to `x_(K-1) = upper - h` across the absorbed bound.

The layer compares the exact cuts with the box before rounding anything. The possible outcomes are:

- An empty intersection is infeasible and raises an error.
- A single point fixes the variable, which the grid cannot represent, so it raises an error whose remedy is to substitute the value.
- A cut whose exact value is not a binary64 number, such as `x <= 1/3`, stays a constraint of the rounds and leaves the box unchanged, because a rounded bound would either admit infeasible points or remove feasible ones.

The summary and `report()` name each absorbed inequality with its bound, the box the rounds searched and whether the grid reaches an absorbed bound. They also list any initial multiplier given for an absorbed inequality, which the rounds do not use. They list the multiplier estimates by the problem position of their constraint, for example `inequalities {1: 0.0}` when inequality 0 was absorbed, while `result.multipliers()` returns them in the order of `record.preprocessing.inequalities`.

## Resource accounting and saving

Each round records its measurement work (circuit preparations and attempts, shots, data bytes) apart from its classical work (table evaluations, classical evolution, construction, synthesis and the layer's own evaluations). A total is unknown when any round's count is unknown. `table_evaluations` includes those of the inner problems that automatic selection compared and did not choose. An unrefined round counts its reused `Plan` once. A refined round adds to its level planning counts every inner problem that the selection compared and each search-model level's unscaled table stage. If an attempt fails after its tables passed the checks and its partial count is unknown, the total is unavailable with a reason.

The counts that a failed round or level records depend on how it failed:

- When its preparation failed with an error, in a run with a directory, the round or level records the counts that its Run recorded before the error, attempts of every status included, read from the run log of its closed Run folder. Its CX bound and rotation count are unknown.
- When its Run failed while being created, before it saved its run-log header, nothing was prepared or measured. The round or level records zero for every count, its CX bound and rotation count included, except its data bytes. These are the size on disk of the files in its Run folder apart from the run log (`run.sqlite`, its lock and its SQLite rollback journal), or unknown with the error when the folder cannot be read.
- When the run log itself cannot be read, the folder may hold a saved header and counted work. Every count that the round or level reads from its Run (circuit preparations and attempts, shots, data bytes, classical evolution, construction and synthesis) is therefore unknown, with the read error as the reason, and so are its CX bound and rotation count. Its table evaluations and the layer's own evaluations stay known.
- Without a run directory, the counts of a round or level whose preparation failed with an error are unknown.

`limits` caps the whole run, and each round's Run receives the remaining circuits, shots and data bytes. [Planning limits](qhd_limits.md#planning-constrained-and-refinement) gives the sums of limits over a whole run.

`result.save(path)` writes `constrained.json`, `problem.pickle` and each inner Result under `iterations/<k>/result/`. `load_augmented_lagrangian(path)` reads them back without planning, evaluating or measuring.

## Refinement inside each round

`solve_augmented_lagrangian(..., refinement=BoxRefinement(...))` runs [box refinement](qhd_refinement.md#box-refinement) on each round's inner problem. Its initial box is the preprocessed $x$ box followed by the round's slack boxes. It chooses the completed level with the least recorded relative inner-objective value, with earlier levels winning exact ties, and projects that level's selected point to $x$. Within a level, `best_observed` minimizes the observed table of the objective that level solved, including its search normalization when selected.

The original f, h and g are evaluated at the reported projected point, and the outer multiplier and penalty update is unchanged. Refinement thus runs inside each multiplier round, the order of the reproduction scripts of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1). Without `refinement` each round is one QHD solve. The best and last points are chosen among rounds by the rules of [Constrained problems](#constrained-problems), not among levels.

The refinement's `point_rule` applies to every level and must equal `inner_point`, and a run with two different rules is rejected before any work.

With exact evaluations and full observation of the first product grid, `best_observed` gives an inner-objective value no larger than that grid's inner minimum. Under the cap, mesh and arithmetic assumptions of [Proposition 54](../mathematics.md#r54), its projection has PHR value at most the first original grid's PHR minimum plus the initial slack-grid error bound. With table error at most $\epsilon_T$ in inner-objective units and relative-comparison error at most $\epsilon_R$, the additional budget is $2 \epsilon_T + 2 \epsilon_R$. The comparison term is unnecessary with one level. These numerical error bounds are assumptions that the library does not prove. Partial observation, another point rule, or a numerically flat level does not supply the full-grid assumption. See also [selection across refinement levels](../mathematics.md#selection-across-refinement-levels).

For the equality problem $f = (x - 11/16)^2 + (y - 7/16)^2$, $4 (x + y - 1/8) = 0$ on $[-1, 1]^2$ with scales 2 and 4, [Proposition 51](../mathematics.md#r51) bounds the distance of each round's point from the KKT point `(3/16, -1/16)` through the multiplier and penalty entering the round. The proposition assumes that the round's first level selects a minimum of the analytic quadratic $L_k$ over its grid and that the round selects its best level by $L_k$. The library's tests confirm that assumption by checking the analytic $L_k$ minima at the reported level points.

For example, in a classical run ($K = 7$, 20 steps over T = 6, the uniform initial state, the search model with gain 1, three levels and threshold 0.5, seed 11) the stopping round has the bound 0.0978, and its best level returns `(1/4, 0)` at distance 0.0884. The last level and the level with the least f of that round both return `(29/128, 5/128)` at distance 0.109, which also passes the stopping test and would have ended the run there. The bound and these distances are properties of that example. General refined rounds select by recorded relative values of their inner objective.

`limits` stays cumulative over all rounds and levels, and each level's Run receives what the earlier rounds and levels left. Level z of round k plans from the z-th child of the round's random stream, with spawn key `(k, z - 1)`.

A refinement that completed a level always gives the round its point and update. When it stops with `budget_exhausted`, `inner_failed` or `no_valid_point`, the run stops after this round, because the remaining budget that rejected a level also rejects the next round's first level, and an inner failure or a result without a valid point ends a run without refinement too. The run then ends with `feasible_complementary` or `feasible` when the round's point meets the stopping test, and with the refinement's reason otherwise, which the round's refinement record keeps in either case.

A refinement that completed no level leaves the round without a point or an update, and the run ends with the refinement's reason. Besides `no_valid_point` and `inner_failed`, this reason can be:

- `flat_objective` or `unresolved_objective`, when the inner objective's tables on the round's initial box show no variation or none the refinement can resolve
- `width_floor`, when an initial side is at the refinement's width floor

Each round checks its initial inner box, consisting of the original preprocessed $x$ box and that round's slack boxes. An error in the first level of round 0 is raised to the caller. Any later error of a level ends the run after keeping the completed rounds and levels, with `inner_failed`, or with the success status when its round kept a point that meets the stopping test. No round or level is retried. A stall split, when the refinement options ask for one, acts within each round's refinement with the options' budget. A round whose refinement stopped with `split_limit` goes on like one that stopped with `box_unchanged`.

A run with refinement executes at most `R n_lev` inner-level `Plan` objects, with R = `max_iterations` and `n_lev` = `max_levels`. Automatic selection of the inequality form can plan additional inner problems. A level that stops or fails counts among the `max_levels` attempts. [Planning limits](qhd_limits.md#planning-constrained-and-refinement) gives the sums of limits over such a run.

Each round's resources combine the refinement's level totals, the representation-selection table evaluations and the layer's checks of the original functions. `table_evaluations` includes each search-model level's unscaled table stage and solved `Plan`, and every inner problem that automatic selection compared. A total is unknown when a contributing count is unknown.

Each round's record nests its refinement record (`ALIteration.refinement`). The summary lines and `report()` give the number of levels and the stopping reason of every round, and `save` writes each level's Result under `iterations/<k>/levels/<z>/result/`. `constrained_grid_minimum` rejects a run with refinement, whose levels search nested grids that its enumeration of the preprocessed box's grid does not cover.

## Slack variables for inequality constraints

### Choosing the inequality form

`inequality_form` sets how the inner problem represents a kept inequality, that is, an inequality that `absorb_bounds=True` did not turn into a box bound:

| Option | Representation |
| --- | --- |
| `AugmentedLagrangian(inequality_form="phr")`, the default | keeps the Powell–Hestenes–Rockafellar (PHR) term for every kept inequality |
| `inequality_form="slack"` | requests explicit slack coordinates after the eligible quadratic and constant branch tests of [Slack range and grid](#slack-range-and-grid) |
| `inequality_form="auto"` | selects a representation by the execution rule of [Automatic selection of the inequality form](#automatic-selection-of-the-inequality-form) |

Each converted inequality appends one normalized slack coordinate to the inner problem, after the original variables and in constraint order.

An unsimplified PHR term involving r variables needs a support table with $K^r$ entries. If the normalized inequality is additively separable after grouping by variable, expanding its slack term produces supports of at most two variables. For a general inequality, products have supports contained in unions of the original supports, and a slack cross term can involve all r variables plus the slack. QHD checks the expanded supports against its limits before evaluating their tables. The cap construction and the slack-elimination identity are in [Proposition 54](../mathematics.md#r54).

For example, planning through `plan_augmented_lagrangian` ([measured evidence](qhd_guide.md#measured-evidence)) gave 131,148 CX per circuit for PHR and 666 for forced slack with eight original variables. With fourteen original variables, PHR was rejected before its table was formed, with at least 4,026,532,346 work units counted against `max_work=100_000_000`, while forced slack required 1,830 CX per circuit. Automatic selection chose slack in both cases. These are planning and resource-count results, not executed trajectories or runtime measurements.

Each case was a round-0 quantum `Plan` for $f = \sum_i (x_i - 1/2)^2$, $g = \sum_i x_i - 3 \le 0$ on $[0, 1]^n$, binary periodic $K=4$, one step, total time 0.001, seed 7, unit scales, zero entering multipliers and penalty 1, with the other QHD and layer defaults. The slack cap was 3 and its periodic box was `[0, 4]`. The check used Python 3.12.14, Qiskit 2.5.2 and Aer 0.17.2.

### Slack term and outer update

The slack changes the inner problem. The outer state remains that of the PHR algorithm. For $G_j = g_j/s_{g,j}$, entering multiplier $\bar\mu_j \ge 0$ and penalty $\rho > 0$, define the PHR term $P_j$. The continuous slack minimizer and its value satisfy

```math
P_j(t)=\frac{[\bar\mu_j+\rho t]_+^2-\bar\mu_j^2}{2\rho},
\qquad
s_j^*(x)=[-G_j(x)-\bar\mu_j/\rho]_+,
\qquad
\min_{s_j\ge0}\left\{\bar\mu_j(G_j(x)+s_j)+\frac\rho2(G_j(x)+s_j)^2\right\}=P_j(G_j(x)).
```

The identity also holds with an upper cap containing this minimizer. The round selects a joint inner point, projects it to $x$, and evaluates the original f, h and kept g there. Its tentative multipliers are `lambda+ = lambda_bar + rho H(x)` and `mu+ = max(0, mu_bar + rho G(x))`. The safeguard, penalty rule, stopping tests and stationarity diagnostic use those projected original residuals. The sampled slack and $G_j(x) + s_j$ do not replace them. The slack coordinate has the units of normalized $G_j$, so the corresponding original-unit expression is $g_j(x) + s_{g,j} s_j$.

[Proposition 54](../mathematics.md#r54) proves the partial-minimization identity and distinguishes it from the dynamics of a joint QHD evolution. A finite slack grid, its additional kinetic operator and the selected point can change the projected distribution and multiplier trajectory. They do not establish the inner-minimization assumptions of the convergence or objective-gap statements in [Result 46 and Proposition 47](../mathematics.md#r46).

### Slack range and grid

The preprocessing tables supply a lower bound $\ell_j$ and upper bound $M_j$ for each kept normalized inequality. If $G_j = c_0 + \sum_A T_A(x_A)$ is an exact support decomposition on the stated grid, the bounds are

```math
\ell_j=c_0+\sum_A\min T_A,
\qquad M_j=c_0+\sum_A\max T_A,
\qquad U_{0,j}=[-\ell_j]_+.
```

The cap $U_0$ contains every required continuous slack on that grid for every nonnegative entering multiplier and positive penalty. Grouping all terms of each variable before taking extrema gives the exact grid extrema for an additively separable inequality in exact arithmetic. Overlapping supports can make the bounds loose. The implementation sums extrema of the stored unnormalized tables and divides by the positive scale exactly as rational numbers, then rounds $\ell_j$ downward and $M_j$ upward.

These bounds apply to the tabulated representation. They do not include errors from table evaluation or symbolic normalization relative to the mathematical original function. `cap_scope="grid"` means the grid of the original preprocessed box. It proves nothing for the continuous box, an off-grid mean or a later refinement grid. The cap conditions and the arithmetic qualification are in [Proposition 54](../mathematics.md#r54).

Each slack uses the Method's common `num_grid_points`, `boundary` and `boundary_points`. There is no separate slack-grid setting. A Dirichlet slack box has upper end $U = U_0$. A periodic slack box uses the upward-rounded margin $U \ge K/(K-1) U_0$, so the ideal last node $U(1-1/K)$ reaches $U_0$. The margin improves endpoint coverage. The periodic kinetic operator still couples the first and last slack nodes, so the slack coordinate evolves on a periodic grid chosen for the search, with no hard wall at zero.

Before a conversion, eligible rounds test $\ell_j + \bar\mu_j/\rho \ge 0$ and use the direct quadratic term $\bar\mu_j G_j + (\rho/2) G_j^2$ when it holds. Otherwise, $M_j + \bar\mu_j/\rho \le 0$ permits the constant term $-\bar\mu_j^2/(2 \rho)$. The comparisons use exact rational arithmetic on the recorded binary64 values. These tests run only with `inequality_form="slack"` or eligible quantum `auto`, without refinement and with a grid-point rule. They are skipped in these cases:

- under `phr`
- under classical `auto`
- with a user-supplied `GaussianState` under `auto`
- with refinement
- with `mode_or_mean`

A zero cap creates no slack axis. It gives the quadratic branch when that branch is eligible and otherwise leaves the PHR form. A zero cap means the bounded representation is nonnegative on the stated grid, not that the inequality is inactive. The inequality stays in the outer residual and multiplier lists. With forced slack, a positive-cap conversion is rejected when its range, slack grid or recorded error bound cannot be represented within the implementation's numerical requirements. Automatic selection records the unavailable conversion and keeps the current form.

### Slack-grid error bound

For each converted inequality, `SlackAxis.error_bound` holds an upward-rounded evaluation of the slack-grid excess formula, using this round's entering multiplier and penalty. Its interpretation as a bound on the excess from finite-grid rather than continuous slack minimization requires the cap and mesh assumptions below. With `h = SlackAxis.spacing` and the recorded upper bound $M_j$, the formulas are

| Grid convention | Ideal spacing | Recorded per-axis formula |
| --- | --- | --- |
| `dirichlet_interior` | `h = U/(K+1)` | `h max(0, mu_bar_j + rho M_j) + rho h**2/2` |
| `dirichlet_endpoints` | `h = U/(K-1)` | `rho h**2/8` |
| `periodic`, with the cap margin | `h = U/K` | `rho h**2/8` |

The implementation forms each formula exactly from the stored binary64 spacing, multiplier, penalty and range bound and rounds its result upward. `InnerRepresentation.error_bound` sums the recorded per-axis bounds and rounds upward again. It is zero when no slack axis was added. No accuracy tolerance is applied to this number. A per-axis bound outside the finite binary64 range makes that conversion unavailable, and an unrepresentable aggregate bound raises an error under either `slack` or `auto`.

For a valid cap, sufficient mesh assumptions are either of the following:

- the smallest interior node is at most h, and every required continuous slack is within h of a node
- for the endpoint and periodic formulas, zero is present and every required slack is within h/2 of a node

The ideal grids with the exact spacing relations in the table satisfy those conditions, with the margin on the periodic grid.

The implementation uses rounded spacings and coordinates and supplies no separate budget for their effect on endpoint coverage or distances. Rounding the final formula upward therefore does not by itself bound the excess on the actual binary64 grid. Table-evaluation and normalization errors are also outside this number. The number proves no bound on the quality of a QHD-selected point, a probability-distribution error or the continuous constrained optimum. The initial-grid formula also does not automatically apply after refinement changes the original or slack grid. [Proposition 54](../mathematics.md#r54) states the exact excess and the additional assumptions needed for an inner-minimizer or objective-gap statement.

### Point rules and recorded values with slack

All inner point rules act in the augmented coordinates:

- `most_probable` selects a joint grid mode. Its projection need not be the mode of the marginal distribution on $x$.
- `best_observed` selects the least observed table value of the objective that the level solved. A physical level solves $L(x, s)$, while a search-model level solves its positive normalization.
- `mode_or_mean` compares the joint mode and the full conditional mean `(E[x], E[s])` using the inner objective, with an exact tie going to the grid point. An unavailable mean falls back to the grid point and records `mean_unavailable`.

These fields record the selected point and its values:

- The outer `ALEvaluation.point` and `indices` contain only the original coordinates and indices.
- `slack_point` and `slack_indices` record the selected slack coordinates and indices when present.
- `effective_value` is the PHR value $L_k$ evaluated from the original f, h and kept g at the projected point, for any round with an `InnerRepresentation`, including one with no added slack. Its `effective_value_source` is then `evaluated`.
- `inner_value` and `inner_value_source` record the selected inner value and its `table` or `evaluated` source separately.

Under the `phr` policy there is no representation record, those inner fields are `None`, and `effective_value` is the inner value, read from the tables or evaluated as `effective_value_source` states.

The recorded probability, tie deficit and tie window belong to the selected joint inner grid point. They are not marginal probabilities or tie diagnostics after summing over the slack coordinates. A selected mean has no grid indices or point probability. In exact arithmetic, the slack objective is at least the PHR objective at its projection for nonnegative slacks, under the stated branch assumptions. The two recorded values can have different evaluation and coordinate-transformation errors, so that mathematical inequality proves no comparison of the recorded numbers. See [Proposition 54](../mathematics.md#r54).

### Automatic selection of the inequality form

Automatic conversion is enabled only for `execution="quantum"`, including `Plan` objects that will run on Aer and quantum planning without execution. It makes one deterministic pass through kept inequalities in original order. Each trial adds one slack to the representation accepted so far. The pass decides each trial as follows:

- When neither `Plan` is rejected, the pass accepts the trial only if planned classical work and CX per circuit are both no larger and at least one is strictly smaller. Equal costs or a tradeoff between the two costs keep the current form.
- An accepted trial with a known CX count can replace a current representation whose planning was rejected.
- A trial without a recorded CX count is not accepted.

An oversized PHR table can therefore be rejected from its support sizes before that table is formed, while a slack `Plan` within the limits is selected.

The classical work compared is the work that QHD's limit check of the symbolic expansion and tables returns, plus that of circuit construction. It includes the nominal expansion-term, initial-state, step-row, table and compilation work of the trial representation. It is a planning metric, not a runtime measurement or the sum of all trials. The layer's preprocessing, common to all trials, has its own limit check.

`FormTrial` records the original inequality position, `current_work`, `current_cx`, `trial_work`, `trial_cx`, `accepted` and a reason. Unavailable counts are `None`. After an acceptance the next trial compares against the new representation, so the pass does not claim to find the cheapest subset of conversions.

Under `execution="classical"`, automatic selection keeps every inequality in PHR form for both `theory_flavor="schrodinger"` and `theory_flavor="split_step"`. Their restricted state has $K^d$ amplitudes and becomes $K^{d+m_s}$ with $m_s$ added slack axes. This is a policy against increasing the state dimension, not a theorem that slack always increases every planning cost. Forced slack remains available on either route.

Quantum planning uses the circuit-cost rule of automatic conversion even when the eventual backend is a statevector simulator, so a lower CX count alone does not promise a faster Aer run. The resolved representation is fixed for the round and all its refinement levels, then reconsidered at the next round. The change of inner model is subject to the scope in [Proposition 54](../mathematics.md#r54).

With $m_s$ slack variables, box refinement operates on all $d + m_s$ inner coordinates. The inner variable order, objective and representation stay fixed for the round, while later levels can shrink both original and slack boxes. The round projects its selected level point only after the inner comparison. Every new round starts from the original preprocessed $x$ box and that round's slack boxes. An initial-grid cap need not cover a new $x$ grid, and a shrunken slack interval need not contain the conditional minimizer. The recorded slack-grid error therefore concerns the initial preprocessed grid under its stated mesh and arithmetic assumptions. [Proposition 54](../mathematics.md#r54) gives the conditional comparison with that grid.

`UniformState` and `KineticGroundState` define factors for every axis and extend to the augmented problem. A user-supplied `GaussianState` has no configured extension to slack axes. Automatic selection keeps PHR with that state. Forced slack is rejected during setup whenever any inequality remains after absorption, even if a later branch test could have avoided an axis. A `best_point_gaussian` constructed by refinement uses the augmented best point and remains subject to the requirements of the refinement and preparation options.

### Records, saving and planning of a constrained run

Read `round.representation.forms` together with `record.preprocessing.inequalities` to map forms to original constraint positions. The records also give the following:

- `representation.slacks` gives each converted position, variable name, the `cap` before any periodic margin, the box end `upper`, `spacing` and `error_bound`.
- The representation also records the inner variable order, grid convention and size, `cap_scope`, aggregate error, trial comparisons, selection reason and the content hash of the inner objective.
- `round.effective_objective` continues to identify $L_k$.
- With a representation, `round.inner_range_bound` describes the inner `Plan`'s table-range sum and `effective_range_bound` is `None`. With refinement, those round-level range fields are `None` and the levels hold their own range information.
- `ConstraintPreprocessing.bounds` and constraint lists remain in original coordinates.

`report()` gives `inequality_forms` by original constraint position, the aggregate slack-grid bound and the selection reason. The complete representation is in the report's record. The summary names each round's forms and shows the bound when slacks are present. Under the `phr` policy the representation and the report's `inequality_forms` are `None`.

Use `load_augmented_lagrangian` for a result archive and `resume_augmented_lagrangian` for a run directory. Saving a constrained result writes `constrained.json`, `problem.pickle` and the inner Results, and a constrained run saved in a run directory keeps its outer record in `controller.json`. [Method record formats](../development/archives.md#method-record-formats) names the format of each file. The loaders require their supported format. They do not convert older formats.

The loaders and resume read the SymPy objective, variables and constraints from `problem.pickle`, and each inner `Plan`'s objective from its saved Result or Run, the same way that `load_result` reads the objective of a QHD Result. They rebuild each expression node from its saved class and arguments, first with SymPy's automatic evaluation. When evaluation changes the node, they build it again with evaluation disabled and keep that second build when it reproduces the saved node.

For example, an objective built with `evaluate=False` as `x + (x + 11/16)/(x + 11/16)` reopens with its quotient, which is undefined at $x = -11/16$ and which evaluation would replace by 1. The checks of the reopened problem and `Plan` objects against their records compare the expressions as supplied.

The outer record of a run directory holds a round's representation from before its first inner Run. Resume uses that saved representation and checks the reconstructed augmented objective and the association of each saved `Plan` with its Result. It does not rerun automatic selection for a partially completed round. Each refined Result remains associated with its saved level `Plan`, including a search-model level's transformed objective.

`plan_augmented_lagrangian(problem, *, qhd, options, execution, shots, seed)` returns `(preprocessing, representation, plan)` for an unrefined round 0. The representation is `None` under `phr`. The call performs preprocessing, representation selection and QHD planning, with no Run, preparation, measurement, evolution or grid-reference solve. `nwqlib.estimate(plan)` and `circuit_resources(plan)` describe the selected inner `Plan`, including its slack axes. Resource-only planning with `init_prep="none"` is supported. The call has no `refinement` argument and does not predict a refined first level, later adaptive representations, an executed trajectory or exact future costs. The whole-run sums of limits belong to the solve record and are not fields of this three-item tuple.

`constrained_grid_minimum` enumerates only the original $K^d$ grid and applies the original feasibility test. It imposes no slack-grid equality. It is an explicit reference, is never called by planning or solving, and rejects a result with box refinement.

### Comparison of the three forms

In a comparison of the three forms ([measured evidence](qhd_guide.md#measured-evidence)), all three quantum `auto` runs matched PHR's best feasible objective and the independently enumerated original-grid minimum under the outer settings that the measured-evidence row states. The comparison ran quantum `auto` on three cases with these settings:

- $f = \sum_i (x_i - 1/2)^2$ with the affine inequality $g = \sum_i x_i - n/4 \le 0$ on $[0, 1]^n$ at $n = 3$ and $K = 4$
- `KineticGroundState`, joint-mode readout (`most_probable`), no refinement and exact noiseless Aer readout
- one grid per case: the one-hot Dirichlet interior grid, the one-hot Dirichlet endpoint grid and the binary periodic grid
- finite-difference kinetic, `QuadraticSchedule(gamma=0.3)`, midpoint coefficients, total time 6 and 64 steps

Separate round-0 planning cases reached fourteen original variables, where slack was accepted and PHR was rejected under that row's planning limits, without executing the large quantum trajectories. The binary periodic planning values with eight and fourteen variables agree with the planning check of [Choosing the inequality form](#choosing-the-inequality-form).

For the one-hot interior case, total circuit CX decreased from 301,986 under PHR to 121,533 under `auto`, while observed Aer elapsed time increased from 7.986 s to 21.122 s. These sequential, unrandomized runs used Python 3.12.14, Qiskit 2.5.2 and Aer 0.17.2 on macOS 26.7 arm64, and their elapsed times included the extraction of error evidence and the grid-reference call. They provide runtime observations, not a controlled speed benchmark.

The quantum process reached about 833.5 MiB of resident memory at its cumulative high-water mark, which is not an isolated peak for either policy or case. The measured-evidence row's 256 MiB simulator-state limit applied to Aer's quantum-state storage, and its `max_bytes` of the same size applied to each QHD check. Neither limits total process memory.

The public default is `phr`, with `auto` and `slack` as explicit choices, because the automatic rule has no solution-quality criterion.

For example, the best feasible normalized objective was `3/16` for forced slack and `1/8` for PHR, a loss of `1/16`, in the classical case with the same objective and the squared-coordinate inequality $g = \sum_i x_i^2 - 3/8 \le 0$ at $n = 3$ on the binary periodic grid with $K = 4$. The final forced-slack round selected $s = 1/8$ while the conditional minimizer was $s^* = 0$. As [Proposition 54](../mathematics.md#r54) explains, the slack-grid bound concerns minimization over slack and does not by itself bound the inner suboptimality of a selected joint mode. Classical `auto` stayed with PHR in that case, and the quantum round-0 cost rule also rejected the slack trial.

If you choose `auto` or `slack`, compare the best feasible objective with `constrained_grid_minimum` when the unrefined original grid can be enumerated within its limits. A comparison with PHR alone can miss a gap shared by both formulations.

For example, in the classical case of the affine inequality at $n = 3$ on the one-hot Dirichlet endpoint grid with $K = 8$, PHR and forced slack both returned a best feasible objective of 0.301020408163, about 0.0816 above the original-grid minimum `43/196`.

## Continue an interrupted constrained run {#durable-constrained-runs}

### Save a constrained run in a directory

`solve_augmented_lagrangian(..., directory=path)` saves a run in a directory, which must not exist yet, so that recoverable inner Runs can continue after an interruption. Each inner Run is a saved Run with its own run log ([Continue an interrupted run](../run_archives.md)).

The rounds are the same as without a directory, except that each saved Run also saves its run log and inputs, which count against `max_data_bytes`. A run whose data limit binds can therefore stop at an earlier round. `max_data_bytes` caps the data that the inner Runs record. The directory's own files do not count against it, and no cumulative disk limit applies to the directory.

The directory holds:

- the outer record `controller.json` with its lock file
- the problem in `problem.pickle`
- the noise model of a noisy Aer backend in `noise-model.json`
- the Run of each round under `iterations/<k>/run/`, or of each refinement level under `iterations/<k>/levels/<z>/run/`, beside that level's table data in `iterations/<k>/levels/<z>/tables.json`

[Saved run mechanics](../development/archives.md#saved-run-mechanics) describes the files in the directory and how they are written.

### Resume a constrained run

`resume_augmented_lagrangian(path, backend=...)` continues a run saved in a directory. Its `backend` is that of the original call, and `None` stands for `AerBackend()` under quantum execution, as it did there. Treat the directory as read-only, like a saved Run folder ([Saved folders are read-only](../saved_evidence.md#saved-folders-are-read-only)).

A backend with another configuration raises `ValueError` before anything is reopened, planned or saved, because the Runs that resume creates would otherwise run on another backend than the saved Runs, which the records could not show. A configuration carries no noise model, and a new `AerBackend.from_noise_model(...)` backend has another `noise_model_id`.

For a noisy Aer run in a new process, pass `AerBackend(noise_model_id=...)` with the `noise_model_id` of the original backend, which that error names. Resume then uses the noise model saved in the directory, with its errors and basis gates, for the Runs it creates, so every round runs on the Aer target of the original Runs. A resume given the original backend object, in the process that holds it, uses that backend's model for the Runs it creates.

Resume reopens the recorded inner Run with its recorded `Plan` and run log. For a round with an inequality representation, the outer record holds that representation from before the first inner Run. Resume reuses its forms, variable order, slack ranges and the content hash of the inner objective and validates the saved `Plan` association before continuing. Completed work stays in the outer record and is counted once.

A recoverable Run can continue, including a remote result that becomes available after interruption. An interrupted local measurement or classical evolution cannot be completed from the saved Run. An interrupted local preparation stops resume too, because resume makes no new preparation. To prepare it again:

1. Open the Run of that round or level under the directory with `load_run`.
2. Call `run.resume(rebuild_preparations=True)` ([rebuild an interrupted preparation](../run_archives.md#rebuild-an-interrupted-preparation)).
3. Resume again.

After successful recovery, the records equal those of an uninterrupted run with a directory and the same seed, apart from the fields that differ between any two executions:

- the Run and Result identifiers
- the counts of saved data bytes, which vary because the saved wall times and measured timings vary in text length
- the record identifiers that contain these fields

A preparation rebuilt through `load_run` stays counted, so on a quantum run `circuit_preparations` of that round and of the total is one higher than in an uninterrupted run. A run whose `max_data_bytes` is almost spent can therefore stop at another round, as two uninterrupted runs with a directory can.

Every Run that the resume call creates or continues reports to its `progress` callback. For a run that has ended, `resume_augmented_lagrangian` returns its result without planning, evaluating or measuring, and `result.save(path)` then writes the archive that `load_augmented_lagrangian` reads.

### Limits of recovery

The directory covers process interruption and does not synchronize files with `fsync` for power-loss recovery. The Run keeps the interrupted step counted against its limits and records an interrupted attempt as uncertain. See [Continue an interrupted run](../run_archives.md) for its recovery rules.

If the backend can still look up a request, resume the saved run to check it again. A missing reply leaves that request open even with `end_at_unfinishable=True`. This option applies when an interrupted local calculation cannot return its answer or a preparation needs to be rebuilt. After a completed round or level, the option ends the run with `termination="inner_failed"` and the completed results. Before any round or level finishes, the error propagates.

For a headerless Run folder, follow the error's instruction about removing that named inner folder before retrying. Resume does not remove it or recreate it automatically. When an existing run log cannot be read, keep the folder and retry when it is readable. Its resource counts can be unknown.

### Archives and run directories

A constrained-result archive and a run directory serve different purposes. Load a saved constrained-result archive with `load_augmented_lagrangian`. To continue a constrained run from its directory, use `resume_augmented_lagrangian`, then save its returned constrained result to an archive if needed.

Open a saved standalone refinement archive with `load_box_refinement`. Continue a refinement from its run directory with `resume_box_refinement`, then call `save` on its returned result to create a separate result archive. A headerless inner Run folder raises an error when it is reopened, including with `end_at_unfinishable=True`. Follow the recovery note for that specific folder.

Only one process at a time can continue a directory, and a second one raises an error at once.
