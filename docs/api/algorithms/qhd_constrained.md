# QHD constrained problems and box refinement

Solve a `ConstrainedOptimization` with the augmented-Lagrangian layer, which runs a sequence of quantum Hamiltonian descent (QHD) solves. Box refinement repeats QHD on shrinking boxes. Use box refinement alone on an unconstrained problem or inside each augmented-Lagrangian round.

Import every name on this page from `nwqlib.algorithms.qhd`, for example `from nwqlib.algorithms.qhd import solve_augmented_lagrangian, refine_box`.

The QHD guide explains the methods behind these entries:

- [Constrained problems](../../algorithms/qhd_constrained.md#constrained-problems): the effective objective, the multiplier and penalty updates and the stopping test. Their sources are [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Eqs. (6)–(8), [Rockafellar (1973)](https://doi.org/10.1007/BF01580138), and [Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365), Algorithm 4.1 and Eqs. (4.7)–(4.9) and (10.6)–(10.8).
- [Slack variables for inequality constraints](../../algorithms/qhd_constrained.md#slack-variables-for-inequality-constraints): `inequality_form`, the augmented inner problem, projected readout and the cap and error scope.
- [Box refinement](../../algorithms/qhd_refinement.md#box-refinement): how each level keeps its marginal intervals and forms the next box, what the search model solves and why its gain has no universal value, when the optional stall split applies and what it gives up, and the order of the stops.

The [QHD](qhd.md) page documents the `QHD` configuration that every round and level uses. `solve_augmented_lagrangian` and `refine_box` each have a complete example below.

| Task | Entry |
| --- | --- |
| Solve a constrained problem | [`solve_augmented_lagrangian`][nwqlib.algorithms.qhd.constrained.solve_augmented_lagrangian] with [`AugmentedLagrangian`][nwqlib.algorithms.qhd.constrained_records.AugmentedLagrangian] options |
| Inspect round 0 and its cost before running | [`plan_augmented_lagrangian`][nwqlib.algorithms.qhd.constrained.plan_augmented_lagrangian] |
| Continue an interrupted run, or reopen a saved one | [`resume_augmented_lagrangian`][nwqlib.algorithms.qhd.constrained.resume_augmented_lagrangian], [`load_augmented_lagrangian`][nwqlib.algorithms.qhd.constrained.load_augmented_lagrangian] |
| Read the best point, its feasibility and the multipliers | [`ConstrainedQHDResult`][nwqlib.algorithms.qhd.constrained.ConstrainedQHDResult], [`ALEvaluation`][nwqlib.algorithms.qhd.constrained_records.ALEvaluation] |
| Compare the best point with the evaluated grid minimum | [`constrained_grid_minimum`][nwqlib.algorithms.qhd.constrained.constrained_grid_minimum] |
| Refine the box of an unconstrained problem | [`refine_box`][nwqlib.algorithms.qhd.refinement.refine_box] with [`BoxRefinement`][nwqlib.algorithms.qhd.refinement_records.BoxRefinement] options |
| Continue or reopen a refinement | [`resume_box_refinement`][nwqlib.algorithms.qhd.refinement.resume_box_refinement], [`load_box_refinement`][nwqlib.algorithms.qhd.refinement.load_box_refinement] |
| Read the levels of a refinement | [`BoxRefinementResult`][nwqlib.algorithms.qhd.refinement_records.BoxRefinementResult], [`RefinementLevel`][nwqlib.algorithms.qhd.refinement_records.RefinementLevel] |
| Read lower bounds on the mass of each level's selected region from counts | `print(result)` or `result.report()` on either result type, with [simultaneous coverage](../../algorithms/qhd_refinement.md#box-refinement) over the configured run |

A level's selected region is the box formed by the marginal intervals that the level keeps, or the chosen side of a stall split.

## Solve a constrained problem

::: nwqlib.algorithms.qhd.constrained.solve_augmented_lagrangian
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.constrained_records.AugmentedLagrangian
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.constrained_records.MultiplierBounds
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.constrained.plan_augmented_lagrangian
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.constrained.resume_augmented_lagrangian
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.constrained.load_augmented_lagrangian
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.constrained.constrained_grid_minimum
    options:
      heading_level: 3

## Read a constrained run

For a run with counts and refinement, `print(result)` and `result.report()` include mass lower bounds for the distribution that the backend sampled at each level, conditioned on valid decoding. The default 95% confidence covers all rounds and levels together. Both result types accept `report(failure_probability=alpha)`, and an explicit `None` omits the statistical report. The `report` entries below give the parameter and the returned fields.

`ConstrainedQHDResult.record` is an `AugmentedLagrangianRecord`, which keeps one `ALIteration` per round, with the round's point and update in `ALEvaluation` and its counts in `ALResources`. Under `inequality_form="slack"` or `"auto"`, `InnerRepresentation`, `SlackAxis` and `FormTrial` record the representation chosen in each round. Feasibility, complementarity and the stopping status describe the chosen point and its multipliers. A stopping status does not assess optimality.

::: nwqlib.algorithms.qhd.constrained.ConstrainedQHDResult
    options:
      heading_level: 3
      show_signature: false

::: nwqlib.algorithms.qhd.constrained_records.AugmentedLagrangianRecord
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.constrained_records.ALIteration
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.constrained_records.ALEvaluation
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.constrained_records.ALResources
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.constrained_records.ConstraintPreprocessing
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.constrained_records.AbsorbedBound
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.constrained_records.InnerRepresentation
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.constrained_records.SlackAxis
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.constrained_records.FormTrial
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.constrained_records.ConstrainedGridMinimum
    options:
      heading_level: 3

## Refine the box

::: nwqlib.algorithms.qhd.refinement.refine_box
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.refinement_records.BoxRefinement
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.refinement.resume_box_refinement
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.refinement.load_box_refinement
    options:
      heading_level: 3

## Read a refinement

::: nwqlib.algorithms.qhd.refinement_records.BoxRefinementResult
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.refinement_records.RefinementLevel
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.refinement_records.RefinementResources
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.refinement_records.StallSplit
    options:
      heading_level: 3

## Limits

- Neither the augmented-Lagrangian layer nor box refinement is a global optimizer. Their points are points of finite grids, except an off-grid mean under `mode_or_mean`. No stopping status is a statement about the continuous problem.
- A stopping status does not assess optimality. `feasible_complementary` is not convergence in the sense of Algencan, the solver of [Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365), because projected stationarity is not a stopping condition.
- Finite-grid multipliers are dual iterates of the grid problem, not the continuous KKT multipliers. The reported multipliers belong to the last round, not to the best point.
- Neither the joint mass bound of a refinement level nor a small box certifies that the global minimizer lies in the box.
- `constrained_grid_minimum` covers the preprocessed box's grid only and rejects a run with box refinement. Its gap is a diagnostic from evaluated values, not a bound for the mathematical objective.
- The work and byte bounds in the record are sums of per-category limits. They are not runtime or peak-memory bounds.

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Birgin, E. G., & Martínez, J. M. (2014). Practical Augmented Lagrangian Methods for Constrained Optimization. SIAM, Fundamentals of Algorithms 10. ISBN 978-1-611973-35-8. [doi:10.1137/1.9781611973365](https://doi.org/10.1137/1.9781611973365)
- Rockafellar, R. T. (1973). A dual approach to solving nonlinear programming problems by unconstrained optimization. Mathematical Programming, 5, 354–373. [doi:10.1007/BF01580138](https://doi.org/10.1007/BF01580138)
- Wu, Z., Li, M., Zheng, M., Wang, M., Liu, J., Stein, S., Li, A., Chen, Y., & Liu, C. (2026). Benchmarking and Resource Analysis for Augmented-Lagrangian Quantum Hamiltonian Descent. [arXiv:2605.12066v1](https://arxiv.org/abs/2605.12066v1)
