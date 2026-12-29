# QHD

<a id="qhd-api"></a>Use an `Optimization` with `QHD` (quantum Hamiltonian descent) to search for a minimizer of an objective over a box, and use the entries below to choose its schedule and initial state, read the observed points and estimate fault-tolerant resources.

Import every name on this page from `nwqlib.algorithms.qhd`, for example `from nwqlib.algorithms.qhd import QHD, circuit_resources`. `QHDBlock` is the exception and imports from `nwqlib.algorithms.qhd.records`.

The [QHD guide](../../algorithms/qhd_guide.md) explains the model, the readout and the measured evidence, and its [source map](../../algorithms/qhd_guide.md#source-map) gives the paper, version and equation behind each step. The `QHD` entry below has a complete example.

<a id="constrained-problems"></a><a id="box-refinement"></a>The augmented-Lagrangian layer for constrained problems and box refinement are on [QHD constrained problems and box refinement](qhd_constrained.md).

| Task | Entry |
| --- | --- |
| Configure and run QHD on an `Optimization` | [`QHD`][nwqlib.algorithms.qhd.method.QHD] with `solve` or `plan` |
| Choose the binary circuit's synthesis | [`BinarySynthesis`][nwqlib.algorithms.qhd.binary.BinarySynthesis] |
| Choose the schedule a(t), b(t) | [`QuadraticSchedule`][nwqlib.algorithms.qhd.schedules.QuadraticSchedule], [`CubicSchedule`][nwqlib.algorithms.qhd.schedules.CubicSchedule], [`ShiftedCubicSchedule`][nwqlib.algorithms.qhd.schedules.ShiftedCubicSchedule] |
| Choose the initial state | [`KineticGroundState`][nwqlib.algorithms.qhd.initial_state.KineticGroundState], [`UniformState`][nwqlib.algorithms.qhd.initial_state.UniformState], [`GaussianState`][nwqlib.algorithms.qhd.initial_state.GaussianState] |
| Read the best observed and most probable points | [`QHDAnalysis`][nwqlib.algorithms.qhd.records.QHDAnalysis] |
| Compare the result with a grid minimum or a reference evolution | [`QHDVerification`][nwqlib.algorithms.qhd.records.QHDVerification] with `result.verify(checks=...)` |
| List the blocks of one step of a one-hot circuit | [`step_blocks`][nwqlib.algorithms.qhd.onehot_schedule.step_blocks], [`QHDBlock`][nwqlib.algorithms.qhd.records.QHDBlock] |
| Count rotations and T gates and bound the product-formula error | [`circuit_resources`][nwqlib.algorithms.qhd.resources.circuit_resources], [`evolution_bound`][nwqlib.algorithms.qhd.evolution_bounds.evolution_bound], [`run_resources`][nwqlib.algorithms.qhd.resources.run_resources] |

## Configure QHD

::: nwqlib.algorithms.qhd.method.QHD
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.qhd.binary.BinarySynthesis
    options:
      heading_level: 3
      show_bases: false

## Schedules

The guide's [schedules](../../algorithms/qhd_model.md#schedules-and-coefficient-rule) section compares the three schedules. `QHD.coefficient_rule` selects whether a step uses the point values at its midpoint or the step averages of the interval integrals. [Mathematics](../../mathematics.md#qhd-schedule-arithmetic) derives the point values, step integrals and derivative bounds that planning and `evolution_bound` use, with their rounding.

::: nwqlib.algorithms.qhd.schedules.QuadraticSchedule
    options:
      heading_level: 3
      members: false
      show_bases: false

::: nwqlib.algorithms.qhd.schedules.CubicSchedule
    options:
      heading_level: 3
      members: false
      show_bases: false

::: nwqlib.algorithms.qhd.schedules.ShiftedCubicSchedule
    options:
      heading_level: 3
      members: false
      show_bases: false

## Initial states

Each initial state is a product of nonnegative per-variable amplitude vectors, and `QHD.init_prep` selects how quantum execution prepares it. The guide's [initial states](../../algorithms/qhd_model.md#initial-states-and-preparation) section compares them. [Mathematics](../../mathematics.md#qhd-initial-state-vectors) gives the construction error of each vector.

::: nwqlib.algorithms.qhd.initial_state.KineticGroundState
    options:
      heading_level: 3
      members: false
      show_bases: false

::: nwqlib.algorithms.qhd.initial_state.UniformState
    options:
      heading_level: 3
      members: false
      show_bases: false

::: nwqlib.algorithms.qhd.initial_state.GaussianState
    options:
      heading_level: 3
      members: false
      show_bases: false

## Read the result

::: nwqlib.algorithms.qhd.records.QHDAnalysis
    options:
      heading_level: 3
      members: [candidate, objective, valid_probability, position_mean, position_standard_deviation]

## Check a result

::: nwqlib.algorithms.qhd.records.QHDVerification
    options:
      heading_level: 3
      members: false

## Estimate fault-tolerant resources {#fault-tolerant-resources}

`circuit_resources(plan, synthesis_epsilon=E)` reads a quantum QHD [`Plan`](../../glossary.md#plan) and builds no circuit. The guide's [fault-tolerant resources](../../algorithms/qhd_resources.md#fault-tolerant-resources) section states what the rotation count includes, how the synthesis budget is split and which error sources are bounded.

::: nwqlib.algorithms.qhd.resources.circuit_resources
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.evolution_bounds.evolution_bound
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.resources.run_resources
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.resources.QHDCircuitResources
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.resources.QHDSynthesisProjection
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.resources.QHDErrorSource
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.evolution_bounds.QHDEvolutionBound
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.resources.QHDRunResources
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.resources.QHDRunEntry
    options:
      heading_level: 3

## Inspect one step of a one-hot circuit {#step-blocks}

`step_blocks(plan, k)` lists the blocks of step k in the order the circuit applies them. Each block shows the construction and CX count that the `Plan`'s CX and rotation counts add up over all steps.

::: nwqlib.algorithms.qhd.onehot_schedule.step_blocks
    options:
      heading_level: 3

::: nwqlib.algorithms.qhd.records.QHDBlock
    options:
      heading_level: 3

## Limits

- QHD is not a global optimizer. The candidate and the most probable point are points of a finite grid of the box, and the candidate has the least evaluated objective only among the observed points with positive weight.
- `max_work` and `max_bytes` limit the [work units](../../glossary.md#work-units) and bytes that planning counts. They do not bound the process memory or undocumented SymPy, SciPy or Qiskit costs.
- The error sources of `circuit_resources` compare the circuit with its finite model. None concerns grid discretization or the optimization gap. The record forms no total.
- The T estimate is the leading term of the typical count of [Ross and Selinger (2016)](https://arxiv.org/abs/1403.2975v3), without an error bar. A requested synthesis budget is not an achieved error.
- [Limitations and open work](../../ROADMAP.md#qhd-core-models) lists the open work on the QHD models.

## Entries on other pages

The augmented-Lagrangian layer and box refinement are documented on [QHD constrained problems and box refinement](qhd_constrained.md):

- <a id="nwqlib.algorithms.qhd.constrained.ConstrainedQHDResult"></a>[`ConstrainedQHDResult`][nwqlib.algorithms.qhd.constrained.ConstrainedQHDResult]
- <a id="nwqlib.algorithms.qhd.constrained.ConstrainedQHDResult.multipliers"></a>[`ConstrainedQHDResult.multipliers`][nwqlib.algorithms.qhd.constrained.ConstrainedQHDResult.multipliers]
- <a id="nwqlib.algorithms.qhd.constrained.ConstrainedQHDResult.report"></a>[`ConstrainedQHDResult.report`][nwqlib.algorithms.qhd.constrained.ConstrainedQHDResult.report]
- <a id="nwqlib.algorithms.qhd.constrained.ConstrainedQHDResult.save"></a>[`ConstrainedQHDResult.save`][nwqlib.algorithms.qhd.constrained.ConstrainedQHDResult.save]
- <a id="nwqlib.algorithms.qhd.constrained.constrained_grid_minimum"></a>[`constrained_grid_minimum`][nwqlib.algorithms.qhd.constrained.constrained_grid_minimum]
- <a id="nwqlib.algorithms.qhd.constrained.load_augmented_lagrangian"></a>[`load_augmented_lagrangian`][nwqlib.algorithms.qhd.constrained.load_augmented_lagrangian]
- <a id="nwqlib.algorithms.qhd.constrained.plan_augmented_lagrangian"></a>[`plan_augmented_lagrangian`][nwqlib.algorithms.qhd.constrained.plan_augmented_lagrangian]
- <a id="nwqlib.algorithms.qhd.constrained.resume_augmented_lagrangian"></a>[`resume_augmented_lagrangian`][nwqlib.algorithms.qhd.constrained.resume_augmented_lagrangian]
- <a id="nwqlib.algorithms.qhd.constrained.solve_augmented_lagrangian"></a>[`solve_augmented_lagrangian`][nwqlib.algorithms.qhd.constrained.solve_augmented_lagrangian]
- <a id="nwqlib.algorithms.qhd.constrained_records.ALEvaluation"></a>[`ALEvaluation`][nwqlib.algorithms.qhd.constrained_records.ALEvaluation]
- <a id="nwqlib.algorithms.qhd.constrained_records.ALIteration"></a>[`ALIteration`][nwqlib.algorithms.qhd.constrained_records.ALIteration]
- <a id="nwqlib.algorithms.qhd.constrained_records.ALResources"></a>[`ALResources`][nwqlib.algorithms.qhd.constrained_records.ALResources]
- <a id="nwqlib.algorithms.qhd.constrained_records.AbsorbedBound"></a>[`AbsorbedBound`][nwqlib.algorithms.qhd.constrained_records.AbsorbedBound]
- <a id="nwqlib.algorithms.qhd.constrained_records.AugmentedLagrangian"></a>[`AugmentedLagrangian`][nwqlib.algorithms.qhd.constrained_records.AugmentedLagrangian]
- <a id="nwqlib.algorithms.qhd.constrained_records.AugmentedLagrangianRecord"></a>[`AugmentedLagrangianRecord`][nwqlib.algorithms.qhd.constrained_records.AugmentedLagrangianRecord]
- <a id="nwqlib.algorithms.qhd.constrained_records.ConstrainedGridMinimum"></a>[`ConstrainedGridMinimum`][nwqlib.algorithms.qhd.constrained_records.ConstrainedGridMinimum]
- <a id="nwqlib.algorithms.qhd.constrained_records.ConstraintPreprocessing"></a>[`ConstraintPreprocessing`][nwqlib.algorithms.qhd.constrained_records.ConstraintPreprocessing]
- <a id="nwqlib.algorithms.qhd.constrained_records.FormTrial"></a>[`FormTrial`][nwqlib.algorithms.qhd.constrained_records.FormTrial]
- <a id="nwqlib.algorithms.qhd.constrained_records.InnerRepresentation"></a>[`InnerRepresentation`][nwqlib.algorithms.qhd.constrained_records.InnerRepresentation]
- <a id="nwqlib.algorithms.qhd.constrained_records.MultiplierBounds"></a>[`MultiplierBounds`][nwqlib.algorithms.qhd.constrained_records.MultiplierBounds]
- <a id="nwqlib.algorithms.qhd.constrained_records.SlackAxis"></a>[`SlackAxis`][nwqlib.algorithms.qhd.constrained_records.SlackAxis]
- <a id="nwqlib.algorithms.qhd.refinement.load_box_refinement"></a>[`load_box_refinement`][nwqlib.algorithms.qhd.refinement.load_box_refinement]
- <a id="nwqlib.algorithms.qhd.refinement.refine_box"></a>[`refine_box`][nwqlib.algorithms.qhd.refinement.refine_box]
- <a id="nwqlib.algorithms.qhd.refinement.resume_box_refinement"></a>[`resume_box_refinement`][nwqlib.algorithms.qhd.refinement.resume_box_refinement]
- <a id="nwqlib.algorithms.qhd.refinement_records.BoxRefinement"></a>[`BoxRefinement`][nwqlib.algorithms.qhd.refinement_records.BoxRefinement]
- <a id="nwqlib.algorithms.qhd.refinement_records.BoxRefinementResult"></a>[`BoxRefinementResult`][nwqlib.algorithms.qhd.refinement_records.BoxRefinementResult]
- <a id="nwqlib.algorithms.qhd.refinement_records.BoxRefinementResult.report"></a>[`BoxRefinementResult.report`][nwqlib.algorithms.qhd.refinement_records.BoxRefinementResult.report]
- <a id="nwqlib.algorithms.qhd.refinement_records.BoxRefinementResult.save"></a>[`BoxRefinementResult.save`][nwqlib.algorithms.qhd.refinement_records.BoxRefinementResult.save]
- <a id="nwqlib.algorithms.qhd.refinement_records.RefinementLevel"></a>[`RefinementLevel`][nwqlib.algorithms.qhd.refinement_records.RefinementLevel]
- <a id="nwqlib.algorithms.qhd.refinement_records.RefinementResources"></a>[`RefinementResources`][nwqlib.algorithms.qhd.refinement_records.RefinementResources]
- <a id="nwqlib.algorithms.qhd.refinement_records.StallSplit"></a>[`StallSplit`][nwqlib.algorithms.qhd.refinement_records.StallSplit]

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Childs, A. M., Su, Y., Tran, M. C., Wiebe, N., & Zhu, S. (2021). Theory of Trotter error with commutator scaling. Physical Review X, 11, 011020. [doi:10.1103/PhysRevX.11.011020](https://doi.org/10.1103/PhysRevX.11.011020) [arXiv:1912.08854v3](https://arxiv.org/abs/1912.08854v3)
- Kushnir, S., Leng, J., Peng, Y., Fan, L., & Wu, X. (2025). QHDOPT: A Software for Nonlinear Optimization with Quantum Hamiltonian Descent. INFORMS Journal on Computing, 37(1), 107–124. [arXiv:2409.03121v1](https://arxiv.org/abs/2409.03121v1) [doi:10.1287/ijoc.2024.0587](https://doi.org/10.1287/ijoc.2024.0587)
- Leng, J., Hickman, E., Li, J., & Wu, X. (2023). Quantum Hamiltonian Descent. [arXiv:2303.01471v1](https://arxiv.org/abs/2303.01471v1)
- Liu, C., Wang, M., Li, M., Zheng, M., Stein, S., & Chen, Y. (2026). Encoding Choices and Fault-Tolerant Resource Estimates for Digital Quantum Hamiltonian Descent. [arXiv:2607.16996v1](https://arxiv.org/abs/2607.16996v1)
- Ross, N. J., & Selinger, P. (2016). Optimal ancilla-free Clifford+T approximation of z-rotations. Quantum Information and Computation, 16(11–12), 901–953. [arXiv:1403.2975v3](https://arxiv.org/abs/1403.2975v3)
- Shende, V. V., Bullock, S. S., & Markov, I. L. (2006). Synthesis of quantum-logic circuits. IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems, 25, 1000–1010. [arXiv:quant-ph/0406176v5](https://arxiv.org/abs/quant-ph/0406176v5) [doi:10.1109/TCAD.2005.855930](https://doi.org/10.1109/TCAD.2005.855930)
- Strang, G. (1968). On the construction and comparison of difference schemes. SIAM Journal on Numerical Analysis, 5(3), 506–517. [doi:10.1137/0705041](https://doi.org/10.1137/0705041)
- Wu, Z., Li, M., Zheng, M., Wang, M., Liu, J., Stein, S., Li, A., Chen, Y., & Liu, C. (2026). Benchmarking and Resource Analysis for Augmented-Lagrangian Quantum Hamiltonian Descent. [arXiv:2605.12066v1](https://arxiv.org/abs/2605.12066v1)
