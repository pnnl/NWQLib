# LCHS {#lchs-api}

Use `LinearDynamics(A=..., initial_state=..., time=..., source=...)` with `LCHS` to approximate the solution of $du/dt = -A u + b$ at the final time. Choose the physical solution, a state vector, a norm, an observable or samples through the [output quantities](../workflow.md#scientific-inputs-and-output-quantities). The physical solution is the solution in the problem's own scale and units.

The guide to [LCHS](../../algorithms/lchs.md), linear combination of Hamiltonian simulation, explains finite quadrature, the evolution backends, scale recovery and the error components. [LCHS derivations](../../algorithms/lchs_derivations.md) gives the mathematical relations behind the sampled, joint-generator, analytic and Apel–Berntson options.

```python
from nwqlib.algorithms.lchs import LCHS, LCHSRefinement, LCHSVerification
```

Every entry on this page imports from `nwqlib.algorithms.lchs`, including the nine [option records](#route-options), with these exceptions:

- the result records `LCHSSamples`, `LCHSProjectedMoments`, `LCHSGroupMoments`, `LCHSPairEstimate` and `LCHSFixedShotPrecision`, which are defined in `nwqlib.algorithms.lchs.primary_records`
- the coefficient-table records `LCHSQuadraturePlan` and `LCHSPairCompatibility`, which are defined in `nwqlib.algorithms.lchs.providers`

## Solve a linear ODE

::: nwqlib.algorithms.lchs.method.LCHS
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.lchs.provider_config.ProviderConfig
    options:
      heading_level: 3
      show_bases: false

::: nwqlib.algorithms.lchs.provider_config.ProviderParameter
    options:
      heading_level: 3

## Choose a variant and its options {#route-options}

Four fields of `LCHS` choose a variant. Each field takes one of two kinds of value:

- the variant's name, which stands for the variant's record with default options
- the record with the options you set, as in `LCHS(ham_evo=Trotter(steps=4))`

Import the records from `nwqlib.algorithms.lchs`:

```python
from nwqlib.algorithms.lchs import (PTSC, Coherent, DenseExact, MPSCircuit, QSPBlockEncoding, Richardson,
                                    SampledPairs, Trotter, TrotterErrorBudgeted)
```

| Field | Records |
| --- | --- |
| `ham_evo` | [`DenseExact`][nwqlib.algorithms.lchs.route_options.DenseExact], [`Trotter`][nwqlib.algorithms.lchs.route_options.Trotter], [`TrotterErrorBudgeted`][nwqlib.algorithms.lchs.route_options.TrotterErrorBudgeted], [`QSPBlockEncoding`][nwqlib.algorithms.lchs.route_options.QSPBlockEncoding] |
| `init_prep`, `lcu_prep` | [`MPSCircuit`][nwqlib.algorithms.lchs.route_options.MPSCircuit] |
| `estimator` | [`Coherent`][nwqlib.algorithms.lchs.route_options.Coherent], [`SampledPairs`][nwqlib.algorithms.lchs.route_options.SampledPairs] |
| `SampledPairs.product_formula` | [`Richardson`][nwqlib.algorithms.lchs.route_options.Richardson], [`PTSC`][nwqlib.algorithms.lchs.route_options.PTSC] |

`"auto"`, `"direct"`, `"analytic"`, `"plain"` and `"mpf"` have no options and are given by name only. The [LCHS guide](../../algorithms/lchs_evolution.md#route-options) lists the names each field accepts.

::: nwqlib.algorithms.lchs.route_options.DenseExact
    options:
      heading_level: 3
      members: false
      show_bases: false

::: nwqlib.algorithms.lchs.route_options.Trotter
    options:
      heading_level: 3
      members: false
      show_bases: false

::: nwqlib.algorithms.lchs.route_options.TrotterErrorBudgeted
    options:
      heading_level: 3
      members: false
      show_bases: false

::: nwqlib.algorithms.lchs.route_options.QSPBlockEncoding
    options:
      heading_level: 3
      members: false
      show_bases: false

::: nwqlib.algorithms.lchs.route_options.MPSCircuit
    options:
      heading_level: 3
      members: false
      show_bases: false

::: nwqlib.algorithms.lchs.route_options.Coherent
    options:
      heading_level: 3
      members: false
      show_bases: false

::: nwqlib.algorithms.lchs.route_options.SampledPairs
    options:
      heading_level: 3
      members: false
      show_bases: false

::: nwqlib.algorithms.lchs.route_options.Richardson
    options:
      heading_level: 3
      members: false
      show_bases: false

::: nwqlib.algorithms.lchs.route_options.PTSC
    options:
      heading_level: 3
      members: false
      show_bases: false

## Read the result

::: nwqlib.algorithms.lchs.primary_records.LCHSAnalysis
    options:
      heading_level: 3
      members:
        - solution
        - state_vector

::: nwqlib.algorithms.lchs.primary_records.LCHSSamples
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.lchs.primary_records.LCHSProjectedMoments
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.lchs.primary_records.LCHSGroupMoments
    options:
      heading_level: 3
      members: false

## Precision with fixed shots

With fixed `shots`, `plan.reconstruction.fixed_shot_precision` says what the chosen coherent [route](../../algorithms/lchs_evolution.md#native-methods-and-physical-coordinates) gives up in precision.

::: nwqlib.algorithms.lchs.primary_records.LCHSFixedShotPrecision
    options:
      heading_level: 3
      members: false

## Sampled branch pairs

With `estimator="sampled_pairs"`, `result.pair_estimate` holds the raw estimates of the physical quadratic form and norm squared with their covering radii. `sampled_pair_progress(run)` reads the rows that an unfinished [Run](../../glossary.md#run) has measured. [Sampled branch pairs](../../algorithms/lchs_derivations.md#sampled-branch-pairs) derives the scores, radii and bias bounds.

::: nwqlib.algorithms.lchs.primary_records.LCHSPairEstimate
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.lchs.analysis.sampled_pair_progress
    options:
      heading_level: 3

::: nwqlib.algorithms.lchs.primary_records.LCHSPairProgress
    options:
      heading_level: 3
      members: false

## Check a result

`LCHSVerification` compares the physical solution with an independent reference, and `LCHSRefinement` evaluates error components that planning leaves unknown. Each runs only when passed to `result.verify(checks=...)`.

::: nwqlib.algorithms.lchs.verification.LCHSVerification
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.lchs.refinement.LCHSRefinement
    options:
      heading_level: 3
      members: false

## Inspect the coefficient table

::: nwqlib.algorithms.lchs.providers.resolve_lchs_coefficient_plan
    options:
      heading_level: 3

::: nwqlib.algorithms.lchs.providers.LCHSCoefficientPlan
    options:
      heading_level: 3
      show_signature: false
      members:
        - prep_amplitudes
        - decompose_mps
        - record

::: nwqlib.algorithms.lchs.providers.LCHSQuadraturePlan
    options:
      heading_level: 3
      show_signature: false
      members: false

::: nwqlib.algorithms.lchs.providers.LCHSPairCompatibility
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.lchs.provider_config.ResolvedProviderConfig
    options:
      heading_level: 3
      show_signature: false
      show_bases: false

## Lower-level functions

::: nwqlib.algorithms.lchs.time_independent_terms.cartesian_decomposition
    options:
      heading_level: 3

::: nwqlib.algorithms.lchs.inhomogeneous_theory.duhamel_quadrature
    options:
      heading_level: 3

## Limits

- $A$ and the source are constant in time. General time-dependent $A$ or source is not implemented.
- The Hermitian part L of $A$ must be positive semidefinite, or the default `make_l_psd=True` shifts L and restores the growth factor.
- `approx_tol` is a requested tolerance. Check the selected pair's kernel-integral and k-quadrature error bounds for the guarantees available on that grid. The total physical-output error also depends on other stages, including floating-point, backend and model errors. The fixed-step `trotter_pruning` values and the phase values of the shared routes that `print(result)` shows are also components ([Pauli pruning](../../algorithms/lchs_limits.md#pauli-pruning), [phase targets](../../algorithms/lchs_evolution.md#shared-route-phase-target)).
- For a dense $A$, the default backend `"auto"` chooses `dense_exact`. This backend computes its branch matrices classically. With quantum execution, it accepts at most 4096 [address slots](../../algorithms/lchs_guide.md#solve-a-linear-ode) by default (`DenseExact.max_select_slots`), subject to separate work and byte checks.
- For an $A$ given as a Pauli sum, Cartesian parts, a band operator or a supplied block encoding, the default backend `"auto"` chooses `qsp_block_encoding`, which needs quantum execution and fits its phases at planning.
- `estimator="sampled_pairs"` estimates only `NormSquared`, `QuadraticForm` and `NormalizedExpectation`, with quantum execution and finite shots or a sampling `accuracy` request. Its covering radii hold for the complete planned set of rows.
- Reference checks need a dense $A$ and a physical solution vector.

[Limitations and open work](../../ROADMAP.md#lchs) lists the open items. The [LCHS source map](../../algorithms/lchs_guide.md#source-map) gives the paper, equation and implementing function of each step. To add a method of your own, see [Extending NWQLib](../extending.md).

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- An, D., Childs, A. M., & Lin, L. (2026). Quantum algorithm for linear non-unitary dynamics with near-optimal dependence on all parameters. Communications in Mathematical Physics, 407(1), 19. [arXiv:2312.03916v2](https://arxiv.org/abs/2312.03916v2)
- An, D., Liu, J.-P., & Lin, L. (2023). Linear combination of Hamiltonian simulation for nonunitary dynamics with optimal state preparation cost. Physical Review Letters, 131(15), 150603. [doi:10.1103/PhysRevLett.131.150603](https://doi.org/10.1103/PhysRevLett.131.150603) [arXiv:2303.01029v2](https://arxiv.org/abs/2303.01029v2)
- Anderson, E., Bai, Z., Bischof, C., Blackford, L. S., Demmel, J., Dongarra, J., Du Croz, J., Greenbaum, A., Hammarling, S., McKenney, A., & Sorensen, D. (1999). LAPACK Users' Guide (3rd ed.). Society for Industrial and Applied Mathematics. [doi:10.1137/1.9780898719604](https://doi.org/10.1137/1.9780898719604)
- Apel, H., & Berntson, B. K. (2026). Optimal kernel functions for linear combination of Hamiltonian simulation. [arXiv:2610.03669v1](https://arxiv.org/abs/2610.03669v1)
- Bark, C. B., Lee, S., Ahn, K. J., Cheon, S., Park, M. J., & Kim, Y. (2026). Constant-Depth Multi-Product Formula for Trotter Error Mitigation in Near-Term Digital Quantum Simulation. [arXiv:2607.12225v1](https://arxiv.org/abs/2607.12225v1)
- Chakraborty, S. (2024). Implementing any Linear Combination of Unitaries on Intermediate-term Quantum Computers. Quantum, 8, 1496. [arXiv:2302.13555v4](https://arxiv.org/abs/2302.13555v4) [doi:10.22331/q-2024-10-10-1496](https://doi.org/10.22331/q-2024-10-10-1496)
- Childs, A. M., Su, Y., Tran, M. C., Wiebe, N., & Zhu, S. (2021). Theory of Trotter error with commutator scaling. Physical Review X, 11, 011020. [doi:10.1103/PhysRevX.11.011020](https://doi.org/10.1103/PhysRevX.11.011020) [arXiv:1912.08854v3](https://arxiv.org/abs/1912.08854v3)
- Low, G. H., & Somma, R. D. (2025). Optimal quantum simulation of linear non-unitary dynamics. [arXiv:2508.19238v2](https://arxiv.org/abs/2508.19238v2)
- Pocrnic, M., Johnson, P. D., Katabarwa, A., & Wiebe, N. (2025). Constant-Factor Improvements in Quantum Algorithms for Linear Differential Equations. [arXiv:2506.20760v2](https://arxiv.org/abs/2506.20760v2)
- Watson, J. D., & Watkins, J. (2024). Exponentially Reduced Circuit Depths Using Trotter Error Mitigation. [arXiv:2408.14385v2](https://arxiv.org/abs/2408.14385v2)
- Zeng, P., Sun, J., Jiang, L., & Zhao, Q. (2025). Simple and high-precision Hamiltonian simulation by compensating Trotter error with linear combination of unitary operations. PRX Quantum, 6(1), 010359. [arXiv:2212.04566v2](https://arxiv.org/abs/2212.04566v2) [doi:10.1103/PRXQuantum.6.010359](https://doi.org/10.1103/PRXQuantum.6.010359)
