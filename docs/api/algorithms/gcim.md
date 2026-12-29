# GCiM and ADAPT

<a id="gcim-and-adapt-api"></a>Use `Eigenproblem(A=...)` with `FixedGCIM(basis=...)` or `ADAPT(initial_state=..., pool=...)` to estimate the smallest eigenvalue of A by solving the projected problem $Hf=ESf$ in a basis of trial states. `FixedGCIM` uses a basis that you supply, and `ADAPT` grows one from a generator pool. Both results report projected Ritz values, which do not certify the full-space ground energy.

```python
from nwqlib import Eigenproblem, solve
from nwqlib.algorithms import ADAPT, FixedGCIM
from nwqlib.algorithms.gcim import build_gcim_chemistry_problem
```

Every object on this page imports from `nwqlib.algorithms.gcim`, except `PairEstimate`, `GroupMoment`, `SampledPairVariance`, `OverlapNoiseEstimate`, `ResolvedAcquisition`, `PairPreparation` and `ShotAllocation`, which import from `nwqlib.algorithms.gcim.fixed_basis`. `FixedGCIM` and `ADAPT` also import from `nwqlib.algorithms`.

`FixedGCIM` solves the discretized Hill-Wheeler problem of [Zheng et al. (2023)](https://arxiv.org/abs/2212.09205v1), Eq. (13). `ADAPT` follows [Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3).

The guide to [GCiM](../../algorithms/gcim.md), the generator-coordinate-inspired method, explains the matrix elements, their error bounds and the adaptive screening rule. Its [source and code map](../../algorithms/gcim_guide.md#source-and-code-map) gives the paper location of each step.

## Solve in a fixed basis

::: nwqlib.algorithms.gcim.fixed_basis.FixedGCIM
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.gcim.fixed_basis.PencilAcquisition
    options:
      heading_level: 3
      members: false
      show_bases: false

::: nwqlib.algorithms.gcim.fixed_basis.ResolvedAcquisition
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.gcim.fixed_basis.PairPreparation
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.gcim.fixed_basis.PencilSampling
    options:
      heading_level: 3
      members: false
      show_bases: false

::: nwqlib.algorithms.gcim.fixed_basis.FixedGCIMResult
    options:
      heading_level: 3
      members:
        - analyze
        - projected_diagnostics
        - overlap_noise

::: nwqlib.algorithms.gcim.fixed_basis.ProjectedPencil
    options:
      heading_level: 3
      members:
        - coefficients

::: nwqlib.algorithms.gcim.fixed_basis.ShotAllocation
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.gcim.fixed_basis.ScalarEstimate
    options:
      heading_level: 3

::: nwqlib.algorithms.gcim.fixed_basis.PairEstimate
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.gcim.fixed_basis.GroupMoment
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.gcim.fixed_basis.SampledPairVariance
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.gcim.fixed_basis.OverlapNoiseEstimate
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.gcim.fixed_basis.FixedGCIMBasis
    options:
      heading_level: 3
      members:
        - reference

## Grow the basis adaptively

::: nwqlib.algorithms.gcim.adapt.ADAPT
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.gcim.adapt.BoundedRitzGrowth
    options:
      heading_level: 3
      members: false
      show_bases: false

::: nwqlib.algorithms.gcim.adapt_records.ADAPTResult
    options:
      heading_level: 3
      members:
        - projected_diagnostics
        - overlap_noise

::: nwqlib.algorithms.gcim.adapt_records.AdaptRound
    options:
      heading_level: 3

::: nwqlib.algorithms.gcim.adapt_records.BoundedCandidate
    options:
      heading_level: 3

::: nwqlib.algorithms.gcim.adapt_verification.AdaptVerificationOptions
    options:
      heading_level: 3
      members: false

## Build a molecular problem

::: nwqlib.algorithms.gcim.chemistry.build_gcim_chemistry_problem
    options:
      heading_level: 3

::: nwqlib.algorithms.gcim.chemistry.GCIMChemistryProblemData
    options:
      heading_level: 3
      show_signature: false
      members:
        - eigenproblem
        - reference_state
        - adapt_method
        - active_space_problem
        - qsci_method
        - to_dict

::: nwqlib.algorithms.gcim.chemistry.closed_shell_reference_occupations
    options:
      heading_level: 3

::: nwqlib.algorithms.gcim.chemistry.qubit_operator_to_sparse_pauli
    options:
      heading_level: 3

## Compare with chemistry references and spin sectors

::: nwqlib.algorithms.gcim.chemistry.chemistry_reference_diagnostic
    options:
      heading_level: 3

::: nwqlib.algorithms.gcim.chemistry.chemistry_reference_report_section
    options:
      heading_level: 3

::: nwqlib.algorithms.gcim.chemistry.correlation_fraction
    options:
      heading_level: 3

::: nwqlib.algorithms.gcim.sector.sector_expectations
    options:
      heading_level: 3

## See also

`solve` calls the `plan` hook and the other hooks of a [Method](../../glossary.md#method). [Extending NWQLib](../extending.md) describes them.

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Epperly, E. N., Lin, L., & Nakatsukasa, Y. (2022). A theory of quantum subspace diagonalization. SIAM Journal on Matrix Analysis and Applications, 43(3), 1263–1290. [arXiv:2110.07492v2](https://arxiv.org/abs/2110.07492v2)
- Grimsley, H. R., Economou, S. E., Barnes, E., & Mayhall, N. J. (2019). An adaptive variational algorithm for exact molecular simulations on a quantum computer. Nature Communications, 10(1), 3007. [arXiv:1812.11173v2](https://arxiv.org/abs/1812.11173v2) [doi:10.1038/s41467-019-10988-2](https://doi.org/10.1038/s41467-019-10988-2)
- Higham, N. J. (2002). Accuracy and Stability of Numerical Algorithms (2nd ed.). SIAM. [doi:10.1137/1.9780898718027](https://doi.org/10.1137/1.9780898718027)
- Huggins, W. J., Lee, J., Baek, U., O'Gorman, B., & Whaley, K. B. (2020). A Non-Orthogonal Variational Quantum Eigensolver. New Journal of Physics, 22(7), 073009. [arXiv:1909.09114v2](https://arxiv.org/abs/1909.09114v2) [doi:10.1088/1367-2630/ab867b](https://doi.org/10.1088/1367-2630/ab867b)
- Yoshioka, N., Amico, M., Kirby, W., Jurcevic, P., Dutt, A., Fuller, B., Garion, S., Haas, H., Hamamura, I., Ivrii, A., Majumdar, R., Minev, Z., Motta, M., Pokharel, B., Rivero, P., Sharma, K., Wood, C. J., Javadi-Abhari, A., & Mezzacapo, A. (2025). Diagonalization of large many-body Hamiltonians on a quantum processor. Nature Communications, 16(1), 5014. [arXiv:2407.14431v3](https://arxiv.org/abs/2407.14431v3) [doi:10.1038/s41467-025-59716-z](https://doi.org/10.1038/s41467-025-59716-z)
- Zheng, M., Peng, B., Li, A., Yang, X., & Kowalski, K. (2024). Unleashed from constrained optimization: quantum computing for quantum chemistry employing generator coordinate inspired method. npj Quantum Information, 10, 127. [arXiv:2312.07691v3](https://arxiv.org/abs/2312.07691v3) [doi:10.1038/s41534-024-00916-8](https://doi.org/10.1038/s41534-024-00916-8)
- Zheng, M., Peng, B., Wiebe, N., Li, A., Yang, X., & Kowalski, K. (2023). Quantum algorithms for generator coordinate methods. Physical Review Research, 5(2), 023200. [arXiv:2212.09205v1](https://arxiv.org/abs/2212.09205v1) [doi:10.1103/PhysRevResearch.5.023200](https://doi.org/10.1103/PhysRevResearch.5.023200)
