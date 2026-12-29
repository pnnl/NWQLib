# Lanczos

<a id="lanczos-api"></a>Use `Eigenproblem(A=...)` with `Lanczos` to estimate the smallest eigenvalue of A from Chebyshev moments $\langle\psi|T_k(K)|\psi\rangle$ of the shifted and rescaled operator $K$. Configure the initial state and the trial dimension `krylov_dimension` on `Lanczos`, and supply the operator through `Eigenproblem`. The result is a projected Ritz value, which does not establish the smallest full-space eigenvalue.

```python
from nwqlib import Eigenproblem, solve
from nwqlib.algorithms import Lanczos
from nwqlib.algorithms.lanczos import LanczosResult, SensitivityAllocation, SensitivitySampling
```

The construction follows [Kirby et al. (2023)](https://arxiv.org/abs/2208.00567v4), Sections 2.1–3.1. The shift and rescaling follow [Oumarou et al. (2026)](https://arxiv.org/abs/2603.15552v1). NWQLib adapts the sensitivity allocation of [Oumarou et al. (2026)](https://arxiv.org/abs/2603.15552v1). The thresholded pencil solve follows [Epperly et al. (2022)](https://arxiv.org/abs/2110.07492v2), Algorithm 1.1.

The [Lanczos guide](../../algorithms/lanczos_guide.md) explains the cutoff analysis and sensitivity sampling, and its [source and code map](../../algorithms/lanczos_guide.md#source-and-code-map) gives the equation, page and implementing function of each step.

## Configure the method

::: nwqlib.algorithms.lanczos.method.Lanczos
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.lanczos.method.SensitivitySampling
    options:
      heading_level: 3
      show_bases: false

## Read the result

::: nwqlib.algorithms.lanczos.records.LanczosResult
    options:
      heading_level: 3
      members:
        - projected_diagnostics

::: nwqlib.algorithms.lanczos.records.MomentStatistics
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.lanczos.records.SensitivityAllocation
    options:
      heading_level: 3
      members: false

## See also

`solve` calls the [Method](../../glossary.md#method)'s `plan` function and the others that [Extending NWQLib](../extending.md) describes.

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Epperly, E. N., Lin, L., & Nakatsukasa, Y. (2022). A theory of quantum subspace diagonalization. SIAM Journal on Matrix Analysis and Applications, 43(3), 1263–1290. [arXiv:2110.07492v2](https://arxiv.org/abs/2110.07492v2)
- Hoeffding, W. (1963). Probability Inequalities for Sums of Bounded Random Variables. Journal of the American Statistical Association, 58(301), 13–30. [doi:10.1080/01621459.1963.10500830](https://doi.org/10.1080/01621459.1963.10500830)
- Kirby, W., Motta, M., & Mezzacapo, A. (2023). Exact and efficient Lanczos method on a quantum computer. Quantum, 7, 1018. [arXiv:2208.00567v4](https://arxiv.org/abs/2208.00567v4) [doi:10.22331/q-2023-05-23-1018](https://doi.org/10.22331/q-2023-05-23-1018)
- Oumarou, O., Ollitrault, P. J., Polla, S., & Gogolin, C. (2026). Optimizing and Comparing Quantum Resources of Statistical Phase Estimation and Krylov Subspace Diagonalization. [arXiv:2603.15552v1](https://arxiv.org/abs/2603.15552v1)
