# QPE

<a id="qpe-api"></a>Use `Eigenproblem(A=...)` with `QCELS(initial_state=...)` or with `SPE`, `RFE` or `RWPE`, which take `initial_state` too. A `SpectralEstimation` supplies its own operator and state. QCELS, SPE and RFE accept either a Hamiltonian or a unitary. RWPE requires a Hamiltonian because it uses evolution at noninteger relative times.

Each method estimates an eigenvalue or eigenphase from the Hadamard-test signals $z_p = \langle\psi|U^p|\psi\rangle$ of the prepared state $\psi$, with $U = \exp(-i\tau H)$ for a Hamiltonian $H$. Each estimate concerns the eigenvalues present in the prepared state and does not identify the ground state.

```python
from nwqlib import Eigenproblem, SpectralEstimation, solve
from nwqlib.algorithms import QCELS, RFE, RWPE, SPE
from nwqlib.algorithms.qpe import QPEAnalysis, QPEVerification
```

| Method and paper | Estimate | `result.interval` |
| --- | --- | --- |
| `QCELS` (quantum complex exponential least-squares), [Ding and Lin (2023)](https://arxiv.org/abs/2211.11973v2) | Single-mode complex least-squares fit | None |
| `SPE` (statistical phase estimation), [Wan et al. (2022)](https://arxiv.org/abs/2110.12071v2) | First finite-grid crossing of the Fourier-filtered CDF at the declared overlap threshold, used to estimate the lowest populated energy of a Hamiltonian or the lowest signed eigenangle of a unitary in the scan band | None |
| `RFE` (randomized Fourier estimation), [Kshirsagar et al. (2024)](https://arxiv.org/abs/2209.11322v3) | Largest sampled Fourier coefficient | None |
| `RWPE` (random-walk phase estimation), [Granade and Wiebe (2022)](https://arxiv.org/abs/2208.04526v1) | Mean of a Gaussian random walk, one bit per step | Nominal 95-percent Gaussian model interval |

The guide to [QPE](../../algorithms/qpe.md), quantum phase estimation, explains the meaning and units of the result, the choice of estimator and the cost of each.

## Estimators

::: nwqlib.algorithms.qpe.method.QCELS
    options:
      heading_level: 3
      show_bases: false
      members: false

::: nwqlib.algorithms.qpe.method.SPE
    options:
      heading_level: 3
      show_bases: false
      members: false

::: nwqlib.algorithms.qpe.method.RFE
    options:
      heading_level: 3
      show_bases: false
      members: false

::: nwqlib.algorithms.qpe.method.RWPE
    options:
      heading_level: 3
      show_bases: false
      members: false

## Settings shared by the four estimators

::: nwqlib.algorithms.qpe.method._QPEMethod
    options:
      heading_level: 3
      show_root_heading: false
      show_bases: false
      members: false

## Read the result

::: nwqlib.algorithms.qpe.records.QPEAnalysis
    options:
      heading_level: 3
      members:
        - value
        - eigenvalue
        - phase

::: nwqlib.algorithms.qpe.records.QPESample
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.qpe.records.QPEInterval
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.qpe.records.QCELSFit
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.qpe.records.RWPEGaussian
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.qpe.records.QPEExposure
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.qpe.records.QPEVerification
    options:
      heading_level: 3
      members: false

## See also

`solve` calls the [Method](../../glossary.md#method)'s `plan` and `analyze` functions and the others that [Extending NWQLib](../extending.md) describes.

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Ding, Z., & Lin, L. (2023). Even Shorter Quantum Circuit for Phase Estimation on Early Fault-Tolerant Quantum Computers with Applications to Ground-State Energy Estimation. PRX Quantum, 4(2), 020331. [arXiv:2211.11973v2](https://arxiv.org/abs/2211.11973v2) [doi:10.1103/PRXQuantum.4.020331](https://doi.org/10.1103/PRXQuantum.4.020331)
- Granade, C., & Wiebe, N. (2022). Using random walks for iterative phase estimation. [arXiv:2208.04526v1](https://arxiv.org/abs/2208.04526v1)
- Kshirsagar, R., Katabarwa, A., & Johnson, P. D. (2024). On proving the robustness of algorithms for early fault-tolerant quantum computers. Quantum, 8, 1531. [arXiv:2209.11322v3](https://arxiv.org/abs/2209.11322v3) [doi:10.22331/q-2024-11-20-1531](https://doi.org/10.22331/q-2024-11-20-1531)
- Wan, K., Berta, M., & Campbell, E. T. (2022). Randomized quantum algorithm for statistical phase estimation. Physical Review Letters, 129, 030503. [arXiv:2110.12071v2](https://arxiv.org/abs/2110.12071v2)
