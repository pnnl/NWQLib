# QLS {#qls-api}

Use `LinearSystem(A=..., b=...)` with `QLS`, the quantum linear system solver. Its `solver` chooses the inverse polynomial or an explicitly configured shortcut model. The [QLS guide](../../algorithms/qls_guide.md) explains physical outputs, normalization, spectral assumptions and shortcut restrictions.

```python
from nwqlib.algorithms.qls import QLS, QLSVerification
```

`QLSAnalysis` also imports from `nwqlib.algorithms.qls`. The result records `QLSSamples`, `QLSProjectedMoments` and `QLSGroupMoments` are defined in `nwqlib.algorithms.qls.primary_records`.

`solve(problem, method=QLS())` defaults to quantum execution of `qsvt_inverse` with `epsilon_inv=0.01`, the selected encoding's normalization `alpha` and an encoded inverse-gap parameter `kappa_be`, and the physical solution as output. The physical solution is the solution in the problem's own scale and units. This default runs no reference solve. The residual tolerance `epsilon_inv` sets the inverse polynomial and does not bound the total error of the output.

## Solve a linear system

::: nwqlib.algorithms.qls.method.QLS
    options:
      heading_level: 3
      members: false

## Read the result

::: nwqlib.algorithms.qls.primary_records.QLSAnalysis
    options:
      heading_level: 3
      members:
        - value
        - x
        - alpha
        - kappa

::: nwqlib.algorithms.qls.primary_records.QLSSamples
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.qls.primary_records.QLSProjectedMoments
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.qls.primary_records.QLSGroupMoments
    options:
      heading_level: 3
      members: false

## Phases of the QSVT sequence

A quantum [Plan](../../glossary.md#plan) holds the target of its phases in `plan.reconstruction.phase_recipe`. A [Run](../../glossary.md#run) computes the phases once, when it prepares its first circuit. `result.phase_record` names these phases, and `result.phase_error` gives their residual ([Phase synthesis in a Run](../../algorithms/qls_guide.md#phase-synthesis-in-a-run)).

::: nwqlib.algorithms.qls.primary_records.QLSPhaseRecipe
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.qls.primary_records.QLSPhaseRecord
    options:
      heading_level: 3
      members: false

## Check a result

::: nwqlib.algorithms.qls.verification.QLSVerification
    options:
      heading_level: 3
      members: false

## Limits

- `epsilon_inv` is the residual tolerance of the inverse polynomial, not a bound on the total error of x. The rounding in circuit execution and the total propagated physical error remain unknown.
- The shortcut solvers give a unit direction modulo global phase. Their classical norm models do not supply the physical magnitude of x.
- Pauli A, and a non-dense A with a supplied encoding, need a supplied `QLS(kappa=K)` with $K\ge\alpha/\sigma_{\min}(A)$. QLS records this caller-supplied bound as `kappa_be` because it computes no singular values for these inputs.
- Classical execution needs a dense A. QLS has no CSR or CSC variant.
- The solution vector is a simulator output, not a hardware measurement.

[Limitations and open work](../../ROADMAP.md#qls) lists the open items. The [QLS source map](../../algorithms/qls_guide.md#sources-and-code-map) gives the paper, equation and implementing function of each step. To add a method of your own, see [Extending NWQLib](../extending.md).

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Dalzell, A. M. (2024). A shortcut to an optimal quantum linear system solver. [arXiv:2406.12086v2](https://arxiv.org/abs/2406.12086v2)
- Ehlich, H., & Zeller, K. (1964). Schwankung von Polynomen zwischen Gitterpunkten. Mathematische Zeitschrift, 86, 41–44. [doi:10.1007/BF01111276](https://doi.org/10.1007/BF01111276)
- Gilyén, A., Su, Y., Low, G. H., & Wiebe, N. (2019). Quantum singular value transformation and beyond: exponential improvements for quantum matrix arithmetics. STOC 2019. [arXiv:1806.01838v1](https://arxiv.org/abs/1806.01838v1)
- Martyn, J. M., Rossi, Z. M., Tan, A. K., & Chuang, I. L. (2021). Grand unification of quantum algorithms. PRX Quantum, 2, 040203. [arXiv:2105.02859v5](https://arxiv.org/abs/2105.02859v5)
