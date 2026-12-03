# Pauli expectation

<a id="pauli-expectation-api"></a>Use `Expectation(state=..., observable=...)` with `ExpectationMethod` to compute the expectation value of a Hermitian observable $O$ in a state $\psi$. By default the output is the normalized expectation $\langle\psi|O|\psi\rangle/\langle\psi|\psi\rangle$. With `output=QuadraticForm(observable=O)`, it is the quadratic form $\langle\psi|O|\psi\rangle$.

```python
from nwqlib import Expectation, NormalizedExpectation, QuadraticForm, solve
from nwqlib.algorithms import ExpectationMethod
from nwqlib.algorithms.expectation import ExpectationAnalysis
from nwqlib.algorithms.expectation import ExpectationStatistics
from nwqlib.evidence.binary import (
    BinaryInferenceOptions,
    BinaryReadoutMitigation,
)
```

`BinaryEstimate`, `BinaryCorrection`, `BinaryInterval` and `BinaryPopulation` are defined in `nwqlib.evidence.binary`, and `EstimateValue` is defined in `nwqlib.execution`.

The shot count for an absolute sampling tolerance follows [Hoeffding (1963)](https://doi.org/10.1080/01621459.1963.10500830), Theorem 2, with a union bound over the measured terms, and [Proposition 1](../../mathematics.md#r1) derives it. The fixed-time interval of `BinaryInferenceOptions(method="hoeffding")` follows Theorem 1, Eq. (2.3), p. 15, of the same paper.

The [Expectation guide](../../algorithms/expectation.md) states the assumptions of each inference and of the readout calibration model, and its [source and code map](../../algorithms/expectation.md#source-and-code-map) links each step to its source and implementing function.

## Configure the method

::: nwqlib.algorithms.expectation.ExpectationMethod
    options:
      heading_level: 3
      members: false

::: nwqlib.evidence.binary.BinaryInferenceOptions
    options:
      heading_level: 3
      show_bases: false

::: nwqlib.evidence.binary.BinaryReadoutMitigation
    options:
      heading_level: 3
      show_bases: false

## Read the result

::: nwqlib.algorithms.expectation.ExpectationAnalysis
    options:
      heading_level: 3
      members:
        - provider_output_estimates

::: nwqlib.execution.EstimateValue
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.expectation.ExpectationStatistics
    options:
      heading_level: 3

::: nwqlib.evidence.binary.BinaryEstimate
    options:
      heading_level: 3
      members: false

::: nwqlib.evidence.binary.BinaryPopulation
    options:
      heading_level: 3
      members: false

::: nwqlib.evidence.binary.BinaryCorrection
    options:
      heading_level: 3
      members: false

::: nwqlib.evidence.binary.BinaryInterval
    options:
      heading_level: 3
      members: false

## Choose shots from an accuracy request

`ExpectationMethod.sampling_shots` accepts an absolute sampling tolerance and returns the shots per qubit-wise commuting group, as [Choose shots for a target accuracy](../../algorithms/expectation.md#selecting-absolute-sampling-accuracy) states. The tolerance is given as `Accuracy(component="sampling", absolute_tolerance=...)`. When `solve` or `plan` receives an accuracy request in place of `shots`, it calls the [Method](../../glossary.md#method)'s `sampling_shots` before planning.

A Method without `sampling_shots` raises `ApplicabilityError` for an accuracy request. [Add a Method](../../algorithm_protocol.md) states how a new Method supplies it, and [Extending NWQLib](../extending.md) lists the other functions of a Method.

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Hoeffding, W. (1963). Probability Inequalities for Sums of Bounded Random Variables. Journal of the American Statistical Association, 58(301), 13–30. [doi:10.1080/01621459.1963.10500830](https://doi.org/10.1080/01621459.1963.10500830)
