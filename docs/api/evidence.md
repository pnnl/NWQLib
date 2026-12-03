# Accuracy and verification

<a id="evidence-and-explicit-verification-api"></a>

Check a [Result](../glossary.md#result) against an accuracy tolerance, run a [Method](../glossary.md#method)'s verification checks, and keep both together in a `Certificate`. The [Check accuracy and verify a result](../verification.md) guide explains each check and what it costs.

```python
from nwqlib.evidence import Certificate
from nwqlib.evidence.verification import ProjectedVerificationOptions
```

The entries on this page import from these modules:

- `ProjectedVerificationOptions`, `verify_projected` and `ProjectedDiagnostics` from `nwqlib.evidence.verification`
- `EnergyShiftOptions` and `verify_energy_shift` from `nwqlib.evidence.energy_shift`
- `NumberSectorOptions` and `verify_number_sector` from `nwqlib.evidence.sector`
- `VerificationReceipt` and `KernelApplication` from `nwqlib.execution`
- every other entry from `nwqlib.evidence`

`result.assess` and `result.verify` both read what a Result already holds: its error bounds, `result.facts`, and its saved data. Neither runs the Method again. Only an explicit `verify` call computes new check values.

## Check a result against a tolerance

[`result.assess`][nwqlib.core.analysis.Result.assess] combines the Result's error bounds and returns a [`ClaimAssessment`][nwqlib.evidence.ClaimAssessment] whose `status` answers whether the error is within the tolerance:

```python
from nwqlib import Eigenproblem, solve
from nwqlib.algorithms import Lanczos

problem = Eigenproblem(A=[[1.5, -1], [-1, 0.5]])
method = Lanczos(initial_state=[1, 0], krylov_dimension=2)
result = solve(problem, method=method, seed=7)

total = result.assess(absolute_tolerance=1e-6)
print(total.status)
print(total.remaining)
sampling = result.assess(absolute_tolerance=1e-6, component="sampling")
print(sampling.status, sampling.covered_subtotal.numerator)
```

```text
INCONCLUSIVE
('native_preparation', 'native_simulation', 'projected_solve', 'ground_identification', 'physical_model')
PASS 0
```

The total-error criterion is INCONCLUSIVE because five of the error sources that Lanczos lists have no bound. INCONCLUSIVE does not mean the error exceeds the tolerance.

In exact readout (`shots=None`), observations are obtained without shot sampling. With exact readout and without other random draws, the sampling error is zero by definition, so the sampling component passes. Numerical errors can remain in exact readout, and the sampling component does not cover them. A component criterion never covers total error.

A relative criterion needs a [`TargetReference`][nwqlib.evidence.TargetReference] that sets the scale, as in `result.assess(relative_tolerance=0.05, reference=reference)`.

Each entry of `result.facts` is a [`FramedFact`][nwqlib.evidence.FramedFact]. It pairs a fact with its parameter bindings and its [`ErrorFrame`][nwqlib.evidence.ErrorFrame], which specifies the quantity, metric, unit, scope, conditioning and domain.

A concrete fact has a value and [`Evidence`][nwqlib.evidence.Evidence] that explains its basis, such as a certified bound or an observation. A symbolic fact gives a symbol. An unknown or inapplicable fact gives a reason in place of a value.

The value of a `FramedFact` is witnessed when its evidence names the record of the computation that produced it. Only witnessed proofs and certified bounds without open assumptions can make an assessment pass.

## Run a verification check

`result.verify(checks=options)` runs the checks that one options record selects and returns `(receipt, facts)`. `receipt` is the [`VerificationReceipt`][nwqlib.execution.VerificationReceipt] of this computation, with its raw values and numerical calls. `facts` holds one [`FramedFact`][nwqlib.evidence.FramedFact] per check, and each of these facts cites `receipt`.

[`Result.verify`][nwqlib.core.analysis.Result.verify] accepts these options records:

| Options record | Methods | Returned `facts` |
| --- | --- | --- |
| [`ProjectedVerificationOptions`][nwqlib.evidence.verification.ProjectedVerificationOptions] | Lanczos, `FixedGCIM`, `ADAPT` | One per selected criterion |
| [`EnergyShiftOptions`][nwqlib.evidence.energy_shift.EnergyShiftOptions] | Lanczos, `FixedGCIM` | The energy-shift discrepancy |
| [`NumberSectorOptions`][nwqlib.evidence.sector.NumberSectorOptions] | QHD (quantum Hamiltonian descent) with the one-hot encoding | The observed number-sector leakage |
| [`AdaptVerificationOptions`][nwqlib.algorithms.gcim.adapt_verification.AdaptVerificationOptions] | `ADAPT` | One per scalar of the selected checks |
| [`LCHSVerification`][nwqlib.algorithms.lchs.verification.LCHSVerification] | LCHS (linear combination of Hamiltonian simulation) | The reference discrepancy, and for `ivp_closed_form` the consistency of its two references |
| [`LCHSRefinement`][nwqlib.algorithms.lchs.refinement.LCHSRefinement] | LCHS | Refined output-error components for `result.assess`. They answer no check |
| [`QLSVerification`][nwqlib.algorithms.qls.verification.QLSVerification] | QLS (quantum linear system solver) | The principal fact of each selected comparison. Its companion values stay in the verification record |
| [`QPEVerification`][nwqlib.algorithms.qpe.records.QPEVerification] | QPE (quantum phase estimation) | `component_error` and `overlap_deficit` |
| [`QHDVerification`][nwqlib.algorithms.qhd.records.QHDVerification] | QHD | `grid_minimum` and the infidelity of each selected fidelity comparison |

The projected, energy-shift and number-sector checks read values the Results already hold. The verification guide defines what each one computes and what it does not show: [projected quantities](../verification.md#projected-quantities), [two-result energy shift](../verification.md#two-result-energy-shift) and [measured number-sector leakage](../verification.md#measured-number-sector-leakage). The other checks can compute a reference solution, and the guide's [cost table](../verification.md#cost-of-each-check) states what each one costs.

## Keep an assessment and its checks together

A [`Certificate`][nwqlib.evidence.Certificate] holds one assessment and the checks attached to it with [`with_verification`][nwqlib.evidence.Certificate.with_verification]. Continuing the example of [Check a result against a tolerance](#check-a-result-against-a-tolerance):

```python
from nwqlib.evidence import Certificate
from nwqlib.evidence.verification import ProjectedVerificationOptions

options = ProjectedVerificationOptions(
    name="projected",
    comparisons=("gram_hermiticity", "gram_psd_deficit"),
    tolerance=1e-10,
)
receipt, facts = result.verify(checks=options)
certificate = Certificate(plan_id=result.plan_id, result_id=result.content_id,
                          assessment=total, checks=())
certificate = certificate.with_verification(result, options=options,
                                            evidence=facts)
for check in certificate.checks:
    print(check.status, check.fact.fact.quantity)
print(certificate.assessment.status)
```

```text
PASS projected.gram_hermiticity
PASS projected.gram_psd_deficit
INCONCLUSIVE
```

Both checks pass their own threshold, and the assessment stays INCONCLUSIVE, because a check concerns its own scalar only. The returned `facts` can be attached to a certificate only together with the options object that produced them. To use another tolerance, run `result.verify` again with the new options.

Exact comparisons use rational arithmetic and never round a value at its threshold ([engineering constants](../ENGINEERING_CONSTANTS.md#exact-evidence-integer-representation)).

## Verification options

::: nwqlib.evidence.verification.ProjectedVerificationOptions
    options:
      heading_level: 3
      members: false

::: nwqlib.evidence.verification.verify_projected
    options:
      heading_level: 3

::: nwqlib.evidence.verification.ProjectedDiagnostics
    options:
      heading_level: 3

::: nwqlib.evidence.energy_shift.EnergyShiftOptions
    options:
      heading_level: 3
      members:
        - for_result

::: nwqlib.evidence.energy_shift.verify_energy_shift
    options:
      heading_level: 3

::: nwqlib.evidence.sector.NumberSectorOptions
    options:
      heading_level: 3
      members: false

::: nwqlib.evidence.sector.verify_number_sector
    options:
      heading_level: 3

## Verification records

::: nwqlib.execution.VerificationReceipt
    options:
      heading_level: 3
      members: false

::: nwqlib.execution.KernelApplication
    options:
      heading_level: 3
      members: false

## Assessments and certificates

::: nwqlib.evidence.ClaimAssessment
    options:
      heading_level: 3
      members: false

::: nwqlib.evidence.TargetReference
    options:
      heading_level: 3

::: nwqlib.evidence.Certificate
    options:
      heading_level: 3

::: nwqlib.evidence.CheckAssessment
    options:
      heading_level: 3

## Error values

::: nwqlib.evidence.FramedFact
    options:
      heading_level: 3

::: nwqlib.evidence.ErrorFrame
    options:
      heading_level: 3
      members: false

::: nwqlib.evidence.Fact
    options:
      heading_level: 3

::: nwqlib.evidence.Evidence
    options:
      heading_level: 3

::: nwqlib.evidence.WorkProvenance
    options:
      heading_level: 3

## Error models and checks

A Method states its error sources in an `ErrorModel` and its checks as `CheckSpec` records. These entries serve readers who build or inspect them directly.

::: nwqlib.evidence.ErrorModel
    options:
      heading_level: 3

::: nwqlib.evidence.ErrorTerm
    options:
      heading_level: 3

::: nwqlib.evidence.CheckSpec
    options:
      heading_level: 3

::: nwqlib.evidence.CheckDomain
    options:
      heading_level: 3

::: nwqlib.evidence.assemble_check
    options:
      heading_level: 3

## Variance and sample size

::: nwqlib.evidence.linear_variance
    options:
      heading_level: 3

::: nwqlib.evidence.EstimatorContribution
    options:
      heading_level: 3

::: nwqlib.evidence.CrossCovariance
    options:
      heading_level: 3

::: nwqlib.evidence.IndependenceLaw
    options:
      heading_level: 3

::: nwqlib.evidence.VarianceAssessment
    options:
      heading_level: 3

## Scalar-bound inversion

The section [Independent scalar-bound inversion](../error_evidence.md#independent-scalar-bound-inversion) works through an example of `resolve_scalar_bound`.

::: nwqlib.evidence.resolve_scalar_bound
    options:
      heading_level: 3

::: nwqlib.evidence.ScalarBoundResult
    options:
      heading_level: 3

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Kirby, W., Motta, M., & Mezzacapo, A. (2023). Exact and efficient Lanczos method on a quantum computer. Quantum, 7, 1018. [arXiv:2208.00567v4](https://arxiv.org/abs/2208.00567v4) [doi:10.22331/q-2023-05-23-1018](https://doi.org/10.22331/q-2023-05-23-1018)
