# Error evidence internals

<a id="error-evidence"></a>This page describes how [error evidence](glossary.md#error-evidence) is represented and checked inside NWQLib. [Check accuracy and verify a result](verification.md) describes `result.assess`, how it combines bounds, what `PASS`, `INCONCLUSIVE` and `NOT_APPLICABLE` mean, and the sampling error of each method.

An error frame, `ErrorFrame`, names the quantity, metric, units, scope, conditioning and mathematical domain that an error value refers to. The `ErrorModel` of each [Method](glossary.md#method) lists the error contributions that the Method has already propagated into the error frame of its output. `ErrorFrame.from_output(problem, output)` delegates to the output's definition, so the frame follows from the scientific question. `Accuracy` contains only a tolerance, a confidence and a component.

## Error frames and premises {#frames-premises-and-sufficient-criteria}

A `FramedFact` is a [fact](glossary.md#fact) that keeps its complete error frame and its parameter restrictions. A projected, zero-input or conditional quantity therefore cannot silently become an unconditional bound for the full operator. A bare `Fact` lacks this association. Unit and scope compatibility concern scientific meaning, independently of record ancestry.

A witnessed proof or bound needs a witnessing receipt with a matching subject and scope. [Record contracts](records/README.md#accuracy-and-facts) defines the witnessing receipt. A numerical estimate, an observation or a user assertion does not become a certified bound by passing record validation. Unresolved premises, the assumptions that a theorem or bound needs, stay attached when an assessed value is exported and reused.

`AssessmentContext` identifies the original [Problem](glossary.md#problem), the construction, the parameter point that ran, the [Plan](glossary.md#plan), the observations, the contributing [observation chunks](glossary.md#observation) (`ObservationChunk`) and the [Result](glossary.md#result). `result_context(result)` obtains these from the attached Plan and RunData. Conflicting point restrictions raise an error. Evidence restricted to a parameter point applies only in an admitted context (`admitted=True`), which names the Plan and the construction that ran. Without one, such evidence stays inconclusive.

[Check against a tolerance](verification.md#check-against-a-tolerance) describes how `ErrorModel.assess` combines the bounds of several error sources and what a `PASS` requires. The sampling rule of each method is in [Sampling error by method](verification.md#sampling-error-by-method).

<a id="relative-criteria"></a>
Assessment against a relative tolerance, with an explicit reference and an absolute fallback, is described in [Relative criteria](verification.md#relative-criteria).

## Exact scalar arithmetic

Certificates, outward bounds and exact checks compute with `fractions.Fraction`, converted from a finite `Rational`, `Float64`, float or int by `exact`, so a value is compared with its threshold exactly. A rounded binary64 subtraction could fall on the threshold and turn a `FAIL` into a `PASS`. The integers grow with the binary64 exponents of the inputs and with the number of inputs. A value saved in a record follows the record's representability rule ([engineering constants](ENGINEERING_CONSTANTS.md#exact-evidence-integer-representation)). Assessing scalar evidence requires no generic policy for items, metadata, phases or cumulative allocation.

## Covariance and binary inference

`linear_variance` groups identical data IDs before it applies the covariance identity. Thus `Var(2X)=4 Var(X)` for a random variable $X$. The variance of $X-X$ is zero, so this difference needs no supplied variance of $X$. Distinct variables need a supplied cross-covariance or an explicit `IndependenceLaw`. A missing covariance never means independence. The `IndependenceLaw` keeps its joint identity, frame, restrictions and premises.

Every supplied variance must be nonnegative, even when its coefficient cancels. A supplied covariance must obey `c² <= vx*vy` when both variances are known. This pairwise condition does not establish that an entire covariance matrix is positive semidefinite. A negative complete exact sum is rejected. An incomplete subtotal stays unknown. Separately rounded impossible moments are not repaired without a justified model of the code that produced them.

Binary inference uses the sufficient counts that were measured and the identifiers of their sources. It follows these rules:

- Reusing the same immutable source does not increase the sample size.
- The library keeps the meanings of empirical variance, fixed-time coverage, time-uniform coverage and Bayesian credibility distinct.
- A stopped data collection cannot reuse a fixed-time guarantee.
- A prior or sampling premise is always stated explicitly.

Affine binary calibration keeps its signed estimator, its original calibration samples and its local Jacobian. A usable negative contrast is valid. A corrected estimate outside $[-1,1]$ is not clipped into a physical expectation. Parameter intervals keep, separately, the image of the calibration box and its justified intersection with the physical domain. Missing or incompatible data does not trigger hidden calibration or new measurements.

## Explicit checks

`CheckSpec` declares a threshold, a frame, a mathematical domain, prerequisites, the required access and a description of the concrete computation and data. `assemble_check` uses supplied facts only. A fact witnessed by a verification receipt (`VerificationReceipt`) answers only the exact `CheckSpec` whose content hash it records. A revised threshold therefore needs a new verification. Besides `PASS` and `FAIL`, which compare the value with the threshold, a check reports these statuses:

| Situation | Status |
| --- | --- |
| No evidence was supplied | `NOT_RUN` |
| The supporting evidence is unavailable | `INCONCLUSIVE` |
| The fact states that the check does not apply | `NOT_APPLICABLE` |

A value outside its definition domain is rejected before any status is decided. Signed metrics keep valid signed values.

A declared numerical-roundoff window is distinct from a tolerance for accepting scientific accuracy. The code that declares the window must justify its scale. The raw fact and the disclosed comparison adjustment stay available. The exact-probability window of a quantum preparation record, `PreparedArtifact.probability_window`, is one such window. [Engineering constants](ENGINEERING_CONSTANTS.md#numerical-guards-and-tolerances) summarizes its derivation for Aer and NWQ-Sim (derived in the comment above the per-simulator constants in `_validation.py`).

[Check accuracy and verify a result](verification.md) describes checks of saved Result data.

## Readout tolerance branches {#readout-tolerance-branches}

### LCHS and QLS amplitude-derived masses

When [LCHS](algorithms/lchs.md) and [QLS](algorithms/qls.md) read out and save masses, they resolve the `amplitude-derived masses` label ([roundoff exclusion](glossary.md#roundoff-exclusion)) of the preparation record of the state that the masses are computed from. They resolve it because their classical projection routines bound the error of their own scaled squared-norm reductions.

Each of them then checks its masses in one of two branches:

- with the resulting qualified budget of the saved state, `saved_state_error`, when it is available. This budget is the state budget of the backend execution propagated through the bound on the classical phase correction of the saved state.
- otherwise, with the preparation record's probability-check tolerance convention, propagated through the same correction.

The `probability_window_exclusions` of the preparation record, in `result.data.receipts`, shows which branch applies. The budget applies when `amplitude-derived masses` is its only label. Any other label, such as `unitary` or `multiplexer` for a supplied matrix instruction, `optimization_level` for a non-default compiler level or `unchecked qiskit-aer version`, keeps the probability-check tolerance convention. So does a preparation record whose exclusions were not assessed.

A preparation record whose classical phase correction was not assessed supplies neither the budget nor the convention, and the mass check rejects the point. Both branches include the classical mass error budget, preserve the raw masses and check the nested amplitude counts (`populations`) of the full state, the success selection and the physical slice.

For example, the preparation record of QLS with exact readout (`shots=None`, which involves no shot sampling but is subject to numerical rounding) on Aer with `A = diag(1, -2, 1.5)` lists `unitary`. Its masses are therefore checked under the probability-check tolerance convention.

### QPE trajectory expectations

Exact trajectory readout saves the ancilla X and Y expectations at every point. A saved expectation may exceed one in magnitude only within the binary64 roundoff window of the executed trajectory:

```text
exact_probability_window(G, n) = max(1e-12, (c*G + 2**(n+1) + 10)*u)
```

In this formula:

- G is the backend operation count recorded in the preparation record (on Aer, without save instructions).
- n is the circuit width.
- $u = 2^{-53}$.
- c is the executing simulator's derived first-order bound on the change of the squared state norm per instruction, about 6957 for Aer and 164 for NWQ-Sim CPU/SV. Any other target uses Aer's constant, the larger one. [Engineering constants](ENGINEERING_CONSTANTS.md#probability-windows-of-exact-execution) derives both and names what they exclude.

Deep controlled-evolution trajectories need this scaling. One whole-trajectory G gives a conservative window for every point. Neither G nor the window is multiplied by the number of saved labels or positions. A preparation record lists the exclusions present in its own execution in `probability_window_exclusions`. An unknown instruction count keeps the 1e-12 floor.

The observation is checked against its preparation record when it is created and again before a Result is saved. Raw saved expectations remain unchanged. If a saved expectation exceeds ±1 within the window, `QPESample` records the original value in `raw_mean` and uses the corresponding exact endpoint as `mean` for bounded likelihoods. The adjustment is `mean - raw_mean`. The sample's contribution ID identifies the observation chunk of that point.

Classical execution of the scalar signal uses the fixed `NUMERICAL_RELATION_RTOL=1e-12` window of a [classical routine](glossary.md#host-kernel) (a host kernel in the code). It keeps its original scalar in `raw_mean` and its source contribution ID. In-range means are unchanged. Counts never use this exception.

The window bounds roundoff in the saved expectation, apart from the preparation record's listed exclusions. It is not an accuracy bound for the estimate. Comparing a trajectory value with a separately prepared value needs the sum of their two justified error bounds, not one preparation record's window.

## Independent scalar-bound inversion

A supplied $c/n$ or $c/\sqrt{n}$ bound is solved for the smallest sufficient integer on a finite positive integer domain by `nwqlib.evidence.resolve_scalar_bound(coefficient, tolerance, maximum=..., ...)`. The default `decay="inverse"` selects the $c/n$ form, and `decay="inverse_sqrt"` selects the $c/\sqrt{n}$ form.

For example, with `fixed_error=1/8` and `tolerance=3/8`, $c=1$ needs 4 units for the $c/n$ bound and 16 units for the $c/\sqrt{n}$ bound.

A changed tolerance gives a new scalar answer. The function does not select a Plan or change a method parameter. The caller uses the answer in a new method configuration, and only when the supplied bound describes that parameter.

The result keeps premises, same-unit assumptions, a conservative rational covered bound and an optional declared linear work. Missing quantities stay unresolved. False premises make the result inapplicable, and unknown premises make it [conditional](glossary.md#conditional). No result is a total-accuracy `PASS`. Framed facts must agree in metric, unit, scope and conditioning, and plain numerical inputs declare that agreement. Exact integer and rational operations follow [Exact scalar arithmetic](#exact-scalar-arithmetic). No registry, backend or general optimizer is used.

## Code map

The evidence layer has no paper source apart from the Hoeffding inequality in binary inference and the Krylov-span identity behind the energy-shift check. The source of the Hoeffding inequality is [Hoeffding (1963)](https://doi.org/10.1080/01621459.1963.10500830), Theorem 1, Eq. (2.3), p. 15, and Theorem 2, Eq. (2.6), p. 16, as listed in [References](references.md#expectation-and-sampling). Each mechanism below enforces one relation that keeps a recorded claim from becoming stronger than its evidence. The code is in `src/nwqlib/evidence/`.

| Mechanism | Relation it keeps | Code |
| --- | --- | --- |
| `Fact`, `Evidence` | Availability and evidence kind are separate. Validation never turns a declared kind into witnessed support. | `records.py` |
| `ErrorFrame`, `FramedFact` | A value is used only in its own quantity, metric, unit, scope, conditioning, domain and parameter point. A replacement bound carries its own failure probability. | `error_model.py::applicable` |
| `ErrorModel.assess` | Triangle inequality and union bound over the required sources. A component criterion never covers total error. `PASS` needs witnessed evidence of kind `proved_relation` or `certified_bound` without open assumptions. | `error_model.py::ErrorModel.assess`, `error_model.py::supported` |
| `CheckSpec`, `CheckDomain` | Domain checks precede status. A roundoff window is explicit, and the raw value stays in the fact. | `error_model.py::_assemble_check` |
| `Certificate.with_verification`, `assemble_check` | A verification fact answers only the options record and `CheckSpec` that produced it. | `error_model.py::Certificate`, `verification.py::_publish` |
| `linear_variance` | One data identity is one random variable. A missing covariance is unknown, never zero. | `statistics.py::linear_variance` |
| `exact` | Certificates, outward bounds and exact checks compare exact rationals with their thresholds. Nonfinite input is rejected. | `_work.py::exact` |
| Binary inference | Sample size counts distinct counted sources. Fixed-time, time-uniform and Bayesian intervals keep distinct meanings. | `binary.py` |

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Hoeffding, W. (1963). Probability Inequalities for Sums of Bounded Random Variables. Journal of the American Statistical Association, 58(301), 13–30. [doi:10.1080/01621459.1963.10500830](https://doi.org/10.1080/01621459.1963.10500830)
