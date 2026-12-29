# Check accuracy and verify a result

<a id="verification"></a>NWQLib checks a result in two ways. `result.verify` runs a check you choose, such as a comparison with an independent solution or a check of the projected matrices. `result.assess` compares the error evidence from the [Method](glossary.md#method) with a tolerance you choose. Neither runs during `solve` and neither takes new measurements. Each runs only when you call it.

## Checks for each method {#checks-for-each-method}

`result.verify(checks=options)` takes one options record of the types below.

| Method | Options type | Returned `facts` |
| --- | --- | --- |
| Linear combination of Hamiltonian simulation (LCHS) | `LCHSVerification` | The discrepancy from the reference solution named in the options, and for `ivp_closed_form` the consistency of its two references |
| LCHS | `LCHSRefinement` | Refined output-error components for `result.assess`. They answer no check |
| Quantum linear system solver (QLS) | `QLSVerification` | The principal [fact](glossary.md#fact) of each selected comparison. Its other values stay in the verification record |
| Quantum phase estimation (QPE) | `QPEVerification` | `component_error` and `overlap_deficit` |
| Lanczos, `FixedGCIM`, ADAPT-GCiM (`ADAPT`) | `ProjectedVerificationOptions` | One fact per selected criterion ([projected quantities](#projected-quantities)) |
| Lanczos, `FixedGCIM` | `EnergyShiftOptions` | The energy-shift discrepancy between two Results ([energy shift](#two-result-energy-shift)) |
| ADAPT | `AdaptVerificationOptions` | One fact per scalar of the selected checks |
| Quantum Hamiltonian descent (QHD) | `QHDVerification` | `grid_minimum` and the infidelity of each selected fidelity comparison ([grid minimum](#qhd-grid-minimum)) |
| QHD, one-hot encoding | `NumberSectorOptions` | The observed number-sector leakage ([number sector](#measured-number-sector-leakage)) |

A Method without checks, such as `ExpectationMethod`, raises `ValueError` from `result.verify`. The method guides describe each check: [LCHS](algorithms/lchs_guide.md#explicit-checks-and-saved-results), [QLS](algorithms/qls_guide.md#explicit-verification-and-evidence), [QPE](algorithms/qpe.md), [QHD](algorithms/qhd_guide.md#explicit-verification) and [GCiM](algorithms/gcim.md).

## Compare a result with a classical reference {#compare-with-a-classical-reference}

This cell solves $du/dt = -A u$ from [Install and first result](quickstart.md) and compares the result with the exact solution $u(t) = \exp(-A t) u(0)$, first directly and then through `result.verify`:

```python
import numpy as np
from scipy.linalg import expm
from nwqlib import LinearDynamics, solve
from nwqlib.algorithms import LCHS
from nwqlib.algorithms.lchs import LCHSVerification

A = np.array([[0.4, 0.15], [0.05, 0.25]])
u0 = np.array([1.0, 0.0])
result = solve(LinearDynamics(A=A, initial_state=u0, time=0.1), method=LCHS())

reference = expm(-0.1 * A) @ u0
print(np.linalg.norm(result.solution - reference))

checks = LCHSVerification(reference="expm", metric="absolute_l2",
                          threshold=0.01)
receipt, facts = result.verify(checks=checks)
print(facts[0].fact.value.value)
```

```text
0.0008214720329520691
0.0008214720329520691
```

Both printed lines are the absolute L2 distance between the LCHS solution and the matrix exponential. Every built-in options type returns the pair `(receipt, facts)`:

- `receipt` is the verification record (`VerificationReceipt`). It names the [`Plan`](glossary.md#plan), [Result](glossary.md#result) and options, and holds the reference computation, its numerical calls and every raw number they produced.
- `facts` is a tuple of `FramedFact` records that cite `receipt`. Each holds one value together with its error frame (`ErrorFrame`, the quantity, metric, unit, scope and conditioning that the value refers to). Except for `LCHSRefinement`, `facts` holds the values that answer the options' `verification_checks`, here one discrepancy against the threshold 0.01.

A reference discrepancy is empirical numerical evidence for this input, not a complete proven error bound. [Record check verdicts](#evidence-and-receipts) turns `facts` into a PASS or FAIL for each check.

When a Lanczos energy differs from its reference, the checks in [If the energy looks wrong](algorithms/lanczos_guide.md#if-the-energy-looks-wrong) separate sampling error, circuit error and the limits of the trial space.

## Check against a tolerance {#check-against-a-tolerance}

`result.assess` asks whether the error bounds attached to the result prove that its error is within a tolerance you choose. Continue the example of [Compare a result with a classical reference](#compare-with-a-classical-reference):

```python
assessment = result.assess(absolute_tolerance=0.01)
print(assessment.status)
for reason in assessment.prerequisites:
    print(reason)
print(assessment.unverified)

sampling = result.assess(absolute_tolerance=0.01, component="sampling")
print(sampling.status)
```

```text
INCONCLUSIVE
native_floating_point: binary64 construction of the coefficient table (quadrature nodes and weights, kernel values, Duhamel nodes and weights) and floating-point execution are not bounded
required failure probability is unsupported
('algorithmic_approximation',)
PASS
```

The reference comparison measured a discrepancy of about 0.000821, but the bounds do not prove a total error of at most 0.01. No bound is available for the `native_floating_point` error source, which covers the binary64 construction of the coefficient table and the floating-point execution. The Method's algorithmic approximation bound, about 0.00931, is a numerical estimate rather than a proof, so it is listed in `unverified`.

The sampling component passes because this run used exact readout (`shots=None`). Exact readout obtains observations without shot sampling, although numerical errors can remain ([sampling error by method](#sampling-error-by-method)).

`assess` works on the saved experiment and data. It takes no new measurements, changes no shot count and does not rerun the Method. A Result holds no accuracy assessment. Each `ClaimAssessment` records its own `accuracy`, the experiment and data it assessed and the [error evidence](glossary.md#error-evidence) it used. A later stricter criterion is a new assessment of the same experiment. The default confidence is 0.95.

`Result.facts` holds the Method's error evidence, the error bounds and reference values attached to the result, even when no accuracy criterion was requested. An assessment reads those facts without changing the Result. A replacement `FramedFact` passed as `assess(facts=...)` carries its own `failure_probability`. Omitting it leaves the confidence unknown, even if the original model term had a known probability. Saved assessment facts keep the probability actually used, so changing the requested confidence cannot relabel older evidence.

### Read the assessment

| Field | Meaning |
| --- | --- |
| `status` | `PASS`, `INCONCLUSIVE` or `NOT_APPLICABLE` (see the status table) |
| `threshold` | Sufficient absolute threshold in the output unit, or `None` without an established scale |
| `covered_subtotal` | Triangle-inequality sum of the covered bounds |
| `covered` | Sources whose bounds entered the subtotal |
| `remaining` | Needed sources without an applicable additive bound |
| `unverified` | Covered sources whose bound, prerequisites or inputs lack supported proof |
| `prerequisites` | Reasons that prevent PASS |
| `failure_probability` | Union-bound failure probability of the covered bounds and reference, capped at one, or `None` when any probability is unknown |

| Status | Meaning |
| --- | --- |
| `PASS` | The complete supported sufficient criterion meets the tolerance and confidence. Every needed source has a supported bound, the subtotal meets the threshold and the failure probability meets the confidence |
| `INCONCLUSIVE` | Every other case. An upper bound above the tolerance is inconclusive, because it does not prove that the error exceeds the tolerance |
| `NOT_APPLICABLE` | Only for a `component="sampling"` criterion on a model that declares no sampling source |

In an `INCONCLUSIVE` assessment, numerical or asserted terms remain visible in the subtotal and in `unverified`.

### How a PASS is reached

The Method's error model lists the error sources of its output, each already propagated into the output's error frame. `assess` combines them as follows.

- **Bounds add by the triangle inequality.** This rests on an assumption that NWQLib does not check, namely that the Method has propagated every source into the output's error frame, so that the output error is the sum of the propagated source errors. Where each source bound then holds, the absolute output error is at most the sum of the bounds.
- **Failure probabilities combine by the union bound**, which needs no independence. If bound $k$ fails with probability at most $\delta_k$, all bounds hold together with probability at least $1 - \sum_k \delta_k$, so PASS at a required confidence $c$ needs $\sum_k \delta_k \le 1 - c$.
- **The source list must be complete.** The Method that builds the model must list every error source its output needs, and NWQLib does not check that list for completeness. For example, a zero residual for the excited eigenpair of `diag(0,1)` does not establish that the eigenpair is the ground state. A missing required source stays unknown.
- **A component is not the total.** `component="sampling"` assesses only the sampling contribution and does not establish total physical accuracy.

## Relative criteria {#relative-criteria}

A relative criterion `|error| <= r*|target|` needs a supported nonzero scale for the target, passed as a `TargetReference`. A `TargetReference` states one of three relations to the target: an exact target, a lower bound on its magnitude or an upper bound on its magnitude. An exact nonzero target or a positive lower bound on the magnitude supplies a sufficient relative threshold. An observed estimate or an upper bound on the magnitude does not. The reference's failure probability enters the union bound.

The Bell state $(|00\rangle+|11\rangle)/\sqrt2$ has $\langle ZZ\rangle=\langle XX\rangle=1$, so the expectation of $ZZ+0.5\,XX$ is exactly 3/2 ([Run your own circuit](own_circuit.md#measure-an-observable-on-your-circuit)). This cell states that value as an exact target and assesses the result against the relative tolerance 0.05:

```python
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from nwqlib import Expectation, solve
from nwqlib.algorithms import ExpectationMethod
from nwqlib.core import Rational, Source
from nwqlib.evidence import Evidence, Fact, FramedFact, TargetReference

qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)
H = SparsePauliOp.from_list([("ZZ", 1.0), ("XX", 0.5)])
bell = solve(Expectation(state=qc, observable=H), method=ExpectationMethod())

frame = bell.plan.error_model.frame
derivation = Source(name="Bell-state expectation", version="1",
                    domain=frame.scope.domain,
                    reference="<ZZ> = <XX> = 1 for (|00> + |11>)/sqrt(2)")
proof = Evidence(kind="proved_relation", source=derivation,
                 status="witnessed", artifact="1 + 0.5 * 1 = 3/2",
                 witnessed_scope=frame.scope,
                 subject_id=bell.plan.problem.content_id)
exact = Fact(quantity=frame.quantity, unit=frame.unit, scope=frame.scope,
             availability="concrete",
             value=Rational(numerator=3, denominator=2), evidence=proof)
bell_target = TargetReference(relation="exact_target", failure_probability=0.0,
    fact=FramedFact(frame=frame, bindings=(), fact=exact,
                    failure_probability=0.0))

relative = bell.assess(relative_tolerance=0.05, reference=bell_target)
print(relative.threshold.numerator / relative.threshold.denominator)
print(relative.status)
```

```text
0.07500000000000001
INCONCLUSIVE
```

The exact target gives the sufficient absolute threshold 0.05 × 3/2 = 0.075, printed with the binary64 rounding of 0.05. The status stays INCONCLUSIVE because `ExpectationMethod` attaches no bound for its `native_preparation`, `native_simulation`, `physical_model` and `reconstruction` error sources, which `relative.prerequisites` lists.

`kind="proved_relation"` with `status="witnessed"` is your statement that `artifact` records the derivation of the value for the [Problem](glossary.md#problem) named by `subject_id`. NWQLib does not check that derivation. With the default `status="declared"`, the threshold stays unavailable.

If the relative scale is unavailable or zero, the threshold stays unavailable. Passing `absolute_fallback=...` to `assess` selects a separate positive absolute criterion for that case. It does not change the `Accuracy` used at planning or establish the relative criterion. Supplying both an absolute and a relative tolerance is invalid.

## Sampling error by method {#sampling-error-by-method}

| Method | Sampling error with exact readout |
| --- | --- |
| Quantum complex exponential least-squares (QCELS), `ExpectationMethod`, Lanczos, `FixedGCIM`, quantum filter diagonalization (QFD), ADAPT, LCHS | Zero for an available estimate. If analysis gives no answer, an applicable accuracy assessment is `INCONCLUSIVE` |
| Statistical phase estimation (SPE), randomized Fourier estimation (RFE), and random-walk phase estimation (RWPE) with at least one update | Unknown, because no fact bounds the draws the Method makes itself |
| QLS, QHD | No sampling source, because these Methods list one only when shots are drawn. `component="sampling"` gives `NOT_APPLICABLE` rather than missing |

Counts and provider estimates involve sampling even when you omit the `shots` argument. `FixedGCIM` and QFD with `PencilSampling`, the final stage of ADAPT with `PencilSampling` and Lanczos with `SensitivitySampling` take their budget from the sampling options and measure counts in a pilot and a main stage. Only the main-stage counts enter the estimate. These Results record no zero sampling fact, so `component="sampling"` stays INCONCLUSIVE. QSCI also uses counts, whether it measures them or you supply them to `analyze_counts`.

The `sampling` source is the statistical error of an estimate that averages or emulates the outcomes of random draws. Measurement outcomes drawn by a backend are such draws, and so are the draws a Method makes itself. Classical RWPE emulates one measurement bit from each exact signal. RFE and SPE draw their powers or frequencies at random, and their finite average over the draws estimates a sum over the draw distribution. A draw that only selects an input, such as the reference state that Lanczos draws when `initial_state` is omitted, fixes the state that the Plan records. The estimate averages nothing over it, so its effect belongs to `ground_identification` and `projected_solve`.

Exact readout denotes probabilities, Pauli values, amplitudes or classically computed scalars obtained without shot sampling, or a Result that needed no observation. Numerical errors can remain. With exact readout and an estimate that averages or emulates no random draw, sampling contributes zero. A Method whose error model lists a sampling source records that zero in `Result.facts` as a proved relation, with the saved observations as its evidence (`evidence.error_model.exact_readout_sampling`). The observations cannot show the draws a Method makes, so the Method states them when it requests the fact. Only the observations that the estimate used decide whether it has a sampling error. An RWPE Result cancelled before its first update reports its prior, so its sampling error is zero even when the Run collected and paid for a bit that no update used.

Exact probabilities and Pauli expectations of a simulated circuit are checked against the binary64 roundoff window (probability window) recorded in their preparation record. Probability masses derived from saved amplitudes are checked against that record's saved-state window when it was assessed. These windows bound roundoff only under their stated model and its exclusions. Classically computed scalars and reductions of saved states have no universal check of this kind and need numerical-error analysis specific to the routine or reduction. No window is a tolerance for scientific accuracy ([readout tolerance branches](error_evidence.md#readout-tolerance-branches)).

A sampling bound that meets the threshold does not always PASS. The conditional Hoeffding radius of `ExpectationMethod` ([Hoeffding (1963)](https://doi.org/10.1080/01621459.1963.10500830)) can meet the numerical threshold while `component="sampling"` remains INCONCLUSIVE, because neither its sampling-model assumption nor its binary64 evaluation is proved, as the [saved-results example](saved_evidence.md#save-load-and-reanalyze) shows. The interval remains useful under its stated assumptions. A replacement bound you supply needs genuine evidence for the same error frame, subject, parameter point and failure probability. Changing a record's kind or status, or deleting assumptions, does not establish those facts.

## Record check verdicts {#evidence-and-receipts}

Each call to `verify` produces one verification record (`VerificationReceipt`). It names its `Plan`, Result and construction, the options, an identifier of this call, the reference and the numerical calls. It holds every raw fact of the computation. The returned facts cite it as their source. Loading a saved record creates no new call identifier and repeats no computation. `verify_projected`, `verify_energy_shift` and `verify_number_sector` return the same `(receipt, facts)` pair as `result.verify`.

Each check is a `CheckSpec`, which names the quantity, its mathematical domain and threshold, the data the check reads, its computation and what it saves. A `Certificate` joins an accuracy assessment (`ClaimAssessment`) with the facts of completed checks and gives each check a status. Continue the example of [Compare a result with a classical reference](#compare-with-a-classical-reference):

```python
from nwqlib.evidence import Certificate

certificate = Certificate(plan_id=result.plan_id, result_id=result.content_id,
    assessment=result.assess(absolute_tolerance=0.01), checks=())
certificate = certificate.with_verification(result, options=checks,
                                            evidence=facts)
print(certificate.checks[0].status)
print(certificate.assessment.status)
```

```text
PASS
INCONCLUSIVE
```

| Check status | Meaning |
| --- | --- |
| `PASS`, `FAIL` | The value, checked against the check's domain, compared with the threshold |
| `INCONCLUSIVE` | The value, threshold, accepted parameter point or support tied to this Result is missing, or an assumption is open |
| `NOT_RUN` | No fact was supplied |
| `NOT_APPLICABLE` | The fact states that the check does not apply |

A check PASS concerns only its own scalar threshold. The aggregate accuracy assessment can independently remain INCONCLUSIVE, as it does here. Attaching facts does not rerun verification, change the experiment or turn numerical evidence into a theorem. A negative value of an error or norm quantity lies outside the quantity's domain and is rejected. A roundoff adjustment of a value is made only with an explicit, scale-aware tolerance, keeps the raw value and is reported. See the [Accuracy and verification API](api/evidence.md).

### Facts belong to the options that produced them

Each returned fact with a concrete value records, in `fact.evidence.options_id`, the content hash of the complete options record that produced it. `with_verification` compares that hash with the options you pass and accepts the fact only when they are the same record. A fact whose value is unavailable carries no evidence or hash and attaches as INCONCLUSIVE.

The hash covers every field and the record's revision history (`parent_id`):

- Keep the options record that you passed to `verify`, or its saved JSON. Options and facts saved as JSON and read back still attach.
- A record with the same values but another revision history, for example one made by `revise` instead of the constructor, has a different hash.
- Changing any field, including only the threshold or tolerance, also gives a new hash, and the existing facts then no longer answer the check. Attaching them raises `ValueError`. Its message reports an options identity mismatch, or a frame mismatch when the changed option is part of the check's frame, such as a number-sector particle count.

A fact that answers a selected check also records, in `fact.evidence.check_id`, the content hash of that exact `CheckSpec`. The direct `assemble_check(check, artifact_id=..., fact=...)` form compares it as well, so a `CheckSpec` revised after verification, for example with another threshold, raises `ValueError` there too. Output-error facts from `LCHSRefinement` answer no check and carry no check hash.

Attaching never runs verification, a reference solver or a backend to fill that gap. To use different options, run the verification again with them and attach the new facts:

```python
stricter = checks.revise(threshold=0.001)
# certificate.with_verification(result, options=stricter, evidence=facts)
# raises ValueError: those facts were produced by checks.
stricter_receipt, stricter_facts = result.verify(checks=stricter)
certificate = certificate.with_verification(result, options=stricter,
                                            evidence=stricter_facts)
print([check.status for check in certificate.checks])
```

```text
['PASS', 'PASS']
```

The certificate now holds both checks, and the discrepancy of about 0.000821 is also below 0.001.

## Projected quantities

These checks apply to Lanczos, `FixedGCIM` and ADAPT and read values the Result already holds:

```python
from nwqlib import Eigenproblem, solve
from nwqlib.algorithms.gcim import FixedGCIM
from nwqlib.operators import ingest_pauli
from nwqlib.evidence.verification import (
    ProjectedVerificationOptions, verify_projected)

operator = ingest_pauli((("Z", 1.),), num_qubits=1)
method = FixedGCIM(basis=([1., 0.], [0., 1.]))
result = solve(Eigenproblem(A=operator), method=method, execution="classical")
projected_options = ProjectedVerificationOptions(
    name="projected",
    comparisons=("gram_hermiticity", "gram_psd_deficit",
                 "projected_backward_error", "overlap_normalization"),
    tolerance=1e-10,
)
projected_receipt, projected_facts = verify_projected(
    result, options=projected_options)
for fact in projected_facts:
    value = fact.fact.value  # An exact Rational record here.
    print(fact.fact.quantity, value.numerator, value.denominator)
```

```text
projected.gram_hermiticity 0 1
projected.gram_psd_deficit 0 1
projected.projected_backward_error 0 1
projected.overlap_normalization 0 1
```

For this diagonal one-qubit example every value is exactly zero.

The Method's `projected_diagnostics()` supplies the saved Gram coordinates, their raw spectrum before filtering, the normalization defect and the projected backward error. The check keeps their original basis convention, including raw Chebyshev columns in Lanczos and normalized preparation columns in GCiM. A matrix or spectrum that the Result does not hold is not reconstructed.

| Criterion | Value |
| --- | --- |
| `gram_hermiticity` | The maximum absolute real or imaginary component of $S-S^\dagger$ over the saved square coordinates, computed exactly from the saved entries, so a defect just above the tolerance is not rounded down to it. This does not establish agreement between independently measured opposite entries |
| `gram_psd_deficit` | `max(0,-min(spectrum))` over the saved raw spectrum |
| `projected_backward_error` | The backward error of the lowest Ritz pair, given by the formula after this table, on the pencil of the Method's family |
| `overlap_normalization` | The saved coefficient normalization defect. The basis is not normalized again |

The projected backward error of the lowest Ritz pair is

```math
\lVert H c - E S c\rVert / ((\lVert H\rVert_F + \lvert E\rvert \lVert S\rVert_F) \lVert c\rVert)
```

with $c$ its coefficient vector.

The two families evaluate `projected_backward_error` on different pencils:

| Family | Pencil | Effect of adding an identity term $c_I I$ to the input |
| --- | --- | --- |
| Lanczos | The normalized pencil (K, S) of its solve, with `K = (H - center S) / alpha` and the Ritz value `(E - center) / alpha`, where `center` and `alpha` are the midpoint and half-width of its spectral enclosure | For a Pauli input, the value is unchanged in exact arithmetic. For a matrix input, the value changes only through the roundoff budget of its Gershgorin enclosure, which grows with $\lvert c_I\rvert$ |
| `FixedGCIM` and ADAPT | The physical pencil $(H, S)$ in the Problem's energy unit | The value changes, because adding $c_I I$ changes $\lVert H\rVert_F$ and $\lvert E\rvert$ |

Compare values of this criterion only within one family.

These criteria concern the projected problem. They do not provide a full-state residual, ground-state identity or total physical-error guarantee.

## Two-result energy shift

Compare two saved Results for Hamiltonians that differ by a constant shift `cI`. The check reports `abs(E_shifted - E_baseline - c)` in the energy unit of the Results.

```python
from nwqlib.evidence.energy_shift import EnergyShiftOptions, verify_energy_shift

baseline_result = result  # The projected example above.
shifted_operator = ingest_pauli((("Z", 1.), ("I", .5)), num_qubits=1)
shifted_result = solve(Eigenproblem(A=shifted_operator), method=method,
                       execution="classical")
options = EnergyShiftOptions.for_result(
    baseline_result, name="identity_shift", shift=0.5, tolerance=1e-10
)
receipt, facts = verify_energy_shift(shifted_result, options=options)
value = facts[0].fact.value
print(value.numerator, value.denominator)
```

```text
0 1
```

Both Results must have the same error frame and sector. By default, the check compares the original Pauli tables or matrix entries, including implicit zeros. A matrix is compared in its own dimension also after quantum execution, which measures a Pauli form of it. It requires matching basis, units, preparations, subspace rule and order, and verifies `H_shifted - H_baseline = cI` exactly for the saved binary64 entries. With `relation="asserted"`, the operator relation remains an open assumption even if the energies agree with it. Neither calculation runs again.

For a fixed trial space, adding `cI` leaves the Gram matrix `S` unchanged and adds `cS` to the projected Hamiltonian. Thus each Ritz value shifts by `c` in exact arithmetic. For Lanczos, applying the Chebyshev polynomials to the initial state gives the same space as applying powers of the Hamiltonian ([Kirby et al. (2023)](https://arxiv.org/pdf/2208.00567v4#page=5), p. 5, Eq. (14)). Each power of the shifted Hamiltonian is a linear combination of powers of the original Hamiltonian up to the same order. Shifting back gives the reverse inclusion, so the two spaces coincide before truncation.

The solve can use a smaller space. For example, if you reanalyze only the shifted Result with a higher overlap cutoff, the solve may discard a direction that contributed to the baseline energy. The discrepancy can then be nonzero even in exact arithmetic. The table comparison does not check which directions enter the two solves. Compare `cutoff` and `kept_rank` for Lanczos, or `analysis_cutoff` and `pencil.kept_rank` for FixedGCIM when a pencil is available. Equal ranks alone do not establish equal spaces. Rounding and, for sampled moments, differences between samples can also affect the discrepancy.

## Measured number-sector leakage

This check reports the fraction of measured shots whose bitstring does not have exactly $N$ ones, with $N$ set by `particles`:

```python
import sympy as sp
from nwqlib import Optimization
from nwqlib.algorithms.qhd import QHD
from nwqlib.evidence.sector import NumberSectorOptions, verify_number_sector

x = sp.Symbol("x", real=True)
problem = Optimization(objective=x*x, variables=(x,), bounds=((-1., 1.),))
sector_result = solve(problem, method=QHD(), shots=32, seed=7)
receipt, facts = verify_number_sector(
    sector_result,
    options=NumberSectorOptions(name="number", particles=1, tolerance=0.01),
)
value = facts[0].fact.value
print(value.numerator, value.denominator)
```

```text
0 1
```

No measured shot of this run left the one-particle sector.

The check supports QHD with the one-hot encoding and complete-register counts, which the solve in this example supplies. A binary-encoded QHD Result is refused, because every binary outcome encodes a grid point. Exact probabilities, Expectation parity bits and GCiM or Lanczos interferometer ancillas do not supply the data, and the check refuses them with a `ValueError`. Counts whose width differs from the complete register, or whose total differs from the returned shots, are rejected.

The check reports observed Hamming-weight leakage, not a chemistry interpretation independent of encoding. A correct mean particle number is insufficient. Equal weight on $N=0$ and $N=2$ has mean one and complete leakage outside $N=1$. Zero observed leakage does not prove pure-state membership or zero underlying leakage.

## QHD grid minimum {#qhd-grid-minimum}

The `grid_minimum` comparison evaluates the objective on the finite grid, including its constant term. Request it with `result.verify(checks=QHDVerification(comparisons=("grid_minimum",)))`. The QHD candidate is the observed valid grid point with positive weight and the least evaluated objective. The returned gap is the gap of the QHD candidate to the least of the freshly evaluated binary64 values of the objective on the grid. It is a diagnostic of that evaluated grid and does not by itself bound the gap for the exact mathematical objective. The verification record also reports `most_probable_gap`, the same gap for the most probable point, which the augmented-Lagrangian layer and box refinement use by default ([QHD guide](algorithms/qhd_guide.md#explicit-verification)).

The comparison can also report `minimum_success_mass`, the observed weight of grid points whose evaluated objective differs from the evaluated minimum by at most `minimum_tolerance`. With zero tolerance, this counts ties in the evaluated values. `minimum_success_mass` is computed from a saved state (`keep_state=True`), exact probabilities from the backend or counts. A classical Result without a saved state reports it as unavailable.

## Cost of each check {#cost-of-each-check}

Checks run only when you call `result.verify` or one of the `verify_*` functions, and the cost depends on the check:

| Check | What each call computes |
| --- | --- |
| Projected, energy shift, number sector | Reads values the Results already hold, so repeating it only scans those records. These checks do not measure data or run an eigensolver |
| ADAPT state checks | Rebuild the processed Ritz state, from saved vectors for a classical Result or by simulating the reference preparation and selected generators for a quantum-execution Result, then apply the residual or sector operators |
| LCHS `expm`, `ivp`, `closed_form`, `ivp_closed_form` | A new classical reference solution, using a matrix exponential, an IVP integration or both, within the size limits in their options and, for an IVP integration, the right-hand-side call limit `max_rhs_calls` |
| LCHS `selected_grid` | Evaluates the saved finite sum again, with its nodes and product-formula steps, except in the initial and zero reconstruction modes, where its reference is the initial vector |
| QLS | Solves the normalized original system once unless `spectral_domain` is its only comparison, and computes a missing spectrum only for `spectral_domain` |
| QPE | Diagonalizes the dense target unless the Run already holds its eigensystem |
| QHD `grid_minimum` | Evaluates the objective at every grid point |
| QHD fidelity comparison | Runs one restricted evolution |

Method-specific state, circuit, spectrum and reference checks have their own size limits in their options. Missing required data produces a limitation that names it, and no measurement is repeated to supply it.

Each check value is compared with its threshold in exact rational arithmetic. Extra simulation, reference decompositions and large state operations run only for a check you select.

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Hoeffding, W. (1963). Probability Inequalities for Sums of Bounded Random Variables. Journal of the American Statistical Association, 58(301), 13–30. [doi:10.1080/01621459.1963.10500830](https://doi.org/10.1080/01621459.1963.10500830)
- Kirby, W., Motta, M., & Mezzacapo, A. (2023). Exact and efficient Lanczos method on a quantum computer. Quantum, 7, 1018. [arXiv:2208.00567v4](https://arxiv.org/abs/2208.00567v4) [doi:10.22331/q-2023-05-23-1018](https://doi.org/10.22331/q-2023-05-23-1018)
