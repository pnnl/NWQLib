# QLS

Use the quantum linear system solver (QLS) for $Ax=b$. The default `QLS()` approximates $x$ in the original coordinates, including scale and phase. If only the direction matters, the [shortcut solvers](qls_guide.md#unit-direction-from-a-shortcut) require an estimate of the encoded solution norm and return a unit direction up to global phase.

[Input formats](#match-the-solver-to-the-data) · [Compare solvers](#compare-a-shortcut-on-the-same-input) · <span class="section-links"><a id="quantum-linear-systems"></a><a id="solve-a-linear-system"></a><a id="inspect-the-plan-before-running"></a><a id="phase-synthesis-in-a-run"></a><a id="inputs-scale-and-padding"></a><a id="accepted-forms-of-the-matrix"></a><a id="normalization-and-physical-recovery"></a><a id="checks-against-the-computed-singular-endpoints"></a><a id="padding-and-the-hermitian-dilation"></a><a id="compact-periodic-stencil"></a><a id="inverse-polynomial-accuracy"></a><a id="norming-factor"></a><a id="error-budget"></a><a id="phase-residual-control"></a><a id="components-of-the-first-example"></a><a id="effect-of-the-residual-tolerance"></a><a id="larger-conditioning"></a><a id="cost-of-planning-and-of-the-first-preparation"></a><a id="methods-and-outputs"></a><a id="unit-direction-from-a-shortcut"></a><a id="shortcut-direction-relation"></a><a id="norm-estimates-for-the-shortcuts"></a><a id="classical-execution-shots-and-outputs"></a><a id="explicit-verification-and-evidence"></a><a id="inverse-error-against-the-allowance"></a><a id="success-probability-and-direction-checks"></a><a id="check-thresholds-and-status"></a><a id="what-nwqlibs-tests-check"></a><a id="limits"></a><a id="sources-and-code-map"></a><a id="references"></a></span>[Full QLS guide](qls_guide.md) · [API](../api/algorithms/qls.md)

## Plan and solve

In this [Aer example](../quickstart.md#install), replace `A` and `b` together. Inspect the polynomial degree before building the circuit.

```python
from nwqlib import LinearSystem, plan, solve
from nwqlib.algorithms import QLS

A = [[1.1, 0.1], [0.1, 0.9]]
b = [1., 0.25]
problem = LinearSystem(A=A, b=b)
selected = plan(problem, method=QLS(), seed=7)
print(selected.reconstruction.degree)
result = solve(selected)
print(result.x)
```

The degree is **5**. The computed vector is about $(0.89731,0.18153)$, up to small imaginary parts. Compare it with the exact solution $(25/28,5/28)$.

```python
import numpy as np

reference = np.linalg.solve(A, b)
print(np.linalg.norm(result.x - reference) / np.linalg.norm(reference))
```

The relative L2 discrepancy is about 0.00587. The default `epsilon_inv=0.01` sets the tolerance for the inverse polynomial's residual. Neither that tolerance nor `result.phase_error` alone bounds the total physical error.

## Check both residuals

The first circuit preparation computes phases to implement the polynomial. Check the inverse approximation and the phase synthesis separately.

```python
rec = selected.reconstruction
print(rec.polynomial.residual_check_value, result.phase_error)
print(rec.alpha, rec.kappa_be)
```

| Quantity | Approximate value | What it describes |
| --- | ---: | --- |
| Polynomial residual | 0.00566 | Numerical check of the inverse approximation over its design interval |
| Phase residual | 0.000208 | Discrepancy in implementing the polynomial |
| `alpha` | 1.14142 | Normalization used to encode $A$ |
| `kappa_be` | 1.32943 | Encoded inverse-gap parameter $\alpha/\sigma_{\min}(A)$ |

The [worked calculation](qls_guide.md#components-of-the-first-example) puts both residuals on a common relative scale. Their combined allowance of about 0.005955 covers the observed 0.00587. A different matrix needs its own normalization and singular-value range.

## Match the solver to the data

| Input or target | Consequence |
| --- | --- |
| Dense matrix | Automatic encoding chooses a construction and its normalization. Inspect `selected.reconstruction.alpha` and `kappa_be` [before running](qls_guide.md#inspect-the-plan-before-running). |
| Pauli sum | Supply `QLS(kappa=K)` with $K\ge\alpha/\sigma_{\min}(A)$, where $\alpha$ is the sum of absolute Pauli coefficients. The solver does not compute these singular values. |
| SciPy sparse matrix | QLS has no direct CSR or CSC construction. Check [structured alternatives](qls_guide.md#accepted-forms-of-the-matrix) before making a dense copy. |
| A large periodic system | The <span class="section-links"><a id="actual-construction-and-resource-meaning"></a><a id="plan-and-estimate-beyond-simulation"></a><a id="planning-limits"></a><a id="polynomial-and-dense-dilation-work"></a><a id="messages-for-ill-conditioned-matrices"></a><a id="controlled-dense-dilations"></a><a id="circuit-memory-estimate"></a><a id="calibration-and-refusals"></a><a id="spectral-data-and-classical-evaluation"></a><a id="rounding-in-the-classical-evaluation"></a><a id="readout"></a><a id="sampled-readout"></a></span>[stencil example](qls_resources.md#plan-and-estimate-beyond-simulation) estimates 44 logical qubits for $2^{40}$ unknowns with a product state, without simulation. |

## Choose a readout

The default vector uses exact simulator readout without shot sampling, subject to numerical rounding. On a device, request a [scalar or samples](qls_guide.md#methods-and-outputs).

For Pauli observables, `shots` applies per qubit-wise commuting group. On padded systems `NormalizedExpectation` adds a [physical-mass measurement](qls_resources.md#sampled-readout) unless a group already measures in the computational basis. Check `selected.measurements.requested_shots` for the total.

For `Samples`, compare `physical_selected_shots` with the total returned. Only successful shots in the original coordinates count.

## Compare a shortcut on the same input

For this small system a norm estimate of 1.2 gives a direction close to $(0.981,0.196)$. A shortcut needs an estimate in the [encoded coordinates](qls_guide.md#norm-estimates-for-the-shortcuts). Recompute it if you change the input.

```python
from nwqlib import StateVector

direction = StateVector(normalization="unit",
                        global_phase="modulo_global_phase")
shortcut = QLS(solver="shortcut_native_svp", norm_estimate=1.2)
unit = solve(problem, method=shortcut, output=direction, seed=7)
print(unit)
```

Compare directions after normalizing the reference and accounting for global phase. The unit vector alone cannot recover the physical norm used in a quadratic form.

## Inspect a larger solve

| Task | Where to start |
| --- | --- |
| Choose a normalization and avoid a wrong scale | [Recovering the physical solution](qls_guide.md#normalization-and-physical-recovery) |
| Estimate memory before building a circuit | [Circuit costs and limits](qls_resources.md#circuit-memory-estimate) |
| Diagnose a failure during the first preparation | [Phase synthesis and its tolerances](qls_guide.md#phase-synthesis-in-a-run) |
| Compare the computed error with the method allowance | [Verification on the original coordinates](qls_guide.md#explicit-verification-and-evidence) |
| Trace the polynomial and phase formulas | [Sources and code](qls_guide.md#sources-and-code-map) |
