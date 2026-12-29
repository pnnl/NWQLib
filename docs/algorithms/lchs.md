# LCHS

Use linear combination of Hamiltonian simulation (LCHS) to approximate $u(T)$ for $du/dt=-Au+b$ with constant $A$ and optional constant source $b$. If your target is the steady solution of $Ax=b$, use [QLS](qls.md).

[Compare costs](#compare-the-cost-of-two-tolerances) · [Check accuracy](#check-the-approximation) · <span class="section-links"><a id="lchs-for-linear-dynamics"></a><a id="solve-a-linear-ode"></a><a id="constant-source-example"></a><a id="supported-problems-and-limits"></a><a id="what-fits-the-default-limits"></a><a id="inputs"></a><a id="compact-input-forms"></a><a id="block-encodings-you-supply"></a><a id="psd-shift-padding-and-zero-cases"></a><a id="declared-lower-bound"></a><a id="shots-and-the-recovery-factor"></a><a id="routes-that-do-not-gain"></a><a id="a-wrong-stated-value"></a><a id="outputs"></a><a id="explicit-checks-and-saved-results"></a><a id="loading-a-saved-result"></a><a id="coefficient-mps-analysis"></a><a id="resource-inspection"></a><a id="source-map"></a><a id="references"></a></span>[Full LCHS guide](lchs_guide.md) · [API](../api/algorithms/lchs.md)

## Evolve a physical vector

Supply $A$ with the sign convention above. If your equation is $du/dt=Mu$, pass `A=-M`. The initial vector includes its physical magnitude and phase. This [Aer example](../quickstart.md#install) starts at time zero with no source.

```python
from nwqlib import LinearDynamics, estimate, plan, solve
from nwqlib.algorithms import LCHS

A = [[0.4, 0.15], [0.05, 0.25]]
initial = [1., 0.]
T = 0.1
problem = LinearDynamics(A=A, initial_state=initial, time=T)
selected = plan(problem, method=LCHS())
print(estimate(selected).quantity("logical_width", location="logical_device"))
result = solve(selected)
print(result.solution)
```

The plan uses **9 logical qubits**. The solution is approximately $(0.960060,-0.005139)$ in the original coordinates, with imaginary parts below $2\times10^{-12}$ in the [recorded run](lchs_guide.md#solve-a-linear-ode). The small negative second component is consistent with the initial derivative $-0.05$.

For a [constant source](lchs_guide.md#constant-source-example), add `source=b` to `LinearDynamics`. Use compatible units for $A$ and time so their product is dimensionless. `time` is the final time even if you set `initial_time`.

## Compare the cost of two tolerances

LCHS approximates the evolution by a weighted sum of unitary evolutions, called branches. The default coherent circuit selects a branch with a register of address qubits. Its capacity grows in powers of two, so the branch count can increase without immediately adding a qubit.

```python
for tol in (0.01, 0.001):
    candidate = plan(problem, method=LCHS(approx_tol=tol))
    table = candidate.reconstruction
    print(tol, table.physical_branches, table.padded_branches)
```

The first number after the tolerance counts the branches, and the second counts the address slots allocated to them.

| `approx_tol` | Branches | Address slots | Total qubits |
| --- | ---: | ---: | ---: |
| 0.01 | 204 | 256 | 9 |
| 0.001 | 396 | 512 | 10 |

An address register with $q$ qubits distinguishes $2^q$ slots. The smaller tolerance therefore takes the address register from eight to nine qubits. The system still needs one qubit. These counts describe this dense construction. For a [periodic stencil](lchs_evolution.md#periodic-stencils) the structure of the operator also determines which evolution circuit is available.

## Choose what to measure

| Target | What to request |
| --- | --- |
| Complex solution vector | The default `result.solution` includes scale and phase. It requires access to amplitudes on a simulator for quantum execution. |
| Squared norm or observable | Choose `NormSquared`, `QuadraticForm` or `NormalizedExpectation` as the [output](lchs_guide.md#outputs). A normalized expectation requires nonzero physical mass. |
| Sampled coordinates | `Samples` gives indices and counts in the original coordinates. Counts alone cannot recover phase. |

For scalar outputs, <span class="section-links"><a id="native-methods-and-physical-coordinates"></a><a id="route-options"></a><a id="branch-evolution-backends"></a><a id="routes-of-qsp_block_encoding"></a><a id="shared-route-phase-target"></a><a id="coefficient-state-and-select"></a><a id="periodic-stencils"></a><a id="sampled-branch-pairs"></a><a id="sampled-estimates-and-their-confidence"></a><a id="evolution-of-sampled-branches"></a><a id="finite-phase-bank"></a><a id="continuous-draws-and-resource-counts"></a><a id="rows-of-an-accuracy-request"></a></span>[sampled branch pairs](lchs_evolution.md#sampled-branch-pairs) put two evolutions in each circuit. Here `shots` is the total budget, divisible by the repeats per pair.

With the default coherent circuit, `shots` applies to each qubit-wise commuting group of a Pauli observable. On a padded system, `NormalizedExpectation` adds a [physical-mass measurement](lchs_limits.md#readout) with the same shot count. Check `selected.measurements.requested_shots` for the total.

## Check the approximation

The default `approx_tol=0.01` covers the cutoff tail and the quadrature of the kernel integral. State preparation, evolution, recovery of the physical scale and numerical errors can also affect the answer.

For this small system you can compute an independent reference. For a large structured operator, [estimate the cost](lchs_guide.md#resource-inspection) before forming any dense matrix.

```python
import numpy as np
from scipy.linalg import expm

reference = expm(-T * np.asarray(A)) @ initial
print(np.linalg.norm(result.solution - reference))
```

The absolute L2 discrepancy is about 0.000821 for this input. This comparison assumes a zero source. With a nonzero constant source the solution also contains $\int_0^T e^{-As}b\,ds$ for initial time zero. Use the [constant-source reference checks](lchs_guide.md#explicit-checks-and-saved-results) to include that term. The <span class="section-links"><a id="selection-and-accuracy"></a><a id="default-kernel-and-cutoff"></a><a id="gauss-panel-bound"></a><a id="bounds-and-observed-discrepancies"></a><a id="coefficient-one-norm-and-floating-point-rounding"></a><a id="error-components"></a><a id="comparing-methods"></a><a id="automatic-kernel-and-grid"></a><a id="accuracy-requests"></a><a id="error-budget"></a><a id="measured-values"></a></span>[heat-flow calculation](lchs_accuracy.md#error-budget) shows how to compare several error contributions with one target.

If the operator is a Pauli sum, a lower bound on the Hermitian part of $A$ can change the shift needed for the evolution and therefore the cost of recovering the physical scale. Supply a [lower bound](lchs_guide.md#declared-lower-bound) only when you have a reason it holds. Planning does not compute the full spectrum to prove it.

## Choose a construction for a larger system

| Task | Where to start |
| --- | --- |
| Keep an operator in compact form | [Pauli, band and block-encoding inputs](lchs_guide.md#compact-input-forms) |
| Match the evolution to the input | [Evolution methods and supported operators](lchs_evolution.md#branch-evolution-backends) |
| Plan a tolerance for a scalar output | [Accuracy requests and sampling](lchs_accuracy.md#accuracy-requests) |
| Locate a memory limit before compiling | <span class="section-links"><a id="planning-limits"></a><a id="quadrature-selection"></a><a id="dense-select-construction"></a><a id="product-formula-planning"></a><a id="commutator-bound-expression"></a><a id="example-at-order-two"></a><a id="pauli-pruning"></a><a id="circuit-memory-estimate"></a><a id="classical-product-formula-evaluation"></a><a id="readout"></a><a id="arrays-and-numerical-range"></a><a id="reference-work"></a></span>[Circuit memory estimates](lchs_limits.md#circuit-memory-estimate) |
| Reopen a result without repeating phase synthesis | [Saved results and cached data](lchs_guide.md#loading-a-saved-result) |
| Find the derivation for a construction | [Sources and code](lchs_guide.md#source-map) |
