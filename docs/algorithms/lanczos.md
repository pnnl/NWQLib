# Chebyshev Lanczos

Start with a Hermitian operator $H$ and one state you can prepare. `Lanczos` builds trial directions by applying Chebyshev polynomials of a shifted and scaled $H$ to that state. It estimates the lowest energy in the directions that survive the overlap cutoff.

[Diagnose a low rank](#decide-what-to-change) · [Plan shots](#estimate-the-work) · <span class="section-links"><a id="execution-and-readout"></a><a id="choose-input-access-and-understand-its-cost"></a><a id="read-the-result"></a><a id="continue-from-the-same-observations"></a><a id="if-the-energy-looks-wrong"></a><a id="gram-noise-and-the-confidence-cutoff"></a><a id="allocate-shots-by-sensitivity"></a><a id="allocation-rule-and-its-limits"></a><a id="saved-state-and-resume"></a><a id="check-a-result"></a><a id="comparing-trajectory-and-separately-prepared-moments"></a><a id="scalar-readout-error-of-one-moment"></a><a id="limits"></a><a id="numerical-scope-and-planning-limits"></a><a id="spectral-enclosure-and-affine-frame"></a><a id="product-and-byte-limits"></a><a id="source-and-code-map"></a><a id="references"></a></span>[Full Lanczos guide](lanczos_guide.md) · [API](../api/algorithms/lanczos.md)

## Solve and check the rank

This [local Aer example](../quickstart.md#install) requests two directions. Replace `A` and `initial_state` together. Set `krylov_dimension` at most equal to the dimension of the original matrix.

```python
from nwqlib import Eigenproblem, plan, solve
from nwqlib.algorithms import Lanczos

problem = Eigenproblem(A=[[1.5, -1], [-1, .5]])
method = Lanczos(initial_state=[1, 0], krylov_dimension=2)
result = solve(problem, method=method, seed=7)
print(round(result.eigenvalue, 6), result.kept_rank)
```

```text
-0.118034 2
```

The matrix has eigenvalues $1\pm\sqrt{5}/2$. Both trial directions survive, so they span this two-dimensional problem and the lower value is the ground energy.

A requested dimension of two alone cannot establish this. For $H=\operatorname{diag}(0,1)$ starting in $(0,1)$, every polynomial of $H$ leaves the state in the second direction. The only reachable energy is 1 even though the ground energy is 0.

## Decide what to change

| Observation | What to check |
| --- | --- |
| `kept_rank` falls below `krylov_dimension` | Compare `result.overlap_spectrum` with `result.cutoff`. Nearly dependent directions can be removed. |
| Increasing the dimension raises the energy | The subspaces left after thresholding need not be nested. [Check the trial state and scaling](lanczos_guide.md#if-the-energy-looks-wrong). |
| The answer changes with the shot count | Compare the [Gram matrix noise and cutoff](lanczos_guide.md#gram-noise-and-the-confidence-cutoff) before attributing the change to the physics. |

The Gram matrix contains the inner products between the trial vectors. An eigenvalue close to zero corresponds to a combination of those vectors with very small squared norm. Normalizing that combination can magnify errors in the measured moments. The solve drops directions at or below the cutoff before computing the energy.

To test only the cutoff, reuse the moments. This performs a new projected solve without running a circuit.

```python
revised = result.analyze(overlap_cutoff=1e-9)
print(revised.eigenvalue, revised.kept_rank)
```

For this example the cutoff of `1e-9` leaves both directions and the same energy. Check `revised.kept_rank` first when interpreting a change.

## Estimate the work

For a requested Krylov dimension $m$, the full calculation uses moments through degree $2m-1$. By default Aer uses exact readout without shot sampling, subject to numerical rounding. It can obtain the moments along one simulated trajectory with $m-1$ walk steps.

With `shots=N`, each measured setting takes $N$ shots. To set one budget across a pilot and a main stage, use [`SensitivitySampling`](lanczos_guide.md#allocate-shots-by-sensitivity) and omit `shots`. For example, compare two ways of spending 1,500 shots without executing either Plan.

```python
from nwqlib.algorithms.lanczos import SensitivitySampling

fixed = plan(problem, method=method, shots=500, seed=7)
allocation = SensitivitySampling(total_shots=1500, pilot_fraction=.2)
adaptive = plan(problem, method=method.revise(sampling=allocation), seed=7)
for request in (fixed, adaptive):
    print(request.measurements.requested_shots)
    print(request.measurements.visits)
```

For this two-dimensional trial space the zeroth moment is known. Degrees 1, 2 and 3 need measurements. The fixed allocation uses three visits of 500 shots. The second Plan measures the same three settings twice, spending 300 shots on the pilot and 1,200 on the main stage. Equal shot totals can therefore require different numbers of circuit preparations.

## Compare two calculations fairly

Keep the initial state fixed when comparing dimensions. If omitted, it can be drawn at planning time. Check `result.plan.reconstruction.center` and `alpha` as well. They specify the shift and scale used to map the operator spectrum to $[-1,1]$ before evaluating the Chebyshev polynomials.

To check how the circuit obtained the moments, evaluate them by a classical recurrence with the same Method.

```python
classical = solve(problem, method=method, execution="classical", seed=7)
print(classical.eigenvalue, classical.kept_rank)
```

Both paths should give the two-dimensional answer above to rounding precision. They share the projected solve, so this comparison checks how the moments were obtained. The analytic eigenvalues supply an independent check of the final energy.

For sparse input, `execution="classical"` keeps the original representation. Quantum conversion of a sparse matrix requires [explicit conversion to Pauli terms](lanczos_guide.md#choose-input-access-and-understand-its-cost). If you already have several trial states, [GCiM](gcim.md) can use them directly.

## Inspect a larger calculation

| Task | Where to start |
| --- | --- |
| Choose a matrix representation or a symmetry sector | [Accepted inputs and conversion costs](lanczos_guide.md#choose-input-access-and-understand-its-cost) |
| Check that the backend can read several moments in one simulation | [Readout requirements](lanczos_guide.md#execution-and-readout) |
| Understand the choice of shots after the pilot | [Allocation and fallback rules](lanczos_guide.md#allocation-rule-and-its-limits) |
| Resume between measurement stages | [Saved pilot data and continuation](lanczos_guide.md#saved-state-and-resume) |
| Compare moments with a reference calculation | [Verification options](lanczos_guide.md#check-a-result) |
| Trace the moment and projection formulas | [Sources and code](lanczos_guide.md#source-and-code-map) |
