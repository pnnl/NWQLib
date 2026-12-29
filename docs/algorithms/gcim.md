# GCiM

The generator-coordinate-inspired method (GCiM) estimates the lowest energy in a space of trial states. Use `FixedGCIM` if you can supply the states. Use <span class="section-links"><a id="adaptive-generator-coordinates"></a><a id="defaults-and-stopping"></a><a id="flat-counter-stopping-rule"></a><a id="energy-thresholds-and-units"></a><a id="change-of-energy-unit-or-offset"></a><a id="pauli-coefficient-cutoff"></a><a id="generator-pools"></a><a id="bounded-ritz-growth"></a><a id="basis-chains-and-rounds"></a><a id="score-of-an-extension"></a><a id="sampled-eligibility-rule"></a><a id="repeated-generators"></a><a id="cost-of-a-round"></a><a id="cx-count-limit"></a><a id="stop-reasons"></a><a id="recorded-fields"></a><a id="unsupported-combinations"></a><a id="run-limits-and-resume"></a><a id="optional-product-state-optimization"></a><a id="continue-and-reanalyze"></a><a id="verify-an-adapt-result"></a><a id="cost-of-verification"></a></span>[`ADAPT`](gcim_adapt.md) if you have a reference state and a pool of generators from which to grow the basis.

[Grow a basis](#grow-the-basis-from-one-state) · [Plan shots](#count-the-work) · <span class="section-links"><a id="gcim-and-adapt"></a><a id="matrix-access-and-repeated-basis-inputs"></a><a id="inspect-numerical-diagnostics-and-error-bounds"></a><a id="sampled-ritz-enclosure-diagnostic"></a><a id="error-bounds-and-assessment"></a><a id="overlap-noise"></a><a id="how-the-size-is-computed"></a><a id="fields-of-the-estimate"></a><a id="scope-of-the-estimate"></a><a id="choose-the-measurement-and-the-basis"></a><a id="chemistry-inputs-and-reference-energies"></a><a id="measured-evidence"></a><a id="limits"></a><a id="numerical-scope-and-planning-limits"></a><a id="adapt-queries"></a><a id="commutator-table"></a><a id="resource-estimates-of-a-query"></a><a id="source-and-code-map"></a><a id="references"></a></span>[Full GCiM guide](gcim_guide.md) · [API](../api/algorithms/gcim.md)

## Solve with two trial states

This [local Aer example](../quickstart.md#install) supplies two nonorthogonal states for a one-qubit Hamiltonian. Each entry in `basis` is one state in the coordinates of `A`. NWQLib normalizes each state.

```python
from nwqlib import Eigenproblem, plan, solve
from nwqlib.algorithms import FixedGCIM

problem = Eigenproblem(A=[[1, 0], [0, -1]])
method = FixedGCIM(basis=([1, 1], [1, 1j]))
result = solve(problem, method=method, seed=7)
print(round(result.eigenvalue, 6), result.pencil.kept_rank)
```

```text
-1.0 2
```

The two states span the entire space. Their energy minimum is therefore the smallest eigenvalue of `A`, $-1$. In a larger problem the answer can miss the ground state even if every supplied direction survives.

## Decide whether to change the basis

For normalized states $\phi_i$, NWQLib obtains the projected Hamiltonian $H_{ij}=\langle\phi_i|A|\phi_j\rangle$ and overlap $S_{ij}=\langle\phi_i|\phi_j\rangle$. Solving $Hf=ESf$ gives the energy $E$ and the coefficients $f$ of the state in the trial basis. The solve uses only the directions whose overlap eigenvalues exceed `overlap_cutoff`. The default cutoff is `1e-12`.

Inspect the overlap spectrum and vary the cutoff on the same data. This step requires no new measurements.

```python
print(result.pencil.overlap_eigenvalues)
revised = result.analyze(overlap_cutoff=1e-6)
print(revised.eigenvalue, revised.pencil.kept_rank)
```

The overlap eigenvalues here are about 0.293 and 1.707. Both are above either cutoff, so the rank remains two and the energy stays at $-1$ to rounding precision. If the rank or energy changes substantially, compare the small eigenvalues with the [estimated overlap noise](gcim_guide.md#overlap-noise) for sampled data. The [basis and measurement examples](gcim_guide.md#choose-the-measurement-and-the-basis) separate changing the trial space from changing how you measure it.

## Grow the basis from one state

For the same operator, start with the equal superposition and one anti-Hermitian generator $iY$, where $Y$ is the Pauli matrix. The default adaptive method ranks generators by the absolute expectation of their commutator with the Hamiltonian on the current product state.

```python
from nwqlib.algorithms import ADAPT
from nwqlib.operators import ingest_pauli

pool = (ingest_pauli((("Y", 1j),), num_qubits=1),)
adaptive = ADAPT(initial_state=[1, 1], pool=pool)
grown = solve(problem, method=adaptive, seed=7)
print(grown.selected, grown.stop_reason, round(grown.eigenvalue, 6))
```

```text
(0,) pool_exhausted -1.0
```

For $A=Z$, the commutator $[Z,iY]=2X$ has expectation 2 on the normalized starting state. Selecting generator 0 supplies a second direction. Here the basis spans the whole space. In general `pool_exhausted` says only that the method has used the available generators.

With [bounded Ritz growth](gcim_adapt.md#bounded-ritz-growth), the score instead measures the energy gain of extending the current projected state. This choice changes which states enter the basis.

## Count the work

For a complete set of matrix elements on $b$ fixed basis states, the simulator uses $b(b+1)/2$ pair preparations with exact readout, without shot sampling and subject to numerical rounding. The fixed-basis example needs three pairs, two diagonal and one off-diagonal. Hermitian symmetry supplies the other off-diagonal entries by complex conjugation.

With $G$ nonempty groups of qubit-wise commuting Pauli terms, grouped measurement uses $b^2G$ settings for complex matrix elements or $b(b+1)G/2$ for real-only measurement. Multiply by `shots` for a fixed allocation. <span class="section-links"><a id="how-matrix-elements-are-obtained"></a><a id="adapt-joint-states-that-control-only-the-reference"></a><a id="adapt-pools-that-allow-controlling-only-the-reference"></a><a id="sampled-real-only"></a><a id="identity-offset-in-the-projected-solve"></a><a id="number-of-circuits-and-shots"></a><a id="pilot-and-main-shot-allocation"></a><a id="how-the-shot-budget-is-divided"></a><a id="fallback-to-uniform-shots"></a><a id="what-the-result-records"></a><a id="accuracy-of-the-allocation"></a><a id="planning-checks-for-fixedgcim-and-qfd"></a><a id="pilot-and-main-stages-in-adapt"></a><a id="planning-checks-for-adapt"></a><a id="when-the-overlap-matrix-is-refused"></a></span>[Pilot allocation](gcim_measurements.md#pilot-and-main-shot-allocation) instead distributes a total budget.

For a fixed basis you can inspect that total before committing shots. With the complex pair above and one group, 250 shots at each of four settings cost 1,000 shots.

```python
sampled = plan(problem, method=method, shots=250, seed=7)
print(sampled.measurements.requested_shots)
```

With ADAPT, later states depend on previous measurements. Check [growth and stopping](gcim_adapt.md#defaults-and-stopping) and the [separate final measurement budget](gcim_measurements.md#pilot-and-main-stages-in-adapt). For molecular inputs, [build the Hamiltonian and reference together](gcim_guide.md#chemistry-inputs-and-reference-energies).

## Choose the next calculation

| Task | Where to start |
| --- | --- |
| Supply a sparse matrix or a compact Pauli sum | [Matrix access and conversion limits](gcim_guide.md#matrix-access-and-repeated-basis-inputs) |
| Determine when imaginary parts can be omitted | [Conditions for real-only measurement](gcim_measurements.md#sampled-real-only) |
| Choose a generator pool for ADAPT | [Supported generators](gcim_adapt.md#generator-pools) |
| Investigate an energy outside the expected range | [Sampled Ritz diagnostic](gcim_guide.md#sampled-ritz-enclosure-diagnostic) |
| Interpret a small residual | [Projected residual and backward error](gcim_guide.md#inspect-numerical-diagnostics-and-error-bounds) |
| Continue a partially measured basis | [ADAPT continuation and reanalysis](gcim_adapt.md#continue-and-reanalyze) |
| Find the implementation of a matrix element or selection rule | [Sources and code](gcim_guide.md#source-and-code-map) |
