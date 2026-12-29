# QFD

Use quantum filter diagonalization (QFD) when you have one reference state and want to generate trial states by time evolution. You choose a time step and integer powers of one circuit $V$. Power $p$ generates the trial state $V^p|\psi\rangle$ from the reference $|\psi\rangle$. QFD estimates the lowest energy in their span after removing nearly dependent directions.

[Plan shots](#choose-powers-and-count-shots) · [Reuse data](#check-whether-another-solve-needs-measurements) · <span class="section-links"><a id="quantum-filter-diagonalization"></a><a id="inputs-you-replace"></a><a id="the-fixed-step-and-its-powers"></a><a id="measure-h-and-s"></a><a id="exact-readout-and-shots"></a><a id="shot-budget-with-a-pilot-stage"></a><a id="circuit-depth-and-planning-limits"></a><a id="limits-on-basis-size-and-memory"></a><a id="memory-and-time-of-the-resource-estimate"></a><a id="evolve-with-fermionic-blocks-from-chemistry-integrals"></a><a id="generator-from-chemistry-integrals"></a><a id="example-for-h2"></a><a id="circuit-size-of-the-step"></a><a id="read-the-result"></a><a id="effect-of-a-small-overlap-eigenvalue"></a><a id="matrices-samples-and-diagnostics"></a><a id="save-reanalyze-and-resume"></a><a id="limits"></a><a id="source-and-code-map"></a><a id="references"></a></span>[Full QFD guide](qfd_guide.md) · [API](../api/algorithms/qfd.md)

## Compare the energy with the reference

This [Aer example](../quickstart.md#install) starts in $|00\rangle$. Replace the Pauli terms and the reference together. The rightmost character of each term acts on qubit 0.

```python
from nwqlib import Eigenproblem, plan, solve
from nwqlib.algorithms import QFD
from nwqlib.operators import ingest_pauli
from nwqlib.problems import ingest_occupation

terms = (("ZZ", .5), ("ZI", 1.), ("IZ", .7), ("XX", .3), ("XI", .2))
problem = Eigenproblem(A=ingest_pauli(terms, num_qubits=2))
method = QFD(initial_state=ingest_occupation((0, 0), num_qubits=2),
             time_step=0.5, powers=(0, 1, 2))
result = solve(problem, method=method, seed=7)
print(round(result.reference_energy, 6), round(result.eigenvalue, 6))
print(result.pencil.kept_rank)
```

```text
2.2 -1.267896
3
```

The three powers generate three independent trial states in a four-dimensional space. The energy falls by 3.467896 from the reference. Diagonalizing the full matrix gives about $-1.276968$, another 0.0091 lower. Without a reference solve, the energy decrease alone cannot tell you how far the result lies above the ground energy.

## Choose powers and count shots

Include 0 to keep the reference, and use distinct integers. A negative power applies the adjoint step. `time_step` is positive and has inverse energy units with $\hbar=1$. Changing the step or its [product formula](qfd_guide.md#the-fixed-step-and-its-powers) can change the trial space.

Each of the three states pairs with itself and with the other two. Hermitian symmetry leaves six distinct pairs. The simulator obtains their Hamiltonian and overlap entries by exact readout, without shot sampling and subject to numerical rounding. To estimate the measurement cost of the same basis, make a sampled Plan.

```python
sampled = plan(problem, method=method, shots=1000, seed=7)
print(len(sampled.experiments), sampled.measurements.requested_shots)
```

For $M$ powers and $G$ groups of qubit-wise commuting nonidentity Pauli terms, fixed sampling uses $M^2G$ settings. Here the [first-fit grouping](qfd_guide.md#measure-h-and-s) gives $\{IZ,XI\}$, $\{XX\}$ and $\{ZI,ZZ\}$. With $M=G=3$, the 27 settings at 1,000 shots each need **27,000 shots**. Planning submits none.

### Compare basis sizes before measuring

Hold the step fixed and change only the powers. This comparison uses the same Pauli groups for each Plan.

```python
for powers in ((0, 1), (0, 1, 2), (0, 1, 2, 3)):
    choice = method.revise(powers=powers)
    selected = plan(problem, method=choice, shots=1000, seed=7)
    print(powers, len(selected.experiments))
```

| Powers | Settings | Shots at 1,000 per setting |
| --- | ---: | ---: |
| 0, 1 | 12 | 12,000 |
| 0, 1, 2 | 27 | 27,000 |
| 0, 1, 2, 3 | 48 | 48,000 |

Adding the fourth state creates three new off-diagonal pairs and one diagonal pair. An off-diagonal pair needs both real and imaginary parts, so the extra work is $(3\times 2+1)\times 3=21$ settings.

For a fixed total budget, [pilot allocation](qfd_guide.md#shot-budget-with-a-pilot-stage) measures the settings twice. The pilot determines how many shots each setting gets next. Only the new main-stage measurements enter the final matrices.

## Check whether another solve needs measurements

The powers can produce nearly dependent states. Inspect the eigenvalues of their overlap matrix and try another cutoff on the same measurements.

```python
print(result.pencil.overlap_eigenvalues)
revised = result.analyze(overlap_cutoff=1e-3)
print(revised.pencil.kept_rank, revised.eigenvalue)
```

The smallest overlap eigenvalue is about 0.000198. Raising the cutoff to 0.001 leaves two directions and changes the energy to about $-1.09294$. No new circuit ran. The change comes from the direction removed by the projected solve. Compare the [overlap spectrum and energy](qfd_guide.md#effect-of-a-small-overlap-eigenvalue) before choosing the cutoff. Changing the powers requires a new Plan and measurements.

For a molecular calculation, [fermionic evolution blocks](qfd_guide.md#evolve-with-fermionic-blocks-from-chemistry-integrals) can preserve the reference particle number. QFD requires quantum execution. Check [which inputs it accepts](qfd_guide.md#inputs-you-replace) before converting a large matrix.

## Inspect the basis and its cost

| Task | Where to start |
| --- | --- |
| Check which phases and signs enter a negative power | [Step construction and powers](qfd_guide.md#the-fixed-step-and-its-powers) |
| Identify which pair needs a deeper circuit | [Depth and planning limits](qfd_guide.md#circuit-depth-and-planning-limits) |
| Build the step from molecular integrals | [Hydrogen molecule example](qfd_guide.md#example-for-h2) |
| Compare measured matrix elements and overlap noise | [Matrix and sampling diagnostics](qfd_guide.md#matrices-samples-and-diagnostics) |
| Try more cutoffs in a later session | [Save, reanalyze and resume](qfd_guide.md#save-reanalyze-and-resume) |
| Trace the equations for the projected solve | [Sources and code](qfd_guide.md#source-and-code-map) |
