# QSCI

Quantum-selected configuration interaction (QSCI) uses measured occupations to choose determinants for a classical energy calculation. The target is the lowest energy of a fermionic Hamiltonian in a sector with fixed numbers of alpha and beta electrons.

[Import counts](#import-an-existing-histogram) · [Reanalyze](#reuse-the-counts) · <span class="section-links"><a id="quantum-selected-configuration-interaction"></a><a id="analysis-paths"></a><a id="guided-ground-state"></a><a id="measure-a-state-and-select-determinants"></a><a id="analyze-counts-measured-elsewhere"></a><a id="build-the-problem-from-a-molecule"></a><a id="write-the-problem"></a><a id="prepare-the-states-to-measure"></a><a id="double-excitation-groups"></a><a id="two-window-orbital-mixing"></a><a id="reuse-a-measurement-with-different-caps"></a><a id="read-the-result"></a><a id="cost-accuracy-and-limits"></a><a id="memory-checks-and-forecast"></a><a id="string-applications"></a><a id="limits"></a><a id="save-reopen-and-reanalyze"></a><a id="recover-counts-after-an-analysis-limit"></a><a id="a-run-on-ibm-hardware"></a><a id="recorded-run-on-ibm_boston"></a><a id="sources-and-code-map"></a><a id="references"></a></span>[Full QSCI guide](qsci_guide.md) · [API](../api/algorithms/qsci.md)

| What you have | Entry point | New shots |
| --- | --- | --- |
| A real electronic Hamiltonian and paired reference | [`QSCI(reference=...)`](#measure-on-aer) | A total of at least 4 |
| Circuits in the Hamiltonian's orbitals | [`QSCI.from_preparations(...)`](qsci_guide.md#prepare-the-states-to-measure) | `shots` per entry |
| External occupation counts | [Import a histogram](#import-an-existing-histogram) | None |
| A QSCI Result | [Reuse its measurement Hamiltonian and counts](#reuse-the-counts) | None |
| Bitstrings for a Pauli Hamiltonian | <span class="section-links"><a id="pauli-hamiltonian"></a></span>[`pauli_qsci`](qsci_pauli.md) | None for supplied counts |

## Define the orbitals and electron numbers

This [Aer example](../quickstart.md#install) has two spatial orbitals of energies $-1$ and $+1$ hartree. A pair-hopping term of strength $-0.25$ hartree moves both electrons between the orbitals.

```python
from nwqlib import ActiveSpaceProblem, plan, solve
from nwqlib.algorithms import QSCI
from nwqlib.operators import ingest_fermion

terms = [(e, ((p, 1), (p, 0))) for p, e in enumerate((-1, 1, -1, 1))]
terms += [(-.25, ((1, 1), (3, 1), (2, 0), (0, 0))),
          (-.25, ((0, 1), (2, 1), (3, 0), (1, 0)))]
problem = ActiveSpaceProblem(
    H=ingest_fermion(terms, num_modes=4), alpha_modes=(0, 1),
    beta_modes=(2, 3), n_alpha=1, n_beta=1,
    spin_orbitals="restricted", orbital_basis="two orbitals", unit="Ha",
)
method = QSCI(reference=(0, 2))
```

Each coefficient multiplies a string of operators acting from right to left. `(p, 1)` creates an electron in mode `p` and `(p, 0)` removes one. The reference occupies modes 0 and 2, the alpha and beta modes of the first spatial orbital.

## Choose one source of counts

### Measure on Aer

If you already have counts, [skip to the import](#import-an-existing-histogram). With guided circuits the 64 shots are divided among the settings. The Plan records combined allocations in `selected.reconstruction.settings`.

```python
selected = plan(problem, method=method, shots=64, seed=7)
result = solve(selected)
print(round(result.eigenvalue, 6), result.plan.problem.unit.symbol)
print(result.pools.returned_shots, result.pools.sector_shots)
```

```text
-2.015564 Ha
64 64
```

All 64 returned shots have the requested electron numbers. The two paired configurations have diagonal energies $-2$ and $+2$ hartree, so their lower eigenvalue is $-\sqrt{4+0.25^2}$ hartree. In general the selected space can miss part of the ground state. The counts give no confidence interval for the ground energy.

### Import an existing histogram

Use only `problem` and `method` from the [first block](#define-the-orbitals-and-electron-numbers). This illustrative histogram uses the original orbitals. Replace the counts and mode map together. `analyze_counts` runs locally without a circuit.

```python
from nwqlib.algorithms.qsci import CountStratum, occupation_counts

setting = CountStratum(setting="pair", modes=(0, 1, 2, 3), shots=64)
data = occupation_counts(
    [setting], [{"0101": 60, "1010": 4}],
    orbital_basis=problem.orbital_basis,
)
result = method.analyze_counts(problem, acquisition=data)
print(result.eigenvalue, result.determinants)
```

Read from the right, starting at bit 0. Here `"0101"` occupies modes 0 and 2, and `"1010"` occupies 1 and 3. Both paired configurations enter the solve, giving the same energy. Counts guide selection. The projected eigensolve determines the coefficients.

## Reuse the counts

Guided preparation can rotate the orbitals. To change just the selection limits, keep the Hamiltonian in the measured orbitals together with its counts.

```python
measured = result.plan.reconstruction.measurement_problem
larger = result.plan.method.revise(caps=(32, 64, 128, 256, 512, 1024))
revised = larger.analyze_counts(measured, acquisition=result.acquisition)
print(revised.eigenvalue)
```

No new shots are needed. The energy stays the same here because both paired configurations were already present. By default the last cap limits core and external determinants separately. Check the [memory forecast](qsci_guide.md#memory-checks-and-forecast) before raising it. Dense matrix storage grows quadratically with dimension.

If measurement finished but analysis ran out of memory, [export counts from the Run](qsci_guide.md#recover-counts-after-an-analysis-limit) before starting another job. For a larger basis, compare `result.dimension`, the number of determinants returned, with `result.enrichment.trial_dimension` when enrichment is active. The corrected state can occupy many determinants while contributing just one independent direction.

## Choose inputs and interpret the energy

| Task | Where to start |
| --- | --- |
| Start with a molecular geometry | [Build the active space and reference](qsci_guide.md#build-the-problem-from-a-molecule) |
| Replace the guided preparation with your circuit | [Map circuit qubits to modes](qsci_guide.md#prepare-the-states-to-measure) |
| Compare different solvers on the same occupations | [Four analysis choices](qsci_guide.md#analysis-paths) |
| Understand why an unmeasured determinant can enter | <span class="section-links"><a id="selection"></a><a id="candidate-rules-and-spin-partners"></a><a id="measured-space-correction"></a><a id="measured-space-assembly"></a><a id="frontier-enrichment"></a><a id="configuration-recovery"></a></span>[Selection and spin partners](qsci_selection.md#candidate-rules-and-spin-partners) |
| Inspect which determinants carry weight | [Labels, coefficients and returned counts](qsci_guide.md#read-the-result) |
| Trace the selection and correction formulas | [Sources and code](qsci_guide.md#sources-and-code-map) |
