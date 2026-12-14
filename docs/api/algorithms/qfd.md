# QFD

<a id="qfd-api"></a>Use `Eigenproblem(A=...)` with `QFD(initial_state=..., time_step=..., powers=...)` to estimate the smallest eigenvalue of A in a basis of time-evolved states $V^p|\psi\rangle$. Here $\psi$ is your reference state, $V$ is one fixed product-formula step, by default of the nonidentity Pauli terms of A, and $p$ runs over the integer powers you choose. The result reports the lowest projected Ritz value, the energy of the reference state, and the reference energy minus the Ritz value. The Ritz value does not certify the full-space ground energy.

```python
from nwqlib import Eigenproblem, solve
from nwqlib.algorithms import QFD
from nwqlib.algorithms.qfd import chemistry_evolution_terms
```

Every object on this page imports from `nwqlib.algorithms.qfd`, and `QFD` also imports from `nwqlib.algorithms`.

`QFD`, quantum filter diagonalization, solves the Hamiltonian pencil of [Parrish and McMahon (2019)](https://arxiv.org/abs/1909.08925v1), Sec. II.C, Eqs. (5)–(8), with the states of one fixed product-formula step in place of exact time evolution. It obtains the projected matrices H and S as `FixedGCIM` does, from joint states of an ancilla and the system. The [GCiM and ADAPT](gcim.md) page therefore documents the objects that the two methods share: `PencilAcquisition`, `PencilSampling`, `ShotAllocation`, `ProjectedPencil` and the matrix-element records that `QFDResult` holds.

## Solve in a basis of evolved states

::: nwqlib.algorithms.qfd.method.QFD
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.qfd.records.QFDResult
    options:
      heading_level: 3
      members:
        - analyze
        - overlap_noise

::: nwqlib.algorithms.qfd.records.QFDReconstruction
    options:
      heading_level: 3
      members:
        - evolution_rows

## Evolve with a generator from chemistry integrals

With `evolution="fermionic_blocks"`, `QFD` builds $V$ from an explicit fermionic generator B, one complete number-conserving Hermitian block of ladder terms at a time, so every basis state from an occupation reference keeps its particle number. H, S and the energies remain those of A.

`chemistry_evolution_terms` takes the data from `build_gcim_chemistry_problem` and returns B, built from its integrals, with a `QFDEvolutionDiagnostics` record of how B was derived. When this record is passed to `QFD` as `evolution_diagnostics`, it is saved with the [Method](../../glossary.md#method).

B and the Hamiltonian A of the same data can differ, and the [Plan](../../glossary.md#plan) states upper bounds on their distance.

::: nwqlib.algorithms.qfd.chemistry.chemistry_evolution_terms
    options:
      heading_level: 3

::: nwqlib.algorithms.qfd.records.QFDEvolutionDiagnostics
    options:
      heading_level: 3
      members: false
      show_bases: false

## See also

`solve` calls the `plan` hook and the other hooks of a Method. [Extending NWQLib](../extending.md) describes them.

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Parrish, R. M., & McMahon, P. L. (2019). Quantum Filter Diagonalization: Quantum Eigendecomposition without Full Quantum Phase Estimation. [arXiv:1909.08925v1](https://arxiv.org/abs/1909.08925v1)
