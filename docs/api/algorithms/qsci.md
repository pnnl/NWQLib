# QSCI

<a id="qsci-api"></a>To estimate the lowest energy of a fermionic Hamiltonian in a fixed electron sector from determinants selected from measured occupations, use `QSCI(reference=..., preparations=...)`, quantum-selected configuration interaction, with `ActiveSpaceProblem(H=..., alpha_modes=..., beta_modes=..., n_alpha=..., n_beta=..., spin_orbitals=..., orbital_basis=...)`.

`solve(problem, method=QSCI(...), shots=...)` measures the preparations. `QSCI(...).analyze_counts(problem, acquisition=...)` analyzes counts measured elsewhere, or the `acquisition` of an earlier [Result](../../glossary.md#result), without a new measurement.

For an exactly Hermitian Hamiltonian, the returned energy is the Rayleigh quotient of the selected vector and bounds the sector ground energy from above in exact arithmetic. The default solver minimizes it over the selected determinants. The measured-space solver minimizes it over the search directions reached by the correction.

```python
from nwqlib import ActiveSpaceProblem, solve
from nwqlib.algorithms import QSCI
from nwqlib.algorithms.qsci import CountStratum, SpinStrings, occupation_counts, quartet_preparations, run_counts
```

`QSCI` also imports from `nwqlib.algorithms`. Every other object on this page imports from `nwqlib.algorithms.qsci`, with these exceptions:

- the integral-reading functions of `nwqlib.algorithms.qsci.integrals`
- the gate-list builders of `nwqlib.algorithms.qsci.quartets`
- `QSCIReconstruction`, which a QSCI [Plan](../../glossary.md#plan) holds as `plan.reconstruction`

The [QSCI guide](../../algorithms/qsci.md) explains the selection rules, the counts, the preparations and the limits.

The docstrings below call the candidates of the selection admitted determinants, as the field `MeasuredSpaceRecord.admitted` does. `QSCIPools.eligible` counts them.

`ActiveSpaceProblem` is documented with the other [Problems](../../glossary.md#problem) under [Problems and outputs](../workflow.md#scientific-inputs-and-output-quantities).

## Select and diagonalize

::: nwqlib.algorithms.qsci.method.QSCI
    options:
      heading_level: 3
      members:
        - analyze_counts

::: nwqlib.algorithms.qsci.records.SpinStrings
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.qsci.records.QSCIReconstruction
    options:
      heading_level: 3
      members: false

## Counts

::: nwqlib.algorithms.qsci.acquisition.occupation_counts
    options:
      heading_level: 3

::: nwqlib.algorithms.qsci.acquisition.run_counts
    options:
      heading_level: 3

::: nwqlib.algorithms.qsci.acquisition.CountStratum
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.qsci.acquisition.OccupationCounts
    options:
      heading_level: 3
      members:
        - outcomes
        - shots

## Preparations

::: nwqlib.algorithms.qsci.records.LogicalPreparation
    options:
      heading_level: 3
      members:
        - logical_counts

::: nwqlib.algorithms.qsci.method.quartet_preparations
    options:
      heading_level: 3

::: nwqlib.algorithms.qsci.quartets.window_operations
    options:
      heading_level: 3

::: nwqlib.algorithms.qsci.quartets.window_layers
    options:
      heading_level: 3

::: nwqlib.algorithms.qsci.quartets.bank_operations
    options:
      heading_level: 3

::: nwqlib.algorithms.qsci.quartets.circuit_of
    options:
      heading_level: 3

## Integrals

::: nwqlib.algorithms.qsci.integrals.xacc_rows
    options:
      heading_level: 3

::: nwqlib.algorithms.qsci.integrals.integral_arrays
    options:
      heading_level: 3

::: nwqlib.algorithms.qsci.integrals.rotate_integrals
    options:
      heading_level: 3

::: nwqlib.algorithms.qsci.integrals.integral_rows
    options:
      heading_level: 3

::: nwqlib.algorithms.qsci.integrals.read_uhf_fcidump
    options:
      heading_level: 3

::: nwqlib.algorithms.qsci.integrals.UHFIntegrals
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.qsci.integrals.uhf_rows
    options:
      heading_level: 3

## Read the result

::: nwqlib.algorithms.qsci.records.QSCIResult
    options:
      heading_level: 3
      members:
        - determinants
        - determinant_words
        - coefficients
        - membership
        - origins
        - origin_counts
        - returned_counts
        - recovered_outcomes
        - core_determinants
        - core_coefficients
        - acquisition

::: nwqlib.algorithms.qsci.records.QSCIStep
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.qsci.records.QSCIPools
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.qsci.records.SettingCounts
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.qsci.records.SpinPartnerCheck
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.qsci.records.RecoveryRecord
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.qsci.records.MeasuredSpaceRecord
    options:
      heading_level: 3
      members: false

## Limits

- The energy is variational for the selected determinants only and does not identify the ground state. The shots select determinants and give no confidence interval for the energy.
- Planning refuses a Problem with different numbers of alpha and beta modes. A quartet bank needs a real Hamiltonian.
- Planning checks `max_bytes` only for the action of $H$ and the projection of the reference. The analysis checks the sizes it reaches and can fail after the measurements. `run_counts` then returns the counts for `analyze_counts`.
- `solver="measured_space"` needs the `"measured"` candidates, a last cap of at most 512 and the value of one hartree in the Problem's unit.
- A circuit given as a preparation has unknown gate counts in the resource estimate. A `LogicalPreparation` has exact counts before compilation.

[Limitations and open work](../../ROADMAP.md) lists the open items. The [QSCI source map](../../algorithms/qsci.md#sources-and-code-map) gives the paper and implementing function of each step. To add a method of your own, see [Extending NWQLib](../extending.md).

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Kanno, K., Kohda, M., Imai, R., Koh, S., Mitarai, K., Mizukami, W., & Nakagawa, Y. O. (2023). Quantum-Selected Configuration Interaction: classical diagonalization of Hamiltonians in subspaces selected by quantum computers. [arXiv:2302.11320v1](https://arxiv.org/abs/2302.11320v1)
- Robledo-Moreno, J., Motta, M., Haas, H., Javadi-Abhari, A., Jurcevic, P., Kirby, W., Martiel, S., Sharma, K., Sharma, S., Shirakawa, T., Sitdikov, I., Sun, R.-Y., Sung, K. J., Takita, M., Tran, M. C., Yunoki, S., & Mezzacapo, A. (2024). Chemistry Beyond the Scale of Exact Diagonalization on a Quantum-Centric Supercomputer. [arXiv:2405.05068v3](https://arxiv.org/abs/2405.05068v3)
- Schriber, J. B., & Evangelista, F. A. (2016). An adaptive configuration interaction approach for strongly correlated electrons with tunable accuracy. [arXiv:1603.08063v1](https://arxiv.org/abs/1603.08063v1)
