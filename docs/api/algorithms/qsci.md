# QSCI

<a id="qsci-api"></a>Quantum-selected configuration interaction (QSCI) estimates the lowest energy of an active-space Hamiltonian in a fixed electron sector. Give `solve` the `ActiveSpaceProblem`, `method=QSCI(reference=...)` and a total shot budget.

With a paired reference and a real Hamiltonian written as scalar and creation-first one- and two-body terms, QSCI chooses the measurement orbitals and circuits. Pass `optimize_orbitals=False` to `QSCI` to keep the input orbitals. `plan.reconstruction.measurement_problem` holds the Hamiltonian in the measurement basis and `plan.reconstruction.guided_preparations` lists all generated circuits. Each entry of `plan.reconstruction.settings` identifies a measurement and its `guided_shots` lists the allocations combined into that measurement. The [ground-energy example](../../algorithms/qsci_guide.md#guided-ground-state) shows how to read the result.

For your own circuits, use `method=QSCI.from_preparations(preparations, reference=...)` and pass `shots` per setting to `solve`. For existing counts, call `QSCI(reference=...).analyze_counts(measurement_problem, acquisition=...)` with the Hamiltonian in the orbitals of the counts.

For an exactly Hermitian Hamiltonian, the returned energy is the Rayleigh quotient of the selected vector and bounds the sector ground energy from above in exact arithmetic. All three entry points default to `candidates="spin_strings", solver="measured_space"`. To allow unseen spin strings in the final Ritz solve, use `candidates="unrestricted_frontier"`. To return the measured-space correction alone, use `candidates="measured"`. The [four analysis paths](../../algorithms/qsci_guide.md#analysis-paths) compare these choices with nested ACI and identify the final trial space for each.

```python
from nwqlib import ActiveSpaceProblem, solve
from nwqlib.algorithms import QSCI
from nwqlib.algorithms.qsci import CountStratum, SpinStrings, occupation_counts, quartet_preparations, run_counts
```

`QSCI` also imports from `nwqlib.algorithms`. Every other object on this page imports from `nwqlib.algorithms.qsci`, with these exceptions:

- the integral-reading functions of `nwqlib.algorithms.qsci.integrals`
- the gate-list builders of `nwqlib.algorithms.qsci.quartets`
- `QSCIReconstruction`, which a QSCI [Plan](../../glossary.md#plan) holds as `plan.reconstruction`
- `QSCISetting`, which describes one measurement in `plan.reconstruction.settings`

The [QSCI guide](../../algorithms/qsci_guide.md) explains the selection rules, the counts, the preparations and the limits.

For measured-space correction, the default `assembly="strings"` applies the ladder strings of the Hamiltonian. To construct the same sparse matrix from shared occupations, choose `assembly="residue"` for up to 64 modes with creation-first one- and two-body terms and an optional scalar. Both compute the same matrix elements in exact arithmetic. The [assembly guide](../../algorithms/qsci_selection.md#measured-space-assembly) describes both constructions and their input requirements.

`MeasuredSpaceRecord.assembly` identifies the construction used. `MeasuredSpaceRecord.admitted` counts the determinants in the measured-space correction. With spin strings, `QSCIPools.eligible` counts all products of the two half-sets. `QSCIResult.dimension` counts the explicit determinants of the returned vector.

`ActiveSpaceProblem` is documented with the other [Problems](../../glossary.md#problem) under [Problems and outputs](../workflow.md#scientific-inputs-and-output-quantities).

## Select and diagonalize

::: nwqlib.algorithms.qsci.method.QSCI
    options:
      heading_level: 3
      members:
        - from_preparations
        - analyze_counts

::: nwqlib.algorithms.qsci.records.SpinStrings
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.qsci.records.QSCIReconstruction
    options:
      heading_level: 3
      members: false

::: nwqlib.algorithms.qsci.records.QSCISetting
    options:
      heading_level: 3
      members: false

## Pauli Hamiltonians

For a Pauli sum and computational-basis bitstrings, use the [Pauli example](../../algorithms/qsci_pauli.md#pauli-hamiltonian). The function accepts every Hamming weight.

::: nwqlib.algorithms.qsci.pauli.pauli_qsci
    options:
      heading_level: 3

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

::: nwqlib.algorithms.qsci.quartets.excitation_operations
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

::: nwqlib.algorithms.qsci.records.FrontierEnrichment
    options:
      heading_level: 3
      members:
        - trial_dimension

## Limits

- The energy is variational for the selected determinants only and does not identify the ground state. The shots select determinants and give no confidence interval for the energy.
- Planning refuses a Problem with different numbers of alpha and beta modes. An excitation group needs a real Hamiltonian.
- Planning checks `max_bytes` for the action of $H$ and the projection of the reference. Constructing the guided preparations also checks the dense orbital rotation when requested and the workspaces for scoring substitutions. The analysis checks the sizes it reaches and can fail after the measurements. `run_counts` then returns the counts for `analyze_counts`.
- `solver="measured_space"` requires the value of one hartree in the Problem's unit. The last entry in `caps` limits the core size. With either [enrichment rule](../../algorithms/qsci_selection.md#frontier-enrichment), it also limits the number of additional determinants in the final trial.
- A circuit given as a preparation has unknown gate counts in the resource estimate. A `LogicalPreparation` has exact counts before compilation.

[Limitations and open work](../../ROADMAP.md) lists the open items. The [QSCI source map](../../algorithms/qsci_guide.md#sources-and-code-map) gives the paper and implementing function of each step. To add a method of your own, see [Extending NWQLib](../extending.md).

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Kanno, K., Kohda, M., Imai, R., Koh, S., Mitarai, K., Mizukami, W., & Nakagawa, Y. O. (2023). Quantum-Selected Configuration Interaction: classical diagonalization of Hamiltonians in subspaces selected by quantum computers. [arXiv:2302.11320v1](https://arxiv.org/abs/2302.11320v1)
- Robledo-Moreno, J., Motta, M., Haas, H., Javadi-Abhari, A., Jurcevic, P., Kirby, W., Martiel, S., Sharma, K., Sharma, S., Shirakawa, T., Sitdikov, I., Sun, R.-Y., Sung, K. J., Takita, M., Tran, M. C., Yunoki, S., & Mezzacapo, A. (2024). Chemistry Beyond the Scale of Exact Diagonalization on a Quantum-Centric Supercomputer. [arXiv:2405.05068v3](https://arxiv.org/abs/2405.05068v3)
- Schriber, J. B., & Evangelista, F. A. (2016). An adaptive configuration interaction approach for strongly correlated electrons with tunable accuracy. [arXiv:1603.08063v1](https://arxiv.org/abs/1603.08063v1)
