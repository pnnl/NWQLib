# Extending NWQLib

This page lists the classes and functions for adding a method:

- the `Method` base class and its hooks
- the checker and registry for a new method
- the `Program`, NWQLib's description of a circuit as named steps
- the blocks a Program calls
- the readouts a Program requests
- the hooks that save a method's data

[Add a Method](../algorithm_protocol.md) states every requirement of a [Method](../glossary.md#method), and [Run your own circuit](../own_circuit.md) shows how to build the smallest Method step by step.

```python
from nwqlib.algorithms import ApplicabilityError, ResourceLimitError
from nwqlib.algorithms.protocol import AlgorithmDescriptor, Method
from nwqlib.algorithms.authoring import MethodCase, check_method
from nwqlib.blocks import SelectedConstruction, lower_qiskit, select_preparation
from nwqlib.ir import (
    Allocate, BlockCall, Definition, Measure, Program, Register, Sequence,
)
```

The entries on this page import from these modules:

- the Program records and expressions from `nwqlib.ir`
- the block functions and records from `nwqlib.blocks`
- `Experiment`, `ObservationSpec`, `ReadoutDetails`, `ObservationPoint`, `ObservableEstimateSpec`, `ReductionContext`, `Reducer`, `registered_reducer`, `Realization` and `RandomStreams` from `nwqlib.core.planning`
- `PreparedHandle`, `ObservationChunk`, `Histogram`, `PreparedArtifact` and `ReducedValues` from `nwqlib.execution`
- `AmplitudeReadout` from `nwqlib.amplitudes`
- `InputRef` from `nwqlib.core.records`
- `FixedCircuitArchive`, `MethodCase` and `check_method` from `nwqlib.algorithms.authoring`
- the registry entries from `nwqlib.algorithms.registry`

A new Method provides a `case()` function that returns a `MethodCase`, and `check_method` runs it.

For example, the reference Hadamard Method lives in the repository's test suite, `tests/_hadamard_method.py`, and is not part of the installed package. In a source checkout with `tests/` on the import path, its case passes the check:

```python
from nwqlib.algorithms.authoring import check_method
from _hadamard_method import case

report = check_method(case())
print(report["status"], report["method"])
# CONFORMANT example.hadamard_pauli_expectation
```

From a shell, `python -m nwqlib check-method my_methods:case` runs the same check on the `case()` of your module `my_methods`.

| Task | Entries |
| --- | --- |
| Write the Method class | [`Method`](#nwqlib.algorithms.protocol.Method), [`AlgorithmDescriptor`](#nwqlib.algorithms.protocol.AlgorithmDescriptor), [`ApplicabilityError`](#nwqlib.algorithms.protocol.ApplicabilityError), [`ResourceLimitError`](#nwqlib._limits.ResourceLimitError) |
| State the shots that a run of your Plan requests | [`Method.measurements`](#nwqlib.algorithms.protocol.Method.measurements), [`measurement_count`](#nwqlib.resources.records.measurement_count) |
| Tie a [Plan](../glossary.md#plan) and a [Result](../glossary.md#result) to their inputs and data | [`Plan._bind`](#nwqlib.core.planning.Plan._bind), [`Result._attach`](#nwqlib.core.analysis.Result._attach), [`Result.validate_plan`](#nwqlib.core.analysis.Result.validate_plan) |
| Inspect a prepared circuit and its resources | [`PreparedHandle`](#nwqlib._prepared_execution.PreparedHandle) |
| Check a Method against its case | [`MethodCase`](#nwqlib.algorithms.authoring.MethodCase), [`check_method`](#nwqlib.algorithms.authoring.check_method) |
| Register a Method and resolve it by name | [`Registration`](#nwqlib.algorithms.registry.Registration), [`AlgorithmRegistry`](#nwqlib.algorithms.registry.AlgorithmRegistry), [`direct_method`](#nwqlib.algorithms.registry.direct_method) |
| Describe the circuit as a Program | [`Program`](#nwqlib.ir.records.Program), [registers and block signatures](#registers-values-and-block-signatures), [nodes](#nodes) |
| Give a Program named parameters and expressions | [`Parameter`](#nwqlib.ir.expressions.Parameter), [`Expression`](#nwqlib.ir.expressions.Expression) |
| Make the blocks a Program calls and build the Qiskit circuit | [`select_preparation`](#nwqlib.blocks.selection.select_preparation), [`transform_block`](#nwqlib.blocks.selection.transform_block), [`SelectedConstruction`](#nwqlib.blocks.records.SelectedConstruction), [`lower_qiskit`](#nwqlib.blocks.lowering.lower_qiskit) |
| Request readouts and read the observations | [`Experiment`](#nwqlib.core.planning.Experiment), [`ObservationSpec`](#nwqlib.core.planning.ObservationSpec), [`ObservationChunk`](#nwqlib.execution.ObservationChunk), [`Histogram`](#nwqlib.execution.Histogram) |
| Save and reload a Method's data | [`FixedCircuitArchive`](#nwqlib.algorithms.authoring.FixedCircuitArchive), [`ArchiveFiles`](#nwqlib._choice_archive.ArchiveFiles), [`write_blocks`](#nwqlib.blocks._archive.write_blocks), [`read_blocks`](#nwqlib.blocks._archive.read_blocks) |

## Implement a method

Subclass `Method`, give it a `descriptor`, and implement its `plan` and `analyze` hooks. The other hooks have defaults.

Plan and Result have four protected hooks that a Method's code calls or overrides: `Plan._bind`, `Result._attach`, `Result._validate_common_plan` and `Result._summary_lines`. These four hooks keep each input and its data tied to the Plan and run no extra computation. [Supported protected extension hooks](../algorithm_protocol.md#supported-protected-extension-hooks) states what each must do.

A Method's Result type overrides `validate_plan`, and a new [Problem](../glossary.md#problem) type defines `default_output`.

::: nwqlib.algorithms.protocol.Method
    options:
      heading_level: 3
      show_bases: false
      members:
        - options
        - plan
        - analyze
        - prepare
        - prepare_all_refusal
        - has_row_templates
        - row_templates
        - query_catalog_reason
        - measurements
        - execute
        - error_model
        - verify
        - recover_analysis
        - before_submit
        - validate_point
        - specialize_experiment
        - selected_kernels

::: nwqlib.algorithms.protocol.AlgorithmDescriptor
    options:
      heading_level: 3

::: nwqlib.resources.records.measurement_count
    options:
      heading_level: 3
      show_root_full_path: true

::: nwqlib.algorithms.protocol.RowTemplate
    options:
      heading_level: 3

::: nwqlib.core.planning.StaticPoint
    options:
      heading_level: 3

::: nwqlib.algorithms.protocol.ApplicabilityError
    options:
      heading_level: 3

::: nwqlib._limits.ResourceLimitError
    options:
      heading_level: 3

::: nwqlib.core.planning.RandomStreams
    options:
      heading_level: 3
      members: false

::: nwqlib.problems.records.ProblemRecord.default_output
    options:
      heading_level: 3
      show_root_full_path: true

::: nwqlib.core.planning.Plan._bind
    options:
      heading_level: 3
      show_root_full_path: true

::: nwqlib.core.planning.Plan.resolve
    options:
      heading_level: 3
      show_root_full_path: true

::: nwqlib.core.planning.Realization
    options:
      heading_level: 3
      members: false

::: nwqlib.core.analysis.Result._attach
    options:
      heading_level: 3
      show_root_full_path: true

::: nwqlib.core.analysis.Result.validate_plan
    options:
      heading_level: 3
      show_root_full_path: true

::: nwqlib.core.analysis.Result._validate_common_plan
    options:
      heading_level: 3
      show_root_full_path: true

::: nwqlib.core.analysis.Result._summary_lines
    options:
      heading_level: 3
      show_root_full_path: true

Submit a prepared circuit in the Run that prepared or restored it. The same rule applies to each member of a batch. See [Settings submitted directly](../run_archives.md#settings-submitted-directly).

::: nwqlib._prepared_execution.PreparedHandle
    options:
      heading_level: 3
      members:
        - inspect_circuit
        - inspect_resources

## Check and register a method

::: nwqlib.algorithms.authoring.MethodCase
    options:
      heading_level: 3

::: nwqlib.algorithms.authoring.check_method
    options:
      heading_level: 3

::: nwqlib.algorithms.registry.Registration
    options:
      heading_level: 3

::: nwqlib.algorithms.registry.AlgorithmRegistry
    options:
      heading_level: 3
      members:
        - discover
        - resolve

::: nwqlib.algorithms.registry.builtin_registrations
    options:
      heading_level: 3

::: nwqlib.algorithms.registry.third_party_registrations
    options:
      heading_level: 3

::: nwqlib.algorithms.registry.direct_method
    options:
      heading_level: 3

::: nwqlib.algorithms.registry.options_schema
    options:
      heading_level: 3

## Describe a circuit as a Program

A `Program` lists named nodes: register allocation, block calls, measurements, repeats and their order. It is checked when it is built. [Describe a circuit as a Program](../ir.md) explains the nodes, and [Program checks](../development/program_checks.md) states the rules of that check.

::: nwqlib.ir.records.Program
    options:
      heading_level: 3
      members:
        - check_readiness
        - bind
        - select_experiment
        - iter_definitions

::: nwqlib.ir.records.Definition
    options:
      heading_level: 3
      members: false

::: nwqlib.ir.records.Readiness
    options:
      heading_level: 3
      members:
        - ready
        - require_ready

::: nwqlib.ir.expressions.AdmissionLimits
    options:
      heading_level: 3
      members: false

### Registers, values and block signatures

::: nwqlib.ir.records.Register
    options:
      heading_level: 4
      members: false

::: nwqlib.ir.records.ClassicalValue
    options:
      heading_level: 4
      members: false

::: nwqlib.ir.records.BlockSignature
    options:
      heading_level: 4
      members: false

::: nwqlib.ir.records.QuantumPort
    options:
      heading_level: 4
      members: false

### Nodes

::: nwqlib.ir.records.Sequence
    options:
      heading_level: 4
      members: false

::: nwqlib.ir.records.Parallel
    options:
      heading_level: 4
      members: false

::: nwqlib.ir.records.Repeat
    options:
      heading_level: 4
      members: false

::: nwqlib.ir.records.BlockCall
    options:
      heading_level: 4
      members: false

::: nwqlib.ir.records.PortMap
    options:
      heading_level: 4
      members: false

::: nwqlib.ir.records.Argument
    options:
      heading_level: 4
      members: false

::: nwqlib.ir.records.Allocate
    options:
      heading_level: 4
      members: false

::: nwqlib.ir.records.Release
    options:
      heading_level: 4
      members: false

::: nwqlib.ir.records.Measure
    options:
      heading_level: 4
      members: false

::: nwqlib.ir.records.Reset
    options:
      heading_level: 4
      members: false

::: nwqlib.ir.records.CoherentRegion
    options:
      heading_level: 4
      members: false

::: nwqlib.ir.records.StateClaim
    options:
      heading_level: 4
      members: false

::: nwqlib.ir.records.Branch
    options:
      heading_level: 4
      members: false

::: nwqlib.ir.records.ClassicalStage
    options:
      heading_level: 4
      members: false

::: nwqlib.ir.records.AdaptiveLoop
    options:
      heading_level: 4
      members: false

::: nwqlib.ir.records.MeasurementBatch
    options:
      heading_level: 4
      members: false

::: nwqlib.ir.records.Setting
    options:
      heading_level: 4
      members: false

::: nwqlib.ir.records.RangeAxis
    options:
      heading_level: 4
      members: false

::: nwqlib.ir.records.MetadataRef
    options:
      heading_level: 4
      members: false

### Parameters and expressions

::: nwqlib.ir.expressions.Parameter
    options:
      heading_level: 4
      members:
        - admit

::: nwqlib.ir.expressions.Binding
    options:
      heading_level: 4
      members: false

::: nwqlib.ir.expressions.Expression
    options:
      heading_level: 4
      members: false

::: nwqlib.ir.expressions.Constant
    options:
      heading_level: 4
      members: false

::: nwqlib.ir.expressions.ParameterRef
    options:
      heading_level: 4
      members: false

::: nwqlib.ir.expressions.Binary
    options:
      heading_level: 4
      members: false

::: nwqlib.ir.expressions.ExprRef
    options:
      heading_level: 4
      members: false

## Select blocks and build the Qiskit circuit {#select-and-lower-blocks}

A Program calls blocks by signature name. Each `select_*` function returns a `SelectedBlock`. The record of a `SelectedBlock` states the block's promised action, recipe and declared costs. `lower_qiskit` builds the Qiskit circuit from the Program and its blocks. [Compose blocks](../blocks.md) shows how to compose a Pauli block encoding from these functions.

::: nwqlib.blocks.selection.select_preparation
    options:
      heading_level: 3

::: nwqlib.blocks.encoding.select_block_encoding
    options:
      heading_level: 3

::: nwqlib.blocks.selection.select_signed_pauli
    options:
      heading_level: 3

::: nwqlib.blocks.selection.select_pauli_preparation
    options:
      heading_level: 3

::: nwqlib.blocks.selection.select_pauli_readout
    options:
      heading_level: 3

::: nwqlib.blocks.selection.select_zero_reflection
    options:
      heading_level: 3

::: nwqlib.blocks.selection.transform_block
    options:
      heading_level: 3

::: nwqlib.blocks.selection.signed_pauli_cx_bound
    options:
      heading_level: 3

::: nwqlib.blocks.selection.pauli_readout_cx_bound
    options:
      heading_level: 3

::: nwqlib.blocks.selection.SelectedBlock
    options:
      heading_level: 3
      members:
        - bind

::: nwqlib.blocks.records.SelectedConstruction
    options:
      heading_level: 3
      members:
        - encoding_semantics

::: nwqlib.blocks.records.PauliEncoding
    options:
      heading_level: 3
      members: false

::: nwqlib.blocks.records.SelectedDefinition
    options:
      heading_level: 3
      members: false

::: nwqlib.blocks.records.StructuredCall
    options:
      heading_level: 3
      members: false

::: nwqlib.blocks.records.BlockSemantics
    options:
      heading_level: 3
      members: false

::: nwqlib.blocks.records.SelectedKernel
    options:
      heading_level: 3
      members: false

::: nwqlib.blocks.records.Primitive
    options:
      heading_level: 3
      members: false

::: nwqlib.blocks.lowering.lower_qiskit
    options:
      heading_level: 3

::: nwqlib.blocks.lowering.LogicalCircuit
    options:
      heading_level: 3
      members: false

## Request readouts and reduce observations

A Plan's experiments name the readout each circuit returns. Reducers that turn a saved state into statistics during data collection are registered by name in `nwqlib.core.planning.READOUT_REDUCERS`. The modules of the built-in reducers are listed in `nwqlib.core.planning.BUILTIN_REDUCER_MODULES`. [Reducer registration](../algorithm_protocol.md#reducer-registration) describes how to register a reducer.

::: nwqlib.core.planning.Experiment
    options:
      heading_level: 3
      members: false

::: nwqlib.core.planning.ObservationSpec
    options:
      heading_level: 3
      members:
        - point_observation
        - point_observations
        - point_readout_fields
        - reject_unsupported_schedule
        - unsupported_schedule

::: nwqlib.core.planning.ReadoutDetails
    options:
      heading_level: 3
      members: false

::: nwqlib.core.planning.ObservationPoint
    options:
      heading_level: 3
      members: false

::: nwqlib.amplitudes.AmplitudeReadout
    options:
      heading_level: 3
      members: false

::: nwqlib.core.planning.ObservableEstimateSpec
    options:
      heading_level: 3
      members: false

::: nwqlib.core.planning.ReductionContext
    options:
      heading_level: 3
      members: false

::: nwqlib.core.planning.registered_reducer
    options:
      heading_level: 3

::: nwqlib.core.planning.Reducer
    options:
      heading_level: 3
      members: false

::: nwqlib.execution.ReducedValues
    options:
      heading_level: 3
      members: false

::: nwqlib.execution.ObservationChunk
    options:
      heading_level: 3
      members:
        - acquisition_key
        - declares_readout_of
        - from_histogram
        - histogram
        - validate_unit_bound

::: nwqlib.execution.Histogram
    options:
      heading_level: 3
      members:
        - index_list
        - indices
        - packed_indices

::: nwqlib.execution.PreparedArtifact
    options:
      heading_level: 3
      members:
        - probability_window
        - saved_state_error
        - saved_state_probability_window
        - state_error

::: nwqlib.execution.TemplateBinding
    options:
      heading_level: 3

## Save and restore a method's data

A Method whose [Runs](../glossary.md#run) or Results are saved implements `save_archive(plan, files)` and `load_archive(saved, files)` and names its Result class in `result_type`. `FixedCircuitArchive` provides both hooks for a Plan that its record, the built-in Problems and outputs, the Method's own Records and the blocks that `write_blocks` saves describe, and whose Method fields hold no operator or state input. [When the archive hooks are required](../own_circuit.md#when-the-archive-hooks-are-required) shows it on a small Method. A Method that writes the hooks itself receives an `ArchiveFiles` object in both, reads the bound blocks from `plan.blocks` in `save_archive` and imports `write_blocks` and `read_blocks` from `nwqlib.blocks`.

::: nwqlib.algorithms.authoring.FixedCircuitArchive
    options:
      heading_level: 3
      members:
        - save_archive
        - load_archive

::: nwqlib._choice_archive.ArchiveFiles
    options:
      heading_level: 3
      members:
        - read_plan
        - write_problem
        - read_problem
        - write_output
        - read_output
        - write_state
        - read_state
        - write_operator
        - read_operator
        - read_path

::: nwqlib.core.planning.Plan.blocks
    options:
      heading_level: 3
      show_root_full_path: true

::: nwqlib.blocks._archive.write_blocks
    options:
      heading_level: 3

::: nwqlib.blocks._archive.read_blocks
    options:
      heading_level: 3

::: nwqlib.core.records.InputRef
    options:
      heading_level: 3
      members: false

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- An, D., Childs, A. M., & Lin, L. (2026). Quantum algorithm for linear non-unitary dynamics with near-optimal dependence on all parameters. Communications in Mathematical Physics, 407(1), 19. [arXiv:2312.03916v2](https://arxiv.org/abs/2312.03916v2)
- Bergholm, V., Vartiainen, J. J., Möttönen, M., & Salomaa, M. M. (2005). Quantum circuits with uniformly controlled one-qubit gates. Physical Review A, 71, 052330. [arXiv:quant-ph/0410066v2](https://arxiv.org/abs/quant-ph/0410066v2)
- Birgin, E. G., & Martínez, J. M. (2014). Practical Augmented Lagrangian Methods for Constrained Optimization. SIAM, Fundamentals of Algorithms 10. ISBN 978-1-611973-35-8. [doi:10.1137/1.9781611973365](https://doi.org/10.1137/1.9781611973365)
- Gilyén, A., Su, Y., Low, G. H., & Wiebe, N. (2019). Quantum singular value transformation and beyond: exponential improvements for quantum matrix arithmetics. STOC 2019. [arXiv:1806.01838v1](https://arxiv.org/abs/1806.01838v1)
- Kirby, W., Motta, M., & Mezzacapo, A. (2023). Exact and efficient Lanczos method on a quantum computer. Quantum, 7, 1018. [arXiv:2208.00567v4](https://arxiv.org/abs/2208.00567v4) [doi:10.22331/q-2023-05-23-1018](https://doi.org/10.22331/q-2023-05-23-1018)
- Shende, V. V., & Markov, I. L. (2009). On the CNOT-cost of TOFFOLI gates. Quantum Information and Computation, 9, 461–486. [arXiv:0803.2316v1](https://arxiv.org/abs/0803.2316v1)
- Shende, V. V., Bullock, S. S., & Markov, I. L. (2006). Synthesis of quantum-logic circuits. IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems, 25, 1000–1010. [arXiv:quant-ph/0406176v5](https://arxiv.org/abs/quant-ph/0406176v5) [doi:10.1109/TCAD.2005.855930](https://doi.org/10.1109/TCAD.2005.855930)
