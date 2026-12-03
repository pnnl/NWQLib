# Inputs and input types

Build the matrix, operator and state arguments of a [Problem](../glossary.md#problem), and look up the types that Problem and record fields accept. The [Supply inputs](../inputs.md) guide says which [Method](../glossary.md#method) accepts which representation, and [Choose a problem and output](../problems.md) lists the Problems.

```python
from nwqlib.operators import operator_input, ingest_pauli, PeriodicStencil
from nwqlib.problems import state_input
```

Every operator function and record on this page imports from `nwqlib.operators`, and every state function and record from `nwqlib.problems`. The annotation types under [Input types](#input-types) are defined in `nwqlib.core.records`, `nwqlib.problems.records` and `nwqlib.operators.access`.

A Problem field accepts a NumPy array, a SciPy sparse matrix, a Qiskit `SparsePauliOp`, a `PeriodicStencil` or a state vector directly. The functions on this page make the same conversion explicit and return an input object, an `OperatorInput` or a `StateInput`, which keeps an immutable copy of the data in its original representation. Passing one input object to several Problems reuses that copy:

```python
import numpy as np
from qiskit.quantum_info import SparsePauliOp
from nwqlib import LinearSystem
from nwqlib.operators import operator_input
from nwqlib.problems import state_input

H = operator_input(SparsePauliOp(["ZI", "XX"], coeffs=[1.0, 0.5]))
print(H.manifest.reference.representation, H.structure, H.basis.dimension)

A = operator_input(np.array([[2.0, 1.0], [1.0, 2.0]]))
b = state_input([3, 4j])
print(A.matvec(np.array([1.0, 1.0])))
print(b.preparation.physical_scale.as_float())

problem = LinearSystem(A=A, b=b)
print(problem.A is A)
```

```text
pauli hermitian 4
[3. 3.]
5.0
True
```

The Pauli operator stays a sum of two terms on 2 qubits, the dense matrix maps `[1, 1]` to `[3, 3]`, and the state keeps its norm 5 beside the normalized direction `[0.6, 0.8j]` that a circuit prepares.

| You have | Call | You get |
| --- | --- | --- |
| A dense matrix: NumPy array, nested lists | `operator_input(A)` or `ingest_dense(A)` | `OperatorInput`, dense |
| A SciPy CSR or CSC matrix | `operator_input(A)` or `ingest_sparse(A)` | `OperatorInput`, kept sparse |
| A Qiskit `SparsePauliOp` | `operator_input(op)` | `OperatorInput`, Pauli terms |
| Pauli labels and coefficients | `ingest_pauli(terms, num_qubits=q)` | `OperatorInput`, Pauli terms |
| Packed Pauli masks | `ingest_pauli_masks(x, z, coefficients, num_qubits=q)` | `OperatorInput`, Pauli terms |
| A periodic grid operator with mass, diffusion and potential | `PeriodicStencil(q, mass, diffusion, potential)` | Parameters, accepted as a Problem's matrix |
| A periodic band operator $\sum_b \beta_b S^b$ of cyclic shifts | `ingest_band(offsets, coefficients, num_qubits=q)` | `OperatorInput`, band coefficients |
| The Hermitian parts $L$ and $H$ of $A = L + iH$, given separately, with an optional lower bound of $L$ that you know | `ingest_cartesian(L, H, dissipative_lower_bound=None)` | `OperatorInput`, the two parts |
| A block-encoding circuit of an operator, with its normalization and error bound | `ingest_block_encoding(encoding, reference=..., hermitian=...)` | `OperatorInput`, the circuit with its stated properties |
| Fermionic ladder-operator strings | `ingest_fermion(terms, num_modes=q)`, then `.fermion_terms().to_pauli(mapping="jw")` | `OperatorInput`, fermionic, then Pauli |
| A double-factorized electronic Hamiltonian | `ingest_df(T, factors, ...)`, then `.to_pauli()` | `FactorizedHamiltonian`, then `DFConversion` |
| An XACC Hamiltonian file | [`read_xacc` or `parse_xacc`](subroutines/fermionic_pool.md) | Qiskit `SparsePauliOp` |
| A product of operators | `FactorizedOperatorProduct((A, B))` | The factors, kept separate |
| A state vector or Qiskit `Statevector` | `state_input(v)` or `ingest_vector(v)` | `StateInput`, unnormalized |
| A state-preparation circuit | `state_input(circuit)` or `bind_preparation_circuit(...)` | `StateInput` |
| One pair of amplitudes per qubit | `ingest_product(rows)` | `StateInput`, product state |
| A computational basis state | `ingest_occupation(bits, num_qubits=q)` | `StateInput`, at most q X gates |
| Norm and spectral bounds of an operator | `refine_operator_facts(A, unit=..., scope=..., refinements=(...))` | `OperatorFactReport` |

Coordinates follow Qiskit, with qubit 0 the rightmost tensor factor and the rightmost character of a Pauli label.

Every function checks the bytes it will keep against `max_bytes` before it copies data. The default `None` uses the physical memory of the computer. To check whether a large input fits under `max_bytes` before you build it, use the size formula for its representation in [Input cost controls](../development/input_contracts.md).

## Operators

::: nwqlib.operators.inputs.operator_input
    options:
      heading_level: 3

::: nwqlib.operators.inputs.ingest_dense
    options:
      heading_level: 3

::: nwqlib.operators.inputs.ingest_sparse
    options:
      heading_level: 3

::: nwqlib.operators.inputs.ingest_pauli
    options:
      heading_level: 3

::: nwqlib.operators.inputs.pauli_table
    options:
      heading_level: 3

::: nwqlib.operators._pauli.PauliTerms
    options:
      heading_level: 3
      show_signature: false

::: nwqlib.operators.inputs.ingest_pauli_masks
    options:
      heading_level: 3

::: nwqlib.operators.inputs.PeriodicStencil
    options:
      heading_level: 3

::: nwqlib.operators.inputs.ingest_periodic_stencil
    options:
      heading_level: 3

::: nwqlib.operators.inputs.ingest_band
    options:
      heading_level: 3

::: nwqlib.operators.inputs.ingest_cartesian
    options:
      heading_level: 3

::: nwqlib.operators.inputs.CartesianParts
    options:
      heading_level: 3

::: nwqlib.operators.inputs.ingest_block_encoding
    options:
      heading_level: 3

::: nwqlib.operators.inputs.SuppliedBlockEncoding
    options:
      heading_level: 3

::: nwqlib.operators.inputs.OperatorInput
    options:
      heading_level: 3
      show_signature: false

## Oscillator networks

Define the masses and connections of a passive network, then build a `LinearDynamics` problem and select a physical energy in joules. The [oscillator guide](../oscillators.md) works through a release from a viscoelastic mount using the energy coordinates of [Schade et al. (2026)](https://arxiv.org/pdf/2609.20721v2#page=6).

::: nwqlib.problems.oscillators
    options:
      heading_level: 3
      members: false

::: nwqlib.problems.oscillators.OscillatorNetwork
    options:
      heading_level: 3
      members:
        - release_forces
        - dynamics
        - energy
        - coordinates
        - bodies

::: nwqlib.problems.oscillators.Connector
    options:
      heading_level: 3

::: nwqlib.problems.oscillators.Spring
    options:
      heading_level: 3

::: nwqlib.problems.oscillators.MaxwellArm
    options:
      heading_level: 3
      members:
        - relaxation_rate

## Fermionic and factorized operators

::: nwqlib.operators._fermion.ingest_fermion
    options:
      heading_level: 3

::: nwqlib.operators._fermion.fermion_table
    options:
      heading_level: 3

::: nwqlib.operators._fermion.FermionTerms
    options:
      heading_level: 3
      show_signature: false

::: nwqlib.operators.df.ingest_df
    options:
      heading_level: 3

::: nwqlib.operators.df.FactorizedHamiltonian
    options:
      heading_level: 3
      show_signature: false

::: nwqlib.operators.df.DFConversion
    options:
      heading_level: 3

::: nwqlib.operators.df.DFConversionReceipt
    options:
      heading_level: 3

::: nwqlib.operators.df.DFManifest
    options:
      heading_level: 3

::: nwqlib.operators._factorized.FactorizedOperatorProduct
    options:
      heading_level: 3

::: nwqlib.operators.access.ProductManifest
    options:
      heading_level: 3

## States

::: nwqlib.problems.inputs.state_input
    options:
      heading_level: 3

::: nwqlib.problems.inputs.ingest_vector
    options:
      heading_level: 3

::: nwqlib.problems.inputs.ingest_product
    options:
      heading_level: 3

::: nwqlib.problems.inputs.ingest_occupation
    options:
      heading_level: 3

::: nwqlib.problems.inputs.bind_preparation_circuit
    options:
      heading_level: 3

::: nwqlib.problems.inputs.StateInput
    options:
      heading_level: 3
      show_signature: false

::: nwqlib.problems.inputs.StatePreparationSpec
    options:
      heading_level: 3

::: nwqlib.problems.inputs.prepare_qiskit
    options:
      heading_level: 3

::: nwqlib.problems.inputs.QiskitPreparation
    options:
      heading_level: 3

::: nwqlib.problems.inputs.PhysicalScale
    options:
      heading_level: 3
      members:
        - as_float
        - squared_as_float

## Operator bounds

::: nwqlib.operators.refinement.refine_operator_facts
    options:
      heading_level: 3

::: nwqlib.operators.refinement.OperatorFactReport
    options:
      heading_level: 3

::: nwqlib.operators.refinement.RefinementOption
    options:
      heading_level: 3

::: nwqlib.operators.refinement.RefinementReceipt
    options:
      heading_level: 3

## Input metadata

::: nwqlib.operators.access.InputManifest
    options:
      heading_level: 3

## Input types

Problem and record fields use these types. A field typed `OperatorData` or `StateData` accepts the raw forms in the table and stores the `OperatorInput` that [`operator_input`][nwqlib.operators.inputs.operator_input] returns or the `StateInput` that [`state_input`][nwqlib.problems.inputs.state_input] returns.

| Type | Accepts |
| --- | --- |
| `OperatorData` | A square NumPy array or nested lists, a canonical SciPy CSR or CSC matrix, a Qiskit `SparsePauliOp`, a `PeriodicStencil` or an `OperatorInput` |
| `StateData` | A vector of numbers, a Qiskit `Statevector` or `QuantumCircuit`, or a `StateInput` |
| `Real` | A finite float. An `int` is converted, and `-0.0` becomes `0.0` |
| `Nonnegative` | A `Real` that is 0 or larger |
| `PositiveInt` | An `int` larger than 0 |
| `Count` | An `int` that is 0 or larger |
| `Text` | A string that is not empty after surrounding whitespace is removed |
| `ContentID` | A string identifying record content. NWQLib generates `"sha256:"` followed by 64 lowercase hexadecimal digits |
| `Unit` | A record that labels a value's unit |
| `Scope` | A record that labels a value's scope |
| `Source` | A record that labels a value's source |
| `Basis` | A record that labels a coordinate basis |
| `Float64` | A scalar record of a finite binary64 value |
| `Complex128` | A scalar record of a complex pair of finite binary64 values |
| `Rational` | A scalar record of an exact integer ratio in lowest terms |
| `Symbol` | A named mathematical symbol |
| `Limit` | A limit on one resource in one workflow stage |

None of these types accepts a `bool` where a number is expected.

::: nwqlib.problems.records.OperatorData
    options:
      heading_level: 3
      show_attribute_values: false

::: nwqlib.problems.records.StateData
    options:
      heading_level: 3
      show_attribute_values: false

::: nwqlib.core.records.Real
    options:
      heading_level: 3
      show_attribute_values: false

::: nwqlib.core.records.Nonnegative
    options:
      heading_level: 3
      show_attribute_values: false

::: nwqlib.core.records.PositiveInt
    options:
      heading_level: 3
      show_attribute_values: false

::: nwqlib.operators.access.Count
    options:
      heading_level: 3
      show_attribute_values: false

::: nwqlib.core.records.Text
    options:
      heading_level: 3
      show_attribute_values: false

::: nwqlib.core.records.ContentID
    options:
      heading_level: 3
      show_attribute_values: false

::: nwqlib.core.records.Unit
    options:
      heading_level: 3

::: nwqlib.core.records.Scope
    options:
      heading_level: 3

::: nwqlib.core.records.Source
    options:
      heading_level: 3

::: nwqlib.core.records.Basis
    options:
      heading_level: 3

::: nwqlib.core.records.Float64
    options:
      heading_level: 3

::: nwqlib.core.records.Complex128
    options:
      heading_level: 3

::: nwqlib.core.records.Rational
    options:
      heading_level: 3

::: nwqlib.core.records.Symbol
    options:
      heading_level: 3

::: nwqlib.core.records.Limit
    options:
      heading_level: 3

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Birgin, E. G., & Martínez, J. M. (2014). Practical Augmented Lagrangian Methods for Constrained Optimization. SIAM, Fundamentals of Algorithms 10. ISBN 978-1-611973-35-8. [doi:10.1137/1.9781611973365](https://doi.org/10.1137/1.9781611973365)
- Schade, Malte, Sophia Simon, Nathan Wiebe, Scott Keating, Cyrill Bösch, and Andreas Fichtner (2026). *Quantum Simulation of Dissipative Non-Markovian Coupled Classical Oscillators*. [arXiv:2609.20721v2](https://arxiv.org/abs/2609.20721v2).
