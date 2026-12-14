# Run your own circuit

To measure an observable on a circuit you built in Qiskit, pass the circuit as the state of a built-in [Problem](glossary.md#problem) and run a built-in [Method](glossary.md#method). To get another output, such as the raw counts, or to run your own [Program](glossary.md#program), write a Method.

## Measure an observable on your circuit {#measure-an-observable-on-your-circuit}

Pass the circuit as the `state` of `Expectation` and solve it with the built-in `ExpectationMethod`. The circuit is read as the unitary applied to the all-zero state.

```python
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from nwqlib import Expectation, solve
from nwqlib.algorithms import ExpectationMethod

# Your circuit prepares the Bell state (|00> + |11>)/sqrt(2).
qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)
H = SparsePauliOp.from_list([("ZZ", 1.0), ("XX", 0.5)])

problem = Expectation(state=qc, observable=H)
result = solve(problem, method=ExpectationMethod(), seed=7)
print(result.value)  # 1.5
```

The Bell state has $\langle ZZ\rangle = 1$ and $\langle XX\rangle = 1$, so the expectation of $ZZ + 0.5 XX$ is 1.5. Without `shots`, `ExpectationMethod` evaluates the Pauli expectations without shot sampling, subject to numerical rounding. Because both terms are deterministic for this state, measuring them also prints 1.5 with `solve(problem, method=ExpectationMethod(), shots=2000, seed=7)`.

The circuit must be an ordinary `QuantumCircuit` with no classical bits, measurements or free parameters. An object of a subclass, such as Qiskit's `QFT(3)`, raises a `TypeError`. For such an object `c`, `QuantumCircuit(c.num_qubits).compose(c)` copies its gates and global phase into an ordinary circuit. Other inputs that take a state accept a circuit the same way, for example `Lanczos(initial_state=qc)` and the basis states of `FixedGCIM` ([accepted input forms](inputs.md)).

### Gates to expand first {#gates-to-expand-first}

NWQLib copies your circuit, so that later changes to your objects do not alter the computation. It uses only the gate definitions the circuit already holds. NWQLib treats the gates of your circuit as follows:

- Qiskit's standard gates and gates that hold a definition, such as the result of `to_gate()`, are copied directly.
- Some other library gates raise a `ValueError` that names the gate, for example `PauliEvolutionGate`, `PermutationGate`, `PauliGate`, and the gates that `qc.mcp` and a `qc.mcx` with three controls append.
- A subcircuit added with `qc.append(subcircuit, qubits)` raises a `ValueError` too, because Qiskit stores it as an `Instruction`. Append `subcircuit.to_gate()` instead.

`qc.decompose()` replaces each gate and subcircuit by its definition and returns a circuit you can pass instead. When a definition holds another refused gate, as a `to_gate()` gate holding a `PauliEvolutionGate` does, use `qc.decompose(reps=2)`. A gate without a definition stays unchanged under `decompose`. For such a gate, `UnitaryGate(Operator(gate))` holds its matrix.

The reference for checking the result depends on the definitions that `decompose` puts in place of your gates. For a circuit small enough to form its matrix, with `expanded` the circuit you pass, the norm of `Operator(expanded).data - Operator(qc).data` shows which case applies, an exact definition or an approximate one. Subtract the matrices directly, because `Operator.equiv` ignores a global phase. A global phase becomes a relative phase when a Method applies the circuit under a control.

An exact definition, such as that of `qc.mcp`, keeps the action of the circuit, so your original circuit stays the reference:

```python
controlled = QuantumCircuit(3)
controlled.h([0, 1, 2])
controlled.mcp(0.7, [0, 1], 2)
parity = SparsePauliOp.from_list([("ZZZ", 1.0), ("XXX", 0.5)])

expanded = controlled.decompose()
exact_definition = solve(Expectation(state=expanded, observable=parity), method=ExpectationMethod(), seed=7)
print(exact_definition.value)  # 0.470605, as Statevector(controlled).expectation_value(parity) gives
```

An approximate definition changes the action, so keep two comparisons separate:

- The value NWQLib returns belongs to the decomposed circuit, so check it against that circuit.
- The difference between that circuit and the propagator you want is the approximation error of the synthesis you chose.

For example, with Qiskit 2.6.0 the definition of a `PauliEvolutionGate` is by default one first-order product-formula step, while `Statevector` applies the exact exponential to the gate itself. For noncommuting terms the two differ:

```python
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import Statevector

generator = SparsePauliOp.from_list([("XX", 1.0), ("ZI", 0.5), ("IZ", 0.5)])
evolved = qc.copy()
evolved.append(PauliEvolutionGate(generator, time=0.3), [0, 1])

expanded = evolved.decompose()
approximate_definition = solve(Expectation(state=expanded, observable=H), method=ExpectationMethod(), seed=7)
print(approximate_definition.value)  # 1.412668
print(Statevector(expanded).expectation_value(H).real)  # 1.412668, its reference
print(Statevector(evolved).expectation_value(H).real)  # 1.415272, the exact exponential
```

Here the expectation of the decomposed circuit lies about 2.6e-3 below the exact value. The matrix of the decomposed gate differs by about 0.088 in the spectral norm from `scipy.linalg.expm(-0.3j * generator.to_matrix())`. Passing `synthesis=SuzukiTrotter(order=2, reps=8)` from `qiskit.synthesis` to `PauliEvolutionGate` gives a different definition, and the difference in this expectation falls to about 4.1e-5.

## Write a Method {#write-a-method}

A Method needs a `descriptor` and two hooks, functions of your class that NWQLib calls:

- The `plan` hook builds a [Program](ir.md), NWQLib's description of a circuit as named steps, from your input. It returns the Program in a [Plan](glossary.md#plan) with the experiments to run.
- The `analyze` hook turns the observations into a [Result](glossary.md#result).

The `plan` function, `prepare`, `submit` and `Run.wait` are NWQLib's shared steps. Together, these steps then build the Qiskit circuit, run it, count the work against the limits of the [Run](glossary.md#run) and attach the observations to the Result.

The Method below prepares a GHZ state on the requested number of qubits, measures every qubit and returns the counts. Its input and its output kind, which names the requested output, are two `Record` classes of its own. Its Result holds the counts.

```python
from typing import ClassVar

from qiskit import QuantumCircuit

from nwqlib import plan, prepare, submit
from nwqlib.algorithms import ApplicabilityError
from nwqlib.algorithms.protocol import AlgorithmDescriptor, Method
from nwqlib.blocks import SelectedConstruction, select_preparation
from nwqlib.core import Record
from nwqlib.core.analysis import Result
from nwqlib.core.planning import Experiment, ObservationSpec, Plan
from nwqlib.ir import (
    Allocate, BlockCall, ClassicalValue, Definition, Measure, PortMap,
    Program, Register, Sequence,
)
from nwqlib.problems.inputs import state_input


# The Problem is the Method's input, here the number of qubits.
class GHZProblem(Record):
    qubits: int = 2

    # nwqlib.plan calls this when the caller gives no output.
    def default_output(self):
        return GHZCounts()


# The output kind is a Record without fields.
class GHZCounts(Record):
    pass


# The Result holds the counts as (bits, count) pairs.
class GHZResult(Result):
    counts: tuple[tuple[str, int], ...]
```

The state preparation is an ordinary Qiskit circuit without classical bits or measurements.

```python
def ghz_circuit(qubits):
    # A Hadamard on qubit 0 and a CNOT from qubit 0 to each other qubit
    # prepare the GHZ state.
    circuit = QuantumCircuit(qubits)
    circuit.h(0)
    for target in range(1, qubits):
        circuit.cx(0, target)
    return circuit
```

The Program places that circuit, as the block `body` that the `plan` hook makes from it, between the allocation of a register and its measurement. [Describe a circuit as a Program](ir.md) lists these nodes.

```python
def ghz_program(qubits, body):
    # The Program's nodes, keyed by their ids.
    nodes = {
        # Allocate the quantum register q.
        "allocate": Allocate(wire="q"),
        # Call the block on q through the block's one quantum port, "system".
        "body": BlockCall(signature="body",
                          ports=(PortMap(port="system", wire="q"),)),
        # Measure all of q into the classical bits c, qubit i into bit i.
        "measure": Measure(wire="q", result="c"),
        # Run the three nodes in this order.
        "root": Sequence(children=("allocate", "body", "measure")),
    }
    return Program(
        # The Sequence is the Program's root.
        root="root",
        # The register q, the signature of the block the Program calls,
        # and the bits c.
        registers=(Register(name="q", width=qubits),),
        signatures=(body.record.signature,),
        classical=(ClassicalValue(name="c", dtype="bits", width=qubits),),
        definitions=tuple(Definition(id=name, node=node)
                          for name, node in nodes.items()),
    )
```

The Method's `plan` hook turns the circuit into the block `body`, builds the Program and records both in a Plan. The `analyze` hook turns the observed counts into the Result.

```python
class GHZMethod(Method):
    # The Method's name and version.
    descriptor: ClassVar[AlgorithmDescriptor] = AlgorithmDescriptor(
        method="ghz_counts", version="1")

    def plan(self, problem, *, output, execution, shots, rng):
        # nwqlib.plan does not check that this Method computes the requested
        # output, so refuse every Problem, output and execution it does not serve.
        if (not isinstance(problem, GHZProblem)
                or not isinstance(output, GHZCounts)
                or execution != "quantum" or shots is None):
            raise ApplicabilityError(
                "ghz_counts returns the counts of a GHZProblem and needs "
                "quantum execution with a shot count")
        circuit = ghz_circuit(problem.qubits)
        # state_input accepts the circuit as the unitary on the all-zero
        # state, and select_preparation turns it into the block "body"
        # that the Program calls.
        body = select_preparation("body", state_input(circuit))
        program = ghz_program(problem.qubits, body)
        # The Plan records the Method's choices. _bind, at its end, attaches
        # the live block, while the Plan's portable record carries only the
        # block's definition.
        return Plan(
            # The Problem, Method and output objects this hook received.
            problem=problem,
            method=self,
            output=output,
            execution=execution,
            shots=shots,
            # The root seed and the stream states after planning.
            randomness=rng.snapshot(),
            # The Program and the definition of the block it calls.
            construction=SelectedConstruction(
                program=program, selections=(body.record,)),
            # One experiment, which asks for counts with the requested shots.
            experiments=(
                Experiment(
                    name="ghz",
                    setting="computational",
                    observation=ObservationSpec(kind="counts", shots=shots),
                ),
            ),
        )._bind(blocks=(body,))

    def analyze(self, plan, data, *, settings):
        # result.analyze(...) passes its keyword arguments as settings. This
        # Method has none that can change after measurement, so it refuses them.
        if settings:
            raise ValueError("GHZMethod has no reanalysis settings")
        # data.observations.chunks holds one chunk per completed experiment,
        # so one here. Its histogram gives the outcome indices, their counts
        # and the readout width. Bit 0 of an index is classical bit 0, the
        # rightmost character of a Qiskit bit string.
        (chunk,) = data.observations.chunks
        histogram = chunk.histogram()
        outcomes = zip(histogram.index_list(), histogram.weights.tolist())
        # The identity fields name the Plan, its construction, the
        # observations and the chunks this reduction used.
        return GHZResult(
            plan_id=plan.content_id,
            construction_id=plan.construction.content_id,
            observation_id=data.observations.content_id,
            contribution_ids=(chunk.content_id,),
            counts=tuple((format(index, f"0{histogram.width}b"), count)
                         for index, count in outcomes),
        )
```

`Plan._bind` starts with an underscore but is a supported hook for Method authors ([supported protected extension hooks](algorithm_protocol.md#supported-protected-extension-hooks)). The functions `plan`, `prepare` and `submit` then run the Method.

```python
# Choose the Plan, prepare a Run on the default backend, submit it and wait
# for the Result.
selected = plan(GHZProblem(qubits=3), method=GHZMethod(), shots=100, seed=7)
prepared = prepare(selected)
with prepared.run as run:
    submit(prepared)
    result = run.wait()
print(result.counts)
```

On the default local Aer backend this prints the counts of `000` and `111`, which together account for the 100 shots.

## What each part does

The Problem and the output kind are ordinary Records. A built-in Problem such as `Expectation` or `Eigenproblem` serves the same role as `GHZProblem` when its fields describe your input.

### What NWQLib checks and what your Method must refuse

Each Method must refuse, with `ApplicabilityError`, each Problem and output it does not compute, as the GHZ Method and the [Hadamard-test Method](#compare-with-a-built-in-method) do, because `nwqlib.plan` does not check that the Method computes the requested output. `nwqlib.plan` checks that the returned Plan keeps the same Problem, Method and output objects and the state of the random-number stream saved after planning, so the Method cannot substitute inputs or randomness.

### Supplied circuits

`state_input` accepts only a circuit without classical bits, measurements or free parameters, so measurement belongs to the Program's `Measure` node. Building the Qiskit circuit inlines your circuit's gates.

A supplied circuit carries no cost formula and no approximation bound, so its [block](blocks.md#supplied-circuits) records unknown synthesis cost and error. `nwqlib.estimate` adds up the resource counts of the Plan's blocks without any hook of your Method. It reports the operations of a supplied circuit as unavailable.

`state_input` and `select_preparation` each give a supplied circuit a fresh content hash, so planning the same circuit twice gives two Plans with different content hashes.

The alternative to a supplied circuit is a block bound to your own constructor through `SelectedBlock.bind` ([Bind your own constructor](blocks.md#bind-your-own-constructor)). Such a block requires a complete `SelectedDefinition`. Saving to a folder supports only blocks made by NWQLib's own block functions.

### Structure check and content hash

`Program` and `SelectedConstruction` check the Program's structure when they are built, before the Qiskit circuit exists, as [Describe a circuit as a Program](ir.md#check-bind-and-save-a-program) describes.

Every field of the Plan's portable record, the form in which the Plan is saved (`plan.to_record()`), enters the Plan's content hash, so a different shot count is a different Plan.

### Analysis

The `analyze` hook receives the Run's data after every experiment has an observation. Its `settings` argument holds the keyword arguments of `result.analyze(...)`, the reanalysis settings. A Method refuses each setting name that it cannot change after measurement, which for the GHZ Method is every name ([What every Method provides](algorithm_protocol.md#required-hooks)).

NWQLib refuses a Result whose Plan or observation content hash differs from the Run's, or that names a chunk (a part of the observations) the Run did not collect. `_summary_lines` on the Result supplies the first lines of `print(result)`.

### Backend and limits

The Run uses `AerBackend()` when `prepare` receives no backend. Pass `backend=` for another backend, as [Choose a backend](backends.md) describes. To change the Run's limits on circuits, shots, data and simulator memory, pass `limits=ExecutionLimits(...)`, with `ExecutionLimits` from `nwqlib.execution`, to `prepare`.

<a id="beyond-counts"></a>

## Optional hooks {#optional-hooks}

Leave out every hook your Method does not need.

| Hook | When you need it | Where it is documented |
| --- | --- | --- |
| `result_type`, with `FixedCircuitArchive` or your own `save_archive` and `load_archive` | A Run saved to a folder, saving or loading a Result or Run, and `check-method` | [When the archive hooks are required](#when-the-archive-hooks-are-required) |
| `error_model(plan)` | Your Method reports its known and unavailable error sources | [Add a method](algorithm_protocol.md#optional-hooks) |
| `verify` | Your Method supports explicitly requested verification checks | [Add a method](algorithm_protocol.md#optional-hooks) |
| `sampling_shots` | `plan(..., accuracy=...)` chooses the shot count from an accuracy request | [Add a method](algorithm_protocol.md#optional-hooks) |
| `prepare_all_refusal` | An adaptive Method, whose later settings depend on earlier outcomes, used with `prepare(plan, settings="all")` | [Add a method](algorithm_protocol.md#optional-hooks) |
| `Result._summary_lines` | Your own first lines of `print(result)` | [Supported protected extension hooks](algorithm_protocol.md#supported-protected-extension-hooks) |
| `validate_plan(plan)` and `validate_data(data)` on your Result class | When your Result's fields must follow from the Plan or the data beyond their content hashes. `check-method` needs `validate_plan`, and calls `validate_data` before saving only when you define it, so passing `check-method` does not show that each value follows from the saved counts | [Add a method](algorithm_protocol.md#optional-hooks) |
| A `Registration` record | Listing your Method and finding it by name | [Register a Method](algorithm_protocol.md#explicit-trusted-registration) |
| A `case()` factory returning a `MethodCase` | `python -m nwqlib check-method`, which runs the case with its independent expected answer against your Method | [Check a Method](algorithm_protocol.md#author-cases-and-their-limits) |
| A registered reducer, and `reduction_allowance` for an explicit work limit | A Plan that reduces saved output data, such as saved simulator states, during data collection | [Add a method](algorithm_protocol.md#reduction-hooks) |

`check-method` requires `validate_plan` to reject the Result that the `invalid_result` callback of your `MethodCase` returns.

The test suite's reference Hadamard Method is a fuller version of the Method in [Compare your Method with a built-in one](#compare-with-a-built-in-method). Its implementation is [`tests/_hadamard_method.py`](https://github.com/pnnl/NWQLib/blob/main/tests/_hadamard_method.py), and its registration is in [`tests/_hadamard_method_metadata.py`](https://github.com/pnnl/NWQLib/blob/main/tests/_hadamard_method_metadata.py). It shows the error model, `_summary_lines`, the author case and the registration. These files are in the source repository and are not installed with the package.

## Compare your Method with a built-in one {#compare-with-a-built-in-method}

A comparison is meaningful when both Methods compute the same output for the same Problem. The GHZ Method returns raw counts, which no built-in Method returns, so it has no built-in counterpart.

The Hadamard-test Method below, `HadamardExpectation`, takes an `Expectation` Problem whose observable is one real Pauli term $cP$. It estimates the Problem's default output, the [normalized expectation](conventions.md#outputs), with the Hadamard test, as `ExpectationMethod` does by direct measurement. It refuses any other output.

An ancilla in $|+\rangle$ controls $\operatorname{sign}(c) P$ on the prepared state $|\psi\rangle$. After a second Hadamard, the mean of the ancilla's Z outcome is

```math
\operatorname{sign}(c) \operatorname{Re}\langle\psi|P|\psi\rangle,
```

which the `analyze` hook multiplies by $|c|$.

`compare` plans both Methods for one Problem, and `solve` runs each row.

```python
from typing import ClassVar

from nwqlib import Expectation, compare, solve
from nwqlib.algorithms import ApplicabilityError, ExpectationMethod
from nwqlib.algorithms.protocol import AlgorithmDescriptor, Method
from nwqlib.blocks import (
    SelectedConstruction, select_preparation, select_signed_pauli,
    transform_block,
)
from nwqlib.core.analysis import Result
from nwqlib.core.planning import Experiment, ObservationSpec, Plan
from nwqlib.ir import (
    Allocate, BlockCall, ClassicalValue, Definition, Measure, PortMap,
    Program, Register, Sequence,
)
from nwqlib.operators import ingest_pauli
from nwqlib.problems.inputs import ingest_vector


# The Result holds the estimate of <psi|P|psi>, scaled by |c|.
class HadamardResult(Result):
    value: float


class HadamardExpectation(Method):
    descriptor: ClassVar[AlgorithmDescriptor] = AlgorithmDescriptor(
        method="hadamard_expectation", version="1")

    def plan(self, problem, *, output, execution, shots, rng):
        # Only the default output, the normalized expectation of the
        # Problem's own observable, is what this circuit computes.
        if (not isinstance(problem, Expectation)
                or output != problem.default_output()
                or execution != "quantum" or shots is None):
            raise ApplicabilityError(
                "hadamard_expectation measures the normalized expectation "
                "of an Expectation Problem with shots")
        terms = tuple(problem.observable.pauli_terms().labels())
        if len(terms) != 1 or terms[0][1].imag != 0:
            raise ApplicabilityError(
                "hadamard_expectation measures one real Pauli term c P")
        # Prepare psi, put the ancilla in |+>, apply sign(c) P controlled
        # by the ancilla and undo the Hadamard. The ancilla's <Z> is then
        # sign(c) Re<psi|P|psi>.
        h = select_preparation("h", ingest_vector((1.0, 1.0)))
        blocks = (
            select_preparation("prep", problem.state),
            h,
            transform_block(
                "controlled_pauli",
                select_signed_pauli("pauli", problem.observable),
                control=True),
            transform_block("inverse_h", h, adjoint=True),
        )
        on_ancilla = (PortMap(port="system", wire="ancilla"),)
        nodes = {
            "allocate_ancilla": Allocate(wire="ancilla"),
            "allocate_system": Allocate(wire="system"),
            "prep": BlockCall(signature="prep",
                              ports=(PortMap(port="system", wire="system"),)),
            "h": BlockCall(signature="h", ports=on_ancilla),
            "controlled_pauli": BlockCall(
                signature="controlled_pauli",
                ports=(PortMap(port="control", wire="ancilla"),
                       PortMap(port="system", wire="system"))),
            "inverse_h": BlockCall(signature="inverse_h", ports=on_ancilla),
            "measure": Measure(wire="ancilla", result="z"),
        }
        nodes["root"] = Sequence(children=tuple(nodes))
        program = Program(
            root="root",
            registers=(Register(name="ancilla", width=1),
                       Register(name="system", width=len(terms[0][0]))),
            signatures=tuple(block.record.signature for block in blocks),
            classical=(ClassicalValue(name="z", dtype="bits", width=1),),
            definitions=tuple(Definition(id=name, node=node)
                              for name, node in nodes.items()),
        )
        return Plan(
            problem=problem, method=self, output=output,
            execution=execution, shots=shots, randomness=rng.snapshot(),
            construction=SelectedConstruction(
                program=program,
                selections=tuple(block.record for block in blocks)),
            experiments=(Experiment(
                name="hadamard", setting="ancilla_z",
                observation=ObservationSpec(kind="counts", shots=shots)),),
        )._bind(blocks=blocks)

    def analyze(self, plan, data, *, settings):
        if settings:
            raise ValueError("this Hadamard reconstruction has no post-hoc settings")
        (chunk,) = data.observations.chunks
        histogram = chunk.histogram()
        # Outcome 0 has Z = +1 and outcome 1 has Z = -1.
        mean = sum((1 - 2 * index) * count for index, count in zip(
            histogram.index_list(), histogram.weights.tolist())
        ) / chunk.returned_shots
        ((_, c),) = plan.problem.observable.pauli_terms().labels()
        return HadamardResult(
            plan_id=plan.content_id,
            construction_id=plan.construction.content_id,
            observation_id=data.observations.content_id,
            contribution_ids=(chunk.content_id,),
            value=abs(c.real) * mean,
        )


# <Y> of the normalized state (|0> + i|1>)/sqrt(2) is 1.
problem = Expectation(
    state=(1., 1j),
    observable=ingest_pauli((("Y", 1.),), num_qubits=1),
)
comparison = compare(
    problem, methods=(HadamardExpectation(), ExpectationMethod()),
    shots=2000, seed=7,
)
for row in comparison.rows:
    result = solve(row)
    print(row.method.descriptor.method, result.value)
```

```text
hadamard_expectation 1.0
finite_pauli_expectation 1.0
```

Both rows print 1.0 because the measured outcomes are deterministic for this state. `compare` plans every Method without measuring anything, keeps your order and chooses no winner ([Plan, compare and solve](scientist.md)).

## When the archive hooks are required

A Run on local Aer without a `directory` keeps its state in memory and writes no folder, so the GHZ Method of [Write a Method](#write-a-method) runs to its Result without archive hooks. The hooks are called in four situations.

- A Run with a folder, which keeps its state on disk, writes its Plan when it is created, and that write calls `save_archive`. A Run has a folder when `prepare` receives a `directory`, or when the backend launches work that outlives the process, which IBM Runtime, IonQ, Nexus, Slurm and NWQ-Sim do. Such a Run without a `directory` uses a folder under `~/.nwqlib/runs`.
- `result.save` calls `save_archive` and needs `result_type`, and `run.save` calls `save_archive`.
- `load_result(path, method=GHZMethod)` and `load_run(path, backend=..., method=GHZMethod)` call `load_archive`, and reading a saved Result needs `result_type`.
- `check-method` saves and reloads a temporary Result, so it needs all three.

Without the hooks, `prepare` for a Run with a folder raises `TypeError` before any submission, and `result.save` and `run.save` raise `TypeError` before writing anything.

Remove the folder of a failed `prepare` before retrying, because a failed `prepare` of a Run with a folder keeps that folder.

`FixedCircuitArchive` from `nwqlib.algorithms.authoring` provides both hooks. It saves the Plan's portable record (`plan.to_record()`), in which the Problem, Method and output appear as a type name and their fields, and the supplied circuit of the block as a QPY file beside it. Loading rebuilds the Plan and its block from these files without planning again. Put it first in the bases of a subclass that keeps the name `GHZMethod`, so that the later examples use this subclass, and name the Result class and the Method's own Records in three class attributes:

```python
from nwqlib.algorithms.authoring import FixedCircuitArchive


# Inherits descriptor, plan and analyze from the GHZMethod above.
class GHZMethod(FixedCircuitArchive, GHZMethod):
    # The Result class that result.save and a saved Result's reader need.
    result_type: ClassVar[type[Result]] = GHZResult
    # The Method's own Problem and output Records, which loading rebuilds
    # from their saved fields.
    problem_type: ClassVar[type] = GHZProblem
    output_type: ClassVar[type] = GHZCounts
```

The three attributes are annotated `ClassVar`, so they do not become fields of the Method. A built-in Problem (`Eigenproblem`, `ActiveSpaceProblem`, `LinearDynamics`, `LinearSystem`, `Expectation`, `SpectralEstimation` or `Optimization`) or output needs no declaration, because the archive saves its operator and state inputs in files of their own. It saves the SymPy objective and variables of an `Optimization` in a file as well, and loading reads them back as SymPy expressions only, so the Method's `analyze` can evaluate the objective of a reopened Plan. A Method whose Plan has a `reconstruction` record names its class in `reconstruction_type`.

`FixedCircuitArchive` needs `result_type` to reopen a completed Run. If the declaration is missing or does not name a `Result` class, `prepare` for a Run with a folder raises `TypeError` before submission.

Before `save_archive` writes any of its own files, it checks the Problem, the output, the `reconstruction` record, the Method's own fields, the inputs bound to the Plan and its blocks, and it raises `TypeError` for a part that the declarations cannot rebuild. That is the case for a Problem or output of an undeclared class, an operator or state input (`OperatorInput` or `StateInput`) inside the Method's own Records or fields, such as a `StateData` initial state, whose saved description holds none of its numbers, a Record such as a `Source` held in a field declared with `Any` or `object`, an input bound with `Plan._bind(**native)` and a block that `write_blocks` does not save, such as one bound to your own constructor or a block encoding from `select_block_encoding`. Such a Method writes `save_archive(plan, files)` and `load_archive(saved, files)` itself, with the readers and writers of the `files` argument ([supported protected extension hooks](algorithm_protocol.md#supported-protected-extension-hooks)). Loading would rebuild a Record held under `Any` or `object` as a plain dict and so change the Plan's content hash. For that part, declaring the field with the Record type, as in `dict[str, Source]`, is enough. A Run with a folder has already created that folder and its run log when `save_archive` runs, so a `prepare` refused this way leaves the folder, which you remove before retrying.

The saved data name each class by its module and qualified name, and loading imports none of them, so `load_result` and `load_run` receive the Method class. To reopen a Run or Result in another Python process, keep the Method and its Records in a module that both processes import, such as a file `ghz_method.py`. The test suite's [`tests/_ghz_method.py`](https://github.com/pnnl/NWQLib/blob/main/tests/_ghz_method.py) is such a module. It adds a `validate_plan` that accepts only distinct outcomes with one bit per qubit of the Plan, noisy outcomes included, and a `case()` for `python -m nwqlib check-method _ghz_method:case`, which runs from the `tests` directory of a source checkout, where that module can be imported. For your own module, use its import name.

With these hooks the same Method runs on a Run with a folder, and its Result and Run can be saved and reopened. Each target path must not exist yet:

```python
from nwqlib import load_result, load_run
from nwqlib.backends import AerBackend

# A directory makes the Run durable, and prepare writes its Plan through
# save_archive.
selected = plan(GHZProblem(qubits=3), method=GHZMethod(), shots=100, seed=7)
prepared = prepare(selected, directory="ghz-run")
with prepared.run as run:
    submit(prepared)
    result = run.wait()
# result.save calls save_archive, and load_result calls load_archive.
result.save("ghz-result")
restored = load_result("ghz-result", method=GHZMethod)
```

Continuing the example that saves the Result and the Run, the saved Run reopens from its folder with a backend and the Method.

```python
# load_run calls load_archive to rebuild the Plan.
with load_run("ghz-run", backend=AerBackend(), method=GHZMethod) as reopened:
    reopened.resume()
    print(reopened.exposure["completed"])
print(restored.counts == result.counts)
```

`run.exposure` is the work submitted so far ([exposure](glossary.md#exposure)), and its `completed` entry counts the finished jobs, circuits and shots. Resuming the reopened Run submits nothing, because its one experiment is already complete. The printed completed work is therefore still one job of 100 shots, and the restored counts equal the original ones.
