# Local Aer

<a id="local-aer-execution"></a>Aer runs NWQLib's circuits on your machine with Qiskit Aer. Install `nwqlib[aer]` and pass `AerBackend()` to `solve`:

```python
import nwqlib
from nwqlib.algorithms import ExpectationMethod
from nwqlib.backends import AerBackend

problem = nwqlib.Expectation(state=[1., 0.],
                             observable=[[1., 0.], [0., -1.]])
result = nwqlib.solve(problem, method=ExpectationMethod(), shots=128,
                      seed=7, backend=AerBackend())
print(result.value)  # 1.0: |0> is an eigenstate of Z with eigenvalue 1
```

`AerBackend()` is also the default backend when `solve` or `prepare` executes a quantum [Plan](glossary.md#plan), so `backend=` can be omitted. A classical Plan (`execution="classical"`) evaluates the [Method](glossary.md#method)'s numerical model on your machine and rejects a quantum backend. To save a run and reopen it later, use the four steps in [Run on any backend](backends.md#run-on-any-backend).

## Shots, seeds and limits

A Plan from `nwqlib.plan` fixes the output, sampling rule and randomness, and passing it to `solve` executes that same choice. Changing them requires a new Plan. The [Method determines what `shots` counts](scientist.md#exact-and-sampled-execution). In the example above, `ExpectationMethod` requests 128 shots per measurement [setting](glossary.md#setting). Guided QSCI distributes the requested shots across its circuits. The Run counts the circuits, shots and attempts it executes.

In an exact readout, Aer computes probabilities, Pauli expectations or amplitudes from the state without shot sampling, subject to numerical rounding. Many Methods select this readout by default when you omit `shots`.

The method and the backend draw from separate random streams of the Plan. `seed=None` records the entropy it resolved, and an integer seed records a reproducible choice. Fixed Aer seeds can repeat the same samples, so they do not establish independent samples. Reanalysis and reporting draw no new seed.

`ExecutionLimits` applies to local execution. Its default `simulator_memory_mb=None` uses the computer's physical memory, and if the platform cannot report that memory, Aer uses its own system-memory default. The width of a simulated circuit has no limit of its own. See [Run on a backend](prepared_execution.md) for cumulative limits and continuation.

A statevector simulation stores all amplitudes of the state, so its memory grows exponentially with the width even when the output is one scalar or a probability marginal. NWQLib runs the statevector simulation in double precision, so each amplitude is a 16-byte complex128 number. NWQLib leaves the simulation for counts at Aer's default precision.

Before a request for an output other than counts is counted against the Run's limits, the Run checks that its statevector simulation fits `simulator_memory_mb`. The check counts these arrays:

- the live state, $16\cdot 2^w$ bytes for $w$ qubits
- one more state for amplitudes
- $8\cdot 2^k$ bytes for probabilities on $k$ wires

A counts readout runs with the simulation method that Aer chooses, and Aer checks its memory itself. These limits do not constrain planning and are not a bound on process memory.

Aer uses the Run's current `simulator_memory_mb` for each circuit. The limit can change if you increase it or reopen the Run on a computer with a different default. For outputs other than counts, NWQLib checks the circuit against the new limit before submission. Aer checks a counts simulation itself after the attempt is counted ([Checks just before submission](prepared_execution.md#checks-just-before-submission)).

### Circuits that differ only in angles

In a Plan whose settings are all fixed before running, counts circuits that differ only in rotation angles, such as the rows of `LCHS(estimator="sampled_pairs")`, are built and translated for Aer once per group with the same gates, with the angles as parameters. Each circuit then binds its own angles and runs as its own attempt with the seed of its own row. Its [preparation record](glossary.md#preparation-record) keeps that seed and its values (`PreparedArtifact.template`).

A group shares one translation only when every operation that carries one of its angles is a Qiskit standard gate, such as `rz` or `crz`, because translating another operation, such as a `HamiltonianGate` whose time is one of the angles, can need the angle's value. The following circuits are each built and translated on their own:

- the circuits of any other group
- the circuits of a group without angles
- the circuits with exact readouts

So in a Plan that mixes counts and exact readouts, only the counts groups share a translation.

The shared translation keeps rotations whose angle is zero, which has two consequences:

- A circuit's operation count, and its counts for a given seed, can differ from those of a circuit translated for its angles alone.
- When a noise model assigns an error to the gate of such a rotation, Aer applies the error to the kept rotation too, so the distribution of the noisy counts can also differ.

## Run your own circuit

Aer executes the circuits that a method builds. A unitary `QuantumCircuit` that you supply enters a workflow as the state it prepares from the all-zero input. For example, pass it as the `state` of an `Expectation` problem. `ExpectationMethod` then builds readout circuits for the requested observable, and `solve` executes them on `AerBackend()`. See [inputs](inputs.md) and [Finite Pauli expectation](algorithms/expectation.md).

## Readouts {#readout-and-population}

The method chooses counts, Pauli expectations, probability marginals or amplitudes to match the requested scientific output. A scalar or marginal output does not export a full statevector. The physical solution vectors of QLS (quantum linear system solver) and LCHS (linear combination of Hamiltonian simulation), in the problem's own scale and units, use their amplitude reconstruction, including the [recovery scale](glossary.md#recovery-scale) and the original coordinate order. Counts do not recover a complex physical solution vector.

An exact probability, Pauli-expectation or amplitude readout is checked against a probability window, the roundoff window of exact execution. The window bounds to first order how far binary64 roundoff can move the total probability from one. It grows with the operation count and width of the circuit prepared for Aer, with a per-instruction constant derived for qiskit-aer 0.18.0, 0.18.2 and 0.18.4 ([derivation](ENGINEERING_CONSTANTS.md#numerical-guards-and-tolerances)). The operation count depends on control flow:

- Without control flow, the count is the number of instructions in that circuit, excluding save instructions, barriers and delays.
- With control flow, it is the full top-level instruction count, save instructions included.

The preparation record of each circuit also holds the error assessment of its output. Its `probability_window_exclusions` lists what the derivation does not bound, such as:

- supplied matrix, state or channel instructions
- measurement or reset
- control flow
- the label "amplitude-derived masses", for the probabilities that NWQLib derives from amplitudes

An installed Aer release other than 0.18.0, 0.18.2 or 0.18.4 adds the label "unchecked qiskit-aer version". An exclusion does not change the numeric window.

Pauli readout positions refer to the original instruction sequence. A readout at the position equal to the sequence length follows all those instructions, including measurements. A readout at an earlier position is not moved across measurements. An amplitude readout outside a trajectory requires that no measurement outcome conditions the evolution before the final measurements. In a circuit with control flow, whether measurement outcomes condition the state can be unknown, and successful execution does not establish an unconditioned state.

## Trajectory readout on Aer

Aer reads all points of a [trajectory](backends.md#trajectory-readout) in one simulation. Amplitude outputs keep the declared phase convention. Aer inserts each point's save instructions at the point before building the Aer circuit, and no operation after the last point executes. For a Pauli or probability output, Aer applies the point's tail, saves the values and, when a later point follows, applies the exact inverse of that tail.

A reduction is a statistic that a registered function, its reducer, computes from the state saved at a point. An amplitude point, or a reduction whose reducer is not registered as phase invariant, receives its saved state with the phase of its own circuit prefix, not the phase of the whole executed circuit. The preparation saves each phase correction factor. The preparation record saves an upper bound on the roundoff of the multiplication by that factor (`statevector_roundoff`), and every computation that uses the corrected state adds this bound to its [state-error budget](glossary.md#state-budget).

With a noise model, Aer supports sampled counts only, while trajectory readout requires noiseless pure-state simulation. After the circuit is built, a trajectory requires Aer's statevector simulation method.

Before preparation, the run checks the memory of the state during simulation, of every saved result and of the temporary workspace for marginals against `simulator_memory_mb`. The workspace is counted for the thread limit given to the simulator (`max_parallel_threads`), which the preparation records and a reopened run applies again.

When a local simulation returns a result that the run refuses to save, the run marks the submission failed and releases the output bytes set aside for it. The measurement itself stays [uncertain](glossary.md#uncertain).

## Noise {#noise}

Noise is explicit and applies to sampled counts:

```python
from qiskit_aer.noise import NoiseModel, ReadoutError

noise = NoiseModel()
noise.add_all_qubit_readout_error(
    ReadoutError([[0.95, 0.05], [0.10, 0.90]]))
backend = AerBackend.from_noise_model(noise)
plan = nwqlib.plan(problem, method=ExpectationMethod(), shots=128, seed=7)
noisy = nwqlib.solve(plan, backend=backend)
print(noisy.value)  # 0.921875
```

Without noise the same Plan gives 1.0. The noisy value 0.921875 was produced with Qiskit 2.6.0 and qiskit-aer 0.18.0, and another Aer release can give another value for the same seed.

Keep the model unchanged while you reuse this backend or its prepared circuits. The backend uses your `NoiseModel` object itself, without copying, serializing or hashing it during preparation. The backend's `noise_model_id`, a fresh UUID, identifies the model object that this backend holds, not the model contents.

For counts, preparation translates the circuit to the gate basis of the Aer simulator that the noise model selects, and the preparation record notes that translation. Raw noisy counts do not bound the physical bias. A request for exact expectations, probabilities or amplitudes with a noisy backend is rejected before preparation.

### Save and reopen a noise model

Keep the original backend configuration when reopening. The backend's JSON configuration alone contains no noise model that can be executed.

`run.save(path)` saves the model that the backend holds, even one that no circuit has used. It writes the public `NoiseModel.to_dict()` data with the model's basis gates, and the model's arrays in separate NPY files. The saved arrays keep their dtype, shape and values.

`load_run(path, backend=...)` restores the model as follows:

- It starts from the saved basis gates, so circuits prepared later are translated for the original Aer target.
- It rebuilds the quantum and readout errors from the saved data with Qiskit gate constructors and the saved parameters.
- It keeps the original `noise_model_id` and the saved cache contents.
- It attaches the rebuilt model to the reopened run's own copy of the backend configuration (`run.backend`) and leaves the backend passed to `load_run` unchanged.

A later run on the backend passed to `load_run` therefore uses the model that backend holds, and a configuration rebuilt from JSON holds no model. A new `from_noise_model(...)` call creates a backend with a new `noise_model_id` and does not replace the backend of a saved run.

## Inspect prepared circuits {#inspect-actual-prepared-circuits}

`nwqlib.estimate(plan)` adds up the resource formulas of the Plan without compiling a circuit. After preparation, `prepared.inspect_resources(index=0)` counts the operations of one prepared circuit without copying, compiling or executing it:

```python
from nwqlib.execution import ExecutionLimits

problem = nwqlib.Expectation(state=[1., 1.],
                             observable=[[0., 1.], [1., 0.]])
plan = nwqlib.plan(problem, method=ExpectationMethod(), shots=128, seed=7)
limits = ExecutionLimits(simulator_memory_mb=256,
                         max_total_circuits=1, max_total_shots=128)
prepared = nwqlib.prepare(plan, backend=AerBackend(), limits=limits)
with prepared.run as run:
    native = prepared.inspect_resources(index=0)
    compiled = prepared.inspect_resources(
        index=0, transpile_options={"basis_gates": ["u", "cx"],
                                    "optimization_level": 0,
                                    "seed_transpiler": 7})
    print(native["operations"])    # {'h': 2, 'measure': 1}
    print(compiled["operations"])  # {'u': 2, 'measure': 1}
    nwqlib.submit(prepared)
    print(run.wait().value)        # 1.0: |+> is an eigenstate of X
```

The returned mapping names the counted circuit and holds these entries:

- `basis` holds Aer's gate names after preparation.
- `operations` maps each top-level operation name to its count, including measurements, barriers, simulator saves, `Clifford` objects and user-defined gates. A composite gate or control-flow operation counts once under its own name, and its definition or body is not expanded.
- `total_operations`, `num_qubits`, `num_clbits` and `depth` describe the same circuit.

A nonempty `transpile_options` requests an extra compilation of a copy of the prepared circuit, from which simulator saves are removed before compilation. The `compiler` entry of the returned mapping records the Qiskit version and the effective options, and the copy does not replace the circuit that runs. `max_bytes` bounds the counted size of the options and of the collections that the inspection builds. The memory of compiler expansion, of the SDK's own workspace and of the whole process is not counted. These two arguments of `inspect_resources` control the inspection and do not run the circuit.

`prepared.circuits` returns copies of all prepared circuits for display, and `prepared.circuit(index)` one copy. Changing a copy cannot change what runs, and both inspection operations require an open run.

The run's preparation records and its trace (`run.trace`) record preparation, submission and completed work separately. A resource estimate or an operation count alone does not show that any of these later steps took place. See [Estimate resources](resources.md) for the distinction between planned counts and prepared circuits.

## Circuit instructions and caching {#native-instruction-semantics}

Aer follows the operation classes and definitions of the circuit. The instructions are handled as follows:

- A dense `UnitaryGate` is applied as its matrix. With a noise model whose gate basis omits that instruction, each dense `UnitaryGate` outside control-flow blocks is first replaced by its exact synthesis, once per distinct matrix in a run ([Exact synthesis of dense matrices](backends.md#exact-synthesis-of-dense-matrices)), and the preparation record's compiler entry names that step. Circuits prepared later from the same construction also reuse the translated gate.
- A custom gate named `measure`, `barrier` or another Aer instruction keeps its own definition.
- Supported nested definitions, including control-flow blocks, are translated in at most 10 decomposition passes (`AER_EXECUTION_DECOMPOSE_REPS`).
- An operation that cannot be resolved is rejected before submission instead of being run under a misleading name.
- Multiplexers with omitted diagonals or shortened control tables use their own defining circuit.

When final measurements are removed, the measurements that later classical instructions need are kept. Measurement counts read from the circuit describe Aer's translated circuit, separately from shots and simulator trajectories. For control flow, branch and loop execution counts are not inferred from the circuit text. A possible measurement need not execute, so a counts request can still fail with the backend's missing-readout error. Such unknown counts remain unavailable and do not become zero.

Within one run, preparation can reuse definitions it has already translated, each still associated with the gate it translates. Later submissions do not copy every expanded circuit into a permanent cache. To keep translated circuits and caches without a new synthesis, save and reopen the run ([Continue an interrupted run](run_archives.md)). Reopening a completed run returns its saved Result, and continuing unfinished work uses that run's saved progress.
