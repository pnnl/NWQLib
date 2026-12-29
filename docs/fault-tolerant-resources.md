# Estimate fault-tolerant resources

<a id="compile-and-project-fault-tolerant-resources"></a>Compile a small prepared circuit to Clifford+T gates, then project its cost on a surface-code machine. Compilation gives the T count, logical qubits and depth of the compiled circuit. The projection gives physical qubits and runtime under a fixed surface-code model with stated defaults ([Models and sources](#models-and-sources)). A resource estimate of a planned circuit can be projected the same way without compiling, when it counts one circuit execution and its T count is known ([Project a resource estimate without compiling](#project-a-resource-estimate-without-compiling)).

Compilation uses NWQEC ([github.com/pnnl/nwqec](https://github.com/pnnl/nwqec)), a toolkit for fault-tolerant circuit transpilation that synthesizes rotations with gridsynth ([Ross and Selinger (2016)](https://arxiv.org/abs/1403.2975v3)). NWQEC can also produce a Pauli-based circuit (PBC). The projection uses the resource estimator of the Microsoft Quantum Development Kit (QDK, [github.com/microsoft/qdk](https://github.com/microsoft/qdk)). For a plan of quantum Hamiltonian descent (QHD), `circuit_resources` estimates rotations and T gates without compiling or building the circuit ([Estimate QHD rotations and T gates without compiling](#estimate-qhd-rotations-and-t-gates-without-compiling)).

Compilation returns a separate `LogicalCompilation`, and the projection returns a separate `PhysicalProjection`. Neither changes the `Plan` (the [Method](glossary.md#method)'s chosen construction and its costs, computed before any circuit exists), its blocks or its measured observations. `plan`, `compare`, `estimate`, execution, reports and loading never call NWQEC or QDK.

## Install {#install}

Install the optional released dependencies. The examples prepare their circuits with Aer, so they also need the `aer` extra.

```bash
python -m pip install --only-binary=:all: "nwqlib[aer,nwqec,qre]"
```

For Python 3.14 on macOS arm64, first [build the NWQEC wheel](MAINTENANCE.md#macos-stable-wheels) and add `--find-links wheels` to the install command.

## Compile a prepared circuit {#compile-an-existing-selected-body}

H followed by RZ(0.1234) prepares a state whose X expectation is cos(0.1234). The `Plan` below measures it with eight shots. Preparing builds the circuit on Aer and submits no shots, and `compile_logical` compiles that circuit:

```python
from qiskit import QuantumCircuit
from nwqlib import Expectation, plan, prepare
from nwqlib.algorithms import ExpectationMethod
from nwqlib.backends.nwqec import LogicalCompilation, compile_logical
from nwqlib.operators import ingest_pauli

circuit = QuantumCircuit(1)
circuit.h(0)
circuit.rz(0.1234, 0)
observable = ingest_pauli([("X", 1)], num_qubits=1)
selected = plan(Expectation(state=circuit, observable=observable),
                method=ExpectationMethod(), shots=8, seed=7)
prepared = prepare(selected)
compiled = compile_logical(prepared, index=0, epsilon=1e-3)
prepared.run.close()
print(compiled)
compiled.save("compiled.json")
stored = LogicalCompilation.load("compiled.json")
```

```text
NWQEC 0.1.2: clifford_t, final_artifact
source=sha256:689ccba539ec608cea3458e700c4be3ef8bf51c0d8454bef3fc282e99c9d0cff; requested RZ epsilon=0.001
operations: 71 count [exact]
  basis=nwqec:clifford_t; lifecycle=prepared; population=one static compiler body; final_artifact
logical_width: 1 count [exact]
  basis=nwqec:clifford_t; lifecycle=prepared; population=one static compiler body; final_artifact
logical_depth: 71 count [exact]
  basis=nwqec:clifford_t; lifecycle=prepared; population=one static compiler body; final_artifact
t: 26 count [exact]
  basis=nwqec:clifford_t; lifecycle=prepared; population=one static compiler body; final_artifact
cx: 0 count [exact]
  basis=nwqec:clifford_t; lifecycle=prepared; population=one static compiler body; final_artifact
Requested RZ epsilon is not verified achieved precision or total algorithm error.
QASM2/compiler phase loss is not recovered; output is not a phase-faithful reusable block.
Original terminal readout is source metadata; no observations were acquired.
Operation/transport caps and timeout do not bound native internal RSS or synthesis work.
```

The compiled circuit has 26 T gates on 1 logical qubit, with 71 operations and depth 71 (NWQEC 0.1.2, Qiskit 2.6.0, macOS arm64). The counts are exact for this compiled circuit and describe one execution of it, not the plan's eight shots.

The `source` content hash identifies this preparation and differs from run to run. Repeated compiles of one circuit can give different Clifford counts, and hence different operation counts and depths. In the repeated compiles recorded under [NWQEC 0.1.2](dependency_issues.md#nwqec-012), the T count stayed the same.

Saving writes a new file and refuses to overwrite an existing one. Displaying, saving and loading a saved record compile nothing.

The input of `compile_logical` is either a prepared circuit of an open [Run](glossary.md#run) (`Prepared`) or a `LogicalCircuit` returned by `nwqlib.blocks.lower_qiskit`, which builds a Qiskit circuit from a Program and its bound blocks. With a `LogicalCircuit` input, `compile_logical` compiles blocks without an Aer Run and needs `index=0`. The index of a prepared circuit follows `prepared.circuits` and `prepared.setting_names`. A circuit released with `run.release_native()` is reloaded from its saved QPY copy (Qiskit's binary circuit format), as for `prepared.inspect_resources`, without building or transpiling it again.

The record keeps these items:

- the source content hash
- how the circuit was built
- the qubit layout
- the gate basis
- the mapping of terminal measurements
- the original readout and phase
- the digest of the input QASM
- the NWQEC version
- the requested and effective options
- the counts
- the output circuit
- the elapsed seconds

### Choose the target and precision

- `target` is `clifford_t`, `pbc`, `pbc_tfuse` or `clifford_reduction`. `count_only=True` works only with `clifford_t`. It records the synthesis-stage counts **before final fusion**, without an output circuit or a known depth, while a full compilation counts the final output circuit. These stages answer different questions. For example, H followed by H has two H gates before fusion and none after it.
- `rz_err` is `per-gate`, `total` or `relative`. An omitted `epsilon` becomes 1e-10 for `per-gate` and 1e-2 otherwise, and both the requested and the effective value are recorded. `keep_ccx` and `keep_cx` are fixed to `False`.
- The requested epsilon is not a verified achieved precision or a total algorithm error, and NWQEC is responsible for its precision behavior ([NWQEC 0.1.2](dependency_issues.md#nwqec-012)). Changing epsilon can change the synthesis counts, and optimizer rewrites need not make the count monotone in epsilon.

### What the input must be

Apart from its terminal measurements and simulator saves (Aer instructions that record the state or its probabilities without changing it), the circuit must be unitary. Terminal computational-basis measurements and recognized terminal Aer saves are removed from the compiler input only, and their original settings stay in the record. Reset, intermediate measurements or saves, classical control and other non-unitary instructions are refused. The size checks on nested gate definitions and their arrays apply ([Limits](#limits)).

Choose a construction whose gates export to QASM2, because an input that the QASM2 exporter or parser cannot handle is reported as unsupported. In particular, some nested gates with array parameters in the signed-Pauli encoding of the [block guide](blocks.md#compose-and-lower-a-pauli-encoding), once built as a Qiskit circuit, do not export directly through the current Qiskit QASM2 writer.

QASM2 and NWQEC transformations can discard global phase, and recording the source phase does not recover the phase the compiler dropped. The output is standalone data that is valid up to phase, **not a phase-faithful reusable block**. Where NWQLib applies the circuit coherently or under control, it uses the original construction.

PBC output keeps NWQEC's names `t_pauli`, `s_pauli`, `z_pauli` and `m_pauli` with their angles in the output QASM. Its terminal Pauli frame on all qubits is not the originally requested measurement. Its operations are not automatically T counts, and its depth stays unknown.

A saved `clifford_t` output can use `sx` and `sxdg` under `qelib1.inc`. Qiskit's `qasm2.loads` reads such text only with `include_path=qasm2.LEGACY_INCLUDE_PATH` and `custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS`.

### Limits

Each compilation runs in one child process, with these limits:

| Parameter | Default | What it limits |
| --- | --- | --- |
| `max_bytes` | `None`, the physical memory of the computer | The buffers that the calling process holds at once, namely the request and input, the compiler's printed diagnostics with their decoded text and the result |
| `max_operations` | No limit | The top-level input operations |
| `timeout_seconds` | No deadline | The deadline of the compilation |

The data of the input circuit, including nested gate definitions and their arrays, are checked separately against the same `max_bytes`. The output QASM text of a full compilation is counted four times against `max_bytes` before the child returns it, which covers the copies that the calling process holds at once. A count-only result is a short table of gate counts and has no output check.

These limits do not bound the compiler's internal memory or synthesis work. A timeout, or a failure to collect the compiler output, stops the child process, and no successful result is saved. Nothing is retried, and no limit is raised automatically.

## Project physical qubits and runtime {#apply-one-explicit-physical-model}

`estimate_physical` projects one full Clifford+T compilation through the fixed QDK model. This code continues the [compilation example](#compile-an-existing-selected-body):

```python
from nwqlib.backends.qre import PhysicalProjection, estimate_physical

projection = estimate_physical(compiled)
print(projection)
projection.save("projection.json")
stored_projection = PhysicalProjection.load("projection.json")
```

```text
Physical projection under QDK's serial logical-counts model:
3012 physical qubits; 0.000189 s; modeled error=1.1926e-06
3534 physical qubits; 0.000135 s; modeled error=6.004e-06
5772 physical qubits; 8.1e-05 s; modeled error=0.000487144
Conditional serial-T/measurement counts model; original Clifford schedule and T depth are omitted.
GateBased error 1e-4 and supplied timings are model assumptions, not measured calibration.
Only distances 3, 5 and 7 and the finite published factory table were considered.
Modeled execution error excludes rotation synthesis error and total scientific error.
```

Each line is one feasible configuration that QDK returns, with its physical qubits, runtime in seconds and modeled error. `entry.configuration_json` records its code distance, factories and qubit counts:

```python
import json

for entry in projection.entries:
    model = json.loads(entry.configuration_json)
    distance = next(node["parameters"]["distance"] for node in model["nodes"]
                    if node["transform"] == "SurfaceCode")
    counts = model["properties"]
    print(distance, counts["LOGICAL_COMPUTE_QUBITS"],
          counts["PHYSICAL_COMPUTE_QUBITS"], counts["PHYSICAL_FACTORY_QUBITS"])
```

```text
7 6 582 2430
5 6 294 3240
3 6 102 5670
```

The columns are code distance, logical qubits after QDK's layout, physical qubits of those logical qubits and physical qubits of the T factories. At distance 7, for example, 6 patches of `2*7*7 - 1 = 97` physical qubits give 582, and with the 2430 factory qubits the total is 3012. QDK's layout uses 6 logical qubits for the 1 logical qubit of this compiled circuit.

The projection accepts only a full Clifford+T compilation whose remaining gates are `id`, `h`, `x`, `y`, `z`, `s`, `sdg`, `sx`, `sxdg`, `t`, `tdg`, `cx`, `cz` or `swap`. Any other label is refused, including a controlled `sx` or a rotation at a Clifford angle, because this check reads no angles. The projection takes its counts from the compilation as follows:

- The T count is T plus T-inverse.
- The width is the compiled width.
- The measurement count comes from the original terminal measurements. A circuit without terminal measurements needs an explicit `measurement_count=...` as a model assumption. A simulator save does not become a hardware measurement, and an existing measurement mapping cannot be overridden.
- Rotation, CCZ and CCiX counts are zero because the accepted gate set has none of those gates, not because missing counts are taken as zero.

QDK's `LogicalCounts` input runs T gates and measurements one after another and leaves out the Clifford schedule and T depth of the source circuit. The results are therefore **conditional projections from counts**, not runtime estimates of the original optimized schedule.

A projection concerns one compiled circuit, and the plan's shots, repetitions and future adaptive measurements are not multiplied into it. For a `Plan` with several queries, `compile_logical(prepared, index=...)` compiles one query, and its projection covers that one circuit. Another query can have a different T count, and so can the same RWPE (random-walk phase estimation) query at another feedback angle.

An empty feasible set is a valid result. For a short enough workload, this model can find no factory that finishes within its modeled runtime, and the projection keeps the diagnostic output of the QDK process, capped in size. Distances, factories and the error budget are not widened automatically. The modeled execution error excludes unverified NWQEC synthesis error and other algorithm errors, so it is not total scientific accuracy.

## Project a resource estimate without compiling {#project-a-resource-estimate-without-compiling}

`estimate_physical` also projects a `WorkloadEstimate` counted in the `clifford_t` basis, so a planned circuit can be projected without building or compiling it. QDK's counts describe one execution of one circuit, and the estimate must count exactly that. Its `settings`, `shots` plus `exact_evaluations`, and `adaptive_rounds` must be exact and take one of two sets of values:

| Count | A construction without a terminal measurement batch | One setting run once |
| --- | --- | --- |
| `settings` | 0 | 1 |
| `shots` plus `exact_evaluations` | 0 | 1 |
| `adaptive_rounds` | 0 | 0 |

`adaptive_rounds` counts the [`Program`](glossary.md#program)'s declared `AdaptiveLoop` rounds, so a Method's iteration code outside the `Program` does not make this count nonzero.

Any other estimate is refused, so plan the circuit with `shots=1` or with exact readout, or compile it with `compile_logical`. Exact readout means that a simulator computes the values without shot sampling, subject to numerical rounding. This code continues the [compilation](#compile-an-existing-selected-body) and [projection](#apply-one-explicit-physical-model) examples:

```python
from nwqlib import estimate
from nwqlib.resources import ResourceContext

one_shot = plan(Expectation(state=[1.0, 0.0], observable=ingest_pauli([("Z", 1)], num_qubits=1)),
                method=ExpectationMethod(), shots=1, seed=7)
workload = estimate(one_shot, context=ResourceContext(basis="clifford_t"))
counted = estimate_physical(workload)
print(dict(counted.logical_counts)["tCount"], counted.t_interpretation, counted.count_population)
```

```text
0 exact one circuit execution (settings=1, acquisitions=1, adaptive_rounds=0)
```

The state |0> needs no gate and the Z measurement no basis change, so the T count is exactly zero, and the measurement count is the one terminal measurement of the one shot.

### When the T count is known

The T count is known when every block of the construction has an exact gate decomposition into Clifford and T gates, or declares a `ResourceLaw` for `t` in the `clifford_t` basis.

A block whose global phase is neither an exact multiple of pi/2 nor exactly ±pi/4 becomes, under control, an arbitrary phase on its control qubit, which is a single-qubit Z rotation up to global phase. Such a rotation has a T count only when the context selects a synthesis estimate. Each such rotation counts `ceil(3*log2(1/eps))` T gates when the context is `ResourceContext(basis="clifford_t", precision=Float64(value=eps), synthesis=TYPICAL_ROTATION_SYNTHESIS)`. This T count is the leading term of the typical count of [Ross and Selinger (2016)](https://arxiv.org/abs/1403.2975v3) for an ancilla-free single-qubit Z rotation to operator error eps.

With this context, the T count is labeled `estimate`, and it is not an upper bound, because the typical count has a further O(log log(1/eps)) term. The block's other gate counts become unavailable, because synthesis adds Clifford gates that the estimate does not count. `eps` is the precision of each rotation, so divide a total budget among the rotations before choosing it.

The T count is unavailable, and the estimate is refused, in these cases:

- A block has no gate decomposition. Qiskit circuit inputs, the direct preparation of a general vector and LCU (linear combination of unitaries) encodings have none.
- A block's gate list has a controlled H, Toffoli or CCZ gate.

Compile such circuits, including the H and RZ example of [Compile a prepared circuit](#compile-an-existing-selected-body), with `compile_logical`.

### Fields of the projection

The projection records these fields:

- `count_source` and `count_population` record where its counts come from.
- `t_interpretation` says how to read its T count.
- `requested_synthesis_epsilon` is the precision of each rotation.
- `synthesis_source` records the synthesis estimate.
- `rotation_count` is the number of arbitrary rotations.

Measurements follow the rule for a compilation. A positive measurement count of the estimate is the original terminal readout, and a count of zero needs `measurement_count`.

QDK's `PSSPC` transform uses a fixed 20 T states per rotation, whatever the precision, so rotations reach QDK as T gates and its rotation count is zero. If each of N rotations meets eps, their synthesis errors add to at most N eps (`rotation_error_sum`), which `modeled_error` does not include.

## Compile every setting of a Plan {#compile-every-setting-of-a-plan}

A `Plan` can measure several [settings](glossary.md#setting) with one circuit each. Examples are the queries of a sampled QCELS (quantum complex exponential least-squares) or RFE (randomized Fourier estimation) `Plan` (`shots=N`) and the measurement bases of an `Expectation`. A QCELS or RFE `Plan` with exact readout (`shots=None`) reads every query from one exact evaluation of its circuit (a `trajectory` readout), so it has one setting.

When a Plan's settings are fixed in advance, `prepare` prepares only the first setting by default, so only index 0 has a circuit. `prepare(..., settings="all")` prepares every fixed setting on local Aer without submitting, and `setting_names[i]` names the setting of circuit i.

ZZ and XX need different measurement bases, so the `Plan` below has two settings and two circuits. This code continues the [compilation example](#compile-an-existing-selected-body):

```python
zz_xx = ingest_pauli([("ZZ", 1), ("XX", 0.5)], num_qubits=2)
two_bases = plan(
    Expectation(state=[1.0, 0.0, 0.0, 1.0], observable=zz_xx),
    method=ExpectationMethod(), shots=8, seed=7,
)
prepared_all = prepare(two_bases, settings="all")
compiled_by_setting = {
    name: compile_logical(prepared_all, index=index, epsilon=1e-3)
    for index, name in enumerate(prepared_all.setting_names)
}
prepared_all.run.close()
for name, setting in compiled_by_setting.items():
    counts = {q.metric: q.fact.value.numerator for q in setting.quantities}
    print(name, counts["logical_width"], counts["t"], counts["cx"])
```

```text
group_0 2 0 2
group_1 2 0 2
```

Both settings compile to circuits on 2 logical qubits with no T gates and 2 CX gates.

Each compilation counts one execution of one circuit, and the `Plan`'s shots are not multiplied into it. For a readout other than `counts`, Aer checks that the simulation of each circuit fits `simulator_memory_mb` during preparation, even though preparing submits nothing. [Preparing every setting](prepared_execution.md#prepare-every-setting-before-measuring) requires that both the circuits and their shot counts be known in advance. RWPE, ADAPT-GCiM, Lanczos with `SensitivitySampling` and `FixedGCIM` or QFD with `PencilSampling` therefore refuse `settings="all"`.

## Estimate QHD rotations and T gates without compiling {#estimate-qhd-rotations-and-t-gates-without-compiling}

Compilation is limited to small circuits. A QHD `Plan` with `execution="quantum"` and the structured initial-state preparation, or none, records an upper bound on the arbitrary rotations of its circuit when it is planned. It records this bound in either encoding, without classifying any angle. `circuit_resources` classifies the angles and adds a T estimate for a stated synthesis budget, together with the circuit's separate error sources, without building the circuit:

```python
import sympy as sp
from nwqlib import plan
from nwqlib.algorithms.qhd import (
    QHD, QuadraticSchedule, UniformState, circuit_resources)
from nwqlib.problems import Optimization

x = sp.Symbol("x", real=True)
selected = plan(
    Optimization(objective=(x - sp.Rational(1, 5))**2, variables=(x,),
                 bounds=((-1.0, 1.0),)),
    method=QHD(num_grid_points=3, num_steps=1, total_time=0.17,
               trotter_order=1, schedule=QuadraticSchedule(gamma=0.0),
               initial_state=UniformState()),
    shots=8, seed=7,
)
record = circuit_resources(selected, synthesis_epsilon=1e-4)
print(record.arbitrary_rotations, record.exact_t,
      record.synthesis.t.value.value)
```

```text
8 2 392.90509710918684
```

This circuit has 8 arbitrary rotations and 2 exact T gates, and the leading-order estimate at a total budget of `1e-4` is 392.9 T. Preparing the same `Plan` and compiling it with `compile_logical(prepared, rz_err="total", epsilon=1e-4)` counted 348 T and T-inverse gates in the final circuit (NWQEC 0.1.2 and Qiskit 2.5.2). The [QHD guide](algorithms/qhd_resources.md#fault-tolerant-resources) states the counting convention, the budgeted Clifford replacement, the assumptions of the estimate and the totals over an augmented-Lagrangian run or a box refinement.

## Models and sources {#models-and-sources}

The fixed QDK model makes these choices:

| Choice | Setting |
| --- | --- |
| Physical gates | `GateBased`, error rate 1e-4, one- and two-qubit gate times 100 ns and measurement time 500 ns |
| Code | `SurfaceCode`, distances 3, 5 and 7 only, with its recorded default coefficients |
| Factories | `Litinski19Factory` finite published table ([Litinski (2019)](https://arxiv.org/abs/1905.06903v3)) |
| Trace transforms | `PSSPC(num_ts_per_rotation=20, ccx_magic_states=False)` and `LatticeSurgery(slow_down_factor=1.0)` |
| Error composition | UnionBound, `max_error=.01` |
| Execution controls | cache, trace backend, graph and post-processing disabled, telemetry off, one local child process, a deadline only when `timeout_seconds` is given |

`gate_time_ns` changes both gate times, and `measurement_time_ns` changes the measurement time.

The code-cycle and patch formulas are those of the `SurfaceCode` model in QDK 1.32.3 and 1.34.0 (`qdk/qre/models/qec/_surface_code.py`):

- One syndrome cycle takes `gate_time + 4*two_qubit_gate_time + measurement_time` (1000 ns at the defaults), and a logical cycle repeats it d times.
- A distance-d patch uses `2*d*d-1` physical qubits (`d*d` data and `d*d-1` syndrome qubits).
- The error rate of one lattice-surgery step on one patch is `0.03 * (p/0.01)**((d+1)//2)`, with p the largest of the H, CNOT and measurement error rates.

Reported runtime converts QDK's nanoseconds to seconds. Each entry records the source of its code and factory, the factory counts and the model properties. No price or measured hardware calibration is inferred.

QDK cites three papers for these formulas, without versions. The table below states, against the versions given, which parts of the model each paper supports. The rest is QDK's own modeling choice.

| Step | Source | Location | Code |
| --- | --- | --- | --- |
| Surface-code patch size `2*d*d - 1`, with `d*d` data and `d*d - 1` syndrome qubits | QDK 1.32.3 `SurfaceCode.provided_isa` (`qdk/qre/models/qec/_surface_code.py`), whose comment cites [Horsman et al. (2012)](https://arxiv.org/abs/1111.4022v3) without a version (checked against v3) | Sec. 7.1, pp. 18–20 (same section in v1 and v2). Details in the note below the table | `backends.qre._estimate_qdk` |
| Syndrome cycle of one one-qubit gate time, four two-qubit gate times and one measurement time, repeated d times per logical cycle | QDK 1.32.3 `SurfaceCode.provided_isa`, whose comment cites [Wang et al. (2011)](https://arxiv.org/abs/1009.3686v1), Fig. 2, without a version (checked against v1, the only version) | Figs. 1(b) and 2, p. 1. Details in the note below the table | `backends.qre._estimate_qdk` |
| Logical error rate `0.03 * (p/0.01)**((d+1)//2)` per patch and lattice-surgery step, p the largest of the H, CNOT and measurement error rates | QDK 1.32.3 `SurfaceCode.provided_isa`, whose comments cite [Fowler et al. (2012)](https://arxiv.org/abs/1208.0928v2), Eqs. (10) and (11), without a version (checked against v2), and [Wang et al. (2011)](https://arxiv.org/abs/1009.3686v1) for the threshold, also without a version | [Fowler et al. (2012)](https://arxiv.org/abs/1208.0928v2), Sec. VII, Eqs. (10) and (11), p. 11 (same numbers in v1). Details in the note below the table | `backends.qre._estimate_qdk` |
| Magic-state factory table | QDK 1.32.3, `qdk/qre/models/factories/_litinski.py`, the published table of [Litinski (2019)](https://arxiv.org/abs/1905.06903v3) | `Litinski19Factory` | `backends.qre._estimate_qdk` |

**Patch size.** The rotated lattice of [Horsman et al. (2012)](https://arxiv.org/abs/1111.4022v3), Sec. 7.1, has `d*d` data qubits, and its d = 5 and d = 3 examples have `d*d - 1` independent stabilizers. One syndrome qubit per stabilizer gives `2*d*d - 1`. The paper also notes that at d = 3 reusing the four central syndrome qubits reduces the patch to 13 qubits, which QDK does not model.

**Syndrome cycle.** In [Wang et al. (2011)](https://arxiv.org/abs/1009.3686v1), Fig. 1(b) orders the four CNOT layers, and Fig. 2 measures one stabilizer with four CNOTs between two syndrome measurements, without initialization gates. The one-qubit gate time, which QDK calls ancilla preparation, is QDK's addition. The d cycles per logical step match [Horsman et al. (2012)](https://arxiv.org/abs/1111.4022v3), Sec. 6, which requires d rounds of error correction after each operation.

**Logical error rate.** [Fowler et al. (2012)](https://arxiv.org/abs/1208.0928v2), Sec. VII, Eqs. (10) and (11), give the empirical approximation P_L ~ 0.03 (p/p_th)**d_e with d_e = (d+1)/2 for odd d and d/2 for even d. There P_L is the rate of logical X errors per surface-code cycle, fitted with p_th = 0.57% for that paper's circuits. The paper's footnote 14 says logical Z errors occur at about the same rate.

QDK keeps 0.03, uses p_th = 0.01 and applies the rate per lattice-surgery step of d cycles. [Wang et al. (2011)](https://arxiv.org/abs/1009.3686v1) reports thresholds of 1.1% to 1.4% (abstract, pp. 3–4), so 0.01 lies below them and is QDK's choice.

## Versions and platforms {#versions-and-platforms}

The stable extras install NWQEC 0.1.2 and QDK 1.34.0. Compilation, projection and saved records were checked with Python 3.14.10 on macOS arm64, using a locally built NWQEC wheel. The fixed projection model also supports QDK 1.32.3, which was tested with Python 3.12 on macOS arm64 and Ubuntu Linux aarch64. Archived projections report the QDK version that produced them.

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Fowler, A. G., Mariantoni, M., Martinis, J. M., & Cleland, A. N. (2012). Surface codes: Towards practical large-scale quantum computation. Physical Review A, 86, 032324. [arXiv:1208.0928v2](https://arxiv.org/abs/1208.0928v2)
- Horsman, D., Fowler, A. G., Devitt, S., & Van Meter, R. (2012). Surface code quantum computing by lattice surgery. New Journal of Physics, 14, 123011. [arXiv:1111.4022v3](https://arxiv.org/abs/1111.4022v3)
- Litinski, D. (2019). Magic state distillation: Not as costly as you think. Quantum, 3, 205. [arXiv:1905.06903v3](https://arxiv.org/abs/1905.06903v3)
- Ross, N. J., & Selinger, P. (2016). Optimal ancilla-free Clifford+T approximation of z-rotations. Quantum Information and Computation, 16(11–12), 901–953. [arXiv:1403.2975v3](https://arxiv.org/abs/1403.2975v3)
- Wang, D. S., Fowler, A. G., & Hollenberg, L. C. L. (2011). Quantum computing with nearest neighbor interactions and error rates over 1%. Physical Review A, 83, 020302(R). [arXiv:1009.3686v1](https://arxiv.org/abs/1009.3686v1)
