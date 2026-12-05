# Engineering constants {#engineering-constants-registry}

This page records the engineering constants of NWQLib: guards, tolerances, safety factors, schedule defaults and work and byte budgets. Each entry gives the value, the site (code location) that defines it, the reason for the value and the condition for revisiting it. The code at that site carries a matching comment ([contribution policy](FRAMEWORK.md#documentation-and-commenting-standard)). Constants taken from papers, such as `(23/48) 4^n` and the Jacobi-Anger coefficients, are documented with their source equations in docstrings. Sites are paths from the repository root.

The entries distinguish derived formulas from untuned defaults. A finite tolerance can define which inputs a numerical check accepts, or it can define a chosen approximation. In either case it does not certify the physical result. No default listed here is a reason to add a check of a matrix property that needs the dense matrix.

## Defaults that change your results

These defaults decide the size, accuracy or stopping point of a computation. The linked section gives each value and its reason.

| Defaults | What they decide | Section |
| --- | --- | --- |
| `ExecutionLimits`: `simulator_memory_mb`, `max_total_circuits`, `max_total_shots` | The memory of a local simulation, and the circuits and shots of one [Run](glossary.md#run) | [Explicit workflow and reference controls](#explicit-workflow-and-reference-controls) |
| `max_bytes=None` | The byte limit of arrays held in memory and of files written to disk. With `None`, arrays in memory are limited by the computer's physical memory, and files on disk have no limit | [Shared byte default](#shared-byte-default) |
| `ExpectationMethod.max_products`, `ExpectationMethod.sampling_shots` | Classical work of an expectation value, and the shots per measured group for a requested sampling error | [Expectation](#expectation) |
| Lanczos `krylov_dimension` and overlap cutoff | Size of the Krylov subspace and which projected directions the solve keeps | [Chebyshev Lanczos defaults](#chebyshev-lanczos-defaults) |
| LCHS (linear combination of Hamiltonian simulation) `approx_tol`, kernel exponent, source-time quadrature and Low–Somma shift | Error allocated to the kernel integral and its quadrature, and the work of the source term | [LCHS defaults and error allocation](#lchs-defaults-and-error-allocation) |
| QPE (quantum phase estimation) schedules of QCELS (quantum complex exponential least-squares), SPE (statistical phase estimation), RFE (randomized Fourier estimation) and RWPE (random-walk phase estimation), automatic time step and `minimum_overlap` | Number of times, draws or steps, the evolution time and the verification overlap | [QPE defaults](#qpe-defaults) |
| QLS (quantum linear system solver) target margin, condition-number floor and residual check | The polynomial that approximates the inverse and its phase synthesis | [QLS `1/x` polynomial and phase pipeline](#qls-1x-polynomial-and-phase-pipeline), [QLS construction and readout limits](#qls-construction-and-readout-limits) |
| ADAPT-GCiM `theta`, `t_user`, `max_iterations` and stopping tolerances | Selection rounds, the working basis and when ADAPT stops | [ADAPT-GCiM defaults and tolerances](#adapt-gcim-defaults-and-tolerances) |
| QFD (quantum filter diagonalization) `overlap_cutoff` | Which overlap directions the projected solve keeps | [QFD defaults and limits](#qfd-defaults-and-limits) |
| QSCI (quantum-selected configuration interaction) `caps`, spin-partner tolerance and measured-space stop | Which determinants are selected and when the correction stops | [QSCI selection tolerances and limits](#qsci-selection-tolerances-and-limits) |
| QHD (quantum Hamiltonian descent) Method defaults, box refinement and augmented-Lagrangian defaults | Grid, steps, time, schedule, initial state, refinement levels and the constrained outer loop | [QHD Method and refinement defaults](#qhd-method-and-refinement-defaults), [QHD augmented-Lagrangian defaults](#qhd-augmented-lagrangian-defaults) |
| Example notebook sizes and settings | Problem sizes, qubit counts and run times of the examples | [Example instance sizes](#example-instance-sizes) |

## Terms used on this page

| Term | Meaning |
| --- | --- |
| admission | The check, made before work starts, that accepts or rejects an input, a planned operation or its data against a limit or a domain. Section and row names and code names such as `AdmissionLimits` use this word |
| work unit | A counted scalar or element operation of a size formula, used by limits such as `max_work` ([glossary](glossary.md#work-units)). It is a planning quantity, not measured CPU time |
| formula, law | A formula that gives a gate count, work count or byte count from the problem sizes. Section and row names call it a law |
| allowance | An amount added to a formula for objects the formula does not count |
| envelope | An upper bound |
| census | A count of gates, Pauli terms, term pairs or objects that a formula or a check uses, or the table that holds such counts. Code names such as `_census` and `census_structure` use it for the Pauli commutation table, and Lanczos code names and messages use it for the table of Pauli source rows of the Lanczos readout |
| Pauli commutation table | The anticommuting Pauli pairs, one row of later partners per term, and the nested commutation indicators formed from their masks, which a Trotter or QPE error bound uses. The commutator count evaluates that bound from them |
| preparation record | The record (`PreparedArtifact`) that a backend writes about the circuit or classical routine it prepared and executed |
| classical routine | A classical computation that a backend runs in place of a circuit, such as the QHD evolution by `expm_multiply`, recorded as a `KernelApplication`. The [glossary](glossary.md#host-kernel), section names, code names and some rows call it a host kernel or kernel |
| backend instruction | An instruction of a circuit in the form that the backend executes, after translation to its gate set |
| chunk | One part of the observations of a Run, held as an `ObservationChunk`. Elsewhere, a block of entries that a routine processes at one time |
| resource fold | The summation of per-block resource counts into the totals of a [Program](glossary.md#program) (`src/nwqlib/resources/fold.py`) |
| run log | The log file in which a Run records its rows (`src/nwqlib/_run_journal.py`). Section names call it the journal |
| identity JSON | The JSON text of a record whose UTF-8 bytes `Record.content_id` hashes ([Record identity JSON](#record-identity-json)) |
| qualified | Checked by measurement on the named interpreter and library versions |
| u | The binary64 unit roundoff, `2**-53` |
| RSS | Resident set size, the physical memory that a process occupies |
| slot | A gate position that a CX or rotation count formula counts ([glossary](glossary.md#slot)), or an address slot of a SELECT, one computational basis state of its address register ([LCHS guide](algorithms/lchs.md#solve-a-linear-ode)) |
| frontier | In `nwqlib.search`, the set of nondominated Plans (the Pareto front) |
| lowering | Circuit construction, the building of the Qiskit circuit of a Program. Section and row names use this word |
| native | In the form of the Qiskit circuit or of the backend that runs it. Section and row names use this word |
| charge | An error contribution or a counted amount. Section and row names use this word |

## Shared limits

These limits and numerical windows are shared by the Run and by several [Methods](glossary.md#method).

### Explicit workflow and reference controls

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| `execution.py::ExecutionLimits.simulator_memory_mb` | `None` | `src/nwqlib/execution.py` | Optional local limit. The default uses the computer's physical memory as the simulator allowance, and the width of a simulated circuit has no limit of its own. Details in the note below the table. |
| `_prepared_execution.py::Run.wait(poll_interval=1.)` | 1 second | `src/nwqlib/_prepared_execution.py` | Untuned pause between two `resume` passes. Each pass refreshes every pending provider job once, so the interval sets the status-request rate. It has no scientific meaning. Revisit for a provider rate limit or a latency requirement. |
| `execution.py::ExecutionLimits.max_total_circuits` / `max_total_shots` | Both `None`. `execution.py::PAID_BUDGETS` is 512 circuits and 1,000,000 shots | `src/nwqlib/execution.py` | A Run on Aer or the local NWQ-Sim runner, which cost nothing, keeps both unset. Details in the note below the table. |

**`execution.py::ExecutionLimits.simulator_memory_mb`.** The memory that a simulation needs is compared with this upper bound. The limit is not memory set aside in advance. Physical memory is a capacity estimate, not a reservation of currently free memory.

For example, a 20-qubit complex128 statevector needs 16 MiB.

How the memory of a simulation is bounded depends on the backend:

- On Aer, `AerBackend.admit_simulation_memory` checks a readout other than counts before it is charged. It counts the live state of `16*2**w` bytes, one more state for amplitudes and `8*2**k` bytes for a probability marginal on k wires. Aer receives the limit as `max_memory_mb`, its cap on quantum-state storage, which is not a bound on the resident set size (RSS) of the process. The live and saved simulator states of a trajectory are checked against it before preparation.
- The local NWQ-Sim backend is bounded by its own buffer limit and representable widths.
- The Slurm backend is bounded by its own byte limits.

**`execution.py::ExecutionLimits.max_total_circuits` / `max_total_shots`.** A Run on any other backend, which may bill for circuits and shots, fills an unset limit from `PAID_BUDGETS` before its run log header is saved (`with_paid_budgets`). The QHD layers that run several Runs fill them once for the whole layer. The two limits count as follows:

- The circuit limit applies separately to the number of circuit preparations and to the number of attempts to run circuits.
- The shot limit bounds the total shots set aside, including those of attempts with an unknown outcome.
- Attempts that failed, that are set aside but not yet run, or whose outcome is unknown remain counted.

Increase either limit for an explicitly intended workload, not to hide a rejected one.

### Shared byte default

Every `max_bytes` argument and field defaults to `None`, and a Method or record stores `None`, so a [Plan](glossary.md#plan) has the same content hash on every computer. What `None` means depends on where the data are held:

- For arrays held in memory, `None` means the physical memory of the computer that runs the operation, read when the operation checks its known arrays (`src/nwqlib/_limits.py::memory_limit`). This covers input and workspace arrays whose sizes are known before allocation, amplitude access, inspection of prepared circuits, and the data that NWQEC and QDK exchange with NWQLib through a child process, which the parent holds in memory. Where the platform does not report its memory, no byte check is made.
- For data written to disk, `None` sets no limit, because the physical memory says nothing about disk space. This covers a Run folder, a saved [Result](glossary.md#result), a saved `LogicalCompilation` or `PhysicalProjection` and an OpenQASM file.

An explicit value applies as given, also above the physical memory. A byte limit is separate from work counts, timeouts and process RSS.

### Byte-accounting conventions

`src/nwqlib/evidence/_work.py::BOOKKEEPING_BYTES` is H0 = 65536, an explicit engineering allowance for scalar bookkeeping, ndarray headers, iterators and fixed sort stacks on the checked 64-bit CPython/NumPy stack. It is not a bound that holds for every interpreter or for the process RSS. Python objects whose number depends on the input are counted separately. Allocator fragmentation, library thread pools and Qiskit synthesis are accounted for separately.

`src/nwqlib/algorithms/qhd/binary.py::_integer_storage` is L(b) = 32 + 4 ceil(max(1, b)/30), a conservative byte count for one Python integer of at most b magnitude bits on this stack. CPython uses thirty magnitude bits per four-byte digit, and the 32 covers its header above the observed 28-byte minimum.

The byte counts follow these conventions:

- Numerical arrays use eight-byte float64, int64, uint64 and intp entries, sixteen-byte complex128 entries and one-byte Boolean entries.
- Saved payload, incremental workspace, peak simultaneous memory and archive size are distinct quantities.
- B_held denotes the other allocations, already accepted by an earlier check, that stay live in the phase being checked, with a shared buffer counted once.

The Pauli plan classification check below uses these conventions. Revisit on another interpreter or NumPy stack, or when measurements check these allowances.

### Exact evidence integer representation

Certificates, outward bounds and exact checks compute with `fractions.Fraction` (`src/nwqlib/evidence/_work.py::exact`) and set no limit on the size of its integers. These integers grow with the binary64 exponents of the inputs, whose denominators are at most 2**1074, and with the number of inputs. A value saved in a record must be representable in the record.

A record writes an integer as a decimal JSON number and holds the integers of at most 4300 characters, sign included, `-10**4299 < value < 10**4300` (`core.records.storable_integer`). Both readers of a saved record read this range exactly:

- `Model.model_validate_json(text)`, which reopens the output of `model_dump_json()`, reads a number of at most 4300 characters with its sign.
- Python's `json` module, which the library's Plan and Run folders use, converts at most 4300 digits without the sign.

The negative end follows the measured behavior of the locked Pydantic version, and `tests/test_core_records.py` checks both readers at both ends. Within this range, `model_dump_json()` with `Model.model_validate_json(text)`, and the Plan and Run folders, reopen every integer a record accepts exactly.

A JSON reader of another language or tool may read a large integer as a floating-point number, which is outside this contract. Python's `json` reads such an integer at its default settings. A value outside the range is rejected when a `Rational` or a Program is built. The code that produces forecasts and evidence records such a value as unknown or unavailable, with its reason.

An Expectation output scaled by a declared `PhysicalScale` `2**e` is decided from its binary exponent before `2**e` is formed ([Quadratic-form recovery](#quadratic-form-recovery)). See [Error evidence internals](error_evidence.md#exact-scalar-arithmetic).

### Numerical guards and tolerances

#### Probability windows of exact execution

`NUMERICAL_RELATION_RTOL = 1e-12` in `src/nwqlib/_validation.py` is a dimensionless input convention with three uses:

- the tolerance at the endpoint one for probabilities and masses of classical routines that have no derived window of their own
- the floor of the circuit and `expm_multiply` windows below
- subset-mass comparisons

It is not a forward-error bound or a PSD certificate. Unnormalized subset masses scale the relative window by `max(1, whole_mass)`. Revisit for changed precision or units, without enlarging a window in response to a failed check.

##### The circuit window and its per-instruction constants

`exact_probability_window(G, n, per_operation=c)` in `src/nwqlib/_validation.py` is the allowed gap between one and the sum of the probabilities of one exact binary64 statevector:

```text
max(NUMERICAL_RELATION_RTOL, (c*G + 2**(n+1) + 10)*u)
```

In this formula:

- G is the backend instruction count in the preparation record. On Aer, it counts the backend instructions that evolve the state for a coherent readout, without save instructions.
- n is the circuit width.
- u = 2**-53.

`PreparedArtifact.probability_window` evaluates the window for one preparation record and takes c from the record's target:

- for Aer 0.18.0, 0.18.2 and 0.18.4, `AER_STATEVECTOR_ROUNDOFF_PER_OPERATION`, about 6957
- for NWQ-Sim CPU/SV, `NWQSIM_CPU_SV_ROUNDOFF_PER_OPERATION`, about 164
- for any other target, Aer's constant, the larger one

Each constant is a first-order worst-case bound on how much one backend instruction can change the squared state norm through binary64 roundoff. It is derived, not fitted. It assigns to the instruction its worst inexact fold into a fused matrix, its worst applied block and the entry error of a parameterized gate matrix, and doubles the sum for the squared norm. Each term is derived from `gamma_n = n*u/(1-n*u)` of [Higham (2002)](https://doi.org/10.1137/1.9780898718027), Lemma 3.1, and from the inspected simulator sources (comment above the constants in `src/nwqlib/_validation.py`).

An m-term complex inner product in any summation order has error at most sqrt(2)*gamma_(2m) times the sum of its |products|. Above Aer's default fusion threshold of 14 qubits, Aer folds instructions into fused matrices on at most five qubits. Each fused matrix starts from the identity, so its first fold is exact, and G instructions give at most G - 1 inexact folds and at most G applied blocks. Aer's worst fold is a dense five-qubit instruction folded after another operation, about 2896 in 2-norm per unit u. Its worst application is a dense five-qubit fused block, 512, and its gate-entry term is about 70.

The NWQ-Sim runner sends only U and CX gates, and NWQ-Sim's fusion (commit `efd0226`, `include/circuit_pass/fusion.hpp`) builds gates on at most two qubits, so its terms are about 45, 23 and 14.

The readout term `2**(n+1) + 10` covers summing at most 2N amplitude products into a probability total or Pauli expectation for `N = 2**n`, by any summation tree or a compensated sum. It also covers one multiplication of the state by a global phase.

QHD pools the bins of several exact observation chunks with running sums. Before it compares its masses, it adds `QHDAnalysis.pooled_summation_roundoff`, (M + 2)*u for M pooled bin values, to the largest chunk window.

Circuits of up to 2,659,881 backend instructions missed normalization by up to 6.1e-12, about `0.02*G*u`, which a fixed 1e-12 window rejects (default QCELS schedule of the eight-qubit H4 problem on Aer, nine qubits with the ancilla, qiskit-aer 0.17.2 on macOS arm64). Their windows reach about 2.1e-6, and no miss exceeded 3.6e-5 of its window.

The amplitude-summation term alone is `2*N*u`, where `N=2**q` and `u=2**-53`. At q20 it is about `2.33e-10`, with 16 MiB of complex128 state data. At q50 it is `.25`, while the full `gamma_(2N)` is `1/3`, so the first-order term no longer approximates it closely. At q52 the term reaches one and the gamma formula's denominator is zero. These scalar evaluations illustrate the model's range. They are not a test of any backend and establish no large-state allocation. The complete window also needs its instruction and readout terms and the recorded platform assumptions.

##### What the window does not bound

The derivation assumes cos, sin and the complex exponential of an imaginary argument are accurate to one ulp. The preparation record's `probability_window_exclusions` lists what the derivation does not bound. The numeric window is the same with or without exclusions.

For Aer, the list names these operations wherever they occur in the backend circuit, including after the readout:

- supplied matrix, state or channel data (`unitary`, `diagonal`, `multiplexer`, `initialize`, `set_statevector` and noise instructions), whose own unitarity or normalization defect is an input property
- mid-circuit `measure` and `reset`, which renormalize the state
- control flow, whose executed instruction count is data dependent
- a phase-sum gate whose |parameters| sum exceeds `PHASE_SUM_LIMIT`, as `"<name> phase sum"`

A dense `unitary`, `kraus` or `quantum_channel` on seven or more qubits also exceeds the per-instruction constant.

An amplitude readout of either simulator lists "amplitude-derived masses", and so does a trajectory of either simulator with a reduction point. A `Reducer` whose own arithmetic bounds those masses resolves the label (`Reducer.state_error_resolutions`, [Projected scalar reduction](#projected-scalar-reduction)). NWQLib forms the masses recorded with an amplitude observation through BLAS NRM2 (`stable_vector_norm` in `reduce_amplitudes`), whose summation algorithm depends on the installed BLAS. QHD also decodes the saved amplitudes with NumPy absolute values and sums. Neither way of forming these masses is derived here. The QHD tie window ([QHD most probable point and tie window](#qhd-most-probable-point-and-tie-window)) bounds only the decoder's individual point probabilities.

The version and setting checks add these labels:

- An Aer release other than 0.18.0, 0.18.2 or 0.18.4 lists "unchecked qiskit-aer version".
- An NWQ-Sim runner whose revision does not descend from commit `efd0226` lists "unchecked NWQ-Sim revision".
- A descendant whose derivation sources differ from `efd0226` lists "changed NWQ-Sim roundoff sources" (`_ROUNDOFF_SOURCES` and `_ROUNDOFF_BASE_REVISION` in `src/nwqlib/backends/nwqsim.py`).
- An optimization level other than the adapter's default (0 for NWQ-Sim and IonQ, 1 for IBM and Nexus) lists "optimization_level", also on the record of a counts readout. The error numbers of such a record are a reference, and its operation count describes the compiled circuit.

An empty tuple means the whole execution lies inside the derivation. `None`, for classical routines and for counts at the default optimization level, means no assessment.

Revisit the constants when the Aer or NWQ-Sim version changes its fusion, kernels or gate-matrix construction, or when a library path needs a bound for supplied matrices.

##### Direct state preparation on Aer

A noiseless Aer statevector execution receives its whole initial state through one `set_statevector` in place of the preparation circuit (`backends/qiskit_aer.py::_initial_state`) when all of these hold:

- its effective simulator method is `statevector`
- its circuit opens with a library direct state preparation (`DirectPreparationGate`, the form in which circuit construction holds a `qiskit.direct` preparation)
- its executed prefix contains that preparation, so that at least one readout point follows it

The initial state is the prepared vector v on its wires and `|0>` on the others. An exact Aer readout translates and runs only the instructions before its last readout point. A readout that observes only at boundary 0 therefore neither sets nor builds the preparation, and the record has no `initial_state_error`.

Aer multiplies its initial state by the executed circuit's global phase before the first instruction, and `set_statevector` overwrites that state. The set vector is therefore v multiplied by the binary64 factor `exp(i*theta)` of that phase (`_set_initial_state`). This product takes the place of Aer's multiplication of `|0>` by the phase, the one global-phase product that `native_state_error` and `exact_readout_roundoff` already count. The factor is NumPy's complex exponential, under the same one-ulp assumption. The absolute rounding of subnormal components multiplied by it lies outside this relative model, as it does for every instruction.

It was established on examples that Aer applies the phase before `set_statevector` overwrites the state. Without the factor, the exact amplitude readouts of QLS and LCHS test cases differ by a global phase, and with it they pass. The saved state equals v in every binary64 word, directly and after a QPY round trip, and a following counts sample draws the same random sequence as without the instruction. This was checked with Aer 0.18.0 on a two-qubit vector whose squared norm exceeds one by 3.6e-12. These are checks of examples, not of Aer's source.

The ideal circuit then starts from v rather than from the unit state `psi = v/||v||_2`. With `S = ||v||_2**2`, the following holds:

```text
||v - psi||_2 = |S - 1|/(||v||_2 + 1) <= |S - 1|
```

The total probability of v differs from one by `|S - 1|`. `initial_state_defect` in `src/nwqlib/_validation.py` bounds `|S - 1|` from the binary64 sum `S_hat` of the squares of the `m = 2*len(v)` real components.

`|S_hat - S| <= gamma_m*S + m*eta` with `eta = 2**-1074` gives:

```text
|S - 1| <= (|S_hat - 1| + gamma_m*S_hat + m*eta)/(1 - gamma_m)
```

This bound is evaluated in exact rational arithmetic and rounded upward, a bound on the actual vector. The other operations are unitary and carry this distance unchanged. The preparation record therefore keeps the bound as `initial_state_error`, and `PreparedArtifact.state_error` and `probability_window` add it, rounded upward, to their terms for the other operations. Those terms remain first-order (`native_state_error`), so the sum is a first-order bound. G counts the `set_statevector` as one operation, one more than it applies.

Only this `set_statevector` leaves `probability_window_exclusions`. Any other `set_statevector` and `initialize` remain exclusions, and a direct preparation after the first instruction, or its controlled or inverse form, keeps its circuit. When the live state, the set vector with Aer's copy of it (`32*2**n` bytes) and the saves do not fit `simulator_memory_mb`, the preparation also keeps its circuit.

The set vector carries the phase factor and does not give v back bit for bit, and a direct preparation built from it can have other gates. For v = `(1, 2, 3, 5)/sqrt(39)` and phase 0.3, compiled to the basis u, cx at optimization level 0 with Qiskit 2.6.0, the preparation of v has 3 u and 2 CX gates, and one built from the set vector has 4 u and 4 CX gates, because its complex amplitudes add phase rotations. The prepared circuit therefore keeps v, a folder Run saves it beside the circuit, and a compiled inventory (`inspect_resources` with transpile options) builds the preparation from v.

##### Which window each check uses

The QHD completeness checks and the bound above one use the circuit window (`exact_probability_window`) for probabilities, counts and Pauli expectations, QPE's saved trajectory expectations included. They use the saved-state window (`saved_state_probability_window`) for amplitude-derived masses. An unavailable saved-state correction leaves those masses no finite upper bound.

The exact LCHS and QLS scalar reduction checks the norm of the complete backend state in one of two ways, in both cases plus its classical mass allowance ([Projected scalar reduction](#projected-scalar-reduction)):

- When the saved-state error of the preparation record that produced the state is available, the check uses that error (`PreparedArtifact.saved_state_error`), after resolving the record's amplitude-derived masses label. This error is the qualified error of the backend state propagated through the error bound of the classical phase correction of the saved state.
- Otherwise, the check uses the same window propagated through that correction (`saved_state_probability_window`).

Aer supplies the phase factor that it keeps as a Python value. NWQ-Sim supplies the factor that its runner reports during preparation and that the execution request carries. The same finite error bound applies to either factor. Multiplication by `(1.0, ±0.0)` adds no error under the assumptions on classical arithmetic. The first-order allowance of the backend state remains part of the resulting saved-state estimate.

A record alone does not carry its circuit size, so probability arrays, `PauliValue` and branch masses only require nonnegative or finite values, and QPE `raw_mean` only requires a magnitude above one. `ObservationChunk.validate_unit_bound(receipt)`, whose argument `receipt` is the preparation record, requires a probability total (the `math.fsum` total computed when the arrays are saved), Pauli magnitude or branch mass of at most one plus the preparation record's window. It runs where an observation is created from backend output and where a standalone Result is saved (`saved_evidence._validate_recorded_data`).

QPE bounds `raw_mean` with the same window. QHD analysis (`QHDAnalysis.validate_analysis_masses`) and QLS classical analysis bound their reported masses by the window of the executions that produced them. That is `NUMERICAL_RELATION_RTOL` for a classical routine, except the QHD classical routine, whose recorded `expm_multiply` window applies ([Host-kernel state budgets](#host-kernel-state-budgets)).

#### Host-kernel state budgets

`expm_multiply_state_error(calls, start=s)` in `src/nwqlib/_validation.py` is the first-order 2-norm error budget delta of a classical routine that evolves a unit initial state of length D by SciPy's `expm_multiply`. `expm_multiply` is Algorithm 3.2 of [Al-Mohy and Higham (2011)](https://doi.org/10.1137/100788860). For each call with a Hermitian generator G, `expm_multiply_state_error` takes a bound N on `||G - (trace(G)/D) I||_1` and adds `c` (`expm_multiply_call_roundoff`), and `delta = (s + sum(c + N) + 5*P)*u` for P final phase products. The start term s bounds the construction error of the initial vector (`src/nwqlib/algorithms/qhd/initial_state.py::restricted_state_error`).

`state_mass_window(delta, D)` turns delta into the mass window, the allowed deviation of the computed total probability from its model value:

```text
max(NUMERICAL_RELATION_RTOL, 2*delta + delta**2 + (D + 4)*u*(1 + delta)**2)
```

The QHD tie window ([QHD most probable point and tie window](#qhd-most-probable-point-and-tie-window)) uses the same delta. Each term is derived to first order in u under two assumptions that SciPy's own error control makes (derivation in the docstrings). [Mathematics](mathematics.md#expm-multiply-error-budget) gives the per-call term, the derivation, the start terms of the initial states and a measured comparison.

The QHD classical routine computes N from its schedule and support tables (`method._generator_norms`) and records the mass window as the `probability_window` argument of its `KernelApplication`, the counterpart of the instruction count that a circuit's preparation record holds.

The QHD split-step classical routine has its own first-order budget, `split_step.state_error`, relative to the exact split-step product with the recorded step weights, the exact kinetic eigenvalues at the grid's binary64 spacing and the exact sum of the support tables without the objective constant. `method._constant_phase` restores the global phase of that constant after the probabilities are read.

The budget is `delta = (s + sum_k rho_k)*u`, for the same start term s as above. Each step contributes, in units of u:

```text
rho_k = 2*d*5*L + (d + 2)*5 + 15*|dt*a_k|*sum_j max E_j + (M + 1)*|dt*b_k|*W
```

In this formula:

- L is the transform level count (`split_step.transform_levels`).
- M is the number of support tables.
- `W = sum_S max |v_S|`.

The terms are the transform assumption `TRANSFORM_ROUNDOFF`, one `GLOBAL_PHASE_STATE_ROUNDOFF` per phase multiplication, and the formation of the kinetic angles `fl(fl(dt*a)*E)` with E within `EIGENVALUE_ROUNDOFF` units and of the potential angles `fl(fl(dt*b)/2*V_0)` with the table sum `V_0` formed in M - 1 roundings, since `|exp(i*a) - exp(i*b)| <= |a - b|`. The same `state_mass_window` gives its mass window, and `probability_difference_window` of this budget is the upper limit of its tie window.

For the tie window, the routine uses the smaller budget that `split_step.evolve` observes along its trajectory. This budget assigns each kinetic phase `15*|dt*a_k|*||E_j z||` for the normalized mode populations z after that axis's forward transform. It assigns each potential half `|dt*b_k|/2*(2*||V_0 z|| + max(M - 1, 0)*W)` on its own input. Each moment is capped at its maximum above. The angle terms dominate when a kinetic integral is large.

For example, with `ShiftedCubicSchedule(s=1e-3)`, the integrated rule and a five-point grid of spacing 1/2, the values are as follows:

- The first kinetic angles reach 3e7 rad.
- The computed state from the kinetic ground state differs from a 30-digit evaluation of the same product by 4.3e-10.
- The observed budget is 3.6e-9 and the Plan's budget is 5.0e-8, while the transform and multiplication terms alone give 1.9e-14.

These values were obtained with Python 3.12.14 and SciPy 1.18.1 on macOS arm64, with the objective `x³/8 - x²/2 + x/4 + 3/8` on the interior grid of [-1.5, 1.5], three steps to T = 0.75 and a 30-digit mpmath evaluation.

#### QHD most probable point and tie window

The QHD most probable point is the lexicographically smallest valid grid point with positive probability whose computed probability p satisfies `M - p <= w` for the computed maximum M (`method._summarize`). The window w bounds how far the computed difference of two probabilities can lie from the difference in the model the path evaluates.

For a unit state and a computed state within delta in 2-norm, up to a phase, the operator `|i><i| - |j><j|` has norm one, so the difference moves by at most:

```text
2*delta*sqrt(p_i + p_j) + delta**2 <= 2*delta + delta**2
```

Evaluating each probability with relative error e adds `e*(1 + delta)**2`, which gives `probability_difference_window(delta, e)` in `src/nwqlib/_validation.py`.

`method._readout_window` chooses delta and e by path.

**Classical routine.** It uses e = 5u (`ABSOLUTE_SQUARE_ROUNDOFF`) with the delta that it saves as its `readout_state_error` scalar, the observed split-step budget above or the Plan budget of the other variants (`method._host_state_error`). Its `KernelApplication` records the window of the Plan budget as `tie_window_ceiling` (`method._host_tie_window`), and the recorded window must not exceed it (`method._executed_host_window`).

**Exact chunks from a backend circuit.** They take delta from `PreparedArtifact.state_error`, which is `native_state_error(G, c) = (c*G/2 + 5)*u`, half of each doubled per-instruction constant plus one global-phase product. This holds when the target has a derived constant c, the instruction count G is known, the preparation record assessed its `probability_window_exclusions` and the caller resolves every entry. Otherwise the preparation record reports the reason, and QHD records no window and compares the computed probabilities exactly. Probabilities from a backend circuit use e = 2u (`COMPONENT_SQUARES_ROUNDOFF`).

**Averaged chunks.** For C averaged chunks the window is:

```text
mean_c E_c + rho_C*mean_c (1 + 2u)(1 + delta_c)**2
```

Here `E_c = probability_difference_window(delta_c, 2u)`, `rho_1 = 0` and `rho_C = C*u/(1 - C*u)`, because a grid point receives at most C contributions of at most C roundings each.

**Saved amplitudes.** They use e = 5u, and the QHD decoder resolves the preparation record's "amplitude-derived masses" label for these point probabilities only. Their delta is `PreparedArtifact.saved_state_error`, the same budget propagated through the error bound of any classical phase correction of the saved state (`statevector_roundoff`). A preparation record whose classical correction was not assessed records no window.

**Counts.** They are pooled as integers and compared exactly, so w = 0.

Evaluated from these formulas, not measured, w takes these values:

- 3.2e-13 for one variable with K = 3 and two classical-routine steps
- 9.0e-12 at T = 1 and 1.3e-11 at T = 10, for a 3-by-3 grid with 80 classical-routine steps
- 3.2e-8 for two classical Schrödinger steps to $T=1$ on the 39-point grid for $(x-1/5)^2$ on $[-1,1]$
- 2.8e-11 for 36, 7.6e-11 for 98 and 1.5e-10 for 190 backend instructions, for exact Aer probabilities

Each is a first-order worst-case bound, not a measured error. Revisit with the constants it reuses, or when a readout sums several amplitudes into one bin.

The mode representative is the first observed valid grid point with positive weight in lexicographic order whose computed probability deficit from the maximum over the same set of points passes the numerical tie window. Its computed probability can therefore be below the maximum. Read the reported deficit and tie window alongside the point. If the window is unavailable, the implementation compares the computed probabilities exactly and records why the numerical allowance is unavailable. With counts, the comparison uses empirical frequencies with a zero window and gives no sampling-error guarantee.

`mode_status` takes three values:

- `resolved` when the tie rule accepts only one positive observed valid point
- `unresolved` when the tie rule accepts another
- `unavailable` when there is no positive valid outcome or no derived window

A zero deficit can still have unresolved status.

If every pairwise difference of the computed probabilities has error at most the window, [Proposition 45](mathematics.md#r45) bounds the model-probability deficit of the reported point.

#### Roundoff constants

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| `AER_STATEVECTOR_ROUNDOFF_PER_OPERATION` | 2*(2896.3 + 512 + 70.3), about 6957, in units of u | `src/nwqlib/_validation.py` | Derived first-order change of the squared state norm per backend instruction of Aer 0.18.0, 0.18.2 or 0.18.4: worst five-qubit fold, worst five-qubit applied block and gate-entry term ([The circuit window and its per-instruction constants](#the-circuit-window-and-its-per-instruction-constants)). Revisit when Aer changes its fusion, kernels or gate matrices. |
| `NWQSIM_CPU_SV_ROUNDOFF_PER_OPERATION` | 2*(45.3 + 22.6 + 14.1), about 164, in units of u | `src/nwqlib/_validation.py` | The same bound for NWQ-Sim CPU/SV at commit `efd0226` and its descendants with the same derivation sources, whose runner sends only U and CX and whose fusion builds gates on at most two qubits. The sources are listed in `_ROUNDOFF_SOURCES` in `src/nwqlib/backends/nwqsim.py`: value type and fusion switch, circuit gate records, gate-matrix storage, fusion pass, U/CX matrices and CPU/SV kernels. Revisit when upstream changes those files. |
| `EXPM_MULTIPLY_TERMS_MAX` / `EXPM_MULTIPLY_THETA_MAX` | 55 (`EXPM_MULTIPLY_TERMS_MAX`) and 9.9 (`EXPM_MULTIPLY_THETA_MAX`) | `src/nwqlib/_validation.py` | SciPy's `m_max` and the double-precision theta_55 from [Al-Mohy and Higham (2011)](https://doi.org/10.1137/100788860), Table 3.1, which fix the largest Taylor degree and the substep size of `expm_multiply`. They are paper and SciPy constants mirrored for `expm_multiply_call_roundoff`, not tuning choices. Revisit when SciPy changes its `m_max`, theta table or algorithm. |
| `GATE_ENTRY_ERROR` | 10, in units of u | `src/nwqlib/_validation.py` | Entrywise relative error of a parameterized gate matrix under one-ulp cos, sin and complex exponential: at most 5u for Aer's constructions and 9.83u for NWQ-Sim's U gate. Revisit when a simulator composes more factors per entry. |
| `PHASE_SUM_LIMIT` | 4*pi | `src/nwqlib/_validation.py` | Largest sum of absolute parameter values of an Aer phase-sum gate (u, u2, u3, cu, cu2, cu3, mcu, mcu2, mcu3) inside the derivation. It allows three angles reduced to [-pi, pi]. A larger sum is listed as an exclusion instead of widening every window. Revisit when library constructions produce larger unreduced angles. |
| `GLOBAL_PHASE_STATE_ROUNDOFF` | 5, in units of u | `src/nwqlib/_validation.py` | 2-norm change of a unit state multiplied by one global phase `exp(i*phi)`. A one-ulp phase entry contributes 2u and the complex product `sqrt(2)*gamma_2`, 4.83u in total, rounded up. `exact_readout_roundoff` counts it twice for the squared norm, `native_state_error` once per execution and `expm_multiply_state_error` once per final phase product. Revisit with the complex exponential or complex-product model. |
| `COMPONENT_SQUARES_ROUNDOFF` / `ABSOLUTE_SQUARE_ROUNDOFF` | 2 (`COMPONENT_SQUARES_ROUNDOFF`) and 5 (`ABSOLUTE_SQUARE_ROUNDOFF`), in units of u | `src/nwqlib/_validation.py` | Relative error of one probability evaluated from one amplitude, as used by the QHD tie windows and the classical mass window. Revisit when a readout sums several amplitudes into one bin or NumPy changes its complex absolute value. Details in the note below the table. |

**`COMPONENT_SQUARES_ROUNDOFF` / `ABSOLUTE_SQUARE_ROUNDOFF`.** `re*re + im*im` (Aer full-register probabilities, NWQ-Sim runner probability bins) makes two products and one nonnegative addition, gamma_2. `np.abs(z)**2` (QHD classical routine and amplitude decoder) is `(1 + 2u)**2 (1 + u) - 1` to first order, assuming NumPy's complex absolute value is accurate to 2u for normal nonzero magnitudes.

### Finite search frontier envelope

`nwqlib.search.scan` and `SearchSelection` compare the stored objective values exactly, counts as integers and predicted seconds as the binary64 sums of their forecasts. The Pareto front compares every ordered pair of rows on every objective, `N*(N-1)*k` coordinate comparisons for N rows and k objectives, so its cost is quadratic in the number of Plans supplied. It keeps ties under strict dominance. Rescoring saved values reads the supplied forecast rows without reevaluating their models, and its original scan counters are not rewritten as new work. Replace the Pareto-front algorithm if this quadratic cost becomes material.

## Inputs

These limits govern reading and converting the matrices, operators, circuits and fermionic input that a [Problem](glossary.md#problem) supplies.

### Explicit input operation limits

`src/nwqlib/operators/inputs.py::OperatorInput.matvec` counts the work of one action before it runs and rejects an action whose count exceeds an explicit `max_products`. It counts D² for dense storage, nnz + D for CSR/CSC and the grouped-action formula of `src/nwqlib/operators/_pauli.py::pauli_action_requirements` for Pauli terms. The default `max_products=None` sets no limit, and the action's arrays are still checked against `max_bytes`.

For N Pauli state coordinates, L terms and b state columns, the shared action allowance is `(L+g) + 3*L + N*(L+g*b+b) + N*b + L*N*b`, where g bounds the number of distinct flip masks. The 3L preprocessing visits are shared by all columns. The grouped pass visits `N*(L+g*b)` term-phase and group-column entries, with metadata and output initialization counted separately. The check also counts the complete ordered overflow retry and its output reset. Label inputs add `L*(q+1)` decoding work for width q. `_matvec_requirements` uses one column and `g = min(L, N)` from metadata. At `N=2**20`, the term allowance follows this full work formula and the caller's `max_products`.

These are conservative operation counts of the numerical routine and its passes, not measured CPU work. `FactorizedOperatorProduct.matvec` and `expand`, `FactorizedHamiltonian.to_pauli` and the matrix-product-state (MPS) contractions take the same optional `max_products`, also `None` by default. Methods that act repeatedly pass their own `max_products`.

[Input cost controls](development/input_contracts.md) lists the byte formulas checked beside these work counts.

### Supplied circuit snapshot estimate

`src/nwqlib/blocks/_qiskit_intake.py::snapshot_circuit` checks a coarse estimate of the bytes of its copy of a supplied circuit against `max_bytes`. An object that the circuit uses more than once is copied and counted once. The estimate has three terms, and each is checked before the allocation it covers.

- Each copied circuit costs `SLOT_BYTES = 256` bytes per stored instruction, barriers included, and per qubit. The copied circuits are the supplied circuit and each stored gate definition. This is the per-instruction allowance of [lowering](#selected-block-lowering-limits), above the measured 115 to 177 bytes of a standard Qiskit gate held in a circuit. It covers the gate objects, labels and scalar parameters of Qiskit's standard gates, which have at most four parameters.
- Each copied gate other than a standard gate costs its numerical data, 16 bytes per scalar parameter and the bytes of each array, such as the matrix of a `UnitaryGate`, the matrices of a `UCGate` and the `iso_data` of an `Isometry`. These grow with the width of the gate rather than with the number of instructions, so the instruction unit does not cover them. The one-byte-per-entry finiteness mask of an array is freed before the array is copied and is never larger than the copy.
- Each annotation modifier costs 256 bytes, and a control modifier also `(count+7)//8` bytes for its control state, which Qiskit may form as `2**count`.

A rejection can come after part of the copy is built, and that part is freed with the error. `src/nwqlib/problems/inputs.py::state_input` checks the qubit term of a circuit, 256 bytes per qubit, plus `(q+8)//8` bytes for the dimension integer `2**q`, before it builds the basis record. The estimate is meant to be within about a factor of two of the size of the copy. It does not include the resident memory of the process or Qiskit synthesis. Revisit the unit if Qiskit's instruction storage changes, and the data term when the supported Qiskit classes or the data they hold change.

### Eigen input conversion and classical preparation

`src/nwqlib/algorithms/_eigen_inputs.py::AUTO_DENSE_PAULI_DIMENSION=16` is the dimension limit up to which an explicit dense matrix is converted to Pauli form for convenience. Lanczos, FixedGCIM, ADAPT and the quantum `ExpectationMethod` path share it. It is not a Problem dimension limit and does not restrict compact Pauli inputs. `src/nwqlib/algorithms/expectation.py::_terms` reads this constant for an explicit dense observable and offers no explicit conversion option, so a larger observable is supplied as Pauli terms or evaluated with classical execution.

An explicitly requested dense block transform is checked against `max_bytes` before allocation. It passes its nonzero words to the operator as packed X and Z masks, which are checked against `max_bytes` once their number is known.

Gershgorin normalization does the following:

- It forms the row magnitudes directly.
- It zeroes the diagonal magnitudes before the reduction.
- It gives empty compressed rows or columns zero radius.
- It uses the outward allowance `k*eps/(1-k*eps)` relative to `|a_ii|+r_i`, plus `tiny = 2**-1022`.

Here `k = 8*n+16`, `n` counts a row's stored off-diagonal values, including explicit zeros, and `eps = 2**-52` is twice the unit roundoff, so the relative allowance is wider than `gamma_k`.

A matrix whose largest row extent `max_i(|a_ii|+r_i)` is below `2**-969`, where `tiny` would exceed `2**-53` times that extent, is first multiplied by the power of two that brings the extent into `[1/2, 1)`, which is exact. Its endpoints are multiplied back and rounded outward once more. The allowance covers sequential or pairwise positive summation under round-to-nearest binary64 arithmetic, gradual underflow and a one-ulp hypot assumption. The final half-width covers both outward-rounded endpoints about the stored center. This is a conservative numerical allowance, not a directed-rounding proof. Scalar inputs bypass this margin exactly. No eigensolve estimates the enclosure.

Gershgorin frame construction counts `32*N+256*D` additional array-data bytes and a 65,536-byte fixed bookkeeping allowance. Here N includes every stored entry for CSR/CSC, including explicit zeros, and equals D squared for dense storage. The input matrix is excluded. The array formula covers the simultaneous magnitude, coordinate, reduction and endpoint arrays.

The fixed allowance is checked by measurement on the declared CPython and NumPy stack and is separate from process RSS and external library workspace. The magnitudes are one float array per stored value, two while a scaled complex input forms them, and the sparse major-coordinate and mask arrays are released before the row endpoints are assembled. Revisit the fixed allowance when the interpreter, NumPy/SciPy or the allocation schedule changes.

`preparation_requirements` counts product expansion as `2*D-2` amplitude products and a supported k-qubit standard gate as at most `D*2**k` products. Custom or opaque circuit action remains unknown. Before preparation, the check of the three-vector recurrence counts the upper bound of its original matvec, the storage of the affine copy, m actions and the scalar reductions. These formulas count known arrays and products, not process RSS or Qiskit decomposition time. Revisit when the numerical routines change.

The explicit `EnergyEndpoint` of the energy-shift check (`src/nwqlib/evidence/energy_shift.py::_operator_table`) stores the float64 real and imaginary parts of the operator, with int64 keys for the rows of a Pauli table or the entries of a sparse matrix. A key holds the X and Z mask words of a Pauli row, or the row and column of a nonzero matrix entry. A dense matrix keeps the smaller of two tables: all D² entries in row-major order without keys when at least half of them are nonzero, and otherwise its nonzero entries with keys.

The byte check of the endpoint is a coarse estimate of the dominant arrays, 6T bytes for a table of T bytes plus one mask byte per entry of a dense matrix. T is `16W+16` bytes per Pauli row with W words per X or Z mask, 32 bytes per stored CSR or CSC entry, and at most 16D² bytes for dense input. 6T covers the gathered arrays and the record's immutable copies. The content hash of the endpoint, or of a record that holds it, reads the digests of the arrays in place and adds no copy of them.

The exact relation (`_relation`) checks `(16k+96)U` bytes before it merges the U rows of both tables, whose keys have k int64 words, counting all D² entries of a dense table. For a dense Hermitian matrix of D = 1024 on the checked Python 3.12.14 and NumPy 2.5.2 stack, the traced peak was 34 MB for capturing one endpoint, against the estimate of 102 MB, and 247 MB for the relation of two dense tables, against 268 MB. Revisit if the endpoint storage or the record identity encoding changes.

### Fermionic input from XACC

XACC input (`src/nwqlib/subroutines/xacc.py`) supports at most four ladder operators per term (two-body Hamiltonians), bounding the Jordan–Wigner expansion to at most 16 branches per merged term. Revisit for an explicit higher-body workload and its resource bounds. Caller-supplied `num_modes` bounds written indices before expansion.

XACC normal ordering keeps every nonzero accumulated float64 coefficient. The final Pauli `coefficient_cutoff` defaults to zero and is explicit when pruning is wanted. Callers that build fermionic operator pools keep their `1e-12` defaults (`GENERATOR_COEFFICIENT_CUTOFF`), applied after the stable merging of terms.

The buckets that merge normal-ordered terms and Pauli terms keep O(contributions) scalar workspace until each stable sum is complete, rather than only the final O(unique labels) coefficients. Pruning individual contributions would change the kept operator. Revisit storage only with an equally accurate summation method and an explicit workspace budget.

### Operator and input representation sizes {#numerical-choices-and-representation-sizes}

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| Original Hermitian input / dense unitary predicates | Exact Hermitian equality. The unitarity check of a dense matrix uses the entrywise absolute `atol` of `is_unitary`, 1e-8 by default | `src/nwqlib/problems/records.py`, `src/nwqlib/subroutines/_matrix_checks.py` | Generic Eigenproblem rejects a non-Hermitian original input. The caller can explicitly symmetrize it. The unitarity check of dense matrices and the computed projected-Gram roundoff have separate domains. |
| `subroutines/_matrix_checks.py::is_unitary` | `atol=1e-8`, `rtol=0` | `src/nwqlib/subroutines/_matrix_checks.py` | Untuned entrywise window for `U†U-I` in explicit dense-unitary builders. Unitarity fixes the operator scale, so the tolerance is dimensionless. Revisit for precision, accepted matrix dimensions or a derived arithmetic error bound. Details in the note below the table. |
| `_PAULI_TILE` | 1024 rows or amplitudes | `src/nwqlib/operators/_pauli.py` | Tile length C of the label decoder, the candidate blocks of `PauliTerms.product` and `PauliTerms.group` and the coordinate tiles of `apply_terms`. Changing C changes storage, not labels, order or scientific records. Revisit with a changed workspace budget or data representation of the routine, or when the grouping of `apply_terms` or the Python version changes. Details in the note below the table. |
| `operators/refinement.py::_scalar_frontier` | 32 integers of `3174+bit_length(count)` bits | `src/nwqlib/operators/refinement.py` | Reason in the note below the table. Revisit for a changed scan algorithm, exact-scalar representation or CPython Fraction arithmetic. |
| `algorithms/_eigen_inputs.py` and `operators/_pauli.py::pauli_coefficient_masks` | `64*D**2` bytes for the transform, then `32*D**2+(48+16*W)*R` bytes for the masks of R nonzero words, `W = ceil(q/64)` | `src/nwqlib/algorithms/_eigen_inputs.py`, `src/nwqlib/operators/_pauli.py` | The transform holds four complex128 matrix-sized arrays: the padded matrix, two active levels and the componentwise temporaries of one level. The caller opts into larger or sparse-to-dense conversions. Revisit when the transform storage or mask representation changes. Details in the note below the table. |

**`subroutines/_matrix_checks.py::is_unitary`.** The dense unitary input of QPE (`src/nwqlib/algorithms/qpe/powers.py::polar_base`) applies the window through the computed singular values of its one SVD:

- It accepts `||U†U-I||_2 <= atol`.
- It rejects `||U†U-I||_2 > D*atol`.
- In between, it calls `is_unitary`.

The decision can therefore differ from the entrywise test only for a defect within the rounding error of `atol` or `D*atol`. Other callers apply the entrywise test directly. This dense predicate is not used to check the Hermitian input that structured QSP (quantum signal processing) assumes.

**`_PAULI_TILE`.** For N state coordinates, b columns and L terms, put t = min(N, C) and supply a bound g on the number of distinct flip masks. `pauli_action_requirements` counts `a*N*b + 254*L + 1282 + max(9*L, (64+32*b)*t)` bytes, with a = 33 for an already complex128 input and a = 49 when conversion is possible. The workspace has these parts:

- Grouped tiles use at most `(64+16*b)*t` explicit scratch bytes, and an ordered overflow retry uses `(64+32*b)*t`.
- The preceding AND/popcount pass holds 9L bytes and releases them before either tile phase.
- Label inputs add 32L packed-array bytes that remain live through preprocessing and action.
- The 254*L + 1282 bytes bound the Python dict of member lists and the list of rotated coefficients that group the rows, as tracemalloc measured them on CPython 3.12 with one group per row (row "Projected reduction workspace" in [Readout allowances](#readout-allowances)).

The count excludes NumPy-internal workspace and RSS.

**`operators/refinement.py::_scalar_frontier`.** A sum of count finite binary64 values has a numerator of at most `2098+bit_length(count)` bits over the common denominator `2**1074`. Two more bits cover the Gershgorin radius and the diagonal offset, and a cross comparison adds 1074. At most 29 such integers are alive at once, the 22 integers of eleven live Fractions in the sparse Gershgorin scan and seven temporaries of one CPython Fraction addition or subtraction. The Pauli scan peaks at 19. Thirty-two integers cover both. Integers inside C-level arithmetic and Python object overhead are excluded.

**`algorithms/_eigen_inputs.py` and `operators/_pauli.py::pauli_coefficient_masks`.** R is known only after the transform. Packing then holds the matrix, the coefficient vector, and per word the flat index, two mask rows, the selected coefficient and the digit temporaries. Under Python's tracemalloc, an 8-qubit dense Hermitian matrix with `R = D**2` peaked at `48*D**2` bytes during the transform and `64*D**2` bytes during packing, beyond the caller's matrix. Labels are decoded only where a record stores them, under the label bytes of `PauliTerms.labels`. Python object overhead and vendor workspace are excluded.

## Programs and lowering

These limits bound the Programs that Methods build, the Qiskit circuits built from them and the circuit-free resource counts.

### Shared Program admission limits

`src/nwqlib/ir/expressions.py::AdmissionLimits` limits the depth of a Program's references to 128, also the fixed limit of the recursive lifecycle check. Its integers are those a saved record can hold, `-10**4299 < value < 10**4300` ([Exact evidence integer representation](#exact-evidence-integer-representation)). The definitions and declarations, the kept fields and the expression and lifecycle steps of one check grow linearly with a Program that is already in memory. They have no limit, because a limit would only reject large valid Programs. Repeat counts and range lengths are not expanded.

The work check counts, before they occur, the distinct scans of context widths, the entries of context and cache collections and the processing of correlation members. Identical partitions are reused, genuinely different branch partitions traverse their finite member incidences once, and per-check interning of immutable correlation sets avoids duplicate storage and repeated full-set equality comparisons. These are metadata work counts, not CPU-cycle or process-memory predictions.

#### Resource fold

The resource fold (`src/nwqlib/resources/fold.py`) reuses the Program's `AdmissionLimits` for its depth and accepts the integers a saved record can hold, `-10**4299 < value < 10**4300`. It continues the work count of the Program check and reports the total as `WorkloadEstimate.work_units`, which has no limit. The fold repeats the traversal of the accepted Program and carries one cost per count metric, so its work is proportional to its Program.

The fold's total work, including the Program check, was measured with Qiskit 2.5.2 on macOS arm64, in the default and CX resource contexts:

- 4.7 to 5.9 units per checking step for the QLS Programs of 2D Laplacian grids 4 x 4 (inverse polynomial of degree 59), 8 x 4 (degree 103) and 8 x 8 (degree 239)
- 12.1 to 13.5 units per checking step for H4 QCELS Programs with the default schedule and with tau = 0.2 and longest times 10 and 40

A saved `WorkloadEstimate` must have `evaluated_contexts <= work_units`, because each evaluated context costs at least one work unit. The fold checks the integer-growth bounds of the chosen resource formulas before power-of-two construction. It rejects kept expression definitions whose depth exceeds the limit before returning a `WorkloadEstimate`. These are work units of metadata processing, not CPU or RSS limits. These limits imply no additional default production benchmark or materialization budget.

The four registered CX-count formulas of direct preparation and Pauli SELECT and readout are zero for a zero multiplicity, and the readout formula is zero without system qubits. The fold therefore returns zero for these without evaluating the formula at any exponent.

For an exponent e >= 2, every nonzero formula lies in `[max(1, f) 2**(e-1), 32 max(1, f) 2**e)` for its factor f, the multiplicity or the number of system qubits. Controlled SELECT, 24 q L - 20 q + 8 L - 14 with `L = 2**e`, is the widest, and controlled direct PREP is `16 * 2**e - 28`. When the lower end reaches `2**14285`, a power of two above the storable bound, the fold rejects the count before it forms any power. Otherwise the count has at most six bits more than the bound, and the exact check on the formed value decides. Two calls of a direct preparation on 14,282 qubits, `4 (2**14282 - 2)` CX, are therefore saved, and 14,283 qubits are rejected. Revisit these bounds if a registered CX-count formula changes.

### Selected block lowering limits

`src/nwqlib/blocks/lowering.py::lower_qiskit` checks every reachable binding and supported Program node before any Qiskit register or gate is built, counting Repeat multiplicity arithmetically. A construction with an unbound repetition or an unsupported node is therefore rejected before any register or Qiskit gate exists. The same counting pass counts the instructions that circuit emission will append, one for each BlockCall and one for each register qubit of a Measure or Reset, with Repeat multiplicity.

After the structural checks and before any Qiskit gate is built, 256 bytes per instruction are checked against `max_bytes`, whose default `None` is the physical memory, through `src/nwqlib/_limits.py::check_memory`. Emission appends each gate with `copy=False`, so the instruction list dominates the memory it adds. The gate definitions are counted by their constructors, and the tree of a direct state preparation by the check in [Direct state preparation trees](#direct-state-preparation-trees). The 256 bytes are the per-instruction allowance that the dense syntheses and `product_formula_select_size` use, above the measured resident cost of 115 to 177 bytes of a standard Qiskit gate held in a circuit. A Run passes no `max_bytes`, so its lowerings use the physical memory. Revisit when Qiskit changes the storage of `CircuitData`.

Before emission adds control to the built base circuit of a controlled block, circuit construction checks the memory of the base's exact syntheses and of Qiskit's control of them against `max_bytes` (`_dense_synthesis.admit_dense_syntheses`). In a Run, it counts their work in `ExecutionTrace.synthesis_work`.

#### Direct state preparation trees

A block that declares a `qiskit.direct` preparation holds it as one `DirectPreparationGate`, whose definition, the direct magnitude/phase tree of `src/nwqlib/subroutines/state_preparation/direct.py`, is built when a backend first reads it, after the check of `lower_qiskit`. These blocks are the PREP leaf built through `prepare_qiskit`, with its controls and adjoints, the ADAPT query reference and the LCHS vector PREP (`src/nwqlib/algorithms/lchs/native.py::construct_preparation`).

On q qubits the tree holds one RY multiplexor per qubit and a phase diagonal of one RZ multiplexor per qubit. A multiplexor with k controls has at most `2*2**k` gates, so the tree has fewer than `4*2**q + 2*q` instructions, wrappers included. `src/nwqlib/subroutines/state_preparation/direct.py::direct_tree_bytes` counts them at the same 256 bytes, about 1 KiB per amplitude.

Before a circuit's preparation is counted, the Run counts one tree for each call of these blocks that the circuit makes, Repeat counts included, from the counting pass that lowering reuses (`src/nwqlib/blocks/lowering.py::_count_definition`). It checks the total against the physical memory (`src/nwqlib/_prepared_execution.py::_admit_direct_preparations`). Blocks of the Plan that the circuit does not call count nothing. Lowering builds the trees of controls and adjoints, so each of their calls counts wherever it lies, in the circuit and in each lowered readout view. The tree of an untransformed preparation is built when the backend translates that occurrence.

Which calls count depends on the readout and the backend:

- On the noiseless Aer statevector target and the local NWQ-Sim runner, an exact Pauli readout and a trajectory translate only the instructions before the readout position or the last boundary (`src/nwqlib/backends/connection.py::executed_stop`). Only the untransformed calls among them count, summed from the counting pass's subtotals without unrolling a Repeat (`_Count.lazy_bytes_before`).
- A trajectory on Aer adds the tail and inverse of a view as often as it applies them (`qiskit_aer._view_applications`). It adds the tail once for each group of saves at one boundary through the view, and the inverse after each such group except the last of the schedule.
- NWQ-Sim translates each view's tail once and derives its inverse from that translation, so a trajectory there adds each tail once.
- Every other readout and backend, the Slurm backend included, counts the whole circuit.

For NWQ-Sim this rests on preparation without a native runner, in which the adapter truncates and translates the circuit and encodes its gates. It is not a test of execution. A static Plan checks every resolved point this way before its first preparation, so a later [setting](glossary.md#setting) is not rejected after earlier ones were counted.

A noiseless Aer statevector execution can instead set an untransformed preparation that opens its circuit as the whole initial state ([Probability windows of exact execution](#probability-windows-of-exact-execution)), which needs `48*2**n` bytes for the n >= q qubits of the circuit. `src/nwqlib/backends/qiskit_aer.py::_direct_initial_state_bytes` takes that decision for both the Run's check and the backend, and that one call then counts `48*2**n` bytes instead of its tree. Every other call, including a second call of the same preparation, builds its tree.

`DirectPreparationGate` checks its own tree against the physical memory when its definition is built, the one step that every path to the tree passes. ADAPT explicit verification checks the tree of a vector reference against its `max_bytes` before it decomposes the reference. Revisit when Qiskit changes the storage of `CircuitData` or the tree construction changes.

Three uses of the same tree that declare no `qiskit.direct` preparation are bounded by their own checks instead:

- The LCU (linear combination of unitaries) coefficient PREP of `src/nwqlib/subroutines/lcu/core.py` is checked by `_admit_lcu`. It counts `16*P*(a+1)` work against `max_work` and 128 bytes per address for `P = 2**a` addresses, and so allows up to `2**18` addresses at a `max_work` of `10**8` and `2**21` at a `max_work` of `10**9`. Its default `max_work=None` sets no limit.
- The band-address PREP of `src/nwqlib/subroutines/block_encoding/banded.py` is checked by `src/nwqlib/subroutines/block_encoding/core.py::_banded_plan`. It counts `64*2**a*(q+16)` bytes and `32*2**a*q**2` work. With at most `2**q` distinct bands, it allows up to `2**13` addresses at a `max_work` of `10**8` and `2**16` at an explicit QLS limit of `10**9`.
- The LCHS source-branch preparations inside SELECT (`src/nwqlib/algorithms/lchs/native.py::_source_preparations`) have the padded dense LCHS dimension D, which the check of the dense input (`src/nwqlib/algorithms/lchs/selection.py::select_dense`, `64*D**2 + 128*D` bytes) bounds before planning continues, at most 8192 amplitudes at the default `max_bytes`. When the dissipative part L is nonzero, the eigensolve (`D**3 <= max_spectral_work` for the unpadded dimension) reduces this to 512 amplitudes with an explicit `max_spectral_work` of `10**8`.

MPS preparations do not use this tree and follow their own MPS bounds.

### Prepared-circuit memory estimate {#prepared-circuit-memory-estimate}

`src/nwqlib/_prepared_execution.py::_admit_circuit_memory` compares the following sum with the Method's `max_bytes`, or with the physical memory when that is `None`, before the charge of a point and before the first new work of a static Run:

```text
held + kept + temporary + new static definitions
```

It is a coarse estimate of the parts that have one, with a target of the order of the measured growth, usually within a factor of two. It is not a bound on process memory. The rejection states what it left out for lack of an estimate, and the comparison stays on for the parts it knows.

| Part | Estimate | How long it stays | Site |
| --- | --- | --- | --- |
| Logical instructions | 256 bytes for each instruction that lowering appends | Until translation ends | `src/nwqlib/blocks/lowering.py::_count_definition` |
| Static gate definitions | The `definition_bytes` of each block reached, once per cache key | The Run | `src/nwqlib/_prepared_execution.py::_held_bytes` |
| Parameter specializations | The call-summed frontier of a point, with its predecessor while the next one forms | Until the next frontier replaces it | `src/nwqlib/blocks/lowering.py::_count_definition` |
| Native circuit | The `native_bytes` of each call, multiplied through `Repeat`, plus `NATIVE_POSITION_BYTES` for each Measure or Reset bit | Until the Run closes, or until `Run.release_native` on Aer | `native_held` in `src/nwqlib/_prepared_execution.py` |

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| `NATIVE_POSITION_BYTES` | 200 bytes per top-level instruction of a flattened Aer circuit | `src/nwqlib/blocks/selection.py` | The stable footprint growth of a Trotterized QPE circuit, whose instructions are cx, crz and one-qubit gates, was 159 to 217 bytes per instruction (Qiskit 2.6.0, Aer 0.18.0, q=10, `max_time=2`). Other gate classes cost more, so a construction with its own measurement passes its own law to `SelectedBlock.bind`. Other backends have no calibration of their own and use the same count. Revisit with another Qiskit or Aer storage of circuits. |
| `_CONTROLLED_POSITIONS` | Instructions of one gate under 0, 1, 2 and 3 closed controls, measured gate by gate | `src/nwqlib/blocks/selection.py` | Aer 0.18.0's translation of Qiskit 2.6.0's control, on the statevector target. Control does not scale every gate alike, so a count of the uncontrolled gate or of its CX gates does not give this number. Another backend's instructions were not measured. |
| LCHS periodic `_NATIVE_POSITION_BYTES` | 1024 bytes per instruction | `src/nwqlib/algorithms/lchs/periodic.py` | The resident growth per instruction was measured as 1.6 KB at T=1, 1.1 KB at T=3 and 0.98 KB at T=10, at q=10. |
| QLS `_NATIVE_POSITION_BYTES` | 1500 bytes per instruction | `src/nwqlib/algorithms/qls/quantum.py` | The resident growth per instruction was measured as 1295 to 1394 bytes on the periodic stencil at q=8. |
| QLS `_PHASE_ROTATION_BYTES` | 72,000 bytes per phase index | `src/nwqlib/algorithms/qls/quantum.py` | Definition size charged for each phase index of the QSVT (quantum singular value transformation) sequence in the circuit memory estimate, because each index can bind its own rotation angle. Revisit when the lowering of the phase rotations or the Aer version changes. Details in the note below the table. |
| QLS shortcut workspace | `128*a*a + 192*a + 32*n` bytes for the shortcut action, `16*a*a + 64*h*h + 224*h + 32*n` for its dilation, with n the encoded dimension, a = 2n and h = 2a | `src/nwqlib/algorithms/qls/host_planning.py` | The shortcut actions count LAPACK's internal workspace, the part that dominates them. |
| QHD `ONEHOT_POSITION_BYTES` / `BINARY_POSITION_BYTES` | 1024 (`ONEHOT_POSITION_BYTES`) and 2048 (`BINARY_POSITION_BYTES`) bytes per instruction of a whole circuit at the peak of its construction and lowering | `src/nwqlib/algorithms/qhd/native.py` | Fresh-process footprint growth was 972 to 1208 bytes per instruction for one-hot K = 20 and 26 up to 10^7 instructions, and 1604 to 2740 for binary K = 256 and K = 64, d = 2. |
| QPE and QFD step law | `NATIVE_POSITION_BYTES` times the instructions of the emitted step, for both `native_bytes` and `definition_bytes` | `src/nwqlib/algorithms/qpe/powers.py::step_memory_bytes`, `src/nwqlib/algorithms/qfd/construction.py` | Each law equals the Aer lowering of the built step on its tested cases. A dense QPE power counts `176*M**2 + 16384` bytes for its M-square matrix (`src/nwqlib/algorithms/qpe/powers.py::dense_memory_bytes`). |
| Sampled LCHS `_ROW_HANDLE_BYTES` | 32 KiB per row | `src/nwqlib/algorithms/lchs/sampled_plan.py` | The handle, preparation record and values of a prepared row, which dominate a short row. Sampled LCHS Runs grew 31 to 34 KB per row, linearly up to 10^5 rows ([Release prepared circuits](prepared_execution.md#release-prepared-circuits-in-a-long-run)). |
| Deferred template allowance | `3*B + 2*B_before` added to the temporary bytes of a new template, with `B = 16384 + 256*N + 1024*C` for N instructions and C CRZ entries | `src/nwqlib/_prepared_execution.py::_admit_template_rows`, `src/nwqlib/algorithms/lchs/select_synthesis.py::_select_circuit_bytes` | A coarse allowance for the built root, the parameter-assigned target copy and the new gate definition of one substituted call, with the preceding template's definition and translated definition. It is not a claim that three equal physical copies exist or that these containers exhaust the peak. |

**QLS `_PHASE_ROTATION_BYTES`.** On `LinearSystem(A=[[1, 0], [0, 1/k]], b=[1, 1])` with the dense-dilation encoding, the peak increment of Aer's stage of the first preparation was 38,273,024 B at k = 100 (530 phase indices) and 364,101,632 B at k = 1000 (5,300), 68,308 B per added index, with Qiskit 2.6.2 and Aer 0.18.2. The value is a coarse estimate calibrated on Aer for this construction and applied unchanged to other backends, not a bound on process memory.

The measured growth below is the in-process lifetime peak after `prepare`, before any circuit copy is inspected, minus the footprint before `prepare` (Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1, Qiskit 2.6.0, Aer 0.18.0, macOS, `OMP_NUM_THREADS=1`). QHD's table calibrates the total preparation peak, not its native and definition parts separately.

| Construction and size | Estimate (bytes) | Measured growth (bytes) | Measured/estimate |
| --- | ---: | ---: | ---: |
| QPE, q=10, 18 circuits, `max_time` 2 | 116,333,904 | 156,238,016 | 1.34 |
| QPE, same, `max_time` 4 | 328,931,152 | 353,157,432 | 1.07 |
| QPE, same, `max_time` 16 | 2,628,752,464 | 2,305,345,432 | 0.88 |
| QFD, 12 circuits | 121,632,608 | 146,505,968 | 1.20 |
| QHD one-hot, K=20, N=1000 | 442,543,104 | 512,311,704 | 1.16 |
| QHD one-hot, K=20, N=4000 | 1,769,647,104 | 1,896,089,160 | 1.07 |
| QHD one-hot, K=20, N=8000 | 3,539,119,104 | 3,516,025,640 | 0.99 |
| QHD binary, K=256, N=200 | 658,252,131 | 532,906,392 | 0.81 |
| LCHS periodic, q=10, T=1 | 85,239,552 | 122,208,448 | 1.43 |
| LCHS periodic, q=10, T=3 | 417,019,904 | 436,453,784 | 1.05 |
| LCHS periodic, q=10, T=10 | 2,489,792,000 | 2,356,741,872 | 0.95 |
| QLS, q=8, mass 0.001 | 1,416,627,368 | 1,024,246,624 | 0.72 |
| QLS, q=8, mass 0.0003 | 4,718,260,472 | 3,348,220,712 | 0.71 |
| Sampled LCHS, 8 rows in 5 templates, 64 steps | 6,439,472 | 25,657,344 | 3.98 |
| Sampled LCHS, 8 rows in 5 templates, 256 steps | 24,134,192 | 39,108,656 | 1.62 |

The 64-step ratio includes loading, grouping and other allocations before the template comparison, which dominate at that small size. The comparison itself is cheap at these sizes. It took about 0.02 s for the QPE rows and 0.31 s for QFD, and for 10,000 sampled rows in 4 templates its stages took 0.111 s of a 10.38 s `prepare`. A custom Method's walk over points and Program grows with their product. That case was not measured.

These rows do not test other constructions. The estimate does not cover the following:

- input preparation bodies and their controlled synthesis
- grouping, parameter and skeleton allocations
- intermediate backend translation work
- IBM's folded circuit classes and bases
- eager sampled QSP
- custom circuit producers

The predecessor term covers the preceding template of the same request. A template left in Aer by an earlier request, or an actual predecessor separated by a skipped or reused template, is therefore not related to it. An eager or unsized template states zero, which means no allowance and not zero cost. Request text on a backend other than Aer has no measurement against this law. A reopened Run on such a backend adds nothing for restored circuits ([Run on a backend](prepared_execution.md#memory-of-the-prepared-circuits)).

### Block construction sizes

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| `blocks/selection.py::select_zero_reflection` | `(q+1)*2**q` work | `src/nwqlib/blocks/selection.py` | Conservative upper bound on the logical construction work of the chosen diagonal reflection, including address-dependent synthesis. It is neither a minimum gate count nor a measured Qiskit runtime. `transform_block` adds the same formula at width q+1, `(q+2)*2**(q+1)`, to the base's `(q+1)*2**q` for a controlled reflection. Revisit when the reflection constructor changes. |
| `blocks/selection.py::_signed_pauli_requirements` | `m*(q+16)+32*2**a` bytes and `m*(q+1)+(q+1)*(a+1)*2**a` work | `src/nwqlib/blocks/selection.py` | For m terms on q qubits and a index qubits, the first byte term is the `PauliTerms.labels` formula for the labels that the SELECT constructor builds during circuit construction. The work is the reported `construction_work` size formula, in table-entry visits. Revisit when the SELECT constructor, its dependency projection or its coefficient preparation changes. Details in the note below the table. |
| `blocks/encoding.py::_select_planned_encoding` | `32*size*max(1,n)` | `src/nwqlib/blocks/encoding.py` | Conservative table-construction work for structured encodings, with `size=2**a*max(1,n)`. The coefficient 32 is an untuned arithmetic allowance. Dense dilation has its separate cubic formula. Revisit for a changed constructor or measured operation accounting. |
| `blocks/_archive.py::write_blocks` | signed Pauli SELECT and readout data `16mw + 16m + 8P` bytes | `src/nwqlib/blocks/_archive.py` | `write_blocks` takes no byte limit. With m terms on q qubits, w = ceil(q/64) and P = 2**a padded amplitudes, the archive saves the packed operator (`B_op` = 16mw + 16m) and one shared amplitude file (8P), plus four NPY headers of at most 256 bytes and the graph and manifest JSON at their written size. Revisit when the block archive layout or the NPY writer changes. Details in the note below the table. |
| `core/planning.py::Plan._resolve_selection` and `Plan._selected_construction` | one recent entry per operation, two cache entries per Plan | `src/nwqlib/core/planning.py` | This limit bounds the number of cached graphs while preserving adjacent reuse of a point's resolution and construction. Revisit when an estimate of the bytes of each point, checked by measurement and made before its resolution, permits a check against the Method's remaining `max_bytes`, or when measured reuse justifies a larger cache whose bytes are checked. Details in the note below the table. |

**`blocks/selection.py::_signed_pauli_requirements`.** The 32 bytes per address, 32P for P = 2**a addresses, bound the construction's m coefficients and amplitude array together with either two float64 temporaries or the `tobytes` copy. The coefficients are frozen as a read-only float64 array before the amplitudes are built. Coefficients (8m), amplitudes (8P) and at most two float64 temporaries (16m) therefore give 24m+8P <= 32P. Coefficient freezing peaks at 16m before amplitudes exist and amplitude freezing at 8m+16P <= 24P, in sequential phases. This formula counts the construction, not the archive.

The work counts reading m labels and coefficients and, for each of the q per-qubit UCG tables and the sign diagonal, one pass that builds the table padded to 2**a entries and one pass per address bit. For a UCG table that pass is the dependency test. For the diagonal it is one halving level, whose differences are built as an RZ multiplexor with a Walsh butterfly.

The projected copy, the `UCGate` padding and checks, the diagonal's phase wrapping and the butterflies add a bounded number of passes of at most 2**a entries per table and per address bit. The formula therefore counts these visits up to a small constant factor, not exactly. These are logical allowances, not measured Qiskit synthesis work.

**`blocks/_archive.py::write_blocks`.** Loading derives the coefficients from the restored operator. Shared SELECT/readout payloads and an already written operator are counted once by object identity. The NumPy 2.5.2 NPY writer (`numpy/lib/_format_impl.py::write_array`) writes a contiguous array with at most one data chunk of `min(array.nbytes, 2**24)` bytes. A noncontiguous array can need a second such buffer.

Let `B_held,other` bound the other live numerical arrays, excluding this operator, its 8m-byte coefficients and its 8P-byte amplitudes. Let `H_archive` bound the graph serialization and writer bookkeeping for the graph and writer in use. Given those two caller-dependent bounds, contiguous packed and amplitude arrays have the write-phase byte bound:

```text
B_held,other + B_op + 8m + 8P + min(max(8mw, 16m, 8P), 2**24) + H_archive
```

This expression gives no fixed whole-archive memory limit without values for `B_held,other` and `H_archive`.

**`core/planning.py::Plan._resolve_selection` and `Plan._selected_construction`.** Each entry keeps its latest successful pair and requested bindings, and recognizes canonical bindings through the cached Program. A miss replaces that entry before resolving the next point. Evicted points repeat their normal resolution work and its checks. The limit is an engineering policy and does not bound the bytes or CPU cost of an arbitrarily large point.

### Direct native output allowances

`src/nwqlib/io/qasm.py::export_qasm` checks a given `max_operations` against the instructions that circuit inspection counts, before Qiskit's export. It sets no default limit on the top-level instructions of the supplied Qiskit circuit. With the default `max_text_bytes=None`, returned text is limited to the physical memory and a written file has no limit ([Shared byte default](#shared-byte-default)). Expanded definitions, QASM ASTs and Qiskit workspace remain unknown.

### OpenQASM import estimate

`src/nwqlib/io/materialization.py::materialize_qasm3_file` estimates the memory of Qiskit's OpenQASM 3 import and `UnrollForLoops` and checks the estimate against `max_bytes`, by default the physical memory, before it opens the file. The estimate has four terms:

- 4096 bytes per top-level instruction after unrolling (`QasmWriteReceipt.unrolled_instructions`)
- 2048 bytes per qubit and bit of the record's layouts
- 512 bytes per byte of text
- 16 MiB

The measurements below are the growth of peak resident memory in a fresh process with Qiskit 2.6.0, qiskit-qasm3-import 0.6.0 and the OpenQASM parser 1.0.1:

- A one-qubit HZH call repeated in a loop took 6.2 MB for one call, 86.8 MB for 20,000 and 400.1 MB for 100,000 calls, about 3.9 KB per unrolled instruction.
- A sequence of 2,000 written calls, 20,084 bytes of text, took 29.0 MB, and one of 10,000 calls, 100,084 bytes, took 88.4 MB, about 350 bytes per byte of text beyond the instructions.
- A register declared with no gates took about 1.3 to 1.4 KB per qubit and 1.1 to 1.3 KB per bit for 8,192 to 1,048,576 wires, mostly in native allocations that Python's tracemalloc does not see.

The estimate is 1.07 to 1.23 times the loop and sequence measurements and 1.6 to 1.8 times the register measurements, except the smallest inputs, where the fixed 16 MiB dominates. Revisit when the importer, the writer subset or Qiskit's circuit storage changes.

### Circuit resource calibration

The caller chooses resource work explicitly as a formula or an inspection of prepared circuits. The matched-workload measurements below document calibration fixtures. They do not choose a resource tier or establish accuracy for a new input.

The independent product-formula (PF) checks are in `tests/test_lchs_resource_structural_law.py`. `test_product_formula_law_matches_recursive_built_select` compares the formula with the CX count of the built SELECT after `decompose(reps=10)`. The transpiled checks in the same file use basis `cx,u`, optimization level 0 and transpiler seed 7. These fixture counts do not justify circuit construction at a new workload scale.

The PF accuracy rows span address widths 3, 4 and 5, formula-occurrence counts 2, 3 and 10, and measured/block/analytic CX triples `34/34/34`, `90/90/90` and `422/422/426`. The largest analytic/measured ratio is `426/422 = 1.00948...`. Positive-amplitude PREP pairs use `2*max(0,2**a-2)` CX. The generic complex system preparation adds at most `2*max(0,2**n-2)`. The two-level rows saturate this formula, while the heat row uses a cheaper system-state fast path.

QLS and LCHS-QSP estimates follow the query classes, controls, projector predicates, PREP and reconstruction scales that planning chose. The inspection of prepared circuits uses the same choices. The resource tests compare structural relations and matched counts of Qiskit instructions. Historical compiler counts are not calibration for a changed construction or a portable accuracy interval.

### Clifford and T angle sets

`src/nwqlib/resources/records.py::CLIFFORD_ANGLES` and `T_ANGLES` are the conventional angles that name a one-qubit phase or single-axis rotation. A phase or rotation by 0, ±pi/2, ±pi, ±3pi/2 or ±2pi is a Clifford gate, and one by ±pi/4 is one T gate up to Clifford gates, in each case up to global phase.

The resource fold's primitive recipes (`fold._Fold.primitive`) and the QHD rotation-count formulas (`src/nwqlib/algorithms/qhd/resources.py::rotation_population` and `_binary_population`) classify every emitted angle with these sets. The comparison is exact on the binary64 value, with no reduction modulo 2 pi and no tolerance, so a nearby arbitrary angle is never counted as a Clifford or T gate. The sets are an angle convention, not tuned values. Revisit when a new primitive or rotation gate uses another angle convention.

## Runs and archives

These sizes and windows govern the run log, a Run's readouts and its saved files.

### Local journal scalar admission

`nwqlib._run_journal._json_bound` bounds the size of a JSON value before the value is encoded. It computes the bound from the escaped UTF-8 string lengths, the decimal lengths of integers, the exact punctuation and an upper bound of 32 bytes per finite binary64 value. It traverses Record fields and rejects nesting deeper than 128. The float allowance exceeds the longest decimal representation of a finite binary64 value. The depth cap is an untuned recursion boundary.

`Run._write` encodes each row change once, after a walk of its containers that applies the same key, scalar and nesting rules and stops at Records. Except for the rows of work already started, it checks the measured UTF-8 size of the change against the remaining data limit. FrozenArray values use their existing dtype, shape and base64 JSON form. The check computes the encoded size of such an array from its metadata and includes the shape list in the nesting limit.

The limit on saved data bounds the encoded bytes of new work and new records. The method that produces the data checks its live arrays and serialization workspace. The encoded sizes are checked again after encoding. These size bounds do not estimate CPU or RSS.

The bytes set aside before circuits run use the same bound for the declared readout and values. The `KernelApplication` records of a classical routine, which the routine declares in `SelectedKernel.application_bytes`, are set aside with the routine's outputs. The other records of an execution that has started, such as the job text of its observation, its timing, provider messages and failure text, are not set aside. They are counted at their encoded size when they are saved. They are saved even when the Run's total then exceeds `max_data_bytes`.

[SQLite's default single-row length limit](https://www.sqlite.org/limits.html) is 1,000,000,000 bytes, independent of `max_data_bytes` and subject to the installed SQLite build.

#### Further size constants

The run log, the archive readers and the backend adapters use these further size constants. None of them changes which data are saved.

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| `_run_journal.py::LocalJournal.commit` and `_prepared_execution.py::Run._saved_payload`, binary block size | 1 MiB (`PAYLOAD_BLOCK_BYTES`), whatever the data limit | `src/nwqlib/_run_journal.py`, `src/nwqlib/_prepared_execution.py` | It keeps each saved value far below SQLite's per-value limit and bounds the buffer of each block-wise read. Reloading must read with the same block size. Revisit for a changed SQLite value limit or read buffer requirement, in both sites together. |
| `artifacts.py::_check_finite_blocks`, finiteness-check block when an array is saved (`ArtifactStore._publish`), and `artifacts.py::probability_readout`, block of its finiteness and nonnegativity checks and of its `math.fsum` total | `_FINITE_CHECK_ENTRIES = 65536` entries, or one leading-axis slice when that slice is longer | `src/nwqlib/artifacts.py` | It bounds the Boolean mask of `np.isfinite` (and of `values >= 0`) to 64 KiB, and the list of Python floats that `math.fsum` reads to one block, instead of one entry per array entry. The block length is untuned. Any block length gives the same accept or reject decision and the same correctly rounded total. Revisit for a measured cost of saving arrays that a different block length reduces. |
| `_prepared_execution.py::_merged_associations`, provider association check | 32 bytes per item | `src/nwqlib/_prepared_execution.py` | It is a cheap check before `_merged_associations` builds its lookup tables. The saved items already fit the data cap at more than 32 bytes each (an attempt UUID alone has 36 characters), so the check rejects only an oversized provider report, before the loop reads it. Revisit for a different format of attempt identifiers. |
| Adapters reading saved or returned JSON text (`backends/ibm_runtime.py`, `ionq.py`, `nexus.py`) | `4 * len(text)` | `src/nwqlib/backends/ibm_runtime.py`, `src/nwqlib/backends/ionq.py`, `src/nwqlib/backends/nexus.py` | UTF-8 encodes at most 4 bytes per character, and the text has at most `len(text)` JSON nodes. The value is checked against the Run's data cap before parsing. It bounds the text, not the memory of the parsed objects. Revisit for a parse whose object memory must also be bounded. |
| IonQ writing or reading a saved QPY payload (`backends/ionq.py`) | `2 * max_input_bytes` before a QPY dump, `2 * len(payload)` before a saved payload is decoded, each against the Run's data limit | `src/nwqlib/backends/ionq.py` | It is an untuned allowance for the encoded bytes plus one payload-sized copy (the `getvalue()` bytes of the QPY buffer or the stream that `qpy.load` reads). Revisit for a changed serializer or decoder that keeps more copies. |
| IBM writing or reading a saved QPY payload of `b` bytes (`backends/_qpy_buffer.py::run_qpy_buffer`, `backends/ibm_runtime.py::restore_native`, `restore_template`) | `2b`, with what the Run holds, against the Method's `max_bytes` or the physical memory, before the buffer takes the bytes and before a saved payload is decoded. `b` against the bytes left of `max_data_bytes`, when it is written | `src/nwqlib/backends/_qpy_buffer.py`, `src/nwqlib/backends/ibm_runtime.py` | Memory and stored data are separate quantities, so each has its own limit, and `max_data_bytes=None` leaves the memory comparison in force. `2b` is an untuned coarse allowance for the encoded bytes plus one payload-sized copy (the `getvalue()` bytes of the buffer or the stream that `qpy.load` reads). Revisit for a changed serializer or decoder that keeps more copies, or a Qiskit version that writes a circuit in pieces. Details in the note below the table. |
| `backends/ibm_runtime.py::sampler_decode_bytes` | `S*(9*Q+w+32)` bytes for `S` shots, `w=sum(w_r)` bits and `Q=sum(ceil(w_r/8))` packed bytes per shot | `src/nwqlib/backends/ibm_runtime.py` | It is a coarse estimate of the arrays of joining and decoding one Sampler PUB, checked once before the join. Revisit for a changed join, count representation or NumPy unique implementation. Details in the note below the table. |

**IBM writing or reading a saved QPY payload of `b` bytes.** Value: While the payload is written, `b` is the buffer's next length, the larger of its length and the end of the write.

Reason and revisit condition: `2b` is not a bound on process memory, and SDK temporaries and the spare capacity of `BytesIO` are outside it. Each payload takes a new key, so all of its bytes are new stored data. Qiskit 2.6.0's `qpy.dump` hands over a whole circuit in one write, so the comparison cannot stop the SDK's own serialization. `Run._write` counts the actual bytes when the record commits.

**`backends/ibm_runtime.py::sampler_decode_bytes`.** Qiskit's `BitArray.concatenate_bits` unpacks each register to one byte per bit of its padded bytes, `8*Q` per shot, joins the `w` bits and packs them into at most `Q` bytes. Up to 64 bits, the joined integers, their gathered classical order and `np.unique` take about four 8-byte arrays per shot, covered by the 32.

With Qiskit 2.6.0 and NumPy 2.5.2, the measured array peak of one decode was 43 to 83 percent of the estimate for one to eight registers of 1 to 64 bits in total and 1,000 or 100,000 shots. Above 64 bits, the bit-string count dictionary is Python objects and is not included.

### Readout allowances

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| Probability trajectory JSON headers | Maximum over valid dense and sparse encodings | `src/nwqlib/_prepared_execution.py::_probability_point_metadata` | The bytes set aside for each point cover its ProbabilityArrays record, the growth of its saved-array row and its payload-reference rows, using the field-tree bound of the run log and a job identifier of the length that the backend states (`native_job_id_length`). Sparse entry counts are bounded by `(2**q - 1)//(W + 1)`, with `W = ceil(q/64)`. Binary values have their own `8*2**q` bytes set aside. Revisit when the record schema, the encoding choice or the sequence of saving arrays changes. |
| Projected reduction workspace | `49*2**n + 320*M + 2**17` bytes for one `projected_moments` point with n coordinates and M Pauli terms of the observable, without the `320*M` part for a mass-only reduction | `src/nwqlib/_quantum_readout.py::_projected_workspace`, checked by `src/nwqlib/_prepared_execution.py::_admit_trajectory_work` | The reductions run one at a time after the simulation while the kept saves are held, so the kept saves (on Aer the saved states, probabilities and expectations, otherwise the saved states) plus the largest workspace must fit `simulator_memory_mb` before native preparation. Revisit when `reduce_scaled`, `scaled_projected_moment`, `amplitudes._slice`, the grouping of `apply_terms` or the Python version changes. Details in the note below the table. |
| `amplitudes.py::admit_materialization` | `16*N+192*M` bytes | `src/nwqlib/amplitudes.py` | It is the check before a requested amplitude readout, not a check of a scientific property. The complex128 state vector from the backend has N entries. M requested entries require bounded gather, normalization and physical-scaling buffers. The bound of 192 bytes per output covers the known arrays that exist at the same time. Wider mass projection adds `16*W+8*k` bytes for a contiguous slice or `80*W+8*k` for an indexed slice. Revisit when the reduction buffers or the backend's state representation change. |

**Projected reduction workspace.** With N = 2**n and d <= N physical entries, the noncontiguous gather of `amplitudes._slice` holds index and counter arrays with their shift temporaries (32d bytes) and the gathered slice (16d), which stays live. The moment then holds the zero-padded framed vector with the Pauli action's output and finite-mask reserve (33N, `pauli_action_requirements` for a complex input). The peak is 16d + 33N <= 49N.

While the action runs, each term keeps the packed table (32 bytes) and the framed copy that `PauliTerms._snapshot` makes (32). `apply_terms` groups the terms in Python containers, a dict from each flip key to a list of member indices and a list of rotated complex coefficients.

On CPython 3.12, with 64-bit flip keys and one group per term, tracemalloc measured the containers of `apply_terms` at 760 term counts from 1 to 300,000, chosen around the counts where the dict grows. At the measured counts from 6 to 300,000 terms their peak is at most 254 bytes per term, and for 1 to 5 terms at most 1,282 bytes in all, whose excess over 254 bytes per term fits in the 2**17 part. The 254 bytes and the two 32-byte tables give 318 bytes per term, rounded to 320.

The framed coefficient copy, identity mask and saved real parts are released before the action. The action's grouped tiles (at most 98,304 bytes) and the mass tiles (under `2**15`) fit in `2**17`.

Python objects of the parsed parameters and the process's resident memory are not counted. A tracemalloc measurement of the reduction stays below this bound for observables with 32 flip masks and with about 900 (`tests/test_quantum_readout.py`).

### Runtime seed range

`MAX_RUNTIME_SEED = 2**32 - 1` in `src/nwqlib/core/planning.py` bounds the backend seed recorded in `RuntimeOptions`. Method and backend PCG64 streams derive from the chosen SeedSequence. Draws fixed before running are saved in order, and resume restores the saved state and pending draw. There is no arithmetic offset or wraparound. Revisit for a changed backend seed domain.

### Readout count representation

`_validation.MAX_COUNT`, also named `nwqlib.execution.MAX_COUNT`, is `2**63 - 1`. This is a representation boundary, not a statistical or workload tolerance. `ObservationChunk.histogram()` returns counts as int64 weights. A counts declaration requires `1 <= shots <= 2**63 - 1`. Every construction and load path rejects an `ObservationChunk` unless its counts meet these conditions:

- each count is at most that maximum,
- their exact total equals its returned shots,
- that total is within its requested shots.

An int64 sum of one validated chunk's counts therefore cannot overflow. Totals across several executions need an overflow-safe accumulation. Revisit for a wider integer weight representation.

### Selected amplitude mass consistency

Amplitude readout from a backend and the amplitude and classical-routine results of QLS use the shared `nwqlib._validation.NUMERICAL_RELATION_RTOL` convention, written `w` below. The window `w` is a numerical input convention, not a simulator error theorem, recovery scale or verification threshold. The checks are these:

- A negative mass is rejected.
- For algorithm mass `a` and physical mass `p`, the subset check requires `p-a <= w*max(1,a)`. A Plan selecting the whole branch uses the two-sided difference. Raw values remain unchanged.
- When its preparation record supplies a `saved_state_probability_window`, an amplitude readout also requires each normalized mass to be at most one plus that window (`ObservationChunk.validate_unit_bound`). The available window is never below `w`. An unassessed saved-state correction leaves only the nonnegativity check.
- Classical-routine QLS masses must be at most `1+w`.

The comparison adds no norm evaluation. An exact scalar QLS result reports the masses of its saved reduction, whose subset relation carries the classical mass allowance of `_quantum_readout.validate_saved_masses`. A sampled QLS result compares nested integer counts. On a Plan that selects the whole branch, both report one mass for the algorithm and physical subsets together.

### Projected scalar reduction

The exact projected reduction scans masses in tiles of at most 1024 amplitudes (`tile <= 1024`). Its workspace is the projected reduction workspace in [Readout allowances](#readout-allowances). `_quantum_readout.pair_value` accepts saved scalar exponents in `[-8192, 8192]`, a derived bound for finite binary64 inputs and accepted lengths below `2**51`, not a precision cutoff.

The projected reduction resolves only the `amplitude-derived masses` label of the preparation record that produced its data. Its own classical allowance for each declared outcome set X is `a_X = gamma(2*n_X+1)` with:

```text
U_X = 32*n_X*eta*M_hat_X/(1-(2*n_X+1)*u)
```

Here `u=2**-53` and `eta=2**-1074`. `validate_saved_masses` uses one of two windows:

- With the resulting qualified budget delta of the backend state (its [state budget](glossary.md#state-budget)), it uses the complete-mass window `2*delta+delta**2+a_F*(1+delta)**2+U_F`.
- If another assumption of the backend derivation remains unavailable, it uses the probability-window convention `omega+a_F*(1+omega)+U_F`.

The reducer registry supplies the resolved budget when the saved simulator states are collected, and LCHS and QLS use the same resolution when they save their results. Revisit these for a different mass routine or a wider domain of backend states.

### Binary inference representation

Binary counts are Python integers with no upper limit, and accumulation adds them exactly. The family size F is an integer too. The failure probability `alpha = delta/F` of each member is the exact quotient rounded once to binary64, so F beyond the binary64 range gives a subnormal alpha, or zero and an unavailable interval with its reason.

The point estimate (n0-n1)/n is rounded once from the exact ratio. The exact sample-mean variance is saved as a `Rational`, or reported unavailable with its reason when its reduced integers exceed what a saved record holds.

The Hoeffding radius sqrt(2L/n) is evaluated in binary64, from logarithms when n exceeds the binary64 range. When the radius falls below the resolution of the mean, which no n up to 2**53 reaches, the exact endpoints are rounded outward with the radius raised to at least the smallest subnormal, so the interval keeps a positive width. As for every n, this is not a certified arithmetic bound.

Beta posterior construction checks that positive prior/count inputs and tail probabilities survive binary64 addition/complement, so a count above 2**53 gives an unavailable Beta interval with its reason.

Revisit for another explicitly supported numerical representation.

The `BinaryReadoutMitigation.minimum_contrast` value is a caller-chosen conditioning threshold (default 0.05), not an inferred calibration-quality guarantee.

#### Beta interval shape limit

`nwqlib.evidence.binary.MAX_BETA_SHAPE_TOTAL` is `5e11`. When the posterior shape total a+b exceeds it, the equal-tail Beta interval is unavailable, and the posterior mean and variance remain available. Below it the lower endpoint is SciPy's `betaincinv(a, b, alpha/2)` and the upper endpoint is `betainccinv(a, b, alpha/2)`, which inverts the complement 1-I_x(a,b) directly because rounding 1-alpha/2 changes the upper tail by up to 2**-54.

The accuracy criterion is an endpoint error of at most 1e-3 posterior standard deviations. For a near-normal posterior an endpoint error of eps standard deviations changes the tail mass alpha/2 by a relative amount of about `eps*phi(z)/Phi(-z)`, where z > 0 solves Phi(-z) = alpha/2. That ratio is 2.3 at alpha/2 = 0.025 and 8.4 at `2**-54`, the smallest accepted tail, so for such a posterior the criterion keeps each tail mass within 1 percent of alpha/2.

##### Measurement of the threshold

The threshold is measured. The reference integrates the Beta density with mpmath 1.3.0 at 50 digits over one-standard-deviation panels and refines each quantile by safeguarded Newton steps. Where `mpmath.betainc` also runs, the two agree to better than 1e-26 in relative tail mass. For Beta(a, 1), whose lower quantile is (alpha/2)**(1/a), the reference matches that closed form within 1e-22 standard deviations up to a = 1e13.

The fixed grid takes, at each a+b:

- zero fractions n0/n = 0.5, 0.3, 0.7, 0.1, 0.9, 1e-3 and 0.999,
- the counts n0 = 0, n0 = 10, n1 = 0 and n1 = 10,
- the uniform prior and, for n0 = 0, also the Jeffreys prior,
- tails alpha/2 = 0.025, 1e-6, 1e-12 and 6e-17,
- both endpoints.

The dense sample adds 300 zero fractions, 150 log-uniform in [1e-6, 0.5] and their mirror images, with the same tails and the uniform prior.

SciPy 1.18.1, NumPy 2.5.2 and Python 3.12.14 on macOS arm64 gave these largest endpoint errors, in posterior standard deviations:

| a+b | Fixed grid | Dense sample |
| --- | --- | --- |
| 1e10 | 4.1e-7 | |
| 1e11 | 1.4e-5 | |
| 5e11 | 2.6e-4 | 4.4e-4 |
| 1e12 | 4.3e-4 | 1.2e-3 |
| 2e12 | 5.1e-4 | 2.0e-3 |
| 5e12 | 1.1e-3 | |
| 1e13 | 4.1e-3 | |

The error grows about in proportion to a+b, and the largest dense-sample errors are about 10(a+b)u with u = `2**-53`. That scale is consistent with rounding of order (a+b)u in the exponent `a*ln(x) + b*ln(1-x)` of the incomplete beta prefactor, an explanation inferred from the scaling alone.

5e11 is the largest measured total whose samples stayed below 1e-3, with a factor of 2.3 to spare. On Ubuntu aarch64 with SciPy 1.18.1, a retest found a largest endpoint error of 2.58e-4 posterior standard deviations at a+b = 5e11, so the same 1e-3 criterion holds there. A sampled maximum does not bound every input. Revisit when SciPy changes its incomplete beta inverse, or with a routine that evaluates I_x(a,b) in extended precision.

### Saved JSON and analysis-origin admission

`ArchiveFiles.read_json` checks the file-byte allowance of a folder opened with one before reading the JSON. The run log checks its cumulative saved bytes before reading rows. Its 128-level nesting limit applies when writing a row and bounds the writer's recursive size calculation.

`capture_analysis_origin(max_dependencies=64)` bounds the complete supplied list or tuple of package names, including duplicates, before deduplication and version lookups. The fixed `nwqlib` and `pydantic` names are additional. External code that records an analysis origin can choose a larger explicit bound for a known list of dependencies. These are installed metadata queries, not imports or scientific execution.

#### Record identity JSON

`src/nwqlib/core/records.py::Record.content_id` encodes the record's fields as JSON text, the identity JSON, and hashes its UTF-8 bytes. A nested record enters the identity JSON as its type and content hash, which it computes and keeps first, and a `FrozenArray` as the SHA-256 digest of its elements, read in place. The identity JSON therefore grows with a record's own fields other than arrays and with its number of nested records, not with their contents.

`model_dump` shares the record's scalar objects, so the hash holds two copies of the JSON beyond the record's own data. Each nested record afterwards keeps its content hash, a 71-character string. The record does not know its caller's `max_bytes`, so no check applies there.

An ordinary JSON dump, such as `Plan.to_record` or `Result.save`, copies the containers of each nested record once more, because every record's serialization is wrapped to write that reference. For a q = 6 Pauli Expectation Plan this raised the peak per term from 200 to 854 bytes in `to_record` and from 654 to 1,684 bytes in `Result.save` (Python 3.12.14, Pydantic 2.13.5, macOS arm64). The copy is transient, and saving counts written file bytes, not Python objects. Revisit when a workflow's save becomes memory bound, or when Pydantic can choose a serializer per call without inferring the result again.

The table lists the records whose JSON grows with the problem size, the check that bounds each one and whether that bound also covers the identity JSON.

| Records | Size grows with | Bounded by | Identity JSON against that bound |
| --- | --- | --- | --- |
| `evidence/energy_shift.py::EnergyEndpoint` (`table_keys`, `table_values`) | M Pauli rows, or nnz or D² scanned matrix entries | `_operator_table` | Covered. The identity JSON of the endpoint, or of a record that holds it, contains the digests of the tables, not their elements. |
| `ir/records.py::Program` with its nodes, settings and bindings, and `blocks/records.py::SelectedConstruction.selections`, one per Program signature | Definitions, signatures, measurement settings and bindings | `src/nwqlib/ir/expressions.py::AdmissionLimits`, no default limit on declarations or kept fields | The declaration count is independent of D and M. Explicit field and checking-work limits apply independently. Details in the note below the table. |
| Pauli-term reconstructions and readout specs: `ExpectationReconstruction`, `FixedGCIMReconstruction`, `QPEReconstruction`, `LCHSReconstruction`, `QLSReconstruction`, `AdaptReconstruction` with `AdaptPoolMember`, and `core/planning.py::ObservableEstimateSpec` and `ObservationSpec` | M terms of an accepted Pauli operator, and for ADAPT its Hamiltonian and pool terms | The check of the operator input, which adds `S=3*max(2q+120,150)+112` bytes per term (`src/nwqlib/operators/inputs.py::_pauli_identity_bytes`) to `q+4L` per label term, `4L` per mask term and `5L` per `SparsePauliOp` term. The Fermion mapping and the final Pauli expansion of `FactorizedOperatorProduct` include `S` in their formulas. | Covered for QPE, the ADAPT Hamiltonian and pool, Expectation without sampled counts, the labels of grouped sampled Expectation and QLS with vector or exact scalar output. The note below the table gives the Lanczos case, the derivation of `S` and `J`, and the measurements. |
| `execution.py::ObservationChunk`, `ObservationView`, `ExecutionTrace` and the contribution lists of `core/analysis.py::Result` | Executions, their count bins, and their probability array manifests and summaries | The output bytes set aside before each execution, the item and payload check before the backend circuit is prepared and `max_total_circuits` | Proportional. The bytes set aside bound a chunk's declared values and fixed header. Its other fields are counted at their encoded size when it is saved and are not bounded by `max_data_bytes`. Arrays are separate saved files whose manifests hold digests only. Details in the note below the table. |
| `qhd/constrained_records.py::AugmentedLagrangianRecord` with its `ALIteration` rounds | Rounds times the constraints and variables of the problem | `src/nwqlib/algorithms/qhd/constrained.py::_admit_layer_work` | Proportional. The record holds at most 91 JSON values per unit of layer work counted by the check. The inner Results of the rounds are separate records bounded by their own rows. Details in the note below the table. |
| `qhd/constrained_records.py::AugmentedLagrangianRecord` with nested `BoxRefinementResult` records | R saved rounds, m kept constraints, d variables, n_r completed levels and b_r split levels in round r | For solver-produced records with integer entropy, one-entry round spawn keys, at most one QHD missing-data reason per round and level spawn keys of length at most two, `R <= options.max_iterations`, `n_r <= refinement.max_levels` and `b_r <= min(n_r, refinement.max_splits)` separately in each round, with b_r = 0 when splits are disabled. | Structurally proportional, with root and zero-level configuration terms explicit. Identity JSON bytes are unbudgeted because text lengths, including aggregated unknown-count reasons, and integer digit counts are not bounded by this formula or `qhd.max_bytes`. Inner QHD Results are separate records. The note below the table gives the leaf bound. |
| `qhd/refinement_records.py::BoxRefinementResult` | n completed levels, b split levels, d variables and the length g of both Gaussian parameter vectors, or g = 0 for other initial states | `options.max_levels` bounds n, and `b <= min(n, options.max_splits)`, with b = 0 when splits are disabled. At most `2*g + 147 + n*(14*d + 77) + b*(8*d + 13)` scalar leaves for level spawn keys of length at most two, or `2*g + 147 + n*(14*d + 76) + b*(8*d + 13)` for standalone refinement. Details in [Refinement record size](#refinement-record-size). | Structurally proportional, with the fixed configuration term present even at zero levels. Leaves include nulls and the content hashes of exported records, and exclude object keys and containers. The hash wrapper adds two scalar leaves to the hashed fields. Identity JSON bytes are unbudgeted because scalar strings and integers have variable encoded lengths. Live QHD Results are outside the record's content hash. |
| `qhd/records.py::SupportValues` and `QHDReconstruction.initial_amplitudes` | E total support entries, up to `D = K**d` for a full support, and d K one-variable grid entries | `QHD._admit_symbolic_work` with the byte formulas of `method._support_table_bytes` | Covered. QHD support tables and initial amplitudes are checked by `QHD._admit_symbolic_work` before their construction and first content-hash computation. Their content hashes read each array's digest in place, so the identity JSON grows with the number of tables and initial vectors and the decimal digits of their sizes. The byte formulas in `_support_table_bytes` count it beside the live arrays. |
| QHD grids and marginals, QLS and QSP polynomial coefficients and phases, LCHS quadrature and Duhamel nodes, Lanczos moments, FixedGCIM pencils, `PlanEstimate` and telemetry rows | Grid points, degree, nodes, Krylov dimension, basis size or assessments | Their checks: QHD selected operation sizes, the QLS and QSP polynomial and phase arrays compared with `max_bytes` before they are formed, the LCHS quadrature work and byte checks (for Duhamel nodes an explicit `max_quadrature_work` compared with `duhamel_nodes**2` in `src/nwqlib/algorithms/lchs/host.py`), the Krylov dimension, `max_basis_size=64` and the telemetry comparison's `max_comparisons=100000` | Fixed or method-level limits independent of D. |

**`ir/records.py::Program` and `SelectedConstruction`.** For b>1 basis states and G nonempty groups, sampled FixedGCIM with both the real and imaginary parts measured has b²G experiments, the larger of its two measurement choices, and real-only measurement has b(b+1)G/2. With both parts measured, two body/batch definitions per experiment, block and signature definitions and register/classical declarations give `(2*b**2+2)*G+4*b+19` combined declarations. At b=3 this is `20*G+31`.

For example, for a 20-qubit, 8083-term molecular Hamiltonian at b=3 basis states, a sampled FixedGCIM Plan with G=1285 measurement groups has 11,565 circuits and 25,731 declarations with both parts measured. Even singleton grouping of its Pauli terms has at most 161,691 declarations.

The declaration count is a record count and sets aside no arrays. Planning, the count of kept fields, work, bytes and the work submitted for execution remain separate controls.

**Pauli-term reconstructions and readout specs.** `LanczosReconstruction` holds no per-term data. It saves the scalar frame and the content hash of its Pauli table, and the bound Plan derives its SELECT readout table (`src/nwqlib/algorithms/lanczos/readout.py::LanczosReadout`) from that table after planning and after loading.

`S = 3J + 112` bytes with `J = max(2q + 120, 150)`, which is 562 bytes for q up to 15. Each record's identity JSON is computed on its own, a nested record first, so one copy holds a term in its widest single layout. That layout is J bytes:

- 150 for a per-term `PauliTerm` or `PauliCoefficient` record, which enters its parent as a 145-character reference, with a separator and 4 bytes of list brackets,
- at most `2q + 120` for a label and coefficient written inline, as in the readout spec of a provider-estimate Expectation, QPE's kept labels, ADAPT's Hamiltonian and pool terms and the Lanczos rows.

Three copies of J cover the two JSON copies made for the content hash and one copy that bounds the records' own label and coefficient data. Each per-term record also keeps its content hash, a 71-character string of 112 bytes on CPython 3.12, for as long as the Plan. A Method that builds no per-term record, such as QPE or Lanczos, is charged the same share, because the input is checked before a Method is chosen.

In exact Expectation Plans, the reconstruction's identity JSON grew by 145 bytes per term and the readout spec's by q + 3, and the content hashes that the per-term records kept added 112 bytes per term. These Plans had q = 6, 12 and 40 and 200 to 400 random Pauli labels with standard normal coefficients and an occupation reference state (Python 3.12.14 on macOS arm64).

Quantum ADAPT stores the commutators of all pool members once, in a table of arrays outside the Plan record, and the record keeps the table's size (`AdaptCommutatorTable`) and each member's row count. Commutator construction counts what the table already holds against the byte limit (see the rows for `_commutator_arrays` and `commutator_table` in [GCiM work and byte limits](#gcim-work-and-byte-limits)).

At q = 12, FixedGCIM with two occupation basis states and LCHS on a periodic stencil with product-formula evolution add 8.9 to 12.8 KB per Pauli term of the observable or Hamiltonian, mostly in the Program and its selections. That growth far exceeds J, so `AdmissionLimits` (the `ir/records.py::Program` row) bounds them instead, as it bounds the group experiments of sampled Expectation. The largest accepted Plans of these kinds hold 341 terms and 4.4 MB of JSON for FixedGCIM, and 57 terms and 0.6 MB of JSON for LCHS.

QLS on `PeriodicStencil(12, mass=1.0, diffusion=0.25)` with the all-zero occupation RHS, and with the labels and coefficients of the sampled Expectation measurement in the note on `ir/records.py::Program` and `SelectedConstruction`, binds each term of an exact `QuadraticForm` or `NormalizedExpectation` output once, in the parameters of its one reduction. Its Plan JSON grew by 38.5 bytes per term between the 40- and 80-term prefixes, within J.

Sampled QLS Program size also depends on the distinct measured-register maps. Allocate, Release, coherent evolution and one-site basis changes are shared. Each distinct position/wire pair supplies one Measure definition, and each distinct measured register supplies one Sequence. Their additional record allowance and count-table bounds are stated in the QLS sampled count registers row of [QLS construction and readout limits](#qls-construction-and-readout-limits). The Program itself is checked against its limits on kept fields and lifecycle work.

**`execution.py::ObservationChunk`, `ObservationView`, `ExecutionTrace` and the contribution lists of `core/analysis.py::Result`.** They are bounded by these checks:

- The output bytes set aside before each execution, counted against `ExecutionLimits.max_data_bytes`. They cover the encoded readout declaration, the declared values and eight bytes per possible outcome of a probability array, and for a trajectory each point's one-point declaration, fixed chunk header and values (`_prepared_execution.trajectory_reservation`).
- The item and payload check before the backend circuit is prepared (`_prepared_execution._admit_readout`).
- `max_total_circuits`.

**`qhd/constrained_records.py::AugmentedLagrangianRecord` with its `ALIteration` rounds.** Bounded by: Each accepted round evaluates f and every constraint at a point of d coordinates for at least `(1 + m)(1 + d)` work units with m constraints. Under `inequality_form="phr"`, it saves at most `6 m + 2 d + 91` JSON values outside a nested refinement, counting nested content hashes, versions and unknown-count reasons (70 to 92 values for one to four inequality constraints on one to three variables). With the inequality representation of the other forms, it saves at most `29 m + 3 d + 100` for m >= 1, or `3 d + 102` for m = 0 ([augmented-Lagrangian record size](#augmented-lagrangian-record-size)).

Identity JSON against that bound: Under the other forms the ratio of the round bound to the round's layer work, `(29 m + 3 d + 100)/((1 + m)(1 + d))`, is at most 33 for m, d >= 1, and `(3 d + 102)/(1 + d)` is at most 52.5 for m = 0 and d >= 1.

**`AugmentedLagrangianRecord` with nested `BoxRefinementResult` records.** Leaves include nulls and the content hashes of exported records, and exclude object keys and containers. The hash wrapper adds two scalar leaves to the hashed fields.

Write H for the scalar leaves outside `iterations`, including the QHD configuration, root refinement options and aggregate resources, and g_r for the length of both Gaussian parameter vectors, or zero for other initial states. If H_other excludes the root QHD field as well, `H = H_other + 34 + 2*g_0`, where g_0 is the root Gaussian length or zero for other initial states. The scalar-leaf bound, summing over nested refinements that exist, is:

```text
H + R*(6*m + 2*d + 91) + sum_r(2*g_r + 147 + n_r*(14*d + 77) + b_r*(8*d + 13))
```

The direct round bound under `inequality_form="phr"` is `6*m + 2*d + 91`, including at most 49 resource leaves. Under the other forms each round has its own bound, at most `29*m + 3*d + 100` for m >= 1 or `3*d + 102` for m = 0, and the level terms of its refinement count the `d + s` variables of its inner problem with s slack variables ([augmented-Lagrangian record size](#augmented-lagrangian-record-size)).

`_admit_layer_work` bounds the work set aside for the layer's evaluations. Each completed level's QHD running total includes at least d*K work units, where K is `qhd.num_grid_points`. For d >= 1 and K >= 2, `14*d + 77 <= 46*d*K` without a split and `22*d + 90 <= 56*d*K` with a split.

Revisit when a record type starts holding data that grows with the problem, or when a per-term Pauli record grows past J.

##### Augmented-Lagrangian record size

Count the scalar JSON leaves of the exported `qhd/constrained_records.py::AugmentedLagrangianRecord`, each number, Boolean, string or null once, including every nested record's schema, parent and content hashes, and excluding object keys and containers.

For solver-produced records with integer entropy, one-entry round spawn keys and at most one QHD missing-data reason per round, a round outside its nested refinement under `inequality_form="phr"` has at most `6 m + 2 d + 91` leaves for m kept constraints and d variables, the registered bound. Its `ALEvaluation` has at most `5 m + 2 d + 24`, its `mode_status` included, its `ALResources` at most 49 (18 counts, 14 nullable with one reason pair each, and 3 content hashes), and its other fields, a null refinement and a null representation included, at most `m + 18`.

Under the other forms, a round's `InnerRepresentation` with s slack variables and T trials has at most `d + m + 10 s + 10 T + 12` leaves. Replacing its null placeholder adds at most `d + m + 10 s + 10 T + 11` leaves. The evaluation's slack fields add at most `2 max(s - 1, 0)` leaves, because both remain null when s = 0. The number of leaves of the round is therefore at most:

```text
6 m + 2 d + 91 + d + m + 10 s + 10 T + 11 + 2 max(s - 1, 0)
```

With `s, T <= m`, this is at most `29 m + 3 d + 100` for m >= 1, and at most `3 d + 102` when m = 0.

A nested refinement with n completed levels and b split levels adds at most `2 g + 147 + n (14 d + 77) + b (8 d + 13)` ([refinement record size](#refinement-record-size)), with d replaced by the `d + s` variables of a round with s slack variables, where g is the common length of a `GaussianState`'s center and widths, or zero for other initial states, and level spawn keys have at most two entries.

Let H count the leaves outside `iterations`. If H_other excludes the root `qhd` field as well, then `H = H_other + 34 + 2 g_0`, where g_0 is the root Gaussian length or zero for other initial states. H includes the problem, configurations, preprocessing, limits, scales, aggregate resources and remaining root fields.

With R saved rounds, the bound is `H + R (6 m + 2 d + 91)`, or H plus the sum of the round bounds above under another form, plus the nested-refinement bounds above, summed over refinements that exist. Adding each full refinement to the round bound overcounts its null placeholder by one.

There are at most `options.max_iterations` rounds and each nested history has at most `refinement.max_levels` levels, with `b <= min(n, refinement.max_splits)` separately in each round and b = 0 when splits are disabled. An unsplit level has at most `14 d + 77` leaves and a split level at most `22 d + 90`. Each completed level's running total counts at least d K work units, where K is `qhd.num_grid_points`. For d >= 1 and K >= 2, the unsplit level bound is at most `46 d K` and the split level bound at most `56 d K`. Root fields and each refinement's fixed term `2 g + 147` are accounted for separately, including zero-level refinements.

These counts give no byte allowance. Text such as the joined unknown-count reasons and integer digit counts have no fixed length, so content-hash JSON bytes are not budgeted by this rule or `qhd.max_bytes`.

##### Refinement record size

Count the scalar JSON leaves of the exported `qhd/refinement_records.py::BoxRefinementResult`, each number, Boolean, string or null once, including every nested record's schema, parent and content hashes and every allowed unknown-count reason pair, and excluding object keys and containers.

An unsplit level has at most `14 d + 75 + k` leaves for d variables and k entries in its spawn key. Its dimension-dependent fields contribute `14 d` from `box` and `next_box` (2d each), `intervals` (2d), the center and widths of a best-point `initial_state` (d each), and `spacing`, `point_indices`, `point`, `unit_point`, `axis_masses` and `region_axis_counts` (d each). Its 24 other scalar fields include `region_count`, `mode_status`, the null `split` and scalar `split_declined`, and `initial_state` adds at most its kind and 3 content hashes. There are 3 content-hash leaves and at most 44 resource leaves, from 15 counts, 3 resource content hashes and at most 13 reason pairs.

A `StallSplit` has `8 d + 14` leaves, replacing one null and adding `8 d + 13`. Standalone refinement has k = 1, so its unsplit bound is `14 d + 76` and its split bound `22 d + 89`. The augmented-Lagrangian layer has k = 2, so its unsplit bound is `14 d + 77` and its split bound `22 d + 90`.

The two region count fields, `region_axis_counts` and `region_count`, contribute d + 1 scalar leaves for counts. Exact readout (`shots=None`, in which a simulator computes probabilities, Pauli expectation values or amplitudes without shot sampling, subject to numerical rounding) uses two nulls, which also fit this bound for d >= 1. The separately computed report dictionary is outside the exported record and its content hash.

The fields outside `levels` add at most `2 g + 147` leaves, where g is the common length of a `GaussianState`'s center and widths, or zero for other initial states. This counts 11 for the eight scalar result fields and three content hashes, 14 for the options, 88 for total and stopped resources, and `34 + 2 g` for QHD. The QHD term includes 15 direct scalar settings, including `encoding` and `kinetic_model`, 3 content hashes, 5 schedule leaves, `4 + 2 g` initial-state leaves and 7 `BinarySynthesis` leaves. The binary-synthesis record has 4 settings and 3 content hashes and is exported for both encodings.

With n completed levels, b split levels and spawn keys of length at most two, the bound is `2 g + 147 + n (14 d + 77) + b (8 d + 13)`. Use 76 in place of 77 for standalone refinement. `options.max_levels` bounds n, and `b <= min(n, options.max_splits)`, with b = 0 when splits are disabled.

Each completed level's running total counts at least d K work units, where K is `qhd.num_grid_points`. For d >= 1 and K >= 2, `14 d + 77 <= 46 d K` without a split and `22 d + 90 <= 56 d K` with a split, since `46 d K - 14 d >= 78 d >= 77` and `56 d K - 22 d >= 90 d >= 90`. The fixed fields remain when no level completes.

These counts give no byte allowance because text lengths and integer digit counts vary. Identity JSON bytes are unbudgeted, and live QHD results are outside the record's content hash.

## Backends

These defaults and size limits belong to the backend adapters and the provider services they call.

### Provider and compiler policies

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| `execution.py::LOCAL_SIMULATORS` | `{"qiskit_aer", "nwqsim"}` | `src/nwqlib/execution.py` | These are the backend kinds that simulate on this machine, local Aer and a locally launched NWQ-Sim runner. On them and on classical-routine execution, `prepare(plan, settings="all")` prepares every setting known before running, because their preparation is local circuit construction with no remote compilation or provider charge. A Run on any other kind fills its unset circuit and shot budgets from `PAID_BUDGETS`. Revisit for a new local simulator, or a decision on preparing every setting on remote backends ([Limitations and open work](ROADMAP.md#preparing-every-setting-on-remote-backends)). |
| `backends/nwqsim.py`, `slurm.py`, `ionq.py`, `ibm_runtime.py` and `nexus.py`, `optimization_level` defaults | 0 for `nwqsim.py`, 0 for `slurm.py`, 0 for `ionq.py`, 1 for `ibm_runtime.py` and 1 for `nexus.py` | `src/nwqlib/backends/nwqsim.py`, `src/nwqlib/backends/slurm.py`, `src/nwqlib/backends/ionq.py`, `src/nwqlib/backends/ibm_runtime.py`, `src/nwqlib/backends/nexus.py` | These are the compiler optimization levels whose preparation records carry no `optimization_level` exclusion. A user may choose any level from 0 to 3, except with IonQ's `"native"` gateset, which accepts only level 0. Another level adds that exclusion. A preparation record carrying it has no `state_error()` bound, and the code that uses it takes its documented fallback. No error or resource accounting of the optimization is attempted. Revisit for an error derivation that covers an optimized compilation. |
| `backends/ionq.py`, request timeout | 30 seconds | `src/nwqlib/backends/ionq.py` | It is an untuned connect/read timeout for each HTTP request, not a total request or job deadline. Revisit for the chosen service and network workload. |
| `backends/ionq.py`, shots | 1–1,000,000 | `src/nwqlib/backends/ionq.py` | It is the `shots` range of the single-circuit and multi-circuit job types in IonQ's v0.4 [create-job reference](https://docs.ionq.com/api-reference/v0.4/jobs/create-job), which gives minimum 1 and maximum 1,000,000. A particular device may accept fewer shots. Revisit for a changed API version or a device-specific limit. |
| `backends/ionq.py::_json_bytes` | `max_data_bytes//3` | `src/nwqlib/backends/ionq.py` | It is an untuned factor of the serialization check, leaving room for simultaneous representations of the request and for run-log metadata. JSON text and outgoing UTF-8 bytes coexist. The factor is not a proof of Python-object or requests/SDK peak memory. Revisit for a changed serializer or transport lifetime. |
| `backends/ionq.py::_request` | read size 64 KiB and parse allowance `5 * size` | `src/nwqlib/backends/ionq.py` | The read size is untuned. Five times the bytes read is an untuned allowance for the parsed JSON, checked against the Run's data cap before `json.loads`. It is not a measured object-size ratio. Revisit for measured parse memory or a changed response format. Details in the note below the table. |
| `backends/ionq.py::IonQBackend.prepare` | `min(s, 2**q) * (q + len(str(s)) + 4) + 44` response bytes | `src/nwqlib/backends/ionq.py` | It is the size of the compact JSON of the largest raw histogram of s shots on q native qubits. Preparation refuses a circuit above `max_response_bytes` before any request. Revisit for a changed histogram format or key spelling. Details in the note below the table. |
| `backends/ionq.py`, bytes per circuit at launch and per item at batch refresh | 128 bytes per circuit at launch and 256 bytes per item at batch refresh | `src/nwqlib/backends/ionq.py` | They are untuned per-item allowances for the item names and associations those calls build, checked before building them. Revisit for a changed item naming or association record. |
| `backends/ionq.py::_decode` | `m*(c+64)` bytes for a histogram of m entries and c classical bits | `src/nwqlib/backends/ionq.py` | It is a coarse check of the decode before it starts, covering the larger of its two variants. It does not bound Python dictionary, string or integer memory. Revisit for a changed count domain, key spelling, output representation or unique implementation. Details in the note below the table. |
| `backends/nexus.py`, shots per program | 10,000 | `src/nwqlib/backends/nexus.py` | H2's published job limit keeps a job within its allowed calibration interval. See [H2 hardware credit limitations](https://docs.quantinuum.com/systems/user_guide/hardware_user_guide/h2.html#hardware-credit-limitations). Revisit for a changed provider contract or target. |
| `backends/nexus.py::_download_bytes` and `_decode_bytes` | `shots * (len(bits) + 8)` per download, and `shots * (4 * width + 8)` | `src/nwqlib/backends/nexus.py` | They are untuned allowances for one downloaded pytket result and for the outcome tuples and count labels built from it. Both are checked with the requested shots when a circuit is prepared, before any remote request, and again in `refresh` and `_decode`. At download, `refresh` uses the largest item because the program that a result belongs to is known only after download. Revisit for measured result sizes or a changed result format. |
| `backends/slurm.py::SlurmLauncher.admit` | `12 + len(profile.cluster.encode("ascii"))` response bytes | `src/nwqlib/backends/slurm.py` | The allowance covers a ten-digit supported job ID, the separator, the known cluster and one LF in canonical sbatch parsable output. Status and accounting responses can require a larger cap. Revisit for a changed job-ID domain, cluster-name rule or sbatch acknowledgement form, sbatch output on stderr, or a transport that introduces CRLF. Details in the note below the table. |
| `backends/slurm.py::SlurmTransport`, pipe read, and `backends/_auxiliary_process.py`, read | pipe read 64 KiB, and read 8 KiB with a 0.1 s select tick | `src/nwqlib/backends/slurm.py`, `src/nwqlib/backends/_auxiliary_process.py` | These values set an untuned I/O granularity. The byte caps and deadlines are enforced independently of these values. Revisit for a measured latency or throughput need. |
| `backends/nwqec.py`, epsilon | `1e-10` per gate or `1e-2` otherwise | `src/nwqlib/backends/nwqec.py` | They are untuned requested synthesis precision defaults under distinct compiler policies. The request is recorded, and its name does not certify the built circuit's error. Revisit for the intended synthesis accuracy or compiler policy. |
| Nexus execute-job programs | 300 | `src/nwqlib/backends/nexus.py::admit_batch` | It is the [documented Nexus job-size limit](https://docs.quantinuum.com/nexus/user_guide/concepts/jobs.html#job-size). Each program carries its own shots and cost cap. This limit counts program items, independently of the 10,000-shot per-item H2 policy. |
| IonQ multi-circuit job | 5,000 circuits and 150,000 gates | `src/nwqlib/backends/ionq.py::admit_batch` | These are the limits of IonQ's v0.4 [create-job reference](https://docs.ionq.com/api-reference/v0.4/jobs/create-job). A multi-circuit job holds at most 5,000 circuits and 150,000 gates in total across them. NWQLib counts one gate per entry of each circuit's IonQ JSON gate list, and the reference does not define the count further. The reference gives no gate limit for a single-circuit job, and NWQLib applies the same 150,000-gate total to one as its own cap. Revisit when the API version or the reference changes. |

**`backends/ionq.py::_request`.** With `size` bytes already read, each read asks for `min(64 KiB, max_response_bytes + 1 - size)` bytes, so the reader holds at most `max_response_bytes + 1` body bytes, and the extra byte reveals an oversized body. This relies on urllib3 version 2, which the `ionq` extra requires, returning at most the requested number of decoded bytes per read.

**`backends/ionq.py::IonQBackend.prepare`.** The histogram has at most `min(s, 2**q)` entries, each a quoted state key of at most q characters (the binary key of format v2, no shorter than the decimal key of format v1), a colon, a count of at most `len(str(s))` digits and a comma. The 44 bytes (`_HISTOGRAM_FRAME`) are the fixed v2 structure `{"histogram":{"registers":{"output_all":{...}}}}` less the last entry's comma, the larger of the two formats that `_decode` reads (v1 adds one byte). Whitespace and other response fields are counted only when the body is read.

**`backends/ionq.py::_decode`.** Up to 64 qubits and 64 classical bits, NumPy 2.5.2's unique with inverse indices, which merges equal outcomes, holds about seven eight-byte arrays and one Boolean mask per entry, about 57 bytes. Wider inputs use Python integers and bit-string keys, each written as JSON in c characters, at most seven count digits and its punctuation, c+16 bytes.

**`backends/slurm.py::SlurmLauncher.admit`.** `SlurmLauncher.admit` requires `max_response_bytes >= 12 + len(profile.cluster.encode("ascii"))` before the record of the intended submission and, through `launch`, before any write to the pending-job directory or scheduler call. The normal response cap and the check against the Run's data limit also apply to every command.

### Aer simulator

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| `AER_EXECUTION_DECOMPOSE_REPS` | 10 | `src/nwqlib/backends/qiskit_aer.py` | It is the largest number of decomposition passes that turn nested instructions that Aer does not execute directly, such as StatePreparation and controlled custom gates, into gates that Aer executes. Decomposition stops earlier once only instruction classes, names and representations that Aer supports remain. The metadata counts the passes made, including the final check. Some explicit-analysis preparation paths use the fixed budget. Revisit when Qiskit/Aer instruction support changes. |
| Aer STATEVECTOR trajectory count | 1 | `src/nwqlib/backends/qiskit_aer.py` | Exact readouts (`shots=None`), also those with a trajectory schedule of several points, run one explicitly requested pure-state trajectory, including measurement-conditioned execution. This is separate from SHOTS measurement budgets and the resource `shots` field. |
| Aer job identifier length | 36 ASCII characters | `src/nwqlib/backends/connection.py::AerBackend.native_job_id_length` | Aer 0.18.0 generates each job identifier with `str(uuid.uuid4())`. Its JSON string costs 38 bytes. The bytes set aside for each probability point of a trajectory count the array records with a job identifier of this length (`src/nwqlib/_prepared_execution.py::_probability_point_metadata`). Revisit when the job format changes. |
| Aer statevector thread cap | `max(os.cpu_count(), OMP_NUM_THREADS)` | `src/nwqlib/backends/qiskit_aer.py::_aer_state_threads` | It is a positive cap passed to Aer as `max_parallel_threads`, resolved once per open Run, recorded in the preparation metadata and reapplied on restoration. The trajectory memory check uses the same value for the transient per-worker probability and index arrays of a general marginal save. Aer takes the minimum of this cap and its automatic OpenMP maximum, so the cap can reduce parallelism. Revisit when a workload needs more state-update threads or when Aer changes its thread configuration. |

### NWQ-Sim runner guards

#### Output size allowance

The NWQ-Sim runner sets aside 32 bytes per serialized numeric value when it checks the size of its JSON output, which holds counts and Pauli values. This conservatively covers the bundled nlohmann serializer's binary64 and uint64 spellings, in addition to separately counted key and punctuation bytes. The serialized bytes are checked again before writing. Revisit when the numeric representation or serializer changes.

Probability marginals and amplitudes are binary files checked by their exact bytes. Preparation applies the same per-value allowance and the binary file sizes, without the JSON header, before any job is launched or queued (`backends/nwqsim.py::_output_bytes`), so a readout that the runner would certainly refuse is refused there. This does not claim a bound on JSON object overhead or process RSS.

#### Representability guards

NWQ-Sim's 58-qubit SV and 29-qubit DM guards keep signed 64-bit state indices and the byte counts in NWQ-Sim's C++ integer types representable. The 63-classical-bit guard keeps the runner's projected count key in its unsigned 64-bit container.

CPU MPI shot counts are additionally limited to `2**31 - 1`, the public collective's C `int` count. Global U/CX gates also require the local state dimension `2**q / R` to fit that count because their CPU kernels send the full local partition. Local-only gates, global measured bits and global phase do not require this state transfer. Both distributed kernels require power-of-two rank counts. The CPU `SV_MPI` constructor requires two local qubits and the NVIDIA `SV_CUDA_MPI` constructor requires five.

The CUDA/MPI kernel uses signed 64-bit shot counts and computes the offset numerator `rank * 2**q` in that type. The runner checks this product for the highest participating rank before creating the state. These representability guards do not promise an allocatable state. Revisit for changed C++ types or a different interface of the MPI collectives or kernels.

#### Known array formulas

The byte formulas of NWQ-Sim's known arrays follow the inspected constructor and sampler allocations:

- CPU/SV has three double arrays plus one extra double.
- CPU/DM has two density arrays plus a diagonal cumulative array.
- MPI/SV has four local double arrays and three full-shot arrays.
- NVGPU_MPI/SV holds two local host arrays and four local symmetric device arrays, each with $2^q/R$ doubles. Its host and device each hold one 8-byte outcome and one binary64 draw per shot.
- GPU SV/DM has two host plus four device state arrays (two have an extra double), with four full-shot arrays.

The [NWQ-Sim guide](nwqsim.md) records their per-process formulas and 20-qubit scalar projections. These formulas exclude parsed input/circuits, fused gates, communication buffers and additional NWQ-Sim workspace. They are not whole-process RSS bounds. Revisit these formulas when NWQ-Sim's allocation layout changes.

#### Purity check

The runner disables `PURITY_CHECK` before including the CPU kernel. That macro adds a full norm scan after each fused gate and only prints a discrepancy. It is not part of state evolution or required readout. No per-gate reference/diagnostic pass is added by NWQLib execution. Revisit when an explicitly requested diagnostic supplies its own compute budget and a use for its result.

### IBM primitive preparation

`IBMRuntimeBackend` uses resilience level 0 unless the caller explicitly sets another level, so the wrapper does not enable mitigation work by default. The client-side SDK applies the mitigation, twirling and dynamical decoupling options on the computer that runs NWQLib. The metadata of an Estimator job reports the options that the Estimator applied, and each estimate saves that metadata in `provider_metadata_json`. Settings left to the service, such as the device's default `execution.rep_delay`, and provider usage remain unknown. Revisit the option mapping when the supported Runtime API changes.

The layout-mapped observable uses `SparseObservable.simplify(0.)`, where zero is an exact-zero policy, not a numerical tolerance. Qiskit 2.6.0's ordinary `ObservablesArray` coercion simplifies at 1e-8 and can remove nonzero terms. qiskit-mitigation applies that coercion again when the client-side Estimator builds the job, and the estimate omits the terms that it removes there ([Client-side primitives](dependency_issues.md#client-side-primitives)). The already validated sparse representation enters its public prevalidated-array constructor.

Before mapping, the run checks `16K(q+Q)+128K` known data bytes for K terms, q logical and Q physical qubits. This covers sparse Pauli/symplectic representations, exact simplification and mapping. It is not the RSS of Qiskit or the allocation of a statevector or dense operator. Revisit when that representation changes.

Preparation writes each of `dynamical_decoupling.enable`, `twirling.enable_gates` and `twirling.enable_measure` that a request leaves unset as an explicit `false` into the options it saves and with which every job of the preparation is built. A counts preparation records a qualified native two-qubit depth when all of these conditions hold:

- all three options are `false`,
- every operation of the compiled circuit has a known meaning on the device target,
- the circuit's inspection fits within its byte limit (`nwqlib.backends.inspection.inspect_native_depth`),
- for a template bound to rows of parameter values, the device accepts every value of each parameterized gate.

That depth describes the compiled circuit that NWQLib submits, and a requested `max_2q_depth` of FixedGCIM, ADAPT or QFD reads it before each submission. An Estimator preparation never has a qualified depth.

### Resource forecast and explicit inspection bounds

`backends.telemetry` defaults to 100000 comparison pairs of forecast and measured timing. This is a dedicated output cap, and it does not change the scientific model domains.

#### Circuit inspection

Explicit circuit inspection limits its known option, inventory and copy metadata to `max_bytes`, by default the physical memory ([Shared byte default](#shared-byte-default)), with an option nesting limit of 64. Its byte bounds are 64 bytes per operation plus 16 per quantum/classical wire for inventory, or 96 bytes per operation plus the same wire term for an auxiliary compiler copy. When that copy builds a directly set Aer preparation from its prepared vector, the vector's 16 bytes per amplitude, known from its number of wires, join the copy's count, which is checked before the copy is made and before a reopened Run reads the saved vector. The per-operation and per-wire bounds are untuned allowances for the instruction collections.

`src/nwqlib/backends/inspection.py::_options_snapshot` counts each transpile option as follows:

- `6*len+2` bytes for a string of `len` code points,
- `max(8, bit_length+2)` for an integer,
- 32 for None, a Boolean or a float,
- `32+16*len` for a list, tuple or dictionary.

The total bounds the length of the options written as UTF-8 JSON (`ensure_ascii=False`, the form of the run log and of record content hashes), whose longest form of one code point is the six-byte `\u00XX` escape of a control character. ASCII-escaped JSON can take 12 bytes for a code point outside the Basic Multilingual Plane and is not bounded by this count.

The copy of the basis counts 16 bytes per entry plus six per name code point, and the returned inventory 64 bytes plus six per code point for each distinct operation name and 256 bytes for its fixed fields. The option, basis and inventory counts measure the content of those values, not Python object memory. None of these counts bounds the payloads of installed packages or the compiler's RSS. No cap grows automatically. Revisit for a concrete larger inspected circuit or changed representation.

Effective Qiskit optimization level and seed resolve through the installed compiler's configuration rules and are recorded with its version.

#### Native two-qubit depth

The native two-qubit depth of a prepared circuit (`src/nwqlib/backends/inspection.py::inspect_native_depth`) uses the same default, the physical memory, with the same 64 bytes per operation plus 16 per quantum or classical wire. `src/nwqlib/backends/ibm_runtime.py::IBMRuntimeBackend.prepare` computes it with this default for every ISA circuit of a counts preparation whose options allow a qualified depth ([IBM primitive preparation](#ibm-primitive-preparation)), and it has no control to raise the default. It does not scan the other ISA circuits, whose records hold an unqualified depth with the reason. Reusing the inspection default keeps one bound for every inspection of a prepared circuit.

The computation reads the instruction list at most three times, once to check every operation and once for each of the two depths, and it keeps one depth value per qubit and classical bit.

A circuit beyond this bound is not scanned. Its preparation record then holds an unqualified native depth (`NativeDepth.qualified` false) with that reason. Preparation and execution without a depth limit therefore continue, and a requested native two-qubit depth limit refuses the circuit before submission. Revisit when a circuit that a requested depth limit should admit needs more inspection data than the physical memory, which also needs a backend option to raise the bound.

### Explicit logical compilation and physical projection

#### Buffer limits of `compile_logical`

Explicit `compile_logical` limits to `max_bytes`, by default the physical memory, the buffers that the calling process holds at once:

- the request and the exported QASM2 input that it writes for the child,
- the captured stdout and stderr with their decoded text,
- the result that it reads back.

It sets no default limit on the top-level source instructions (`max_operations`) or on the wall time of the child process (`timeout_seconds`). A given `max_operations` is checked before export, and a given `timeout_seconds` stops a hung dependency. The intake of the Qiskit circuit checks the bytes of nested data, and the exported QASM2 input is checked against the same `max_bytes`.

Before each captured chunk is kept, the n captured bytes of both pipes are counted together with k·n bytes for their decoded text, where k is:

- 1 while no captured byte is 0x80 or larger,
- 2 while none is 0xF0 or larger,
- 4 otherwise.

CPython stores every character of a string in 1, 2 or 4 bytes by its widest character, and UTF-8 decoding with replacement gives at most one character per byte, so k·n bounds the text before it is decoded. The count is exact for ASCII output and about three times the text of an output made only of CJK characters.

The diagnostics are decoded once and completely, and the raw bytes are released before four copies of `result.json` are checked against what the request, the input and the decoded text leave. The child counts the QASM text of a full compilation four times against `max_bytes` before it writes its result.

At most three copies coexist in the calling process: the decoded text, which the result and the record share, and the record's JSON and its UTF-8 bytes in the final size check. Two coexist while `json.load` reads the result file. The fourth count covers the newlines that JSON escapes in those copies. A count-only result is a short table of gate counts, which the child does not check.

These limits do not bound the compiler's internal RSS or synthesis work. Where the platform does not report its memory, `max_bytes=None` sets no byte limit, and only `timeout_seconds` stops a child that keeps printing. A refusal names `max_bytes` or the physical memory. No retries or cap increases are automatic. `LogicalCompilation.save` and `load` set no default limit on the file they write or read.

#### Model and projection of `estimate_physical`

Explicit `estimate_physical` limits the buffers that the calling process holds for its child, counted as for `compile_logical`, to the physical memory, with no parameter to change it. It sets a deadline only when `timeout_seconds` is given.

Its fixed QDK 1.32.3 model uses these settings, without graph, post-processing or cache:

- GateBased error 1e-4, gate and two-qubit gate time 100 ns and measurement time 500 ns,
- SurfaceCode distances 3, 5 and 7,
- the published Litinski19 table ([Litinski (2019)](https://arxiv.org/abs/1905.06903v3)),
- PSSPC with 20 T states per rotation and `ccx_magic_states=False`,
- LatticeSurgery slowdown 1.0,
- UnionBound `max_error=0.01`.

These are disclosed finite model assumptions, not calibrated optima. The SurfaceCode formulas are QDK's, and [Estimate fault-tolerant resources](fault-tolerant-resources.md#models-and-sources) states which parts of them the papers QDK cites support. Counts-model rotation/CCZ/CCiX zeros require the accepted Clifford+T source. The times and error budget are explicit caller controls. Expanding the model set requires a new decision. The QDK time unit is ns, and public entries multiply by 1e-9 to report seconds.

`estimate_physical` also projects a `WorkloadEstimate` in the `clifford_t` basis whose counts describe one circuit execution, because QDK's `LogicalCounts` describe one execution while an estimate totals its workload. The test is that `settings`, `shots` plus `exact_evaluations`, and `adaptive_rounds` are exact and equal (0, 0, 0) or (1, 1, 0) (`backends/qre.py::_estimated_counts`). Any other values of these counts, and an unknown T count, width or measurement count, are refused. The rotations of such an estimate reach QDK as T gates and its rotation count is zero, because PSSPC uses its fixed 20 T states per rotation whatever the requested precision.

#### Typical rotation synthesis

`resources/records.py::TYPICAL_ROTATION_SYNTHESIS`, selected with a precision eps in the `clifford_t` basis, gives each arbitrary phase on one qubit of a block's gate list `ceil(3*log2(1/eps))` T gates (`resources/fold.py::typical_rotation_t`, exact rational arithmetic). This is the leading term of the typical T count `3*log2(1/eps) + O(log log(1/eps))` of an ancilla-free single-qubit Z rotation ([Ross and Selinger (2016)](https://arxiv.org/abs/1403.2975v3)), so the count is an estimate, not an upper bound. The same coefficient is the QHD `T_PER_PRECISION_BIT` in [QHD rotation law](#qhd-rotation-law). A phase on more qubits, or a controlled H, Toffoli or CCZ, has no such rule and leaves the T count unknown. Revisit for a qualified synthesis law or for rotation laws for blocks without a gate list.

## Expectation

### Expectation classical work and physical output

`ExpectationMethod.max_products`, when set, bounds known matvec products plus `2*D` reduction products and the shared `preparation_requirements` count before preparation. The known bytes counted before preparation are those of the preparation, the shared matvec upper bound and `32*D` of reduction and input workspace. The cost of opaque Qiskit preparations remains unknown. These are logical counts, not RSS or a preemptive timeout.

#### Quadratic-form recovery

Quadratic-form recovery multiplies by the `PhysicalScale` mantissa and binary exponent in exact rationals, so no floating norm square is formed. With `k = e + bit_length(numerator) - bit_length(denominator)` for the scaled value, `k > 1025` always overflows binary64 and `k < -1076` always rounds a nonzero value to zero. The output is then unavailable without forming 2**e.

The sampling allocation replaces C by `||psi||²*C` in the integer-safe Hoeffding calculation and keeps its absolute, sampling-only scope. It refuses a scale whose 2e exceeds the bit length of the storable-integer bound, because the needed shots could not be saved in the Plan, and allocates one shot when 2e is below its negative. No physical total-error or relative-error guarantee is introduced. Revisit for a concrete larger input or action workload.

#### Shots per qubit-wise commuting group

`ExpectationMethod.sampling_shots` evaluates the shots per qubit-wise commuting group `2*(C/epsilon)**2*log(2*L/delta)`, where L counts the nonzero nonidentity labels, from exact rationals in `Decimal` arithmetic with 80 significant digits.

Division and multiplication round upward, and the correctly rounded logarithm is moved up by one unit in the last place, so the computed value exceeds the exact one at any precision. The precision sets only the size of that excess. At 80 digits the relative excess is below 1e-78, so the returned ceiling exceeds the exact ceiling by at most `1 + n*1e-78` shots. For a count below 10**78 that is at most one shot, and only when the exact value lies within a relative 1e-78 below an integer. A larger count can exceed it by many shots.

For example, for epsilon = 1e-60 with C = L = 1 and confidence 0.9, the 121-digit count exceeds the exact ceiling, computed at 300 and 400 digits, by 618366286301253102274956874800761038949171 shots, a relative excess of 1.03e-79.

The exact value is never an integer, because the logarithm of a positive rational other than one is transcendental. Planning accepts counts below `10**4300`, which a saved Plan holds, and one measurement of a setting requests at most `2**63 - 1` shots ([Readout count representation](#readout-count-representation)). Revisit when a count of `10**78` or more must be planned to within one shot.

#### Scaled observable action

`src/nwqlib/operators/inputs.py::_scaled_observable_requirements` checks one storage-preserving scaled vector action with `B_scaled = B_action + 32*N + 3*P + 48*K` bytes and `W_scaled = W_action + 2*N + 18*K` work. N is the state dimension, P the original operator payload bytes, and K the stored dense-entry, sparse-nnz or Pauli-term count. `B_action` and `W_action` come from `_matvec_requirements`, including the possible input conversion.

For L single-word Pauli terms, `g = min(L, N)` and `t = min(N, _PAULI_TILE)`, its action allowances are `49*N + 254*L + 1282 + max(9*L, 96*t)` bytes and `(L+g) + 3*L + N*(L+g+1) + N + L*N` work.

The additional 3P+48K bytes cover invocation-local scaled storage, component scans and the immutable copy of the Pauli terms. The 18K work covers up to four maximum/reduction visits, two ldexp visits, eight mask visits, one initial copy and three immutable Pauli-array copies per entry. The 32N bytes and 2N work cover vector framing and reduction. Pauli coefficient scaling occurs once per operator, so its 3P+48L storage and 18L work are independent of the number of state columns.

Classical expectation adds state-preparation allowances. The power-of-two exponent is derived from the largest original real/imaginary component and saved with the scalar frame, and recovery combines exponents before binary64 conversion. These counts cover buffers, the Python containers that group Pauli terms and traversal, excluding other Python object overhead and Qiskit RSS. Revisit when the action, storage-scaling or reduction routines change.

## Lanczos

### Chebyshev Lanczos defaults

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| `krylov_dimension` | `min(8, original_dimension)` when omitted | `src/nwqlib/algorithms/lanczos/method.py` | It gives a bounded projected subspace. Neither the dimension nor the initialization proves ground-state overlap. |
| Per-setting stage minimum | 2 | `src/nwqlib/algorithms/lanczos/numerical.py` | At least two requested observations per pilot or main setting give an empirical variance when they are returned. It does not guarantee how many observations the backend returns. |
| Sensitivity pilot fraction | Explicit caller value in (0,1) | `src/nwqlib/algorithms/lanczos/workflow.py` | One pilot and one main stage share the declared total shots, adjusted to the stage minima. There is no default pilot fraction. |
| Sensitivity main floor | min(returned pilot shots, uniform main allocation) | `src/nwqlib/algorithms/lanczos/numerical.py` | Nonbinding allocations are kept. Binding floors are set aside first, and the remaining surplus of the donor settings is distributed, with ties broken by stable index. This heuristic keeps a setting from being starved of shots and is not a confidence bound. |
| `overlap_cutoff` / `cutoff_policy` / `noise_multiplier` / `overlap_fail_prob` | None for `overlap_cutoff`, empirical for `cutoff_policy`, 1 for `noise_multiplier` and .05 for `overlap_fail_prob` | `src/nwqlib/algorithms/lanczos/method.py`, `src/nwqlib/algorithms/lanczos/numerical.py` | Exact moments use the 1e-12 numerical floor. Sampled default regularization uses an empirical Gram RMS with adjustable multiplier 1, without a coverage or energy-error claim. Revisit the exploratory threshold and confidence level for the intended workload. Details in the note below the table. |
| Gram input allowance | m*1e-12 for deterministic input, zero for sampled input | `src/nwqlib/algorithms/lanczos/numerical.py` | Entry resolution delta gives Gram spectral resolution at most m*delta. This is an acceptance rule for inputs, not a certification of the backend's error. |
| Automatic pilot separation | kept minimum and kept/discarded gap above 2*rho_S | `src/nwqlib/algorithms/lanczos/numerical.py` | Two moving endpoints can each move by one empirical RMS. A fixed cutoff uses a one-RMS boundary margin. |
| Explicit recurrence normalization admission | 1e-12 | `src/nwqlib/algorithms/lanczos/numerical.py` | It is the window for a supplied normalized vector, separate from eigenvalue accuracy. The input that supplies its state as a Qiskit circuit is responsible for its normalization. |
| Projected analysis bytes | `512*m*m+128*m` bytes | `src/nwqlib/algorithms/lanczos/numerical.py::admit_projected_analysis`, called by `src/nwqlib/algorithms/lanczos/method.py::Lanczos.plan` and `src/nwqlib/algorithms/lanczos/numerical.py::reconstruct` | It covers known index, pencil, eigenvector and output storage. The bound depends only on m, so planning checks it against `max_bytes` before any circuit runs. `reconstruct` checks it again against the limit of the Method that runs the analysis, which may differ from the planning Method. Under `SensitivitySampling`, the pilot's solve and its analytic derivative run after the pilot stage and fit the same bound. This is a logical size formula, not a measured process memory. |
| Pauli source-row table and readout constructor | `65536 + M*(16*W+56)` bytes for M source rows and W uint64 words per mask | `src/nwqlib/algorithms/lanczos/readout.py::LanczosReadout` | It is checked before the constructor allocates the arrays of its table of the M source rows. The fixed 65,536-byte allowance covers headers and bookkeeping on a 64-bit CPython/NumPy stack whose versions were not recorded, including empty and small tables. It is not a bound on process RSS. Revisit when the interpreter, NumPy or the allocation schedule of that table changes. Details in the note below the table. |
| SELECT/K copies with mask ingestion | `J*(80*W+88+S(q)) + (q+8)//8 + 1024 + 65536` bytes for J selected rows, W words per mask and `S(q) = src/nwqlib/operators/inputs.py::_pauli_identity_bytes(q)` | `src/nwqlib/algorithms/lanczos/method.py::centered_operator_bytes`, `_centered_operator` | The 256-byte per-array allowance exceeds the 112-byte rank-one and 128-byte rank-two ndarray headers on a 64-bit CPython/NumPy stack whose versions were not recorded. It is an engineering allowance, not a NumPy guarantee, and does not bound process RSS. Revisit for other array ranks, allocators or interpreter and dependency versions. Details in the note below the table. |

**`overlap_cutoff`, `cutoff_policy`, `noise_multiplier` and `overlap_fail_prob`.** The conditional Hoeffding Gram bound ([Hoeffding (1963)](https://doi.org/10.1080/01621459.1963.10500830)) is reported separately. The explicit confidence policy uses twice that bound, so by Weyl's inequality the kept eigenvalues of the population Gram matrix, whose entries are the exact expectation values, exceed the bound. The [Lanczos guide](algorithms/lanczos.md) states the shot requirements and assumptions.

**Pauli source-row table and readout constructor.** The byte-limit error message calls this table of the M source rows the "Lanczos Pauli census". The data formula covers simultaneous support, coefficient, index and sign arrays and the constructor's own row copy. The input Pauli table is excluded.

**SELECT/K copies with mask ingestion.** One check before the copies are allocated covers:

- the four caller-owned arrays, `J*(16*W+24)` data bytes plus 256 bytes each, live throughout ingestion,
- the ingestion bound `J*(4*(16*W+16)+S(q)) + (q+8)//8`,
- 65,536 bytes of other fixed bookkeeping.

The ingester then receives the remaining limit. The supplied table and readout are excluded.

#### Readout settings and table size

Sampled execution uses one coherent physical SELECT setting per odd degree and one reflection setting per unknown even degree. Its cached label-controlled product-basis transform is counted as `SELECT_basis` once per odd setting and per corresponding shot when X/Y rotations are present.

Exact probabilities read every requested degree as a point of one walk trajectory. An even degree is read through `PREP^dagger`, the saved index marginal and `PREP`, and an odd degree through the basis change `B`, the saved index and system marginal and `B^dagger`. A tail with `d` backend instructions and an inverse with the same count add `2d` instructions to `G`, the instruction count in the preparation record, or `d_forward+d_inverse` when the built inverse has a different count. The final observation needs no inverse when nothing follows it, so each odd point executes the transform once and each odd point before the last point executes its adjoint once. Diagonal I/Z-only SELECT requires no basis transform.

The uncompressed input has `O(n L)` two-by-two table entries for `L` Pauli labels and `n` system qubits. This bounds table size, not construction or transpilation time. Address-bit dependency analysis can require `O(n L log L)` bookkeeping, and compilation for the backend has additional unmeasured cost. This readout is an explicit choice of implementation and cost, not a fitted numerical constant or a claim of minimum compiled gate cost. Revisit for an independently justified readout implementation and its shot, gate and noise costs.

## LCHS

### LCHS defaults and error allocation

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| LCHS construction tolerance | .01 | `src/nwqlib/algorithms/lchs/method.py` | Untuned starting budget for the kernel-integral approximation and quadrature. Input norm, PSD recovery and other error sources determine its effect in physical units. |
| LCHS kernel exponent and component split | beta=.75, half the construction tolerance per component | `src/nwqlib/algorithms/lchs/providers.py` | Beta lies in the practical range of [An et al. (2026)](https://arxiv.org/abs/2312.03916v2), Sec. 2.2. Equal budgets separately constrain the cutoff tail and k quadrature. Neither allocation controls every physical-output error component. |
| Composite-Gauss `truncation_multiplier` | 1.0 | `src/nwqlib/algorithms/lchs/providers.py` | Multiplies the cutoff obtained from the finite tail budget of [An et al. (2026)](https://arxiv.org/abs/2312.03916v2), Eq. (186). Values of at least one preserve the allocated tail bound. The default uses the unexpanded certified cutoff. |
| Constant-source time quadrature | 8 nodes | `src/nwqlib/algorithms/lchs/method.py` | Untuned finite Gauss-Legendre rule for the Duhamel integral. It sets work and approximation order, without a default Duhamel error certificate. |
| Low–Somma shift parameter | c=1 | `src/nwqlib/algorithms/lchs/providers.py` | A working point also used in [Low and Somma (2025)](https://arxiv.org/abs/2508.19238v2), Figure 1. The published formula accepts other positive c, whose error and cost must be assessed for the intended workload. Planning rejects a c whose coefficient 1-norm makes binary64 rounding exceed `LCHS_ROUNDING_EPSILON_FRACTION` of the tolerance. |
| `lchs/method.py` | `approx_tol=.01` | `src/nwqlib/algorithms/lchs/method.py` | The default pair splits this tolerance equally between tail and k quadrature. QSP synthesis and each automatic Trotter branch separately receive 0.1 times the tolerance. These are component allocations, not a total physical-output budget. The constant-source quadrature is in the row Constant-source time quadrature. `resolve_lchs_coefficient_plan` in `src/nwqlib/algorithms/lchs/providers.py` uses the same default. Revisit for the requested component accuracy and available branch budget. |
| `LCHS_QSP_EPSILON_FRACTION` (`lchs/native.py`) | 0.1 | `src/nwqlib/algorithms/lchs/native.py` | Jacobi–Anger allocation as a fraction of the LCHS epsilon. The bounds of the circuit stages apply the physical coefficient-state prefactor of the path once to the compensated bound of the compiled QSP. |
| `LCHS_TROTTER_EPSILON_FRACTION` (`lchs/native.py`) | 0.1 | `src/nwqlib/algorithms/lchs/native.py` | Per-node budget of [Childs et al. (2021)](https://doi.org/10.1103/PhysRevX.11.011020), before physical application weighting. Intentional Pauli-pruning cost is deducted first. Budgeted selection uses the Pauli-triangle structural coefficient once. Fixed-step paths do not evaluate a coefficient by default. |
| `LCHS_ROUNDING_EPSILON_FRACTION` | .1 of `approx_tol`, compared with `u*alpha` | `src/nwqlib/algorithms/lchs/providers.py::_admit_coefficient_rounding` | The fraction equals the allowance of each circuit construction stage, `LCHS_QSP_EPSILON_FRACTION` and `LCHS_TROTTER_EPSILON_FRACTION`. Revisit with a derived bound for the complete floating-point term. Details in the note below the table. |
| `LCHS_ELLIPSE_STRIP_MARGIN` | .1 | `src/nwqlib/algorithms/lchs/providers.py` | Keeps the Bernstein ellipse in the analytic strip at distance .1 from kernel singularities. It bounds the kernel by 1/(C_beta*d), not a fit to sampled errors. Revisit only with a justified analytic bound and disclosed cost in nodes and in address slots, the basis states of the SELECT address register. |
| `DEFAULT_PSD_TOLERANCE` / `psd_tol` default | 1e-12, with decision window `psd_tol * max(abs(lambda_min), abs(lambda_max))`, that is `psd_tol * norm(L, 2)` | defined in `src/nwqlib/algorithms/lchs/solution_error_budget.py`. Used by `src/nwqlib/algorithms/lchs/time_independent_terms.py`, `src/nwqlib/algorithms/lchs/quantum.py`, and LCHS option records | A backward-stable Hermitian eigensolver returns eigenvalues within `p(n)*u*norm(L, 2)` of the exact ones ([Anderson et al. (1999)](https://doi.org/10.1137/1.9780898719604), Sec. 4.7), so the window is relative to that norm, and 1e-12 covers `p(n)` up to about 9000. Revisit when supported evolution horizons reach `norm(L, 2)*T` of order `1/psd_tol` or a user requires formal PSD proof. Details in the note below the table. |
| MPS `threshold` defaults / `num_layers` | 1e-14 (`threshold`) and 2 (`num_layers`) | `src/nwqlib/algorithms/lchs/method.py` | Default TT-SVD threshold and layered-circuit controls. The fidelity of the built circuit requires a separate comparison. |
| `ANALYTIC_PREP_MARGIN` | 0.25 | `src/nwqlib/algorithms/lchs/parameters.py` | Margin `eta` of the QSP target polynomial of `lcu_prep="analytic"`. It is an untuned fixed value, not an optimum over margins. Revisit when the phase synthesis or the amplification of this preparation changes. Details in the note below the table. |
| `COHERENT_TAIL_SHARE` | 0.5 | `src/nwqlib/algorithms/lchs/parameters.py` | Share of the algorithmic evolution allowance `A` of a `qsp_block_encoding` route that the truncation tail receives. One half is a valid simple choice, not an optimum, because the degree depends on the tail only logarithmically. Revisit when the degree selection or the phase synthesis of these routes changes, or when a measured workload favors another split. Details in the note below the table. |
| `lchs/time_independent_terms.py::_PAULI_COEFFICIENT_ATOL` | 1e-12 | `src/nwqlib/algorithms/lchs/time_independent_terms.py` | Accepts negligible imaginary parts in identity and angle processing. It removes no coefficient, because the node cutoff is relative (`PAULI_COEFFICIENT_RTOL`). Units are those of the combined coefficient. Revisit against the operator scale and transformation in use. |
| `lchs/time_independent_terms.py::_coefficient_preparation_work` | `W_align = (q+4)*s + (q+2)*u`, `W_nodes = K*(2*m_L + 18*u + 9)` logical visits | `src/nwqlib/algorithms/lchs/time_independent_terms.py` | Here s = m_L + m_H, and u is the size of the union of labels, the identity included. Each of K nodes costs `2*m_L + 8*u + 4` combination visits, with its operand-scale scan, and `10*u + 5` for its streamed upper dropped mass (`src/nwqlib/subroutines/trotterization/error_budget.py::upper_dropped_mass`). The SELECT plan counts `(q+2)*u + 10*u + 5` for each distinct node. These units are proxies for the check before running. Revisit with another combination or dropped-mass stream. |
| `lchs/time_independent_terms.py` | `64*eps*comparison_scale` | `src/nwqlib/algorithms/lchs/time_independent_terms.py` | Untuned relative comparison window between an existing structural coefficient and an explicitly computed dense coefficient. It introduces no default reference calculation. Revisit for a changed coefficient derivation or precision. |

**`LCHS_ROUNDING_EPSILON_FRACTION`.** Planning rejects a coefficient table whose 1-norm alpha makes the binary64 rounding scale `u*alpha` (u = 2**-53) of the finite sum exceed this fraction of the construction tolerance. The check is a scale test of the sum's evaluation. It does not bound the binary64 construction of the nodes, weights and coefficients, which `native_floating_point` covers.

Each term of the sum is rounded at least once, and the exact solution of the shifted problem has norm at most the input norm. A large alpha therefore means cancellation with rounding of order `u*alpha` times the input norm, plus up to `(N-1)*u*alpha` from recursive summation of N terms ([Higham (2002)](https://doi.org/10.1137/1.9780898718027), Eq. (4.4)).

The kernel and quadrature bounds describe the ideal rule, with exact nodes, weights and coefficients in exact arithmetic. Because the LCHS error model reports floating-point error as unknown, these bounds are reported only when this rounding is small against them.

The fraction matters for `low_somma_f2`, whose alpha is about `exp(c)*erfc(1/(2*gamma))` ([Low and Somma (2025)](https://arxiv.org/abs/2508.19238v2), Theorem 2). At c = 50 this is about 1.2e16, so `u*alpha` is about 1.3.

**`DEFAULT_PSD_TOLERANCE` / `psd_tol` default.** It is one scale-aware numerical PSD policy for public decomposition, the choice between classical and quantum evaluation and formula planning. Values inside the window are accepted unshifted. Values below it raise or shift.

The window has no absolute term, so the decision does not depend on the time unit. Replacing A by `r*A` and T by `T/r`, for r > 0, scales the window and the shift by r.

An accepted unshifted violation lets `norm(expm(-A*T), 2)` reach at most `exp(psd_tol*norm(L, 2)*T)` ([An et al. (2026)](https://arxiv.org/abs/2312.03916v2), Lemma 21, Eq. (162)). The comparison takes constant time once the existing spectral estimate is available.

**`ANALYTIC_PREP_MARGIN`.** With `p` the Chebyshev polynomial formed from the sampled coefficients, `Delta` the sum of its tail and alias bounds and `mu = (1 + Delta)/(1 - eta)`, the target `q = p/mu` obeys `abs(q) <= 1 - eta` in exact arithmetic ([Analytic Low–Somma preparation](algorithms/lchs_derivations.md#analytic-preparation)). `solve_wx_qsp_phases` needs a target whose norming bound is strictly below one.

For `Delta < 1`, `mu` also enters the lower bound `p_q >= (1 - Delta)**2/(M mu**2)` on the target probability over the `M = 2J + 1` nodes (`src/nwqlib/subroutines/block_encoding/analytic_prep.py::plan_analytic_kernel_preparation`). Planning takes the limit on amplification rounds from that bound (`src/nwqlib/algorithms/lchs/coherent_selection.py::_analytic_plan`).

**`COHERENT_TAIL_SHARE`.** The truncation tail is the Jacobi–Anger tail for the real-time routes and the modified-Bessel tail for the imaginary-time filter. Phase synthesis receives the rest. `A` is `LCHS_QSP_EPSILON_FRACTION` times `approx_tol`. Route selection chooses each truncation degree from the tail allowance `tail_share * A` (`src/nwqlib/algorithms/lchs/coherent_selection.py`).

Any share in (0, 1) keeps `tail + zeta*epsilon_synth` within `A`, with `zeta` the recovery factor of the route. The Laurent and one-sided targets take the phase allowance `epsilon_synth = (A - tail)/zeta`. The shared routes, with common scale `s`, ask each parity for the residual `(A - tail)/(2 s)` raw and `(Phi_{1/2}^{-1}(A) - tail)/(2 s)` amplified ([shared-route phase target](algorithms/lchs.md#shared-route-phase-target)).

### LCHS work and byte limits

LCHS dense Pauli decomposition is counted with the block-transform and output-conversion formula of `_admit_pauli_decomposition`. For d = 2^q, it counts `(34*q+28)*d**2+2*H(q)` work and `(104+2*q)*d**2+T(q)` logical payload bytes for the string table. With h = floor(q/2), T sums `j*4**j` and H sums `(j+1)*4**j` over half widths h and q-h, counting an equal half once.

At q = 10, decomposition has 385,888,256 work units (NWQLib's count of planned classical operations) and 130,028,544 bytes. At q = 11, its work of 1,686,179,840 units exceeds an explicit SELECT cap of a billion units. That cap limits the decomposition stage to at most ten qubits, before later coefficient, angle-table and construction work.

With 200 nodes, no identity term and p entries in each L/H support, decomposition at q = 10 plus the conservative relaxed SELECT selection permits p=1231 with either 256 or 4096 address slots. Other stages and bytes remain independent.

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| `lchs/method.py` and `lchs/route_options.py` construction limits | dense SELECT slots `DenseExact.max_select_slots` 4096, work limits `LCHS.max_select_work`, `max_svd_work`, `max_spectral_work`, `max_quadrature_work` and `max_readout_work` `None` (optional caps), product-formula steps `Trotter.max_steps` and `TrotterErrorBudgeted.max_steps` `None` (optional caps) | `src/nwqlib/algorithms/lchs/method.py`, `src/nwqlib/algorithms/lchs/route_options.py` | Dense slots 4096 give a twofold margin over the documented 2048-slot constant-source case, while work and bytes still apply. Revisit when a larger intended construction has justified size formulas. Details in the note below the table. |
| `SHARED_TARGET_CAPS`, `GENERAL_MARGINS` (`coherent_selection.py`) | caps 0.999, 0.99, 0.9375 and 0.5 of the shared real targets (`SHARED_TARGET_CAPS`), and margins 1e-3, 1e-2 and 1/16 of the Laurent, one-sided and filter polynomials (`GENERAL_MARGINS`) | `src/nwqlib/algorithms/lchs/coherent_selection.py` | The finite levels that `QSPBlockEncoding(route="auto")` compares by CX count before any phase is synthesized. A lower cap or a larger margin enlarges the recovery factor. A cap closer to one enlarges the ideal discretization bounds of the phase synthesis. The set is an engineering choice, not an optimum over caps or margins. Revisit when the phase synthesis or the emitters change. |
| `SampledPairs.qsp_bank` defaults of LCHS (`sampled_qsp.py::bank_options`) | `buckets` 1 (at most 64), `margin` 1/16, stochastic `cutoff` half the Jacobi–Anger degree, rounded down | `src/nwqlib/algorithms/lchs/sampled_qsp.py`, `src/nwqlib/algorithms/lchs/sampled_qsp_bank.py` | The defaults are untuned. One bank time covers every row with one polynomial per kept term. The margin is the largest of the general margins. Half the degree is an untuned split between the kept terms and the drawn tail, not an optimum. More than 64 buckets would place bank times below the binary64 range of b_max. Revisit when a measured workload needs more bank times or another split. |
| `sampled_qsp.py::BRANCH_ROUNDING`, `SMALLEST_SUBNORMAL` | `rho = 32u = 2**-48` (`BRANCH_ROUNDING`) and `eta = 2**-1074` (`SMALLEST_SUBNORMAL`), in `b_max rho + eta (3 b_max + 2 T_e + 1)` | `src/nwqlib/algorithms/lchs/sampled_qsp.py` | Round-to-nearest arithmetic and the 2-ulp hypothesis on libm arccos and atan2 give at most (6 pi + 8.02)u plus second-order terms, below 32u. The eta term covers weights, times and scales that round in the subnormal range. Revisit for a change in how the branch weights or angles are formed, or a libm whose arccos or atan2 error exceeds 2 ulp. Details in the note below the table. |
| `LCHSRefinement.max_structural_work` | `None` (optional cap) | `src/nwqlib/algorithms/lchs/refinement.py`, using `_fixed_trotter_certificate_records` in `time_independent_terms.py` with the requested cap | Explicit fixed-step structural bound work, independently of the optional dense-validation `max_dense_work`. The analytically specified conditional pulse at q = 10, with 1024 Pauli terms and 256 nodes, has selected-table work 397,714,176 and fixed-refinement work 315,897,856 after pair counts, or 583,809,024 at the initial relaxed upper count. Its structural bytes fit the existing limit. These are projections of the stage formulas without a full Plan or execution measurement. Revisit when larger saved-step refinement has justified count and byte formulas. |
| `lchs/refinement.py::LCHSRefinement` limits | dense work, structural work, node evaluations and steps `None` (optional caps), `max_bytes` `None` (the physical memory) | `src/nwqlib/algorithms/lchs/refinement.py` | Explicit refinement only, over the model already chosen. Counts bound this requested operation. No diagnostic loop runs automatically. Revisit with its workload and the evidence kept for it. |
| `lchs/verification.py::LCHSVerification` limits | dense work, node evaluations and product-formula (PF) operations `None` (optional caps), `max_bytes` `None` (the physical memory) | `src/nwqlib/algorithms/lchs/verification.py` | Whole-call reference caps. IVP additionally requires explicit tolerance and RHS-call limits. These limits do not certify reference accuracy. |
| LCHS readout work cap | `max_readout_work=None` | `src/nwqlib/algorithms/lchs/method.py`, `src/nwqlib/algorithms/lchs/quantum.py` | Inclusive limit on evaluated sampled QWC comparisons. An explicit `max_select_work` separately bounds SELECT construction. The cap is a count checked before running, not a runtime estimate. Revisit when the grouping formula changes. |
| `_ELLIPSE_CANDIDATE_WORK` | 32 scalar units | `src/nwqlib/algorithms/lchs/providers.py` | Conservatively accounts for one candidate's fixed arithmetic, log, exp and order calculation, including its single rounding correction. Revisit when the candidate computation changes. Details in the note below the table. |
| LCHS fixed byte and work envelopes | Per-item upper bounds, listed in the note below the table | `src/nwqlib/algorithms/lchs/providers.py`, `src/nwqlib/algorithms/lchs/time_independent_terms.py`, `src/nwqlib/algorithms/lchs/host_pf.py`, `src/nwqlib/algorithms/lchs/verification.py` | Untuned per-item upper bounds for Python tuples, dictionaries, records and per-node scalar evaluations that the array terms of the same formula do not describe. They let the check run before the work. Revisit for a change in the saved record contents or per-node evaluation, or a workload whose counted bytes or work approach the cap. Details in the note below the table. |
| `lchs/time_independent_terms.py::_build_product_formula_select_plan` | angle-table construction, `8E+48S` data bytes | `src/nwqlib/algorithms/lchs/time_independent_terms.py` | With B compressed repetition blocks, W template occurrences, S padded slots and `E = B*W*S`, the float64 table uses 8E data bytes during construction and while it is kept. Revisit for a change in the validation of the code that fills the table, buffer ownership, dtype, or affine-check allocation lifetimes. Details in the note below the table. |
| `lchs/select_synthesis.py::product_formula_select_size` | 256 bytes per instruction entry and per definition gate, 1024 bytes per controlled RZ, 16384 bytes per circuit | `src/nwqlib/algorithms/lchs/select_synthesis.py`, `src/nwqlib/algorithms/lchs/sampled_native.py` | 256 bytes is the per-instruction allowance of the dense syntheses for a standard Qiskit gate held in a circuit, whose measured resident cost is 115 to 177 bytes (`src/nwqlib/subroutines/_dense_synthesis.py`). 1024 bytes allows for the controlled-gate object and definition that each controlled RZ of a structured table keeps. Revisit for a change in the gates appended per occurrence or in Qiskit's instruction storage. Details in the note below the table. |
| `lchs/select_synthesis.py::branch_controlled_select_size` | kept `320 instructions + 16384` bytes for every branch plus working `1024 gates + 320 instructions + 65536` bytes for the largest, with its unrolled gates and emitted instructions (`_dense_synthesis.gatewise_control_size`) | `src/nwqlib/algorithms/lchs/select_synthesis.py`, `src/nwqlib/algorithms/lchs/native.py` | Reason in the note below the table. Revisit for a change in Qiskit's Pauli-evolution synthesis or multi-controlled gates. |
| `lchs/selected_grid.py` product-formula branch envelope | `max(1, 4q-1)*W*R` gates and 1024 bytes per gate | `src/nwqlib/algorithms/lchs/selected_grid.py` | Qiskit's decompose holds four copies of the gates at once (the synthesized definition, its DAG, the substituted DAG and the decomposed circuit), each allowed 256 bytes per gate. Revisit for a change in Qiskit's decompose or Pauli-evolution synthesis. Details in the note below the table. |
| `lchs/time_independent_terms.py::_spectral_host_requirements` and `_spectral_branch_requirements` | the dense exact LCHS route, `W_host` and branch work | `src/nwqlib/algorithms/lchs/time_independent_terms.py` | The formulas count the known NumPy arrays and are declared logical workspaces, not complete workspace caps. Revisit for a changed eigensolver, branch formation or classical accumulation, or a deployment that qualifies its LAPACK workspace. Details in the note below the table. |

**`lchs/method.py` and `lchs/route_options.py` construction limits.** They are separate limits on the chosen construction and the shared byte limit. Each candidate pair of `lchs_kernel="auto"` is checked against them on its own.

A product-formula SELECT stores one angle row per distinct repetition block, so its tables are checked against `max_bytes` and `max_select_work` whatever the step count. The coherent SELECT of `qsp_block_encoding` counts the construction work of every compact-child, supplied-encoding, node-recipe and table query that its generator queries build, at the controls and adjoint each is built with, because those builders check each query against `max_select_work` and `max_bytes` (`src/nwqlib/algorithms/lchs/parameters.py::_coherent_construction_work`). Sampled QSP planning checks the same queries of its widest branch against `max_bytes`, at the controls that the pair circuit builds them with (`src/nwqlib/algorithms/lchs/sampled_qsp.py::forecast_qsp`).

The slot limit applies to quantum `dense_exact`, where each branch is a controlled dense exponential. `src/nwqlib/algorithms/lchs/providers.py::_build_composite_gauss` refuses a rule whose node count, rounded up to a power of two, exceeds it, before building the rule. `src/nwqlib/algorithms/lchs/parameters.py::select_parameters` compares the exact address slots of every final layout.

The diffusion-only periodic example at q = 200, with 270 nodes and r23, has 117,048,003 work units and 594,223,488 bytes. Work caps are optional and do not choose extra selection trials or reference computations. The limits set aside no resources and guarantee no practical runtime or execution.

**`sampled_qsp.py::BRANCH_ROUNDING`, `SMALLEST_SUBNORMAL`.** The two values enter the rounding term of the inner bias of a sampled QSP Plan, for the branch weights, the scale and combine angles and the scale division of every branch of the support (B23 in the module docstring).

**`_ELLIPSE_CANDIDATE_WORK`.** With M candidates and a chosen rule of `total = 2mQ` nodes, the counted work is `32M + 32*total + Q**2`, checked once after the search. `LCHS.max_quadrature_work` therefore bounds the search work plus the construction of the chosen rule, not every scalar probe. The search tries at most `floor(Q1/2)` candidates after its first valid Q1. The counted work is not a CPU/RSS bound.

The composite-Gauss provider first completes its scalar panel search. It stops when the minimum node count of every later panel count exceeds the best rule found. It then checks against `max_quadrature_work` the work of the search, 32 units per node of the chosen rule and the quadratic work of constructing the tridiagonal Gauss rule, before allocating the node arrays. A rejection names the complete work counted for the chosen rule.

**LCHS fixed byte and work envelopes.** Value: the per-item upper bounds are these:

- 128 bytes (160 for the tanh-sinh rule, which keeps its kernel values) and 32 scalar work units per k-node in the `src/nwqlib/algorithms/lchs/providers.py` quadrature builders.
- 128 bytes per node plus 16 per kept kernel value in `src/nwqlib/algorithms/lchs/providers.py::_homogeneous_coefficient_plan`.
- 8192 bytes per SELECT slot in `src/nwqlib/algorithms/lchs/time_independent_terms.py::_build_product_formula_select_plan`.
- `128*K*(u+1)*(q+1) + 8192*K` bytes for the K cached combined product-formula nodes with u union labels in `src/nwqlib/algorithms/lchs/time_independent_terms.py::_node_cache_bytes`, and 16 scalar work units per application and node for a step selection from a cached coefficient.
- `128*(u+1)*(q+1)` bytes for the aligned L/H union rows and their construction temporaries.
- 2048 bytes per application and quadrature position for the classical step record, route and work (`src/nwqlib/algorithms/lchs/host_pf.py::_POSITION_RECORD_BYTES`).
- 128 bytes per occurrence of a materialized product-formula word: the coherent SELECT template and the sampled pair word (`src/nwqlib/algorithms/lchs/time_independent_terms.py::_build_product_formula_select_plan`, `src/nwqlib/algorithms/lchs/sampled_plan.py`), and the classical rotation sequence of one node (`src/nwqlib/algorithms/lchs/host_pf.py::SEQUENCE_OCCURRENCE_BYTES`, also charged by `selected_grid.py`). For the rotation sequence a tracemalloc trace of the seven oscillator labels at orders 8 and 10 peaked at 79 to 105 bytes per occurrence on CPython 3.14.
- 8192 bytes added in `src/nwqlib/algorithms/lchs/verification.py::_admit_publication`.

Reason and revisit condition: they are not measured allocations, operation counts or RSS bounds.

**`lchs/time_independent_terms.py::_build_product_formula_select_plan`.** The fill loop forms one S-entry row at a time, with at most 48S data bytes of row scratch, checks finite values and canonicalizes signed zero. A private transfer of ownership to a FrozenArray then exposes a read-only view of the same buffer. Optional affine validation adds 24S data bytes for three temporary float64 row arrays. The check adds the applicable array terms to `selection_bytes`, which includes the padded k, time and coefficient arrays and declared record allowances. These known array-data terms do not bound process RSS.

**`lchs/select_synthesis.py::product_formula_select_size`.** It gives coarse bytes of a product-formula SELECT circuit, counted from its repetition blocks and occurrence labels before the first repetition is appended. A Plan with many steps is therefore refused at construction rather than while the circuit grows. A sampled pair adds its copy of the SELECT for every segment and the PTSC (paired Taylor-series compensation) corrections. Planning and resource estimates do not build the circuit and do not apply this check.

**`lchs/select_synthesis.py::branch_controlled_select_size`.** It gives the bytes of a branch-controlled product-formula SELECT, checked against `max_bytes` (the physical memory when unset) before the first branch is built, because Qiskit's control unrolls each whole branch with all its repetitions and controls every gate. The gates and instructions are counted from each branch's step count and labels with Qiskit 2.6.0's synthesis and control.

The counted instructions equal those of the controlled definitions in built two-qubit SELECTs with four address rows, both orders and two or three steps. A branch with a zero global phase emits one instruction fewer than counted. For a two-qubit SELECT with eight address rows and steps of order 2, construction raised peak resident memory by 153 bytes per emitted instruction at 64 steps and by 135 at 256 steps, against 373 counted bytes per instruction. The input preparations of a source layout do not repeat and are not counted.

**`lchs/selected_grid.py` product-formula branch envelope.** The envelope is checked against `max_pf_operations` and `max_bytes` before the quantum `selected_grid` reference builds and decomposes a product-formula branch. The gate count bounds a branch of W occurrences per step over R repetitions on q system qubits. A two-qubit branch of 20,000 steps and 1,380,000 decomposed gates raised peak resident memory by 804 bytes per gate (Qiskit 2.6.0).

**`lchs/time_independent_terms.py::_spectral_host_requirements` and `_spectral_branch_requirements`.** The formulas count one Hermitian eigensystem per node, one matvec per input and node, one final action per node and one dense product per explicit branch.

The classical evaluation has this work:

```text
W_host = D + K_eig(8D**3 + 34D**2) + K((r+1)D**2 + (2r+3)D + 6AD)
```

The formula is for K nodes, A applications and r distinct input vectors, with K_eig = K, one for an exactly zero L and zero for identity actions. Its phase bytes, beside the live inputs, are:

```text
max(32D**2+16D, 48D**2+32D, 16D**2+(160+32r)D)
```

Explicit branches have this work, plus the work of the chosen synthesis, control and preparation:

```text
K_eig(8D**3 + 34D**2) + B(D**3 + 2D**2 + 3D)
```

The formula is for B nonzero-time branches, with `64D**2 + 24D` bytes held before synthesis, the live L and H, cached eigensystems `16D**2 + 8D` each and completed circuits.

The queried LAPACK workspace `Q_V(D)` of NumPy's `zheevd` is not counted. These units are proxies for the check before running, not timings or equal-cost CPU operations.

### Explicit RK45 verification tolerance

`LCHSVerification._reference_parameters` rejects `rtol` below `100 * sys.float_info.epsilon`. SciPy's `integrate._ivp.common.validate_tol` otherwise replaces such a request with this float64 floor. Rejecting before reference work keeps the requested and recorded numerical tolerance identical to the one used. The floor is the domain of the RK45 solver that NWQLib uses, not an accuracy certificate. The comparison is strict, so the floor itself is accepted, and `tests/test_lchs_verification.py` checks that a smaller requested tolerance is rejected when the options are constructed, before anything runs. Revisit when the solver or the supported floating-point dtype changes.

### LCHS circuit-free synthesis laws

These formulas describe the chosen synthesis model and are separate from measured compiler output, like the shared [circuit-free synthesis laws](#circuit-free-synthesis-laws). Revisit them when the construction or compiler changes, using independent matched-workload evidence.

#### CX count of `qsp_block_encoding` routes

The CX count of a `qsp_block_encoding` route is counted from its emitters without building a circuit, in three parts:

1. The calls of the original block encoding come from `_shared_census` (shared real QSVT, applied three times under oblivious amplitude amplification) or `_qubitized_census` (the two-sided and one-sided Jacobi–Anger walks and the imaginary-time filter) in `src/nwqlib/subroutines/qsp/evolution.py`. Each call costs the child encoding's own uncontrolled or singly controlled count (`coherent_selection._query_cx`).
2. The gates that the evolution adds around those calls follow `_shared_gate_cx` and `_qubitized_gate_cx` in the same file. The projector toggles, walk reflections and lift gates are X gates with c controls, counted with `MCX_CX_BY_CONTROLS` ([Circuit-free synthesis laws](#circuit-free-synthesis-laws)). Each phase slot of the shared route adds one two-entry RZ multiplexor.
3. The coefficient preparation, its inverse, the slot phase diagonal and the reflection follow `coherent_selection._preparation_cx`, with direct preparations counted as in [Direct preparations](#direct-preparations).

An X gate outside the tabulated range of controls, or a child without a CX formula, such as a supplied block encoding, leaves the route's count unknown rather than zero. The count describes the emitted construction before transpilation. Route selection compares these counts before any phase is synthesized. Revisit when the QSP emitters, `MCX_CX_BY_CONTROLS` or the Qiskit version changes, and whenever `tests/test_lchs_resource_structural_law.py` fails.

#### Direct preparations

A direct preparation is counted at the cost of the costliest construction that `_build_normalized_state_preparation` can take (`compiled_selection._direct_preparation_paths`). The constructions have these gate counts:

- X gates prepare a basis state and H gates equal amplitudes, at most n gates either way.
- The prefix-uniform fast path has the elementary gate-slot bound of `_uniform_superposition_gate_slots` in `src/nwqlib/_preparation_laws.py`, which includes the open CH and CRY control wrappers.
- The magnitude tree has `2**n - 1` RY and `2**n - 2` CX, and a complex state adds a phase diagonal with as many RZ and CX.

Each construction is counted at the control level the SELECT adds, and the largest cost counts. A QSP child counts its positive coefficient PREP and the inverse. A constant-source input (`compiled_selection._controlled_direct_preparation_cx`) adds one controlled global phase. Basis, equal, uniform-prefix and general complex states on one to three qubits with 1, 2, 3, 4 and 8 controls stayed at or below the counted cost (`test_controlled_source_preparation_bounds_every_construction`).

#### `dense_exact` SELECT

The LCHS `dense_exact` SELECT formula (`src/nwqlib/algorithms/lchs/native.py::dense_branch_select_cx`) counts for each physical branch, on the gate-wise route of `DenseExact.control_route`, the exact synthesis of its q-qubit unitary with every gate controlled on the a address bits, as `qiskit_compat.controlled` and Qiskit 2.6.0's `add_control` build it. On the whole-matrix route, which the default `"auto"` takes for a = 1, a branch on q >= 2 qubits is one whole-matrix synthesis on q + a qubits, at most `(25/96) 4**(q+a) - 2**(q+a) + 4/3` CX, which a Haar-random branch reaches. There, a constant-source branch includes its preparation in that synthesis.

The gate count of `_dense_synthesis.dense_unitary_circuit` is bounded by `(25/48) 4**q - (3/2) 2**q + 2/3` CX, `7*4**(q-2)` U, `(3/8) 4**q - (3/2) 2**q` RZ and `(4**q - 16)/24` H gates for q >= 2, and one U for q = 1. Controlled on a bits, these gates cost the following CX:

| Gate | CX count under a address controls |
| --- | --- |
| CX | the X with a + 1 controls, from `MCX_CX_BY_CONTROLS` |
| H | the X with a controls, from `MCX_CX_BY_CONTROLS` |
| RZ | a multi-controlled RZ (MCRZ) of 2 CX for a = 1 and `2*_dirty_mcx_cx(ceil(a/2)) + 2*_dirty_mcx_cx(floor(a/2))` CX otherwise (`src/nwqlib/subroutines/hamiltonian_evolution/pauli_evolution.py`) |
| U | 2 CX for a = 1, and otherwise two MCRZ, one multi-controlled RY (MCRY, 12 CX for a = 2, 20 for a = 3 and the MCRZ count from a = 4) and `_mcphase_cx(a)` |
| Branch phase | `_mcphase_cx(a)` |

These are the counts without ancillas. For a from 1 to 8 with one or three idle qubits, clean or already used, no gate kind decomposed into more (`test_controlled_census_prices_bound_qiskit_for_every_kind`).

On the gate-wise route, transpiled built SELECT leaves of LCHS plans with q = 1..4 and a = 1..3 (Qiskit 2.6.0, basis `cx,u`, optimization level 0) stayed at or below the formula, with ratios from 0.72 to 1.0 and equality at q = 1 and at q = 2, a = 1. The leading term `(23/48) 4**(q+a)` of the quantum Shannon decomposition (QSD) per branch is below the built count, for example 491 against 752 CX in total for the four branches at q = 2 and a = 2. The value is recorded as an estimate because another Qiskit version can control or decompose the gates differently.

For a constant-source layout on the gate-wise route, the preparation inside each branch is counted separately by `compiled_selection._controlled_direct_preparation_cx`. With Qiskit 2.5.2, built leaves with a constant source on one to three system qubits and two to eight address bits stayed at or below the total, with ratios from 0.61 to 0.94.

Revisit when `src/nwqlib/subroutines/_dense_synthesis.py`, `qiskit_compat.controlled` or the Qiskit version changes, and whenever `tests/test_lchs_resource_structural_law.py` fails.

#### Branch-controlled product-formula SELECT

The branch-controlled product-formula SELECT formula (`src/nwqlib/algorithms/lchs/select_synthesis.py::_branch_controlled_product_formula_resource_law`) counts every gate of every branch at the a address controls (`compiled_selection._controlled_kind_cx`). Qiskit 2.6.0 synthesizes an occurrence of a one-qubit Pauli label as one RZ, RX or RY, and a longer label as an H pair for each X factor, an SX and SXdg pair for each Y factor, `2*(support - 1)` parity CX and one RZ. Under the a address controls, these gates cost the following CX:

| Gate | CX count under a address controls |
| --- | --- |
| Parity CX | the X with a + 1 controls |
| H | the X with a controls |
| SX | the MCPhase on a + 1 qubits |
| RZ | the MCRZ |
| Lone RX or RY | Qiskit's "noancilla" MCRY, a Gray-code circuit of `3*2**a - 4` CX for a <= 3 and the MCRZ count from a = 4 |

With Qiskit 2.5.2, transpiled built leaves with one to three system qubits and one to seven address bits, Lie and Suzuki formulas, with and without a constant source, stayed at or below the formula, with ratios from 0.57 to 1.0 and equality for one-qubit labels. The loosest ratios, at three system qubits and four or five address bits, come from Qiskit decomposing the multi-controlled X gates with idle system qubits as ancillas, for example 42 CX for a parity CX under four address controls with one idle qubit, against 84 from the formula at that time. Qiskit 2.6.0 builds the same gate with 42 CX, against 82 from the present formula.

The phase contribution of branch-controlled LCHS SELECT uses the same `_mcphase_cx` count as QHD's MCPhase provider. A phase on an a-bit address is a phase gate controlled on a-1 bits. For a-1 <= 4, Qiskit's definition emits MCRZ operations with decreasing control counts. Each MCRZ with at least two controls uses two dirty-MCX pairs. The one-control MCRZ is a CRZ with two CX. From a-1 = 5, the definition is `synth_mcp_noaux_sp22`, with `2(a-1) - 1` controlled phase and `2(a-2)**2` controlled RX gates, `4(a-1)**2 - 4(a-1) + 2` CX.

A generic diagonal-table formula does not give the cost of this constructor. For example, at six address bits it gives 62 CX, while this MCPhase decomposition has 82. The calculation uses scalar control counts without constructing a gate or a phase table.

## QPE

### QPE defaults

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| QPE static schedule defaults | QCELS 16 times and grid 4096, SPE 32 paired draws and grid 4096, RFE 97 paired draws and 49 frequencies | `src/nwqlib/algorithms/qpe/method.py` | They are untuned finite workloads. These defaults do not establish a confidence theorem. Details in the note below the table. |
| SPE Fourier filter | degree d=11, beta=6 | `src/nwqlib/algorithms/qpe/method.py`, `src/nwqlib/algorithms/qpe/numerical.py` | [Wan et al. (2022)](https://arxiv.org/abs/2110.12071v2), Eq. (A2) of the PDF and Eq. (17) of the HTML version, gives the coefficients. Reason in the note below the table. |
| QCELS finite complex search (`QCELS_BRACKET_EVALUATIONS`) | default maximum power 10, effective G=max(requested grid, 8*power span+1), 64 evaluations per local bracket, 32 scalar work units per complex point and evaluation | `src/nwqlib/algorithms/qpe/numerical.py`, `src/nwqlib/algorithms/qpe/method.py` | The 62 golden-section iterations after two initial points shrink a bracket of two grid cells by a factor of about 1.1e-13. At the default grid the final width, about 3.4e-16, is below the binary64 spacing 4.4e-16 near pi. Details in the note below the table. |
| QCELS and RFE signal resolution (`_signal_vanishes`) | count data: exact zero. Exact data: `sqrt(2)*mean_window*W + gamma_(2K)*sum_k w_k*|z_k|` for K samples with positive integer weights w_k summing to W | `src/nwqlib/algorithms/qpe/numerical.py` (`qcels`, `rfe`) | A power carries a signal only when the sum of its samples exceeds what the accepted means and the summation can produce from an exact zero. Details in the note below the table. |
| `QPE_INTERVAL_CONFIDENCE` | 0.95 | `src/nwqlib/algorithms/qpe/numerical.py`, `src/nwqlib/algorithms/qpe/records.py::QPEInterval.level` | Nominal level of the RWPE moment-matched Gaussian interval, mean plus or minus 1.96 standard deviations. It is a model level, not frequentist coverage, and the single-phase Gaussian model can fail for mixed spectra. Revisit together with `QPEInterval.level`, which stores the same value. |
| RWPE Gaussian prior and horizon | mean=0 radians, std=pi radians, 14 steps | `src/nwqlib/algorithms/qpe/method.py`, `src/nwqlib/algorithms/qpe/controller.py` | A Gaussian centered on the principal phase branch with width pi is a broad starting model. Fourteen one-bit updates are an untuned finite workload. The exact model width shrinks by sqrt((e-1)/e) per step, while the basic walk has a finite exploration range. Revisit the prior and horizon together for the intended distribution of eigenphases and longest evolution time. |
| QPE automatic time | margin .9, principal radius pi, SPE cap pi/3 | `src/nwqlib/algorithms/qpe/method.py`, `src/nwqlib/algorithms/qpe/numerical.py` | The .9 factor is an untuned default that sets a nominal target with a 10 percent margin against aliasing. For a dense input of dimension D, rounding can put `tau*R` above .9 times the radius by a relative `O(D*u)`, with u = 2**-53, and the margin keeps `tau*abs(E)` below the radius. Details in the note below the table. |
| QPE `minimum_overlap` | SPE's declared eta, otherwise .9 when omitted | `src/nwqlib/algorithms/qpe/records.py::QPEVerification` | Criterion for an explicit nominal projector comparison. SPE checks the lowest cluster, and other estimators check the largest prepared cluster. The criterion does not change the measurements or establish total error. Revisit with the desired scientific target. |
| QPE ctrl_power_budget | 1e-3 | `src/nwqlib/algorithms/qpe/method.py` | Per-power allowance for the complete structural subtotal of a product-formula power: pruning, the product formula at the represented step, represented-time displacement and identity-phase and rotation-angle formation. The numerical and synthesis error of the backend circuit remains unknown. |
| `qpe/method.py::_QPEMethod.pauli_pruning_rtol` | 1e-12 | `src/nwqlib/algorithms/qpe/method.py` | Cutoff relative to the largest coefficient, after terms are merged. Only nonidentity terms are pruned, and the identity remains in the phase. The L1 norm of the removed coefficients enters the allowance of the chosen power evolution. Revisit for the requested operator scale or error budget. |
| `QPEVerification.group_atol` | `None`: `1e-8*(E_max - E_min)` for a Hamiltonian target, `1e-8` radians for a unitary target | `src/nwqlib/algorithms/qpe/records.py`, `src/nwqlib/algorithms/qpe/verification.py::_group_tolerance` | Nominal numerical clustering tolerance, in the Problem's energy unit for a Hamiltonian target and in radians of eigenphase angle for a unitary target. For a Hamiltonian it follows the scale of H and does not change under `H + cI`. A value you set is used as given. The `facts` entries `group_tolerance` and `estimated_resolved` report the tolerance used and whether it exceeds the heuristic rounding scale `D*2**-53*max|E|`. The tolerance is not a proof of exact degeneracy. |
| QPE identity phase | exact zero only | `src/nwqlib/algorithms/qpe/method.py` | Each emitted increment `P(-(p_k-p_(k-1)) tau identity)` between adjacent power positions of a fixed schedule, or `P(-power tau identity)` at an RWPE time, is kept on the control and omitted only when it is exactly zero. There is no small-phase cutoff. |
| QPE projector roundoff window | `n*eps/(1-n*eps)*max(1, norm(psi)**2)` with `n = 16*D*k` | `src/nwqlib/algorithms/qpe/verification.py::_projector_weight` | Accepts a QR projector weight slightly outside [0, 1] for D rows and k cluster vectors, with `eps = 2**-52`, twice the unit roundoff u. The first factor is therefore Higham's `gamma_(2n) = 2n*u/(1-2n*u)` ([Higham (2002)](https://doi.org/10.1137/1.9780898718027), Lemma 3.1). The factor 16 is an untuned allowance for the inner products, squares, cluster sum and QR orthogonality loss, not a derived bound. Revisit with a derived Householder-QR bound or when a legitimate weight is rejected. |

**QPE static schedule defaults.** SPE and RFE make one query per distinct drawn (power, quadrature) and keep its draw multiplicity in the estimate. Exact readout evaluates each query once on one controlled trajectory. Shot-mode SPE requests 64 times `shots` coherent shots and shot-mode RFE 194 times `shots`. A query drawn m times is measured with m times `shots`. At RFE's defaults the expected number of distinct settings is about 84.7. K sets RFE phase spacing 2π/K and maximum power K-1.

**SPE Fourier filter.** The maximum frequency is 2d+1. With epsilon1=epsilon2=eta/8 and epsilon3=eta/2, Theorem 3 of [Wan et al. (2022)](https://arxiv.org/abs/2110.12071v2) has two assumptions. Its beta assumption is:

```text
beta >= max(W(2/(pi*epsilon3^2))/(4*sin(delta)^2), 1)
```

With W the principal Lambert W function, it gives the smallest transition half-width delta that beta supports. [Wan et al. (2022)](https://arxiv.org/abs/2110.12071v2), Eqs. (A6)-(A7) of the PDF, Eqs. (21)-(22) of the HTML version, give the degree assumption that `spe_filter_domain` checks for d. The resulting filter bound is 3eta/8, leaving eta/8 below the decision threshold for sampling error.

A finite sample count is not automatically sufficient. The overlap lower bound is an assumption that the caller supplies.

**QCELS finite complex search (`QCELS_BRACKET_EVALUATIONS`).** It is a dimensionless finite search that keeps the original grid candidates. The work formula and the saved-fit check use at most `(1 + QCELS_BRACKET_EVALUATIONS)*G` evaluations. Operation-size bounds and grid resolution are neither coverage nor a global-optimum theorem. The search gives no QCELS uncertainty interval.

**QCELS and RFE signal resolution (`_signal_vanishes`).** `mean_window` is the window that accepted each exact mean, `PreparedArtifact.probability_window` for exact probabilities and `NUMERICAL_RELATION_RTOL` for a classical routine. The QPE Method passes it from `src/nwqlib/algorithms/qpe/method.py::_mean_window`, the largest preparation-record window of a Run with exact probabilities, `NUMERICAL_RELATION_RTOL` for classical execution and None for count data. The rounding term follows [Higham (2002)](https://doi.org/10.1137/1.9780898718027), Lemma 3.5, for the complex additions and the standard model (2.4) for the real weights.

A repeated power in count data sums several means, and an exact cancellation among them can leave a roundoff residue that counts as a signal. The decision sets QCELS aliasing and flatness and RFE flatness. Revisit with the windows of `mean_window`.

**QPE automatic time.** QCELS, RFE and continuous-time RWPE use the principal spectral radius pi. SPE uses `min(pi/3, pi/2-delta)` when its filter transition delta is available, preventing evaluation in the periodic wrap transition. An unavailable filter proof remains visible.

### QPE selected numerical controls

The shared QPE-family controls `max_power`, `max_trotter_steps` and `max_work` default to `None`, no limit, and `max_bytes` to `None`, the physical memory. When set, they bound the chosen finite schedule, the construction of the step circuits, the numerical work of each planning stage whose work grows faster than its arrays, and the arrays.

#### Memory of planning records

A very large query count can exhaust memory during planning, because the Plan, query, power and Program records are not counted. `max_bytes` therefore bounds neither these records nor the memory of the process, and nothing refuses for them. Estimator analysis arrays have their own check.

The power schedule charge, 64 bytes for each schedule entry and each SPE or RFE frequency allowance, covers those entries only. Its work grows no faster, so `max_work` does not apply to it.

Before planning, the logical query count Q is at most `2*min(S, K)` for RFE, `2*min(S, d+1)` for SPE and `2*(1 + min(T, P))` for QCELS, with S samples, K the frequency bound, d the Fourier degree, T the requested times and P the largest power.

On sampled quantum RFE and QCELS with small Pauli inputs and the product-formula route, the traced heap peak of the whole plan was about 30 to 31 KB per logical query, and about 23 to 24 KB stayed after planning (Q = 1000 and 4000 for two-qubit RFE, 2002 for two-qubit QCELS, 1000 for ten-qubit RFE, eight shots, Python 3.12.14, Qiskit 2.6.0, Aer 0.18.0, macOS, `tracemalloc`). These are whole-plan totals divided by Q. They are not sizes of isolated objects, a byte bound, a slope of process footprint or a coefficient for other routes. The query count at which memory runs out has only been forecast, and no exhaustion has been measured.

A larger `max_bytes` that lets a large schedule plan also applies to `prepare` on that Plan. It does not make execution affordable.

#### Work and byte checks by stage

The padding of a non-power-of-two input (`64*P**2` bytes for padded dimension P), the automatic choice of tau (`48*D**2` bytes) and a Suzuki step (32 bytes per term and qubit) do work of the order of their arrays and are checked against `max_bytes` only. The RWPE update after each measured bit is scalar arithmetic, and `max_steps` bounds the number of updates.

A dense block counts its matrix arithmetic, `D**3` units per product of two D-square matrices (`src/nwqlib/algorithms/qpe/powers.py::_dense_block`, with the eigendecomposition of a Hamiltonian counted by `_linalg_laws.hermitian_eigensystem_work`), and the exact synthesis of its controlled matrix on n+1 qubits (`_dense_synthesis.controlled_synthesis_size`, see the row "LCU size laws" in [Block encoding, LCU and multiplexors](#block-encoding-lcu-and-multiplexors)). A unitary input's polar base is counted once per Plan, `9*D**3 + 8*D**2` work units (`src/nwqlib/algorithms/qpe/powers.py::polar_base`). A unitary block's bytes include every cached binary square of that base, `(96+16J)*D**2` plus the synthesis bytes and `256(J+1)+65536`, for the largest square index J of the Plan's exponents. Each block is checked on its own, and a dense block on seven system qubits needs about 2.3e8.

An explicit `max_work` bounds the counted work. The Method default `None` sets no work cap. The exact trajectory constructs one block per distinct gap between consecutive powers. The Plan's total over its blocks is not compared with `max_work`.

`src/nwqlib/subroutines/qpe/coherent.py::build_coherent_qpe_circuit` has its own `max_work`, also `None` by default, and the same `max_bytes` default. For its m powers of a D-square unitary, it counts `m*D**3` work plus m times the work of `controlled_synthesis_size(log2(D)+1)`, and `96*D**2` bytes plus the working bytes of one synthesis and the kept bytes of all m, before its unitarity check. These counts are separate from the work a Run submits and do not bound Qiskit or LAPACK CPU/RSS.

`QPEVerification` uses the same work and byte defaults for its explicit reference. It counts the eigendecomposition, `_linalg_laws.hermitian_eigensystem_work` units and `80*D**2` bytes, only when it computes one. It then counts the QR and projection of all eigenvalue clusters as one step, `_linalg_laws.qr_work(D, g) + 16*D*g` units for each cluster of g eigenvectors summed over the clusters, with `48*D*g` bytes for the largest. It checks each of the two steps on its own.

No implicit reference or environment work expands these defaults. Revisit for a concrete larger workload of the method.

### QPE controlled Suzuki step law

These formulas describe the chosen synthesis model and are separate from measured compiler output, like the shared [circuit-free synthesis laws](#circuit-free-synthesis-laws). Revisit them when the construction or compiler changes, using independent matched-workload evidence.

A QPE controlled second-order Suzuki step (`src/nwqlib/algorithms/qpe/powers.py::suzuki_step_cx`) costs `4*sum_j w_j` CX, where w_j is the number of nonidentity symbols of Pauli term j. Qiskit 2.6.0's `PauliEvolutionGate.control` controls only the central RZ of each one-term rotation, so a controlled rotation of support w has a parity chain and its inverse, 2(w-1) CX, and a controlled RZ of 2 CX. The step applies every term twice. The count is exact for transpilation to `cx,u` at optimization level 0 before routing.

The step also records `2L` logical operations for L terms. The one-qubit identity phase and feedback RZ record one operation and zero CX. The formulas of the shared common step bind its `step_time`. The formulas of an independently chosen sampled or RWPE step also bind its `power` and `steps`. Repeat supplies the executed step count.

Transpiled counts matched these formulas on 11 one-term Pauli rotations with supports one to four, each at three angles with and without control, on the identity-phase, feedback and Hadamard gates, on five chosen steps and on whole small QCELS and RFE workloads with 8 and 10 settings (Python 3.12.14 and Qiskit 2.6.0 on macOS arm64, transpiling to `cx` and `u` at optimization level 0 without a coupling map). Revisit when Qiskit changes its Pauli-evolution synthesis or `construct_suzuki_step` changes its schedule.

## QLS

### QLS `1/x` polynomial and phase pipeline

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| `QLS_PHASE_RELATIVE_TARGET_SHARE` | 0.1 | `src/nwqlib/algorithms/qls/constants.py` | The ratio c of the default phase target of `qsvt_inverse`, `max(1e-12, c * epsilon_inv / (polynomial_kappa * rescale))`, used when `phase_tol` is `None`. It is an engineering ratio, neither an optimal constant nor a guarantee on the total error. Revisit when a public workload shows a material accuracy or cost change. Details in the note below the table. |
| `QLS_TARGET_MARGIN` | 1e-3 | `src/nwqlib/algorithms/qls/constants.py` | Rescale margin over the Chebyshev norming bound, which leaves each QLS phase target with norming bound 1/(1 + 1e-3), below the strict cap of canonical Wx synthesis. The margin costs 0.1% of success amplitude. Revisit when the norming evaluation or the synthesis cap changes. Details in the note below the table. |
| `QLS_POLYNOMIAL_KAPPA_FLOOR` | 1.01 | `src/nwqlib/algorithms/qls/constants.py` | Separate polynomial-domain floor. The computed alpha/sigma_min and the original condition number remain unchanged, including a condition number of exactly 1. The polynomial constructions require a parameter greater than 1. Revisit when the domain requirement of either polynomial construction changes. |
| `QLS_SPECTRAL_PREMISE_RTOL` | 1e-12 | `src/nwqlib/algorithms/qls/constants.py` | Relative window comparing the chosen alpha/kappa with already-computed singular endpoints. It is consistent with the existing dense-dilation SVD normalization guard, with no absolute floor. Raw endpoints and the chosen alpha are kept. Automatic kappa has the mathematical minimum 1. The window checks numerical consistency only and is not a certified spectral or physical-error bound. Revisit with precision or spectral-estimator changes. |
| QLS conditioning remark scale | `sigma_min/sigma_max <= d*eps` | `src/nwqlib/algorithms/qls/host_planning.py` (`conditioning_note`) | Decides only whether a refusal adds that the usual normwise roundoff analysis gives no relative-accuracy guarantee for `sigma_min` and that A may be singular. A heuristic diagnostic scale for the backward error of a spectral routine that certifies no LAPACK implementation. It implies no singularity cutoff and refuses nothing. Revisit with a changed spectral routine. |
| `qsp/inverse.py::_table` residual check length | `M = 4(d+2)` Chebyshev zeros for an inverse table of degree d | `src/nwqlib/subroutines/qsp/inverse.py` | The difference between the stored table and the exact minimax polynomial has degree d+1, so the Ehlich-Zeller factor at these zeros is `sec(pi(d+1)/(2M))`, below `sec(pi/8)`, about 1.082. The DCT evaluation takes O(d log d) work and O(d) storage. Revisit when the factor dominates the headroom of the residual check. |
| `_CHECK_RESOLUTION_EPS_PER_BIT` | 4 | `src/nwqlib/subroutines/qsp/inverse.py` | Untuned resolution term of the inverse residual check, `4 eps` per bit of `M`, with eps the binary64 machine epsilon. A stored table is used only when its numerical bound stays below `epsilon_inv` by its own formation term plus this term, which also covers an accidentally small or zero observed formation term. Revisit with a different evaluation method or an arithmetic enclosure of the check. Details in the note below the table. |
| `_REFINEMENT_FORMATION_RESERVE` | 4 | `src/nwqlib/subroutines/qsp/inverse.py` | When the first table misses the check, the refinement takes the smallest larger `m` whose minimax residual is at most `epsilon_inv - 2*4*F - R`, with F the first table's formation term and R the resolution term, so a refined formation term up to four times the first still passes. A reserve of 1 lets the refinement at `kappa = 100`, `epsilon_inv = 1e-12` miss. Revisit with another evaluation of the table or a sweep that exceeds the factor. Details in the note below the table. |

**`QLS_PHASE_RELATIVE_TARGET_SHARE`.** Planning fixes the target in `QLSReconstruction.phase_recipe`. The first circuit preparation of a Run synthesizes the phases to it (`src/nwqlib/algorithms/qls/quantum.py::_synthesize_phases`). When the second argument of the `max` decides and the actual residual meets it, the phase term of the relative inverse error is at most `c * epsilon_inv`, because `||y|| >= 1`. `epsilon_inv` stays the polynomial's own target, so the degree does not change.

**`QLS_TARGET_MARGIN`.** At this margin and the default `epsilon_inv` 0.01, every target of the following two grids synthesizes with coefficient residual at most 8.91e-13:

- all 400 `qsvt_inverse` targets on a geometric grid of `polynomial_kappa` from 1.01 to 50, with degrees up to 265 and transform lengths up to 32,768,
- all 300 kernel-reflection targets on a grid from 1.01 to 80, with degrees up to 452 and transform lengths up to 65,536.

The two grids took 11 s in all (Python 3.12.14, NumPy 2.5.2 and SciPy 1.18.1 on an Apple M3 Max). The targets are built and synthesized as `src/nwqlib/algorithms/qls/host_planning.py::select_polynomial` and `src/nwqlib/algorithms/qls/quantum.py::plan_quantum` build and synthesize them.

**`_CHECK_RESOLUTION_EPS_PER_BIT`.** For example, at `kappa = 43/32`, with `epsilon_inv` 2e-15 above the degree-1 minimax residual 825/2873, the degree-1 table is refined to degree 3.

**`_REFINEMENT_FORMATION_RESERVE`.** Formation terms are rounding noise. Over windows of 10% in `m` they varied by factors up to 3.07 for `kappa` up to 3000, and in a sweep of 25 `kappa` from 1.01 to 3000 and 300 `epsilon_inv` from 1e-14 to 0.5, the 755 refined tables reached 2.2 times the first and all passed (27 s, Python 3.12.14, NumPy 2.5.2 and SciPy 1.18.1 on an Apple M3 Max).

### QLS Dalzell shortcut pipeline

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| shortcut `eta` choice | `epsilon_inv / sqrt(2)` | `src/nwqlib/subroutines/qsp/shortcut.py` | The known-norm choice at `t = ||x||` of [Dalzell (2024)](https://arxiv.org/abs/2406.12086v2), pp. 5-6. |
| norm-grid detection threshold | `0.725` | `src/nwqlib/algorithms/qls/norm_search.py` | [Dalzell (2024)](https://arxiv.org/abs/2406.12086v2), Sec. 5.1, separates a good log-grid candidate (`>= 0.8` success) from candidates more than `ln(2)` away (`< 0.65`) with midpoint margin. |
| norm-grid trials per candidate | `ceil(100 ln(20 |T|))` | `src/nwqlib/algorithms/qls/norm_search.py` | The log-grid detector formula of [Dalzell (2024)](https://arxiv.org/abs/2406.12086v2), Sec. 5.1. This prospective trial count is not a number of measured shots. |
| norm-sequence trials per candidate | `ceil(100 ln(20*4))*(1+log2(kappa_rounded)-j)` | `src/nwqlib/algorithms/qls/norm_search.py` | [Dalzell (2024)](https://arxiv.org/abs/2406.12086v2), Eq. (24), with four candidates per visited step and the Sec. 5.3 overhead. The reported `planned_trials` argument sums four times this per-candidate count over all visited steps. It is not a measured coverage guarantee. |
| `PROJECTOR_ROW_TILE` | 64 | `src/nwqlib/algorithms/qls/numerical.py` | Row-tile length of the rank-one update that forms `G_t` in place. It bounds the outer-product temporary at `16 r a` bytes with `r = min(a, 64)`, the `B_G` term of the classical workspace formula in `host_planning.selected_work`. Tiling changes storage, not the per-entry multiply and subtract. The value is untuned. Revisit when the rank-one temporary becomes a measured peak. |

### Explicit QLS verification criteria

These constants in `src/nwqlib/algorithms/qls/constants.py` set the numerical and heuristic windows of explicit QLS verification. They are separate from the `NUMERICAL_RELATION_RTOL` check of records and are not certified forward-error or finite-sample confidence bounds.

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| `QLS_SPECTRAL_COVERAGE_TOLERANCE` | 1e-9 | `src/nwqlib/algorithms/qls/constants.py` | Dimensionless window for the lower and upper deficits of the spectral domain. It preserves the ordinary rounding of automatic kappa. Revisit only with an independently justified criterion. |
| `QLS_EQ17_ABSOLUTE_WINDOW` | 2e-12 | `src/nwqlib/algorithms/qls/constants.py` | Absolute additive window for automatic comparisons with Eq. (17) of [Dalzell (2024)](https://arxiv.org/abs/2406.12086v2), after both phase endpoints are widened. It does not modify an explicitly set tolerance. Revisit with a derived roundoff bound for the Eq. (17) endpoints. |
| `QLS_INVERSE_BINOMIAL_VARIANCE_FLOOR` | 1e-12 | `src/nwqlib/algorithms/qls/constants.py` | Floor on the predicted per-trial Bernoulli variance before division by returned shots, so a predicted rate of exactly 0 or 1 keeps a positive shot allowance. It is used only when the reference rate is in [0,1]. It gives no coverage guarantee. Revisit when the shot term adopts a finite-sample confidence method. |

The automatic shot term is four times the predicted-rate standard deviation. The shot term of Eq. (17) of [Dalzell (2024)](https://arxiv.org/abs/2406.12086v2) has no variance floor. `QLS_EQ17_ABSOLUTE_WINDOW` keeps the combined Eq. (17) allowance positive. The default shortcut direction tolerance is `5*epsilon_inv`, a heuristic. Verification records (`VerificationReceipt`) keep the raw discrepancy and the deterministic and shot allowances separately. An automatic ratio is a distinct heuristic fact. Revisit these choices through their scientific criterion, never by changing a value merely to pass a failed result.

### QLS construction and readout limits

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| `qls/method.py::QLS` and `qls/verification.py::QLSVerification` limits | QLS and QLSVerification: `max_work` None (no limit) and `max_bytes` None (the physical memory) | `src/nwqlib/algorithms/qls/method.py`, `src/nwqlib/algorithms/qls/verification.py` | Explicit construction and reference allowances, each checked before the work it bounds. Revisit for a deliberately larger workload, keeping the check before the work. Details in the note below the table. |
| QLS sampled count registers | `r_g` measured bits per setting, `c=max_g r_g` shared classical bits | `src/nwqlib/algorithms/qls/quantum.py::_counts_bits`, `_selection`, `_program` | Reason in the note below the table. Revisit when the count representation, layout or Program object convention changes. |

**`qls/method.py::QLS` and `qls/verification.py::QLSVerification` limits.** `max_work` caps the size formulas of these steps, each step against the whole cap:

- the original SVD or Hermitian eigendecomposition,
- spectral selection,
- dense completion,
- encoding construction,
- the exact synthesis of controlled dense queries,
- the classical model,
- the comparisons of sampled Pauli grouping.

`max_bytes` caps the peak live arrays of each of these steps, of the polynomial construction and of each attempt of the phase synthesis. The exact projected reductions of one Run are counted together against `max_work`.

With one control, the default `dense_control_route` synthesizes the forward and the adjoint controlled dilation, twice `controlled_synthesis_size(log2(p)+2)` for padded dimension p. With the two controls of `shortcut_dilation` it takes the gate-wise route, twice the sum of `dense_synthesis_size(log2(p)+1)` and `gatewise_control_size(*gatewise_control_counts(log2(p)+1, 2))`.

For example, an explicit `max_work=1_000_000_000` allows a controlled dense dilation of at most 64 padded coordinates (4.2e8 units with one control, 2.4e8 with two) and rejects 128 (3.2e9 with one control, 1.4e9 with two). The Hermitian inverse queries the dilation without controls and keeps the completion bound of at most 256 coordinates.

The verification caps bound its reference solve and spectrum. They are not accuracy requirements, elapsed-time limits or RSS bounds.

**QLS sampled count registers.** A group measures its support and valued selectors. Samples and physical-prefix mass settings measure all coordinates. A table has at most `min(shots,2**r_g)` nonzero outcomes saved with c-bit keys.

The generic readout check conservatively sets aside `min(shots,2**c)` CountBin JSON records with the existing prototype bound. The decoder checks zero unused suffix bits and maps each parity mask into the measured order. Its uint64 route requires `c<=64`.

Distinct measurement maps add the qualified Program allowance `1024*(M_p+V+T)`, where M_p counts distinct position/wire pairs, V distinct ordered maps and T their summed lengths. The checking work of a sampled Program grows with the number of its distinct measured registers.

One measured example uses the following observable:

1. Initialize `rng = numpy.random.default_rng(11)` once.
2. Draw labels with `"".join(rng.choice(list("IXYZ"), size=8))` until 160 distinct labels other than the all-I label exist.
3. Sort them.
4. Draw one standard-normal coefficient per sorted label with `rng.normal()` from the same generator.

A `NormalizedExpectation` of this observable forms 108 groups with 27 distinct registers, with 100 shots and Plan seed 5, for `A = diag(linspace(1, 2, 256))` and `b` of standard-normal entries drawn with `default_rng(3)`. Its Program needs 130,560 units, against 60,425 when every setting measures all wires.

Another measured example uses the 160-term prefix of the sampled Expectation measurement in the `src/nwqlib/ir/records.py::Program` entry of [Record identity JSON](#record-identity-json). On `PeriodicStencil(12, mass=1.0, diffusion=0.25)` with the all-zero occupation RHS, a `NormalizedExpectation` or `QuadraticForm` output, 100 shots and Plan seed 7, it forms 149 groups with 111 distinct registers. Its Program needs 339,214 units, against 82,729 when every setting measures all wires.

These figures were measured with Python 3.12.14 and Qiskit 2.5.2 on macOS arm64.

## GCiM

### ADAPT-GCiM defaults and tolerances

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| ADAPT-GCiM `theta` default | pi/4 | `src/nwqlib/algorithms/gcim/adapt.py` | Fixed angle of [Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3), Methods. Explicit optional BFGS may later change it, including to zero. |
| ADAPT-GCiM `t_auto_fraction` / `t_user` | 0.20 (`t_auto_fraction`) and 10 (`t_user`) | `src/nwqlib/algorithms/gcim/adapt.py`, `src/nwqlib/algorithms/gcim/adapt_acquisition.py` | [Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3), Methods, uses `T=min(0.2*unselected_count, T_usr)`. The default user cap 10 is the paper's H4 setting and is adjustable for other pools. Details in the note below the table. |
| ADAPT-GCiM `max_iterations` | 8 | `src/nwqlib/algorithms/gcim/adapt.py`, `src/nwqlib/algorithms/gcim/adapt_acquisition.py::_stopping_reason` | Finite cap on selection rounds, which bounds the working basis at `2*min(8, pool size)` states and the number of pool screenings. Reason in the note below the table. Revisit when a default workload needs more than eight selections or when the flat counter should stop larger pools by default. |
| ADAPT `BoundedRitzGrowth` `parent_window` / `candidates_per_round` / `max_candidate_scans` | 4 (`parent_window`), 4 (`candidates_per_round`) and 256 (`max_candidate_scans`) | `src/nwqlib/algorithms/gcim/adapt.py`, `src/nwqlib/algorithms/gcim/bounded_growth.py::frontier` | Limits on the work of one bounded-growth round, with no recorded derivation or tuning. Revisit when measured workloads show that a wider window or more scored extensions per round lower the energy more per obtained matrix element. Details in the note below the table. |
| ADAPT `BoundedRitzGrowth.independence_cutoff` | None, which uses ADAPT's `overlap_cutoff` (default 1e-12) | `src/nwqlib/algorithms/gcim/adapt.py::independence_floor`, `src/nwqlib/algorithms/gcim/bounded_growth.py::candidate_score` | Exact floor on eta, the squared norm of an extension's part outside the kept overlap subspace, at or below which the extension is not scored. It takes over the overlap cutoff's numerical null-space convention, which has no recorded derivation, and gives no protection against sampling noise. With shots, the margin of the sampled eligibility rule (row ADAPT `BoundedRitzGrowth` sampled eligibility) must exceed it. Revisit when exact runs near linear dependence need a separate floor. |
| ADAPT `BoundedRitzGrowth` sampled eligibility: multiplier, metric limit and one-count floor | k = 3 (`ELIGIBILITY_MULTIPLIER`), `epsilon < 1/2`, variance proxy `max(V, 1/(N + 1)**2)` | `src/nwqlib/algorithms/gcim/bounded_growth.py::ELIGIBILITY_MULTIPLIER`, `src/nwqlib/algorithms/gcim/bounded_growth.py::overlap_proxy`, `src/nwqlib/algorithms/gcim/bounded_growth.py::sampled_metric`, `src/nwqlib/algorithms/gcim/bounded_growth.py::sampled_eligibility` | Fixed before any data are seen and not fitted to results. Revisit when measured sampled workloads show that the rule marks resolvable extensions unresolved or admits extensions whose sampled score is dominated by noise, or when a qualified statistical rule replaces it. Details in the note below the table. |
| ADAPT-GCiM default `energy_tol` / `gradient_norm_floor` (`DEFAULT_ENERGY_CHANGE_PER_SCALE`, `DEFAULT_GRADIENT_FLOOR_PER_SCALE`) | 1e-6 Omega (`energy_tol`) and 1e-8 Omega (`gradient_norm_floor`) | multipliers: `src/nwqlib/algorithms/gcim/adapt_inputs.py`. Resolved in `src/nwqlib/algorithms/gcim/adapt.py`, read in `src/nwqlib/algorithms/gcim/adapt_acquisition.py` | Flat-counter change tolerance and surrogate gradient-norm exit floor, each with the energy unit of H. The multipliers are heuristic, and neither threshold establishes total output accuracy. Revisit when a workload shows a stop that depends on system size, or when better-supported stopping evidence replaces the flat counter. Details in the note below the table. |
| ADAPT explicit diagnostic `residual_tolerance` | No default | `src/nwqlib/algorithms/gcim/adapt_verification.py` | Absolute tolerance in the energy unit for the post-hoc residual classification `residual_threshold_met`, `pool_limited` and `stalled`, which are reported as unavailable without it. No number suits every unit, and a tolerance relative to the energy scale would change what accuracy is asked for. It does not change when the ADAPT loop stops or the accuracy of the requested output. SHOTS does not claim the deterministic spectral interval. |
| ADAPT BFGS `BFGS_NORMALIZED_GTOL` | 1e-5 on the dimensionless objective | `src/nwqlib/algorithms/gcim/optimization.py` | Stationarity heuristic with no user control. No derivation makes the value optimal, and no molecular run calibrates it, so a smaller value need not improve the final Ritz energy and can cost more evaluations. Revisit when an optimized workload shows a stop that depends on system size, or when users need a different stationarity target, whose meaning would be `gtol*Omega` per angle. Details in the note below the table. |
| ADAPT `symmetry_tol` | 1e-12 | default: `src/nwqlib/algorithms/gcim/adapt.py`. Check: `src/nwqlib/algorithms/gcim/adapt_inputs.py` | Relative Frobenius-norm window for the correction made by the anti-Hermitian projection `(A - A^dagger)/2` of each pool generator. Revisit for changed precision or an application requiring an absolute correction budget. Details in the note below the table. |
| ADAPT default `pauli_cutoff` (`DEFAULT_PAULI_CUTOFF_PER_SCALE`) | 1e-14 Omega | multiplier and H/commutator preparation: `src/nwqlib/algorithms/gcim/adapt_inputs.py`. Resolved in `src/nwqlib/algorithms/gcim/adapt.py` | Approximation in the operator's units, with Omega as defined in the note on `energy_tol` below the table. Choose an explicit value relative to target accuracy. Details in the note below the table. |
| ADAPT supplied-reference comparison tolerance | explicitly required positive `reference_tolerance` | `src/nwqlib/algorithms/gcim/adapt_verification.py` | No automatic reference tolerance exists for THEORY, STATEVECTOR or SHOTS. The requested comparison checks the recorded processed Ritz scalar against a supplied framed scalar in their declared unit. It does not establish ground-state identity or total output accuracy. |
| GCiM sampled enclosure diagnostic (`SAMPLED_PENCIL_ENCLOSURE_RTOL`) | 1e-8 relative | `src/nwqlib/algorithms/gcim/fixed_basis.py`, `src/nwqlib/_projected_eigensolver.py` | The diagnostic compares the finite sampled Ritz value with the processed Pauli L1 enclosure. It scales the distance by the largest endpoint magnitude and keeps its absolute distance. A violation is a plausibility diagnostic, does not stop the ADAPT loop or veto updates of the previous energy or the flat counter, and is not a statistical or spectral certificate. A refusal by the solver itself is separate. Revisit for changed precision or conditioning. |
| `gcim/sector.py` | imaginary-part window `1e-10` | `src/nwqlib/algorithms/gcim/sector.py` | Untuned absolute acceptance window for a spin expectation on the already normalized input. Rescaling the original state does not change this expectation. It is not a dimension-uniform arithmetic bound. Revisit for larger spin sectors, precision or a derived summation-error policy. |
| ADAPT Taylor-model gradient regression tolerance | absolute 2e-11, relative 0 | `tests/test_adapt_shift_science.py` | Compares `optimization.normalized_taylor_energy_gradient` for iX then iZ at angles 3/16 and -5/16, a zero first angle and degree 1, with exact rational ascending-power Taylor matrices on a unit-scale two-level example. It is a small-case regression threshold, not a bound for arbitrary chains or a derivative of the step-count selector. |

**ADAPT-GCiM `t_auto_fraction` / `t_user`.** The flat counter counts small changes from the reference energy and resets the count after a large or unavailable change. An integer flat count reaches a fractional T at the ceiling of T. With `max_iterations=8`, a pool larger than 42 members cannot reach this flat threshold. The ADAPT loop checks the iteration cap first and stops at the eighth selection, so the last flat check follows the seventh. The flat count is then at most seven, and the stop needs `0.2*(P-7) <= 7` for a pool of P members (`src/nwqlib/algorithms/gcim/adapt_acquisition.py::_stopping_reason`, [GCiM guide](algorithms/gcim.md#flat-counter-stopping-rule)). This heuristic is not a physical error certificate.

**ADAPT-GCiM `max_iterations`.** [Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3), Methods, stop by the flat counter and state no iteration cap. Eight selections reach chemical accuracy for both of the following molecules, measured with Python 3.12.14 on macOS arm64 with exact evaluation, the spin-adapted pool and θ = π/4:

- The H4 chain of the eigenvalue example (2 Å, 8 qubits, 66 pool members) reaches FCI to roundoff at the eighth selection and is 14 mHa above it after the seventh.
- LiH at 1.6 Å with active space (2, 5) (10 qubits, 160 members) is 0.46 mHa above FCI after the eighth selection and at FCI after the ninth.

With the cap at 32, the flat counter stops H4 at selection 18 and LiH at selection 19, ten selections after each energy reached FCI. Instead of 16 basis states, H4 then has 36 and LiH 38. For H4 under quantum execution with exact probabilities, the cap of 32 raises the pair circuits from 136 to 666 (formula of the eigenvalue notebook, Appendix A).

With `t_user=10` the cap keeps the flat counter from stopping pools larger than 42 members (row ADAPT-GCiM `t_auto_fraction` / `t_user`). The cap does not certify convergence.

**ADAPT `BoundedRitzGrowth` `parent_window` / `candidates_per_round` / `max_candidate_scans`.** [Basis chains and rounds](algorithms/gcim.md#basis-chains-and-rounds) defines rounds, chains, parents and extensions. One round does the following:

- It extends the reference and at most three chains added last.
- It evaluates at most four extensions, whose matrix elements take at most `4(b + 1)` new pairs of states for a basis of b states.
- It examines at most 256 extensions, which costs chain comparisons and, under `basis_depth_limit`, one read of each generator circuit.

The three limits are not convergence parameters. A stop at the scan or parent limit says nothing about extensions that no round examined.

**ADAPT `BoundedRitzGrowth` sampled eligibility: multiplier, metric limit and one-count floor.** The rule is a conditional empirical policy, not a confidence interval or an independence certificate ([Sampled eligibility rule](algorithms/gcim.md#sampled-eligibility-rule)). Its three values mean the following:

- k = 3 multiplies the spreads formed from the variance proxies (`sigma`, `sqrt(nu_S)` and `sqrt(b_s)`). It is not a coverage probability.
- `epsilon < 1/2` keeps the amplification of `(I + D)^(-1)` at most 2 in the rule's second-order model. It is not a cutoff on eta.
- `1/(N + 1)` is a chosen scale for the resolution of one count among outcomes in [-1, 1], so that a setting whose outcomes were all equal still counts as noisy. It is not a lower bound on the variance.

**ADAPT-GCiM default `energy_tol` / `gradient_norm_floor` (`DEFAULT_ENERGY_CHANGE_PER_SCALE`, `DEFAULT_GRADIENT_FLOOR_PER_SCALE`).** `Omega = ||H - tr(H) I/d||_F / sqrt(d)` on the original dimension d (`energy_scale`) is a defined scale. It was chosen because it is the same quantity for Pauli, dense and sparse input, multiplies by a under `H -> aH + bI` for a > 0, and costs one linear scan. It can grow with the number of terms. An explicit value is used as given, as an absolute value in the unit of H.

**ADAPT BFGS `BFGS_NORMALIZED_GTOL`.** BFGS on `(E - c)/Omega` stops at `max_j abs(dE/dtheta_j) <= 1e-5 Omega`, which is covariant under `H -> aH + bI` for a > 0. The tolerance does not bound the residual or the ground-energy error, and optimization can end before the test is met. The physical threshold grows with Omega, so the tolerance is not a local precision independent of system size. With shots, the test applies to the estimated gradient. The value is passed explicitly, so that it does not follow a later SciPy default.

**ADAPT `symmetry_tol`.** The Hamiltonian gets no window and must already be exactly Hermitian. Its Pauli coefficients must be real, and the classical matrix route keeps the original Hermitian matrix. Zero requires an exactly anti-Hermitian generator. The applied correction is recorded and the processed generator is the target. Because the window is relative, a generator with a large Frobenius norm, for example from an identity term, allows a larger absolute correction.

**ADAPT default `pauli_cutoff` (`DEFAULT_PAULI_CUTOFF_PER_SCALE`).** After duplicate-label accumulation and symmetry projection, a real nonidentity coefficient is kept iff `abs(c) > cutoff`, and the identity coefficient is kept whole, so that a shift by bI moves the energy by b on either side of the cutoff. An explicit value is used as given, as an absolute value, and zero disables nonzero-term pruning. The reported `hamiltonian_dropped_l1` bounds the removed operator's norm and the energy change on a fixed state or fixed trial subspace, not the error of the final adaptive energy. The cutoff is not a universal accuracy guarantee, and the small size of a coefficient does not show that it is only rounding.

### Fermionic generators and chemistry input

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| `GENERATOR_COEFFICIENT_CUTOFF` | 1e-12 absolute | `src/nwqlib/subroutines/fermionic_pool.py` | Removes binary64 residues of exactly cancelling terms after all contributions to a normal-ordered term or Pauli label are summed. The smallest kept Pauli coefficient is 0.0255 in the six-orbital default pool and at least 0.088 in the UCCSD, QEB and CEO pools of six occupied and six virtual spin orbitals. Revisit for a generator family whose genuine coefficients can approach the cutoff, or for another precision. |
| Generator occupation planning limits | at most 8 active modes and block dimension 8 | `src/nwqlib/subroutines/fermionic_pool.py`, `src/nwqlib/algorithms/gcim/optimization.py` | Bounded local spectrum planning for default generators. Shared-index circuit compilation separately allows at most 6 modes and dimension 5. Revisit only with a new supported generator family and its cost model. |
| Generator repeated-eigenvalue merging | `16 * eps * max_block_dimension * spectral_scale` | `src/nwqlib/algorithms/gcim/optimization.py` | Engineering window for numerical splitting of repeated eigenvalues in bounded Hermitian blocks. This is not a certified eigenvalue error bound. Revisit when a new generator family has smaller distinct spectral gaps. |
| `fermionic_pool.py`, `GENERATOR_TAYLOR_DEGREE` | 18 and `ceil(2*abs(theta)*sum(abs(c)))` steps | `src/nwqlib/subroutines/fermionic_pool.py` | The Pauli triangle bound gives step norm at most 1/2. Each exact-arithmetic Taylor remainder is at most `exp(.5)*.5**19/19! < 2.6e-23`. Revisit for different precision, larger step counts or a requested total action-error bound. Details in the note below the table. |
| `gcim/adapt.py::generator_pool_slot_bound` | `B(q,T) = max(6q*max(1,T), 24q+6192)` logical gate slots (gate positions counted before cancellation) per generator, or `6q*max(1,T)` when every pool generator has commuting terms | `src/nwqlib/algorithms/gcim/adapt.py` | Family-level upper bound for the routes of `fermionic_circuits.build_generator_circuit`, with q system qubits and the largest Pauli term count T of the pool. Revisit for a new compiler route or supported generator family. Details in the note below the table. |
| GCiM chemistry `coefficient_cutoff` default | 1e-12 | `src/nwqlib/algorithms/gcim/chemistry.py` | The library's explicit absolute cutoff in Hartree on the fermionic terms and the final Pauli coefficients of `build_gcim_chemistry_problem`. Revisit when the builder sums its terms without OpenFermion's addition, or when OpenFermion changes its tolerance. Details in the note below the table. |
| `ORBITAL_PHASE_RELATIVE_THRESHOLD` | 1e-8 relative | `src/nwqlib/algorithms/gcim/chemistry.py` | Sign convention for RHF orbitals. The first AO coefficient whose magnitude exceeds this fraction of the orbital's largest magnitude is made positive. Coefficients that vanish by symmetry carry roundoff near 1e-16 of that scale, far below the threshold, so the chosen coefficient and its sign do not depend on the LAPACK build. Fixed-angle ADAPT-GCiM depends on these signs. Rotations within degenerate orbitals are not fixed. Revisit for molecules with degenerate orbitals or a changed precision. |
| H2 chemistry-table cross-check tolerance | 1e-8 | `tests/test_gcim_chemistry.py` | High-precision hardcoded H2 electronic Jordan–Wigner table at R = 0.7414 Å. Pipeline comparison subtracts nuclear repulsion from the identity term before comparing electronic coefficients. |

**`fermionic_pool.py`, `GENERATOR_TAYLOR_DEGREE`.** Accumulated step error and floating-point arithmetic need separate accounting. No operator-norm solve selects the steps. `src/nwqlib/subroutines/fermionic_pool.py::_taylor_steps` computes the count for both the exponential and ADAPT's classical work formulas (`src/nwqlib/algorithms/gcim/adapt_records.py::_exponential_action_work`), so the two cannot differ by a step.

**`gcim/adapt.py::generator_pool_slot_bound`.** The routes have these slot counts:

- 6q per commuting term,
- `5(2q+11)` for pair/split,
- `6(2q+516)` for singlet and `12(2q+516)` for triplet four-distinct doubles,
- at most `24q+2544` for the shared-index route with at most six active modes and blocks of dimension five.

The quantum query bound is `2*W_reference + 2*l*(1+B) + 8q + 7` with `l = min(max_iterations, pool size)`. The bound counts appended logical instructions, not the backend's synthesis, and does not establish support for an arbitrary custom noncommuting generator, which planning checks separately.

**GCiM chemistry `coefficient_cutoff` default.** The fermionic operator is summed with OpenFermion's `FermionOperator` addition, and its Jordan–Wigner transform accumulates the Pauli terms the same way. That addition also applies OpenFermion's own tolerance. OpenFermion 1.8.1 deletes a term whenever its running coefficient has absolute value below 1e-8 (`EQ_TOLERANCE`). A stored Pauli coefficient can therefore differ from the sum of its integral contributions by those deletions, and the library states no bound on that difference.

### GCiM work and byte limits

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| `gcim/adapt.py::BoundedRitzGrowth.max_basis_size` | 64 | `src/nwqlib/algorithms/gcim/adapt.py` | Untuned stop of bounded Ritz growth, which ends the growth when the basis holds this many states. It does not establish convergence or bound Qiskit workspace. Revisit for an explicitly intended larger bounded basis. |
| `gcim/fixed_basis.py::FixedGCIM`, `ADAPT` and `AdaptVerificationOptions` limits | `max_basis_size=64` and `max_analysis_work=None` (row "Sampled FixedGCIM analysis admission") of FixedGCIM, and `max_products=None` and `max_bytes=None`, the physical memory, for all three | `src/nwqlib/algorithms/gcim/fixed_basis.py` | Untuned workload limits, checked before pair expansion, the grouped analysis pass, the projected solve, classical actions or verification. Revisit for an explicitly intended larger basis, number of matrix elements or classical workload. Details in the note below the table. |
| Fixed GCiM projected size law | `512*B*B+256*E` bytes and `32*B*B+16*B*B*B` projected work | `src/nwqlib/algorithms/gcim/pencil.py` (`_projected_solve_bytes`, `_projected_solve_work`), used by `src/nwqlib/algorithms/gcim/fixed_basis.py`, `src/nwqlib/algorithms/gcim/adapt.py` and `src/nwqlib/algorithms/gcim/adapt_acquisition.py` | B basis states and E FixedGCIM settings of the Plan (exact pair reductions, or grouped sampled settings), checked before expansion. `512*B*B` is an untuned allowance of 32 complex128 B-by-B arrays for the projected solve, and `256*E` is FixedGCIM's untuned record allowance for each setting, not a derived Python-heap bound. Details in the note below the table. |
| Classical FixedGCIM and ADAPT identity offset (`_mean_diagonal`, `_offset_free_requirements`, `_shifted_sparse`) | `c = trace(A)/d` removed before the projection. Extra work `d*d + d` for dense input. For CSR/CSC input with z stored entries, h missing diagonals and index itemsize I, persistent bytes `16z` when h = 0 and the pattern is shared, else `(16 + I)(z + h) + I(d + 1)`, plus the vectorized scan and union scratch, setup work `W_setup = 4z + 6d + 3h` and `n_s*h` extra action work for n_s columns. Before the scan h is bounded by d | `src/nwqlib/algorithms/_eigen_inputs.py::_mean_diagonal`, `src/nwqlib/algorithms/gcim/fixed_basis.py`, `src/nwqlib/algorithms/gcim/adapt_inputs.py`, `src/nwqlib/algorithms/gcim/adapt_acquisition.py::_offset_free_column` | The mean diagonal is the mean eigenvalue, so `||A - cI||_2 <= lambda_max - lambda_min` whatever the identity offset of A, and the solve adds c back after the ill-conditioned projection. Revisit when the classical projection routine or the sparse representation changes. Details in the note below the table. |
| Exact FixedGCIM and ADAPT pair overlap allowance (`_exact_overlap_allowance`) and pair reduction (`pair_reducer.pair_work`, `pair_bytes`, `TILE = 1024`) | Allowance `max_i sum_(j != i) E^S_ij` from the saved-state error in the preparation record of each off-diagonal pair (`PreparedArtifact.saved_state_error`), unavailable when any is unresolved. The row sums are accumulated exactly and converted upward. Work `(L+F) + 3L + N(L+F+1) + N(1+L) + 2N` per pair (N for L = 0), bytes `17N + max(9L, 96t) + 254L + 65536` with `F = min(L, N)` and `t = min(N, 1024)` | `src/nwqlib/algorithms/gcim/pair_reducer.py`, `src/nwqlib/algorithms/gcim/fixed_basis.py`, `src/nwqlib/algorithms/gcim/adapt_acquisition.py` | The tile length is an engineering choice, not a scientific threshold. Revisit when the grouping of `apply_terms` or the Python version changes. Details in the note below the table. |
| ADAPT packed classical Pauli actions | `B_A=33d+254L+1282+max(9L,96t)`, `W_A=2dL+dg+2d+4L+g`, `g=min(L,d)`, `t=min(d,1024)` | `src/nwqlib/operators/_pauli.py::pauli_action_requirements`, `src/nwqlib/algorithms/gcim/adapt_records.py`, `src/nwqlib/algorithms/gcim/adapt_acquisition.py` | q is the system-qubit count, `d=2**q`, and L counts the action's rows including zeros and duplicates. Revisit when masks, the copies of input tables or the action workspace change. Details in the note below the table. |
| ADAPT Taylor and derivative action work | `W_exp=s[d+18(W_A+2d)]+10d`, with s from `_taylor_steps` | `src/nwqlib/algorithms/gcim/adapt_records.py::_exponential_action_work`, `_energy_gradient_work` | Each Horner action uses the shared packed Pauli allowance. Derivative Horner terms have two actions and reverse terms have one. The energy and gradient formula sums the complete forward, normalization, tangent, reverse and Hamiltonian work. Invocation work is checked as a whole before execution. Packing is a separate once-per-Plan count. These are logical pass allowances, not CPU-time or accuracy bounds. |
| ADAPT classical action workspace | `16(C+12)d+24ell` vector/scalar bytes for any query, plus packed tables, the full-H payload, `max_A(B_A-32d)`, reference and offset-free setup storage | `src/nwqlib/algorithms/gcim/adapt.py::classical_frontier_bytes`, `src/nwqlib/algorithms/gcim/adapt_verification.py` | `ell=max_selections`, `d=2**q` on q system qubits, and C the most vectors the state and H-column caches hold together under `_keep_current` (`adapt.cached_state_vectors`). Revisit when live vectors or shared action buffers change. Details in the note below the table. |
| Sampled FixedGCIM groups and moments | `2(M-D)max(1,G)+DG` settings for a measured pencil with both parts measured, `(M-D)max(1,G)+DG` with real parts only, shots per setting | `src/nwqlib/algorithms/gcim/fixed_basis.py` sampled planning and group analysis | M is the required pair count including D diagonal pairs, G is the number of nonempty QWC groups, and n is the system-qubit count. Revisit when the measured-register representation, count codec, reduction schedule or pooling rule changes. Details in the note below the table. |
| Sampled FixedGCIM analysis admission | `W_plan=K sum_g W_g(m)+Lc+32b²+16b³` and `B_plan=8(w+1)KGm+112m+8max_g L_g+8KL+(n+16)L+512b²` | `src/nwqlib/algorithms/gcim/fixed_basis.py::grouped_pass_requirements`, `FixedGCIM.plan`, `read_groups` | Reason in the note below the table. Revisit when the number of measured executions, the cardinality rule, the layouts or the reduction lifetimes change, or when pooling keeps arrays that grow with the bins. |
| `PencilSampling` per-setting stage minimum | 2 | `src/nwqlib/algorithms/gcim/pencil_sampling.py` (`pilot_split`, `uniform_allocation`, `floored_allocation`), and the lower bound of the `shots` parameter of a stage setting in `src/nwqlib/algorithms/gcim/fixed_basis.py::_sampled_construction` | The value is a derived requirement, not a precision choice. Two requested shots in each of the pilot and the main stage give every setting a defined sample variance when they are returned. Planning therefore refuses `total_shots` below 4m for the m settings of a FixedGCIM or QFD Plan. It does not guarantee how many shots a backend returns. Revisit when the variance estimate of a setting changes. |
| `PencilSampling.pilot_fraction` | Required caller value in (0, 1), no default | `src/nwqlib/algorithms/gcim/fixed_basis.py::PencilSampling`, `src/nwqlib/algorithms/gcim/pencil_sampling.py::pilot_split` | The pilot stage takes `B_p = min(B - 2m, max(2m, floor(f B)))` of the B = `total_shots` shots, with the exact rational value of the binary64 f, and the main stage `B - B_p`, so both stages keep the `PencilSampling` per-setting stage minimum. The caller chooses the share, as for the Lanczos pilot, and no measured comparison has qualified a default. Revisit when one does. |
| Stage budget of `PencilSampling` analysis | FixedGCIM and QFD: one stage of `S = max(B_p, B - B_p)` shots, at planning. ADAPT: `B >= 4m*` at planning, then one stage of `S = max(B_p, B - B_p)` shots on the final basis when growth stops | `src/nwqlib/algorithms/gcim/fixed_basis.py::grouped_pass_requirements` (`shot_total=S`) and `_pencil_admission`, which `FixedGCIM.plan` and `QFD.plan` call, `src/nwqlib/algorithms/gcim/adapt.py::_admit_final_stages` and `_admit_final_analysis`, which `adapt_acquisition.drive_adapt` calls | The values are derived bounds. The main-stage shots are unknown before the pilot, so the grouped analysis of one stage is checked with the larger stage budget, before any stage shot, against `max_analysis_work` and `max_bytes`, or for ADAPT `max_products` and `max_bytes`, by default the physical memory. Revisit when the stage structure or the grouped-pass law changes. Details in the note below the table. |
| Final-stage room of a `PencilSampling` Run | 2m more circuit preparations, 2m more circuit runs and B more shots | `src/nwqlib/algorithms/gcim/pencil_workflow.py::_state` (FixedGCIM and QFD), `src/nwqlib/algorithms/gcim/adapt_acquisition.py::drive_adapt` (ADAPT) | Derived count of the two stages, one preparation and one run per setting and stage, checked against the Run's `ExecutionLimits` before the first pilot circuit. With m = 0 no shot is counted. ADAPT knows m only when its growth stops, so a Run without this room is refused then, with the growth shots spent, and continues after `run.extend_limits(...)`. Revisit when a stage measures a setting more than once. |
| `gcim/adapt_verification.py::verify` | `B_states + reference_action_bytes + 16*4**k_max + B_other + B_saved` bytes | `src/nwqlib/algorithms/gcim/adapt_verification.py` | Count of the known buffers of the streamed residual and sector checks, made before they run. Revisit for a change of the shared Pauli action formula or of the packed action tables, or a new verification check. Details in the note below the table. |
| `gcim/adapt_inputs.py::_commutator_arrays` | tiles of `_COMMUTATOR_TILE = 2**14` candidate pairs, `B_tile = (64W+128)b`, `B_coalesce(C) = (80W+128)C + 65536`, `W_j = P(W+1) + C(12W+16) + (2W+2)C ceil(log2 max(2,C))` | `src/nwqlib/algorithms/gcim/adapt_inputs.py` | Commutator construction tests bounded tiles of packed pairs, keeps only anticommuting products and merges all surviving products before it returns the kept rows of one pool member. The tile length is an engineering choice, not a scientific threshold. These are upper bounds for accounting, not exact elapsed-work counts or heap bounds. Revisit for another survivor layout, sort or tile schedule. Details in the note below the table. |
| `gcim/adapt_inputs.py::commutator_table`, the shared commutator table of quantum ADAPT | Work per member `J(2W + 40K + 2) + KJ h(J)` and for the final stage `KU h(U) + 2U + 2T`, with `h(n) = ceil(log2 max(2, n))`, against `max_products`. Bytes held for earlier members `16T' + (D + 8K)U'`, a member's key stage `(16W + 24K + 128)J + 65536` more, and the final stage `32T + (D + 16K + 24)U + 65536`, against `max_bytes` as "ADAPT commutators". Stored table `16T + 8KU + 8(M + 1)` bytes | `src/nwqlib/algorithms/gcim/adapt_inputs.py` | J kept rows of one member on W mask words, `K = ceil(q/32)` key words per label, T rows and U distinct labels in all, M members and `D = _LABEL_ENTRY_BYTES`. Each check precedes the stage it bounds. Revisit for another key layout, label numbering or remapping order. Details in the note below the table. |
| `_LABEL_ENTRY_BYTES` | 160 bytes per distinct label | `src/nwqlib/algorithms/gcim/adapt_inputs.py` | Allowance per distinct label of the Python dictionary that numbers the labels while the commutator table is built: the key, its integer identifier and the dictionary's entry and index slots. The dictionary used about 82 to 92 traced bytes per label on the H4 and H6 chains. Revisit for another numbering structure, such as an array hash table, or a CPython version whose dictionary or integer layout grows. Details in the note below the table. |
| `CommutatorTable.label_bytes` | `3q + 72` bytes per distinct label | `src/nwqlib/algorithms/gcim/adapt_inputs.py` | Decoding the U packed labels to Pauli strings for screening is checked as `table.nbytes + U(3q + 72)` against `max_bytes` ("ADAPT screening labels"): two (U, q) uint8 arrays of codes and letters, one CPython string of q ASCII characters, at most `56 + q` bytes, and its tuple slot. Revisit for another label decoding or string representation. |

**`gcim/fixed_basis.py::FixedGCIM`, `ADAPT` and `AdaptVerificationOptions` limits.** They bound derived counts, not CPU time, and establish no accuracy. The `max_products=None` default sets no product cap.

ADAPT residual and sector verification of the built circuits counts, for each decomposed k-qubit gate of the circuits it simulates, `1 + 4**k + 2**q * (2**k + 2)` operations on q qubits. Whether an explicit cap allows it depends on those circuits and the reference. For example, with an occupation reference, a residual check of any selection of up to eight spin-adapted generators at 8 qubits needs at most 91.1 million operations before the Hamiltonian action, which adds the shared Pauli action formula (`pauli_action_requirements`). Full-state checks at 20 to 25 qubits must stay an explicit choice.

**Fixed GCiM projected size law.** A sampled Plan adds `G*n+8L` logical basis and index bytes for its group description. ADAPT has no matrix-element settings in this formula. ADAPT checks both formulas, the work against `max_products`, for its largest basis of `2*max_selections` states at planning (`src/nwqlib/algorithms/gcim/adapt.py`), so a run that might stop at a smaller basis is still rejected when that largest solve does not fit. ADAPT checks both again before each projected analysis and each reanalysis with a new cutoff (`src/nwqlib/algorithms/gcim/adapt_acquisition.py::_matrix_from_observations`). The law gives no CPU/RSS guarantee.

**Classical FixedGCIM and ADAPT identity offset (`_mean_diagonal`, `_offset_free_requirements`, `_shifted_sparse`).** The code treats an exactly constant diagonal as its own mean, because the rounded sum of d quotients can miss it by a unit in the last place and leave rounding as a nonidentity part of H = cI. Dense row blocks are refilled in one buffer of at most n_s rows.

A Run creates its shifted canonical CSR/CSC payload once, shares its original pattern only when every diagonal is present, and counts that payload against the byte limit throughout later actions. ADAPT keeps it in the Run's context for every later action. The ADAPT per-query count includes the setup work conservatively. The docstrings of `_offset_free_requirements` and `_shifted_sparse` state the formulas.

**Exact FixedGCIM and ADAPT pair overlap allowance (`_exact_overlap_allowance`) and pair reduction (`pair_reducer.pair_work`, `pair_bytes`, `TILE = 1024`).** The work covers the attempted grouped pass, the ordered retry set aside for it, group construction and the two complex contractions. The bytes cover one action output and a finite mask, the larger of group construction and tile scratch, the grouping containers of `apply_terms` and the fixed heap allowance.

On CPython 3.12, with 64-bit flip keys and one group per term, tracemalloc measured these containers, a dict from each flip key to a list of member indices and a list of rotated complex coefficients. They took at most 254 bytes per term from 6 to 300,000 terms and at most 1,282 bytes in all for 1 to 5 terms (row Projected reduction workspace in [Readout allowances](#readout-allowances)), so the heap allowance covers the small-term excess. Fewer groups hold fewer lists and dict entries, so F does not enter the bytes. The strided branches are views. The saved state and the Plan's resident Pauli table are covered by their own checks.

The checks run at these points:

- FixedGCIM checks its summed pair work against an explicit `max_products` at preparation, before the first pair's backend work.
- ADAPT checks each matrix stage's new pair work against an explicit `max_products` before the stage's first query.
- Both check each point's workspace against `max_bytes` before the circuits run.

A tracemalloc measurement of a 12-qubit reduction with 1000 terms in about 900 flip groups stays below this bound (`tests/test_gcim_production.py`).

**ADAPT packed classical Pauli actions.** The single-column formula uses complex128 states and includes preprocessing, the grouped pass and a possible ordered retry. H0, generator and insertion rows are packed once per classical Plan. Let L0 count the nonidentity Hamiltonian rows and T_j the rows of generator j. For `R=L0+2 sum_j T_j` newly packed rows, their logical payload is 32R bytes, construction sets aside 64R beside other live storage, and packing counts R(q+4) pass units. Input tables and Python headers are checked separately.

**ADAPT classical action workspace.** C is 8ell for the default growth and 2(B+2ell) for bounded growth with at most B states. C counts the two chains of any legal pair point, which `Plan.resolve` and `prepare_experiment` accept beside the queries of the ADAPT iteration code itself, at most 4ell or about 2(B+1). A pair query holds two chains, at most C cached vectors and 12 working vectors. An energy query holds one chain, at most C-2ell cached vectors, the same working vectors and, for a chain of k<=ell generators, k forward states beyond the reference, which the cache count already holds, k tangents and 24k scalar bytes of its gradient.

Every classical Plan can run an energy query, with or without `optimize_every_m`, so planning checks `16(C+12)d+24ell` once against `max_bytes` before any query. No query repeats the check. The live-vector term already contains the action input/output vectors. The remaining shared allowance includes the finite mask, action metadata and maximum preprocessing/retry scratch.

Verification uses its own count of streamed live vectors and adds the action remainder for each applicable classical generator or residual-H action, along with saved arrays and Qiskit gate matrices where applicable.

**Sampled FixedGCIM groups and moments.** Groups use separate X/Y ancilla settings off diagonal and system-only measurements on a diagonal. The current whole-register construction has `c=n+1` shared classical bits, with an unused zero phase bit on diagonals. The generic CountBin JSON check sets aside `min(shots,2**c)` bins. Group analysis checks the sum of the decoded arrays cached on all observation chunks and the largest live moment workspace under its logical payload formula.

Physical-H variance includes the overlap–Hamiltonian sample-mean covariance of the designated overlap group. One-shot variances are unavailable. Only the pooled pair variances (`SampledPairVariance`) flag a negative raw estimate, in `variance_negative`, and they keep it unclipped. The sample-mean variances of a group (`GroupMoment`) are sums of products of two numbers of the same sign, so they cannot be negative in binary64, while its covariance keeps its sign. Binary64 moment fields require finite representable moments. The scalar-identity shortcut measures no pencil.

**Sampled FixedGCIM analysis admission.** For b trial states, n system qubits, `c=n+1` classical bits, `w=ceil(c/64)`, G nonempty QWC groups with sizes L_g, `L=sum_g L_g` and s shots per setting, put `m=min(s,2**c)`. Each group occurs K times, `K=b²` when both parts are measured and `K=b(b+1)/2` with real parts only, and the settings cover `P=b(b+1)/2` pairs. The one-table work is `W_g(m)=m[c+44+(4w+4)L_g]+L_g[(c-1)w+1]`.

The small records that pooling and pair assembly keep for each setting and pair are not counted. With `P≤b(b+1)/2` pairs they stay below the projected solve's 512b² bytes, and they approach the count arrays only when the bins are so few that the pass is small.

Planning checks W_plan against `max_analysis_work` and B_plan against `max_bytes` before choosing the circuit blocks. The common readout check enforces m on returned entries, including zero-count bins. The bound covers one execution per setting and conservatively includes the unused diagonal phase bit.

Each analysis pass checks, before decoding, the law of `grouped_pass_requirements` for its own set of C chunks with L_a terms and m_a bins:

```text
B=sum_a 8(w+1)m_a+max_a(112m_a+8L_a)+8T+(n+16)L+512b²+8oT
W=sum_a W_a(m_a)+L(n+1)+32b²+16b³+oT
```

Here `T=sum_a L_a`, and o=1 when the pass builds a second, oriented copy of every group moment, as ADAPT does. With one chunk of m bins per setting and o=0 this law gives the planning formulas. `FixedGCIM.plan` evaluates it with one (L_g, m) descriptor per group repeated for the K settings of the group (`copies=K`), so planning takes O(G) steps.

ADAPT checks the law against its `max_bytes` and `max_products` for every pass over its current basis, cached moments included. Before a matrix stage runs any circuit, ADAPT charges `min(s,2**c)` bins to each table not yet measured. Under `PencilSampling`, ADAPT checks the stage-budget form on the basis that its growth ended with, before the first pilot circuit.

The allowance covers the decoded arrays of the pass's chunks, one reduction workspace, the reduced group moments, the oriented copy when built, the labels and the projected solve. It is a logical model of these arrays and passes, not the process's resident memory, and it covers neither other passes nor the Run's history. ADAPT releases the cached moments of chains outside its current basis and active queries (`adapt_acquisition._keep_current`). Bytes are logical cached-array, workspace and scalar payloads, and work uses the counting convention of the group reducer's routine and passes. Saved JSON, Program records and grouping have separate checks. The scalar-identity shortcut has no grouped pass. The bound is conservative.

`max_analysis_work` sets no limit by default and applies when it is given. On the three-qubit fixture of `tests/test_gcim_production.py::test_grouped_analysis_is_admitted_before_setting_construction` (18 settings at 64 shots) it plans 21,696 units. On the 14-qubit fixture of `test_default_analysis_work_admits_a_fourteen_qubit_grouped_plan` in the same file, 80 random Pauli words (G = 60), three product states and 540 settings, it plans 154,104,240 units at 4,096 shots and 308,195,760 at 8,192, both above `10**8`.

Sampled FixedGCIM checks the projected solve and grouped analysis against `max_analysis_work`, and the QWC grouping against `max_bytes`. For basis size b, L nonidentity terms, n system qubits and s shots per setting, write `c=n+1`, `w=ceil(c/64)` and `m=min(s,2^c)`. The grouped-analysis work is:

```text
K{m[(c+44)G+(4w+4)L]+L[(c−1)w+1]}+Lc+32b²+16b³
```

Here G is the number of groups formed. Before grouping, planning checks the maximum of the projected-solve work and the G=1 analysis floor against the common limit. The later grouped-analysis check uses the group and table sizes that arise, so this floor does not predict a budget that will pass every subsequent stage (`src/nwqlib/algorithms/gcim/fixed_basis.py::FixedGCIM.plan`).

**Stage budget of `PencilSampling` analysis.** FixedGCIM and QFD know their basis at planning. ADAPT knows its final basis only when growth stops. Its planning requires `B >= 4m*` for the m* settings of the largest basis it can reach, `2*min(max_iterations, pool size)` states or `min(max_basis_size, max_iterations + 1)` with bounded growth, because B cannot change once growth has spent shots. The Run then checks the analysis for the m settings of the final basis, each table with `min(S, 2**(n+1))` bins on n system qubits, before the first pilot circuit. The check can refuse a budget whose actual allocation would fit.

**`gcim/adapt_verification.py::verify`.** The terms of the count are these:

- `B_states = 16d*max(F(l), 8*[residual]) + d`, or `B_sector + d` when larger for sector checks, with `F(0) = 3`, `F(1) = 5` and `F(l) = max(6, l+2)` full vectors for l selections (`_state_frontier`). The residual allowance of 8 vectors is an explicitly identified allowance, not a measured minimal peak.
- `B_sector = 16d*(1+[residual]) + 24d + B_S2` counts the Ritz state and a computed residual, both still held, the normalized copy and probabilities of `sector_expectations`, and `B_S2 = 16d + max(40d, B_ladder, 64d)` for `apply_spin_squared` (its index array and S_z diagonal, then the largest of its diagonal temporaries, the ladder product's own law and its final sum), which its own check also uses. The bit arrays of the diagonal are released before the ladder action, and the verification builds one ladder pair for its count, the action's count and the action.
- `16*4**k_max` covers the widest Qiskit gate matrix of the built circuit, from the gate count that gives the evolution work.
- `B_other` is the shared action remainder `max_A(B_A-32d)` of the ADAPT classical action workspace row, with the packed tables, on a classical Plan, or that of the H action when a quantum Plan requests residual verification.
- `B_saved` adds once the distinct arrays the saved Result already holds.

Python object headers, allocator overhead and Qiskit decomposition storage are excluded, and the reference synthesis keeps its own check.

**`gcim/adapt_inputs.py::_commutator_arrays`.** One running work total covers every pool member against `max_products`. The byte check includes what the shared commutator table already holds for the earlier members, the current surviving products and their sort and copy workspace.

**`gcim/adapt_inputs.py::commutator_table`, the shared commutator table of quantum ADAPT.** The final stage holds every member's row positions and coefficients together with the final arrays they are copied into, so it sets aside 32 bytes per row. On H4 and H6 hydrogen chains and two 33-qubit synthetic Plans, the traced allocation of every stage stayed within what its check set aside, at most 0.998 of it (Python 3.12.14, NumPy 2.5.2, macOS arm64). These are coarse allowances for memory checks, not heap bounds.

**`_LABEL_ENTRY_BYTES`.** Two-word labels add `8K` in the member stages and `16K` in the final stage. The value is an allowance for coarse memory checks, not a count of CPython objects.

## QFD

### QFD defaults and limits

Each reason starts with its kind. A heuristic value is chosen without a derivation, a derived count is given by a formula from the Plan, and a measured value is given with the environment in which it was measured. The step V, the operators A, A0 and B, the coefficient c_B and the matrices H and S are those of the [QFD guide](algorithms/qfd.md).

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| `qfd/method.py::QFD` workload limits | `max_basis_size=64`, `max_bytes=None` (the physical memory), `max_analysis_work=None`, `max_products=None` | `src/nwqlib/algorithms/qfd/method.py` | Heuristic. They are the values of the FixedGCIM limits of the same names ([GCiM work and byte limits](#gcim-work-and-byte-limits)), with no tuning of their own, because QFD measures and solves its matrices with the same pair circuits, grouped count analysis, exact pair reduction and projected solve as FixedGCIM. Details in the note below the table. Revisit together with the FixedGCIM limits, or when a QFD workload needs a larger basis, more settings or more classical work. |
| `QFD.overlap_cutoff` | 1e-12, strict: overlap eigenvalues above it are kept | `src/nwqlib/algorithms/qfd/method.py` | Heuristic. It is the numerical null-space convention of `FixedGCIM.overlap_cutoff` and `ADAPT.overlap_cutoff` ([Projected eigensolver](#projected-eigensolver)), with no recorded derivation and no allowance for sampling noise. `result.analyze(overlap_cutoff=...)` solves the same matrix elements at another cutoff without new measurement. Revisit with the GCiM overlap cutoff, or when an error analysis of the sampled QFD overlap matrix gives a cutoff. |
| `QFD.formula_order` / `QFD.steps_per_time_step` | 2 (`formula_order`) and 1 (`steps_per_time_step`) | `src/nwqlib/algorithms/qfd/method.py` | Heuristic. They are defaults with no recorded derivation or tuning. With `time_step` they define V and therefore the trial space, and neither is an accuracy parameter. Details in the note below the table. Revisit when a QFD workload chooses its schedule for a scientific purpose, or when an error bound of V is evaluated. |
| `qfd/chemistry.py::chemistry_evolution_terms`, `evolution_coefficient_cutoff` | 0.0 hartree | `src/nwqlib/algorithms/qfd/chemistry.py` | Heuristic. It is an untuned default that removes only exact zeros, so B keeps every nonzero projected coefficient. Details in the note below the table. Revisit only with a measured reason to remove small generator terms. |
| Fermionic block checks (`_BLOCK_ROWS = 16`) | at most 16 distinct Pauli words per block and at most 120 pair tests of their commutation | `src/nwqlib/algorithms/qfd/construction.py` | Derived count, not tunable. Each monomial of a supported block has at most 4 ladder operators, and under Jordan–Wigner a monomial and its adjoint map to the same at most 2**4 = 16 Pauli words, so a block has at most 16 words and 16 · 15/2 = 120 pairs. Details in the note below the table. Revisit only when a block family with more ladder operators is supported. |
| `evolution_terms` table bound | at most `1 + 2 sum_t 2**len(t)` rows over the ladder strings t of B, checked against `max_bytes` with the Pauli-table conversion formula | `src/nwqlib/algorithms/qfd/method.py::QFD.plan` | Derived count, an upper bound. A string of k ladder operators and its adjoint map to at most 2**k Pauli words each, and the identity adds one row, so this bounds the rows of B's table and the factors of one pass over the blocks before any word is formed. Details in the note below the table. Revisit when the fermionic input format or its Pauli mapping changes. |

**`qfd/method.py::QFD` workload limits.** Each limit is checked before the expansion it bounds. The limits bound derived counts, not CPU time or process memory, and establish no accuracy.

**`QFD.formula_order` and `QFD.steps_per_time_step`.** The library does not evaluate the distance of V from `exp(-i tau A0)`, and changing either gives another basis.

**`evolution_coefficient_cutoff`.** The cutoff is compared with the magnitude of each projected coefficient, which includes the factor 1/2 of the two-body terms. It removes a pair of distinct adjoint monomials whole and a self-adjoint monomial once. The scalar term is never removed.

A nonzero value can change B, its block schedule, V and so the trial basis, but removing a term need not change the represented V or the basis. Removing number or density contributions can change the identity coefficient c_B of B, although several removed contributions can cancel in c_B. The target stays A, so H and S are still formed for A, but in a changed basis their entries and the Ritz values need not stay the same.

**Fermionic block checks.** 120 is an upper bound per block, not the number of tests that every block runs.

**`evolution_terms` table bound.** The bound counts a possible identity row and the mapped occurrences across blocks. It is not a runtime, a count of native circuit operations or the number of factors after all r repetitions.

## QSCI

### QSCI selection tolerances and limits

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| `QSCI.caps` default | `(32, 64, 128, 256, 512)` | `src/nwqlib/algorithms/qsci/method.py` | The caps are an engineering schedule, not a convergence criterion. With doubling caps, `QSCIResult.curve` reports the projected energy at several basis sizes, so its change with dimension can be read. Details in the note below the table. Revisit when a workload needs another schedule as its default. |
| Guided QSCI measurement groups | Up to 320 groups, 4 circuits per group | `src/nwqlib/algorithms/qsci/guided.py` | The fixed design samples double excitations alone, a window sweep and two disjoint sets of Hamiltonian-guided exchanges. The group limit sets a compilation and sampling budget. Fewer than 1,280 shots reduce the number of groups so every circuit can be measured. Revisit for a different allocation of shots across preparations. |
| Orbital relaxation | Two BFGS passes, gradient tolerances of 1e-7 then 1e-8 hartree per radian, at most 100 iterations each | `src/nwqlib/algorithms/qsci/orbitals.py` | Bounds the effort spent optimizing the reference determinant. The lowest finite endpoint competes with the initial determinant. Revisit when orbital optimization limits accuracy or planning time. |
| Orbital exchange windows | Round up two thirds of each of the occupied and virtual sets | `src/nwqlib/algorithms/qsci/orbitals.py` | Limits the length of the two alternating sweeps. The second window includes orbitals omitted by the first. Revisit when changing the circuit-depth budget. |
| Measured-space core limit | last cap at most 512 | `src/nwqlib/algorithms/qsci/method.py` (`QSCI._schedule`) | `solver="measured_space"` corrects the vector of a nested core of at most 512 determinants over all measured candidates. The correction was compared with independent reference calculations only for cores of at most 512 determinants, and a larger core changes the correction rather than refining it. Revisit with a comparison at another core size. |
| Frontier enrichment | At most the last requested core cap of additional determinants (at most 512) | `src/nwqlib/algorithms/qsci/kernels.py` (`enrich_frontier`) | Reusing the selected core cap limits the final dense Ritz matrix to at most 513 directions. The measured-space state takes one direction regardless of its determinant count. The cutoff limits work and carries no energy-error guarantee. Revisit if larger trials justify their cost. |
| `SPIN_EXCHANGE_TOL_HARTREE` | 1e-9 hartree | `src/nwqlib/algorithms/qsci/selection.py` | Largest change of a coefficient of the normal-ordered H, which is the same for every written order of its strings, under the exchange of alpha and beta orbitals at which `spin_partners="if_verified"` adds partners, converted with the value of one hartree in the Problem's unit. It is an absolute engineering tolerance, above the rounding of integrals given in hartree and small against the energy gains that decide the selection. Details in the note below the table. Revisit for inputs whose stated rounding exceeds it. |
| `RESIDUAL_TOL_HARTREE` | 1e-4 hartree | `src/nwqlib/algorithms/qsci/selection.py` | Residual norm within the measured candidates at which the measured-space correction stops, converted to the Problem's unit. It is an engineering stopping value, not a bound on the energy error. Revisit with a qualified stopping rule. |
| `SKEW_TOL_HARTREE` | 2e-9 hartree | `src/nwqlib/algorithms/qsci/selection.py` | Absolute limit, converted to the Problem's unit, on the largest entry of the projected matrix minus its adjoint. A departure can reflect coefficient skew or roundoff. The measured correction checks its projected matrix. Frontier enrichment checks the block on added determinants and the two orientations of their cross couplings to the measured state before taking the Hermitian part. Revisit if the projected solve or its numerical scale changes. |
| Residue pair block | 65,536 unordered pair visits | `src/nwqlib/algorithms/qsci/residue.py` (`PAIR_BLOCK`) | Limits the temporary arrays for evaluating a group of shared residues. Each block uses the same Slater–Condon formula per pair. Revisit when profiling pair evaluation on larger measured spaces. |
| Measured-space rounds and independence | at most 4 rounds, a new direction kept above 1e-10 of its unit norm after orthogonalization | `src/nwqlib/algorithms/qsci/kernels.py` (`measured_space`) | These are engineering limits of the correction, not convergence criteria. Each round adds at most three directions, so the search space has at most 13 columns and its storage grows as 13 times the number of candidates. Revisit with a qualified change of the correction. |
| `TILE` | 48 sources | `src/nwqlib/algorithms/qsci/kernels.py` | Number of determinants whose connections one pass generates. The order in which contributions reach a matrix entry or residual changes the result at the rounding level. 48 keeps results bit-identical to the reference calculations that QSCI was compared with. The value is a fixed summation order, not a capacity setting. Revisit only when a rounding-level change of the results is acceptable. |
| `_PASS_BYTES`, `_WIDE_PASS_BYTES` | 40 (`_PASS_BYTES`) and 160 (`_WIDE_PASS_BYTES`) bytes per element | `src/nwqlib/algorithms/qsci/kernels.py` | Coarse bytes per element of one connection pass, for uint64 labels and for labels wider than 64 modes held as Python integers, checked against `max_bytes` before the pass. They are allowances for coarse memory checks. Revisit when the pass layout changes. |
| `EXCHANGE_ANGLE` | pi/3 | `src/nwqlib/algorithms/qsci/quartets.py` | XX+YY angle of one exchange of the two-window preparations. On the states with one electron in the pair it acts as `cos(pi/6) I - i sin(pi/6) X`, so it moves the electron with probability 1/4 and keeps each spin's electron number. Designs are read as given and never optimized. Revisit only with a new design. |

**`QSCI.caps` default.** The last cap is the largest core that the measured-space correction accepts. When no coupled candidate can reach a requested cap, the dimension reached is kept for that cap.

**`SPIN_EXCHANGE_TOL_HARTREE`.** This tolerance is numerical evidence for the input rather than a proof of the symmetry. Without a hartree value only exact invariance adds partners.

## QHD

<a id="safety-factors-and-workflow-defaults"></a>

### QHD Method and refinement defaults

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| QHD Method defaults | `num_grid_points=2`, `num_steps=1`, `total_time=1`, `schedule=QuadraticSchedule(gamma=0.3)`, `coefficient_rule="midpoint"`, `trotter_order=2`, `boundary="dirichlet"`, `encoding="one_hot"`, `initial_state=KineticGroundState()`, `init_prep="structured"`, `kinetic_model="finite_difference"`, `binary_synthesis=BinarySynthesis()` (`min_cx` for both diagonals, `relabel`, exact QFT), `theory_flavor="schrodinger"` | `src/nwqlib/algorithms/qhd/method.py`, `src/nwqlib/algorithms/qhd/schedules.py`, `src/nwqlib/algorithms/qhd/initial_state.py`, `src/nwqlib/algorithms/qhd/binary.py` | The smallest valid grid and step count with unit time, so a default solve uses two qubits per variable. Apart from the initial state, none of these defaults is an accuracy choice, and scientific use sets them explicitly. Details in the note below the table. Revisit them when a default workload is chosen for a scientific purpose. |
| QHD `schrodinger_infidelity_tolerance` / `ir_product_infidelity_tolerance` | 0.1 (`schrodinger_infidelity_tolerance`) and 1e-9 (`ir_product_infidelity_tolerance`) | `src/nwqlib/algorithms/qhd/records.py` | Explicit state-comparison criteria that the caller sets. They give no automatic reference or process guarantee. Details in the note below the table. Revisit with the intended state/schedule and numerical accuracy. |
| `qhd/records.py::QHDVerification` tolerances | objective gap `1e-12`, Schrodinger infidelity `0.1`, IR product infidelity `1e-9`, minimum `0` | `src/nwqlib/algorithms/qhd/records.py` | These thresholds define comparison decisions and evaluated success mass. Details in the note below the table. Revisit against the requested physical comparison and discretization. |
| `rotation_threshold` default | 0 radians | `src/nwqlib/algorithms/qhd/validation.py::DEFAULT_ROTATION_THRESHOLD` | Preserves every computed nonzero angle independently of objective or time scale. Explicit positive thresholds are approximation choices, and the raw dropped angles are recorded. Revisit only with a declared physical error allocation. |
| QHD grid admission | spacing h finite and positive, `h*h` and `h**2` normal, `(4 h) h` finite and `0.25/(h*h)` normal, and binary64 coordinates finite and strictly increasing, the periodic grid from `lower` to below `upper`, the interior grid strictly inside, the endpoint grid from `lower` | `src/nwqlib/algorithms/qhd/grid.py::OneHotGrid.__post_init__` | The conditions are derived, not tuned. The code that uses the grid computes the kinetic coefficients `1/(h*h)`, `-0.5/(h*h)`, `-w/(4.0*h*h)` and `1/h**2` in binary64. Details in the note below the table. Revisit if the kinetic coefficients or coordinates move to another precision. |
| Box refinement defaults | `max_levels=3`, `mass_threshold=0.99`, `max_no_improve=2`, `point_rule="most_probable"`, `box_rule="centered"` | `src/nwqlib/algorithms/qhd/refinement_records.py::BoxRefinement` | Reason in the note below the table. Revisit the threshold after comparing thresholds on the problems of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1). |
| Box refinement scaling and potential_gain | `scaling="search_model"`, `potential_gain=None`, which selects `DEFAULT_POTENTIAL_GAIN` = 8 for the search model | `src/nwqlib/algorithms/qhd/refinement_records.py::BoxRefinement`, `BoxRefinement.gain` | The search model uses the same form of unit-grid kinetic operator and level-normalized potential and is invariant under translations, positive coordinate rescalings and additive constants of the objective (`refinement._level_problem`). Details in the note below the table. |
| Box refinement width floor | each rounded midpoint of two adjacent grid coordinates strictly between them, and the first and last strictly inside the faces | `src/nwqlib/algorithms/qhd/refinement.py::_resolved` | The floor is derived, not tuned. On a resolved side every grid point has its own binary64 coordinate, and the next box is not empty (`_next_box`). Details in the note below the table. Revisit if coordinates move to another precision. |
| Box refinement resolution threshold | a positive exact sum of the support-table ranges at most `sum_S ulp(max_i abs(T_S(i)))` stops the level as `unresolved_objective`, a zero sum as `flat_objective` | `src/nwqlib/algorithms/qhd/refinement.py::_resolution_stop` | The threshold is a resolution rule, not a proof of flatness. When the variation is at most one unit in the last place of each table's largest value, it cannot be told from evaluation error, and dividing by E would turn it into a potential of order one. Details in the note below the table. Revisit if table values move to another precision, or if an evaluation-error bound for the table expressions becomes available. |
| Box refinement numerically unresolved level | `4 u conditioning >= 1`, `UNRESOLVED_ROUNDING_SCALE` = 1 with u = 2**-53, compared exactly on the recorded `table_magnitude` and `energy_scale` | `src/nwqlib/algorithms/qhd/refinement_records.py::RefinementLevel.numerically_unresolved` | The value is the scale at which the documented estimate of a level's table rounding relative to its recorded objective, about `4 u kappa conditioning`, covers the whole range `[0, kappa]` of the search-model potential, or the whole objective variation of a physical level, so the potential can be entirely rounding. Details in the note below the table. Revisit with an outward-rounded table evaluation that could give a bound. |
| Box refinement stall split | `stall_split="none"`, `max_splits=1` | `src/nwqlib/algorithms/qhd/refinement_records.py::BoxRefinement` | Reason in the note below the table. Revisit after comparing the split on the paper problems. |
| Box refinement level initial state | `level_initial_state="configured"`, `level_gaussian_width=None`, which selects `DEFAULT_LEVEL_GAUSSIAN_WIDTH` = 1/6 with `"best_point_gaussian"` | `src/nwqlib/algorithms/qhd/refinement_records.py::BoxRefinement`, `DEFAULT_LEVEL_GAUSSIAN_WIDTH` | A Gaussian at the best point so far carries its location into the next box but adds momentum components that the kinetic ground state does not have. Details in the note below the table. Revisit with a comparison of widths or problem classes that shows when the Gaussian helps. |
| QHD selected region coverage confidence | total run failure probability alpha = 0.05, half for each method | `src/nwqlib/algorithms/qhd/_coverage.py::DEFAULT_FAILURE_PROBABILITY` | The conventional default of `print(result)` and `report`, a chosen value and not a derived one, fixed before inspecting the counts. Details in the note below the table. Revisit if the sampling model changes. |
| Box refinement split confidence | false-valley allowance alpha = 0.01 per refinement | `src/nwqlib/algorithms/qhd/refinement.py::_FALSE_VALLEY_ALLOWANCE` | The allowance is a confidence policy, not a derived number. A smaller alpha declines more real valleys at a given shot count. Details in the note below the table. Revisit if sampled splits are compared on the paper problems. |
| Box refinement improvement test | strict decrease of the best relative objective F - C | `src/nwqlib/algorithms/qhd/refinement.py::refine_box` | C is one exact constant for the whole refinement, the constant term of the first level's decomposition (`refinement._tabulated_objective`), so a large additive constant of F cannot round the objective's variation out of the comparison when every coefficient of F is an exact SymPy number. Details in the note below the table. |
| QHD number-projector lowering costs | structured provider minimum of the Qiskit phase-diagonal construction and multi-controlled-phase CX formulas | `src/nwqlib/subroutines/hamiltonian_evolution/pauli_evolution.py` | Circuit-free routing chooses the exact provider and computes the cost of the same circuit, with its nonzero angles, that the provider builds. Exact-zero projector blocks are omitted before routing and cost zero, independently of the rotation threshold. A direct structured diagonal-provider call with angle zero emits no gate. Tests check the literal costs and the equality with transpiled counts beyond support 3. |

**QHD Method defaults.** The Dirichlet boundary is the one that allows K = 2 with the default one-hot encoding, because the one-hot periodic grid needs an even K of at least 4 (`method.QHD._periodic_grid`). The one-hot encoding is the established circuit. The finite-difference kinetic model is the one that every route applies (`method.QHD._kinetic_route`), and the Schrodinger evaluation (`theory_flavor="schrodinger"`) has no splitting error.

Gamma 0.3 is the illustrative schedule of the QHD guide. Any positive gamma makes the kinetic-to-potential weight ratio decay to zero, as [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1) require after their Eq. (1).

The midpoint rule stays the default because a convergence check of a fixed model, with the quadratic schedule and both cubic schedules at s = 1, found both rules second order with errors within 1% of each other, and the midpoint rule needs no interval integrals. The check evolved the one-dimensional two-mode cosine of [Liu et al. (2026)](https://arxiv.org/abs/2607.16996v1) on an eight-point periodic grid from the kinetic ground state to T = 1, with the split-step evaluation (`theory_flavor="split_step"`) at 64, 128 and 256 steps against an adaptive DOP853 solution (Python 3.12.14, NumPy 2.5.2 and SciPy 1.18.1 on macOS arm64). Revisit the coefficient rule after a check at small s, where the rules differ most.

`CubicSchedule` and `ShiftedCubicSchedule` have no default s, because s is a model parameter that the caller chooses.

The initial state is the ground state of the kinetic term, whose weight relative to the potential, a(t)/b(t), is largest at t = 0 and decays afterwards. On a Dirichlet grid it has no excited kinetic component, whose phase would depend on the step count ([Initial states and preparation](algorithms/qhd.md#initial-states-and-preparation) in the QHD guide). Under the quadratic schedule both terms are present at t = 0, so it is not an eigenstate of H(0) and gives no adiabatic guarantee. On the periodic grid it equals the uniform state.

`init_prep="structured"` emits each encoding's own structured construction under that one option value, one H per qubit on the binary encoding. On the one-hot encoding over the Dirichlet grids, the kinetic ground state costs the same `3(K - 1)` CX per variable as the uniform state, because both have full positive support.

The kinetic ground state gave the smallest best-point distance in all six standalone refinement runs with the most probable point (double well, anisotropic quadratic and Ackley, each with gains 1 and 8, at most ten levels) and a much better refined constrained Rastrigin point (distance 0.0013 against 0.034 under `most_probable`, three levels per augmented-Lagrangian round). This comparison with `UniformState()` used two-variable Dirichlet interior grids, the classical Schrodinger model, the quadratic schedule with gamma 0.3, midpoint weights, T = 10, 200 steps and exact readout.

The kinetic ground state is not better everywhere. The refined `most_probable` run on a mixed-scale problem took 5 rounds instead of 3, and the unrefined `mode_or_mean` run on the unit disk ended farther from the optimum (distance 0.023 against 0.00079). The split-step evaluation with 3,200 steps gave the same refined constrained Rastrigin distances, so the Schrodinger and split-step evaluations share the default.

These runs were made with Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1 and SymPy 1.14.0 on macOS arm64, and the QHD guide lists their remaining settings in [Measured evidence](algorithms/qhd.md#measured-evidence). Revisit the initial state if a comparison at resolved step counts on another problem class favors a different start. `UniformState()`, the start of Algorithm 1, step 3, of [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1), stays an explicit option.

The binary synthesis defaults are exact. `min_cx` takes the cheaper of two exact syntheses per table, `relabel` saves the swap layers without changing the operator, and the QFT keeps every controlled phase.

**`schrodinger_infidelity_tolerance` and `ir_product_infidelity_tolerance`.** The binary IR floating-point budget describes state operations on computed phase arrays and the kept QFT angles. Its first-order arithmetic model excludes phase-array formation and the discrepancy between a reconstructed Walsh array and the exact action of the recorded rotations. The phase-acceptance allowance of the kept state includes `R_W`, but `R_W` is not propagated into IR readout accuracy, the mode tie window (the largest deficit from the maximum computed probability at which a grid point still ties for most probable) or verification uncertainty.

**`QHDVerification` tolerances.** The default comparison tolerances are `1e-12` for an objective difference, `0.1` for Schrodinger infidelity and `1e-9` for IR-product infidelity. The default `minimum_tolerance=0.0` counts equality of evaluated binary64 objective values. The thresholds do not certify exact objective values or equality between the computed and mathematical feasible sets.

**QHD grid admission.** An overflowing denominator makes a coefficient zero, an underflowing `h*h` divides by zero, and a subnormal value keeps fewer than 53 significant bits. The range is about 1.5e-154 <= h <= 3.3e153.

Strict increase rejects duplicate encoded points, as on `[1e16, 1e16 + 4)` with K = 4. The endpoint grid's last coordinate is not required to equal `upper`, which rounding misses for many ordinary boxes, for example `[-1, 1]` with K = 50. The coordinate pass streams K values per variable and is counted with the `d K` initial-state work.

**Box refinement defaults.** Three levels is the default of the refinement prototype written by the authors of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1). The threshold 0.99 per axis is the eta of that paper's Sec. V (the scripts of its constrained experiment use 0.9999). Two levels without improvement is the setting of the paper's experiment scripts.

In exact arithmetic, marginal probabilities of at least 0.99 give the joint box at least `max(0, 1 - d/100)` of the probability of the level's valid outcomes (`refinement._joint_mass_bound`). With counts these are empirical probabilities conditional on a valid outcome, not a bound for the underlying distribution.

The centered rule lets each kept grid point represent the cell centered on it. On the interior Dirichlet grid the first point lies at a + h, so the left-endpoint cells of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Eq. (14), would move the lower bound inward even when the interval starts at the first point.

The most probable point is the candidate rule stated in Sec. V of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), the default for exact and sampled readout alike, and it keeps a point that the computed distribution defines. The comparison with `best_observed` gave these results:

- With the default kinetic initial state, the most probable point matched `best_observed` on exact refined constrained Rastrigin and on the standalone double-well and Ackley comparisons. On sampled refined constrained Rastrigin it tied twice and gave a better point once in three seeds.
- With the uniform initial state, `best_observed` gave better points on refined constrained Rastrigin and on sampled standalone Ackley, so it stays an explicit option.

These comparisons were made in the environment that the `refinement` module docstring states, with classical Schrodinger evolution over T = 10 in 200 steps and `max_work = max_bytes = 10**10` per solve. The standalone runs used the problems and grids of the scaling comparison in the note on Box refinement scaling and potential_gain, gain 8, at most ten levels and `max_no_improve=2`. Each augmented-Lagrangian round on constrained Rastrigin refined at most three levels at gain 8 with `max_no_improve=2`, for at most 15 rounds from penalty 1 at normalized tolerance 1e-6. Sampled runs drew 256 outcomes per level from each computed distribution (seeds 7, 19 and 43) by composing one-level classical solves, since classical execution takes no shots.

Within a level, `best_observed` chooses the least evaluated value of the objective that level solved. A refined round chooses the completed level with the least recorded relative `L_k` value, with earlier levels winning exact ties. The refinement boxes still depend on the distribution. The comparison used the classical Schrodinger model on two-variable problems and does not establish that either rule is better in general.

**Box refinement scaling and potential_gain.** The physical model solves the original objective and has no gain, so it rejects an explicit `potential_gain`.

The physical model stopped with an unchanged box after 7 levels on the double well of the QHD guide with K = 12 and after 3 on the anisotropic quadratic `(x - 3/10)**2 + (y - 2/5)**2 + x y/2` on `[0, 1] x [-1/2, 3/2]` with K = 12, where the search model kept shrinking for ten levels. On the two-variable Ackley function of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Eq. (16), on `[-5, 5]**2` with K = 32, both reached ten levels, and the physical model ended closer to the minimizer than the search model with gain 1 and farther than with gain 8.

This comparison used two-variable Dirichlet interior grids with the classical Schrodinger model, T = 10, 200 steps, the quadratic schedule with gamma = 0.3, the uniform initial state, threshold 0.99, the most probable point, `max_levels=10`, `max_no_improve=10` and `max_work = max_bytes = 10**10` (seed 7, Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1 and SymPy 1.14.0 on macOS arm64).

No gain is best for every problem (`refinement._level_problem` shows why kappa has no monotone effect). With the kinetic initial state and otherwise the same settings, gain 8 gave a smaller best-point distance than gain 1 after ten levels on all three standalone problems:

- double well 5.0e-6 against 2.2e-4,
- anisotropic quadratic 3.0e-6 against 3.9e-4,
- Ackley 3.0e-8 against 1.4e-5.

Its evolution work was 8 to 13 percent higher in the uniform-start runs. With `best_observed` and the uniform initial state, gain 1 did better on the exact-readout double well (0.00112 against 0.00360) and on one of three sampled Ackley seeds, so both controls stay configurable. The sampled runs, in the same environment, used `max_no_improve=2` and drew 256 outcomes per level from each computed distribution (seeds 7, 19 and 43) by composing one-level classical solves.

Search refinement uses a fixed unit-grid kinetic operator and a level-dependent normalized potential. Its Hamiltonian has the form `a(t) T_u + kappa b(t) (F-c)/E`. The levels share this form, but their sampled potentials can differ. Physical refinement keeps physical coordinates, so shrinking a box can increase the kinetic scale through the inverse square of the grid spacing.

The step count must resolve both the kinetic and potential evolution. A larger gain can increase potential phases and product-formula error, so the default gain does not establish that a chosen step count is adequate. The gain-8 convergence evidence uses classical Schrodinger evolution. For a circuit-product comparison, also check the product approximation and the numerical-reference limitations of `ir_product`. Only gains 1 and 8 were compared, and the comparison makes no claim for other schedules, dimensions or problem classes.

The minimizer of the two-variable Ackley function in these comparisons is the binary64 point (0.961528396769231, 0.3696594771697266) of `examples/generators/qhd_scientific.py`. Sec. VI.A of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1) reports this seed-123 shift as x* ≈ (0.962, 0.370). The point is the fourth of the successive `uniform(-1, 1, size=2)` draws from `numpy.random.RandomState(123)` that the authors' experiment script makes, one per test function, the Ackley draw after those of the quadratic, Rosenbrock and Rastrigin functions. The paper does not link this script.

**Box refinement width floor.** A side of n grid intervals reaches the floor at a width of the order of `n ulp(M)`, with M the largest coordinate magnitude. The floor keeps coordinates distinct, not objective values.

**Box refinement resolution threshold.** A varying function can stop, such as `exp(2**-52 x)` on the grid `{0, 1}`, and a level whose evaluation error exceeds the threshold passes, so `RefinementLevel.conditioning` is reported, not bounded. For normal values the threshold is at most `2 u sum_S max abs(T_S)` with u = 2**-53.

**Box refinement numerically unresolved level.** `RefinementLevel.numerically_unresolved` is a scale diagnostic from recorded fields, not an error bound in either direction. It neither stops a level nor changes the selection.

On four unit grid points with the binary encoding, `exp(x/2**51)` has `conditioning` 2.25e15 and `4 u conditioning` just above 1. Its solved potential differs from the recorded objective, evaluated at 60 digits, by a quarter of kappa, with a tie the objective does not have. `exp(x/2**49)` has `4 u conditioning` about 0.33 and is not marked, although its solved potential differs by about 4 percent of kappa. So the value marks the scale at which the estimate leaves nothing of the potential, not a level below which the potential is accurate.

**Box refinement stall split.** A split gives up the discarded region's probability on the evidence of two objective values, and a narrow, deep minimum in that region can reverse their ranking, as can a broad basin when the distribution is spread out and each side's most probable point lies far from its minimum (`refinement._stall_split`), so the default keeps the `box_unchanged` stop. A budget of one split allows one such discard per refinement. The double-well example in the docstring of `refinement._stall_split` made one split under budgets 1 and 3 and lowered the best-point error from 0.0826 to 0.0108 in ten levels (in the environment and with the seed that the `refinement` module docstring states).

**Box refinement level initial state.** The Gaussian at the best point and the kinetic ground state at every level compared as follows:

- On `(x - 3/10)**2` over `[0, 1]` with K = 16, the Gaussian ended at best-point error 0.00668 against 0.0534 for the kinetic ground state at every level (split-step evaluation, T = 1, the quadratic schedule with gamma 0.3, gain 8, `max_levels=6` and `max_no_improve=6`). With the default `max_no_improve=2` it stopped after three levels at 0.112.
- On the gain-1 double well of the QHD guide with K = 12, T = 10, 200 steps, a uniform first level and `max_levels = max_no_improve = 10`, the Gaussian stopped at 0.116 against 0.0062 for the uniform and 0.00022 for the kinetic start at every level. After a kinetic first level it reached 0.00137.

The kinetic start at every level gave the smallest error in all six cases of that two-variable comparison, with either first level for the Gaussians (`refinement._best_point_gaussian`), so the default keeps `QHD.initial_state`. These runs were made with seed 7, Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1 and SymPy 1.14.0 on macOS arm64.

The width is a fraction of each side of the level box, the unit-coordinate width of the search model. 1/6 is the only width compared, a tested value and not an optimum.

**QHD selected region coverage confidence.** Standalone refinement uses H = max_levels, and the augmented-Lagrangian layer uses H = max_iterations * max_levels. The Hoeffding bound covers all candidate marginal intervals, and the Clopper–Pearson (CP) bound covers all candidate joint boxes. The report chooses the larger available lower bound. Each concerns the level's backend-sampled distribution conditioned on valid decoding. When CP is unavailable, the Hoeffding bound keeps its original half of the budget.

`result.report(failure_probability=alpha)` uses the user's alpha, fixed before inspecting the counts. `failure_probability=None` omits the statistical report. The derivation of the bounds and their binary64 evaluation limits are in [Proposition 49](mathematics.md#r49).

**Box refinement split confidence.** With counts, a valley is accepted for a stall split only when the smaller flanking peak's count exceeds the valley's by more than `sqrt(2 N log(2 H d K/alpha))`, where N is the number of valid shots, H is `max_levels`, d is the number of variables and K is the number of grid points. By Hoeffding's inequality for each cell's empirical probability ([Hoeffding (1963)](https://doi.org/10.1080/01621459.1963.10500830), Theorem 1, Eq. (2.3), p. 15, with the lower tail of Eq. (1.4), p. 13) and a union bound over cells and levels, this test keeps the probability of accepting any valley that sampling cannot resolve at most alpha within one refinement for independent shots (`refinement._valley_admission`).

The statement concerns the distribution that the backend samples, so correlated shots, drift between pooled batches or a systematic device error against the ideal model need a different claim. In the augmented-Lagrangian layer each of R rounds runs its own refinement, so over the run the union bound gives at most R alpha. A split discards probability, so an unresolved sampled valley must not cause one.

**Box refinement improvement test.** A binary64 `Float` coefficient makes SymPy round each constant term at the size of that constant before the subtraction. Exact comparison replaces this relative threshold of the experiment scripts of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1):

```text
(best - current)/max(abs(best), 1e-30) > 1e-16
```

For `abs(best) >= 1e-30` the two agree, because adjacent binary64 numbers differ by a relative `2**-52/(2 - 2**-52)`, about 1.11e-16, or more.

### QHD augmented-Lagrangian defaults

The fields belong to `src/nwqlib/algorithms/qhd/constrained_records.py::AugmentedLagrangian` unless another site is named. Tolerances, penalty tests and multiplier bounds act on normalized quantities ([Constrained problems](algorithms/qhd.md#constrained-problems) in the QHD guide). Revisit the rows marked "Study" when a study on the released QHD model compares these choices on problems with known references.

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| `initial_penalty`, `penalty_growth`, `max_penalty`, `max_iterations` | `initial_penalty` 1, `penalty_growth` 2, `max_penalty` 1e9, `max_iterations` 15 | `src/nwqlib/algorithms/qhd/constrained_records.py` | The values are from [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Sec. VI.B (the authors' prototype stops after 10 rounds and has no penalty cap). Study. |
| `reduction_ratio` | 0.25 | `src/nwqlib/algorithms/qhd/constrained_records.py` | The value is from the prototype code of the authors of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1). [Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365), Algorithm 4.1, only require 0 < tau < 1. Study. |
| `objective_scale`, `equality_scales`, `inequality_scales` | 1 for every scale | `src/nwqlib/algorithms/qhd/constrained_records.py` | The default assumes a dimensionless problem. A problem with mixed units needs caller scales. Automatic gradient scaling, such as Eq. (10.5) of [Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365), is not implemented. |
| `DEFAULT_INEQUALITY_FEASIBILITY_TOLERANCE`, the value of `feasibility_tolerance=None` | 1e-9 with inequalities only, none with an equality | `src/nwqlib/algorithms/qhd/constrained_records.py` | It is the constraint tolerance of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Sec. VI.B. It classifies the normalized residual of a returned point and claims no accuracy of the solution. Details in the note below the table. Revisit if a problem class with the default point rule stops at different points under 1e-9 and 1e-6. |
| `complementarity_tolerance=None` | The resolved feasibility tolerance | `src/nwqlib/algorithms/qhd/constrained_records.py` | Eqs. (10.7) and (10.8) of [Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365) share one tolerance. |
| `multiplier_bounds=None` | No safeguard, stated in the result | `src/nwqlib/algorithms/qhd/constrained_records.py` | [Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365) give no bounds valid for every problem. Details in the note below the table. |
| `equality_multipliers`, `inequality_multipliers` | Zeros | `src/nwqlib/algorithms/qhd/constrained_records.py` | The value is from the prototype code of the authors of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1). Algorithm 4.1 of [Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365) starts the multipliers inside the safeguard, so a run rejects `equality_multipliers=None` for a problem with equalities when the equality interval of `multiplier_bounds` excludes zero. |
| `absorb_bounds` | False | `src/nwqlib/algorithms/qhd/constrained_records.py` | Absorption changes the grid and the dynamics, and only the endpoint grid can represent an optimum on an absorbed boundary. |
| `stationarity` | False | `src/nwqlib/algorithms/qhd/constrained_records.py` | The diagnostic differentiates f, h and g, counted as layer work, and does not enter the default feasibility-and-complementarity stopping rule. Details in the note below the table. |
| `inequality_form` | `phr` | `src/nwqlib/algorithms/qhd/constrained_records.py` | The Powell–Hestenes–Rockafellar (PHR) form for every kept inequality. A comparison of the three forms kept this default because the automatic rule has no solution-quality criterion ([QHD guide](algorithms/qhd.md#slack-variables-for-inequality-constraints)). Details in the note below the table. Revisit when a restricted class has the quality evidence that the item "Narrower eligibility for a quantum automatic default" of [QHD augmented-Lagrangian layer and box refinement](ROADMAP.md#qhd-augmented-lagrangian-layer-and-box-refinement) names. |
| `inner_point` | `most_probable`, for exact and sampled readout | `src/nwqlib/algorithms/qhd/constrained_records.py` | The default follows [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Sec. V, where each refinement level takes the most probable grid point. It is the same default as `BoxRefinement.point_rule`, whose entry "Box refinement defaults" in [QHD Method and refinement defaults](#qhd-method-and-refinement-defaults) gives the comparison behind it and its limits. Details in the note below the table. |
| `termination` | `feasibility_and_complementarity` | `src/nwqlib/algorithms/qhd/constrained_records.py` | The default follows Eqs. (10.7)–(10.8) of [Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365). Details in the note below the table. |
| `penalty_update` | `on_insufficient_decrease` | `src/nwqlib/algorithms/qhd/constrained_records.py` | The default follows [Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365), Algorithm 4.1, Eq. (4.9). `every_iteration` follows the code of the authors of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1). |
| `max_work` and `max_bytes` defaults of `qhd/constrained.py::constrained_grid_minimum` | None, no limit, and None, the physical memory | `src/nwqlib/algorithms/qhd/constrained.py` | Both defaults are those of `QHDVerification`, for the same kind of explicit grid evaluation. Details in the note below the table. Revisit for a deliberately larger reference grid or a changed evaluation. |

**`DEFAULT_INEQUALITY_FEASIBILITY_TOLERANCE`.** A caller who accepts a small positive violation, as the off-grid mean of `mode_or_mean` can have, sets a larger tolerance explicitly. The residual that a grid can reach on an equality depends on the grid and the constraint, so the caller sets it.

A grid point strictly inside the feasible set has zero violation, and a grid point on the boundary can have a rounding residual that a positive tolerance accepts. For `x² + y² - 1` on the interior grids of [-1, 1]², the smallest positive residuals are 1/289 at K = 16, 1/1089 at K = 32 and 9/4225 at K = 64, and they lie far above both 1e-9 and 1e-6.

With the default point rule, the tested refined runs on the unit disk (K = 16 on [-1, 1]², round 7) and on constrained Rastrigin (K = 32 on [-5, 5]², round 10) stopped at the same points and rounds with either value, under the Schrodinger evaluation at 200 steps and the split-step evaluation at 3,200 steps. These runs were made with Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1 and SymPy 1.14.0 on macOS arm64, with classical execution on the Dirichlet interior grid, the kinetic ground state, `QuadraticSchedule(gamma=0.3)`, total time 10 and refinement in every round with the search model, gain 8, at most three levels and mass threshold 0.99.

**`multiplier_bounds=None`.** The convergence proofs of [Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365) use the boundedness that Step 4 of Algorithm 4.1 gives the multipliers of every round (p. 35, and the proof of Theorem 5.1, pp. 41–42). The book's analysis of the penalty in Chapter 7 also assumes that the true multipliers lie inside the bounds, away from lambda_min, lambda_max and mu_max (Assumption 7.7, Sec. 7.5, p. 64), which no default can know. Without that assumption the global convergence results of Chapter 6 still hold, but the penalty may no longer stay bounded (p. 64). The docstring of `src/nwqlib/algorithms/qhd/constrained_records.py::MultiplierBounds` states these conditions.

**`stationarity`.** Request the diagnostic with `options=AugmentedLagrangian(stationarity=True)`. Read it from `result.last.evaluation.stationarity` when `result.last` is present. If the value is unavailable, `result.last.evaluation.stationarity_unavailable` gives the reason.

**`inequality_form`.** `slack` and `auto` are explicit choices ([Proposition 54](mathematics.md#r54), `src/nwqlib/algorithms/qhd/constrained.py::_round_problem`).

**`inner_point`.** A refined round compares the recorded relative values of its inner objective, `L_k` under the PHR policy and `L(x, s)` with an inequality representation, at its completed levels and chooses the least one, with the earlier level winning an exact tie. Within a level, `best_observed` chooses the least evaluated value of the objective that level solved. A search-scaled level solves its normalized search objective, while a physical level solves the inner objective. Comparisons between levels use recorded relative values of the inner objective.

With exact evaluations and full observation of the first product grid, `best_observed` gives an inner objective value no larger than that grid's inner minimum. Its projection has PHR value at most the first original grid's PHR minimum plus the recorded first-grid slack error bound, under the cap, mesh and arithmetic assumptions of [Proposition 54](mathematics.md#r54). With table error at most epsilon_T in inner-objective units and relative-comparison error at most epsilon_R, the additional allowance is 2 epsilon_T + 2 epsilon_R. The comparison term is unnecessary with one level.

These numerical error bounds are assumptions that the API does not certify. Partial observation, another point rule, or a numerically flat level does not supply the full-grid assumption. `mode_or_mean` needs off-grid evaluations.

**`termination`.** The complementarity test can keep the outer loop running when both a normalized slack and its tentative normalized multiplier exceed the complementarity tolerance. `feasibility` follows the code of the authors of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), with `<=` where their code compares strictly.

Continuing past this stop to a stop on the penalty measure of [Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365), Eq. (4.9), found the same best feasible points on five exact refined problems and six sampled runs, with the default kinetic initial state and the most probable or best observed point. Where the two stops differed, continuing took more rounds and a larger final rho, for example 11 rounds and rho 512 against 10 and 256 on constrained Rastrigin. With the uniform start or `mode_or_mean` some runs did improve by continuing. Neither stop certifies stationarity or optimality.

The comparison ran with Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1 and SymPy 1.14.0 on macOS arm64, with classical Schrodinger execution on the Dirichlet interior grid, `QuadraticSchedule(gamma=0.3)` with midpoint coefficients, total time 10 and 200 steps, normalized tolerance 1e-6, and refinement in every round with the search model, gain 8, at most three levels, `max_no_improve=2` and mass threshold 0.99. The five exact problems and the six sampled runs are those that the comment at `AugmentedLagrangian.termination` lists. The split-step evaluation gave the same finding on exact constrained Rastrigin at 3,200 steps, on the exact combination problem at 320 steps and on the three sampled constrained Rastrigin seeds.

**`max_work` and `max_bytes` defaults of `constrained_grid_minimum`.** `constrained_grid_minimum` evaluates the original functions in C-order slabs of b points and keeps no D-entry table. It counts these units, in a declared node/coordinate/reduction-input unit:

```text
W_min = D (d + N_f + sum_j N_j + 8 C + 12)
```

Here D = K**d is the number of grid points, C the number of kept constraints, and N_f and N_j are tree sizes (node counts). The constraints add normalization, absolute or positive-part/max operations, finite checks and the final feasibility comparison, and the fixed 12 visits cover objective validation, mask/selection and running-minimum updates.

With sequential constraint evaluation a sufficient slab rule, in bytes, is:

```text
B_min(b) = 8 d K + H_eval + max_j W_eval,j(b) + (8 d + 96) b
```

Its rate covers coordinate/index construction, the objective and violation arrays, finite-real conversion, absolute/maximum/normalization temporaries, a feasibility mask and a `where` result, and each constraint is scaled in place on its private buffer.

Here `W_eval,j(b) = 8 b (N_j + 2)` is the evaluator allowance of f and each constraint (entry "Support-table evaluator allowance" in [Budgets and mechanical bounds](#budgets-and-mechanical-bounds)), an engineering allowance, not a derived bound, on the assumption that the NumPy-printed callable holds at most one slab-sized temporary per expression node, plus the output and one broadcast input. `H_eval = H0` is an allowance until measured.

The slab is the fixed block of b = min(D, 2**16) points (entry `compiler.SUPPORT_BLOCK_ENTRIES` in [Budgets and mechanical bounds](#budgets-and-mechanical-bounds)), so the computed minimum does not depend on `max_bytes`, and these defaults bound the same two arguments. The running best value and index, the feasible count and the chosen value are streamed.

The `grid_minimum` reference of `src/nwqlib/algorithms/qhd/verification.py` counts `D (d + N_f + 12)` units and the following bytes for its one array table of the original objective, evaluated in slabs of b points:

```text
8 d K + 8 D + H_eval + W_eval,f(b) + (8 d + 96) b
```

Here `W_eval,f(b) = 8 b (N_f + 2)` and `H_eval = H0 + 256 (N_f + 2 d + 16)` (`src/nwqlib/algorithms/qhd/verification.py::_grid_minimum_bytes`).

This byte formula covers the step that computes `minimum_success_mass` only for a result with a kept state (`keep_state=True`), whose state that step reads in the same slabs. For observed counts or probabilities without a kept state, the step decodes each whole histogram chunk (one part of the observations) and keeps the passing weights of every chunk until their final sum. At every readout width the formula leaves out this storage, which grows with the number of saved histogram entries, invalid outcomes included, so `QHDVerification.max_bytes` does not bound the step.

In one measured case, a 68-bit one-hot readout with 14,890 stored entries in three synthetic count chunks, the step's traced peak above its prebuilt inputs was 1,406,620 bytes against the 256,928 bytes counted at the default `QHDVerification` limits (tracemalloc, Python 3.12.14 and NumPy 2.5.2 on macOS arm64).

`constrained_grid_minimum(result)` checks its work, evaluates `f`, `h` and `g` on all `K**d` grid points, and finds the least evaluated objective among grid points that pass the computed feasibility test. Its signed difference subtracts this freshly evaluated minimum from the result's recorded best objective. That difference can be negative, including when the recorded point belongs to the evaluated feasible grid, because the two values can have different rounding errors.

An off-grid or infeasible recorded point gives no grid-optimality conclusion. If no grid point passes computed feasibility, `indices`, `point`, `objective` and `gap` are `None`. The gap is also `None` when the result has no best point. The helper does not support a result that uses box refinement.

### QHD numerical guards

[Numerical guards and tolerances](#numerical-guards-and-tolerances) derives the probability windows, the split-step state budget and the tie window that use these constants.

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| `TRANSFORM_ROUNDOFF` | 5, in units of u times the level count L | `src/nwqlib/algorithms/qhd/split_step.py` | Qualification constant of the assumption `||fl(T x) - T x|| <= 5 u L ||x||` for SciPy's orthonormal FFT, inverse FFT and DST-I, with `L = ceil(log2 K)` for the FFT and `ceil(log2(2 (K + 1)))` for DST-I, covering normalization, twiddles, Bluestein lengths and the transforms of the real and imaginary parts of a complex DST. Details in the note below the table. Revisit when SciPy changes its FFT backend or `test_scipy_transforms_meet_the_qualification_constant` fails. |
| `EIGENVALUE_ROUNDOFF` | 13, in units of u | `src/nwqlib/algorithms/qhd/split_step.py` | Relative error of one kinetic eigenvalue `2 (g(x)/h)**2` with x in [0, pi/2] and g = sin or the identity: 3u for x, 5u for sin(x) under one-ulp sin and condition number at most 1, one rounding for the division by h and doubled error plus one rounding for the square. The value is derived, not tuned. Revisit with the eigenvalue formula or the sine model. |
| QHD binary product budget: H / controlled phase or diagonal / start vector | 3 (H), 5 (controlled phase or diagonal) and 2 (start vector), in units of u | `src/nwqlib/algorithms/qhd/theory.py::binary_product_state_error` | 2-norm error contribution of one operation of the classical binary product, which the classical routine (the classical computation that replaces the circuit) evaluates, relative to the computed phase arrays and the kept QFT angles. Details in the note below the table. Revisit when the classical routine changes its arithmetic. |
| QHD one-hot product budget: hopping / projector (`ONEHOT_HOPPING_STATE_ROUNDOFF` / `ONEHOT_PROJECTOR_STATE_ROUNDOFF`) | 6 (hopping) and 10 (projector), in units of u | `src/nwqlib/algorithms/qhd/theory.py::onehot_product_state_error` | First-order 2-norm error contribution of one executed block of the direct one-hot classical routine, relative to the analytic block at its recorded angle. Details in the note below the table. Revisit when the classical routine changes its arithmetic. |
| `qhd/binary.py::qft_error_bound` outward factor and AQFT total factor | `1 + 8u` (outward factor) and `1 + 4u` (AQFT total factor) | `src/nwqlib/algorithms/qhd/binary.py` | The sum of omitted controlled-phase norms has relative error below 5u (binary64 pi, one-ulp sine, one product, one `fsum` rounding), so `1 + 8u` rounds each QFT bound outward, and `1 + 4u` covers the two products of the total `2 N_s d e_F`. The values are derived, not tuned. Revisit with the sine accuracy assumption or another format. |
| `qhd/schedules.py::_ATANC_ONE_BELOW` | `2**-27` | `src/nwqlib/algorithms/qhd/schedules.py` | Below this z, the quadratic kinetic integral takes `atan(z)/z` as 1, whose relative error `z**2/3` is at most u/6, and it avoids dividing a subnormal `atan(z)` by z. The value is derived, not tuned. Revisit for another floating-point format. |
| `qhd/validation.py::_NORMAL_MIN`, `_NORMAL_MAX` and the range rule `_normal_range` | `2**-1022` and `(2 - 2**-52) 2**1023` (`sys.float_info.min`, `max`) | `src/nwqlib/algorithms/qhd/validation.py` | These are exact format constants. Details in the note below the table. Revisit for another floating-point format. |
| `qhd/validation.py::_ANGLE_UNIT_BITS` | 1074 | `src/nwqlib/algorithms/qhd/validation.py` | The value is exact, not tuned. Every finite binary64 number is an integer multiple of `2**-1074`, so `angle_units` writes each dropped rotation angle as an exact integer count of that unit, and the running pruning total sums them without rounding. Details in the note below the table. Revisit for another floating-point format. |
| `qhd/schedules.py::_UNIT_MEAN_NODES` | four panels of the 16-point Gauss–Legendre rule | `src/nwqlib/algorithms/qhd/schedules.py` | The panel half-width 1/8 and the distance sqrt(3)/2 of the integrand's poles from [0, 1] bound the truncation error by 1.9e-23 relative, below 1.7e-7 u, so roundoff sets the integral's 48u bound. Details in the note below the table. Revisit for a tighter accuracy target, a step count where this cost matters, or another integrand. |
| `qhd/schedules.py::QuadraticSchedule.kinetic_integral_roundoff`, `CubicSchedule.kinetic_integral_roundoff` and `CubicSchedule.kinetic_integral_range` | 32 (quadratic), 48 (cubic) and `(1e-8, 1e8, 1e4)` (cubic range) | `src/nwqlib/algorithms/qhd/schedules.py` | First-order relative error constants C of the computed kinetic integral A, `|A_hat - A| <= C u A + 2 tau` with `u = 2**-53` and `tau = 2**-1074`, derived in the `kinetic_integral` docstrings and the module docstring. The values are derived, not tuned. Details in the note below the table. Revisit for a changed `kinetic_integral`. |
| `qhd/schedules.py::interval_work` | 2 for `QuadraticSchedule` and `ShiftedCubicSchedule` and 129 for `CubicSchedule` | `src/nwqlib/algorithms/qhd/schedules.py` | Planning work of the integrated coefficient rule per step (`QHD._admit_symbolic_work`), one closed form for A and one for B, or for the cubic schedule at most 128 integrand evaluations of A (64 Gauss nodes on each side of `t = s**(1/3)`) and one closed form for B. The midpoint rule counts 2 units per step for its two point values. Revisit for a changed integral routine. |
| `qhd/initial_state.py::_EXPONENT_RELATIVE`, `_EXPONENT_ABSOLUTE`, `_SUBNORMAL_ULP`, `_OUTWARD`, the overflow test `z_min <= 2**1020` and the separation factor `1 + 16u` of `GaussianState._variables` | `_EXPONENT_RELATIVE` `5u/(1 - 10u)`, `_EXPONENT_ABSOLUTE` `2**-1073`, `_SUBNORMAL_ULP` `2**-1074`, `_OUTWARD` `1 + 2**-40`, overflow test `2**1020`, separation factor `1 + 16u` | `src/nwqlib/algorithms/qhd/initial_state.py` | Constants of the finite Gaussian and product-state bounds. The values are derived, not tuned. Details in the note below the table. Revisit for another floating-point format. |

**`TRANSFORM_ROUNDOFF`.** SciPy 1.18.1 evaluates all three transforms with ducc0.fft (`scipy.fft._duccfft`, SciPy 1.18.0 release notes, "scipy.fft improvements"). Neither SciPy nor ducc0 publishes such a bound, so it is a stated qualification assumption about that backend, not a derivation, and the state budget that uses it is first order in u.

80-digit mpmath sums measured at most 0.80 in units of u L, for the forward FFT at K = 2. They used three unit inputs each, at ten FFT and inverse-FFT lengths and eight DST-I lengths between 2 and 127, including primes and a DST-I logical length with a large prime factor (Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1 and mpmath 1.3.0 on macOS arm64). `test_scipy_transforms_meet_the_qualification_constant` in `tests/test_qhd_split_step.py` keeps that check.

**QHD binary product budget.** The three values come from these operations:

- An H gate rounds the complex sum, the real product with the scale `fl(sqrt(1/2))` and the scale itself.
- A controlled phase or phase diagonal is `GLOBAL_PHASE_STATE_ROUNDOFF` per entry.
- The start vector `1/sqrt(D)` has one square root and one division.

`_validation.state_mass_window` turns the budget into the mass window (the allowed deviation of the computed total probability from its model value), and `probability_difference_window` into the tie window.

The binary IR floating-point budget describes state operations on computed phase arrays and the kept QFT angles. Its first-order arithmetic model excludes phase-array formation and the discrepancy between a reconstructed Walsh array and the exact action of the recorded rotations. The phase-acceptance allowance of the kept state includes `R_W`, but `R_W` is not propagated into IR readout accuracy, the mode tie window or verification uncertainty.

**QHD one-hot product budget.** The two values come from these blocks:

- A hopping forms `cos` and `sin` within 2u each, an error matrix of norm at most `2 sqrt(2) u`, plus `sqrt(2) u` for the real scalings and u for the addition, `(1 + 3 sqrt(2)) u < 6u`.
- A projector forms its active factor from two phase entries and one complex product and multiplies the state once, `(4 + 4 sqrt(2)) u < 10u` on the active slice and at most 5u elsewhere.

The budget is `u (start + 6 B_H + 10 B_P + 5)` over every executed occurrence, under normal round-to-nearest arithmetic and one-ulp sine, cosine and complex exponential. A zero-angle block is skipped exactly and contributes nothing.

**`qhd/validation.py::_NORMAL_MIN` and `_NORMAL_MAX`.** A multiplication, division or power-of-two scaling that a normal relative-error argument uses must have exact result zero or magnitude in this range, zero only where the operands or the structure of the computation that produces it give zero. Then rounding errs by at most u relatively, with no inexact underflow, and a power-of-two scaling is exact. Only a rounded result at either end needs the exact value.

QHD planning checks its durations, weights, coefficients, angles and identity products where each is formed and before pruning. Table values, the objective constant and initial amplitudes need only be finite. A contribution formed from them whose exact result would be nonzero and below `2**-1022` is omitted and added to the error record (`validation._underflows`, `records.QHDRangeOmissions`). Additions may leave exact subnormal scratch, and error bounds, rounded upward, may be subnormal.

**`qhd/validation.py::_ANGLE_UNIT_BITS`.** The exact sum, halved for binary Rz angles, plus the exact error contributions of terms omitted below the normal range, is converted to binary64 once and moved to the next number upward when the conversion lands below it, so `QHDReconstruction.pruning_error_bound` is never below the exact bound and is 0.0 when nothing is removed.

**`qhd/schedules.py::_UNIT_MEAN_NODES`.** The cubic schedule's kinetic integral averages its positive transformed integrand over four equal panels of [0, 1] with 16 nodes each (`_GAUSS_LEGENDRE_16`, within 0.46 ulp of the 50-digit rule). An interval costs 64 or 128 integrand evaluations. The integrated weights of `CubicSchedule(s=1)` for 10,000 steps to T = 10 took 0.08 s (Python 3.12.14 on an Apple M3 Max). The integrated coefficient rule counts it as 129 work units (NWQLib's count of planned classical operations) per step.

**`kinetic_integral_roundoff` and `kinetic_integral_range`.** The quadratic constant holds for gamma > 0 over the whole finite binary64 range, and the cubic one on s in [1e-8, 1e8] and 0 <= t <= 1e4, the range that `kinetic_integral_range` records. `evolution_bounds._coefficient_term` uses C for the first-order coefficient residual of the QHD error record, which is then an estimate, and outside the cubic range it reports the residual as unavailable.

**`_EXPONENT_RELATIVE`, `_EXPONENT_ABSOLUTE`, `_SUBNORMAL_ULP`, `_OUTWARD`, the overflow test and the separation factor.** A computed exponent has five rounding factors, so `gamma_5/(1 - gamma_5) = 5u/(1 - 10u)` bounds its relative error against the computed value, and `2**-1073` covers gradual underflow. One ulp below the normal range is `2**-1074`, the error of exp there and the representable allowance for every subnormal rounding, including the half-ulp `2**-1075` that binary64 cannot represent.

`_OUTWARD` lifts each computed bound above its exact value, covering fewer than 256 roundings of at most 2u with relative sensitivity at most 2 and the argument rounding of exp. Error norms use `math.hypot`, which stays finite whenever the norm is representable. An exp, expm1 or hypot result beyond the binary64 range becomes an infinite bound, which the cap absorbs.

An overflowed exponent exceeds `2**1022` exactly, which leaves its amplitude below `2**-1074` when the minimum is at most `2**1020`. When every exponent overflows, a nearest distance that every other rounded distance exceeds by the factor `1 + 16u` is exactly nearer by the factor `1 + 8u`, so the other amplitudes lie below `2**-1074`.

### QHD selected operation sizes

`QHD.max_work`, when set, bounds known symbolic/table/action work, including every `expm_multiply` call of a classical evolution counted with `_linalg_laws.expm_multiply_requirements`. `QHD.max_work` defaults to `None` (no work cap). `QHD.max_bytes`, by default the physical memory, bounds known arrays before planning chooses a construction or before an explicitly chosen construction. `QHDVerification` uses the same defaults for its separate explicit reference invocation. These limits exclude unknown SymPy/SciPy/Qiskit internal work and process RSS. `ExecutionLimits` separately limits what one Run may prepare, execute and save.

[Mathematics](mathematics.md#qhd-operation-sizes) gives the counts that these limits bound, for the support tables, the step rows and block occurrences, the initial state, the augmented-Lagrangian layer and each classical-routine formula, with measured examples.

Before any table work, planning counts the evaluation of the initial state and its saved payload, one unit per grid point of each variable, and the following number of bytes (`src/nwqlib/algorithms/qhd/method.py::_initial_state_bytes`, `QHD.plan`):

```text
320 d K + (8 d K + 120 d + 40) + (8 d K + 120 d + 64 + 237 d) + 4096 (d + 1)
```

The coefficient 320 per grid point (`_INITIAL_STATE_BYTES`) covers the evaluator's Python float lists and float64 vectors, and `4096 (d + 1)` (`_INITIAL_STATE_OBJECT_BYTES`) is an untuned allowance for Python and NumPy bookkeeping. This allowance is measured and specific to the implementation and runtime, Python 3.12.14, NumPy 2.5.2 and 64-bit CPython on macOS arm64, not a derived bound. Revisit it when the evaluator, the saved representation, the object lifetimes or the runtime changes.

When `QHDVerification` computes `minimum_success_mass` from observed counts or probabilities without a kept state, its byte count omits histogram construction or loading, decoding and passing-weight storage at every readout width, so `QHDVerification.max_bytes` does not bound that step.

QHD uses explicit limits, set by the caller, on planning, construction, materialization and saving in place of automatic resource tiers.

Exact readout of a backend circuit covers all `2**(d*K)` basis states in the one-hot encoding and all `K**d` basis states in the binary encoding. It saves their probabilities by default and their amplitudes when `keep_state` is requested. Explicit classical scalar execution keeps no array unless requested.

QHD fidelity reduction roundoff uses the window of `_numerics.normalized_fidelity_with_window`, derived in that function. A negative raw infidelity inside that window is disclosed and adjusted to zero, with the raw value kept.

#### Rejections by QHD work and byte checks

A rejection by a QHD work or byte check reports the stage, the counted amount and the exceeded limits. When the count is complete, raising each exceeded limit to the displayed amount passes that check. Other planning or execution checks can still reject.

The checks of symbolic expansion and support tables can report lower bounds. At a lower-bound check, counting may have stopped early. Setting a limit to the displayed amount can therefore lead to another rejection at the same stage. If resources permit, raising each exceeded limit by a larger factor, such as twice the displayed amount, gives progress without guaranteeing that the next attempt succeeds.

An explicit verification request has its own `QHDVerification` work and byte limits, separate from the QHD Method's limits. A verification work count can also be truncated, while its displayed byte allowance is already the complete declared allowance.

#### Compilation work of compact binary planning

Compact binary planning counts its compilation work before `BinaryModel` or `compile_binary_steps` runs. The count includes:

- kinetic setup,
- identity enclosures,
- each potential table's absolute mean and identity radius,
- Walsh normalization losses,
- requested synthesis trials,
- the accounting of omitted contributions,
- final numerical reductions.

A requested dense block with `N` entries costs at most `2N+7` units. A Walsh-capable request costs at most `7N+80` units, including a `min_cx` trial that ends up choosing dense synthesis.

With `b=log2(K)`, `n_S=b*len(S)`, `N_S=2**n_S` and `C(b)=10K+2bK+b**2+6b+16`, the additional compilation work is

```math
\begin{aligned}
W_{\rm compile}={}&d[C(b)+33]
+\sum_S\left[6N_S+13+
 \mathbf1_{\rm potential\ Walsh\ capable}(n_S+4)N_S\right]\\
&+N_{\rm steps}\left[dL_{\rm kinetic}(K)
                    +f\sum_S L_{\rm potential}(N_S)\right]
+9N_{\rm steps}+b^2+4b+16,
\end{aligned}
```

where `f=1` for first order and `f=2` for second order. Use `L(N)=2N+7` for a dense request and `L(N)=7N+80` for a Walsh-capable request. The symbolic, table and initial-state counts are added once.

These are explicit scalar/element arithmetic units, with one extra unit for each `nextafter` used by numerical bounds. Exact rational operations count as operations, and their integer bit complexity is not counted. Representation conversions, count bookkeeping and dependency internals are excluded. Classical `schrodinger` and `split_step` do not compile the compact product and do not incur this compilation term.

The separate classical `binary_product_sizes` work model counts `(n+1)2**n` for a Walsh transform. That term excludes the normalization-loss arithmetic that circuit construction counts, so it has a different scope from the `(n+4)2**n` term of circuit construction.

#### Work of binary circuit construction

Binary circuit construction counts scalar arithmetic and array-element arithmetic, including phase wrapping, Walsh transforms and normalization-loss calculations. One addition, subtraction, multiplication, division, absolute value, negation, square, or declared elementary-function call costs one work unit. A complex exponential or angle call counts as one declared unit. The count includes arithmetic evaluated along the accepted construction path, while comparisons and arithmetic used only by range predicates, indexing, copies, permutations, records and Qiskit internals are outside this unit.

For `b=log2(K)`, define

```math
 C(b)=10K+2bK+b^2+6b+16,\qquad
 G(n)=(n-2)2^n+2,\qquad
 D(n)=(3n+1)2^n+2.
```

The upper count also includes the declared upper bound on gate emission. The upper count of circuit construction is

```math
\begin{aligned}
 W_{\rm native}={}&W_{\rm prep}
 +\sum_B\left(c_B+N_B+{\rm CX}_B+{\rm rotations}_B
                       +2b\,\mathbf1_{B\ {\rm kinetic}}\right)
 +dC(b)\\
 &+\sum_{S\ {\rm Walsh}}(n_S+4)2^{n_S}
 +\sum_{B\ {\rm dense}}D(n_B)
 +R_d+2R_w+4P.
\end{aligned}
```

In this count:

- `B` ranges over emitted block occurrences, including both potential halves in a symmetric product. `N_B=2**n_B`, and `c_B` is 3 for a dense block and 5 for a Walsh block.
- For a potential support `S`, `n_S=b*len(S)`. The support sum counts each needed Walsh table setup once.
- `R_d` counts below-range dense phase-table entries, `R_w` counts below-range Walsh rotations, and `P` counts threshold-dropped Walsh rotations. All count occurrences across the blocks of the construction.
- Structured preparation uses `W_prep=d*b`, the Qiskit preparation allowance uses `d*b*K`, and a resource-only construction has no preparation term.

#### Binary byte allowances, rotation counts and level files

The binary byte allowances are `_BLOCK_BYTES` per compiled block occurrence, 64 bytes per table entry for the values, Walsh coefficients, string weights and one construction's arrays. Circuit construction is checked by the entry `qhd/native.py::_binary_native_bytes` in [Budgets and mechanical bounds](#budgets-and-mechanical-bounds).

The classical binary product counts the following (`src/nwqlib/algorithms/qhd/theory.py::binary_product_sizes`):

- its element operations, including the same `(n + 1) 2**n` per support-table Walsh transform except under a dense-diagonal potential, and `d C(b)` for the kinetic tables that each model construction builds,
- `(32 + 16 i_start) D` bytes for the in-place state operations:
    - one live complex state of 16D,
    - 8D more for the half-state copy of an H gate,
    - a contiguous reordered copy during a QFT swap that gives 32D,
    - 16D for the start vector that the caller keeps live through the call (`i_start = 1`),
- 64 bytes per table entry.

Before a binary model builds any array, it checks these amounts against `QHD.max_bytes`:

- the caller's live data,
- its own arrays (16 bytes per table entry, 8 bytes per entry of one popcount array per distinct qubit count, `E - 1` mask bytes per table of E entries, and the metadata allowance `H_model` of the entry `qhd/binary.py::_model_metadata` in [Budgets and mechanical bounds](#budgets-and-mechanical-bounds)),
- one current construction per table (16 bytes per entry plus the metadata allowance `h = 4096 + 16|S| + 8 L(4200 + ceil(log2 E))`),
- the larger of one new construction (80 bytes per entry of the largest table plus h, and for a Walsh-capable potential the normalization-loss allowance of that entry) and the phase-use workspace (64 bytes per entry of the largest table).

The binary model builds each construction once per construction key. It keeps a construction in the whole-model cache only when its payload and h fit the remainder, and otherwise keeps only the latest construction of each table (`src/nwqlib/algorithms/qhd/binary.py::BinaryModel.construction`, `_model_reservation`).

In that check (`src/nwqlib/algorithms/qhd/theory.py::run_binary_product`), the classical binary product holds the same 48D bytes of state buffers, because each diagonal's reshaped view is released right after its in-place multiplication. It also holds `16 (sum_potential E_t + K + E_max)` bytes of phase buffers and the Plan's source records (`src/nwqlib/algorithms/qhd/method.py::_binary_source_reservation`).

Planning checks the model with its source records and the compiler's resident data held, and circuit construction with the source records and the circuit graph held (entries `qhd/method.py::_binary_source_reservation` and `qhd/native.py::_binary_native_bytes` in [Budgets and mechanical bounds](#budgets-and-mechanical-bounds)).

`circuit_resources` and `run_resources` check the binary rotation count against the Plan's `QHD.max_work` and, together with the model, against `QHD.max_bytes`. They count these terms (`src/nwqlib/algorithms/qhd/resources.py::_census_sizes`):

- `D_dense(E) = H0 + 112E + (16 + L(n)) floor(E/2)` bytes of angle formation for a dense table of `E = 2**n` entries,
- `H0 + (1024 + 4 L(b_C)) U` bytes for the Python objects of at most U distinct magnitudes,
- `2N ceil(log2 max(2, N)) + 8N` comparison visits for grouping N angles.

Refinement checks the save and load of each level's `tables.json` against the level's `QHD.max_bytes` (`src/nwqlib/algorithms/qhd/refinement.py::_level_table_phase_bytes`). A version-3 refinement level file holds its format, unscaled support tables, table-evaluation count and rational reference offset. Resume reuses the tables and count, and obtains the reference offset from the first level's file. A null offset follows the symbolic recomputation path.

`src/nwqlib/algorithms/qhd/refinement.py::_level_json_bound` counts the bytes of the fixed ASCII skeleton, the JSON wrappers of the table records and their base64 data, evaluation-count digits and rational-offset digits without serializing array entries. The file-byte bound is `77+T(specs)+D(evaluations)+R(offset)`.

The rotation-count, construction and level-file allowances are checked by measurement on 64-bit CPython 3.12.14, NumPy 2.5.2, SymPy 1.14.0 and Pydantic 2.13.5, and they are not process-RSS bounds. The other binary allowances are untuned. Revisit them when a measured binary workload approaches the limits.

### Budgets and mechanical bounds

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| `SCRATCH_BYTES_PER_POINT` / `SCRATCH_BYTES_PER_AXIS` | 1024 bytes per grid point of one axis (`SCRATCH_BYTES_PER_POINT`) and 4096 bytes per variable plus 4096 (`SCRATCH_BYTES_PER_AXIS`) | `src/nwqlib/algorithms/qhd/split_step.py` | Measured transform-scratch allowance of the split-step byte formula, beyond its counted arrays. Details in the note below the table. Revisit when SciPy changes its FFT backend, when the kernel changes its temporaries or when a counted total approaches `max_bytes`. |
| `_STEP_BYTES` / `_BLOCK_BYTES` | 768 bytes per schedule step (`_STEP_BYTES`) and 4096 bytes per binary block occurrence, per one-hot block that `step_blocks` returns and per record of a one-hot schedule (`_BLOCK_BYTES`) | `src/nwqlib/algorithms/qhd/method.py` | Planning allowances set above measured sizes. Details in the note below the table. Revisit when the rows, the block records, their content-hash encoding or the Python runtime changes. |
| `onehot_schedule.ENTRY_TILE` and `derivation_bytes` | 65,536 table entries per tile. Storage `131072 + 64 d (K + floor(K/2)) + 96 min(ENTRY_TILE, K**s_max)` bytes | `src/nwqlib/algorithms/qhd/onehot_schedule.py` | The allowances lie above the tracemalloc peaks of `OneHotSchedule.blocks` and `summary` on CPython 3.12.14 and NumPy 2.5.2, macOS arm64. Details in the note below the table. Revisit when the derivation's arrays or the runtime change. |
| `_SCALAR_BYTES` | 1024 bytes per saved classical-routine scalar | `src/nwqlib/algorithms/qhd/method.py` | Output allowance of the classical routine's check, set above a measured size (`QHD._host_construction`), counted once for each of the `d K + 3 d + 13` `ScalarValue` records that `_execute_theory` returns (`_scalar_names`). Details in the note below the table. Revisit when the kernel's outputs or the record implementation changes. |
| `_KERNEL_CALL_BYTES` | 262,144 bytes per classical routine call | `src/nwqlib/algorithms/qhd/method.py` | Fixed allowance of the classical routine's check, set above a measured size and counted once per call (`QHD._host_construction`). Details in the note below the table. Revisit when the kernel, its outputs, SciPy or the Python runtime changes. |
| Schrodinger table and assembly charges | `gamma_(T-1)` for T ≥ 1 tables, zero for T = 0, `gamma_3` for relative assembly, `U=eta*((r+1)*abs(dt)+r)` for assembly underflow, and factor 2 for centering | `src/nwqlib/algorithms/qhd/method.py::_schrodinger_step_bounds` | Here `eta=2**-1074` and `r=1+2d`. Reason in the note below the table. Revisit when the fill, conversion, assembly order or arithmetic changes. |
| Restricted kinetic stencil construction work | `W_stencil=28S+4M+(37d+12)D+40(d+1)` logical visits | `src/nwqlib/algorithms/qhd/theory.py::restricted_kinetic_work`, `restricted_kinetic_sparse`, `src/nwqlib/algorithms/qhd/method.py::restricted_sizes` | D=K**d, S is the raw COO entry count and M the final CSR entry count. Reason in the note below the table. Revisit after changes to fill order, NumPy Boolean indexing and indexed assignment, conversion, dtype checks or the work-unit convention. |
| Fixed-pattern Schrodinger setup and fill work | `5z+6D+1` once for setup and `2z+5D` per fill | `src/nwqlib/algorithms/qhd/method.py::restricted_sizes`, `_generator_workspace`, `_fill_generator` | Reason in the note below the table. Revisit when these NumPy paths, pattern lifetimes or the logical-visit convention change. |
| `compiler.H0` | 65,536 bytes | `src/nwqlib/algorithms/qhd/compiler.py` | Explicit allowance for scalar bookkeeping, ndarray headers, iterators and fixed sort stacks on the checked 64-bit CPython/NumPy stack, counted once in the fixed headers `H_S` of each support table's chunk count, once in the table metadata `H_tables` and once in the serialization headers `H_json,arrays` (`method._support_table_bytes`, `QHD._admit_symbolic_work`). It is not a bound that holds for every interpreter or for the process RSS. Revisit when NumPy or the Python runtime changes. |
| Dense QHD probability summary | `H0+max(17D+H_decode,25D+8dK,9D+8dK+56min(D,4096))` incremental bytes, plus the borrowed `8D` input bytes | `src/nwqlib/algorithms/qhd/method.py::_summarize`, `summary_sizes` | D is the number of dense probabilities and P the number of positive ones. Reason in the note below the table. Revisit with the decoder chunk, object convention or allocation lifetimes. |
| `compiler.OBJECT_HEADER_BYTES` | 256 bytes per inventoried array or wrapper object | `src/nwqlib/algorithms/qhd/compiler.py` | Counted in `H_S` for each of the `N_S + 2` arrays that the evaluator allowance assumes (`compiler.support_workspace`). |
| Support-table metadata and serialization allowances | `H_tables = 65536 + 6144 T + (24 + L(b_d)) M + 256 d` bytes and `H_json,arrays = 65536 + 2048 (T + d) + (8 + L(b_d)) M` bytes for T tables with M total support indices in d variables, `b_d = bit_length(max(0, d - 1))` and `L(b) = 32 + 4 ceil(max(1, b)/30)` | `src/nwqlib/algorithms/qhd/method.py::_support_table_bytes` | Object allowances checked by measurement on 64-bit CPython 3.12.14, NumPy 2.5.2 and Pydantic 2.13.5, not universal interpreter bounds. Details in the note below the table. Revisit when the record fields, their lifetimes or the runtime change. |
| Support-table evaluator allowance | `W_S(b) = 8 b (N_S + 2)` bytes for a chunk of b entries of a support whose NumPy-printed callable has `N_S` expression nodes | `src/nwqlib/algorithms/qhd/compiler.py::support_workspace`, which `src/nwqlib/algorithms/qhd/constrained.py::_support_tables` also uses, and `W_eval,j(b)` of `src/nwqlib/algorithms/qhd/constrained.py::constrained_grid_minimum` for f and each kept constraint | It is an engineering allowance, not a derived bound. It assumes that the NumPy printer's evaluation holds at most one chunk-sized float64 temporary per expression node, plus the output and one broadcast input. Details in the note below the table. Revisit when the printer, NumPy or the supported expressions change. |
| `compiler.SUPPORT_BLOCK_ENTRIES` | 2**16 = 65,536 entries | `src/nwqlib/algorithms/qhd/compiler.py::support_chunk_size`, used by `method._support_table_bytes`, `constrained._evaluation_chunks`, `constrained.constrained_grid_minimum` and `verification._grid_minimum_bytes` | The array and scalar evaluations of an elementary function can differ in their last bits (`compiler.evaluate_support`), so the block boundaries belong to the stored table and to the reference minimum. The block is therefore fixed, and `max_bytes` only accepts or refuses. Details in the note below the table. Revisit if the measured fixed cost of the blocks exceeds a few percent of a table's evaluation time, or if a primitive cannot be evaluated within a block of 2**16 entries. |
| `refinement.DENSE_READOUT_POINTS` | 2**20 = 1,048,576 grid points | `src/nwqlib/algorithms/qhd/refinement.py::_kept_readout_choice` | The largest valid grid whose kept-state readout forms the dense probability grid. The choice between the dense grid and streamed passes depends only on the number D of grid points, so the `joint_mass_reads` that a level records is the same on every computer, and `max_bytes` and `max_work` only accept or refuse that choice. Details in the note below the table. Revisit if measured refinement time is dominated by reads of the kept state, or if the dense grid becomes the main part of the peak memory. |
| `binary.CONSTRUCTION_CACHE_BYTES` | 2**30 bytes | `src/nwqlib/algorithms/qhd/binary.py::_construction_cache_capacity` | A large `max_bytes` leaves most of itself after the baseline, and the fixed cap keeps the cache from growing with it. A hit returns the same construction that a miss would build, so the capacity changes repeated synthesis work and peak memory, not gates or angles. Details in the note below the table. Revisit if measured planning time shows repeated synthesis dominating at this cap. |
| `_FROZEN_ARRAY_BYTES` | 237 bytes per saved initial-amplitude vector | `src/nwqlib/algorithms/qhd/method.py` | Reason in the note below the table. Revisit when `FrozenArray`'s storage or the runtime changes. |
| Grid coordinate validation within `_initial_state_bytes` | `16K` array bytes for d = 1, `25K−1` for d ≥ 2 | `src/nwqlib/algorithms/qhd/grid.py::OneHotGrid.__post_init__`, `src/nwqlib/algorithms/qhd/method.py::QHD.plan` | int64-to-float64 conversion holds two K-entry arrays. From the second axis, the previous float64 coordinates and K−1-byte failure mask coexist with that conversion. Details in the note below the table. Revisit when the code that produces the coordinates, the loop lifetimes or the runtime changes. |
| `QHD_DECODING_PROBABILITY_CHUNK_SIZE` | 4096 | `src/nwqlib/algorithms/qhd/decoding.py` and the kept-state stream in `src/nwqlib/algorithms/qhd/refinement.py` | 4096 is the chunk length that keeps the decoder's reused float64 probability storage at most 32 KiB, beside its bounded masks and indices. The chunk size changes neither the probabilities nor the tie rule. Details in the note below the table. Revisit 4096 if measured decoding throughput justifies another bounded size. Revisit the object constants when NumPy, the runtime, chunk lifetimes or the code that reads the chunks changes. |
| QHD refinement kept-state readout and held-readout allowances | dense readout `(d+4)D+(4d+8)F` work and `48D+24K+65536` bytes for backend amplitudes or `32D+24K+65536` bytes for classical amplitudes, streamed readout `(8d+32)D` work per pass, and `80dK+512d+32R` held bytes | `src/nwqlib/algorithms/qhd/refinement.py::_kept_readout_choice`, `_LevelReadout` and `_refine` | D = K**d is the valid grid size, F the number of kept amplitudes and R the number of level Results held for the readout, the current one included. Details in the note below the table. No revisit condition is recorded. |
| One-hot rotation census inventory | `B_source + 65536 + (1024+4L(bit_length(max(1,C)))) U`, plus caller-held bytes | `src/nwqlib/algorithms/qhd/resources.py::_onehot_census_bytes` | U bounds distinct magnitude keys and C bounds total rotation/T multiplicity from the recorded block counts and providers and the structured preparation. Details in the note below the table. Revisit when the counted sets, the record representation or the runtime changes. |
| `qhd/binary.py::_model_metadata` and `_model_reservation` | Model bytes `16A+sum_distinct_n 8*2**n+sum_t(E_t-1)+H_model` | `src/nwqlib/algorithms/qhd/binary.py` | These are named-payload and qualified object allowances on CPython 3.12.14, NumPy 2.5.2, SymPy 1.14.0 and Pydantic 2.13.5. Details in the note below the table. Revisit for a change to QFT tuple construction, table/omission representation, synthesis scratch, cache lifetimes or the qualified runtime. |
| `qhd/method.py::_binary_source_reservation` and `QHD.plan` | Source bytes `8sum_potential E+H_tables+8dK+357d+64+768N+4096B+(32+L_d+12digits(max(0,d-1)))J` | `src/nwqlib/algorithms/qhd/method.py` | Source tables, their metadata, saved initial vectors, schedule rows and compiled block records are counted once. Details in the note below the table. Revisit for a change to source records, grouped-term containers, support serialization, compiler/model lifetimes or the row/block qualifications. |
| `qhd/native.py::_binary_native_bytes` and `construct_qhd` | `2*(16384+256G+16dK)+W_native` bytes | `src/nwqlib/algorithms/qhd/native.py` | The factor 2 lets the source circuit and its appended copy coexist. The 256 bytes per instruction and 16384 per circuit are the dense-synthesis allowance, not a model of Qiskit or CPython object sizes, and this estimate has not been compared with measured memory. Details in the note below the table. Revisit for a changed builder, or a measured workload whose resident memory per instruction exceeds the allowance. |
| `QHD._admit_symbolic_work`, symbolic-expansion bytes | 16 bytes per nominal expansion term | `src/nwqlib/algorithms/qhd/method.py` | Untuned nominal preprocessing allowance based on `objective.expansion_term_charge`. Details in the note below the table. Revisit with a complete symbolic-resource model and qualified measurements, as described in [open work](ROADMAP.md#qhd-objective-expansion-check). |
| `native._onehot_native_bytes`, one-hot construction bytes | 128 bytes per kept block | `src/nwqlib/algorithms/qhd/native.py` | Untuned allowance of classical memory with no recorded derivation, for one-hot circuit construction, added to the `StatePreparation` amplitudes and `onehot_schedule.derivation_bytes`. Planning records the estimate as the preparation workspace, and `construct_qhd` checks it against `max_bytes` before it allocates the circuit. No revisit condition is recorded. |
| `QHDVerification` base allowance without `grid_minimum` | 8 work units and 64 bytes per grid tuple | `src/nwqlib/algorithms/qhd/verification.py::_verify` | The 8 work units cover the restriction of a saved backend state and the comparison, and the 64 bytes are a further byte allowance, both counted beside d units and 8 bytes per coordinate index for each of the `D = K**d` grid tuples. Both values are untuned, with no recorded derivation. No revisit condition is recorded. |

**`SCRATCH_BYTES_PER_POINT` and `SCRATCH_BYTES_PER_AXIS`.** SciPy 1.18.1's transform backend, ducc0.fft (`scipy.fft._duccfft`), keeps plans and fiber buffers in memory outside the Python allocator, which tracemalloc does not see. The measured quantity is the growth of the process high-water mark (`ru_maxrss` of `resource.getrusage`) across an in-place transform pair along either axis of a K-by-K array in a fresh process with one transform worker, less the traced allocations.

It was at most 688 bytes per point over two runs at K = 1008, 1009, 1023 and 1024, which include DST-I lengths whose logical length has large prime factors. A high-water mark grows only past the earlier peak and in whole pages, so an allocation below an earlier peak does not show, and these figures are samples, not an upper bound on the backend's scratch.

The classical routine fixes one transform worker (`workers=1` in `split_step._dst` and `_transform`), the setting of the measurement. The measuring script called `scipy.fft` alone, so this figure does not depend on NWQLib's code.

Beyond the counted arrays tracemalloc saw at most 7034 bytes of Python and NumPy objects (array headers, the einsum buffer of the kinetic moments, per-axis index and phase temporaries) at d = 1, rising to 17340 at d = 8, below 4096 (d + 1) in every case, after the process's first `scipy.fft` call had loaded about 1.6 MB of modules and caches once.

The cases were three-step evolutions on both boundaries and both kinetic models, with d = 1 to 3 and K = 4 to 128 and with d = 4 to 8 and K = 2 and 4, at most 300,000 points, in two runs of the kernel that forms the scaled kinetic and potential moments. The two runs differed by up to 1426 bytes in one case. These measurements used SciPy 1.18.1 and NumPy 2.5.2 on macOS arm64.

**`_STEP_BYTES` and `_BLOCK_BYTES`.** `_STEP_BYTES` is counted with the initial state before the expansion, and `_BLOCK_BYTES` in the final table check, both before the compiler forms any step row or binary block (`QHD._admit_symbolic_work`). A one-hot Plan stores no block, so its final table check counts `_BLOCK_BYTES` for the schedule record and each of its projector providers (`records.QHDOneHotSchedule`), and `onehot_schedule.step_blocks` counts it for every link and table entry that one step can contain.

A Plan keeps per step its `(t, a, b)` row in the compiler and in `QHDReconstruction.step_weights`, and each row's share of the two copies of the reconstruction's identity JSON (the JSON text whose bytes the content hash reads). The Plan's identity JSON names the reconstruction by its content hash.

The measured sizes were:

- The slope of the traced peak of `plan()` between 2,000 and 4,000 steps, after one warm-up Plan, was 474.5 to 480.1 bytes per step for the split-step evaluation and at most 480.2 for the Schrodinger evaluation, over d = 1 and 2, K = 4, the three schedules and both coefficient rules.
- A binary block occurrence, its `QHDBinaryBlock` record, the record's reference in the reconstruction's identity JSON and its stored content hash, traced 1,461 to 2,008 bytes (the `ir_product` slope between 500 and 1,000 steps less the split-step slope, per block of a step, over d = 1 to 4 and K = 2 to 16).
- A `QHDBlock` record that `step_blocks` returns held 1,217 to 1,483 bytes, with a peak of at most 1,605 bytes per block while a step's blocks were derived, over d = 1 to 3 and K = 4 to 16.

These sizes were measured with Python 3.12.14, Pydantic 2.13.5 and NumPy 2.5.2 on macOS arm64 (2026-11-03).

**`onehot_schedule.ENTRY_TILE` and `derivation_bytes`.** The one-hot schedule reads each support table in tiles of at most `ENTRY_TILE` entries and forms one tile at a time, which the code that uses it releases before the next. The storage of deriving one step's blocks, or planning's counts, phase total and error entries, is one step's hopping layers (64 bytes per link occurrence), one tile of the largest table (96 bytes per entry, none without a table) and a fixed 131,072 bytes for the chunk lists, scalar objects and NumPy bookkeeping.

The tracemalloc peaks were at most 60 bytes per entry of a full tile, at most 44 bytes per link occurrence and at most 122,001 bytes in all for a 1,296-entry tile, over MCPhase and phase-diagonal providers, first and second order, with and without threshold pruning. The allowances are not bounds on process RSS.

Planning, native construction, the `ir_product` evaluation, `step_blocks` and the one-hot rotation count each set this storage aside. The phase total adds one correctly rounded `math.fsum` per tile, so the tile length enters the count M of the phase-contribution record (`method._phase_contributions`).

**`_SCALAR_BYTES`.** After one warm-up call, the traced memory still held by the kernel's output grew by 594 bytes per scalar between K = 1,024 and 8,192 at d = 1 and averaged 648 bytes per scalar at K = 65,536. Small grids also keep about 20 KB of fixed Python objects, which this per-scalar allowance does not cover and the entry `_KERNEL_CALL_BYTES` does. These sizes were measured with Python 3.12.14, Pydantic 2.13.5 and NumPy 2.5.2 on macOS arm64.

**`_KERNEL_CALL_BYTES`.** It covers Python objects of bounded total size that no size formula counts: the fixed objects of the output and of the returned records and, on the `expm_multiply` calls of the Schrodinger evaluation, the 2-element tuples of SciPy's sparse shapes that CPython keeps on its free list, at most 2,000, which tracemalloc counts as about 112 KB. The kernel reads its generator norms and compiled blocks one at a time (`method._generator_norms`, `native.raw_blocks`), so none of this grows with the step or block count.

After one warm-up call, the traced peak of `_execute_theory` exceeded the workspace that the kernel's size formulas allow, for the split-step evaluation less its whole transform-scratch allowance, by at most 156,775 bytes over the Schrodinger, split-step, one-hot IR-product and binary IR-product kernels. The traces used Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1 and Pydantic 2.13.5 on macOS arm64.

The cases were d = 1 and 2 with K = 2 to 64 and 2 to 2,048 steps, with the grid size times the step count at most `2**16` for the one-hot IR product up to `2**22` for the split-step evaluation, the initial states, `keep_state` and both coefficient rules at 32 and 512 steps, d = 3 with K = 2 and 4, d = 4 with K = 2, and up to 32,768 steps for the Schrodinger and binary IR-product kernels at d = 1. A second trace of the same cases without the one-hot IR product at K >= 32 gave at most 155,938 bytes.

The one-hot IR-product cases were traced with an earlier kernel that evaluated each block with `expm_multiply`, and the direct block actions of `theory._run_ir_product` have not been traced against this allowance.

**Schrodinger table and assembly charges.** The first broadcast addition to zero is exact. Finite binary64 sums satisfy the relative model even when their result is subnormal. Each assembly leaf has at most three roundings.

The absolute errors of at most r kinetic products and one potential product propagate through the addition and final scaling, and the final r products add their own error. The bound `eta/2*((r+1)*abs(dt)*(1+u)**2+r)` is at most U for `u=2**-53`. A symmetric perturbation and its exact trace shift have combined norm at most twice the perturbation norm.

The column-major COO fill and SciPy 1.18.1's ordered CSR duplicate reduction make the stored diagonal range zero. The scalar kinetic bound uses the computed `h*h` coefficients, including doubled periodic K=2 links. The SciPy state model remains conditional and first order.

**Restricted kinetic stencil construction work.** The count includes:

- Raw row, column and value writes and their separate integer-index checks cost 6S.
- Base, length, prefix, index, mask and gather/scatter passes cost at most (37d+3)D.
- The SciPy 1.18.1 conversion, checked by measurement, uses at most 22S+4M+9D+5 visits for index checks and possible casts, counting conversion, sorted/canonical scans, duplicate reduction and possible compaction.
- At most 32(d+1) scalar shape, stride, coefficient and loop-bookkeeping operations plus the five endpoints fit within 40(d+1) for d>=1.

One unit is an element or record visit in a named pass. Column-major fill gives sorted CSR rows. The check uses the boundary-free upper counts S=3dD and M=(1+2d)D.

**Fixed-pattern Schrodinger setup and fill work.** The setup and fill work counts the following:

- NumPy 2.5.2 `repeat` setup counts `arange`, `diff`, an optional count cast, count validation/summation and group traversal, plus z repeated outputs.
- Pattern equality visits z entries.
- `flatnonzero` counts and scans z Boolean entries and its branchless path can write z indices.
- The empty CSR initializes D+1 pointers.
- Each fill has two z-entry multiplications and D-entry potential multiplication, diagonal gather, addition, scatter-index validation and scatter writes. The integer get checks within its gather and the set has a separate validation pass.

**Dense QHD probability summary.** For `C=min(P,4096)` and T support tables, `H_decode=64C(d+1)+48C(T+2)+512(d+1)` when P is positive, and zero otherwise. It counts the chunk's intp coordinate arrays and table indices, its `(C, T+1)` term array, the Python lists of those terms that the row sums read, integer objects and descriptors on the qualified 64-bit stack.

Each chunk's iterator is released before constructing the next chunk, and the position array is released before selectors and mean gathers. The masses and marginals read the weights in tiles of at most 4096 entries, each a copied tile and its list of Python floats, 56 bytes per entry, with the mask and objective array live, which gives the third term. H0 covers fixed bookkeeping. Other held inputs are additional. This formula excludes sparse-point and object-count routes, allocator arenas and process RSS.

**Support-table metadata and serialization allowances.** `H_tables` covers two sets of SupportValues records at 2048 bytes per record (an inventory of 1396 bytes: the object, field dictionary and field-name set, measured at 1080 bytes, the wrapper, a hash, a cached content hash, three extrema and the support-tuple header), 2048 bytes per table for the shared owning-array and view headers, the compiler's wrapper, the source support tuple and up to six construction and cache mapping entries at 256 bytes each, 24 bytes per support entry in at most three tuples, their integer referents and 256 bytes per coordinate-array header.

`H_json,arrays` covers, in the content hash of the reconstruction, each table's reference and the dictionaries of its own content hash, its support and shape lists and string headers, each initial vector's digest dictionary, and the item pointers of the support lists with their integers.

**Support-table evaluator allowance.** A primitive with complex intermediates or hidden storage lies outside it. The traced peak of one evaluator call was 131,968 bytes at b = 4,096, 1,573,664 at 65,536 and 25,166,624 at 1,048,576, about 24 bytes per entry against `8 (N_S + 2)` = 776 and 936. The traces used the shifted Ackley objective of `examples/generators/qhd_scientific.py` extended to d = 4 and 5 variables with K = 16, one support of `N_S` = 95 and 115 nodes (Python 3.12.14, NumPy 2.5.2 and SymPy 1.14.0 on macOS arm64).

**`compiler.SUPPORT_BLOCK_ENTRIES`.** The value is the number of entries of a support table, or of grid points of a reference scan, that one NumPy evaluation covers. A table or scan of at most `2**16` entries is evaluated in one block, and a larger one in consecutive blocks of `2**16` entries in C order. For the five-variable support with `N_S` = 115 nodes of the entry "Support-table evaluator allowance", the evaluator allowance of one block is `8 * 2**16 * 117` = 61,341,696 bytes, against a traced evaluator peak of 1,573,664 bytes at that block size. Each block adds a fixed cost of about `N_S + d` NumPy calls, small beside the evaluation of `2**16` entries.

**`refinement.DENSE_READOUT_POINTS`.** A larger grid is streamed in passes of `min(D, 4096)` points (entry `QHD_DECODING_PROBABILITY_CHUNK_SIZE`). The dense grid with its later mode workspace takes `48D + 24K + 65536` bytes for circuit amplitudes and `32D + 24K + 65536` bytes for classical amplitudes, at most about 48 MiB at this threshold, the order of the kept state that the caller already holds. `joint_mass_reads` counts D once for a dense readout and D for each streamed pass.

**`binary.CONSTRUCTION_CACHE_BYTES`.** The value is the largest byte total of the optional whole-model cache of one `BinaryModel`, which holds `min(2**30, max_bytes - B_base)` after the baseline `B_base` is checked against `max_bytes`. `2**30` bytes hold about four constructions of a table of `2**24` entries (16E+h bytes each) and many of smaller tables.

**`_FROZEN_ARRAY_BYTES`.** The value counts the `FrozenArray` wrapper beyond its element data and the one ndarray header of the array formula, the `frombuffer` root over its bytes: the object with its two `__slots__` entries, 48 bytes, the header of the `bytes` object that holds the elements, 33 bytes, and the private view above the root that the `FrozenArray` keeps, 112 bytes, measured with `sys.getsizeof` on 64-bit CPython 3.12.14 and NumPy 2.5.2, and its cached hash, a Python integer of at most 63 magnitude bits counted at 44 bytes. The private view keeps the stored header out of every exported view's base.

The allowance is counted once for each distinct saved rank-one vector, one per variable, in `_initial_state_bytes`, which with the array formula gives the allowance for the saved vectors, `8 d K + 357 d + 64`. Revalidated wrappers share the existing array storage.

**Grid coordinate validation within `_initial_state_bytes`.** This scratch fits the `320dK` coefficient of `_initial_state_bytes`. Grid validation precedes initial-state evaluation. The `4096(d+1)` term of `_initial_state_bytes` supplies the fixed-object allowance checked by measurement. The array formula is derived, while the object allowance is specific to CPython 3.12.14 and NumPy 2.5.2.

**`QHD_DECODING_PROBABILITY_CHUNK_SIZE`.** Refinement streams a kept-state grid of more than `refinement.DENSE_READOUT_POINTS` points in chunks of c = min(D, 4096) points, with a separate incremental allowance of `65536+1024d+(16d+128)c` bytes. Its 65536 equals the bookkeeping allowance H0 = 65536 of `src/nwqlib/evidence/_work.py::BOOKKEEPING_BYTES`. The 16d term lets the old and new coordinate blocks, d eight-byte indices each, coexist while the code that reads them advances, and 128 covers indices, complex gathers, probability arrays and that code's masks and selections.

The 1024 bytes per variable and the 128 bytes per point are untuned, with no recorded derivation. Joint mass uses one pass and paired split modes use two.

**QHD refinement kept-state readout and held-readout allowances.** The 24K bytes are the scratch of the one-hot index builder, three K-entry int64 vectors of local indices, their register offsets and the resulting bit masks, and are also counted for binary and classical readout. The 65536 bytes equal the bookkeeping allowance H0. The held term is added to the bytes of every live kept state, source table, saved initial vector and marginal array, and covers the current coordinate and marginal rows. The 48 and 32 bytes per grid point, the work coefficients and the coefficients 80, 512 and 32 of the held term are untuned, with no recorded derivation.

**One-hot rotation census inventory.** `L(b)=32+4 ceil(max(1,b)/30)` is the CPython integer allowance. The qualified rate per magnitude key covers Counters, temporary projector gate slots, sorting and result validation. Source tables and saved vectors use the metadata inventories, with the step allowances, the schedule record and `onehot_schedule.derivation_bytes` for deriving one step's blocks. The check applies to every one-hot rotation count and can raise the minimum bytes of inspection. These named-allocation allowances exclude process RSS and arbitrary symbolic or Qiskit internals.

**`qhd/binary.py::_model_metadata` and `_model_reservation`.** With R=d+T phase tables of E_t entries and n_t=log2(E_t), A=sum E_t, M total potential support positions and u distinct widths, model bytes are:

```text
16A+sum_distinct_n 8*2**n+sum_t(E_t-1)+H_model
```

The metadata allowance is:

```text
H_model=65536+sum_t[4096+8L(4200+n_t)]+[16+L(bit_length(max(0,d-1)))]M+64d+256u+H_QFT
```

Here `L(v)=32+4ceil(max(1,v)/30)`, and the QFT term is:

```text
H_QFT=256+32g+56b+64w+192C_p+L(bit_length(max(0,b-1)))*(b+2C_p+2w)
```

In this term:

- b=log2(K),
- m is the accepted AQFT cutoff (`m=min(aqft_cutoff,b-1)`, with `m=b-1` for None),
- `C_p=m*b-m*(m+1)//2`,
- w is the optional swap count (`w=b//2` for swaps and zero for relabel),
- `g=b+C_p+w`.

Latest constructions use `sum(16E+h)`. The bytes set aside for building are the maximum of `80E+h` and, for every Walsh-capable potential, `[192+2L(2200+2n)]E+h` for the simultaneous normalization-loss Fractions. Here `h=4096+16s+8L(4200+n)`, with s the table's support size. Phase use sets aside `64E_max`. Optional cache entries share at most `CONSTRUCTION_CACHE_BYTES` of the remainder after the caller's resident data and the complete baseline (entry `binary.CONSTRUCTION_CACHE_BYTES`).

**`qhd/method.py::_binary_source_reservation` and `QHD.plan`.** With B=N(d+fT), J=N(d+fM), f=1 or 2, `H_tables=65536+6144T+(24+L_d)M+256d` and `L_d=L(bit_length(max(0,d-1)))`, source bytes are:

```text
8sum_potential E+H_tables+8dK+357d+64+768N+4096B+(32+L_d+12digits(max(0,d-1)))J
```

Planning adds `8dK+120d+40` and 16 bytes per grouped symbolic-term list position.

Planning releases its model before prospective quantum inspection and checks `B_plan+B_census+B_local`. Classical binary `ir_product` planning also checks the baseline used by `theory.run_binary_product`:

```text
B_source + 48D + 16(sum_potential E_t + K + E_max) + B_local
```

Here `D=K**d`, `E_max=max(K,E_1,...,E_T)` and `B_local=model+latest+max(build,use)` uses the chosen cutoff, swap policy and potential-Walsh setting. The content-hash encoding of arrays has the separate check `B_plan+I`. Symbolic expression payloads and process RSS keep their separate scope.

**`qhd/native.py::_binary_native_bytes` and `construct_qhd`.** `construct_qhd` checks the circuit-construction phase against `max_bytes` before it allocates: the source records, the model baseline and `2*(16384+256G+16dK)+W_native`. Here G counts the instruction positions that the Plan's recorded blocks and the chosen initial preparation create, dense nested definitions included, and `16dK` is the amplitudes of a Qiskit preparation. Planning records the same total as the chosen workspace and does not refuse on it.

One block's padding, wrapping, Gray-code and Walsh-list arrays are counted by:

```text
W_native=65536+(320+L(n_max))*E_max+256*n_max*(1+digits(max(0,d*b-1)))
```

Later Qiskit synthesis and process RSS are outside it.

**`QHD._admit_symbolic_work`, symbolic-expansion bytes.** The count bounds formal terms only for constants, symbols, Add, Mul and nonnegative integer Pow. General function rewrites, denominator expansion, coefficient digits and temporary expressions are outside its memory scope. The later node check counts table evaluation after expansion.

### QHD rotation law

These formulas describe the chosen synthesis model and are separate from measured compiler output, like the shared [circuit-free synthesis laws](#circuit-free-synthesis-laws). Revisit them when the construction or compiler changes, using independent matched-workload evidence.

The one-hot QHD rotation formula (`src/nwqlib/algorithms/qhd/resources.py::rotation_population`) counts the rotations of Qiskit 2.6.0's definitions of the emitted gates. With up to four controls, `MCPhaseGate` applies MCRZ gates, whose fixed parts are the 7 T gates of each Toffoli of `synth_mcx_n_dirty_i15` (`_mcx_rotations`). From five controls it is `synth_mcp_noaux_sp22`, whose controlled RX gates add `8 s - 20` exact T gates and `4 ((s - 3)**2 - 1)` arbitrary rotations at fixed angles from pi/8 down to `pi/2**(s - 2)` on s qubits (`_projector_slots`).

The formula and its test `test_projector_rotations_match_the_qiskit_definitions` in `tests/test_qhd_resources.py` compare these with the expanded definitions. Revisit when that test fails after a Qiskit upgrade.

`T_PER_PRECISION_BIT = 3` in the same module is the leading coefficient of the typical Ross–Selinger T count `3 log2(1/eps)` of one Rz synthesized to operator error eps ([Ross and Selinger (2016)](https://arxiv.org/abs/1403.2975v3)). It is used with intercept zero because neither that result nor NWQEC 0.1.2 supports a finite intercept. The resulting T estimate is labeled `estimate`.

On one small QHD circuit the estimate was 392.9 against 348 T and T-inverse gates compiled by NWQEC 0.1.2 at the same budget ([Fault-tolerant resources](algorithms/qhd.md#fault-tolerant-resources) in the QHD guide, measured with Python 3.12.14 and Qiskit 2.5.2 on macOS arm64). Revisit with a qualified synthesis formula or a calibration that the library uses.

## Subroutines

These constants belong to the shared subroutines: exact dense synthesis, QSP, product formulas, block encodings, state preparation, the projected eigensolver and the linear-algebra work formulas.

### Circuit-free synthesis laws

The following formulas describe the chosen synthesis model. They are separate from measured compiler output. Revisit them when the construction or compiler changes, using independent matched-workload evidence.

#### Size of one exact dense synthesis

`_dense_synthesis.dense_synthesis_size` gives the classical cost of one exact synthesis `_dense_synthesis.dense_unitary_circuit` on m qubits, with M = 2**m:

- `113 M**3/4 + (m**2 + 16 m + 512) M**2` work units (NWQLib's count of planned classical operations),
- `320 M**2 + 65536` working bytes,
- `352 M**2 + 16384` kept bytes.

The units are those of the dense-completion work in the row "Dense block-encoding arrays and work" of [Block encoding, LCU and multiplexors](#block-encoding-lcu-and-multiplexors). A product of h-square matrices counts `h**3` units, and an SVD or Schur factorization counts `8 h**3`.

A generic block-ZXZ step on an s-square block costs `113 (s/2)**3` units and passes four half-size blocks on, so the recursion stays below `(113/4) M**3`. Each of at most `M**2/16` two-qubit blocks is allowed 8192 units for its A.2 work, which stays below 7200 units also with the blocks that a failed batch of `_dense_synthesis._apply_a2` discards. The elementwise passes stay below `(m**2 + 16 m) M**2`. The kept-byte formula allows 256 bytes for each of at most `11 M**2/8` instructions.

Kept circuits, rebuilt from their gate lists in a fresh process, held 124 to 173 bytes of resident memory per instruction for m = 3 to 9. The kept-byte formula was 1.7 to 5.6 times that memory for m = 2 to 9, 2.0 times at m = 8 and 2.2 times at m = 9. The traced working peak stayed at or below 0.54 of its formula for m = 1 to 9, and 0.45 for m = 6 to 9, with Haar-random, near-identity and block-diagonal inputs.

A Haar-random input took 0.12 s at m = 7, 0.57 s at m = 8 and 2.6 s at m = 9 on an Apple-silicon Mac with one thread. At m = 8 and 9 this is 0.65 to 1.1 s per 1e9 units.

`_dense_synthesis._A2_BATCH = 32` is the largest number of consecutive two-qubit blocks for which the A.2 loop computes the Weyl frames in one stacked call. It keeps the arrays of one batch near 100 KB. Without a cap, the synthesis at m = 9 took the same time.

`qiskit_compat.dense_synthesis_widths` lists the syntheses that a rewrite would make, without making them.

These checks count the syntheses against their limits:

- QLS counts the forward and the adjoint synthesis of a controlled dense query, which a Run builds once each, against `max_work` and `max_bytes` at planning (`src/nwqlib/algorithms/qls/host_planning.py::_admit_query_synthesis`).
- LCHS counts one synthesis per physical `dense_exact` branch with address bits and at least two system qubits, and the syntheses of a dense-dilation QSP child (`src/nwqlib/algorithms/lchs/parameters.py::_dense_child_syntheses`), against `max_select_work` and `max_bytes`.
- The QSP evolution and joint-generator builders check their own `max_work` and `max_bytes`.
- The MPS builder checks its at most `layers * (n - 1)` two-qubit syntheses against its `max_svd_work` and `max_bytes`.
- Circuit construction inside a Run and a backend that translates a circuit to its gate basis check theirs against the physical memory before they start and count them in `ExecutionTrace.synthesis_work`.

Revisit when `_qsd` or `_apply_a2` changes its steps or when Qiskit changes how a circuit stores standard gates.

#### Control count for whole-matrix synthesis

`_dense_synthesis.AUTO_WHOLE_MATRIX_MAX_CONTROLS = 1`, called K, is the largest number of controls for which the `"auto"` choice of control construction (`DenseExact.control_route` of LCHS, `dense_control_route` elsewhere) synthesizes the whole controlled matrix (`controlled_unitary_circuit`) instead of controlling each gate of the synthesized unitary ([Exact dense synthesis](development/dense_synthesis.md#dense-control-route)). K is chosen on the classical cost that the checks count.

For an M-square unitary with k controls, the whole-matrix synthesis costs about `11 (2**k M)**3` work units by `controlled_synthesis_size`, about `88 M**3` with one control and `704 M**3` with two, against about `28 M**3` for `dense_synthesis_size` alone. Its bytes grow as `(2**k M)**2`, four times per added control.

For Haar-random unitaries on 2 to 5 qubits (Qiskit 2.5.2), the whole-matrix synthesis took 3.2 to 4.0 times fewer CX than the gate-wise construction with one control, 3.6 to 3.8 times fewer with two and 1.9 to 2.1 times fewer with three. With one or two controls it was also faster to build and transpile to CX and U gates on 3 to 5 qubits.

With four controls the gate-wise construction took fewer CX, counted after `transpile` at optimization level 0 with its default `qubits_initially_zero=True`. It took 15.5% to 19.0% fewer with the `random_unitary` seeds 10 n + 4 for n = 2 to 5 qubits, and 15.5% to 23.9% fewer over the seeds 10 n + 4, 10 n + 104 and 10 n + 204.

With one control the whole-matrix work is of the same order as the synthesis alone for a CX saving of 3 to 4 times. With two controls the saving stays near 3.7 times, but the work is about `704 M**3`. A controlled QLS query of a dense dilation of 64 padded coordinates would then need about 3.2e9 units, above an explicit `max_work=1_000_000_000`, where the gate-wise construction needs 2.4e8.

With two controls the formulas also give the whole-matrix synthesis `256 (4 M)**2` working and `176 (4 M)**2` kept bytes, against `320 M**2` and `352 M**2` for the synthesis alone. That is about 12.8 times as many working bytes and 8 times as many kept bytes for large M (12.65 and 7.98 times at M = 128). Each further control multiplies the whole-matrix work by 8 and its bytes by 4. The saving falls to about 2 times with three controls.

`"whole_matrix"` is available for any control count, and the construction limits count its cost (`controlled_synthesis_size`). Revisit when `controlled_unitary_circuit` changes its cost or CX count, when Qiskit's control of a gate changes its counts (`CONTROLLED_U_INSTRUCTIONS`), or when a workload with two controls needs the CX saving.

#### Size of gate-wise control

In the gate-wise construction, when a composite gate that holds exact syntheses is controlled, Qiskit's `add_control` unrolls the composite and controls every synthesized gate, once for each place where the synthesis occurs (`qiskit_compat.dense_control_counts`). This control step has its own formula, the gate-wise control formula of `_dense_synthesis.gatewise_control_counts` and `gatewise_control_size`.

For one synthesis on m qubits with k controls, `gatewise_control_counts` bounds the gates that Qiskit unrolls (the gate count of `dense_synthesis_gate_census` plus the global phase) and the instructions that it emits.

`CONTROLLED_U_INSTRUCTIONS` and `CONTROLLED_RZ_INSTRUCTIONS` hold the number of instructions that Qiskit 2.6.0 emits for a U and an RZ gate with 1 to 64 controls. These numbers are measured because Qiskit's dirty-ancilla X synthesis has no published closed-form size. A CX and the global phase emit one instruction, and an H emits seven.

`gatewise_control_size` counts:

- `2048 gates + 16 instructions` work units,
- `1024 gates + 320 instructions + 65536` working bytes,
- `320 instructions + 16384` kept bytes.

The control step does no floating-point linear algebra, so its units were calibrated by time. Each unrolled gate costs one Python call, 6 to 16 µs with one control, and a U gate took up to 320 µs with up to eight controls (Apple-silicon Mac, one thread, Qiskit 2.5.2).

For Haar-random syntheses on 4 to 7 qubits with one to eight controls, Qiskit's control call took 4.4 to 35 ns per unit, and the synthesis took 1.6 to 15 ns per unit of its own formula. Both formulas are checked against the same limits, which count work units, not time. Per unit, the control call took 0.45 to 3.3 times as long as the synthesis on 4 qubits and 2.6 to 21 times as long on 7 qubits.

With these units an explicit QLS `max_work=1_000_000_000` allows a controlled dense dilation of 64 padded coordinates.

For example, in the test problem `_dense_select_problem` of `tests/test_lchs_resource_structural_law.py`, an LCHS `dense_exact` SELECT of 16 branches on 5 system qubits needs 7.1e7 units for its control steps, 2.5e7 for its syntheses and 8.2e6 for its branch exponentials. Its total, 1.04e8, fits an explicit billion-unit SELECT work cap. For generic homogeneous branches, that work cap and the address-slot limit allow up to 64 power-of-two branches at five system qubits. These counts are SELECT-stage projections, independent of spectral and PREP checks.

In circuits of one instruction kind, a parameterless standard gate held 40 to 59 bytes of resident memory, a gate with angles 123 to 177, an MCX gate 355 and an MCPhase gate 733. For 4 to 7 qubits and one to eight controls, kept controlled gates held 67 to 267 bytes per emitted instruction, below the coarse 320 bytes per instruction of the byte formulas.

`test_gatewise_control_tables_match_installed_qiskit` in `tests/test_synthesis_admission.py` recomputes the tabulated counts. Revisit when those tests fail after a Qiskit upgrade, when `qiskit_compat.controlled` changes its construction, or when a workload needs a control step that these units count far below its time.

#### CX counts of multi-controlled X gates

`MCX_CX_BY_CONTROLS` in `src/nwqlib/subroutines/_mcx_counts.py` gives the CX count of an X gate with `1 <= k <= 64` valued controls. Entry k is the CX count of NWQLib's `controlled(XGate(), k)` after Qiskit 2.6.0 transpiles it without ancillas to basis `cx,u` at optimization level 0, which is the logical circuit before routing. Open and closed control states give the same count.

The counts are 6 CX at k = 2, 14 at k = 3, 36 at k = 4, 82 at k = 5, 362 at k = 10 and 2402 at k = 25, so no per-control constant describes them. Up to 32 controls, Qiskit synthesizes the gate with `synth_mcx_noaux_sp22`, which uses Qiskit's dedicated CX, Toffoli, C3X and C4X circuits up to four controls and the construction of [da Silva and Park (2022)](https://doi.org/10.1103/PhysRevA.106.042602) from five, with `4k**2 - 4k + 2` CX. Above 32 controls it uses `synth_mcx_noaux_hp24`, which has no published closed-form CX count, so the table holds the values.

The module imports nothing, so the circuit-free formulas of QLS and LCHS read the table without importing Qiskit. Every count read from it is recorded as an estimate, because another Qiskit version can synthesize the gate differently. A gate with more than 64 controls has no CX formula.

In QLS, `_primitive_cx_law` in `src/nwqlib/algorithms/qls/quantum.py` counts the CX of each X gate with `2 <= k <= 64` controls in the Program, such as the projector flips and the `Q_b'` and `A_t` predicates. A singly controlled X is exactly one CX. Other controlled primitives and controlled queries have no CX formula. Only the Hermitian inverse construction can therefore reach a concrete CX total, and there the table enters through the projector flips of an encoding with at least two block ancillas. The shortcut circuits and the dilation of a non-Hermitian inverse report an unknown total.

The LCHS SELECT formulas read the table for the multi-controlled X gates that Qiskit adds when it controls a branch (`native._controlled_gate_cx`). The CX counts of the QSP constructions read it for the projector toggles, walk reflections and lift gates that these constructions emit (`qsp/evolution._shared_gate_cx`, `qsp/evolution._qubitized_gate_cx`).

`test_multi_controlled_x_cx_table_matches_installed_qiskit_synthesis` in `tests/test_mcx_counts.py` recomputes every entry with the installed Qiskit. Revisit when that test fails after a Qiskit upgrade, or when the gates move to an ancilla-assisted construction with a closed-form count.

#### Gate-slot bound of the MPS outer PREP

The gate-slot bound of the MPS outer PREP is `3 * layers * max(0, n - 1)` CX. In `mps_to_circuit`, every layer truncates to rank at most two and the last site has right bond one, so at most n-1 local two-qubit unitaries are emitted. `_dense_synthesis.dense_unitary_circuit` synthesizes each exactly to rounding with at most three CX. Initial preparation and LCU preparation have separate provider/layer inputs, and the latter has multiplicity two. This circuit-free bound describes the chosen construction before hardware routing. Early rank-one termination can reduce the cost of the built circuit.

### Dense synthesis rounding window

`ROUNDING_WINDOW = 2**-46` in `src/nwqlib/subroutines/_dense_synthesis.py` is the largest deviation that the exact dense synthesis of controlled gates, of the translation to a backend's gate basis and of MPS preparation treats as zero or as an exact special value:

- a Weyl coordinate from a multiple of pi/4,
- a one-qubit rotation from the identity,
- an off-diagonal block entry from zero,
- an entry of a block's deviation from a multiple of the identity from zero.

A replaced coordinate changes the operator by at most this amount in operator norm, an omitted one-qubit gate by at most 1.5 times this amount, and a dropped block entry changes one entry by at most this amount.

The value is 128 unit roundoffs (u = 2**-53). For exactly special inputs these quantities come out of the factorizations at about 1e-16, so the window recognizes them. A deliberate deviation such as a Weyl coordinate of 1e-12 is far outside the window and keeps its gates. A larger window would drop real rotations. A smaller one would only cost CX for special inputs, not accuracy.

For `U = expm(-i t G)` with random Hermitian G, t from 1e-10 to 10 and one to five qubits, the largest entry error measured was 14 u times the dimension, and `tests/test_dense_synthesis.py` checks 64 u times the dimension. Revisit when the synthesis changes or a workload needs special inputs recognized at a coarser precision.

### QSP phase synthesis and evolution targets

Each definition includes a rationale comment.

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| `QSP_SOLVER_RESIDUAL_TOLERANCE` | 1e-12 | `src/nwqlib/subroutines/qsp/phases.py` | Default acceptance threshold for the coefficient one-norm of the polynomial rebuilt from the synthesized phases, in the normalized target frame. It is a solver control, not a total Hamiltonian-evolution error bound. Revisit for a different floating-point precision. |
| `QSP_EVOLUTION_TARGET_CAP` (`evolution.py`) | 0.999 | `src/nwqlib/subroutines/qsp/evolution.py` | Canonical synthesis needs a cap strictly below one, its ideal discretization bounds grow as the cap approaches one, and a lower cap costs amplitude in the oblivious amplitude amplification. Revisit when the shared real QSVT target or its phase synthesis changes. Details in the note below the table. |
| Chebyshev norming grid (`phases.py`) | `64(d+1)` Chebyshev-zero nodes on [-1,1] | `src/nwqlib/subroutines/qsp/phases.py` | The shared code of the target cap and of the QLS and LCHS rescales uses Satz 2 of [Ehlich and Zeller (1964)](https://doi.org/10.1007/BF01111276), Eqs. (12)–(14), with factor `sec(d pi/(2N))`. At this density its inflation is at most `sec(pi/128)-1 ~= 3.01e-4`, below one third of the headroom 1e-3 that the default `QSP_EVOLUTION_TARGET_CAP` leaves. The implementation evaluates the exact-arithmetic inequality in binary64. |
| QSP preparation defaults (`evolution.py::prepare_qsp_evolution`, `phases.py::solve_wx_qsp_phases`, `phases.py::solve_laurent_qsp_phases`) | `residual_tolerance` 1e-12, `max_fft` None and `max_bytes` None (the physical memory) | `src/nwqlib/subroutines/qsp/evolution.py`, `src/nwqlib/subroutines/qsp/phases.py` | These are explicit controls. No default caps the polynomial degree or the transform length. Details in the note below the table. |

**`QSP_EVOLUTION_TARGET_CAP`.** The cap is the common circle cap of the cosine and sine targets of `prepare_qsp_evolution`, fixed before either parity solve. The exact cosine reaches \|f\| = 1 at x = 0, and the exact sine does for tau >= pi/2, while their finite truncations need not stay at or below one. LCHS `QSPBlockEncoding(route="auto")` compares this cap with 0.99, 0.9375 and 0.5 by the CX count of each construction before any phase is synthesized.

**QSP preparation defaults.** `build_qsp_evolution_encoding` takes the same `residual_tolerance`, and LCHS derives its per-parity target ([Shared-route phase target](algorithms/lchs.md#shared-route-phase-target)). The transform length doubles until the reconstructed residual meets the tolerance. The doubling stops with an error in these cases:

- after a miss at a length that an ideal-arithmetic bound calls sufficient,
- at an explicit `max_fft`,
- when the arrays of the next length would exceed `max_bytes`.

`max_bytes` bounds the dominant arrays of each attempt and of the Jacobi–Anger Bessel table before they are formed, and `max_fft` is an optional cap on the transform length. Bytes bound known simultaneous arrays rather than process RSS or vendor workspace.

`python docs/scripts/qsp_phase_solver_sweep.py --evolution` runs `prepare_qsp_evolution` with its default controls at each point of a `tau` x `epsilon` grid, and each preparation synthesizes both parity targets. On the default grid, `tau = 0.05, 0.10, ..., 10` at `epsilon` 1e-2, 1e-3, 1e-4, 1e-6 and 1e-9, all 1000 preparations succeed at the cap 0.999, with degree at most 26, coefficient residual at most 9.99e-13 and at most 15 transform attempts for the two parities together. The sweep took 3.6 s (Python 3.12.14, NumPy 2.5.2 and SciPy 1.18.1 on an Apple M3 Max).

### Trotter error bounds and Pauli commutation tables {#other-numerical-guards}

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| Trotter-bound imaginary coefficient window | 1e-12 absolute | `src/nwqlib/subroutines/trotterization/error_budget.py::_validated_terms` | Same window as the Qiskit Pauli-rotation construction in `src/nwqlib/subroutines/hamiltonian_evolution/pauli_evolution.py`. It accepts the residues near 1e-17j that library constructions leave on exactly Hermitian operators and rejects genuinely complex coefficients. It is absolute, not relative to the coefficient scale. Revisit for operators whose coefficients are far from unit scale. |
| `EXACT_CENSUS_WORD_TESTS` | 1,300,000,000 logical nested word tests | `src/nwqlib/subroutines/trotterization/error_budget.py::choose_variant`, `census_structure`, used by `_bound_coefficient_evaluation`, `src/nwqlib/algorithms/qpe/powers.py::_census` and `src/nwqlib/algorithms/lchs/time_independent_terms.py::_node_bound_coefficients` | Selection threshold of the second-order Pauli-triangle expression, never a rejection limit. The threshold sits just above the 1,280,549,200 word tests of a 2500-term table. Revisit when a measured census of this implementation departs materially from that scale, or when the census routine changes. Details in the note below the table. |
| `_PAIR_TILE` | 32 pairs | `src/nwqlib/subroutines/trotterization/error_budget.py::coefficient_up` | The tile sets the scratch size only. The value 32 is an engineering choice. Revisit when the mask routine changes. Details in the note below the table. |
| Pauli commutation table work and bytes | Work `G + K*V`, bytes `80p+16pw+3pq+8E+128p+64Kp`, plus `16Kp` for the relaxation or `40*T*w` for the full expression, with G, V and T in the note below the table | `src/nwqlib/subroutines/trotterization/error_budget.py::census_work`, `census_bytes`, `pair_rows` | The work counts word visits of the mask tests and one visit per magnitude contribution. It is a proxy for explicit work limits, not a timing. Revisit when the census routine or its arrays change. Details in the note below the table. |
| Pauli commutation table check of the public Trotter helpers | `bound_variant="auto"`, `max_work=None` (no limit) and `max_bytes=None` (the physical memory). Label conversion takes `128*p*(q+1)` bytes, checked against `max_bytes` before conversion, and `16*p*(q+1)` logical preparation work, plus `p*q` label visits for packing | `src/nwqlib/subroutines/trotterization/error_budget.py::_bound_coefficient_evaluation`, used by `trotter_bound_coefficient`, `evaluate_trotter_bound` and `select_trotter_step_count` | Explicit limits only. A rejection of the full second-order expression, chosen or requested, also states the work or bytes of the relaxation, which the caller can request. Revisit when the label conversion or the census routine changes. Details in the note below the table. |
| Fourth-order two-block Pauli scan | In addition to norm-bound preparation, `3*p*(q+1)+4*q` logical work units for `p` terms on `q` qubits. The extra storage estimate counts four pointers and two integer masses per qubit, with the integer size bounded from the supplied coefficients. | `src/nwqlib/subroutines/trotterization/_two_block.py::two_block_coefficient` | The scan checks the axes, accumulates site masses and bounds opposite-block overlap. Revisit these counts if the label traversal or the representation of a site changes. [Cost and limits](api/subroutines/trotterization.md#cost-and-limits). |
| Trotter dense-comparison tolerance | 1e-12 relative | `tests/test_trotterization.py::_DENSE_TAIL_SUM_REL_TOL` | The anchor and seeded tests compare the Pauli-triangle coefficient W_up, an outward upper bound on the exact rational W for either bound variant, with the dense commutator sums of the same Hamiltonian. Revisit when the fixtures, their generation or the dense helpers change. Reason in the note below the table. |
| `PAULI_COEFFICIENT_RTOL` | 1e-12 | `src/nwqlib/subroutines/pauli_decomposition.py` | Scale-covariant pruning of matrix-decomposition roundoff. The sum of the absolute values of the removed coefficients is propagated and deducted from product-formula error budgets. The tolerance also sets the LCHS node cutoff, over all labels with the identity included, so a large identity beside a small term can remove that term. Details in the note below the table. |
| `hamiltonian_evolution/pauli_evolution.py::_matched_xx_yy` | imaginary window `1e-12` | `src/nwqlib/subroutines/hamiltonian_evolution/pauli_evolution.py` | Absolute window, in the coefficient's units, below which the imaginary part of an XX or YY coefficient is discarded before the pair uses one `XXPlusYYGate`. QHD kinetic coefficients are real. A larger imaginary part sends the block to the general Pauli-evolution construction. Revisit for a relative window or another precision. |

**`EXACT_CENSUS_WORD_TESTS`.** For p ordered kept terms on q qubits, with w = ceil(q/64) mask words and e_i the anticommuting partners j > i of term i, the full expression tests every k > i, k = j included, for each anticommuting pair. It therefore makes w*N(A) word tests with N(A) = sum_i e_i (p-i-1). The pair scan gives this count before any nested test.

`bound_variant="auto"` takes the full expression when `N(A)*max(w, K)` is at or below the threshold and the degree-capped relaxation above it, where K is the number of weightings contracted with the same nested masks, the distinct k-nodes of an LCHS table and one elsewhere. K weightings make `K*N(A)` weight products beside the `w*N(A)` word tests, so the count keeps the nested work `w*N(A) + K*N(A)` within 2,600,000,000, the work that one weighting at w = 1 is allowed. Counting a weight product like a word test is a modeling choice without a measured cost ratio.

For example, at w = 1 and N(A) = 80,918,050, the count of the 1000-term table in the timings below, 16 weightings take the full expression and 17 the relaxation.

At second order an explicit variant is kept, and first order has only pair terms, recorded as `"exact_census"`. The count does not depend on memory, time, machine or byte limits. A limit that the chosen expression exceeds rejects it with the requirement. LCHS counts the shared union structure of its k-nodes once, because the nested masks are formed once and reused by every node contraction, and all nodes of one table take the same expression.

An earlier implementation of the full expression with a stored table of term triples took the times below on random 20-qubit Pauli sums of 2- to 4-local terms, on a machine that was not recorded. The counts were replayed from the saved input generators. The timings come from that implementation, not from this one.

| Terms p | Word tests | Time |
| --- | --- | --- |
| 1000 | 80,918,050 | 0.41 s |
| 1500 | 270,132,409 | 1.56 s |
| 2500 | 1,280,549,200 | 7.5 s |

A random 400-term, 12-qubit Hamiltonian of 2- to 4-local terms for QCELS makes 7,286,537 word tests and uses the full expression with 630 common steps, both under the default memory limit and under `max_bytes=50_000_000`, where a memory-based choice of the relaxation gave 870.

**`_PAIR_TILE`.** The full expression forms the nested masks of 32 anticommuting pairs of one row at a time against all later terms and contracts them with the magnitudes of every node. These masks take at most `40*32*p*w` bytes in `census_bytes`, which counts the largest tile that the pair rows can form. Each nested mass is one sum over the later terms, each row of pairs one reduction and the coefficient one reduction over the rows, so the value does not depend on the tile.

**Pauli commutation table work and bytes.** Value: G and V depend on the expression, with `P = p(p-1)/2`, E anticommuting pairs, `N = N(A)` and K node weightings:

| Expression | G | V |
| --- | --- | --- |
| Order one | `G = w*P` | `V = E` |
| Relaxation | `G = w*P` | `V = 2p+4E` |
| Full expression | `G = w*(P+N)` | `V = E+N` |

In the byte term `40*T*w` of the full expression, `T = max_i min(32, e_i)(p-i-1)` is the number of mask entries in the largest nested tile, zero without anticommuting pairs.

Reason and revisit condition: The bytes estimate the dominant arrays:

- the census inputs,
- the masks,
- the label codes and two temporaries that the mask packing holds,
- the pair rows and their array headers,
- the scaled magnitudes and per-row partial sums of K weightings,
- the suffix and degree vectors of the relaxation,
- one tile of nested masks.

In 45 cases with p from 120 to 800, q from 7 to 70 and K from 1 to 64, random tables and tables of commuting IZ labels with no anticommuting pair, the estimate was 1.10 to 2.19 times the traced allocation peak of the census and its K contractions (tracemalloc, Python 3.12.14 and NumPy 2.5.2 on an Apple M3 Max). The estimate is not process RSS. `pair_rows` checks its rows against the limit as they grow.

**Pauli commutation table check of the public Trotter helpers.** The conversion bound covers the rendered-label list, source tuples and complex scalars, and validated tuples and real scalars. With `max_work`, the conversion and the `w*P` pair tests are checked before the labels are converted, and the conversion plus the work of the chosen expression is checked after the pair scan and before any nested test.

**Trotter dense-comparison tolerance.** For these inputs the dense sums' magnitude bound B is below 5 W and their evaluation errs by at most gamma_256 B, so a relative allowance below 1.43e-13 covers the roundoff of both sides and of the comparison, derived in the comment at the constant. The allowance stays eleven orders of magnitude below the 13.64% to 50% decrease of W that a lost factor causes on the tight two-qubit anchor.

**`PAULI_COEFFICIENT_RTOL`.** A fixed-step run reports the sum of the absolute values of the removed coefficients as `trotter_pruning`, in the [error frame](glossary.md#error-frame) of the physical solution (the solution in the problem's own scale and units). That value is one component and enters no total.

### Block encoding, LCU and multiplexors

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| Dense-dilation normalization relative slack | 1e-12 times alpha | `src/nwqlib/subroutines/block_encoding/core.py::_DENSE_ALPHA_RELATIVE_SLACK` | LAPACK's SVD is backward stable, so a computed norm, and an alpha taken from it, can fall a few units in the last place below an entry magnitude or the exact norm. 1e-12 is about 9000 unit roundoffs, which covers that error at the dimensions a dense dilation serves, while a larger deficit is rejected with both raw values in the message. Revisit for a different precision or SVD error model. Details in the note below the table. |
| banded structure-detection `atol` | 1e-12 x max(abs(A)) | `src/nwqlib/subroutines/block_encoding/banded.py` | Relative equality test for circulant structure under an explicit `"banded"` request. In exact arithmetic a nonzero finite factor `a` on A multiplies this window and the band magnitudes by `abs(a)`, so the same bands are selected and alpha is multiplied by `abs(a)`. Revisit for a changed precision or detector. Details in the note below the table. |
| `block_encoding/core.py` | `64*eps*max(1,n,terms,bands)` | `src/nwqlib/subroutines/block_encoding/core.py` | Untuned relative window for comparing candidates in circulant classification. The exact rational residual is separately computed. The automatic choice of encoding accepts a residual within this window times the input Frobenius norm and includes its upper bound in `error_bound`. Dense automatic detection uses `64*eps*max(1,n)*max(abs(A))`. The window alone is not a certificate. Revisit for changed accumulation or classification algorithm. |
| `block_encoding/core.py::_admit_pauli_plan` and `_circulant_classification_work`, planning a Pauli SELECT and the rational circulant classification of m kept terms on n qubits with b = min(m, 2**n) candidate bands | Work `C(n,m,b)` plus `mn + 2n(m + aP)`, bytes `B_held + 16mw + 2P + 32m` | `src/nwqlib/subroutines/block_encoding/core.py` | These units are proxies for the check before running, not timings or equal-cost CPU operations. Planning forms no SELECT table. Revisit for a changed classifier, Pauli planning arrays or SELECT table builder. Details in the note below the table. |
| Dense block-encoding arrays and work | `max_work` default None (no limit), `max_bytes` default None (the physical memory) | `src/nwqlib/subroutines/block_encoding/core.py::_admit_dense_input` | Work and bytes of dense conversion, Pauli classification, SELECT table construction and dense completion, checked before each step against an explicit `max_work` and against `max_bytes`. Revisit when the completion's arrays change or when an allowance rejects an input that the counted arrays would allow. Details in the note below the table. |
| LCU size laws | `max_work` default None (no limit), `max_bytes` default None (the physical memory) | `src/nwqlib/subroutines/lcu/core.py::_admit_lcu` | Coefficient, PREP and dense SELECT sizes, checked by `_admit_lcu` before any matrix conversion or synthesis. Revisit when the dense SELECT or the exact synthesis changes its construction, or when Qiskit changes how a circuit stores standard gates. Details in the note below the table. |
| `analytic_prep.py::_NODE_BATCH` | 4096 nodes | `src/nwqlib/subroutines/block_encoding/analytic_prep.py` | Nodes per Clenshaw batch of the MP1 probability pass of the analytic kernel PREP, or d + 1 when the degree is larger. Each batch holds a few float arrays of this length, and the Python loop over the coefficients runs once per batch, so a small batch makes many short loops for a small degree. The value is an engineering choice, not a tolerance. Revisit for another probability pass. Details in the note below the table. |
| `_multiplexors.py::_affine_angle_tolerance` | `gamma_(2k+1)` | `src/nwqlib/subroutines/_multiplexors.py` | A larger residual keeps the generic multiplexor under automatic SELECT and raises for an explicit structured request. Revisit for changed arithmetic or supported precision, other code that produces such tables, or a rejected table built from exactly affine data. Reason in the note below the table. |

**Dense-dilation normalization relative slack.** The check compares a planned alpha with a computed value that is at most the spectral norm in exact arithmetic, the largest entry magnitude or the largest singular value of the already-required SVD, at the operator's scale. Planning, the explicit dense-dilation plan and the constructor use this one rule (`_require_alpha_covers`). This is a numerical acceptance tolerance, not an additional reference decomposition.

**banded structure-detection `atol`.** A zero matrix has no bands and is rejected. Passing this test does not make A a circulant, so the actual residual, including the whole diagonal of a dropped band, enters `error_bound`.

**`_admit_pauli_plan` and `_circulant_classification_work`.** The classification work counts logical visits:

```text
C(n,m,b) = (n+32)m + 4(n+1)mb + 16b + 2b ceil(log2 max(1,b)) + 32
```

The visits are for label parsing, band accumulation, the m*b term-band trace calls with 4n carry transitions and four rational operations each, band records and the offset sort. This work is added to the planning work `mn + 2n(m + aP)` for P = 2^a padded addresses, which covers the packed X and Z masks and the dependency tests of the unsigned and signed tables.

The bytes count the two packed masks of w = max(1, ceil(n/64)) words, `16mw`, and one qubit's letter codes, comparison and extracted mask words, `2P + 32m`. They come on top of `B_held`, the caller's data that stays in memory, each array counted once (the decomposition's labels and coefficients at `m(n+16)`, a dense input at 16D²).

With classification, one chunk of the circulant trace check holds at most `max(min(mb, 2^20), b)` int64 trace entries, counted at 80 bytes each. The larger of this and the planning bytes is checked, because the check ends before the dependency tests. Three accepted circulants on 8 to 10 qubits with up to 39,248 terms traced at most 73.6 bytes per entry (tracemalloc, Python 3.12.14, NumPy 2.5.2).

The builders check the tables at `64P(n+16)` bytes and `32P max(1,n)²` work before they form them. The classifier's exact rational band coefficients are Python objects, not arrays, and are not counted.

The LCHS generator selection, `src/nwqlib/algorithms/lchs/compiled_selection.py`, first checks `128*d**2` bytes against the byte limit. These bytes cover L and H, both coefficient vectors and a `64*d**2` reserve for completed dense child payloads and conversion copies. The selection holds L, H, the vectors and the reserve while each child is planned and passes them to each child as `B_held`. It draws on one remaining work budget for:

- the two transforms, at `32*q*d**2` each,
- the shared pruning and part selection, at `32*d**2`,
- the work that each nonempty child's planning returns.

**Dense block-encoding arrays and work.** The QSP evolution and joint-generator builders of `src/nwqlib/subroutines/qsp/evolution.py` count the exact synthesis of the dense unitaries that controlling their passes or branches makes in the same units (`_dense_synthesis.dense_synthesis_size`).

Dense completion counts 8D³ for the SVD and D³ for the complement product, or D³ when the planning SVD is reused. It forms no product of the dilation with its adjoint. Planning a dense dilation without a normalization counts `src/nwqlib/_linalg_laws.py::singular_values_work` for the spectral norm `np.linalg.norm(A, 2)`, or 8D³ when the caller computes the norm with a full SVD that the completion reuses.

The completion byte formula 256D²+32D counts the main completion arrays, listed in `_admit_dense_input`, as if they were alive together, an allowance for the copy that the dilation's gate can hold, and 32D² for the unpadded singular frames that the QLS padded completion keeps. Planning without completion uses an allowance of 192D²+32D bytes, more than twice the 82D² its largest counted step holds.

The opaque query fallback counts `(5 + 3A) 16·4^m` bytes for each m-qubit unitary instruction of its circuit and `(5 + 3A) 64` bytes for each 2x2 matrix that a top-level `UCGate` keeps in its table (A = 1 for an uncontrolled adjoint). These counts are a coarse allowance for the stored matrices and the copies of its gate conversion and reversal (`_opaque_matrix_bytes`).

Qiskit and LAPACK workspace is not counted.

**LCU size laws.** For N supplied matrices, P padded addresses, system dimension D, M=PD and m=log2(M), the work in work units is:

```text
16P(log2(P)+1)+ND³+N(11M³+(m²+5m+256)M²)
```

The bytes are:

```text
128P+64ND²+256M²+65536+N(176M²+16384)
```

Implicit padding stores no matrices. The synthesis terms vanish for a single term, which is not controlled.

Each controlled branch is synthesized exactly from its M-square controlled matrix (`_dense_synthesis.controlled_unitary_circuit`), and `_dense_synthesis.controlled_synthesis_size` derives the terms from its recursion. The work counts:

- the demultiplexing and block-ZXZ factorizations, at 8h³ for an SVD or Schur factorization of an h-square matrix and h³ for a product, as in the dense-completion formula of the row "Dense block-encoding arrays and work",
- 4096 units for each of at most M²/16 two-qubit blocks,
- fewer than (m²+5m)M² elementwise units.

The 256M²+65536 bytes hold the controlled matrix, the factorization arrays and the gate angles of one branch at a time. Each kept branch is allowed 256 bytes for each of at most (11/16)M² instructions plus 16384 bytes of objects.

Kept branches, rebuilt from their gate lists in a fresh process, held 115 to 165 bytes of resident memory per instruction for m=3 to 9. The kept-byte formula was 1.7 to 7.0 times that memory for m=2 to 9, 1.95 times at m=8 and 2.03 times at m=9. The traced working peak stayed at or below 0.48 of its formula for m=2 to 9. One branch took 0.003 s at M=32, 0.011 s at M=64, 0.044 s at M=128 and 0.21 s at M=256 on an Apple-silicon Mac with one thread.

**`_NODE_BATCH`.** The batch also fixes the grouping of the `math.fsum` partial sums, so it does not depend on memory.

**`_affine_angle_tolerance`.** The window is `gamma_m*S` with:

- `gamma_m=m*eps/(1-m*eps)`,
- `m=2k+1` for k controls,
- `eps=2**-52=2u`,
- `S=abs(offset)+sum_q abs(c_q)`, which bounds every entry of the affine formula.

`affine_angle_table_values` forms an entry as the offset plus at most k coefficients, which takes at most k rounded additions and no products. The reconstruction therefore differs from the exact formula by at most `k*u*S/(1-k*u)`. The window is more than four times that bound, and the remainder absorbs the rounding of the supplied table.

The only code that produces such a table, the LCHS product-formula SELECT, computes each entry as `mu*t*(h+k_j*l)/r` for occurrence multiplier mu, elapsed time t, r steps, Pauli coefficients h and l and quadrature node k_j. `_attach_affine_pauli_structure` passes the affine formula with offset `(mu*t/r)*h` and coefficients `(mu*t/r)*l*w_q`, where w_q are the power-of-two bit weights of the node grid. Both computations share the rounded `mu*t`.

With at most two controls every partial sum that the reconstruction forms is at most `abs(k_j*l)*mu*t/r` in magnitude, and counting the remaining roundings to first order in u bounds the disagreement by `(6*abs(h)+8*abs(k_j*l))*u*mu*t/r`.

With one control (k=1) the node products and one-term sums are exact, and the bound is `(6*abs(h)+6*abs(k_j*l))*u*mu*t/r`.

With three or more controls the reconstruction adds the negative sign-bit coefficient last, so a partial sum can exceed `abs(k_j*l)*mu*t/r` by a factor of up to `2**(k-1)-1`. The count is then taken against S, which bounds every partial sum, and the SELECT's four roundings, the formula's two and the reconstruction's k give at most `(k+6)*u*S` to first order.

The window, about `(4k+2)*u*S`, covers these bounds for every k. It equals the one-control bound only at the node `k_j = w_0`, when h and `k_j*l` have the same sign, the SELECT's three roundings (sum, product and division) are extreme with one sign and the four roundings of the formula and its reconstruction are extreme with the other.

### State preparation

The `max_svd_work` of `src/nwqlib/subroutines/state_preparation/mps.py::decompose_state_to_mps`, `src/nwqlib/subroutines/state_preparation/mps_circuit.py::build_mps_circuit_state_preparation`, `LCHSCoefficientPlan.decompose_mps` and the `LCHS` Method defaults to `None`, which sets no limit. A caller who wants to bound the dense analysis sets it explicitly.

Before the first TT-SVD step the limit bounds the sum of rows times columns times the smaller matrix dimension over all prospective economy SVDs. Rank caps of earlier steps affect later matrices, while truncation at the current step does not avoid the full factors of that step. The count does not measure FLOPs, wall time or RSS.

With an explicit limit, `src/nwqlib/subroutines/state_preparation/mps_circuit.py::build_mps_circuit_state_preparation` adds the work of the circuit construction to the TT-SVD work and compares the total with `max_svd_work` once, before the first SVD (`src/nwqlib/subroutines/state_preparation/mps.py::admit_mps_circuit`). The construction counted is the one selected by the largest bond dimensions that the sweep can keep. Its work depends on the cores:

- A scalar needs no construction work.
- Cores whose bond dimensions are all one need 64 units per qubit for their one-qubit gates.
- Other cores need at most `layers * (n - 1)` exact two-qubit syntheses (`_dense_synthesis.dense_synthesis_size`) and the layered circuit construction at those bond dimensions.

LCHS planning compares the same total. The bytes of the syntheses and of the layered construction are checked against `max_bytes` before each starts.

The layered construction law is `src/nwqlib/subroutines/state_preparation/mps.py::layered_construction_size`, which the direct builder and LCHS planning share ([layered MPS construction law](#layered-mps-construction-law)). The formula follows the scikit_tt sweeps, products and `mpo.dot` calls of `src/nwqlib/subroutines/state_preparation/mps_circuit.py::mps_to_circuit`, with each TT rank bounded by `min(2**min(j, n-j), 4**l b_j)` for bond dimensions `b_j` at layer l. Its untuned `32768 + 4096 n` bytes cover the Python objects of the TTs and gate MPOs.

Over 180 traced constructions (random, structured, LCHS weight and pulse targets, 3 to 14 qubits, 1 to 4 layers), the formula stayed at 1.33 to 230 times the traced SVD and product work and at 1.11 to 3.8 times the traced peak bytes. The large work ratios occur where threshold truncation keeps the ranks reached for a low-rank state far below the bound.

For example, an explicit limit of 100,000,000 rejects random complex states of 12 qubits with 4 layers and of 13 or 14 qubits with 2 layers, and accepts the loader cells and the Gauss weights of the LCHS intro.

The `max_bytes` default, the physical memory, separately bounds known simultaneously live arrays.

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| Controlled direct PREP slot bound | `4*(D-1) + 12*max(0,D-2)`, D=2**n | `src/nwqlib/_preparation_laws.py` | Two trees with D-1 rotations and D-2 CX each. An extra control costs at most 2 CX per rotation and 6 per CX, the textbook Toffoli circuit reproduced by [Shende and Markov (2009)](https://arxiv.org/abs/0803.2316v1), Fig. 1. Global phase adds no CX. The contiguous-uniform special case has an elementary bound of 41*n-59 for n>=2, inside the complex-tree bound. Revisit when direct preparation or elementary control synthesis changes. |
| `state_preparation/mps_circuit.py` | canonical-column tolerance `1e-9` and inter-layer `ortho` threshold `1e-12` | `src/nwqlib/subroutines/state_preparation/mps_circuit.py` | Untuned local column-acceptance and tensor-compression tolerances. The local unitary completion uses at most two-qubit blocks. Tensor orthogonalization can discard singular values, so these tolerances do not give a circuit fidelity certificate. Revisit for precision, tensor rank or requested preparation accuracy. |
| TT-SVD `threshold=1e-14` in `state_preparation/mps.py::decompose_state_to_mps`, and `threshold=1e-14`, `num_layers=2` in `state_preparation/mps_circuit.py::build_mps_circuit_state_preparation` and the `lcu/core.py` PREP builders | `threshold=1e-14`, `num_layers=2` | `src/nwqlib/subroutines/state_preparation/mps.py`, `src/nwqlib/subroutines/state_preparation/mps_circuit.py`, `src/nwqlib/subroutines/lcu/core.py` | Each singular value at or below the threshold is dropped from the TT-SVD of the unit-norm input, keeping at least one per bond. The discarded squared weight is reported. Two disentangling layers are an untuned circuit depth whose circuit error is not evaluated at construction. The lower-level `mps_to_circuit` defaults to one layer. Revisit for requested preparation accuracy, precision or tensor rank. |

#### Reference fidelity window

Explicit reference fidelity is computed as `|<t,r>|²/(<t,t><r,r>)` by `_numerics.normalized_fidelity_with_window`, so it does not depend on how accurately the reference and the raw tensor were normalized. Its window, `((1+g)/(1-g))²(1+u)/(1-u)-1` with `g=gamma_(4D+4)`, is derived in that function from the evaluation's roundings for dimension D. The raw value is kept, and truncation or SVD error is not treated as roundoff.

#### Layered MPS construction law

`src/nwqlib/subroutines/state_preparation/mps.py::layered_construction_size` returns `(work, bytes)` of building the layered circuit from MPS cores. The work is an upper bound on the counted units below. The bytes are a coarse estimate of the dominant arrays, not a bound on process memory. The formula follows the scikit_tt calls of `mps_circuit.py::mps_to_circuit`, and of the conversion of the cores to a scikit_tt tensor train, for cores with these bond dimensions, with an upper bound on each TT rank in place of the rank a run reaches. It is defined in `mps.py`, which does not import Qiskit, so that LCHS planning can check the construction without importing Qiskit.

Ranks. Write `b_j` for the bond dimensions of n sites and `S_j = min(2**j, 2**(n-j))`. A left sweep of `TT.ortho` sets rank j+1 to at most twice rank j, and a right sweep sets rank j to at most twice rank j+1. Neither sweep raises a rank, and a truncation only lowers one, so after `ortho` every rank is at most `S_j` and at most its value before.

The MPO of an extracted two-qubit gate on sites s and s+1 has rank 4 at bond s+1 and 1 elsewhere, and `mpo.dot` multiplies the ranks of the working MPS by those of the MPO. Each bond carries at most one such gate per residual pass, so the working ranks at layer l are at most `min(S_j, 4**l b_j)`.

Work, in the units of the TT-SVD work limit of `decompose_state_to_mps`:

- An SVD of an m x c core matrix, `m c min(m, c)`, counted twice because scikit_tt repeats a failed `gesdd` with `gesvd`.
- A left-sweep step with `k = min(m, c)`: `diag(s) @ vh`, `k k c`, and its `tensordot` into the next core of right rank r, `2 k c r`.
- A right-sweep step: the previous core, a `2 a x m` matrix, times U, `2 a m k`, and times `diag(s)`, `2 a k k`.
- `mpo.dot`: four products for each entry pair of MPO and MPS cores, twice the entries of the product TT.
- One unit per entry for each copy or scaling of a TT and 64 units for each 4 x 4 SVD of a gate's MPO and each unitary completion.

Each layer copies the working MPS and applies `ortho(max_rank=2)`, `norm` (a copy and a right sweep of the rank-2 result) and the scalar multiplication (two copies), and completes n local unitaries. Each of the `num_layers - 1` residual passes applies n gates, each an MPO SVD, `mpo.dot` and `ortho(threshold=1e-12)` of the product.

Bytes, 16 per entry. The target vector, the MPS cores, the right-canonical input TT and the rank-2 copies of a truncation are held throughout. On top of them come 8 entries per entry of the largest TT that the construction forms, the working TT of a layer or the product of a gate MPO and the working TT at the rank bounds given under Ranks. They cover that TT, the TT it replaces, and the reshaped core, its copy and the singular factors of one sweep step.

An untuned allowance of `65536 + 4096 n` bytes covers LAPACK's work arrays for these small SVDs, the gate MPOs, the Python objects of the TTs and the headers of their core arrays. Over 3 to 16 sites, bond-dimension caps 2 to 256 and 1 to 6 layers the estimate was 1.03 to 2.99 times the earlier step-by-step formula for the same arrays and zgesdd's work arrays (SciPy 1.18.1). That comparison is between the two formulas, and no memory was measured for it.

Qiskit circuit objects are outside the formula. The two-qubit syntheses have their own limit check. Cores whose bond dimensions are all one form a product state, which the builder prepares site by site without scikit_tt, at 64 units per site.

### Projected eigensolver

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| `DEFAULT_OVERLAP_EIGENVALUE_CUTOFF` | 1e-12 | `src/nwqlib/_projected_eigensolver.py`, used by Lanczos resolution (`src/nwqlib/algorithms/lanczos/numerical.py`) | Numerical null-space policy in Lowdin orthogonalization, not a certified input-error bound. The value is untuned, with no recorded derivation. GCiM and QFD do not read it. `FixedGCIM.overlap_cutoff`, `ADAPT.overlap_cutoff` and `QFD.overlap_cutoff` pass their own default, 1e-12, with no recorded derivation either. No revisit condition is recorded. |
| Deterministic Gram formation allowance (`gram_formation_allowance`) | `g*trace(S)/(1 - g)` with `g = sqrt(2)*gamma_(2L)` for inner products of length L | `src/nwqlib/_projected_eigensolver.py`, used by `src/nwqlib/algorithms/gcim/fixed_basis.py` (classical, L = d) and `src/nwqlib/algorithms/gcim/adapt_acquisition.py` (classical, L = 2**n) | Derived first-order bound on the spectral norm of the error of a computed Gram matrix. It is an acceptance allowance, not a rank cutoff. Revisit when the Gram products leave binary64 or change their length. Details in the note below the table. |

**Deterministic Gram formation allowance.** Each entry lies within `g*||v_i||*||v_j||` (the complex inner-product bound derived in `src/nwqlib/_validation.py` from [Higham (2002)](https://doi.org/10.1137/1.9780898718027), Lemma 3.1 and Eq. (3.5)). With `a_i = ||v_i||`, the nonnegative bound matrix `g*a*a^T` has spectral norm `g*sum_i ||v_i||**2`. By Weyl's inequality a valid rank-deficient basis then has no computed overlap eigenvalue below minus this allowance and the eigensolver roundoff.

### Linear-algebra work laws

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| `_linalg_laws.py::expm_requirements` | work `(10 + s) n**3 + 128 n**2` with `s = ceil(log2(norm))` for `norm > 1` and `s = 0` otherwise, where `norm` is the supplied upper bound on `||M||_1`, bytes `320 n**2 + 65536`, 1-norm limit `MAX_EXPONENTIAL_NORM = 2**37` | `src/nwqlib/_linalg_laws.py` | Check of one dense matrix exponential on an n-square matrix M, by `scipy.linalg.expm` or `scipy.sparse.linalg.expm`. The 1-norm limit keeps every power norm that the routines compute, of `M**k` up to k = 10 and `|M|**k` up to k = 27, below `2**999`. Revisit for a changed routine or Pade selection in SciPy, or a workload near the work or byte cap. Details in the note below the table. |
| `_linalg_laws.py::expm_multiply_requirements` | `55 ceil(N/9.9)` Taylor products, 968 norm-estimation products above N = 63.36, `entries + 7 n` units per product, bytes `64 (entries + n) + 512 n` | `src/nwqlib/_linalg_laws.py` | Check of one `scipy.sparse.linalg.expm_multiply(G, v)` on an n-square sparse G with at most `entries` stored entries and shifted 1-norm at most N. SciPy 1.18.1 implements Algorithm 3.2 of [Al-Mohy and Higham (2011)](https://doi.org/10.1137/100788860). Its parameter search includes m = 55 and s = ceil(alpha/9.9) with alpha at most N, which bounds the Taylor products. Revisit for a changed SciPy `expm_multiply`, or a workload near the work cap. Details in the note below the table. |
| `_linalg_laws.py::seeded_norm_estimates` | seed 0 | `src/nwqlib/_linalg_laws.py` | Seed of NumPy's global generator while `scipy.sparse.linalg.expm` or `expm_multiply` estimates norms with `onenormest`. The value has no accuracy meaning. A fixed seed makes the draws, and so the chosen parameters and the rounding of the result, the same for the same input, and the caller's state is restored afterwards ([Dependency issues](dependency_issues.md#random-draws-of-the-norm-estimates)). Revisit for a SciPy version whose `onenormest` takes its own generator. |
| `_linalg_laws.py::singular_values_work` | `ceil(4 d**3/3) + 32 d (d + 1)` | `src/nwqlib/_linalg_laws.py` | Work of the singular values of a d-square matrix without its singular vectors, as `numpy.linalg.norm(ord=2)` and `numpy.linalg.svd(compute_uv=False)` compute them. Revisit for another norm routine or NumPy's SVD driver, or a `dlasq2` division count above 4.6 d**2. Reason in the note below the table. |
| `_linalg_laws.py::hermitian_eigensystem_work` | `8 d**3 + 32 d**2` | `src/nwqlib/_linalg_laws.py` | Work of the eigenvalues and eigenvectors of a d-square Hermitian matrix by `numpy.linalg.eigh`, which runs LAPACK's `zheevd`, or `dsyevd` for real input, with `JOBZ='V'`. Revisit for NumPy's eigensolver driver, or a workload whose counted work approaches its cap. Reason in the note below the table. |
| `_linalg_laws.py::complex_schur_work` | `13 d**3 + 32 d**2` | `src/nwqlib/_linalg_laws.py` | QPE uses this estimate when it computes the Schur form $T$ and Schur vectors $Z$ of a $d$-dimensional unitary target with `scipy.linalg.schur(output="complex")`. QPE counts $13d^3$ plus $32d^2$ for balancing, copies, shifts and reflectors. Revisit when the Schur driver changes or a workload approaches its explicit limit. Reason in the note below the table. |
| `_linalg_laws.py::qr_work` | `2 m c**2 + 8 m c` | `src/nwqlib/_linalg_laws.py` | Work of the reduced QR factorization of an m x c matrix with m >= c by `numpy.linalg.qr`. Revisit for NumPy's QR driver, or a workload whose counted work approaches its cap. Reason in the note below the table. |

**`expm_requirements`.** Both SciPy routines follow Algorithm 5.1 of [Al-Mohy and Higham (2009)](https://doi.org/10.1137/09074721X), with:

- up to five products for the powers that choose the Pade degree,
- three products and one LU solve for the degree-13 quotient,
- at most `max(0, ceil(log2(||M||_1/4.25)))` squarings when `||M||_1 > 0`.

A zero matrix needs no squaring. The formula counts `ceil(log2(norm))` squarings when `norm > 1` and zero otherwise, using the supplied upper bound `norm` on `||M||_1`. For `norm > 4.25`, this count is two or three larger than `ceil(log2(norm/4.25))` in exact arithmetic.

The quadratic term covers the 79 products of `|M|` with a vector in the backward-error tests and 34 scaled sums. The bytes cover 20 complex n-square arrays and small objects, and traced peaks of `scipy.sparse.linalg.expm` stayed at or below 17.2 such arrays for n from 32 to 256. The work formula is a size count, not measured time. The LCHS `expm` and `closed_form` references use it with the exact 1-norm.

Above the 1-norm limit, SciPy 1.18.1's `scipy.linalg.expm` can take an infinite squaring count, so a reference is unavailable and planning rejects the request. The shared-index construction of `src/nwqlib/subroutines/fermionic_circuits.py::build_generator_circuit` rejects an angle whose occupation-block exponent exceeds the 1-norm limit before it calls `scipy.linalg.expm`. Those blocks have at most five rows, so this construction counts no work formula.

**`expm_multiply_requirements`.** Above the 1-norm 63.36 of condition (3.13) of [Al-Mohy and Higham (2011)](https://doi.org/10.1137/100788860) for one vector, `expm_multiply` estimates the norms of the powers 2 to 9 with `onenormest`, at most 22 p products with a vector for the p-th power. Counted products stayed at or below 0.78 of the formula for tridiagonal and random Hermitian generators of order 16 to 256 and N from 0.05 to 5000. The classical QHD Schrodinger evolution and its explicit fidelity references count every call (`src/nwqlib/algorithms/qhd/method.py::restricted_sizes`). The one-hot and binary IR-product kernels make no such call.

**`singular_values_work`.** `numpy.linalg.norm(ord=2)` and `numpy.linalg.svd(compute_uv=False)` both run LAPACK's `gesdd` with `JOBZ='N'`, whose bidiagonal reduction takes `16 d**2 (d - d/3)` real flops for complex input and `4 d**2 (d - d/3)` for real input, `ceil(4 d**3/3)` multiply-adds in either case. Its Householder vectors, the scaling scan of `gesdd` and NumPy's copy of the input add about `4 d**2` units.

The singular values of the bidiagonal matrix come from the dqds algorithm, six units per element of each transform (a division, an addition, a multiply-add, a multiplication and two comparisons). The division count that `dlasq2` reports stayed at or below `4.12 d**2` for random complex and real matrices and for matrices with clustered or graded singular values of order 4 to 128 (macOS Accelerate LAPACK). The dqds stage therefore took at most about `25 d**2` units, and the `32 d (d + 1)` term covers the steps after the reduction and the terms linear in d. The full SVD with both frames, counted as `8 d**3` by the dense formulas, is not computed.

The checks that count this formula before the call are:

- the LCHS refinement's norms (`src/nwqlib/algorithms/lchs/refinement.py::_spectral_norm`),
- the dense commutator norms of the fixed product-formula validation (`src/nwqlib/algorithms/lchs/time_independent_terms.py::_fixed_trotter_certificate_records`),
- the QLS spectral selection of a general matrix (`src/nwqlib/algorithms/qls/host_planning.py::_spectrum`),
- the QLS verification reference for a missing spectrum (`src/nwqlib/algorithms/qls/verification.py::_verify`),
- the block-encoding planning norm `np.linalg.norm(A, 2)` of a dense dilation (`src/nwqlib/subroutines/block_encoding/core.py::_dense_norm_work`).

A dense-dilation plan whose caller supplies a full SVD for the completion keeps the `8 d**3` count. The LCHS refinement also uses this count as a proxy for the eigenvalues of a Hermitian H (`numpy.linalg.eigvalsh`, LAPACK `heevd` with `JOBZ='N'`). This count's cubic term is twice the `(2/3) d**3` multiply-adds of the tridiagonal reduction. The eigenvalue stage after that reduction has not been measured in this project, so it is assumed to fit within the extra `(2/3) d**3` and the `32 d (d + 1)` term. The count is up to about twice the actual cubic work, so an explicit `max_dense_work` can reject this step earlier than needed. The default `None` is unaffected.

**`hermitian_eigensystem_work`.** The tridiagonal reduction takes about `(2/3) d**3` multiply-adds and the back-transformation of the eigenvectors `d**2 (d - 1)`. The tridiagonal eigenvectors take at most `(2/3) d**3` by divide and conquer above order 25 and about `4 d**3` units by implicit QL or QR iteration at order 25 and below, at two iterations per eigenvalue. The cubic term `8 d**3` equals the dense formulas' count for a full SVD and exceeds the roughly `6 d**3` of either algorithm, and `32 d**2` covers the lower-order terms. The count exceeds the `4 d**3` that `src/nwqlib/algorithms/qls/host_planning.py::_spectrum` counts for `eigvalsh` without vectors.

These computations count it:

- The QLS classical model counts it for the one original eigendecomposition of a Hermitian `A` whose factors its inverse or linear norm model reuses (`src/nwqlib/algorithms/qls/host_planning.py::original_factor_laws`) and for the eigendecomposition of the dilation of `G_t` (`src/nwqlib/algorithms/qls/host_planning.py::selected_work`).
- A dense QPE power of a Hamiltonian counts it for the shared eigendecomposition (`src/nwqlib/algorithms/qpe/powers.py::_dense_block`).
- Classical QPE counts it for the eigendecomposition of a Hamiltonian in its classical routine (`src/nwqlib/algorithms/qpe/method.py::_host_construction`), and `QPEVerification` for a Hamiltonian reference eigendecomposition that it computes (`src/nwqlib/algorithms/qpe/verification.py::_verify`), both through `src/nwqlib/algorithms/qpe/numerical.py::nominal_eigensystem_work`.

The QLS classical model also counts `8 d**3` for each SVD with both frames, of `G_t` and of a general original `A` whose factors its inverse or linear norm model reuses.

**`complex_schur_work`.** LAPACK's `zgees` reduces the input to Hessenberg form (`zgehrd`, about $(5/3)d^3$ multiply-adds), forms its unitary factor (`zunghr`, about $(2/3)d^3$), then updates $T$ and $Z$ by QR iteration. The model counts single-shift sweeps at about $8dk$ units for an active block of order $k$. [LAPACK's `zhseqr`](https://github.com/Reference-LAPACK/lapack/blob/master/SRC/zhseqr.f) can use multishift QR. Two sweeps per eigenvalue give about $10.3d^3$ units including the Hessenberg stage.

[Golub and Van Loan (2013)](https://doi.org/10.56021/9781421407944), §7.5.6, p. 391, estimate $25d^3$ real flops for the real Schur form with its orthogonal factor. [Eigen's `ComplexSchur`](https://libeigen.gitlab.io/eigen/docs-master/classEigen_1_1ComplexSchur.html) estimates $25d^3$ complex flops with the unitary factor. These estimates correspond to about $12.5d^3$ multiply-adds in the respective arithmetic. The number of QR iterations varies with deflation.

Classical planning, classical execution and fresh `QPEVerification` use `src/nwqlib/algorithms/qpe/numerical.py::nominal_eigensystem_work`. Their nominal array estimate is $80d^2$ bytes, including the input copy, $T$ and $Z$. LAPACK chooses its own scratch space. Dense circuit synthesis uses its separate $8h^3$ convention for an SVD or complex Schur factorization (row "Dense block-encoding arrays and work" of [Block encoding, LCU and multiplexors](#block-encoding-lcu-and-multiplexors)).

**`qr_work`.** `numpy.linalg.qr` runs LAPACK's `zgeqrf`, or `dgeqrf` for real input, and forms the m x c factor Q with `zungqr` or `dorgqr`. LAPACK's operation counts for the two steps are each `c**2 (m - c/3)` multiply-adds, below `2 m c**2` together, and `8 m c` covers NumPy's copies of the input and of Q, the extraction of R and the Householder scalars.

`QPEVerification` counts it for the QR of each eigenvalue cluster of g eigenvectors of a D-dimensional reference, with m = D and c = g, plus `16 D g` for projecting the reference on the cluster's basis, summed over the clusters and checked as one step (`src/nwqlib/algorithms/qpe/verification.py::_verify`).

## Example instance sizes

The instance sizes in `examples/` have the rationales listed below. Revisit them when the intended example workload changes.

| Constant | Value | Site | Reason and revisit condition |
| --- | --- | --- | --- |
| H4 bond length / basis / pool / iterations / angle | bond length 2.0 Å / basis STO-3G / pool `spin_adapted_sd` / 8 iterations / angle π/4 | `examples/generators/gcim_lanczos_qpe_eigenvalue_intro.py` | At 2.0 Å CCSD lies 18 mHa below FCI, while ADAPT-GCiM reaches FCI in eight iterations of exact matrix-element evaluation. Details in the note below the table. |
| Eigenvalue notebook QCELS time step / schedule / longest time | time step automatic, 0.930 / schedule `num_times=64`, all powers 0 to P / longest time 40 per hartree | `examples/generators/gcim_lanczos_qpe_eigenvalue_intro.py` | The Hartree–Fock state has squared overlap 0.48 with the ground state, and the default QCELS schedule, powers 0 to 10, leaves an error of 121 mHa. With `num_times=64` every longest time up to 60 per hartree gives the consecutive powers of Eq. (6) of [Ding and Lin (2023)](https://arxiv.org/abs/2211.11973v2), and 40 per hartree, powers 0 to 43, reaches 0.42 mHa. Details in the note below the table. |
| Eigenvalue notebook QFD step / powers | step τ = 0.5 per hartree, order 2, one substep of the fermionic blocks / powers (0, 1, 2) | `examples/generators/gcim_lanczos_qpe_eigenvalue_intro.py` | Three powers keep the QFD comparison in the notebook section Go deeper D to six 9-qubit pair circuits with exact readout, at 2.7 mHa above FCI. These circuits take a few seconds. Revisit with the QFD rows of the shallow-circuit notebook. |
| Shallow-circuit notebook molecules / QFD step and powers / bounded growth / shots | molecules H2 at 0.74 Å and the eigenvalue notebook's H4 chain, STO-3G / QFD step τ = 0.5 per hartree, order 2, one substep, powers (0, 1, 2), and (0, 1, 2, 3, 4) for H4 / bounded growth `max_chain_length` 2 and 3 with 15 rounds / shots 4096 per setting | `examples/generators/gcim_qfd_shallow_workflows.py` | For H2 both the two-determinant FixedGCIM basis and the three QFD powers span the ground state, so exact readout reaches FCI and the measurement choices are compared at the same energy. The H4 runs use the eigenvalue notebook's chain, where the default ADAPT growth needs eight-generator products, and 15 rounds give bounded growth the same largest basis of 16 states. Five QFD powers keep the deepest circuit at V⁴ on 9 qubits. Revisit when the notebook's run time exceeds about one minute. |
| Shallow-circuit notebook 26-qubit model / basis / shots | −0.5 Σ Z_k + 0.25 Σ Z_k Z_{k+1} + 0.1 Σ_{k even} X_k X_{k+1} / three occupation states for FixedGCIM and the powers (0, 1, 2) for QFD / 8192 per setting | `examples/generators/gcim_qfd_shallow_workflows.py` | The model is the input of the 26-qubit planning test in `tests/test_gcim_production.py`, with G = 2 groups, so the settings and the exact CX counts follow by hand. Planning forms no state vector, and the traced peak stays below 2^26 bytes. Revisit with that test. |
| Plate grid / heaters / inverse tolerance | grid 4 × 4 / two heaters / inverse tolerance 0.01 | `examples/generators/qls_linear_system_intro.py` | Sixteen unknowns use 4 system qubits and 9 in total. The encoded inverse-gap parameter is 10.5, and the inverse polynomial has degree 55 at this tolerance. No reflection or rotation of the plate maps the two unequal heaters onto themselves, and b has a component in all 9 eigenspaces of A, so the solve uses the inverse polynomial at every distinct eigenvalue. Two equal heaters at (1, 1) and (2, 2) would reach only 6 of them. |
| Channel points / speed / diffusivity / pulse width / time / Trotter steps | 8 points / speed 1 / diffusivity 0.01 / pulse width 0.15 / time 0.25 / 8 Trotter steps | `examples/generators/lchs_linear_dynamics_intro.py` | Upwind transport keeps concentrations nonnegative. The default kernel gives 3 system and 9 address qubits. Speed 1 makes one time unit a trip around the channel, and the final time 0.25, a quarter trip, moves the pulse two grid points while it keeps 71% of its norm. Details in the note below the table. |
| QHD grid points / total time / schedule / steps | grid points 6 / total time 10 / schedule quadratic, gamma 0.3 / 80 steps | `examples/generators/qhd_optimization_intro.py` | Two variables at six points use 12 qubits. Without a schedule the probability stays near uniform, and this schedule places 0.79 on the best grid point. |
| QHD objective / bounds | objective (2x²−1)² + 3x/5 + 2(y−3/10)² + 6xy/5 / bounds ±1.2 in both variables | `examples/generators/qhd_optimization_intro.py` | The double well has minima near x = ±0.71, and the tilt 3x/5 makes the valley at negative x deeper, with the global minimum −0.81 at (−0.77, 0.53) and a local minimum 0.57 at (0.66, 0.10). The coupling 6xy/5 places the valleys at different y, so the function does not split into two one-dimensional problems. Details in the note below the table. |
| QHD constrained objective / constraint / bounds / grid points | objective (x−1)² + (y−1)² / constraint x² + y² ≤ 1 / bounds [0, 1] in both variables / grid points 4 | `examples/generators/qhd_optimization_intro.py` | The continuous solution (1/√2, 1/√2) has f* = 3 − 2√2 ≈ 0.172 and an active constraint with multiplier √2 − 1, so the notebook can relate a grid point to it exactly. The box is the unit square, which does not depend on where the solution lies. Details in the note below the table. |
| LCHS scientific dimension / D / time / penalty / source rate | dimension 4 / D = 4 / time 0.005 / penalty 1000 / source rate 298 | `examples/generators/lchs_scientific.py` | Four-point heat flow with a constant source and imaginary boundary penalty. D = 4 and the source rate 298 are the values of the heat experiments of [Schleich et al. (2025)](https://arxiv.org/abs/2506.21751v1), which place a point source of that strength at the centre element (caption of Fig. 5 and Sec. III.2.1). Details in the note below the table. |
| LCHS scientific k qubits / source-time nodes / total-qubit cap | k qubits 5 / source-time nodes 4 / total-qubit cap 12 | `examples/generators/lchs_scientific.py` | The default 32 k nodes and four source-time nodes give 160 weighted branches in 256 address slots (basis states of the address register), for ten total qubits. The cap is the 12-qubit simulator width of the example notebooks (`docs/examples.md`). The default `DenseExact.max_select_slots=4096` applies, and the 256 address slots are within it. In the saved run the compiled circuit has about 3500 CX gates per weighted branch. |
| QLS scientific tau / time step / norm guess / construction tolerance | tau 1 / time step 0.1 / norm guess 4 / construction tolerance 0.001 | `examples/generators/qls_scientific.py` | Two Euler updates and two final-state copies of three collision populations form a 15-coordinate history. Every history block stays close to f(0), and ‖b‖ ≈ ‖f(0)‖, so the norm guess estimates ν = α‖x‖/‖b‖ ≈ √5 α before the run. Details in the note below the table. |
| QLS scientific default qubits / total-qubit cap | default qubits 10 / total-qubit cap 12 | `examples/generators/qls_scientific.py` | Dense encoding pads the history from 15 to 16 coordinates. Encoding and shortcut ancillas give ten total qubits. The cap is the 12-qubit simulator width of the example notebooks (`docs/examples.md`). |
| Resource notebook sizes / QLS tolerance / LCHS allowances / QCELS schedule | q = 80, 90, 100, QLS tolerance 0.01, LCHS quadrature 0.005 and Strang 0.005, τ=0.005, longest time 0.16, 32 positive powers, grid 256, 1024 shots per setting | `examples/generators/resource_estimation_at_scale.py` | Scalar planning at these widths forms no system statevector. Details in the note below the table. |
| Resource notebook GCiM Hamiltonian / trial states / shots | −Z^⊗q − 0.7 X^⊗q / two product states (cos θ\|0⟩ + sin θ\|1⟩)^⊗q at θ=π/8 and 3π/8 / 1024 per setting | `examples/generators/resource_estimation_at_scale.py`, `src/nwqlib/algorithms/gcim/fixed_basis.py::_sampled_construction`, `src/nwqlib/blocks/selection.py`, `src/nwqlib/_preparation_laws.py` | The two nonidentity terms form G=2 QWC groups. A and the product states are real, so the default `quadratures="auto"` measures real parts only, and the complete b=2 pencil has b(b+1)G/2=6 settings, four diagonal and two off diagonal, and 6144 shots. Revisit when the preparation formula, readout construction, quadrature rule or compiler changes. Details in the note below the table. |
| Resource notebook QHD grids / time / steps / start | K = 8, 16, 32 per variable / time 0.001 / one first-order step, midpoint cubic-schedule weights / uniform start | `examples/generators/resource_estimation_at_scale.py` | The largest one-hot circuit has 96 logical qubits, within the notebook's 80 to 100 qubit band, while binary uses 15. One step from the uniform state gives a small, reproducible workload for comparing the two encodings' circuit constructions, and the quadratic's minimum (1/4, 1/4, 1/4) lies on every grid. Details in the note below the table. |

**H4 bond length / basis / pool / iterations / angle.** With exact probabilities one iteration as quantum circuits needs 3 circuits of at most nine qubits, and the full run needs 136 (Appendix A of the notebook). Each pair circuit is reduced by applying all Pauli terms of H to its saved state, so the notebook runs the circuits on H2 at 0.74 Å instead, 3 circuits of at most five qubits. In the saved run of the notebook the chemistry setup and the eight exact iterations took 4.0 s, and the notebook states about 2 s for the H2 circuits, on a laptop with Python 3.12.14.

**Eigenvalue notebook QCELS time step / schedule / longest time.** The automatic τ = 0.9π/R uses the row-sum bound R = 3.04 Ha of the dense matrix. Spread schedules reach similar or smaller errors at 40 per hartree, 0.073 mHa with τ = 0.2 and 32 powers, but can lock onto a replica of the ground-state peak. With τ = 0.2 and 32 powers spread over 1 to 190, whose gaps are 6 or 7, a longest time of 38 per hartree returned an energy 5.16 Ha too high, near the replica spacing 2π/(6τ) = 5.24 Ha.

The consecutive schedule gave no such failure at the tested longest times from 10 to 60 per hartree. Its error does not fall monotonically, for example 0.42 mHa at 40 and 6.9 mHa at 45 per hartree. Theorem 1 of [Ding and Lin (2023)](https://arxiv.org/abs/2211.11973v2), p. 14, does not cover an overlap below 0.71, so the errors are empirical.

**Channel points / speed / diffusivity / pulse width / time / Trotter steps.** The channel has length 1, speed $c=1$ and physical diffusivity $\nu=0.01$, giving a Péclet number of 100. The upwind transport stencil adds numerical diffusivity $ch/2=0.0625$ on this grid. With grid spacing h = 1/8, the pulse width 0.15 ≈ h/√ln 2 gives a full width at half maximum of 2h, so the neighbors of the peak hold half its value. Plans for final times 0.25, 0.375 and 0.5 and diffusivities 0.005, 0.01, 0.02, 0.04 and 0.0625 keep 9 address qubits, so the qubit budget does not set these two values. Eight Trotter steps are an untuned illustration. The notebook separately compares finite-sum and quantum errors, which need not be ordered by this step count.

**QHD objective / bounds.** Projected gradient descent from 500 random starts in the box reaches the global minimum in 54% of runs. The box contains both valleys, and its 6 × 6 grid of interior points includes one 0.08 from the global minimum.

**QHD constrained objective / constraint / bounds / grid points.** The box's 4 × 4 interior grid, with coordinates 0.2 to 0.8, uses 8 qubits and contains (0.6, 0.8) and (0.8, 0.6) on the circle, so the constraint is also active on the grid. These two points are the feasible grid minima, with objective 0.2 at distance 0.14 from the continuous solution. The 3 × 3 grid of the same box has no point on the circle. The rounds use the schedule, steps and total time of the unconstrained example.

**LCHS scientific dimension / D / time / penalty / source rate.** On four points D/h² = 36, so the final time 1 of [Schleich et al. (2025)](https://arxiv.org/abs/2506.21751v1) would reach the steady state. The time 0.005 gives DT/h² = 0.18, where the slower interior mode keeps 84% of its amplitude and the source injection 1.49 is comparable with the initial norm 0.91, so the initial-state and source branches carry similar weight.

The penalty 1000, λT = 5 radians, lies within the numerical range of [Schleich et al. (2025)](https://arxiv.org/abs/2506.21751v1), which stops at 10⁶ (Sec. III.1). With this quadrature it makes the finite-penalty error, 3.8%, comparable with the LCHS error, 2.8%. λ = 300 gives a penalty error of 11%, and λ = 3000 and 10000 make the LCHS error the larger one. The notebook performs one quantum solve and separates its error from the finite-penalty approximation using two independent references.

**QLS scientific tau / time step / norm guess / construction tolerance.** With α = 1.88 the estimate is 4.20, and the computed ν is 4.18. The success probability of [Dalzell (2024)](https://arxiv.org/abs/2406.12086v2), Eqs. (7) and (17), about sin²(2θ_t) with θ_t = arctan(ν/t), is 0.998 at t = 4 and 0.205 at t = 1. The relaxation changes the normalized history by about 1%, so the tolerance must be finer than that. With the notebook's construction, the QLS direction error, as a fraction of the no-evolution baseline, is:

| Tolerance | t = 4 | t = 1 |
| --- | --- | --- |
| 0.01 | 0.33 | 1.40 |
| 0.003 | 0.045 | 0.38 |
| 0.001 | 0.017 | 0.13 |

**Resource notebook sizes / QLS tolerance / LCHS allowances / QCELS schedule.** The screened Poisson ring has κ=2 and inverse degree 9. The diffusion-only LCHS example uses 270 nodes, 512 addresses and 23 steps, with q100 construction work 30,047,903 and bytes 152,327,488. The explicit 20-million demonstration limit rejects this work before circuit construction. The separate grid with quadrature 0.01 and Strang 0.001 has 216 nodes, 256 addresses and r49, with work 40,641,549 at q80, 51,150,119 at q90 and 62,893,489 at q100, all below the explicit billion-unit limit of the notebook's Appendix D.

QPE's Ising input has 200 terms and its Heisenberg input 300 at q100. QPE's `max_work` defaults to `None`, so no work limit applies unless it is set. Powers 0 through 32 give 66 settings. An explicit `max_work` checks the effective 257-point analysis grid and the default 4096-point grid as separate requests. The compilation appendix lets a reader inspect small circuits separately from these scalar projections.

**Resource notebook GCiM Hamiltonian / trial states / shots.** An uncontrolled product preparation costs zero CX. A controlled product preparation uses q copies of the one-qubit complex-tree bound, 4q CX. Group basis changes and ancilla rotations are one-qubit operations. Each off-diagonal setting is bounded by 8q CX, so the complete measurement is bounded by 16q*1024. At q=3, Qiskit 2.6.0 with basis cx,u, optimization level 0, approximation_degree=1.0 and seed 7 compiles the settings to [0,0,12,12,0,0], or 24576 CX over all shots against the bound 49152. The ratio two follows from one two-CX CRY per real product-state site and is specific to these states and compilation settings.

**Resource notebook QHD grids / time / steps / start.** At K = 32 the one-hot evolution bound reaches its uninformative cap of 2, and the difference from binary reflects how each construction is bounded, not achieved accuracy. The compiled checks use K = 4 in both encodings and K = 8 in binary, which cover both binary kinetic selections with small circuits.

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Al-Mohy, A. H., & Higham, N. J. (2009). A new scaling and squaring algorithm for the matrix exponential. SIAM Journal on Matrix Analysis and Applications, 31(3), 970–989. [doi:10.1137/09074721X](https://doi.org/10.1137/09074721X)
- Al-Mohy, A. H., & Higham, N. J. (2011). Computing the action of the matrix exponential, with an application to exponential integrators. SIAM Journal on Scientific Computing, 33(2), 488–511. [doi:10.1137/100788860](https://doi.org/10.1137/100788860)
- An, D., Childs, A. M., & Lin, L. (2026). Quantum algorithm for linear non-unitary dynamics with near-optimal dependence on all parameters. Communications in Mathematical Physics, 407(1), 19. [arXiv:2312.03916v2](https://arxiv.org/abs/2312.03916v2)
- Anderson, E., Bai, Z., Bischof, C., Blackford, L. S., Demmel, J., Dongarra, J., Du Croz, J., Greenbaum, A., Hammarling, S., McKenney, A., & Sorensen, D. (1999). LAPACK Users' Guide (3rd ed.). Society for Industrial and Applied Mathematics. [doi:10.1137/1.9780898719604](https://doi.org/10.1137/1.9780898719604)
- Birgin, E. G., & Martínez, J. M. (2014). Practical Augmented Lagrangian Methods for Constrained Optimization. SIAM, Fundamentals of Algorithms 10. ISBN 978-1-611973-35-8. [doi:10.1137/1.9781611973365](https://doi.org/10.1137/1.9781611973365)
- Childs, A. M., Su, Y., Tran, M. C., Wiebe, N., & Zhu, S. (2021). Theory of Trotter error with commutator scaling. Physical Review X, 11, 011020. [doi:10.1103/PhysRevX.11.011020](https://doi.org/10.1103/PhysRevX.11.011020) [arXiv:1912.08854v3](https://arxiv.org/abs/1912.08854v3)
- da Silva, A. J., & Park, D. K. (2022). Linear-depth quantum circuits for multiqubit controlled gates. Physical Review A, 106(4), 042602. [doi:10.1103/PhysRevA.106.042602](https://doi.org/10.1103/PhysRevA.106.042602)
- Dalzell, A. M. (2024). A shortcut to an optimal quantum linear system solver. [arXiv:2406.12086v2](https://arxiv.org/abs/2406.12086v2)
- Ding, Z., & Lin, L. (2023). Even Shorter Quantum Circuit for Phase Estimation on Early Fault-Tolerant Quantum Computers with Applications to Ground-State Energy Estimation. PRX Quantum, 4(2), 020331. [arXiv:2211.11973v2](https://arxiv.org/abs/2211.11973v2) [doi:10.1103/PRXQuantum.4.020331](https://doi.org/10.1103/PRXQuantum.4.020331)
- Ehlich, H., & Zeller, K. (1964). Schwankung von Polynomen zwischen Gitterpunkten. Mathematische Zeitschrift, 86, 41–44. [doi:10.1007/BF01111276](https://doi.org/10.1007/BF01111276)
- Golub, G. H., & Van Loan, C. F. (2013). Matrix Computations (4th ed.). Johns Hopkins University Press. [ISBN 978-1-4214-0794-4](https://doi.org/10.56021/9781421407944).
- Higham, N. J. (2002). Accuracy and Stability of Numerical Algorithms (2nd ed.). SIAM. [doi:10.1137/1.9780898718027](https://doi.org/10.1137/1.9780898718027)
- Hoeffding, W. (1963). Probability Inequalities for Sums of Bounded Random Variables. Journal of the American Statistical Association, 58(301), 13–30. [doi:10.1080/01621459.1963.10500830](https://doi.org/10.1080/01621459.1963.10500830)
- Leng, J., Hickman, E., Li, J., & Wu, X. (2023). Quantum Hamiltonian Descent. [arXiv:2303.01471v1](https://arxiv.org/abs/2303.01471v1)
- Litinski, D. (2019). Magic state distillation: Not as costly as you think. Quantum, 3, 205. [arXiv:1905.06903v3](https://arxiv.org/abs/1905.06903v3)
- Liu, C., Wang, M., Li, M., Zheng, M., Stein, S., & Chen, Y. (2026). Encoding Choices and Fault-Tolerant Resource Estimates for Digital Quantum Hamiltonian Descent. [arXiv:2607.16996v1](https://arxiv.org/abs/2607.16996v1)
- Low, G. H., & Somma, R. D. (2025). Optimal quantum simulation of linear non-unitary dynamics. [arXiv:2508.19238v2](https://arxiv.org/abs/2508.19238v2)
- Ross, N. J., & Selinger, P. (2016). Optimal ancilla-free Clifford+T approximation of z-rotations. Quantum Information and Computation, 16(11–12), 901–953. [arXiv:1403.2975v3](https://arxiv.org/abs/1403.2975v3)
- Schleich, P., Kharazi, T., Li, X., Liu, J.-P., Aspuru-Guzik, A., & Wiebe, N. (2025). Arbitrary Boundary Conditions and Constraints in Quantum Algorithms for Differential Equations via Penalty Projections. [arXiv:2506.21751v1](https://arxiv.org/abs/2506.21751v1)
- Shende, V. V., & Markov, I. L. (2009). On the CNOT-cost of TOFFOLI gates. Quantum Information and Computation, 9, 461–486. [arXiv:0803.2316v1](https://arxiv.org/abs/0803.2316v1)
- Wan, K., Berta, M., & Campbell, E. T. (2022). Randomized quantum algorithm for statistical phase estimation. Physical Review Letters, 129, 030503. [arXiv:2110.12071v2](https://arxiv.org/abs/2110.12071v2)
- Wu, Z., Li, M., Zheng, M., Wang, M., Liu, J., Stein, S., Li, A., Chen, Y., & Liu, C. (2026). Benchmarking and Resource Analysis for Augmented-Lagrangian Quantum Hamiltonian Descent. [arXiv:2605.12066v1](https://arxiv.org/abs/2605.12066v1)
- Zheng, M., Peng, B., Li, A., Yang, X., & Kowalski, K. (2024). Unleashed from constrained optimization: quantum computing for quantum chemistry employing generator coordinate inspired method. npj Quantum Information, 10, 127. [arXiv:2312.07691v3](https://arxiv.org/abs/2312.07691v3) [doi:10.1038/s41534-024-00916-8](https://doi.org/10.1038/s41534-024-00916-8)
