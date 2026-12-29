# Code tour

Start with the quantity or decision that needs explaining. A [Problem](glossary.md#problem) holds the scientific inputs, and a [Method](glossary.md#method) can supply its own initial state. Two Methods applied to the same `Eigenproblem` can therefore probe different parts of the spectrum.

| Question | Where to look first | What to compare |
| --- | --- | --- |
| Why does a planned shot count differ from `shots`? | [Method conventions](scientist.md#exact-and-sampled-execution) and `Plan.measurements` in `core/planning.py` | Sum the requests over settings. For guided QSCI, follow each allocation through `_measurement_shares` in `algorithms/qsci/method.py`. |
| Why did a Run reach a limit after reopening? | [Execution accounting](development/execution.md#execution-accounting) and `_admit_static_workload` in `_prepared_execution.py` for fixed settings | Compare work already counted with the requests still needed. A failed preparation can consume capacity without producing a circuit. |
| Which observation entered the answer? | `Run.completed_observation`, `Run.collect` and `Run.analyze` in `_prepared_execution.py` | Match the attempt to the setting and compare [the original Result with the selected additional counts](run_archives.md#additional-measurements). |
| Why do two analyses of the same occupations disagree? | [QSCI trial spaces](algorithms/qsci_selection.md#measured-space-correction) and `reduce_counts` in `algorithms/qsci/selection.py` | Check the measurement orbitals and bit map first. Compare the independent directions of the final solve as well as the determinant labels. |
| Which code reads a saved field? | [Saved formats](development/archives.md#saved-formats) and [write order](development/execution.md#write-order-and-crash-windows) | Follow a saved Result through `load_result` or a pending job through `load_run` and retrieval. |

Before reading code, set up a development environment with [Set up, test and build](development/setup.md).

<a id="glossary"></a>The [Glossary](glossary.md) defines the words that docstrings and these pages use in a narrow sense, such as Plan, Run, Program and preparation record. <a id="qhd-and-its-outer-layers"></a>The terms used only by quantum Hamiltonian descent (QHD) and its augmented-Lagrangian and box-refinement layers are in the [QHD guide](algorithms/qhd_guide.md#terms).

<a id="library-wide-conventions"></a><a id="time-evolution-phases-and-hadamard-tests"></a><a id="qubit-bit-and-mode-order"></a><a id="units-and-frames"></a><a id="normalization"></a><a id="error-quantities"></a>[Conventions](conventions.md) gives the sign, phase, qubit-order, unit, normalization and error-quantity conventions shared across families, with the module that states each one.

## Find the source and reason for a line of code

A developer reading an unfamiliar line usually needs to know which paper and equation it implements, which assumption makes that equation applicable, and why the code differs from the paper where it does. Look in these places, in this order.

1. **The docstring and nearby comments.** A scientific module names the paper, its arXiv version and the equation, theorem or algorithm that each function implements, together with the assumptions the result needs and the units, normalization and shape of the output. A comment next to a rearranged formula gives the step that connects it to the paper. Where NWQLib departs from the paper, the comment states the departure and its reason. Where the paper itself contains an error, the comment gives the correction and the independent check behind it.
2. **The family guide's source map.** Each guide under `docs/algorithms/` has a section that lists the implemented steps with their source equations and the functions that implement them. Use it to go from an equation to its code. [References](references.md#where-each-source-is-used) links every source map, including those of the subroutine pages.
3. **The bibliography.** [References](references.md) is the library's citation catalogue.
    - It gives each citation with the paper version whose numbering the docstrings and source maps use. Equation numbers can change between arXiv versions, and occasionally between the PDF and HTML renderings of one version. Where the renderings are known to differ, the citation gives both numbers.
    - In a guide or notebook, link the author and year to the cited version, for example [Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3). In an API docstring the author and year can appear as plain text. Give the equation or theorem number when the claim depends on a particular result. The full entry, with the arXiv identifier and version, or with a DOI or ISBN when the work has no arXiv version, is in the page's reference list or in the `References:` block of the module docstring.
    - The [mathematics page](mathematics.md#references) also ends with the paper versions that its equation and theorem locators use, and References lists each of those papers too.
4. **The constants registry.** The [contribution policy](FRAMEWORK.md#documentation-and-commenting-standard) requires every hardcoded tolerance, limit and default to have an entry in [Engineering constants](ENGINEERING_CONSTANTS.md) with its value, file, reason and the condition for revisiting it. Search that page for the constant's name or value.
5. **The design rationale.** Records, the Run lifecycle, archives and backend adapters follow rules that no paper supplies. [Design rationale](development/design_rationale.md) names the failure each rule prevents, the invariant it keeps and a test that fails when the rule breaks.

To learn one family before changing it, read its guide from the problem definition to the source map, then the cited paper sections, then the modules listed under [Follow a family](#follow-a-family) in the order given there. [Walk one expectation through the code](#walk-one-expectation-through-the-code) shows the Plan, Run and Result lifecycle that every family shares. [Maintenance](MAINTENANCE.md#change-recipes) lists the checks each kind of change needs.

## Reading order

1. `src/nwqlib/scientist.py` defines the public functions `plan`, `compare`, `estimate`, `prepare`, `submit` and `solve` and the functions that load saved results.
2. `problems/records.py`, `problems/inputs.py` and `operators/inputs.py` define the mathematical inputs, the meaning of each output and the checked physical input data. Inputs keep coordinate, phase and normalization information. Each Method configures its own initialization.
3. `core/planning.py` defines the shared Plan with its original Problem, Method and output, the saved state of the random-number generator, the [selected](glossary.md#selected) construction and the [reconstruction](glossary.md#reconstruction) data. `core/analysis.py` defines Result and its attached immutable [RunData](glossary.md#rundata). Reanalysis produces a new Result from that data.
4. `algorithms/protocol.py` defines the Method hooks for planning, execution and analysis, and the optional hooks for verification and archives. `algorithms/registry.py` finds the trusted Method implementations that a caller names explicitly. Listing the available Methods does not load external implementations. Each configured Method type supplies the schema of its options.
5. `ir/` and `blocks/` hold the Program's definitions, ordered calls, arguments and ports, and the selected [bindings](glossary.md#binding) to backend code. `ir/validation.py` checks a Program before any other part of the library reads it. The docstring of its checking class `_Admission` gives its model of qubit state, coherence epoch and correlation. `blocks/selection.py` binds each selected definition to trusted backend code by its exact [content hash](glossary.md#content-hash). `blocks/lowering.py` builds the Qiskit circuit from that same definition body. `resources/fold.py` totals resources from the applicable analytical cost rules (`ResourceLaw`) of the Program without building circuits. An unknown cost stays unknown.
6. `execution.py` declares the observation, preparation-record, submission and limit records. `_prepared_execution.py` defines the Run with its preparation, submission and collection, the backend objects cached within that Run and the cumulative [exposure](glossary.md#exposure). Backend connections in `backends/` take the readout that the Plan selected and return the backend configuration that was used. `_run_journal.py` writes the Run's progress to its [run log](glossary.md#run-log) on disk.
7. `evidence/` defines scoped error [facts](glossary.md#fact), statistical models, criteria and explicit verification relations. `Result.assess` does not turn a component bound into a total error certificate. Missing evidence remains [unknown](glossary.md#unknown).
8. `artifacts.py` holds the immutable arrays that a Method requests. `saved_evidence.py` saves and restores Results, and its `read_report` reads the metadata-only report. `_choice_archive.py` restores selected input data through known or explicitly supplied Method code. `_run_archive.py` restores the [execution frontier](glossary.md#execution-frontier) of a Run, the state from which it resumes. Loading does not replan, normalize arrays or perform scientific analysis.
9. `cli.py` provides the commands `algorithms`, `card`, `options`, `check-method` and `report`. `algorithms/authoring.py` checks a Method on one case that its author supplies, with an independently known answer and a deliberately wrong Result that the Method's checks must reject. `tests/_hadamard_method.py`, the test suite's reference external Method, implements a real Hadamard expectation using shared selected subroutines and the Run.

These properties hold across the package:

- The root package and several subpackages, such as `nwqlib.algorithms`, `nwqlib.backends` and `nwqlib.problems`, import their exports on first use.
- The shared workflow functions call each Method's own hooks and do not duplicate the construction or iteration logic of any family.
- Saved [`Source`](glossary.md#source) descriptions import and run no code.
- Loading the archive of a built-in Method uses the list of known implementations, while loading an external Method requires the caller to pass its implementation.

## Walk one expectation through the code

Use the [Hadamard Method](algorithm_protocol.md), whose complete implementation is `tests/_hadamard_method.py`. For the state supplied as `(1, i)` and observable `Y`, the expected normalized expectation is one. The Method adds one ancilla and uses the existing selected blocks.

1. **Check the input and choose the output.** `scientist.plan` chooses the default `NormalizedExpectation` output and calls `HadamardPauliExpectation.plan`. That function checks that the observable has one nonzero real Pauli coefficient and that the state dimension matches, before it selects PREP and controlled signed-Pauli blocks. `Plan._bind` attaches the backend code of those blocks once. The reconstruction keeps the observable scale $\alpha=\lvert c\rvert$ and the ordered ancilla Pauli label. Declarations alone cannot recreate the bindings. See [Compose blocks](blocks.md).
2. **Read costs or prepare the same construction.** `scientist.estimate` calls the shared computation of resource totals ([fold](glossary.md#fold)), which reads the selected Program and its cost rules without building a circuit. `scientist.prepare` instead creates a Run and invokes the Method's inherited `prepare_static`. `blocks/lowering.py::_lower_qiskit` builds the Qiskit circuit from the original calls, arguments and port order. `AerBackend.prepare` then compiles that logical circuit for Aer and inserts the requested readout. `PreparedArtifact`, the [preparation record](glossary.md#preparation-record), records this preparation itself, not a second build made for reference. See [Run on a backend](prepared_execution.md).
3. **Collect data through the Run.** `scientist.submit` returns the Run after starting the work its Plan selected. The inherited `execute_static` submits the prepared item and collects a completed observation before analysis. `_prepared_execution.py` sets aside the work against the Run's limits and associates each observation with its preparation record. The backend converts the result that its SDK returned. With exact readout, the simulator computes the expectation without shot sampling (`shots=None`), subject to numerical rounding. Exact readout gives the ancilla Pauli mean, while a positive shot count gives the ancilla counts of those shots. `Run.wait` returns the scientific Result once available. See [Execution and storage](development/execution.md).
4. **Reconstruct and validate the quantity.** `HadamardPauliExpectation.analyze` calls `_ancilla_mean` on those observations, then computes `value = rec.alpha * mean`, where `rec` is the Plan's reconstruction. For $A=cP$, the controlled action already includes $\operatorname{sign}(c)$, so this product multiplies by the magnitude exactly once. `HadamardExpectationResult.validate_plan` checks the selected scientific relation. `validate_data` ties the mean and the Result to the observation they were computed from. `Result._attach` checks the content hashes of the original Plan and of the observations before attaching RunData. Neither analysis nor its summary measures the state again.
5. **Save, reload and reuse.** `saved_evidence.save_result` invokes the Method's `save_archive` hook and saves its Result and RunData. `load_result(path, method=HadamardPauliExpectation)` requires that explicit trusted implementation. The Method's `load_archive` restores the selected inputs and known block bindings. The common loader checks the content hash of the original Plan. `Result.analyze()` then interprets the same data again. `read_report` follows the separate metadata-only path. A saved Run also uses `_run_archive.py` and `_run_journal.py` to restore its execution frontier. A standalone Result does not hold that state. See [Save, load and reanalyze results](saved_evidence.md) and [Continue an interrupted run](run_archives.md).

When changing this Method, place each change in the code that defines that part. Input checks and choices belong in the Method's `plan` hook, the gate action in the selected block, the interpretation of data in `analyze`, and the saved choices in its archive hooks.

Adaptive methods such as [ADAPT-GCiM](algorithms/gcim.md) replace the static execution hook with their own iteration loop in `src/nwqlib/algorithms/gcim/adapt_acquisition.py`. They still use the same preparation, submission and observation code. The [author check](algorithm_protocol.md#author-cases-and-their-limits) supplies an independent expected value and a deliberately wrong Result that must be rejected, but it does not certify every input supported by a Method.

## Follow a family

Each algorithm guide has a source map from implemented steps to their paper equations and the code that implements them. [References](references.md#where-each-source-is-used) lists those maps.

- **Expectation.** `algorithms/expectation.py` implements exact Pauli readout, grouped measurements and provider estimates. `evidence/binary.py` and `evidence/statistics.py` keep the statistical assumptions chosen at planning.
- **Lanczos.** `src/nwqlib/algorithms/lanczos/method.py` selects the signed Chebyshev walk and its readout table and analyzes moments. Its sibling `readout.py` reads signed outcomes from the histograms of the coherent SELECT-basis readout. The sibling `numerical.py` builds the raw Chebyshev Gram matrix and pencil from moments and defines the allocation and cutoff rules. `src/nwqlib/_projected_eigensolver.py` thresholds and solves the pencil. `workflow.py` advances explicit sensitivity sampling through the common Run.
- **GCiM and ADAPT.** For [GCiM](algorithms/gcim.md), the generator-coordinate-inspired method, read `src/nwqlib/algorithms/gcim/pencil.py` and `src/nwqlib/_projected_eigensolver.py` for the H/S pencil and its solve, then `fixed_basis.py`, which selects normalized trial columns and interprets transition measurements. For ADAPT, continue with these modules in order:
    - `adapt_inputs.py` for the pool and the commutators.
    - `adapt.py`, which holds one query space for every adaptive query.
    - `adapt_acquisition.py` for the basis chains, the composition of the backend circuits and the resumable iteration loop `drive_adapt`.
    - `bounded_growth.py` for the examined extensions, the CX count bound, the score and the sampled eligibility of `BoundedRitzGrowth`.
    - `optimization.py` and `adapt_verification.py`.

    `src/nwqlib/subroutines/fermionic_pool.py` and `fermionic_circuits.py` define the generators and their exact circuits. The Table V test in `tests/test_fermionic_pool.py` compares every operator of the default spin-adapted pool with Table V of [Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3), including signs and repeated indices.

- **QFD.** For [quantum filter diagonalization](algorithms/qfd.md), `src/nwqlib/algorithms/qfd/method.py` selects powers of one evolution step and `construction.py` builds the step and its controlled forms. QFD shares the measurement of basis pairs and the projected solve with `FixedGCIM`. With `PencilSampling`, both use `algorithms/gcim/pencil_workflow.py` to record the pilot measurements and allocate the main-stage shots.
- **QSCI.** For [quantum-selected configuration interaction](algorithms/qsci.md), start in `src/nwqlib/algorithms/qsci/method.py`. For a guided measurement, `guided.py` allocates the total shots and `_measurement_shares` in `method.py` groups identical gate sequences. For existing counts, `acquisition.py` maps classical bits to modes. Both paths use the Hamiltonian in the measurement orbitals. `selection.py` chooses the determinants and calls `kernels.py` for the projected solves and measured-space correction. [Pauli Hamiltonians](algorithms/qsci_pauli.md) enter separately through `pauli.py`.
- **LCHS.** For [LCHS](algorithms/lchs.md), linear combination of Hamiltonian simulation, read these modules in order:
    - `src/nwqlib/algorithms/lchs/method.py` and its siblings `selection.py` and `primary_records.py` connect `LinearDynamics` to the selected reconstruction and to the Result.
    - `plan_lchs` routes the problem. `select_dense` pads A and calls `time_independent_terms.py`, which applies the positive semidefinite (PSD) rule and asks `providers.py` for finite nodes and coefficients.
    - `parameters.py` fixes every SELECT and PREP product once.
    - `quantum.py` assembles the PREP/SELECT/readout Program. `native.py` supplies dense, product-formula, structured and quantum signal processing (QSP) leaves.
    - `host.py` evaluates the selected classical model. `solution_error_budget.py` propagates component bounds to the physical output. The refinement and verification modules hold the explicit checks.
    - When A is given in compact form, `selection.compact_common` reads the parts L and H and their structural bounds from `src/nwqlib/operators/cartesian.py`.
    - `quantum.choose_provider` fixes the kernel–quadrature pair, or compares the automatic list. `coherent_selection.py` chooses the QSP construction of the joint generator from `src/nwqlib/subroutines/block_encoding/joint.py` by its CX count before synthesizing the phases of that construction only.

    `estimator="sampled_pairs"` branches to `sampled_plan.py`, and that branch uses these modules:

    - `sampled_rows.py` draws the rows.
    - `sampled_recipes.py` selects the product-formula recipes.
    - `sampled_qsp.py` and `sampled_qsp_bank.py` build the finite QSP phase bank and synthesize its phases.
    - `sampled_native.py` builds the pair circuits.
    - `sampled_moments.py` turns the row scores into estimates and covering radii.

- **QPE.** In [QPE](algorithms/qpe.md), quantum phase estimation, `src/nwqlib/algorithms/qpe/method.py` selects the input, time scale and Hadamard-test Program. Its sibling `powers.py` selects each controlled power with the bounds in `src/nwqlib/subroutines/trotterization/error_budget.py`. `numerical.py` holds the numerical routines of the four estimators with their paper equations and departures. `controller.py` advances RWPE (random-walk phase estimation) through the common Run. `records.py` ties selected queries and powers to their original inputs and Method. Verification is explicit and keeps its nominal spectral scope.
- **QLS.** For [QLS](algorithms/qls.md), the quantum linear system solver, read `src/nwqlib/subroutines/qsp/phases.py` for the Wx convention, phase solving and the sampled sup-norm bound, then `inverse.py` and `shortcut.py` in the same package for the two polynomial families, and `evolution.py` for the projector-phase circuit. `src/nwqlib/algorithms/qls/method.py` and its siblings `host_planning.py` and `primary_records.py` select the original `LinearSystem`, encoding, spectrum and polynomial. `quantum.py` writes the Program's named encoding, projector, phase, query and readout calls. The numerical and norm-search modules supply explicitly chosen classical models. `verification.py` states the explicit allowances.
- **QHD.** Start with the module docstring of `src/nwqlib/algorithms/qhd/method.py`, which maps the Method to Algorithm 1 of [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1) and states each departure with its reason. Then read these modules in order:
    - `src/nwqlib/algorithms/qhd/schedules.py` and `grid.py` for the discretized Hamiltonian, with `objective.py` and `compiler.py`, which group the objective by variable support and tabulate it on the grid.
    - `initial_state.py` for the start vectors and their structured preparation.
    - `onehot_schedule.py` for the one-hot step blocks and the running phase total, the sum of the identity phases that the blocks omit.
    - `binary.py` for the binary register, its QFT kinetic step and diagonal syntheses.
    - `split_step.py` for the classical split-step variant.
    - `resources.py`, `evolution_bounds.py` and `circuit_errors.py`, which hold the rotation-count formula of the generated circuit, the budgeted T estimate, the per-circuit error sources and their bounds.
    - `method.py`, its sibling `records.py` and the decoding module, which connect an ordered box objective to the selected finite model, its one-hot or binary circuit, the observed candidate and the most probable point. Explicit verification keeps grid and continuum/global-optimum claims distinct.
    - `_outer.py`, which the two layers that run a sequence of QHD Plans share. It holds their inner planning streams, remaining limits, counts and point rules.
    - `constrained.py` and `constrained_records.py`, which hold the augmented-Lagrangian layer for a `ConstrainedOptimization`, including support preprocessing, inequality representation selection, slack caps and error records, projected readout and the planning-only round-0 entry.
    - `refinement.py` and `refinement_records.py`, which hold box refinement with its search model and stall split.
    - `_durable.py`, which holds the saved directory of both layers, with:
        - its outer record written to a temporary file and then renamed into place,
        - the exclusive lock that lets one call at a time continue the work saved in the directory,
        - the backend of its inner Runs with a saved noise model,
        - the reopening of inner Runs by `resume_augmented_lagrangian` and `resume_box_refinement`.

- **Circuit subroutines.** `src/nwqlib/subroutines/_multiplexors.py` implements the uniformly controlled rotations, phase diagonals and dependency-projected multiplexors that the other constructions reuse, together with their CX-count formulas. `src/nwqlib/subroutines/state_preparation/direct.py` builds PREP from them. `src/nwqlib/subroutines/lcu/core.py` composes PREP, SELECT and PREP†. `src/nwqlib/subroutines/block_encoding/core.py` plans a multiplexed Pauli, banded or dense-dilation encoding and then builds exactly that plan.

    `controlled` in `src/nwqlib/subroutines/qiskit_compat.py` adds every control. It synthesizes a directly controlled `UnitaryGate` from its whole controlled matrix. Any other gate takes the route that the construction selects ([dense control route](development/dense_synthesis.md#dense-control-route)):

    - On the gate-wise route, `controlled` replaces each dense unitary in the definition by its exact synthesis before Qiskit controls the gates.
    - On the whole-matrix route, which `"auto"` takes for one control, `controlled` synthesizes the controlled matrix of each dense unitary.

    `src/nwqlib/subroutines/_dense_synthesis.py` provides both syntheses, each into CX and one-qubit gates that equal the matrix to rounding.

## Follow the shared machinery

The layers below have no paper source. [Design rationale](development/design_rationale.md) indexes the failure each mechanism prevents, the code responsible for it and the test that checks it.

- **Saved Run.** The module docstring of `src/nwqlib/_prepared_execution.py` states the lifecycle rules and the [crash windows](glossary.md#crash-window) of a static data collection. Then read `src/nwqlib/_run_journal.py` for atomic transitions and the file lock, `src/nwqlib/_run_archive.py` for the cache write, commit and delete order, and [Execution and storage](development/execution.md#write-order-and-crash-windows). The module docstring also covers `prepare(plan, settings="all")`, which prepares every experiment of a static Plan before any circuit runs, and `PreparationNotRebuilt`. A Run raises `PreparationNotRebuilt` instead of building a local preparation again when the work of that preparation is counted against the limits but the preparation has no preparation record, unless the caller asks for that work with `Run.resume(rebuild_preparations=True)`.
- **Backends.** The module docstring of `src/nwqlib/backends/connection.py` states the adapter contract that `submit_detached` and `refresh_submissions` rely on. Then follow one detached adapter end to end, for example `src/nwqlib/backends/slurm.py` with `src/nwqlib/backends/nwqsim.py`, through launch, reconciliation, refresh and result decoding. [Backend adapter contract](development/backend_adapters.md#backend-adapter-contract) lists the provider rules.
- **Error evidence.** A Method's Plan carries an [error model](glossary.md#error-model) listing its required error sources. `Result.facts` supplies any evaluated bound. `Result.assess` combines these bounds by the triangle inequality and a union bound and passes only on [witnessed](records/README.md#accuracy-and-facts) evidence of kind `proved_relation` or `certified_bound`. When called explicitly, `verify` produces facts that preparation records support. These facts are bound to the options that `verify` was given. `src/nwqlib/evidence/error_model.py` defines these rules.
- **QASM output.** `io/streaming.py` writes the ordered elementary-gate recipes of supported blocks directly as QASM within the configured limits. Before `io/materialization.py` imports such a file, it takes three steps:
    1. It derives the construction's expansion counts.
    2. It compares the `construction_id` of the writer's `QasmWriteReceipt` with the construction's `content_id` and refuses a mismatch.
    3. It checks those counts and the file's byte size.

    The file must be the unchanged output of the same writer call. Neither operation changes the original experiment chosen at planning.

## Byte and work budgets

Many numerical functions take `max_bytes`, and some also take `max_work` or `max_products`. Before allocating, such a function computes the bytes of the arrays it will hold at the same time (its peak live arrays) and the number of scalar operations in its dominant steps, from the input sizes alone. It compares these numbers with the limits. When either is exceeded, it raises `ResourceLimitError`, a `ValueError` in `_limits.py`, which names the operation, the requirement and the limit.

A check that runs at planning raises this class, so that `compare` still gives a row to the Method whose check failed. Some inline checks at later stages, such as verification and a Run's limits, raise a plain `ValueError`. `operators/access.py` holds the shared checks `_check_bytes` and `_check_products`. Many modules make the same comparison inline.

The checks come before allocation because array sizes in this library grow as $2^q$ in the qubit count $q$, as $D^2$ or $D^3$ in a dense dimension $D$, or polynomially in a degree or step count. A small change to an input can turn a computation of seconds into one that exhausts memory partway through. Checking the requirement first turns that failure into an immediate error, raised before the operation allocates anything and, for checks made during planning, before any preparation or submission.

Work that runs after data collection is checked during planning when the Plan alone fixes its size, as for the projected solve of Lanczos or `FixedGCIM` and the updates of the RWPE iteration. An undersized limit therefore fails before any circuit runs. The caller can then increase the limit knowingly or choose a compact representation. The [contribution policy](FRAMEWORK.md#resource-estimation-before-execution) states the general rule that the check precedes the work it limits. [Input cost controls](development/input_contracts.md) give the size formula of each input operation.

The units are the same across the library. `max_bytes` counts bytes. As its [registry entry](ENGINEERING_CONSTANTS.md#shared-byte-default) explains, its default `None` has two meanings:

- For arrays held in memory, `None` means the physical memory of the computer, read when the operation runs (`_limits.py::memory_limit`).
- For files written to disk, `None` means no limit.

`max_work` and `max_products` count scalar operations according to a formula written next to the check, for example $8D^3$ for a dense SVD of dimension $D$ or $D^2$ for a dense matrix-vector product. The work and product limits default to `None`, which sets no limit.

These limits cover only part of the cost:

- The byte count includes the arrays whose sizes the code knows before it allocates them and any other allocation that a formula names.
- The byte count excludes other workspace inside NumPy, SciPy, LAPACK and Qiskit, other Python object overhead and the rest of the process. Passing the check therefore does not guarantee that the process fits in memory.

For example, the energy-shift relation check counts NumPy's sort buffers, and the circulant classification of a Pauli block-encoding plan counts its Python integers, Fraction wrappers and dictionary entries, as their entries in [Engineering constants](ENGINEERING_CONSTANTS.md) state.

The work count is a planning quantity, not measured CPU time. Each limit applies to one operation. A Method that repeats an operation, for example once per iteration or query, accounts for the repetition separately. A computation derived from another object scales its limit with that object, as the [work limit of the resource total](ENGINEERING_CONSTANTS.md#shared-program-admission-limits) does.

When the selected dimensions of phases are already known before those phases start, planning combines their requirements. Successive memory phases use the largest of their live-byte bounds, including data held across phases. A refusal distinguishes a complete known requirement from a conservative estimate or from a lower bound left by interrupted counting. Later phases can need more when their sizes depend on coefficients, selected ranks, spectra or observations.

`operators/access.py::refuse_known_need` writes the message of such a refusal. QLS and QPE call it before their first dense phase. QHD passes the same message through its own planning check before it evaluates the initial state.

Comments next to the checks map each term of a formula to the arrays it counts, for example `16 * n` for n complex128 entries or `8 * n` for n float64 entries. When you add an array to such a function, add its bytes to the formula. When you add a function whose memory or work grows with its input, add a check before the first large allocation and register any new default.

## Conventions and validation

- [Contribution policy](FRAMEWORK.md) states the rules for mathematical domains, numerical tolerances, and the scientific and resource distinctions.
- [Conventions](conventions.md) collects the sign, phase, qubit-order, unit, normalization and error-quantity conventions shared across families, and each family's own frames and recoveries.
- [Maintenance](MAINTENANCE.md) explains the checks for each kind of change, how examples and notebooks are changed, and how changes are delivered.
- Algorithm guides map calculations to their source equations and describe current method controls and limitations. [References](references.md) catalogues the papers and their versions.
- [Design rationale](development/design_rationale.md) indexes the mechanisms that have no paper source.
- [ENGINEERING_CONSTANTS.md](ENGINEERING_CONSTANTS.md) records concrete operation bounds and their reasons.
- [ROADMAP.md](ROADMAP.md) describes current capabilities and separately identified open work.
- `docs/scripts/golden_snapshot.py` and `docs/scripts/mutation_probes.py` support scoped behavior comparisons and discriminating mutations ([Validation commands](MAINTENANCE.md#validation-commands)). Passing them does not replace independent scientific evidence.

## Code locations for inputs {#code-locations-for-inputs-and-search}

### Input relations

For the relations in [Conventions and derivations](inputs.md#conventions-and-derivations), the named code writes each one out in its docstring or an adjacent comment.

| Relation | Justification | Code location |
| --- | --- | --- |
| Coordinate index $k = \sum_q b_q 2^q$, qubit 0 rightmost | Qiskit little-endian order | `operators/inputs.py` (`ORDER`) |
| Stored row `(x, z)` means `i**popcount(x & z) X**x Z**z`, so both bits set is Y | NWQLib encoding | `operators/_pauli.py` (`PauliTerms`) |
| `SparsePauliOp` coefficient of the canonical label is `coeff * (-i)**phase` | Qiskit phase convention | `operators/inputs.py` (`operator_input`) |
| Dense matrix to Pauli coefficients $c_P = \operatorname{tr}(P M)/D$ by 2×2 block recursion | Standard identity | `operators/_pauli.py` (`pauli_coefficients`) |
| Pauli product phase and the action of a word on a basis state | Standard Pauli algebra in the stored encoding | `PauliTerms.product`, `apply_terms` |
| Commuting test | Even symplectic product | `PauliTerms.group` |
| Qubit-wise-commuting test | Equal single-qubit Paulis on the shared support | `PauliTerms.group` |
| $a_j^\dagger = (\prod_{k<j} Z_k)(X_j - iY_j)/2$ | Jordan–Wigner transformation | `operators/_fermion.py` (`_ladder_image`) |
| Normal ordering of $d\Gamma(B)^2/2$ | Standard anticommutator algebra | `operators/df.py` (`_contract`) |
| Spin orbital $(p, \sigma)$ on mode $2p+\sigma$ | NWQLib convention | `operators/df.py` (`_rows`) |
| Pauli L1 norm and spectral enclosure | Triangle inequality, unit-norm Pauli words | `operators/refinement.py` (`_pauli_values`) |
| Sparse spectral enclosure and norm bound | Gershgorin circle theorem | `operators/refinement.py` (`_sparse_values`) |

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Leng, J., Hickman, E., Li, J., & Wu, X. (2023). Quantum Hamiltonian Descent. [arXiv:2303.01471v1](https://arxiv.org/abs/2303.01471v1)
- Zheng, M., Peng, B., Li, A., Yang, X., & Kowalski, K. (2024). Unleashed from constrained optimization: quantum computing for quantum chemistry employing generator coordinate inspired method. npj Quantum Information, 10, 127. [arXiv:2312.07691v3](https://arxiv.org/abs/2312.07691v3) [doi:10.1038/s41534-024-00916-8](https://doi.org/10.1038/s41534-024-00916-8)
