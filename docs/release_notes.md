# Release notes

## v1.0.6.post1

- QSCI now accepts a final cap above 512 with [`solver="measured_space"`](algorithms/qsci_selection.md#frontier-enrichment). The default remains 512. To reopen a Result with a larger measured-space cap, use a version that supports that cap.
- QSCI can [extend the measured state](algorithms/qsci_selection.md#frontier-enrichment) with coupled determinants outside the observed spin strings. Set `candidates="unrestricted_frontier"` to use this rule. The default still uses products of spin strings.
- For [measured-space assembly](algorithms/qsci_selection.md#measured-space-assembly), `assembly="residue"` groups determinants by shared occupations. The default is `"strings"`.
- For [nested selection](algorithms/qsci_selection.md#selection), scripts that check `stop_reason` or `core_stop_reason` should handle `"schedule_completed"`. It means the final round added determinants but left the dimension below the last cap. In v1.0.6 this case gave `"caps_reached"`.
- `ingest_pauli` and `pauli_table` accept NumPy string labels directly from arrays.
- [`pauli_qsci`](algorithms/qsci_pauli.md#pauli-hamiltonian) computes a projected energy from a Pauli Hamiltonian and computational-basis bitstrings. With counts, it includes the entire sampled subspace up to the last cap (512 by default) and uses nested ACI for larger samples.

## v1.0.6

To upgrade from v1.0.5, v1.0.5.post2 or v1.0.5.post3:

- ADAPT checks each matrix, gradient screen, set of extension rows and energy evaluation when the measurements for it are known. With `PencilSampling`, allow at least four shots per setting of the selected basis. If more shots are needed, `insufficient_final_shots` identifies a stop before the pilot. The growth measurements remain available.
- `ExpectationMethod` no longer accepts `mitigation`. Remove that argument for grouped measurements. Each group uses `shots` shots. The empirical mean, variance and original counts remain available. The fitted corrections and their calibration circuits are no longer part of this Method.
- Call `prepare` once for each Run of a Plan. A `Prepared` starts its Run once, and a second `submit(prepared)` raises `RuntimeError` before any work, where v1.0.5.post3 started a new Run that prepared and submitted the Plan again and charged a paid backend again. `prepared.run.wait()` or `prepared.run.resume()` continues the Run ([Run a Plan again](prepared_execution.md#run-a-plan-again)).
- For any direct measurement, call `prepare_experiment(point, run=run)` in the Run that will submit it. A Run refuses a preparation from another Run even for the same Plan and backend. Automatic allocation skips occupied sampler seeds. Lanczos, FixedGCIM, QFD and ADAPT reject a submission that would reuse a fixed sampling stream or take one reserved for another setting or for a query whose preparation has been counted, also when the Run stopped before saving that query's circuit. In v1.0.5.post3, counting repeated draws as independent shots could lower the confidence cutoff of Lanczos and understate the overlap noise of FixedGCIM and QFD. ADAPT reuses its own growth measurements. A direct submission counts separately ([Settings submitted directly](run_archives.md#settings-submitted-directly)).
- Omit `gateset="qis"` when constructing an [IonQBackend](ionq.md). The backend translates circuits to QIS gates with Qiskit. The `gateset="native"` option in v1.0.5.post3 accepted native gates at the converter, but the built-in Methods could not take those gates through circuit input and preparation.
- Pass the full CRN of an IBM instance as `instance`. `IBMRuntimeBackend` now raises `ValueError` for an `instance` that does not start with `crn:`, where v1.0.5.post3 accepted an instance's name, which submits jobs that the Run then cannot read back ([Credentials](ibm.md#credentials)).
- Collect the pending jobs of a [Run](glossary.md#run), and reanalyze its saved data, with the release that wrote it. This version saves Runs in `nwqlib.run/29` and [Results](glossary.md#result) in `nwqlib.result/21` and refuses the `nwqlib.run/26` folders and `nwqlib.result/19` Results of those releases, whose Method formats also differ from one release to the next ([Formats](#formats-in-v106)).
- Read the shots of a run from `plan.measurements` rather than `plan.shots`. For Lanczos with `SensitivitySampling` and for FixedGCIM and QFD with `PencilSampling`, `plan.shots` is now `None`, where v1.0.5.post3 recorded 2.
- Code that reads `print(plan)` finds `requested_shots`, `visits` and `shots_per_point` on the first line of a quantum Plan in place of `shots=...`, after `readout=exact simulator` when its visits are exact readouts ([Plan measurements](#measurements-in-v106)).
- For Lanczos with `SensitivitySampling` and FixedGCIM and QFD with `PencilSampling`, `nwqlib.estimate(plan)` gives no counts of the circuit description apart from exact zeros and the qubit and register widths. Read the requested shots of the run from `measurements`, and count one setting at a chosen stage and shot count with `nwqlib.resources.estimate(plan.resolve(name, bindings=...).selected_construction(plan))` ([Allocate shots by sensitivity](algorithms/lanczos_guide.md#allocate-shots-by-sensitivity)).
- Give Lanczos with `SensitivitySampling` at least $4k$ shots for $k$ measured moment settings, which `plan` now checks. For the same pilot observations with at least two shots returned by every setting, the main stage requests the same shots as in v1.0.5.post3 when it has at least twice the pilot's shots or when the pilot is at its minimum of two shots per setting. For example, `total_shots=1400` and `pilot_fraction=0.2` on three settings give a pilot of 280 shots and a main stage of 1120. A larger pilot can change the main-stage shots ([Pilot and main stages](#adaptive-runs-in-v106)).

- Guided QSCI combines identical gate sequences by default. Set `max_guided_shots` to limit the shots per combined request. To measure each allocation separately as in v1.0.5.post3, pass `combine_guided=False`. The total shots stay the same, but the grouping changes the measurement records and can change the samples at a given seed. [Guided measurements](algorithms/qsci_guide.md#guided-ground-state) explains how to read the allocations.

### Measurement and analysis checks {#first-round-checks-in-v106}

- A missing estimate makes an applicable accuracy assessment inconclusive. In particular, `sampling` can pass for an exact estimate only when the analysis returns an answer.
- `IBMRuntimeBackend` checks the length of an explicit `initial_layout` against each circuit before counting its preparation. For ADAPT with different circuit widths, leave `initial_layout` as None.
- SPE and RFE check the Fourier analysis work for distinct powers and quadratures. Repeated draws still count toward the requested shots.
- [RFE](algorithms/qpe_guide.md#rfe) leaves the estimate unset for separated Fourier peaks tied within numerical resolution. Read `result.stop_reason` for their indices, including ties across periodic groups.
- [QPE verification](algorithms/qpe_guide.md#verify-a-result) reports `INCONCLUSIVE` for `component_error` when the largest prepared weight does not identify a unique reference cluster. Check `fact.availability` before reading its value.
- QPE methods reject an explicit `Eigenproblem.subspace` because they evolve the full operator. FixedGCIM checks the subspace against the original basis even when the circuit needs padding.
- [RWPE](algorithms/qpe_guide.md#rwpe) checks `max_power` for all requested steps before measurement. A zero-step run returns the prior without measuring the template query.
- Use `ADAPT.options()` or the same call on another Method class to list its arguments and defaults. Pass an argument name, as in `ADAPT.options("sampling")`, to see its description and nested settings.
- FixedGCIM, QFD and ADAPT update the minimum analysis cost from the bins received before requesting more measurements. If that minimum exceeds a limit, the Run stops and keeps the counts.
- QHD checks the augmented-Lagrangian evaluations as each round starts. When an original job can still be retrieved, resume the saved run to check it again.
- A printed ADAPT Result shows the texts of `result.pending` after `Stop detail:`, such as the reason given to `run.cancel`. v1.0.5.post3 printed their number as `Partial data: N pending queries`.

### Lanczos subclasses, cancellation and RWPE {#reopened-results-in-v106}

- A Lanczos subclass that names its own Result class in `result_type` gets that class, with its added fields, from a run with `SensitivitySampling`, from the reopened Run and from `load_result`. v1.0.5.post3 read the finished analysis back as `LanczosResult`, which refused the added fields after all the shots were spent ([Optional hooks](algorithm_protocol.md#optional-hooks)).
- `run.cancel()` after a Run has returned its Result no longer changes the Result that the reopened Run returns, so its reanalysis keeps, for example, the fixed-time interval of `ExpectationMethod`. In v1.0.5.post3 the reopened Result carried the later cancellation ([Cancel a Run](prepared_execution.md#cancel-a-run)).
- A measurement made directly in a new Run before RWPE's first step stays counted and readable, and RWPE then runs all its steps. v1.0.5.post3 refused to start RWPE in such a Run ([Continue and save](algorithms/qpe_guide.md#continuation-and-saved-evidence)).
- A new Run of Lanczos with `SensitivitySampling` or of FixedGCIM or QFD with `PencilSampling` that is cancelled before its first circuit raises the cancellation `RuntimeError` of `run.wait()`, where v1.0.5.post3 raised `ValueError`.

### Formats {#formats-in-v106}

- QSCI uses `qsci/8` for the shot allocations of each setting. Use v1.0.5.post3 to open its `qsci/6` archives. You can pass the measured counts and the Hamiltonian in the measurement orbitals to `analyze_counts` in this version.
- `load_run` refuses a Run folder in `nwqlib.run/26`, and `load_result` a Result in `nwqlib.result/19`, with a message that names the format this version reads. Open them with the release that wrote them, or plan and run the problem again.
- QHD saves the outer record of a constrained run folder in `qhd.constrained_run/8`, where v1.0.5.post3 used `qhd.constrained_run/6`, and that of a box-refinement run folder in `qhd.refinement_run/9`, where it used `qhd.refinement_run/7`. This includes a folder interrupted before its first inner Run. Resume an older folder with the release that wrote it.
- The Run format records the work counted when the original Result was produced. The new formats also save the stage of each measurement of a Method with a pilot and a main stage and the job size of an IBM Run. A saved resource estimate is a `WorkloadEstimate` of schema version 3, which holds `measurements`, and a record of schema version 2 is refused.
- The recorded IBM counts that [`examples/ibm_hardware_data.py`](https://github.com/pnnl/NWQLib/blob/main/examples/ibm_hardware_data.py) reads are a JSON file of counts, not a Run archive, and this version reads them as before.

### Plan measurements {#measurements-in-v106}

- `plan.measurements` (`PlanMeasurements`, exported from `nwqlib.resources`) gives the `requested_shots`, `visits` and `shots_per_point` of one complete run. A visit measures one setting once with all of its shots. For a Method that measures in stages, such as a pilot and a main stage, `stages` lists each stage (`MeasurementStage`). Each count is exact, conditional with its premises, or unavailable with its reason, and an unavailable count is never read as zero ([Requested shots of a Plan](resources.md#requested-shots-of-a-plan)).
- `print(plan)` of a quantum Plan shows these three counts on its first line, followed by a line for each stage. For example, Lanczos with `SensitivitySampling(total_shots=1400, pilot_fraction=0.2)` on three moment settings shows `requested_shots=1400, visits=6, shots_per_point=varies`. `plan.measurements.readouts` names the kinds of readout of the visits, read from the readout each experiment declares, and the first line starts with `readout=exact simulator` when some visits are exact readouts, so that exact Lanczos reads `readout=exact simulator, requested_shots=0, visits=1, shots_per_point=0` while a Plan that measures nothing has 0 visits.
- `plan.shots` keeps the `shots` argument in the Method's convention ([Exact and sampled execution](scientist.md#exact-and-sampled-execution)), and omitting `shots` leaves the readout to the Method.
- `nwqlib.estimate(plan)` returns a `WorkloadEstimate` that keeps the same counts in `measurements`. `compare` returns a `Comparison`, and each row with a Plan holds them in `row.estimate.measurements`. For the Methods with a pilot and a main stage, each setting is measured in both stages, so `cx`, `logical_depth`, `settings`, `shots` and the other counts of the circuit description share one reason, which `print(workload)` prints once as `Reason 1: ...`.

### Jobs and recovery {#jobs-in-v106}

- With `max_2q_depth`, FixedGCIM, ADAPT and QFD stop preparing a batch for automatic submission at its first circuit that exceeds the limit or lacks a qualified native two-qubit depth. The preparations up to that circuit count, but the Run spends no shots on that batch ([Native two-qubit depth](ibm.md#native-two-qubit-depth)).
- IBM Runtime with gate or measurement twirling refuses an experiment before its preparation is counted when `options_json` gives no integer split or one whose product differs from the experiment's shots. v1.0.5.post3 counted the preparation of such an experiment before refusing it ([Options that are refused](ibm.md#options-that-are-refused)).
- By default each Method still decides how its circuits share IBM jobs. `backend.with_batching(max_circuits_per_job=N)` sends the next N circuits of the Plan not yet submitted, those with equal shots as one job, with one job pending at a time. A Method whose next circuit depends on the previous result, such as RWPE, still sends one circuit per job. Each circuit keeps its own preparation, seed, shots and result. The choice is saved with the Run. `load_run` with a backend without `with_batching` continues each Run with the choice saved with it. A backend given with `with_batching` changes that choice, and `run.backend.max_circuits_per_job` reports the choice in effect ([Group circuits into jobs](ibm.md#group-circuits-into-jobs)).
- Before an IBM Run records a job, it compares the compiled circuits with IBM's limits on RZ, SX and two-qubit gates per circuit and on the output bits of one Sampler job. A circuit beyond a limit is refused with no job, attempt or shot counted, and circuits that together exceed the output-bit limit go as several jobs ([Limits of one job](ibm.md#limits-of-one-job)).
- In job mode an IBM Run refuses to submit inside a `with Session(...)` or `with Batch(...)` block. In batch or session mode it refuses a container of another device or instance, or one that IBM reports closed or no longer accepting jobs, which the Run reads from the container's details before each job. These refusals count no attempt and no shots. After leaving the `with` block, `run.resume()` continues the same Run. When the Session or Batch of a Run has closed, `run.change_container(container_id="...")` moves the remaining work of that Run, open or reopened with its original backend configuration, to another open container of the same mode, device and instance, and `run.resume()` then continues it. The switch submits and repeats no job, recovers no failed work and does not make the physical conditions of the two containers the same ([Submit and wait](ibm.md#ibm-runtime-prepared-execution)).
- On IBM Runtime, Quantinuum Nexus and Slurm, when a job request raised or lost its acknowledgement and the search by its submission UUID finds no job, `run.wait()` without a timeout raises `RunFailed` with `stage="recovery"` and `status="uncertain"` after the search, instead of waiting without end. `run.resume()` and `run.wait(timeout=...)` search again and collect the job if the provider lists it later, and neither sends it again ([Interrupted attempts](run_archives.md#interrupted-attempts)).
- A missing Nexus upload or compilation raises `RunFailed` with `stage="prepare"` and `status="uncertain"` when `wait()` without a timeout finds no match. A later `resume()` looks for the same request ([Upload and compilation](nexus.md#durable-preparation-boundary)).
- The IBM Runtime search for an execution job includes IBM's mock devices, whose jobs the service's job list leaves out unless asked, so a Run on a mock device can find its job ([Retries and cancellation](ibm.md#retries-and-cancellation)).
- In a `Plan` whose settings are fixed in advance, `resume` and `wait` prepare and submit no further setting while one setting lacks its measurement because its job failed, was cancelled or ended without a result, or because its outcome is uncertain and cannot be read, as for an interrupted Aer measurement, also when that setting was measured directly, and `wait` raises `RunFailed` for that job. A job that failed or was cancelled after returning valid data for its settings, such as the final partial counts of a [Nexus](nexus.md#counts-and-job-status) job, blocks nothing, and data that arrive late for a job that ended without a result can still be collected ([Handle failures](prepared_execution.md#handle-failures)). v1.0.5.post3 could submit further settings first ([Settings submitted directly](run_archives.md#settings-submitted-directly)).
- A pass of `run.resume()` or `run.wait()` that cannot read a job still reads every other pending job and saves the results that pass the Run's checks, then raises that job's error. That pass submits no new work, while earlier passes of the same `run.wait()` may have submitted jobs. A failed write to the Run's folder stops a pass at once ([Reopen the saved Run](run_archives.md#reopen-the-saved-run)).
- After `run.wait()`, use [`run.measure_extra(source)`](run_archives.md#additional-measurements) to measure a supported counts setting again. Each call spends additional shots. `run.analyze(additional=[extra])` combines the chosen counts with the original measurements without starting another job. The original Result and its record of costs stay unchanged, including after reopening.
- For each unassigned setting in a fixed Plan, `run.wait()` uses the single matching direct submission, even when the Run already prepared another circuit for that setting. If several submissions match, choose one with `run.collect(run.completed_observation(attempt), primary=True)`. Collecting only one does not select it. The Run keeps all jobs and their costs ([Settings submitted directly](run_archives.md#settings-submitted-directly)).
- For a saved Run, `run.release_native()` can also release a completed extra measurement’s circuit once no step needs it. Its counts remain available for reanalysis.

### Pilot and main stages, RWPE and ADAPT {#adaptive-runs-in-v106}

- A Run checks both stages of Lanczos with `SensitivitySampling`, FixedGCIM and QFD with `PencilSampling`, and the final measurements of ADAPT with `PencilSampling` before the pilot. With $m$ settings, the two stages require $2m$ circuits and `total_shots` shots. A Run with no measurements needs neither. Quantum RWPE checks the next circuit and its one shot before each step. A reopened Run counts only outstanding requests against its remaining [limits](prepared_execution.md#limits-on-circuits-shots-and-data).
- `run.resume(rebuild_preparations=True)` also rebuilds the interrupted preparation of a pilot or main setting of Lanczos, FixedGCIM, QFD or the final stages of ADAPT, of an RWPE step and of an ADAPT growth query. It uses the saved shots, feedback angle or parameters and seed, and repeats no job. A measurement submitted directly for an equal point does not keep a pilot or main setting from being rebuilt ([Rebuild an interrupted preparation](run_archives.md#rebuild-an-interrupted-preparation)).
- One setting requests at most $2^{63}-1$ shots, so a pilot or main stage of $m$ settings holds at most $m(2^{63}-1)$ shots. Planning refuses a larger stage for `PencilSampling` in FixedGCIM and QFD, and the first preparation of a Run refuses it for `SensitivitySampling`. ADAPT checks the actual basis when growth ends, before the first pilot circuit ([Pilot and main stages in ADAPT](algorithms/gcim_measurements.md#pilot-and-main-stages-in-adapt)). The main-stage shots of each setting are checked once the pilot has decided them.
- Quantinuum Nexus H2 accepts 1 to 10,000 shots per program, IonQ 1 to 1,000,000 per circuit, and IBM Runtime with twirling exactly the product of `num_randomizations` and `shots_per_randomization`, and each setting of a pilot or main stage is one such request. Before the first pilot circuit, a Run checks each pilot setting against that range and the main stage's total against what its settings can hold. ADAPT checks the final basis before the pilot. The main-stage shots of each setting are checked before any main circuit is prepared.
- `SensitivitySampling` still takes its pilot size from `int(total_shots*pilot_fraction)`, the binary64 product truncated, raised to at least $2k$ and lowered to at most `total_shots` $-2k$ for $k$ settings, so each stage keeps two shots per setting. It divides the shots of each stage among its settings in exact integers when binary64 cannot represent them exactly, so each stage spends its shots exactly. In v1.0.5.post3, $2^{56}$ shots over three equal settings gave three shots too many.
- A Lanczos Plan with `SensitivitySampling` whose `degrees` leave a moment of the pilot pencil unmeasured reports its requested shots as unavailable. Running the Plan raises an error listing the missing degrees ([Allocate shots by sensitivity](algorithms/lanczos_guide.md#allocate-shots-by-sensitivity)). With every needed moment known or measured, `plan` refuses a `total_shots` below $4k$ for $k$ measured moment settings and names that minimum, where v1.0.5.post3 made a Plan that its Run refused.
- The main-stage floor of each Lanczos setting is its pilot return, at least 2, capped at $2+\lfloor (U-2)/2\rfloor$ for its share U of the uniform main split, so the floors leave at least half of the main shots above two per setting to the pilot weights. In v1.0.5.post3 the floor was the pilot return capped at U, so a pilot as large as the main stage with every shot returned gave the uniform split whatever the weights. For `total_shots=1200` and `pilot_fraction=0.5` on three settings, weights (1, 0, 0) now give the main stage (398, 101, 101) ([Allocation rule and its limits](algorithms/lanczos_guide.md#allocation-rule-and-its-limits)).
- For Lanczos with `SensitivitySampling`, `result.shot_allocation` and `print(result)` show the shots requested and returned by degree in the pilot and main stages. A new analysis that includes extra main-stage measurements lists their requested and returned shots by degree in `result.shot_allocation.additional`. The allocation includes the floors and the pilot weights or the reason for a uniform main stage. Reanalysis, `load_result` and a reopened Run use the saved decision. The Lanczos iteration state is `lanczos.sensitivity/7`, and a Lanczos Result has schema version 5.
- An RWPE Result uses only the measurements of the steps whose update the Run applied. A measurement collected before a cancellation and before its update stays in the Run's observations and counted shots but not in the Result's samples and contributions, and `result.assess(component="sampling", ...)` judges only the measurements of the applied updates. Before each update, the last one included, the Run checks that no saved measurement repeats the job and program-item identifiers of another ([Continue and save](algorithms/qpe_guide.md#continuation-and-saved-evidence)).

### Resource estimates {#device-assessment-in-v106}

- To replace `nwqlib.scan`, use [`compare`](scientist.md#compare-configured-methods) for several Methods on the same problem, or call `estimate(plan)` for each existing Plan. In v1.0.6 you choose how to rank the rows. The `nwqlib.search` module, its saved selections and `ComparisonRow.prior_work` are no longer supported.
- `estimate` and `compare` take `context` for counting options. Omit `profile`, `allocation`, `assessed_at`, `facts` and `reference`. Read `WorkloadEstimate` directly. The [state-vector memory bound](resources.md#state-vector-memory) gives the bytes to compare with your device. The device models, `nwqlib.backends.assess` and `align_telemetry` from v1.0.5.post3 are no longer available. For accuracy checks on a Result, use [`result.assess`](verification.md#check-against-a-tolerance).
- Replace `ResourceContext.capacities` and `nwqlib.core.Limit` with your own comparison against the reported counts. Use [`ExecutionLimits`](prepared_execution.md) to enforce Run budgets. Omit `instructions`, `host_dependencies` and `program_nodes` from `BackendTarget`. The instruction declarations (`InstructionSupport`) were inputs to the device assessment.
- Read observed times from [`event.timing`](api/backends.md#measured-time) when available. Runs, Results and reports omit the device forecast, device allocation and assessment IDs. Timing records give the wall time of a synchronous submission or kernel call.

### Reanalysis {#reanalysis-in-v106}

`result.analyze(overlap_cutoff=...)` of a FixedGCIM or QFD Result with shots solves its saved group moments again without decoding the count tables, and the new Result has the same scientific outputs as a full analysis of the same data at that cutoff. Call it on the Result that `solve`, `run.wait()` or `load_result` returns, on `run.result` of a Run that `load_run` reopens or on the Result of such a reanalysis. Each of these carries its Plan and data, while a copy made with `result.revise(...)` carries neither and is refused. The Result of a Method that subclasses FixedGCIM or QFD can hold moments of its own, so its first reanalysis reduces them again from the counts. `result.save(...)` refuses group moments that differ from the reduction of the counts, while `run.save(...)` saves the Run's data without this check ([Settings that `analyze` accepts](saved_evidence.md#settings-that-analyze-accepts)).

The refusal of a Result without its Plan or data names the Results to reanalyze instead. `overlap_cutoff` of Lanczos, FixedGCIM, QFD and ADAPT, and `noise_multiplier` and `overlap_fail_prob` of Lanczos, accept a NumPy real as a Python float, both in the Method's constructor and in `result.analyze(...)`, so `numpy.float32(0.1)` keeps its binary32 value. They refuse a Python or NumPy boolean, and `result.analyze(...)` does so before reading any data.

### Chemistry inputs {#chemistry-in-v106}

- The data from `build_gcim_chemistry_problem` gives `reference_state()`, the RHF occupation state. `adapt_method(...)` starts from it, and you can pass it as the `initial_state` of Lanczos or QFD with `data.eigenproblem()` as the Problem ([Chemistry inputs and reference energies](algorithms/gcim_guide.md#chemistry-inputs-and-reference-energies)).
- `data.active_space_problem()` and `data.qsci_method()` give the QSCI Problem, with fixed alpha and beta electron numbers, and the matching reference from the same RHF calculation. QSCI targets the lowest energy of that sector. `data.eigenproblem()` holds a Pauli Hamiltonian whose coefficient cutoffs can remove small terms, so its lowest eigenvalue and the sector energy need not be ordered ([Build the Problem from a molecule](algorithms/qsci_guide.md#build-the-problem-from-a-molecule)).
- `metadata["orbital_basis"]` names the orbitals by an identifier of the exact bits of the geometry, the atomic-orbital order and the molecular-orbital coefficients. A new build of the same geometry can get another name, so reanalyze counts with the measurement Problem saved with them, `plan.reconstruction.measurement_problem`. `metadata["coefficient_cutoff"]` and `metadata["mapping"]` record how the Pauli Hamiltonian was formed.

### Methods of your own {#custom-methods-in-v106}

- When you omit `method` in `plan(problem)`, the error names the built-in Methods that declare the Problem type, if any. For example, `plan` points a `LinearDynamics` user to `LCHS`.
- A controller can associate at most one measurement attempt with each saved checkpoint. If a submission names a checkpoint twice, reuses one from a previous submission or names one that has yet to be saved, the Run rejects the submission before recording it. You can still open the Run and read earlier results.
- `FixedCircuitArchive` from `nwqlib.algorithms.authoring` provides `save_archive` and `load_archive`. Put it first in the bases of your Method and name your Result class in `result_type` and your own Records in `problem_type`, `output_type` and `reconstruction_type`. It covers a Plan whose Problem and output are built-in kinds or those Records and whose blocks `write_blocks` saves, and it saves the Method's data in `nwqlib.fixed_circuit/1`. It also saves the SymPy objective and variables of an `Optimization`, so the Method's `analyze` can evaluate the objective of a reopened Plan. Before it writes any of its own files, `save_archive` raises `TypeError` for a Plan it cannot rebuild, such as one whose Method has a field holding an operator or state input like a `StateData` initial state, or one with a Record, such as a `Source`, in a field declared with `Any`, which loading would rebuild as a plain dict. Declaring the Record type, as in `dict[str, Source]`, saves and reopens such a field. A Run with a folder has already created that folder and its run log when `save_archive` runs, so remove the folder of such a failed `prepare` before retrying ([When the archive hooks are required](own_circuit.md#when-the-archive-hooks-are-required)).
- Override `Method.measurements(plan)` when your `execute` does not measure each point of each experiment once, and build each count with `nwqlib.resources.records.measurement_count` ([Adaptive Methods](algorithm_protocol.md#adaptive-methods)).
- Under `with_batching`, a Method of your own written on `Method` with its default execution shares an IBM job only among the rows of one template and sends its other circuits one per job. A Method that subclasses a built-in Method with fixed settings, such as `FixedGCIM`, groups circuits of equal shots as that Method does.

### Subclasses and QHD refinement {#method-fixes-in-v106}

- QCELS, SPE, RFE and RWPE subclasses that keep their estimator can plan, run, save and reopen experiments. RWPE uses the selected Method's `analyze` for its first Result and for reanalysis. The built-in analysis uses the saved mean and step count to report the Gaussian without repeating any update.
- `load_run` and `load_result` given a subclass of Lanczos, QSCI, ADAPT, LCHS or QHD as `method=` rebuild that subclass, so a Run prepared or finished with it reopens and finishes, and its saved Result loads and reanalyzes with the subclass's own `analyze`. v1.0.5.post3 rebuilt the built-in class and refused the Run or Result as differing from its Plan. v1.0.5.post3 refused a subclass of QLS at planning, and such a subclass now plans, runs, saves and reopens in the same way. `resource_breakdown` of a quantum LCHS Plan and `result.verify` of an LCHS Result now also accept a subclass of LCHS, which v1.0.5.post3 refused ([What stays associated](run_archives.md#what-stays-associated)).
- With shots, a QHD box refinement reads the valid outcomes of each level as rows of grid indices, one per variable, instead of converting each to one index of the whole grid. A level of 64 or more binary-encoded qubits, whose grid has more points than NumPy's largest array size, the range of the signed platform index `np.intp`, therefore no longer stops at that conversion with `ValueError: invalid dims`, as it did in v1.0.5.post3.

### Measurements that an ADAPT Result uses {#adapt-evidence-in-v106}

- With `PencilSampling`, the allocation and the main pencil of ADAPT use the Run's own pilot and main-stage measurement of each setting. In v1.0.5.post3 a direct measurement of a stage setting collected before the Run's own measurement replaced it, so the order of collection could change the main-stage shots and the eigenvalue. A saved Result records which main-stage measurements formed its pencil, and reanalysis reads those ([Pilot and main stages in ADAPT](algorithms/gcim_measurements.md#pilot-and-main-stages-in-adapt)).
- `result.history[k].contribution_ids` lists the measurements that round $k$ was the first to use, and without a completed main stage `result.contribution_ids` lists those of all rounds. A measurement submitted directly belongs to no ADAPT round. In v1.0.5.post3 a round listed every measurement collected between two screens, and the Result every collected growth measurement ([Continue and reanalyze](algorithms/gcim_adapt.md#continue-and-reanalyze)).
- `run.cancel().wait()` returns the last solved pencil without waiting for a growth circuit that was prepared but never submitted, including after a remote compilation ended. Its preparation stays counted.
- The first Result of an ADAPT Run, and the Result after a cancellation, come from the `analyze` of the Plan's Method, so a subclass that sets another default `overlap_cutoff` reports them as its reanalysis does. v1.0.5.post3 reported them without that default. When no measurement supplied the pencil, as for an operator that is a multiple of the identity, the `population` of `result.overlap_noise` is None, where v1.0.5.post3 gave `"main_after_pilot"` with `PencilSampling` and `"adaptive_reuse"` without it.
- ADAPT can start in a Run that already contains direct measurements. It measures the settings it needs itself, so a separate measurement of a future setting costs extra even if the angles match. The optimizer counts each distinct input once against `max_evals`. In v1.0.5.post3 a new Run with direct measurements could not start ADAPT.

### Chemistry units and reference methods {#chemistry-units-in-v106}

- Give `build_gcim_chemistry_problem` coordinates in `"Angstrom"` or `"Bohr"`, in any letter case. The builder records that unit in `metadata["unit"]` and refuses other units before PySCF reads the geometry. v1.0.5.post3 passed the unit to PySCF. For example, PySCF 2.15.1 read a bond length of 0.074 nm as 0.074 Angstrom, while the metadata still said nm. Convert that length to 0.74 Angstrom. Replace the aliases `"A"` and `"au"` with `"Angstrom"` and `"Bohr"`, respectively ([Chemistry inputs and reference energies](algorithms/gcim_guide.md#chemistry-inputs-and-reference-energies)).
- `reference_methods="mp2"` runs MP2 just as `("mp2",)` does. v1.0.5.post3 skipped a reference given as a single string. The builder checks every name before it starts the calculation and accepts MP2, CCSD and CASCI. A request such as `("mp2", "ccsd(t)")` raises `ValueError` where v1.0.5.post3 ignored the unsupported name.

### Direct submissions and backend limits {#direct-submissions-in-v106}

- If a required credential environment variable is missing, IonQ stops before recording a job and IBM Runtime stops before counting the preparation that needs a connection. Set the variable and continue the same Run.
- For a `Plan` with fixed settings and `execution="classical"`, `run.wait()` uses the result of a [direct submission](run_archives.md#settings-submitted-directly) even after `load_run`. v1.0.5.post3 repeated the calculation and could refuse to analyze the duplicate results. Prepare and submit a classical routine in the same Run. A different Run refuses the routine before it executes, where v1.0.5.post3 executed it and recorded a failed attempt.
- Aer uses the Run's current `simulator_memory_mb`, including when a Run reopens on a computer with a different default. For readouts other than counts, NWQLib checks the simulation memory [before counting the attempt](prepared_execution.md#checks-just-before-submission). Aer checks a counts simulation after the attempt is counted.
- For both Sampler and Estimator, IBM Runtime checks that an explicit `initial_layout` has one physical qubit per logical qubit before counting a preparation. The check also rejects `environment.private=true` and, for Estimator, `default_shots` or `default_precision`. v1.0.5.post3 counted a preparation before rejecting these options ([Options that are refused](ibm.md#options-that-are-refused)).
- [IonQ](ionq.md#byte-limits-and-timeouts) enforces `max_response_bytes` on each response as it arrives. A job can complete before a large response reaches this limit.

### Energy shifts, chemistry metadata, subclasses and collected measurements {#collected-measurements-in-v106}

- For a Lanczos or FixedGCIM Result from quantum execution on a dense, CSR or CSC matrix, `EnergyShiftOptions.for_result` now selects `relation="matrix_entries"` by default. `verify_energy_shift` compares the entries of the input matrices in their original dimension. v1.0.5.post3 compared the padded Pauli form that the circuits measured. For a shift of $0.5I$, v1.0.5.post3 rejected `diag(0, 1, 2)` after padding and `diag(1.25, 0.51)` after conversion, even though the input entries have the exact shift. It accepted `diag(1, 0.1)` even though its second diagonal entry changed by $0.5-2^{-55}$ in binary64. Code that passed `relation="pauli_table"` with such a baseline passes `"matrix_entries"` or leaves `relation` out ([Two-Result energy shift](verification.md#two-result-energy-shift)).
- `build_gcim_chemistry_problem` computes from its own copy of the geometry and records that copy. In v1.0.5.post3 a bond scan that edited one nested coordinate list between builds changed `metadata["geometry"]` of the earlier results, and of the summaries that their `to_dict()` had returned, to the last geometry, while their energies belonged to the geometry they were computed from. `to_dict()` now returns copies of the metadata and the reference energies ([Chemistry inputs and reference energies](algorithms/gcim_guide.md#chemistry-inputs-and-reference-energies)).
- A QSCI Run records its selected determinants and coefficients before it calls the Method's `analyze`, which then runs once. A subclass of `QSCI` whose `analyze` returns an instance of a Result class that keeps only the eigenvalue, named in `result_type`, now gets that Result, and one whose `analyze` returns a `QSCIResult` with added fields gets a Result that prints, saves and gives its determinants and coefficients. Both come from the Run and from the Run that `load_run(path, method=...)` reopens with the subclass. v1.0.5.post3 read a private field of the Result that `analyze` returned, so the first subclass raised `AttributeError` after all its shots and the second had no determinants or coefficients ([Save, reopen and reanalyze](algorithms/qsci_guide.md#save-reopen-and-reanalyze)).
- `refine_box` and `solve_augmented_lagrangian` raise `TypeError` for a subclass of `QHD` before they create a folder or start a round, because their results and resume rebuild the built-in class from its saved settings. v1.0.5.post3 ran the rounds and then recorded a subclass without fields of its own as the built-in `QHD`, or failed to build the result of a subclass with a field. Pass `QHD` with the same settings, or run the subclass one Plan at a time with `solve` ([QHD](algorithms/qhd.md)).
- For sampled SPE and RFE, a new analysis can include additional tables even when the original request returned in full. Each `QPEExposure` reports the request for one table, the total `selected_requested` and the total `received`. The draw multiplicity is unchanged, and `requested_exposure_complete` refers to all selected requests ([Read the result](algorithms/qpe_guide.md#meaning-of-the-result)).
- For FixedGCIM and QFD with `PencilSampling`, only the scheduled pilot measurements determine the allocation. A new analysis can include further main-stage measurements. The printed Result gives both the original allocation and the number of returned main shots used in that analysis. Its `max_analysis_work` and `max_bytes` limits apply to the tables it uses ([Planning checks for FixedGCIM and QFD](algorithms/gcim_measurements.md#planning-checks-for-fixedgcim-and-qfd)).
- `SampledPairs` rejects a known repeated sampler stream before submission even with explicit `shots`. Analysis of rows that share such a stream still reports raw means and available deterministic bias bounds, with no sampling radius or covering interval ([Sampled estimates and their confidence](algorithms/lchs_evolution.md#sampled-estimates-and-their-confidence)).
- QSCI identifies each export from `run_counts(run)` by the measurements chosen for each setting. Repeated exports of the same selection share one identity. Selecting another measurement gives `analyze_counts` a distinct input and Plan, even within one Run ([Save, reopen and reanalyze](algorithms/qsci_guide.md#save-reopen-and-reanalyze)).
- In [QCELS](algorithms/qpe_guide.md#qcels-schedule), `num_times=1` uses powers 0 and 1, so `max_power=1` suffices even for a longer time window. For a spread schedule the powers now follow the integer floor formula. For example, with 64 positive powers ending at 154, the 22nd positive power is 52, where floating-point rounding in v1.0.5.post3 gave 51. For these schedules a new Plan can give different circuits, costs and estimates. Planning checks the schedule and analysis limits before computing the unitary polar factor or expanding a dense Hamiltonian in Pauli terms.

## v1.0.5.post3 (2026-12-04)

- QSCI reports the exact depth of each listed gate sequence before compilation. The workload depth also includes measurement and repetitions.
- QSCI uses the number of distinct single and double substitutions to bound the memory needed to search for additional determinants. With supplied counts it also uses the measured determinants to forecast classical workspace. See [memory checks and forecast](algorithms/qsci_guide.md#memory-checks-and-forecast).
- QSCI saves Plans, Runs and Results in `qsci/6`. To open a `qsci/5` archive, use 1.0.5.post2. Its measured counts and measurement-basis Hamiltonian can be analyzed with the current version.

## v1.0.5.post2 (2026-12-04)

- With [Hamiltonian-guided QSCI](algorithms/qsci_guide.md#guided-ground-state), `solve(problem, method=QSCI(reference=...), shots=...)` builds measurement circuits from an active-space Hamiltonian and a paired reference determinant. It distributes the total shot budget across all excitation groups, each with four circuits. `plan.problem` holds the original Hamiltonian, and `plan.reconstruction.measurement_problem` gives it in the orbitals used for the measurements. IBM Runtime groups the circuits by shots while recording the result of each circuit separately.
- Replace the constructor keyword `preparations=...` with `QSCI.from_preparations(preparations, reference=...)` and supply `shots` per setting. On IBM, a new Run submits these circuits in one Sampler job and returns counts for each setting. To analyze existing counts, use `QSCI(reference=...).analyze_counts(measurement_problem, acquisition=counts)`.
- All three QSCI entry points default to [spin-string enrichment](algorithms/qsci_selection.md#frontier-enrichment). The final Ritz solve combines the corrected measured state with up to 512 Hamiltonian-selected determinants and reports the energy and residual before and after enrichment. Pass `candidates="measured"` for the measured-space correction alone. To reproduce a nested analysis of measured candidates, request `candidates="measured", solver="nested"`.
- In code using `quartet_preparations`, change the keyword `banks` to `groups`. The gate-list builder `bank_operations` is now `excitation_operations`, and `quartet_banks` is now `group_excitations`. In saved design JSON for the example helper `qsci_design.py`, rename the optional key `banks` to `groups` and replace calls to `bank_preparations` with `excitation_preparations`.
- Saved Plans, Runs and Results use `qsci/5` for QSCI and `lchs/13` for LCHS. Open earlier QSCI formats (`qsci/2`, `qsci/3` and `qsci/4`) and `lchs/12` with the build that wrote them. For QSCI, measured bitstrings, counts, the measured-basis Hamiltonian and the bit-to-orbital mapping can also be supplied to the [current analysis](algorithms/qsci_guide.md#analyze-counts-measured-elsewhere). LCHS reports the required archive version before loading its nested product-formula settings.
- Both signed transport entry points require a finite positive `error_budget` when given and an integer `degree` when specified. Omit the budget in `signed_transport_bound` to compute the enclosure without a pass/fail decision.

## v1.0.5.post1

In v1.0.5, `select_trotter_step_count` and the product-formula routes of LCHS supported orders 1 and 2. Both now also use the fourth-order and higher even-order recursive Suzuki formulas on Pauli Hamiltonians. Pass the desired `order` and an operator-norm error budget, then use the returned selection with `build_trotter_evolution_circuit`, or set `order` on `Trotter` or `TrotterErrorBudgeted` in LCHS. The [Trotterization guide](api/subroutines/trotterization.md) explains how the bound is chosen.

LCHS Results and Plans saved by v1.0.5 whose Method uses `Trotter` or `TrotterErrorBudgeted` cannot be loaded by this version, because these option records are now at schema version 2. Open those with v1.0.5, or plan and run the problem again. At orders 1 and 2, step counts, error bounds and circuits are unchanged, and the resource estimates change as listed below.

- At every even order of 4 or more, `select_trotter_step_count` with `bound_variant="auto"` takes the smallest of a Taylor-remainder norm bound and a [connected-support bound](api/subroutines/trotterization.md#connected-support-bound) that NWQLib derives from Theorem 1 of Schubert and Mendl ([arXiv:2306.10603v2](https://arxiv.org/abs/2306.10603v2)), and at order 4 also a commutator bound for two contiguous, qubit-wise commuting blocks of terms. `bound_variant="connected_tree"`, `"two_block"` and `"suzuki_norm"` request one bound. For chains with nearest-neighbor terms, the connected-support bound lowers step counts that the norm bound gives, for example from 1,752 to 615 sixth-order steps on a 32-qubit open chain with transverse and longitudinal fields.
- `signed_transport_bound` and `select_signed_transport_steps`, with their records `SignedTransportBound` and `SignedTransportSelection`, enclose the error of the whole product at a repetition count that you name, keeping the cancellation between steps ([signed transport certificate](api/subroutines/trotterization.md#signed-transport)). Their cost grows with the Pauli algebra of the terms, and `max_work` and `max_bytes` stop them with the work done so far. On a three-spin Ising chain at order 4 they prove 14 steps sufficient where the selector needs 65.
- In LCHS, each node of a higher-order product formula uses the smallest of the same bounds on its kept terms, and the node record names it. The coherent SELECT, the classical evaluation and sampled pairs with `product_formula="plain"` apply the recursive formula, and planning checks the size of its rotation sequence before forming it. Richardson, MPF and PTSC sampled pairs and periodic stencils keep their orders.
- `LCHSRefinement` has `pf_bound="signed_transport"` and `transport_degree`, which refine a fixed-step product formula with the signed certificate of every node ([LCHS refinement](algorithms/lchs_guide.md#explicit-checks-and-saved-results)). `dense_validation` is refused for an order above 2. `LCHSRefinement` is also at schema version 2.
- The classical product-formula evaluation now estimates 128 bytes, not 16, for each rotation of its sequence, and the planning work of sampled pairs includes forming the rotation sequence and its row tables. An explicit `max_bytes` or `max_select_work` can therefore refuse a plan that v1.0.5 accepted.
- Recorded evidence names the formula of its order, such as `suzuki_4_sorted_pauli_product`, and gives the number of Strang stages per step (`trotter_stages_per_step`, `select_formula_stages_per_step`).

## v1.0.5 (2026-12-02)

Relative to v1.0.4, this release adds the [QSCI](#qsci-in-v105) [Method](glossary.md#method), which estimates the lowest energy of an active-space Hamiltonian from determinants selected from measured occupations, with the new [Problem](glossary.md#problem) `ActiveSpaceProblem`. QLS computes its QSP phases at the first circuit preparation of a [Run](glossary.md#run) instead of at planning ([QLS phases](#qls-phases-in-v105)). Quantum ADAPT-GCiM stores the commutators of its pool once in a shared table, which lowers the memory of planning ([ADAPT commutators](#adapt-commutators-in-v105)).

The new `nwqlib.problems.oscillators` module builds a `LinearDynamics` problem from the masses, material parameters and initial conditions of a passive oscillator network. Supply the force or loading history of each Maxwell arm and select the masses and springs whose energy you want. The [oscillator example](oscillators.md) uses LCHS to compute the kinetic energy of a mass after release.

The release also changes how you write and read a configuration:

- Twenty-five options of the built-in Methods have shorter names ([Renamed options](#renamed-options-in-v105)).
- LCHS takes the options of each route inside a record of that route ([LCHS route options](#lchs-route-options-in-v105)), as in `LCHS(ham_evo=Trotter(steps=4))`.
- `nwqlib.algorithms` exports only the 13 Methods and two exceptions, and the other names are imported from the module of their family ([Imports from `nwqlib.algorithms`](#imports-in-v105)).
- Methods, option records, Problems, [Plans](glossary.md#plan) and comparisons print as short summaries, and Methods and option records print in constructor syntax ([Displays, completion and discovery](#displays-in-v105)).
- `result.analyze(...)` of a built-in Method refuses every setting name that the Method does not accept ([Reanalysis settings](#reanalysis-in-v105)).
- The [descriptor version](#descriptor-versions-in-v105) of each Method of v1.0.4 goes up by one.

The renamed and regrouped options are meant to compute what v1.0.4 computed. In the cross-version checks, the configurations tested reproduced the scientific values obtained with v1.0.4, apart from the no-evolution sampling-radius change described under [Other changes](#other-changes-in-v105).

IBM jobs go through the client-side primitives of qiskit-ibm-runtime, and the `ibm` extra requires version 0.52.0 or later ([IBM Runtime](#ibm-runtime-in-v105)).

All 13 built-in Methods completed a small problem on the Quantinuum Nexus H2-1LE emulator. The [Nexus guide](nexus.md#what-has-been-checked) gives the scope of those runs and links to a notebook for using your own project. The stable environment uses Python 3.14.10 and pandas 2.3.3. The package still supports Python 3.12 and later.

This version cannot load the [Results](glossary.md#result), Runs, constrained [QHD](algorithms/qhd.md) and box-refinement archives or QHD run directories written by v1.0.4 ([Formats](#formats-in-v105)). Open those with v1.0.4, or plan and run the problem again.

### QSCI {#qsci-in-v105}

The [QSCI guide](algorithms/qsci_guide.md) describes the Method, its counts, its selection rules and its limits.

- `QSCI` in `nwqlib.algorithms` measures prepared states in the occupation-number basis, selects determinants among the measured ones by their two-state energy gain up to each cap, and returns the lowest eigenvalue of the Hamiltonian projected onto them. `QSCI.analyze_counts` analyzes counts measured elsewhere, or the counts of an earlier Result, without a new measurement, so two selection rules can be compared on identical data.
- `ActiveSpaceProblem` in `nwqlib` holds an ordered fermionic Hamiltonian, the modes of each spin, the electron numbers, the orbital basis and a tolerance for the Hermiticity of the coefficients.
- For restricted orbitals with equal alpha and beta electron counts, `spin_partners="if_verified"` checks spin exchange on the normal-ordered coefficients of the Hamiltonian. Writing an on-site interaction as a product of occupations or as a normal-ordered ladder string gives the same exchange decision. The [QSCI guide](algorithms/qsci_selection.md#candidate-rules-and-spin-partners) gives the coefficient tolerance.
- Planning checks the action of the Hamiltonian and the projection of the reference determinant against `max_bytes` before any shot. `plan.reconstruction` (`QSCIReconstruction`) gives a forecast of the largest candidate set, projected dimension, memory and string applications that the counts allow. The analysis checks the sizes it reaches. `run_counts` returns the counts of a completed Run, with the job and position of each setting's counts, also when its analysis failed.
- `QSCIResult` gives for each selected determinant the reasons it was a candidate (`membership`, `origins`, `origin_counts`) and how often it was measured (`returned_counts`), the outcomes corrected by configuration recovery (`recovered_outcomes`) and the string applications of the analysis (`string_applications`). With `solver="measured_space"`, `stop_reason` is the stop of the correction, and `measured_space.core_stop_reason` is the stop of the nested core.
- `nwqlib.algorithms.qsci` exports `QSCI`, `QSCIResult`, `SpinStrings`, `CountStratum`, `OccupationCounts`, `occupation_counts`, `run_counts`, `LogicalPreparation`, `quartet_preparations`, `QSCIStep`, `QSCIPools`, `SettingCounts`, `SpinPartnerCheck`, `RecoveryRecord` and `MeasuredSpaceRecord`. `nwqlib.algorithms.qsci.integrals` reads XACC and unrestricted FCIDUMP integrals and rotates integrals into fixed orbitals. `nwqlib.algorithms.qsci.quartets.window_operations` builds two-window orbital-mixing preparations.
- `SpinStrings(halves="recovered")` uses the supplied orbital occupations to restore the target electron count of each spin. NWQLib draws the orbitals to fill or empty without replacement. The [configuration recovery guide](algorithms/qsci_selection.md#configuration-recovery) gives the probability law and explains how the seed determines a repeatable result.
- QSCI's descriptor is `qsci` version 1, listed as `qsci@1`, and its method archive format is `qsci/2`.

### QLS phases {#qls-phases-in-v105}

The [QLS guide](algorithms/qls_guide.md#phase-synthesis-in-a-run) describes when the phases are computed and where they are kept.

- `plan`, `estimate`, `compare`, printing a Plan and saving it compute no QSP phases. The Plan fixes the polynomial, the phase target and the structure of the QSVT sequence, and the first circuit preparation of a Run computes the phases once, before any circuit is compiled or submitted. The other settings of the Run and the reopened Run use the same phases, and each Run computes its own.

    For example, for `LinearSystem(A=[[1, 0], [0, 1e-4]], b=[1, 1])`, `plan` and `estimate` take 0.4 s together, where planning with the phase synthesis took 17.7 s, with Python 3.12.14, NumPy 2.5.2 and SciPy 1.18.1 on an Apple computer with one thread. The first preparation of a Run then takes the time to compute the phases and build the circuit. In the cost table of the [QLS guide](algorithms/qls_guide.md#error-budget) for this system, the phase synthesis took 11.5 s and building the circuit took 52.5 s, with Qiskit 2.6.2 and Aer 0.18.2.

- A phase synthesis that misses its target, or one stopped by `max_bytes`, now raises from `prepare` or `solve` instead of `plan`, and the row of that QLS Method in `compare` has a Plan.
- The circuit memory estimate that `prepare` compares with `max_bytes` sets aside 72,000 bytes for each phase index whose rotation definition cannot be shown to be available for reuse. The comparison comes before the phase synthesis ([Circuit memory estimate](algorithms/qls_resources.md#circuit-memory-estimate)). On a computer with 36 GB of memory, `prepare` therefore refuses `LinearSystem(A=[[1, 0], [0, 1e-5]], b=[1, 1])` with `QLS()` before it computes the phases.
- `QLSReconstruction.phase_solution`, `phase_error`, `phase_tolerance` and `phase_fft_lengths` are removed. The Plan holds `QLSReconstruction.phase_recipe` (`QLSPhaseRecipe`), whose `tolerance` is the phase target. The Result gives `phase_record`, the name of the phases its circuits used, and `phase_error`, their residual. Read `result.phase_error` where you read `result.plan.reconstruction.phase_error`, and `phase_recipe.tolerance` where you read `phase_tolerance`. The phases and their transform lengths are a `QLSPhaseRecord` saved with the Run and with a saved Result. When a Run's data no longer hold the phases that its circuits name, `phase_error` is `None` and the phase term of `QLSVerification` is unknown.
- The QSVT sequence is one block whose record lists its parts and their numbers (`SelectedDefinition.calls`, which holds `StructuredCall` records, exported from `nwqlib.blocks`). `SelectedBlock.bind(calls=...)` binds such a block. The preparation record of a circuit names the Method data it used in `LogicalPreparationReceipt.evidence`, also given as `LogicalCircuit.evidence`.
- The polynomial, its degree, the phase target, the circuits and the resource estimates do not change. Estimates of nine QLS workloads were identical before and after the change, and the matched solves returned the same solution.

### ADAPT commutators {#adapt-commutators-in-v105}

- Planning of quantum ADAPT keeps the commutators of all pool members in one table. The table holds the distinct Pauli labels once, and each member's rows as label positions and coefficients ([ADAPT queries](algorithms/gcim_guide.md#adapt-queries)).

    For example, on H6 in STO-3G with 12 qubits, planning raised the process footprint by 59 MB for exact readout (without shot sampling, subject to numerical rounding), where it raised it by about 300 MB before, and a saved Run with its Plan takes 38 MB instead of 261 MB. These measurements used Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1, Qiskit 2.6.2 and Aer 0.18.2 on macOS arm64. Gradients, chosen generators, measurement groups, shots and energies were identical in the matched runs.

- `AdaptPoolMember.commutator` is replaced by `commutator_rows`, the number of rows of the member's commutator. It is `None` when no commutator was formed and 0 when the commutator is empty. `AdaptReconstruction.commutators` (`AdaptCommutatorTable`) gives the numbers of distinct labels and rows. The rows themselves are no longer readable from a public record.
- The `max_products` check counts less work than before, so a limit that accepted a Plan still accepts it. The `max_bytes` check of the commutators covers the table's stages. An explicit limit close to the planning memory can refuse at another stage than before.

### Imports from `nwqlib.algorithms` {#imports-in-v105}

`nwqlib.algorithms` exports the Methods `ADAPT`, `ExpectationMethod`, `FixedGCIM`, `LCHS`, `Lanczos`, `QCELS`, `QFD`, `QHD`, `QLS`, `QSCI`, `RFE`, `RWPE` and `SPE`, and the exceptions `ApplicabilityError` and `ResourceLimitError`. The names below are no longer available from `nwqlib.algorithms`. Import each from the module on its left, for example `from nwqlib.algorithms.qhd import QuadraticSchedule`. The objects themselves are unchanged.

| Module | Names |
| --- | --- |
| `nwqlib.algorithms.qhd` | `QHDAnalysis`, `QHDVerification`, `QuadraticSchedule`, `CubicSchedule`, `ShiftedCubicSchedule`, `UniformState`, `KineticGroundState`, `GaussianState`, `solve_augmented_lagrangian`, `plan_augmented_lagrangian`, `resume_augmented_lagrangian`, `load_augmented_lagrangian`, `constrained_grid_minimum`, `ConstrainedQHDResult`, `AugmentedLagrangian`, `MultiplierBounds`, `ConstraintPreprocessing`, `AbsorbedBound`, `ALIteration`, `ALEvaluation`, `ALResources`, `AugmentedLagrangianRecord`, `InnerRepresentation`, `SlackAxis`, `FormTrial`, `ConstrainedGridMinimum`, `refine_box`, `resume_box_refinement`, `load_box_refinement`, `BoxRefinement`, `RefinementLevel`, `RefinementResources`, `BoxRefinementResult`, `StallSplit`, `BinarySynthesis`, `circuit_resources`, `run_resources`, `QHDCircuitResources`, `QHDSynthesisProjection`, `QHDErrorSource`, `QHDRunResources`, `QHDRunEntry`, `evolution_bound`, `QHDEvolutionBound` |
| `nwqlib.algorithms.gcim` | `ADAPTResult`, `AdaptVerificationOptions`, `BoundedRitzGrowth`, `FixedGCIMBasis`, `FixedGCIMResult`, `PencilAcquisition`, `PencilSampling`, `ProjectedPencil` |
| `nwqlib.algorithms.lanczos` | `LanczosResult`, `SensitivitySampling` |
| `nwqlib.algorithms.qfd` | `QFDResult` |
| `nwqlib.algorithms.qpe` | `QPEAnalysis`, `QPEVerification` |
| `nwqlib.algorithms.lchs` | `LCHSAnalysis` |
| `nwqlib.algorithms.expectation` | `ExpectationAnalysis` |
| `nwqlib.algorithms.protocol` | `Method`, `AlgorithmDescriptor` |
| `nwqlib.algorithms.registry` | `Registration`, `AlgorithmRegistry`, `third_party_registrations`, `builtin_registrations`, `algorithm_card`, `options_schema`, `direct_method` |

To write your own Method, import `Method` and `AlgorithmDescriptor` from `nwqlib.algorithms.protocol`. `write_blocks` and `read_blocks`, which v1.0.4 documented in `nwqlib.blocks._archive`, are exported from `nwqlib.blocks`.

### Renamed options {#renamed-options-in-v105}

Each option below has a new name with the same meaning and default, and it accepts the values it accepted in v1.0.4. The four LCHS route fields also accept the records described under [LCHS route options](#lchs-route-options-in-v105). The constructor refuses an old name with the message "Extra inputs are not permitted". Messages that name an option use the new name.

| Method or record | v1.0.4 name | New name |
| --- | --- | --- |
| LCHS | `hamiltonian_evolution_backend` | `ham_evo` |
| LCHS | `lcu_select_implementation` | `lcu_select` |
| LCHS, QHD | `initial_state_preparation` | `init_prep` |
| LCHS | `lcu_state_preparation` | `lcu_prep` |
| LCHS | `observable_estimator` | `estimator` |
| LCHS | `approximation_tolerance` | `approx_tol` |
| LCHS | `source_drop_allowance` | `source_drop` |
| LCHS | `psd_tolerance` | `psd_tol` |
| QCELS, SPE, RFE, RWPE | `controlled_power_backend` | `ctrl_power` |
| QCELS, SPE, RFE, RWPE | `controlled_power_error_budget` | `ctrl_power_budget` |
| QLS | `block_encoding_implementation` | `block_encoding` |
| QLS | `encoded_solution_norm_estimate` | `norm_estimate` |
| QLS | `phase_residual_tolerance` | `phase_tol` |
| Lanczos | `overlap_failure_probability` | `overlap_fail_prob` |
| Lanczos | `overlap_noise_multiplier` | `noise_multiplier` |
| Lanczos | `overlap_cutoff_policy` | `cutoff_policy` |
| ADAPT, FixedGCIM, QFD | `max_native_two_qubit_depth` | `max_2q_depth` |
| FixedGCIM, QFD, Lanczos, ExpectationMethod | `max_classical_products` | `max_products` |
| ADAPT | `input_symmetry_tolerance` | `symmetry_tol` |
| ADAPT | `optimize_max_evaluations` | `max_evals` |
| ADAPT | `pauli_coefficient_cutoff` | `pauli_cutoff` |
| ADAPT | `energy_change_tolerance` | `energy_tol` |
| ADAPT | `residual_norm_tolerance` | `residual_tol` |
| QHD | `include_boundary_points` | `boundary_points` |
| ExpectationMethod | `preparation_choice` | `prep_choice` |

The same names change where they reach other public code:

- The keywords `resolve_lchs_coefficient_plan(approx_tol=...)` and `cartesian_decomposition(psd_tol=...)`, which were `approximation_tolerance` and `psd_tolerance`.
- The keys `"ham_evo"` and `"psd_tol"` of the dict that `lchs_quadrature_summary` returns, which were `"hamiltonian_evolution_backend"` and `"psd_tolerance"`.
- The fields `AdaptSymmetry.symmetry_tol`, `AdaptReconstruction.pauli_cutoff` and `AdaptReconstruction.energy_tol` of an ADAPT Plan, which were `input_symmetry_tolerance`, `pauli_coefficient_cutoff` and `energy_change_tolerance`.
- The Lanczos reanalysis settings, `result.analyze(overlap_cutoff=..., cutoff_policy=..., noise_multiplier=..., overlap_fail_prob=...)`.

The LCHS error component `initial_state_preparation` in `result.facts` keeps its name, and so do the `LanczosResult` fields `analysis_cutoff_policy`, `analysis_noise_multiplier` and `analysis_failure_probability`.

### LCHS route options {#lchs-route-options-in-v105}

Four fields of `LCHS` choose a route: `ham_evo`, `init_prep`, `lcu_prep` and `estimator`. Each takes the route's name or a record with the route's options ([Route options](algorithms/lchs_evolution.md#route-options)). A name stands for the record with its defaults, so `LCHS(ham_evo="trotter")` and `LCHS(ham_evo=Trotter())` are the same Method with the same content id. Import the records from `nwqlib.algorithms.lchs`.

The routes `"auto"`, `"direct"`, `"analytic"`, `"plain"` and `"mpf"` have no options and stay names. Change one option of an existing Method by replacing the whole record, as in `method.revise(estimator=method.estimator.revise(fail_prob=.2))`.

The 25 LCHS options that only one route reads moved into the records, with the same defaults:

| v1.0.4 `LCHS` option | New place |
| --- | --- |
| `trotter_steps` | `Trotter.steps` |
| `trotter_synthesis_tolerance` | `Trotter.synthesis_tol` |
| `trotter_order` | `Trotter.order` or `TrotterErrorBudgeted.order` |
| `max_trotter_steps` | `Trotter.max_steps` or `TrotterErrorBudgeted.max_steps` |
| `dense_control_route` | `DenseExact.control_route` |
| `max_dense_select_slots` | `DenseExact.max_select_slots` |
| `qsp_route` | `QSPBlockEncoding.route` |
| `initial_state_mps_max_bond_dim`, `initial_state_mps_threshold`, `initial_state_mps_num_layers` | `init_prep=MPSCircuit(max_bond_dim=..., threshold=..., num_layers=...)` |
| `lcu_mps_max_bond_dim`, `lcu_mps_threshold`, `mps_num_layers` | `lcu_prep=MPSCircuit(max_bond_dim=..., threshold=..., num_layers=...)` |
| `moment_failure_probability` | `Coherent.fail_prob` |
| `pair_repeats` | `SampledPairs.repeats` |
| `pair_failure_probability` | `SampledPairs.fail_prob` |
| `pair_kernel` | `SampledPairs.kernel` |
| `pair_source_time` | `SampledPairs.source_time` |
| `pair_control_copies` | `SampledPairs.control_copies` |
| `pair_step_buckets` | `SampledPairs.step_buckets` |
| `pair_product_formula` | `SampledPairs.product_formula` |
| `pair_pf_allowance` | `Richardson.pf_allowance` or `PTSC.pf_allowance` |
| `pair_mu_cap` | `PTSC.mu_cap` |
| `pair_taylor_cutoff` | `PTSC.taylor_cutoff` |
| `pair_qsp_bank` | `SampledPairs.qsp_bank` |

For example, `LCHS(hamiltonian_evolution_backend="trotter", trotter_steps=2, trotter_order=1)` becomes `LCHS(ham_evo=Trotter(steps=2, order=1))`. `LCHS(observable_estimator="sampled_pairs", pair_repeats=4, hamiltonian_evolution_backend="trotter", trotter_steps=2, pair_product_formula="richardson")` becomes `LCHS(ham_evo=Trotter(steps=2), estimator=SampledPairs(repeats=4, product_formula="richardson"))`.

- The default `ham_evo="auto"` carries no options. With a dense $A$, v1.0.4 accepted `"auto"` with a non-default `dense_control_route` or `max_dense_select_slots`. Write the backend out instead, as in `LCHS(ham_evo=DenseExact(max_select_slots=8192))`. The computed values are those of v1.0.4.
- An option can be written only inside the record of the route that reads it. The nine options that v1.0.4 accepted without effect, such as `lcu_mps_threshold` with the direct coefficient preparation, and combinations such as `trotter_order=1` with `dense_exact`, therefore cannot be written. Combinations across fields, such as `SampledPairs` with `dense_exact`, are still refused when the Method is built. The `UserWarning` that `plan` gave when it set `trotter_steps` to 1 for a backend without steps is gone with them.
- `Trotter(synthesis_tol=eps)` alone selects the step count from the tolerance and equals `Trotter(steps=None, synthesis_tol=eps)`. Setting both a step count and the tolerance is still refused.
- `duhamel_nodes` and `source_drop` stay on `LCHS` and have no effect without a source.

### Displays, completion and discovery {#displays-in-v105}

- `print`, `repr` and IPython show a Method or an option record in constructor syntax, with the options that differ from their defaults, as in `LCHS(ham_evo=Trotter(steps=4))`. The display leaves out revision ancestry, so copying its configuration can give a different content id. An input such as an initial state, an operator or a pool appears as a summary in angle brackets, such as `<vector, dimension 2>`. Replace it with the actual input before you use the display as a constructor call. Inside such a call a `ProviderConfig` appears as its name or as a dict, and on its own as `ProviderConfig(implementation=...)`. `model_dump()` returns every field in full.
- A Problem prints as its type followed by one line per field, such as `A: dense 2x2` and `initial_state: vector, dimension 2`. `repr` of a Problem, a Plan, a `WorkloadEstimate`, a `Comparison` and a `Registration` equals its `print` output, which shows no content hashes. A Problem, a Plan, a comparison and a registration print in a few lines without input values.
- The printed `WorkloadEstimate` lists unavailable quantities that differ only in their metric and share one reason on one line that names all of them. Its `quantities` are unchanged.
- `dir()` of a record, and the Tab completion that reads it, lists the fields, including those that are `None`, and NWQLib's own functions, such as `revise`, `model_dump` and `model_dump_json`, without the rest of pydantic's model API. On a Method instance it also leaves out the hooks of `Method`, such as `plan` and `analyze`, which the class and `help()` still show.
- `nwqlib.methods(problem)` lists the built-in Methods that declare the type of `problem`. `solve(problem)` without `method=` names those Methods in its error. For a `ConstrainedOptimization` it names `nwqlib.algorithms.qhd.solve_augmented_lagrangian`, as the refusal of `QHD` on that Problem now does.
- `python -m nwqlib options NAME` prints a table of the Method's options with their defaults, the names and records each accepts and the opening of its description. `python -m nwqlib options NAME --json` prints the JSON schema, which `options` printed in v1.0.4.

### Reanalysis settings {#reanalysis-in-v105}

`result.analyze(...)` refuses a setting name that the Method does not accept, and the message states which names it accepts. In v1.0.4 an unknown name was ignored without notice by Lanczos, FixedGCIM, [QFD](algorithms/qfd.md), ADAPT, ExpectationMethod and QHD, so a misspelled name gave the unchanged analysis. The accepted names are:

| Method | Reanalysis settings |
| --- | --- |
| ExpectationMethod | `inference` |
| FixedGCIM, QFD, ADAPT | `overlap_cutoff` |
| Lanczos | `overlap_cutoff`, `cutoff_policy`, `noise_multiplier`, `overlap_fail_prob` |
| QCELS, SPE | `grid_size` |
| LCHS, QLS, QHD, RFE, RWPE | none |

In particular `QHD` results refuse settings such as `result.analyze(total_time=0.9)`, which v1.0.4 accepted while it analyzed the same observations with the planned value.

For [QCELS, SPE, RFE and RWPE](algorithms/qpe.md), a configuration field of the Method, or the `output`, `execution`, `shots` or `seed` argument of `plan`, is refused with a message that it is fixed in the Plan and needs a new Plan. Any other name is refused with the list of accepted names.

A Method you write lists the settings it accepts and refuses the others ([What every Method provides](algorithm_protocol.md#required-hooks)), because NWQLib passes the settings to it unchecked.

### Descriptor versions {#descriptor-versions-in-v105}

The descriptor version of a Method identifies the implementation that a registration resolves to, including the configuration fields its factory accepts. Each built-in Method's version goes up by one for the [renamed](#renamed-options-in-v105) and [regrouped](#lchs-route-options-in-v105) options, so `python -m nwqlib algorithms` lists the new numbers and `--version` selects a Method by them.

| Method | Name | v1.0.4 | This version |
| --- | --- | --- | --- |
| ADAPT | `adapt_gcim` | 5 | 6 |
| Lanczos | `chebyshev_lanczos` | 5 | 6 |
| ExpectationMethod | `finite_pauli_expectation` | 2 | 3 |
| FixedGCIM | `fixed_gcim` | 5 | 6 |
| LCHS | `lchs` | 3 | 4 |
| QCELS | `qcels` | 1 | 2 |
| QFD | `qfd` | 1 | 2 |
| QHD | `qhd` | 2 | 3 |
| QLS | `qls` | 2 | 3 |
| RFE | `rfe` | 2 | 3 |
| RWPE | `rwpe` | 2 | 3 |
| SPE | `spe` | 2 | 3 |

The new version does not make a configuration of v1.0.4 loadable, and it does not mark a change of the scientific method.

### IBM Runtime {#ibm-runtime-in-v105}

This version requires qiskit-ibm-runtime 0.52.0 or later in the `ibm` extra. With qiskit-ibm-runtime 0.52.0, every IBM submission of v1.0.4 raises `TypeError: Expected SamplerOptions or dict, ...`, or the same message with `EstimatorOptions`, before the job is sent ([Dependency issues](dependency_issues.md#nwqlib-104-with-runtime-052)). If you stay with v1.0.4, install `qiskit-ibm-runtime<0.52` and start a new Run in place of each Run that raised this error, because such a Run does not submit the job again.

- IBM jobs go through the client-side `SamplerV2` and `EstimatorV2`, which build each job on your computer and send it to IBM's `executor` program. The Estimator's values and `stds` are computed on your computer by qiskit-mitigation when the Run reads the job. [Client-side primitives](dependency_issues.md#client-side-primitives) lists the steps of these primitives that change reported values, such as the removal of observable terms whose coefficients are at most 1e-8 in absolute value. NWQLib's error budget excludes this processing and hardware error.
- Preparation refuses `environment.private=true`, because IBM returns the result of a private job only once.
- Preparation refuses twirled counts unless `options_json` sets `twirling.num_randomizations` and `twirling.shots_per_randomization` to integers whose product is the requested shots, so that the Sampler returns that number of shots ([IBM Runtime](ibm.md#ibm-runtime-prepared-execution)).
- A request that the SDK refuses while it builds the job leaves the submission uncertain. The experiment then needs a new Run. The SDK's message describes the refusal.
- The native two-qubit depth of IBM counts circuits with dynamical decoupling and twirling off is qualified with every supported qiskit-ibm-runtime version. It describes the compiled circuit that NWQLib submits. v1.0.4 qualified it only with qiskit-ibm-runtime 0.49.0, so with another version a depth limit refused every IBM circuit ([Native two-qubit depth](ibm.md#native-two-qubit-depth)).
- `EstimateValue.standard_error` holds the reported `stds` when the request turns zero-noise extrapolation off, with `resilience.zne_mitigation` set to `false` or at resilience level 0 without that option. Otherwise it is `None`, with the reason in `uncertainty_unavailable`. To have it at resilience level 1, set `resilience.zne_mitigation` to `false`. The `uncertainty_source` of an estimate records the versions of qiskit-ibm-runtime and qiskit-mitigation. Its description states that the value is the provider-reported `stds`, whose statistical interpretation NWQLib does not verify.
- Every built-in Method ran one small problem with a known answer on IBM devices with release-candidate builds of this version. [Runs on IBM hardware](ibm.md#runs-on-ibm-hardware) gives the results and their limits. The warning that an IBM Run gives once now names these runs instead of stating that only offline checks exist.

### Other changes {#other-changes-in-v105}

- With `estimator=SampledPairs(...)`, an LCHS output at zero elapsed time or of zero inputs draws no pair rows. When this path collects counts and no `accuracy` request is given, its sampling radius uses `SampledPairs.fail_prob` as the total failure probability, whereas v1.0.4 used 0.05. With an `accuracy` request, both versions use `1 - confidence`. Outputs known from the input collect no counts and have zero sampling error.
- `LCHS` instances, including `LCHS()`, `ProviderConfig` records and the `ResolvedProviderConfig` records in the result of `resolve_lchs_coefficient_plan` can be pickled and copied with `copy.deepcopy`, and each copy equals its original. v1.0.4 refused all three. This covers these records, not the coefficient plan that holds them or every Problem, Plan or Run.
- The documentation of several LCHS fields now states more exactly what the code computes. The code did not change.
    - `PTSC.mu_cap` gives the sufficient row count with W a bound on the physical importance weight of a single branch, and the factor of the observable for the quadratic form.
    - `Richardson` states that the evolution remainder is 0 when at most one distinct nonidentity Pauli label of H and L together occurs or when `T_e(lambda_H + K lambda_L)` is 0.
    - The `"mpf"` choice of `SampledPairs.product_formula` states that the evolution remainder is 0 with at most one distinct nonidentity Pauli label of H and L together.
    - `SampledPairs.step_buckets` states that with more than one bucket each bucket receives its selected step count and a row uses the larger of its two branches' counts.
    - `Coherent.fail_prob` is an upper bound under independent, stationary shots, split over the measurement settings that collect counts.
    - `LCHS.sampling_shots` writes its counts as `max(1, ceil(...))` and requires that each measurement setting return at least the selected number of independent shots.
- `MPSCircuit` options of `init_prep` and `lcu_prep` act only in quantum execution. Classical execution evaluates the finite sum of branches and gives the same result for every such option. Classical execution refuses `lcu_prep="analytic"`, except that with `ham_evo="auto"` zero elapsed time or zero inputs take the exact no-evolution path, which does not use `lcu_prep`. This was already the behavior. The [LCHS guide](algorithms/lchs_evolution.md#route-options) now states it.
- The LCHS guide and its API page describe the route records. The stored outputs of every example notebook come from this version.

### Formats {#formats-in-v105}

The shared Run and Result archives, the constrained QHD and box-refinement archives, and their run directories have these formats:

| Saved data | v1.0.4 | This version |
| --- | --- | --- |
| Shared Run archive | `nwqlib.run/24` | `nwqlib.run/26` |
| Shared Result archive | `nwqlib.result/17` | `nwqlib.result/19` |
| Constrained QHD archive | `qhd.constrained/4` | `qhd.constrained/5` |
| Box-refinement archive | `qhd.refinement/4` | `qhd.refinement/5` |
| Constrained QHD run directory | `qhd.constrained_run/5` | `qhd.constrained_run/6` |
| Box-refinement run directory | `qhd.refinement_run/6` | `qhd.refinement_run/7` |

This version cannot load the archives or resume the run directories of the v1.0.4 column, and the refusal names the format and how to proceed. Keep v1.0.4 available to read them or finish their pending runs, or plan and run the problem again with this version.

The method archive of QLS changes from `qls/9` to `qls/10`, and that of ADAPT from `adapt/9` to `adapt/10`. QSCI adds `qsci/2`, and the other method archives keep their formats. Every Plan content hash changes, because the record of every selected block gains the field `calls`.

The schema versions of these records change, because their fields were renamed or regrouped:

| Record | v1.0.4 | This version |
| --- | --- | --- |
| `LCHS` | 6 | 7 |
| `QHD` | 3 | 4 |
| `QCELS` | 1 | 2 |
| `SPE` | 2 | 3 |
| `RFE` | 1 | 2 |
| `RWPE` | 2 | 3 |
| `QLS` | 1 | 2 |
| `Lanczos` | 3 | 4 |
| `ADAPT` | 1 | 2 |
| `FixedGCIM` | 3 | 4 |
| `QFD` | 1 | 2 |
| `ExpectationMethod` | 2 | 3 |
| `AdaptSymmetry` | 1 | 2 |
| `AdaptReconstruction` | 6 | 8 |

`AdaptReconstruction` changes also because of the [commutator table](#adapt-commutators-in-v105). Compare values across versions, not content ids.

Package and citation source versions are `1.0.5`, and `CITATION.cff` gives the date 2026-12-01.

## v1.0.4 (2026-11-05)

This version makes these changes relative to v1.0.3.post2:

- LCHS gains compact inputs evolved by quantum signal processing (QSP), sampled branch pairs, accuracy requests and an optional automatic choice of its kernel and grid. Its `qsp_block_encoding` backend builds different circuits.
- QLS builds its inverse and kernel-reflection polynomials in closed form and computes their phases by canonical synthesis to a separate target, so its degrees, phases and success probabilities change.
- A Run compares an estimate of the memory of its circuits with the Method's `max_bytes` before building them.
- The default limits on QPE powers and steps are gone.
- IBM Runtime compiles one template circuit for the circuits of a Plan that differ only in rotation angles, and it can run IBM's fractional gates.
- QPE, LCHS and the Trotter helpers choose the expression of their commutator bound from a count of nested tests instead of from their work and memory limits.
- ADAPT's default energy thresholds follow the energy unit of the Hamiltonian.
- `compare` keeps a row for a Method stopped at a memory or work limit.
- QHD regroups products of exponentials before evaluating them.
- The block encoding of a Hermitian band operator and the shared Run and Result archive formats change.

This version cannot load Run or Result archives written by v1.0.3.post2.

### LCHS

The [LCHS guide](algorithms/lchs_guide.md) describes each of these changes.

- `LinearDynamics(A=...)` accepts compact forms of $A$ that are never expanded into a matrix of the system dimension ([Inputs](algorithms/lchs_guide.md#inputs)):
    - a Pauli sum, including a Qiskit `SparsePauliOp` passed directly
    - its Hermitian parts $L$ and $H$, given separately with the new `ingest_cartesian`
    - a Hermitian periodic band operator from the new `ingest_band`
    - a block-encoding circuit that you supply with the new `ingest_block_encoding`

    The default `hamiltonian_evolution_backend` is now `"auto"`, which keeps `dense_exact` for a dense $A$ and chooses `qsp_block_encoding` for a compact one. A periodic stencil still needs an explicit `"trotter"`. With the default coherent estimator, LCHS evolves a supplied encoding of a general $A$ and refuses one that is asserted Hermitian, as $A$ or as a part of $A$, whenever the state evolves.

- `qsp_block_encoding` chooses among these evolution routes:
    - shared real QSVT, with or without oblivious amplitude amplification
    - the two-sided and one-sided Jacobi–Anger polynomials of a qubitized walk
    - the imaginary-time filter, when $H$ is a multiple of the identity
    - the product of that filter with a real-time route, when $L$ and $H$ are commuting periodic band operators

    These routes replace the evolution of v1.0.3.post2, which controlled each whole cosine and sine pass. The circuits, CX counts and recovery factor of an existing `qsp_block_encoding` configuration therefore change. With the recovery factor, the success probability and the sampling radius at a fixed number of shots change too.

    `dense_control_route` no longer chooses how this backend controls a dense-dilation child. These evolutions control such a child gate-wise on every route. `dense_control_route` still chooses the controlled synthesis of each `dense_exact` branch.

    The new `qsp_route` names a route or leaves the choice to planning ([Evolution backends](algorithms/lchs_evolution.md#native-methods-and-physical-coordinates)). Planning compares the CX counts of the routes whose count is known before any phase is synthesized. When no eligible route has a known count, planning uses a fixed order of query calls, total phase-polynomial degree and recovery. Only the chosen route's phases are synthesized.

    `max_qsp_degree` and `max_qsp_evaluations` are removed. Each phase synthesis doubles its transform length until its residual meets the allowance. It stops with an error after a miss at a length that an ideal-arithmetic bound calls sufficient, or when the arrays of the next length would exceed `max_bytes`.

    `lcu_state_preparation="analytic"` prepares the Low–Somma kernel factor from its closed form.

    The derivations are on the [LCHS derivations](algorithms/lchs_derivations.md) page.

- On the shared raw and oblivious-amplitude-amplification routes, the phase tolerance per parity follows from the allowance that remains after the truncation tail, through the `residual_tolerance` of `build_qsp_evolution_encoding`. The comparison of the residual is nominal, because the residual has no arithmetic enclosure. On these routes, a printed Result gives the target per parity and the saved residuals, which are coefficient one-norms.
- Each LCHS k-node removes a Pauli coefficient whose modulus is at most `1e-12` times the node's largest operand, instead of at most the absolute `1e-12`. The largest operand is $\max(\lvert h\rvert, \lvert k\,l\rvert)$ over all labels, with the identity included. Changing the unit of $A$ and $T$ together therefore prunes the same terms. A term beside a large identity can be removed, where an absolute cutoff kept it.

    A fixed-step run reports the removed mass as `trotter_pruning` on `plan.facts` and in the printed Result, in the [error frame](glossary.md#error-frame) of the physical solution (the solution in the problem's own scale and units), and on `result.facts` of a classical Result. `trotter_pruning` is one component and enters no total, and the total error of a fixed-step run stays unknown. A budgeted construction counts the removed mass against its allowance and refuses when the removed mass exhausts the allowance.

    The content ids of fixed-step LCHS Plans change wherever the new cutoff prunes differently ([Pauli pruning](algorithms/lchs_limits.md#pauli-pruning)).

- A periodic LCHS circuit and a sampled row are compared with `max_bytes` at preparation, by estimates with their own coefficients ([Engineering constants](ENGINEERING_CONSTANTS.md#prepared-circuit-memory-estimate)). Planning a periodic construction refuses on its work and not on its bytes, so a Plan used only for its estimate stays available. A template of sampled rows is built only after this comparison and one at a time.
- `LCHS(lchs_kernel="auto", k_quadrature="auto")` compares a fixed list of at most 12 kernel–quadrature pairs on the coherent QSP route and keeps the least costly for the requested output ([Automatic choice of the kernel and grid](algorithms/lchs_accuracy.md#automatic-kernel-and-grid)). The default pair is unchanged. The new `apel_berntson` kernel with its `tanh_sinh` rule is one of the pairs.
- For an LCHS `NormSquared` or `QuadraticForm` output, `plan`, `solve` and `compare` accept an accuracy request and choose the shots whose sampling radius meets it ([Accuracy requests](algorithms/lchs_accuracy.md#accuracy-requests)). The request is written `accuracy=Accuracy(absolute_tolerance=..., component="sampling")`. For coherent readout, `moment_failure_probability` sets the probability bound for a sampling error larger than the reported radius. An accuracy request supplies this probability as `1 - confidence`.
- `observable_estimator="sampled_pairs"` estimates a norm or an observable of $u(T)$ from random pairs of branches. It uses product-formula evolutions and their Richardson, compensated or multi-product recipes, or QSP polynomials from a finite phase bank (`pair_qsp_bank`). It reports covering radii in `result.pair_estimate` ([Sampled branch pairs](algorithms/lchs_evolution.md#sampled-branch-pairs)). `sampled_pair_progress` reads the rows of an unfinished Run.
- `quantum_resources.sample_resources`, which built representative circuits to count their operations, is removed. `nwqlib.backends.SampledBlock`, whose only use was that sampling, is removed too. The new `resource_breakdown(plan)` lists the selected blocks of each measurement batch, with their calls per shot and their cost rules per call in a named gate basis, without building a circuit. `estimate(plan, context=ResourceContext(basis="cx"))` gives the totals ([Resource inspection](algorithms/lchs_guide.md#resource-inspection)).
- The concrete error components of an LCHS `Plan` and `Result`, such as `kernel_approximation`, `k_quadrature` and `duhamel_quadrature`, state that their bounds are for the ideal rule with exact nodes, weights and coefficients. The binary64 construction of the coefficient table (quadrature and Duhamel nodes and weights, kernel values) belongs to `native_floating_point`. This component stays unknown and gives that construction and the floating-point execution as its reason, instead of `selected error component is unavailable`. These strings enter the content hashes, so the content ids of LCHS Plans, their constructions and error models, and Results change. The computed solutions are unchanged.
- The new LCHS coherent routes and automatic kernel–quadrature comparison require enough memory and work to evaluate every eligible alternative. If a calculation exceeds `max_bytes` (the physical memory when it is `None`) or an explicit work limit, planning reports the amount needed. With the same Method, inputs and seed, computers with enough memory return the same Plan, including routes ruled out on mathematical or structural grounds. If computing the structural bounds of a compact $A$ exceeds `max_bytes`, `compare` reports the memory requirement. See [Evolution backends](algorithms/lchs_evolution.md#native-methods-and-physical-coordinates) and [Automatic choice of the kernel and grid](algorithms/lchs_accuracy.md#automatic-kernel-and-grid).
- A coherent `NormSquared` Result with finite `shots` now fills `submitted_shots`, `returned_shots` and `selected_shots`, which were `None` for this output in v1.0.3.post2. These counts change neither its value nor its sampling radius ([Outputs](algorithms/lchs_guide.md#outputs)).
- A quantum `dense_exact` plan on the composite Gauss grid is refused before the grid's nodes and weights are computed when the node count alone, rounded up to a power of two, exceeds `max_dense_select_slots`. This earlier check does not change which requests planning refuses, and the exact check of the final layout stays ([Quadrature selection](algorithms/lchs_limits.md#quadrature-selection)).

    Because the check now comes earlier, a request that also has a fault found later in planning reports the slot limit first. `compare` then gives a limited row for such a request, even when the later fault alone would give an inapplicable row.

    The refusal names the limit to set. It advises a shorter time or a looser `approximation_tolerance` only for a k grid chosen from those two, since an explicit grid such as `signed_binary_uniform` sets its own size.

- A `low_somma_f2` Plan now reports the value that its product-formula synthesis and preparation stages get from the chosen construction, in place of the reason `unbudgeted_stage:...`. A classical Result reports the synthesis bound from its executed applications. A direct preparation reports zero, and `trotter_error_budgeted` and the periodic Strang construction report their `trotter_synthesis` bounds. A stage without a bound, such as fixed-step `trotter` synthesis or MPS coefficient preparation, stays unknown with the reason `missing_stage:...`, as with the other kernel–quadrature pairs.

    On the constructions where v1.0.3.post2 left `algorithmic_approximation` unknown, including `qsp_block_encoding`, it now reports the converted sum when every stage has a value and the requested output's conversion conditions are satisfied. Coherent scalar outputs estimated from finite-shot counts still leave `algorithmic_approximation` unknown, because their conversion needs the norm from an exact readout. `native_floating_point` stays a separate unknown term, so the sum does not bound the total physical-output error.

    The grid, coefficients and route that planning selects do not depend on these reported values. `certificate_status="incomplete"` and `unbudgeted_error_stages` stay on the `compatibility` field of the coefficient table ([Selection and accuracy](algorithms/lchs_accuracy.md#selection-and-accuracy)).

- `ingest_cartesian(L, H, dissipative_lower_bound=...)` states a lower bound of a Pauli or band `L` that its coefficients do not show. Planning uses the larger of this stated bound and the structural bound.

    For example, with a ring Laplacian written as a Pauli sum on 5 qubits at $T = 5$, an accuracy request of radius .01 falls from 6.05e10 to 6.67e4 shots in the planned values.

    NWQLib does not verify the stated value. Planning refuses a value above the mean eigenvalue of `L`, or equal to it when `L` is not a multiple of the identity, because the smallest eigenvalue cannot reach it. A false value below the mean plans as if it were true.

    When a value improves on the structural bound, `psd_premise` reads `"user_assertion"`. The shift, the kernel grid and the error bounds that use them are then conditional on the stated value ([Stating a lower bound of $L$](algorithms/lchs_guide.md#declared-lower-bound)).

- With fixed `shots`, `print(plan)` and `print(result)` report when a compared coherent route has a smaller recovery factor, and `plan.reconstruction.fixed_shot_precision` holds the values. Under `lchs_kernel="auto"`, the report names the kernel and quadrature pair of each route. A Method that names `hamiltonian_evolution_backend="qsp_block_encoding"` with that route and pair reaches the reported recovery. A particular commuting product is reported but cannot be named, because `qsp_route` has no parameter for its $H$ factor. The report changes no route choice.
- With finite `shots` or an `accuracy` request, planning raises `ApplicabilityError` for a circuit that measures more than 64 qubits, because the analysis of the counts reads each outcome as one 64-bit integer. `compare` therefore gives an inapplicable row. This covers the coherent estimator with `QuadraticForm`, `NormalizedExpectation` or `Samples`, and sampled branch pairs with any output. The analysis of a coherent `NormSquared` reads outcomes of any width.

### QSP and block encodings

- `solve_wx_qsp_phases` and `solve_laurent_qsp_phases` compute phases by a canonical inverse nonlinear Fourier transform, for a real Chebyshev target and a complex Laurent polynomial ([Canonical phase synthesis](algorithms/qsp_phase_derivation.md)). `plan_jacobi_anger_laurent`, `plan_jacobi_anger_gqet`, `prepare_qubitized_target` and `build_qubitized_evolution` build the qubitized evolutions. `imaginary_time_expansion` and `prepare_imaginary_time_filter` build the imaginary-time filter.

    `imaginary_time_expansion` divides the stored filter coefficients by `scale`. `scale` is one for `beta = 0`, where the filter is the identity. For positive `beta`, `scale` is one binary64 step above the rounded value of `max(1, s)/(1 - margin)`. Here `s` bounds the sum of the stored coefficients from above, within about two units in the last place. Every partial sum of the series is below one in exact arithmetic, so `s` exceeds one only through the rounding errors of the stored coefficients and the two upward steps of `s`.

    LCHS refuses the imaginary-time route at a margin, before any phase synthesis, when `scale` exceeds one binary64 step above the rounded value of `1/(1 - margin)`, the value that its synthesis allowance assumes.

- `solve_symmetric_qsp_phases` and `SymmetricQSPPhases` are removed. `solve_wx_qsp_phases` computes the phases of the same real definite-parity targets, whose norming bound must be strictly below one.

    Each synthesis doubles its transform length until the coefficient residual of the rebuilt polynomial meets `residual_tolerance`. It stops with an error after a miss at a length that an ideal-arithmetic bound calls sufficient, at an explicit `max_fft`, or when the arrays of the next length would exceed `max_bytes`. The error for a missed target gives the target, the attempted FFT lengths and residuals, the lengths at which no doubling reduced the residual by more than half, and the controls. `PhaseSynthesisEvidence` records the attempted lengths and residuals. `chebyshev_polynomial_sup_bound` takes no `max_degree`.

- `prepare_qsp_evolution` computes both parity phases with `solve_wx_qsp_phases` under a common cap `target_cap` (default 0.999) instead of the two retry margins, and it takes `max_fft` instead of `max_degree`, `max_evaluations` and `limit_name`. `QSPPreparedEvolution` no longer has `attempted_margins` and `margin`. The `max_bytes` default of `prepare_qsp_evolution` changes from 10 GB to `None`, the physical memory, as do those of `jacobi_anger_expansion` and `chebyshev_polynomial_sup_bound`. `jacobi_anger_expansion` takes no `max_degree` and chooses its analysis terminal from the Kapteyn and Watson Bessel bounds before the degree ([Proposition 24](mathematics.md#r24)), so its degree and tail bound can differ from v1.0.3.post2.
- The block encoding of a Hermitian band operator is now a Hermitian involution. It pairs each band $b$ with $-b$ and exchanges their labels ([Sünderhauf et al. (2024)](https://arxiv.org/abs/2302.10949v2), Sec. 2.4). The exchange costs at most $a-1$ multi-controlled X gates for $a$ address qubits. For QLS on the periodic three-band stencil, the exchange is one CX with an open control per encoding query, so the QLS CX estimate grows by the polynomial degree. The band label exchange does not change the QLS polynomial or its phases.
- A dense or Pauli input that is proved Hermitian and detected as a circulant within the roundoff window is encoded through the Hermitian projection `(C + C^dagger)/2` of its circulant, and `error_bound` adds the bound of that projection. A band specification that you supply already paired is returned unchanged. A circulant that is not Hermitian stays unpaired and is refused on the constructions that need the pairing.
- `access_summary`, `build_access_query` and the joint-generator, node-register and diagonal-table encodings are new public functions of `nwqlib.subroutines.block_encoding` ([Block encoding API](api/subroutines/block_encoding.md)).
- An explicit `implementation="banded"`, including `QLS(block_encoding_implementation="banded")`, compares the entries of a dense matrix within `1e-12 max|A|` instead of `1e-12 max(1, max|A|)`, so in exact arithmetic a nonzero finite factor on $A$ does not change which bands it finds. The periodic second difference at scale 1e-12 lost its off-diagonal bands, with `alpha` at half its value and a large `error_bound`. At scale 1e-13 it was refused as a zero matrix.

    Results for $\max\lvert A\rvert \ge 1$ do not change. A matrix with $\max\lvert A\rvert < 1$ whose wrapped diagonals vary by more than the smaller window now raises `ApplicabilityError` where it was accepted with its `error_bound`. For such a matrix use `"auto"`, `"pauli_lcu"` or `"dense_dilation"`, at a higher circuit cost.

### QLS

The [QLS guide](algorithms/qls_guide.md#inverse-polynomial-accuracy) describes the polynomials and the numerical check of the stored inverse table.

- The inverse polynomial of `qsvt_inverse` is the relative minimax polynomial of the smallest odd degree whose residual meets `epsilon_inv`, computed in closed form. The kernel reflection of the shortcut solvers is computed from Dalzell's closed form by a cosine transform. The degree, rescale and success probability of an existing configuration can change in either direction.
- QLS uses the inverse table only when the binary64 check value of its stored coefficients is at most `epsilon_inv`, and otherwise builds one more table at a larger degree. A tolerance that this check cannot resolve, near the rounding error of the stored coefficients, raises `ValueError` that states the check value and its terms, also when the stored table meets the tolerance.
- `InversePolynomial` records `ideal_degree`, `minimax_error` and `residual_check_value` instead of `candidate_degrees`, `certificate`, `certificate_basis`, `certificate_grid_points` and `lsq_node_count`. `ReflectionPolynomial` no longer has `fit_points`. `QLSReconstruction.phase_fft_lengths` replaces `phase_evaluations`, and `phase_error` is the coefficient residual of the phase synthesis.
- `QLS` no longer has `max_degree` or `max_qsp_evaluations`. In `nwqlib.subroutines.qsp`, `InverseChebyshevPolynomial` replaces `InverseChebyshevFit`, and `inverse_degree_law_bound` is removed. `QLS_FIT_CERTIFICATE_GRID_PER_DEGREE`, `QLS_FIT_LSQ_NODE_MULTIPLIER` and `QLS_INVERSE_DEGREE_LAW_FACTOR` are no longer exported.
- `epsilon_inv` stays the target of the polynomial, so the degree does not depend on the phases. The new `QLS.phase_residual_tolerance` sets the coefficient residual of the QSP phases separately. With its default `None`, `"qsvt_inverse"` takes this value:

    ```text
    max(1e-12, 0.1 * epsilon_inv / (polynomial_kappa * s))
    ```

    Here `s` is the rescale. With the default `None`, a shortcut solver takes `1e-12`. Default phases, their transform lengths and small results therefore change.

    `QLSReconstruction.phase_tolerance` records the target, and `print(result)` gives the actual residual. The phase statement is nominal, because the residual has no arithmetic enclosure. Neither target is a bound on the total error. A shortcut solver reports its phase term beside the direction and has no total-direction assessment.

- Without `relative_tolerance`, the `"inverse_relative_error"` check of `QLSVerification` reports the raw relative error divided by the denominator below and compares that ratio with 1:

    ```text
    e + polynomial_kappa * s * delta / ||y_ref||
    ```

    Here `e` is the saved `residual_check_value` and `delta` the phase residual.

    The denominator uses `e` in place of the nominal `epsilon_inv` used by v1.0.3.post2, so a Result can fail this component check while its raw error is below `epsilon_inv`, which is neither a new accuracy guarantee nor necessarily a failure of the solver ([Error components](algorithms/qls_guide.md#error-budget)). A check's status concerns that component and is separate from the assessment of the total, which stays `INCONCLUSIVE`. The automatic window of `"inverse_success"` is a heuristic.

- A QLS circuit is compared with `max_bytes` before it is built, by operation class. The workspace of the shortcut actions is counted, including LAPACK's internal workspace. A large Plan stays available for its estimate, and a `max_bytes` that planning needs can refuse at preparation instead.
- Classical QLS with supplied `alpha` and `kappa` compares them with the endpoints of the factorization it computes, within the relative window `1e-12` and with no added decomposition. It refuses at `solve` where quantum planning refuses at `plan`, so `compare` still gives classical QLS a row with a Plan. A false `kappa` or a singular `A` used to give a Result with classical execution. The comparison checks consistency and is not a certified enclosure.

    A shortcut with a numeric `t` holds no factorization, so only a requested `spectral_domain` comparison checks its assumptions. With `grid` or `noisy_binary_search`, a reference solve that meets a zero pivot raises `ApplicabilityError`, where it raised `LinAlgError`.

- A QLS refusal at a memory or work limit, and a failed phase synthesis, state `polynomial_kappa` and the singular endpoints that planning computed, with a qualified remark at a small $\sigma_{\min}/\sigma_{\max}$.
- `QLSVerification` gives an unknown [fact](glossary.md#fact) with the reason when its reference solve fails, instead of raising `numpy.linalg.LinAlgError`.

### Trotter and QPE commutator bounds

- QPE and `bound_variant="auto"` choose the second-order Pauli-triangle expression from its count of nested word tests, which is available after the pair scan. They take the full expression at or below 1,300,000,000 tests and the degree-capped relaxation above ([Trotter API](api/subroutines/trotterization.md#the-error-bound)).

    LCHS contracts the magnitudes of its K k-nodes with the same nested masks. It compares the larger of the word tests and the K·N(A) weight products of its K k-nodes with the same threshold, so a table with many nodes can take the relaxation where one node would take the full expression ([Product-formula planning](algorithms/lchs_limits.md#product-formula-planning)).

    In v1.0.3.post2, QPE and LCHS used the relaxation whenever the full expression did not fit their work and byte limits. A limit now refuses the chosen expression and states the work or bytes it needs. QPE and LCHS have no option to request the relaxation, so a refused plan needs a larger `max_work`, `max_select_work` or `max_bytes`, or fewer kept terms.

    Step counts change in both directions:

    - A table that took the relaxation under its limits now takes the full expression when the count allows.
    - A table above the count takes the relaxation even when the full expression would fit.

    For example, a 400-term, 12-qubit QCELS Hamiltonian that took the relaxation and 870 common steps under `max_bytes=50_000_000` now takes the full expression and 630 steps, both under that limit and under the default.

- `trotter_bound_coefficient`, `evaluate_trotter_bound` and `select_trotter_step_count` default to `bound_variant="auto"` instead of `"exact_census"`, to `max_work=None` instead of 1,000,000,000, and to `max_bytes=None`, the physical memory, instead of 10 GB. A refusal of the full expression also states what `bound_variant="relaxed_prefix"` would need.
- The full expression forms its nested commutation masks in tiles from the stored pairs instead of storing a table of triples, so its memory grows with the number of anticommuting pairs. The byte estimate counts the largest tile that the stored pairs can form, and nothing for a table without anticommuting pairs. The reductions of both expressions are grouped by row of pairs, so `W_up` can differ from v1.0.3.post2 in its last bits.
- `QPEReconstruction.nested_word_tests` replaces `census_block` and records the count that chose `bound_variant`.

### QPE, QHD and GCiM results

- The QPE Methods default `max_power` to `None`, no limit, instead of 100,000, and `max_trotter_steps` to `None`, no limit, instead of 1,000,000. A limit you set still refuses, and the refusal names it, its value and the count needed. These defaults change Method and Plan content hashes. Before it builds circuits, a Run compares their memory estimate with `max_bytes`, so a schedule that plans can refuse at `prepare`.

    Plans with very long powers now plan. For example, at q=26, `max_time=1024` and budget 0.001, planning found a maximum of 13,683,338 steps in 0.017 s (Python 3.12.14, macOS), with no circuit prepared.

- The retired `max_power` default used to limit the number of distinct QPE powers indirectly. The records of a Plan are not counted against `max_bytes`, and nothing refuses for them, so a very large query count can exhaust memory during planning. No exhaustion has been measured, and the size at which it would happen is only a forecast.

    On sampled quantum RFE and QCELS with small Pauli inputs and the product-formula construction, the traced heap peak of the whole plan was about 30 to 31 KB per logical query. This value does not describe other constructions or bound process memory ([Engineering constants](ENGINEERING_CONSTANTS.md#qpe-selected-numerical-controls), [open work](ROADMAP.md#qpe-plan-record-scale-on-the-query-count-axis)).

    A larger `max_bytes` used for a plan-only schedule also applies to `prepare` on that Plan and does not make execution affordable.

- A QPE signal from a unitary target uses `exp(1j*p*angle)` with the phase angle of its eigenvalue, instead of raising the eigenvalue to the power $p$, so a large power keeps unit modulus. A mixed-state input at large powers keeps the limitation that the [QPE guide](algorithms/qpe_guide.md) describes.
- `QPEVerification.group_atol` defaults to `None`, which groups eigenvalues within `1e-8*(E_max - E_min)` for a Hamiltonian and `1e-8` radians for a unitary, instead of an absolute `1e-8`. Clusters therefore follow the scale of $H$ and do not depend on an energy offset, so the groups of a spectrum whose span is far from one change. A value you set keeps its meaning. The facts `group_tolerance` and `estimated_resolved` report the tolerance used and whether it exceeds a heuristic rounding scale. The new default changes the content hash of `QPEVerification`, whose source version goes from 3 to 4.
- On sampled QCELS, SPE and RFE settings and RWPE, when the exact check of a step count misses its budget by rounding, planning tries up to two larger counts before it refuses. Planning of the exact trajectory now does the same on the trajectory's common grid, which keeps every power position on one step. It checks the next count and then one count from a conservative upper bound on the rounding terms. It uses a count only when every complete subtotal fits its budget.

    Exact QPE trajectories that were refused at budgets such as `1e-10` and `1e-11`, or at long evolution times, can now plan. A `Plan` whose first count passes is unchanged.

    A refusal by this rule states that it confirmed no count, not that the target error is unattainable. A larger budget is not guaranteed to pass. A refusal by an explicit limit states the count needed.

- The estimate of an RWPE Plan now covers every step. `settings`, `shots` and CX are the totals over `max_steps`, equal to what the Run submits, where the estimate before counted the first step alone. T, logical depth and arbitrary-rotation counts are unavailable, because feedback angles are not known before running. `estimate_physical` refuses this estimate and names `compile_logical`. The content hashes of RWPE Plans change.
- QHD keeps each exponential of an objective whole when it expands the objective, so `exp(-c*(x-a)**2)`, with exact or `Float` parameters, does not split into factors that overflow separately or pull out a constant below the binary64 range. A resolved off-center Gaussian well now plans where it was refused. This corrects the range of those intermediate values and does not establish numerical stability for every symbolic expression.

    An exponent is evaluated as written, so on a box far from the origin write `-x**2 + 2000*x - 1000000` as `-(x - 1000)**2`.

    QHD's preparation workspace is an estimate of the whole circuit, compared with `max_bytes` before any block is derived, also after loading a Plan. The tables of a Plan are checked at their known size before the first one forms.

- A QHD record's rotation count, taken before angles are classified, is an upper bound in both encodings. Classified counts appear in `circuit_resources` and `run_resources`.
- QHD regroups a product of exponential factors, including powers of positive finite numerical bases, before numerical exponentiation. It does so for a product with at least two such factors, and for a single factor when a constant factor, a constant subproduct or the base leaves the normal binary64 range.

    Objectives such as the following two, whose tables could be silently zero or wrong with `grid_minimum` agreeing, now tabulate at the values of the objective:

    ```text
    exp(-50*x**2 + 300.0*x - 450.0)*exp(-50*y**2 - 300.0*y - 450.0)
    exp(-800*x)*exp(400*y)*exp(400*z)
    ```

    A positive non-integer rational base also stays whole in the expansion, which corrects such a base very near 1 beside another exponential factor.

    Ordinary products such as `2*exp(x)*exp(y)` change rounding. Near a tie or a stopping boundary, a selected point or a refinement history can change. Some regrouped products lose a little accuracy. Cancellation, large sums of exponents and operations around a product can still give inaccurate results.

    A product outside this rule, such as `exp(-800*x)*sinh(400*y)*sinh(400*z)`, can still tabulate as zero with no error. `.rewrite(sp.exp)` gives its correct table where planning distributes the product ([QHD guide](algorithms/qhd_model.md#scientific-model-and-ordering)).

- A QHD objective can use `besselj`, `bessely`, `besseli`, `besselk`, `airyai`, `airyaiprime`, `airybi`, `airybiprime`, `LambertW`, `Si`, `Ci`, `Ei`, `erfi`, `erfinv`, `erfcinv`, `digamma`, `trigamma` and `polygamma`, evaluated by SciPy. `loggamma` is also evaluated by SciPy and refuses a nonpositive argument, where it returned the real `log|gamma(x)|`. Write `log(Abs(gamma(x)))` for `log|gamma(x)|`. The QHD guide states the order, branch and arguments of each function.
- `theory_flavor="ir_product"` runs on one binary variable with K = 2, where it raised `TypeError`.
- ADAPT no longer has `max_basis_size` or `max_pool_size`, and passing either raises a validation error. Bounded growth takes this limit from the new `BoundedRitzGrowth.max_basis_size`, default 64, so a bounded run that set it on `ADAPT` moves it there. The default growth is limited by `2*min(pool size, max_iterations)`. The scan of a query's labels is linear in their number instead of quadratic, with the same decisions. A scan of 10,000 labels took 2.155 s before and 3.3e-4 s now (Python 3.12.14, macOS). `FixedGCIM` and `QFD` keep `max_basis_size=64`, which limits their settings and kept circuits and is not a limit of the algorithm.
- ADAPT's energy thresholds follow the energy unit of the Hamiltonian ([Energy thresholds and units](algorithms/gcim_adapt.md#energy-thresholds-and-units)). `pauli_coefficient_cutoff`, `gradient_norm_floor` and `energy_change_tolerance` default to `None`, which planning replaces as follows:
    - `pauli_coefficient_cutoff` by $10^{-14}\Omega$, where the default was the absolute value 1e-14
    - `gradient_norm_floor` by $10^{-8}\Omega$, where the default was the absolute value 1e-8
    - `energy_change_tolerance` by $10^{-6}\Omega$, where the default was the absolute value 1e-6

    Here $\Omega=\lVert H-\operatorname{tr}(H)I/d\rVert_F/\sqrt d$ on the original dimension. With these absolute defaults, a molecular Hamiltonian in joules lost every term and returned energy 0 as if it had converged.

    A number you pass keeps its absolute meaning, and `plan.reconstruction` records the values in use. H2, H4 at 1.5 Å and LiH(2,5) in Hartree keep their selected generators and energies, and other inputs can stop at a different round.

    To keep the absolute 1e-6 Ha of [Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3) for an operator in Hartree, pass `energy_change_tolerance=1e-6`. $\Omega$ is a scale for these defaults, not an error bound.

- `stop_criterion="residual_norm"` requires `residual_norm_tolerance`, whose default was 1.6e-3, chemical accuracy in Hartree. Pass the value you intend, in your energy unit. `AdaptVerificationOptions.residual_tolerance` also has no default number. Without it, the residual check still reports the residual and its interval, and `residual_threshold_met`, `pool_limited` and `stalled` are unavailable. Pass it if you read those flags.
- ADAPT's identity coefficient stays whole under any `pauli_coefficient_cutoff`. With an explicit cutoff above it, energies now include that coefficient and `hamiltonian_dropped_l1` no longer counts it. `print(result)` shows a nonzero `hamiltonian_dropped_l1`, which bounds the removed operator's norm, not the error of the adaptive energy.
- A multiple of the identity ends ADAPT after the reference with the new `stop_reason` `constant_hamiltonian`, under default and bounded growth. Bounded growth no longer measures overlaps for such an operator.
- The mean diagonal that pads a dense or sparse Hamiltonian to a power-of-two dimension, and that classical GCiM removes before its projection, is exactly that constant when the diagonal is constant. A multiple of the identity in padded quantum execution of GCiM or Lanczos therefore has one Pauli term and runs no circuit. QPE pads a constant diagonal with that constant too. Where the earlier rounded mean differed from the constant, for example 0.9 at dimension 3, energies move by rounding.
- ADAPT's product-state optimization gives BFGS the dimensionless $(E-c)/\Omega$ and its gradient, with $c=\operatorname{tr}(H)/d$. The gradient tolerance stated for that function is $10^{-5}$, and the recorded energies stay unchanged in the unit of the Hamiltonian. In joules, BFGS previously returned at its first point and reported success. Optimized runs in any unit can take a different path.

    For example, H4 at 2 Å in STO-3G in Hartree, with `max_iterations=4`, `optimize_every_m=1` and `optimize_rounds_n=20`, went from 32 to 27 BFGS rounds with the same energy to ten digits.

    BFGS can also end at an iteration or evaluation limit or a failed line search. The test is a stationarity heuristic and bounds neither the residual nor the ground-energy error.

- `OverlapNoiseEstimate` gives a Frobenius root-mean-square variance diagnostic of the sampled overlap matrix for FixedGCIM, QFD and ADAPT, with its measured, structural and observed-zero parts. It changes no rank, cutoff or assessment, and it is not a bound on one realization ([GCiM](algorithms/gcim.md)).

### Comparing Methods

- `compare` records a Method whose planning stops at a memory or work limit as a row with no Plan, `resource_limited=True` and the refusal in `reason`, and the other rows keep their Plans. This covers the physical memory, default limits such as `max_dense_select_slots` and `max_basis_size`, and limits you set, on every built-in Method. `compare` used to raise and return no row.

    Running such a row raises `ResourceLimitError`, a `ValueError`, which `plan` and `solve` with a Problem also raise. A numerical or accuracy failure in planning, such as a phase synthesis that fails its residual test at a length its own rule calls sufficient, still raises from `compare`.

    `ObjectiveValue.resource_limited` carries this state into `scan` and saved selections. `comparison_id` values change, so `validate_comparison` refuses a selection saved by an earlier version.

- `nwqlib.algorithms.ResourceLimitError` is public. A Method raises it for its own limits, and `compare` records a limited row. Any other `ValueError`, apart from `ApplicabilityError`, still raises from `compare`.
- A limit refusal states the requirement beside the limit. When LCHS plans block encodings for a QSP generator, a refusal also states what was already drawn from `max_select_work` or held against `max_bytes`, because the limit must cover both.
- These cases raise `ResourceLimitError`, so `compare` gives a limited row:
    - ADAPT with `BoundedRitzGrowth(basis_depth_limit=...)` when the reference's CX count bound exceeds the limit or the reference has no CX count
    - classical Lanczos and Expectation above 64 qubits
    - classical ADAPT at 63 and 64 qubits

    These cases raised plain `ValueError`.

- A false assumption of a Method about its input raises `ApplicabilityError`, a `ValueError`, so `compare` gives an inapplicable row. This now covers these cases:
    - QLS with a singular `A`, or with an `alpha`, `kappa` or numeric `t` that the singular endpoints computed at planning contradict
    - `QLS(block_encoding_implementation="banded")` on a non-circulant matrix
    - a dense-dilation `alpha` below the matrix norm
    - Lanczos with `krylov_dimension` above the dimension
    - dense LCHS with `make_l_psd=False` and a computed negative eigenvalue of `L`
    - one-hot QHD with a register above 14284 qubits
    - ADAPT above 64 qubits
    - sampled QLS above the 64 bits that the analysis of its counts can read

- The `failure` text of an augmented-Lagrangian or box-refinement record whose later round stopped at a limit begins with `ResourceLimitError`.

### Runs, backends and resource estimates

- A Run compares a coarse estimate of the memory of its circuits with the Method's `max_bytes`, or with the physical memory when that is `None`, before it builds them. A request that exceeds the limit is refused with nothing built or counted. The refusal states what the estimate counts, what it left out and, for a refusal of one circuit, that `run.release_native()` can make room on Aer.

    `prepare(plan)` compares the first circuit, and the first execution compares the rest of the `Plan`, so `submit` or `run.resume()` can refuse a `Plan` that `prepare` accepted.

    The estimate is calibrated on Aer, and other backends use the same count. It is not a bound on process memory. Some constructions and allocations have no estimate ([Run on a backend](prepared_execution.md#memory-of-the-prepared-circuits)). An explicit `max_bytes` that accepted such circuits can now refuse them. A Run on Aer also compares a saved circuit with the limit before reading it.

- A failed cancellation request no longer stops the refresh that sent it. In v1.0.3.post2 it raised at once, before its job was read and before the other jobs received their requests, and it stayed recorded as sent.

    The Run now sends every pending job its request, reads that job and saves what the read found. It raises the first such error from `cancel`, `resume` or `wait` after all of them. A request that failed is sent again until the job is recorded as ended, and one interrupted while being sent is not ([Cancel, close and handle failures](prepared_execution.md#cancel-close-and-handle-failures)). The Nexus compile job follows the same rules.

    These behaviors were checked offline, and no live provider's refusal has been exercised.

- A job that a provider or the local system confirms as ended with no result makes `run.wait()` raise `RunFailed` with `stage="recovery"` instead of polling without end, and a later `run.resume()` can still collect a result that arrives afterwards. A running Slurm job no longer carries failure text. An interrupt during a refresh keeps its original exception and what was saved, and a reopened Aer failure keeps the original failure text.
- A request that a backend can refuse before submitting is refused without being counted. IBM Runtime, IonQ and Nexus check what a readout fixes before the preparation is counted against the limits. IonQ, Nexus, NWQ-Sim and Slurm check a job's saved request before its submission intent. `run.extend_limits(...)` then lets the Run continue past a data-limit refusal, where such a request was recorded as an uncertain attempt with its shots counted before. On a paid backend, a Run with no attempt yet also compares its known workload with its limits before the first attempt.
- `logical_depth`, `t_depth` and `non_clifford_depth` read the Program's order as a serial schedule and are labeled `upper_bound` instead of `exact`, with the same values. A memory peak built from declared `Workspace` bytes is labeled `estimate`. A declared peak above a grant makes the capacity check `conditional` with a reason that says it exceeds the grant, instead of proving `infeasible`.
- `adaptive_rounds` and `classical_work` count the `AdaptiveLoop` rounds and classical stages that the Program declares, as their `population` now says. Their values and labels are unchanged. `ModelDomain` limits say where a `TimeModel` applies and are not device capacity limits.
- `estimate_physical` accepts a full `clifford_t` compilation that keeps the fixed gates `sx` and `sxdg`, which add nothing to the T count, so a compiled query such as a sampled QCELS one now projects. Other refusals are unchanged. A projection covers one compiled circuit, and another query or RWPE feedback angle can have another T count. A `clifford_reduction` compilation reports its T count as unavailable, because its output writes non-Clifford gates as rotations.
- Exact zeros in an input operator or state are stored as `+0.0`, without changing the bits, dtype or order of other entries, so inputs that differ only in the sign of a zero have the same content id. The extra copy counts against `max_bytes`.
- `Run.resume(rebuild_preparations=True)` finishes a `Plan` with fixed settings whose local preparation was counted but not saved, for example when `max_data_bytes` stopped the Run while it saved a circuit ([Rebuild an interrupted preparation](run_archives.md#rebuild-an-interrupted-preparation)). Each such setting is prepared once more under its saved seed before anything new is submitted. The earlier attempt stays counted, no submitted job is sent again, and a second failure needs another call. `run.wait()` never rebuilds.

    A Method whose later settings depend on earlier outcomes keeps its own refusal and needs a new Run, which can repeat earlier jobs.

    In an offline IBM check, a QCELS `Plan` of 22 jobs stopped after 14 finished with 22 jobs in total, where a new Run would have brought the total to 36.

- `resume_augmented_lagrangian` and `resume_box_refinement` still refuse a round or level whose preparation stopped, and their note now says how to continue. Open that Run with `load_run`, call `run.resume(rebuild_preparations=True)` and resume again.
- A relative `directory` is resolved when a Run is created or reopened, so changing the working directory no longer stops an open Run.

### IBM Runtime and Method extensions

- A static Plan is one whose settings are all fixed before running. When the circuits of a static Plan differ only in rotation angles, as the rows of `LCHS(observable_estimator="sampled_pairs")` do, IBM Runtime preparation compiles one template circuit with those angles as parameters for each group with the same gates, and one job sends all unsubmitted circuits, each group as one Sampler PUB. Every circuit keeps its own preparation record, with its parameter values in the new field `PreparedArtifact.template` (a `TemplateBinding`), its own attempt and its requested shots ([IBM Runtime](ibm.md#ibm-templates), [Backends API](api/backends.md)).
- `IBMRuntimeBackend(use_fractional_gates=True)` opens the device with IBM's fractional gates, RX(θ) at any angle and RZZ(θ) with 0 ≤ θ ≤ π/2, and compiles for that device. For a compiled circuit whose RZZ angles are parameters, it folds each circuit's angles into that range without compiling again. Preparation refuses the options that IBM documents as unsupported with fractional gates. The default `False` opens the device as before.
- A Method groups the circuits of a static Plan that differ only in rotation angles with the new hook `Method.row_templates(plan, points)`. This hook receives each point with its key, its `Experiment` and its range-axis values, and returns `RowTemplate` records ([Extending NWQLib](api/extending.md)). The new hook `Method.has_row_templates(plan)` tells a Run whether to collect a Plan's points for `row_templates`. By default it returns True for a Method that overrides `row_templates`. A Method overrides it to return False for a Plan whose points it never groups, and the Run then generates and runs that Plan's points one at a time.
- A Method's `reconstruction` record can define the optional `_plan_summary_lines`, whose lines `print(plan)` adds after its first line ([Algorithm protocol](algorithm_protocol.md)).
- `IBMRuntimeBackend` no longer takes `max_input_bytes`, so remove it from your calls. A Run compares each circuit's QPY copy with what is left of `max_data_bytes`, and twice its size with the Method's `max_bytes` or the physical memory.

### Other changes

- The roundoff derivation of exact Aer readouts also covers qiskit-aer 0.18.2, whose statevector, fusion and gate-matrix sources are those of 0.18.0. With 0.18.2 installed, a preparation record does not list "unchecked qiskit-aer version". An exact readout then has a state error unless another exclusion applies, such as a supplied matrix, and each bound built on that error still needs its own assumptions to hold ([Dependency issues](dependency_issues.md#roundoff-of-exact-readouts)).
- On Linux with Qiskit 2.6.0, importing `qiskit_aer` can fail with "cannot allocate memory in static TLS block" even with the OpenMP runtime of PySCF preloaded, as on the GitHub Actions image of Ubuntu 26.04. Install Qiskit 2.6.1 or later on such a host ([Dependency issues](dependency_issues.md#openmp-runtime-with-pyscf-on-linux)).
- The error for a gate that NWQLib cannot copy from a supplied circuit, or for a subcircuit added with `append`, names it and points to `circuit.decompose()`. The error for a `QuantumCircuit` subclass gives `QuantumCircuit(c.num_qubits).compose(c)`. Which circuits are accepted does not change. [Gates to expand first](own_circuit.md#gates-to-expand-first) shows the two comparisons to keep apart when a definition, such as that of a `PauliEvolutionGate` of noncommuting terms, is an approximation. One compares the result with the decomposed circuit, and the other compares that circuit with the propagator you want.
- An ADAPT Run with `sampling=PencilSampling(total_shots=B)` starts each query of its growth only while `max_total_shots` leaves room for the query's shots and $B$ more, because the Plan spends those shots in its two final stages once growth stops. In v1.0.3.post2 a Run without that room spent the shots of the whole growth and was then refused before the first stage shot. The refusal states the shots needed, and `run.extend_limits(max_total_shots=...)` and `run.resume()` continue the same Run ([GCiM](algorithms/gcim_measurements.md#pilot-and-main-shot-allocation)).
- `lower_qiskit` and the circuit construction of a Run set no limit on the visits to Program nodes, `Repeat` multiplicity included, instead of 100,000, which a Run had no control to raise. A Program with a long repetition, such as many Trotter steps, is built. Before any Qiskit gate is built, the circuit construction counts 256 bytes for each instruction the circuit will hold against the new `lower_qiskit(max_bytes=...)`, the physical memory by default and in a Run. `lower_qiskit` no longer takes `max_operations`, `max_qubits` or `max_clbits`, whose defaults refused more than 100,000 visits or 4096 quantum or classical bits, and passing one raises `TypeError`.
- `compile_logical` and `estimate_physical` set no default deadline (`timeout_seconds`), instead of 60 seconds. `compile_logical` and `export_qasm` set no default limit on the input operations (`max_operations`), instead of 100,000. `compile_logical` no longer compares the compiled gate count with `max_operations`, a comparison that at the default precision refused a Clifford+T compilation of about 400 rotations after the compiler had run. A full compilation instead counts its output QASM text four times against `max_bytes`, and a count-only compilation returns its gate counts without an output check. `estimate_physical` no longer compares `measurement_count` with the compilation's `max_operations`. The `max_operations` and `timeout_seconds` fields of `LogicalCompilation` and the `timeout_seconds` field of `PhysicalProjection` can be `None`.
- `estimate_physical` also projects a `WorkloadEstimate` in the `clifford_t` basis that counts one circuit execution, without compiling ([Estimate fault-tolerant resources](fault-tolerant-resources.md#project-a-resource-estimate-without-compiling)). Its T count is exact when every block has an exact Clifford+T gate list. With the new `TYPICAL_ROTATION_SYNTHESIS` and a precision eps in `ResourceContext`, each arbitrary single-qubit phase counts `ceil(3*log2(1/eps))` T gates, labeled an estimate. Estimates with Qiskit circuit inputs, direct preparations of general vectors or LCU encodings have an unknown T count and are refused. Such circuits go through `compile_logical`.

    `PhysicalProjection` names its source with `source_id` instead of `compilation_id` and adds `count_source`, `count_population`, `t_interpretation`, `synthesis_source`, `rotation_count` and `rotation_error_sum`. Its `requested_synthesis_epsilon` can be `None`, and its last limitation names rotation synthesis error instead of unverified NWQEC synthesis error.

    A projection saved by v1.0.3.post2 does not load in this version.

- On Aer, the counts circuits of a static Plan that differ only in rotation angles, such as the rows of `LCHS(observable_estimator="sampled_pairs")`, are built and translated once per group with the same gates instead of once per circuit ([Aer](aer.md#shots-seeds-and-limits)). Each circuit binds its angles and runs as its own attempt with its own row's seed, and its preparation record keeps that seed and its parameter values in `PreparedArtifact.template`. A reopened Run binds its remaining circuits to the saved template circuit.

    The shared translation keeps rotations whose angle is zero. Such a record's `native_operations`, and its counts for the same seed, can therefore differ from v1.0.3.post2. With a noise model that assigns an error to a kept rotation's gate, the distribution of its counts can differ too.

    A group shares a translation only when every operation that carries one of its angles is a Qiskit standard gate. Circuits of other groups, circuits of groups without angles and circuits with exact readouts are built one by one, as in v1.0.3.post2.

- A resource estimate keeps a count exact across a `Branch` whose alternatives have the same exact count, where v1.0.3.post2 labeled it an upper bound. A branch inside one circuit execution therefore leaves its zero setting, shot, evaluation and adaptive-round counts exact, and `estimate_physical` accepts it.
- `ExecutionLimits.max_total_circuits` and `max_total_shots` default to `None`. A Run on Aer or the local NWQ-Sim runner has no circuit or shot limit unless one is given, instead of 512 circuits and 1,000,000 shots. A Run on IBM, IonQ, Nexus, Slurm or another backend that may charge sets 512 circuits and 1,000,000 shots when the given limits leave them `None`, and `run.extend_limits(max_total_shots=None)` removes such a budget. The QHD augmented-Lagrangian and box-refinement layers set these budgets once for all their rounds.
- A Plan of a static Method whose `MeasurementBatch` has range axes (`RangeAxis`) runs one circuit for each point of its axes, in increasing order. A reopened Run submits each point at most once. In v1.0.3.post2, preparation refused an experiment with range axes unless the Program bound every axis parameter, and then ran only that one point.

    A Program that binds an axis parameter, for example with `program.bind(row=2)`, now fails its structural check, as one whose batch setting binds it already did, because the axis takes every value of its grid. `program.select_experiment(batch_id, setting_index, row=2)` gives the Program of one point. A one-value axis such as `RangeAxis(parameter="row", start=2, stop=3)` fixes one axis while the others vary.

    A forecast with a device profile, from `estimate`, `compare` or `scan`, listed range axes as unpredicted in v1.0.3.post2. It now assesses each point, except for a Method whose experiments are query templates (`Method.query_catalog_reason`), whose axes it still lists as unpredicted.

- On a synchronous backend such as Aer, a static Run with a folder makes four run-log writes for each point instead of six. A point's workflow row and runtime seed are saved with the count of its preparation against the limits, and a synchronous outcome is saved with its collection. The seeds and results are unchanged.
- NWQ-Sim preparation, local or through Slurm, refuses a readout whose result values and binary files alone exceed `max_output_bytes`. IonQ preparation refuses a circuit whose raw histogram entries, written as compact JSON, could exceed `max_response_bytes`. In v1.0.3.post2 the NWQ-Sim runner refused such a readout after the job was launched or queued, and IonQ refused the response after the paid job had completed. IonQ with 100,000 shots on 20 qubits now needs `max_response_bytes` of at least 3,000,044 ([NWQ-Sim](nwqsim.md), [IonQ](ionq.md#byte-limits-and-timeouts)).
- The byte check of a supplied Qiskit circuit, in `state_input`, `bind_preparation_circuit`, `prepare_qiskit`, `ingest_block_encoding`, `select_block_encoding` and NWQEC compilation, is a coarse estimate of the copy. It counts these items instead of fixed allowances per Python object:
    - 256 bytes per instruction and qubit of the circuit and of each copied gate definition
    - the parameter data of gates other than Qiskit's standard gates
    - 256 bytes per annotation modifier

    For a long circuit of standard gates, the estimate is about five times the earlier count, so a `max_bytes` that accepted such a circuit can now refuse it. The `payload_bytes` of such a state or operator input and the `snapshot_data_bytes` of a selected block encoding change accordingly, and so do the content ids of the records that hold them. `state_input` checks 256 bytes per qubit of a circuit before copying it, instead of 16 ([Engineering constants](ENGINEERING_CONSTANTS.md#supplied-circuit-snapshot-estimate)).

- `estimate`, `compare`, `nwqlib.backends.assessment.estimate_plan` and `assess` no longer take `max_assessments`, and `scan` no longer takes `max_candidates`, `max_values`, `max_assessments` or `max_pair_comparisons`. A forecast of a Plan with more than 4096 assessment and prediction rows, or a scan of more than 256 Plans, 4096 objective values or 1,000,000 coordinate comparisons, is no longer refused. Passing one of these arguments raises `TypeError`. `SearchSelection` no longer has the fields `max_pair_comparisons` and `max_values`, so its content id changes and a saved selection that contains them no longer validates.
- `scan` no longer takes `max_integer_bits`, and `SearchSelection` no longer has that field. Passing it therefore raises `TypeError`. The content id of a selection changes, and a saved selection that contains the field no longer validates.

    Shot and width counts are summed and compared as exact integers. Predicted seconds are the correctly rounded binary64 sum (`math.fsum`) of the forecasts. A sum beyond the largest binary64 number is unavailable with its reason, which places the row in `incomparable`.

    In v1.0.3.post2, `scan` stored the exact rational sum of the predictions and refused a value whose exact arithmetic needed integers wider than 4096 bits. Rescoring a saved Comparison can therefore change predicted seconds by one unit in the last place, and rows whose exact sums round to the same binary64 number now tie.

- `ErrorModel.assess`, `assess_result`, `assemble_check`, `Certificate.with_verification`, `linear_variance`, `resolve_scalar_bound`, `infer_binary`, `correct_binary`, `verify_number_sector` and `verify_projected` no longer take `max_integer_bits`, and passing it raises `TypeError`. Exact arithmetic in evidence and in Expectation has no adjustable integer limit, and a value saved in a record must be representable there. In v1.0.3.post2 these functions refused an exact operation whose integers exceeded 4096 bits.
- Binary counts have no $2^{53}$ limit. A `BinaryPopulation`, and the count of a setting that Expectation adds over distinct measurements, hold any count below $10^{4300}$, which a saved record holds. One measurement of a setting, including each calibration circuit of `BinaryReadoutMitigation`, requests at most $2^{63}-1$ shots, and `solve` refuses a larger request before submission.

    `infer_binary` accepts any family size and rounds `alpha = delta/F` once from the exact quotient. It gives the point estimate and the Hoeffding intervals for every n, rounding a Hoeffding radius below the resolution of the mean outward. A Beta interval is unavailable with its reason when its posterior shapes cannot hold the counts, and its 5e11 shape-total domain is unchanged. An exact empirical variance whose integers exceed what a saved record holds is unavailable with its reason.

    Sampling planning of an Expectation selects any count below $10^{4300}$. The planned count n exceeds the exact ceiling by at most `1 + n*1e-78` shots, which is at most one shot for n below $10^{78}$ ([Choose shots for a target accuracy](algorithms/expectation_guide.md#selecting-absolute-sampling-accuracy)). In v1.0.3.post2, a population or planned count above $2^{53}-1$ was refused.

- The `projected_backward_error` of FixedGCIM, ADAPT and Lanczos results is this binary64 quotient, with value 0 for a zero residual:

    ```text
    ||Hc - ESc|| / ((||H||_F + |E| ||S||_F) ||c||)
    ```

    For a nonzero residual it is None when the denominator or the quotient is not a finite positive number. In v1.0.3.post2 it was formed from logarithms, and a solve whose logarithmic denominator was not finite raised `RuntimeError`. The value can change by several units in the last place, which changes the content id of a Result that holds it.

    A projected solve or a classical GCiM projection forms the Hermitian part `(A + A^dagger)/2` directly. If an entry of the sum `A + A^dagger` overflows binary64 before division by two, the calculation raises `ValueError`.

- QHD evaluates these tables and references in blocks of at most $2^{16}$ = 65,536 entries, instead of the largest block that `max_bytes` allowed:
    - each support table
    - the grid checks of the augmented-Lagrangian layer
    - the grid-minimum references of `QHDVerification` and `constrained_grid_minimum`

    NumPy's array and scalar evaluations of a function can differ in their last bits, so the stored tables and the computed minimum no longer depend on the byte limit. A table of more than $2^{16}$ entries can differ from v1.0.3.post2 in its last bits, which changes the content id of its Plan. An explicit `max_bytes` that left room only for smaller blocks now refuses the Plan and states the bytes it needs. The binary model keeps at most $2^{30}$ bytes of optional cached constructions.

- `QHD.max_bytes`, `QHDVerification.max_bytes` and the `max_bytes` of `constrained_grid_minimum` default to `None`, the physical memory of the computer, instead of 10 GB, so the content ids of QHD Plans change. A refusal under the default names the physical memory and the bytes a computer needs. The refinement readout of a kept state uses the dense grid for at most $2^{20}$ grid points and streams larger grids whatever the limits. The `joint_mass_reads` that a level records is therefore the same on every computer, and a limit that left room only for streaming a small grid now refuses. `AugmentedLagrangianRecord.admitted_bytes_bound` is `None` when `qhd.max_bytes` is `None`.
- A record's content hash covers each nested record by its type and content hash and each `FrozenArray` by the SHA-256 digest of its elements. A Plan's content hash follows the same rule as other records. Computing the hash of a Plan or of a record that holds arrays no longer encodes the arrays as base64 or serializes the nested records again. QHD planning counts this smaller content-hash workspace (`method._support_table_bytes`) against `max_bytes`, so a QHD Plan near its `max_bytes` can be accepted where v1.0.3.post2 refused it.
- A Pauli input sets aside `3*max(2q+120,150)+112` bytes per term for the content hashes of the Plan records that will hold its terms, instead of `6q+360`. A per-term record enters its parent's content hash as a 150-byte reference and keeps its own 112-byte hash, so up to q = 15 the share is 562 bytes, against 366 to 450 bytes before. A Pauli input of q qubits near its `max_bytes` can therefore be refused where v1.0.3.post2 accepted it ([input contracts](development/input_contracts.md)).
- A forecast from `estimate`, `compare`, `scan` or `assess` gives these exact values whenever a saved record can hold the integer, that is up to 4300 decimal digits, as for a complex128 state vector of 14,280 qubits:
    - the `native state body` memory of a register
    - the amplitude count and bytes of an amplitude readout

    A larger value is recorded as unknown with its reason, and the forecast still reports that such a state body exceeds the memory grant.

    In v1.0.3.post2, the state body was unknown above `AdmissionLimits.max_integer_bits` (default 4096 bits). A forecast then refused an amplitude readout of more than 4091 qubits and a probability marginal on 4096 or more qubits, alone or as a trajectory point. The content ids of forecasts for registers wider than 4091 qubits change.

- The energy-shift check of Lanczos and FixedGCIM (`EnergyShiftOptions`, `verify_energy_shift`) keeps the operator of each Result in arrays, `EnergyEndpoint.table_values` with `table_keys` where entries need coordinates, and the kind of table in `table`, instead of the tuples `terms` and `matrix_entries`. A dense matrix with at least half of its entries nonzero is kept without coordinates. The exact $H+cI$ relation and its refusals are unchanged, except that the imaginary parts of Pauli coefficients must now also agree.

    For a dense 1024-by-1024 matrix, building the options takes about 0.1 s and checking the relation about 0.4 s, instead of 1.5 s each. The saved options take 22.4 MB instead of 25.8 MB.

    The content ids of `EnergyShiftOptions` change, and options saved by v1.0.3.post2 no longer load. Build them again with `EnergyShiftOptions.for_result` from the reopened baseline Result.

- `write_qasm3` and `write_qasm3_file` no longer take `budget`, and `materialize_qasm3_file` no longer takes `writer_budget` or `budget`. `QasmWriteBudget` and `QasmMaterializationBudget` are removed. Passing one of these arguments raises `TypeError`.

    The writer checks the writer subset and counts the expanded work on the Program's recorded check before running, and these counts must be integers that a saved record can hold. `materialize_qasm3_file` takes `max_bytes`, by default the physical memory. It checks an estimate of the import's memory from the write record before it opens the file, instead of deriving the counts from the construction again ([Export OpenQASM](qasm-streaming.md#explicit-offline-materialization)). It refuses a file whose size differs from the record's `bytes_written`.

    `QasmWriteReceipt.dynamic_visits` is replaced by `unrolled_instructions`, the top-level instructions after the loops are unrolled, so write records saved by v1.0.3.post2 no longer load. Write the file again to obtain a new record.

- `verify_energy_shift` no longer takes `max_integer_bits` and computes the discrepancy it reports in exact rational arithmetic without an integer limit.
- NWQ-Sim preparation of an amplitude readout, or of a trajectory whose last point is a reduction, forms the phase factor of the circuit's global phase in Python instead of running the runner a second time to obtain it. The factor sent with the request can differ in its last bit from the one the runner formed with its own C library, and the roundoff bound in the preparation record is computed from the factor sent.
- On a noiseless Aer statevector target, a circuit that opens with the direct preparation of a vector, with a readout after it, starts from that vector, set with Aer's `set_statevector`, and the preparation circuit is not built. The new preparation-record field `initial_state_error` bounds the vector's squared-norm defect, and `state_error()` and `probability_window` include it. Such a record's `native_operations` and `transformation` differ from v1.0.3.post2, and exact readouts can differ at the rounding level.

    `inspect_resources` with transpile options compiles the preparation's own circuit in place of the set vector. A folder Run saves the set vector in the prepared circuit and the prepared vector in a separate file for that inspection, so both count against `max_data_bytes`. `prepare_qiskit` returns a vector's direct preparation as one gate whose definition is the same circuit, built when first read ([Engineering constants](ENGINEERING_CONSTANTS.md#probability-windows-of-exact-execution)).

- An exact Aer Pauli readout at a position before the end of its circuit, and a trajectory readout, translate and run only the instructions before their last readout point, so a preparation that no readout follows is never built. In v1.0.3.post2 a Pauli readout also ran the later instructions, which change none of its values, so such a record's `native_operations` can now be smaller.
- `ExecutionLimits.max_simulation_qubits` is removed. Its v1.0.3.post2 default of 20 refused circuits of more than 20 qubits on Aer and on the local NWQ-Sim backend. Local simulation is now limited only by memory, through `simulator_memory_mb`, whose default is the physical memory of the computer. A 20-qubit complex128 statevector needs 16 MiB. On an Aer statevector target, a circuit whose simulation does not fit is refused before its preparation, with the bytes it needs. Passing the field to `ExecutionLimits` or `run.extend_limits` raises an error.
- `ExecutionLimits.max_completion_metadata_bytes` is removed. A Run no longer sets aside 65,536 bytes of `max_data_bytes` for each execution. `max_data_bytes` now decides whether a Run starts new work or saves a new Result.

    The records of an execution that has started, such as its status, timing, provider messages and the descriptive data saved with its results, are always saved at their actual size, so the saved total can exceed `max_data_bytes`. In v1.0.3.post2 the Run could instead refuse to save the outcome of an execution that had already run.

    A Run beyond its limit refuses new work, a new Result and `run.save` until `run.extend_limits(max_data_bytes=...)` increases the limit, and `load_run` reopens it. `ExecutionTrace.data_bytes` and the data bytes of a `LimitAmendment` can therefore exceed the limit in force when they were recorded.

    An `ExecutionLimits` saved by v1.0.3.post2 no longer loads. Passing the field to `ExecutionLimits` or `run.extend_limits` raises an error.

- `ExecutionLimits.max_data_bytes` defaults to `None`, no limit, instead of 10 GB. It bounds what a Run stores, in its folder when it has one, so the memory of the computer gives it no default. Without it, the Run checks an amplitude array that a simulator returns against the physical memory. An explicit value applies as before, and `run.extend_limits(max_data_bytes=None)` removes it.
- `ExecutionLimits.max_synthesis_work` and the `max_synthesis_work` argument of `lower_qiskit` are removed, so a Run and a direct call of `lower_qiskit` no longer refuse a preparation for the work of its exact dense syntheses. In v1.0.3.post2 the default of 1,000,000,000 [work units](glossary.md#work-units) refused the synthesis of one dense unitary on 9 qubits.

    The syntheses have no time limit. Their work grows about eightfold with each further qubit of the matrix. A 9-qubit synthesis took 2.6 s on one core of an Apple-silicon Mac with Qiskit 2.5.2 ([Engineering constants](ENGINEERING_CONSTANTS.md#circuit-free-synthesis-laws)).

    Before a batch of syntheses starts, the Run checks the memory of the batch against the physical memory of the computer, first emptying its synthesis cache when that makes room. It refuses a batch that does not fit before its first synthesis. Passing the field to `ExecutionLimits` or `run.extend_limits`, or the argument to `lower_qiskit`, raises an error.

- `run.trace.synthesis_work_reserved` is renamed `run.trace.synthesis_work`. It counts the syntheses of the preparations that the Run saved, so a preparation that fails or is interrupted before it is saved counts none, and a reopened Run that synthesizes a matrix again counts it again. The work is saved with the preparation instead of in a run-log write of its own, so a preparation that synthesizes makes one run-log write fewer. `LimitAmendment` no longer records it. The QHD augmented-Lagrangian and box-refinement layers no longer subtract it from their cumulative limits, and the `synthesis_work` of their records sums the syntheses of the saved preparations of their inner Runs.
- `ExecutionLimits.max_direct_amplitudes` and the `max_direct_amplitudes` argument of `lower_qiskit` and `prepare_qiskit` are removed. In v1.0.3.post2 they refused the direct preparation of a vector with more than 65,536 amplitudes, 16 qubits, by default.

    A Run now checks these against the physical memory of the computer:

    - the direct preparations that a circuit calls, before the Run prepares that circuit, leaving out on Aer and the local NWQ-Sim runner the uncontrolled, non-inverted ones after the position of an exact Pauli expectation or the last point of a trajectory
    - the direct preparations of every setting of a Plan with fixed settings, before its first preparation

    Each call counts about 1 KiB per amplitude for the gates of its circuit. A preparation that opens the circuit and that noiseless Aer sets as the initial state counts 48 bytes per amplitude of the whole circuit instead ([Run on a backend](prepared_execution.md#limits-on-circuits-shots-and-data)). The gate of a direct preparation checks its own circuit against the physical memory again when a backend builds it. Passing the field to `ExecutionLimits` or `run.extend_limits`, or the argument to either function, raises an error.

- `inspect_resources` and `inspect_native_depth` no longer take `max_operations`, whose default refused a circuit of more than 100,000 operations. Passing it raises `TypeError`. `max_bytes` still bounds the data of an inspection, now by default the physical memory instead of 10 GB, so IBM Runtime preparation records an [unqualified native depth](ibm.md#native-two-qubit-depth) only for a circuit whose inspection data exceed the physical memory.
- These limits default to `None`:
    - the `max_work` limits of QPE, QLS and QHD
    - `max_classical_products` of Expectation, Lanczos, FixedGCIM and QFD
    - `max_products` of ADAPT
    - `max_analysis_work` of FixedGCIM and QFD
    - the LCHS construction, readout and reference work limits, among them `LCHS.max_quadrature_work`, `LCHSRefinement.max_dense_work`, `LCHSRefinement.max_structural_work` and `LCHSVerification.max_dense_work`

    Lanczos, FixedGCIM, QFD, the QPE Methods and `QPEVerification` default `max_bytes` to `None`, the physical memory, instead of 10 GB.

    Classical QPE counts `80*D**2` bytes for the eigendecomposition of a D-dimensional input, instead of `160*D**2 + 128*D`. It counts `8*D**3 + 32*D**2` work units for a Hamiltonian or `13*D**3 + 32*D**2` for the complex Schur decomposition of a unitary, instead of `8*D**3` for either. The polar base of a dense unitary counts `128*D**2` bytes for its one SVD, whose singular values also decide the unitarity check. The decision is that of the entrywise 1e-8 rule, except for a defect within the rounding error of the thresholds.

    LCHS phase preparation and circuit inspection also accept an omitted work or operation limit. Explicit limits continue to apply. These default changes alter Method and Plan content hashes.

- `ExpectationMethod`, `QLS` and `QLSVerification` default `max_bytes` to `None`, the physical memory of the computer, instead of 10 GB, so their content hashes and those of their Plans change. The same default replaces 10 GB in the input functions of `nwqlib.operators` and `nwqlib.problems` (`operator_input`, `state_input`, the `ingest_*` functions and the methods of the input objects), which the Problem fields use to convert a supplied matrix, operator or state. It also replaces 10 GB in `select_signed_pauli`, `select_pauli_preparation`, `select_block_encoding`, `build_coherent_qpe_circuit`, `build_mps_circuit_state_preparation`, `decompose_state_to_mps` and `compile_logical`. `estimate_physical` has no `max_bytes` argument, and it runs its compiler process with that default. A compilation made with the default records `LogicalCompilation.max_bytes=None`. An explicit `max_bytes` applies as before.
- `export_qasm` defaults `max_text_bytes` to `None` instead of 10 GB. Returned text is then limited to the physical memory, and a file written with `path=` has no limit. `LogicalCompilation.save`, `PhysicalProjection.save` and their `load` methods default `max_bytes` to `None`, no limit, instead of 10 GB, and `Result.save` no longer limits a saved Result to 10 GB.
- `compile_logical` counts the compiler's captured diagnostics together with a bound on their decoded text, and then four copies of the result file, against what the request and the input leave of the byte limit. `estimate_physical` applies the same count against the physical memory. In v1.0.3.post2 each of these was compared with the whole limit on its own, so diagnostics or a result that fit an explicit `max_bytes` then can now be refused. The diagnostics are decoded once and completely, and a refusal names `max_bytes` or the physical memory.
- `OperatorInput.matvec`, `FactorizedOperatorProduct.matvec`, `expansion_requirements` and `expand`, and `FactorizedHamiltonian.to_pauli` default `max_products` to `None`, no limit, instead of 1,000,000,000 scalar products. `constrained_grid_minimum` defaults `max_work` to `None`, no limit, instead of 1,000,000,000 work units, and refuses a `max_work` that is neither a positive integer nor `None`.
- Programs no longer take `AdmissionLimits.max_definitions` or `max_steps`. `ExpectationMethod`, `LCHS`, `QLS`, `FixedGCIM` and `QFD` no longer take `max_admission_steps`. `FixedGCIM` and `QFD` also drop `max_experiments`. Omit these arguments when replanning. In v1.0.3.post2 the default limits were 1,000,000 definitions, 100,000 checking steps and 100,000 experiments. The default `max_admission_steps` was 1,000,000 for `ExpectationMethod`, `LCHS` and `QLS`, and 10,000,000 for `FixedGCIM` and `QFD`.

    QFD can now plan the requested uses of $V$ and its evolution instructions without a separate step limit. Resource estimates still report the checking work, and a saved `WorkloadEstimate` requires `evaluated_contexts <= work_units`. The depth limit still applies. Removing these fields changes the content hashes of Programs, constructions, Methods and Plans. `AdmissionStepsExceeded`, `AdmissionDefinitionsExceeded`, `admitted_program` and `admission_refusal` have been removed from `nwqlib.ir.validation`.

- `AdmissionLimits` no longer has `max_integer_bits`, and passing it raises a validation error. Every integer that a Program holds, or that its check or resource estimate computes, must be one that a saved record can hold, `-10**4299 < value < 10**4300`, at most 4300 decimal characters with its sign. Any other integer raises `ValueError` saying so. In v1.0.3.post2 the default limit was 4096 bits. `Rational` refuses at construction a reduced numerator outside this range or a denominator of $10^{4300}$ or more. v1.0.3.post2 accepted such a value and then failed to save it, or, for a negative numerator of 4300 digits, wrote a record that `model_validate_json` could not reopen.
- The exact scalar readout of LCHS and QLS, the `projected_moments` reduction of a saved simulator state, is no longer counted against `LCHS.max_readout_work`, the QLS `max_work` or either Method's `max_bytes`. `LCHS.reduction_allowance` and `QLS.reduction_allowance` are removed.

    Before the circuit runs, the Run instead checks these together against `simulator_memory_mb`:

    - the saves that the simulator keeps, on Aer the saved states, probabilities and expectations
    - the reduction's main arrays, `49*2**n + 320*M + 2**17` bytes for n coordinates and M Pauli terms of the observable

    A Method's `reduction_allowance` hook is optional and may return None. The reductions of a Method without it have no work limit, where v1.0.3.post2 refused them. The work function of a [reducer](algorithm_protocol.md#reducer-registration) is optional, and a Method's finite allowance refuses a reducer without one. A reducer can register a `workspace` function for this memory check. FixedGCIM and QFD compute the work of their pair reductions only when `max_classical_products` is set, and ADAPT computes it only when `max_products` is set.

- `ADAPT` and `AdaptVerificationOptions` default `max_bytes` to `None`, the physical memory, instead of 10 GB, so their content hashes and those of ADAPT Plans change. Classical ADAPT checks `max_bytes` once, at planning, instead of before each query. The check counts the cached states and Hamiltonian columns at their largest, the vectors of the largest query its Plan can run, the packed action tables, the stored Hamiltonian and the reference preparation. Sector verification counts the Ritz state, a residual computed by the same verification, the normalized copy and probabilities of `sector_expectations` and the arrays of the $S^2$ action, instead of an allowance of 32 state vectors.
- ADAPT planning no longer counts its reconstruction record against `max_bytes`, a model of the record's arrays, their base64 and JSON copies and a decoded label cache. The record grows with the commutator tables, whose construction keeps its own check against `max_bytes`, as do the packed action tables, the classical frontier and the pair reduction. A small Plan that this count refused now plans with the same experiments and results.
- The workspace that FixedGCIM, QFD and ADAPT check against `max_bytes` for each exact pair reduction counts 254 bytes per nonidentity Pauli term of the Hamiltonian for the Python dict and lists that group the terms in the Pauli action, instead of `24*L + 16*min(L, 2**q) + 8` bytes for L terms on q qubits.

    The check therefore needs `230*L - 16*min(L, 2**q) - 8` more bytes than in v1.0.3.post2, 848 for a four-term Hamiltonian on 7 qubits. A `max_bytes` that cleared the old count by less than this margin now refuses the reduction before its circuits run.

    A 12-qubit reduction with 1000 terms in about 900 flip groups peaked at 323,064 and 325,160 bytes in two CPython 3.12 measurements, after a warm-up call and in a fresh process. These peaks are above the 273,480 bytes that v1.0.3.post2 counted.

- The byte checks of the other classical Pauli actions count the same Python dict and lists, 254 bytes per stored Pauli term plus 1,282 bytes, instead of `24*M + 16*min(M, D) + 8` bytes for M terms acting on a D-dimensional state. These checks are in `OperatorInput.matvec` and in the classical execution of `ExpectationMethod`, `Lanczos`, `LCHS`, `QLS`, `FixedGCIM`, `ADAPT` and ADAPT verification.

    They need `230*M - 16*min(M, D) + 1274` more bytes than in v1.0.3.post2, so an explicit `max_bytes` with less margin refuses the action before it runs.

    On CPython 3.12, `matvec` of a 12-qubit operator with 1000 terms in about 900 flip groups on a float64 vector peaked at 388,456 bytes, above the 339,016 that v1.0.3.post2 counted and within the 554,290 counted now. The work counts are unchanged.

- `apply_spin_squared` and `sector_expectations` take `max_bytes`, default `None`, the physical memory, and `max_products`, default `None`, no limit, instead of the fixed limits of 10 GB and 1,000,000,000 scalar products. `sector_expectations` passes both to `apply_spin_squared`, which counts its index array, its $S_z$ diagonal and its temporaries as well as the arrays of the ladder product $S_-S_+$. On 12 qubits the count is 809,380 bytes, 743,844 of them for the ladder product.
- `build_generator_circuit` defaults `max_bytes` to `None`, the physical memory, instead of 10 GB. `MPSDecomposition.to_statevector` and `analyze_mps_state_compression` default `max_bytes` to `None`, the physical memory, and `max_products` to `None`, no limit, instead of 10 GB and 1,000,000,000 scalar products. An explicit `max_products` still limits their contraction.
- Checking and copying a supplied `FermionicGenerator` no longer counts its bytes and products, which are linear in fields already in memory. An explicit `ADAPT.max_products` therefore no longer refuses such a pool when the Method is created, and it still limits the pair scan of each generator's commutation test at planning. The checks of the generator's types, indices, finite coefficients and term structure are unchanged.
- A dense-to-Pauli conversion to `q` qubits, padded dimension `D = 2**q`, checks `64*D**2` bytes for the block transform and then the packed masks of its R nonzero words, `32*D**2+(48+16*W)*R` bytes with `W = ceil(q/64)`, instead of `(64+q)*D**2` bytes up front. The `max_conversion_work` option of Lanczos, FixedGCIM, QFD and ADAPT is removed, since `max_bytes` bounds the transform. Lanczos, FixedGCIM, QFD and the ADAPT Hamiltonian convert without Pauli labels. A dense QPE Hamiltonian on the product-formula construction and a dense custom ADAPT generator decode labels only for the words their records store, and those records are unchanged.
- `Lanczos.max_analysis_work` is removed. The work of the projected analysis follows from `krylov_dimension`, which the caller chooses, and planning checks the arrays of that analysis against `max_bytes`.
- `QPEAnalysis.controller_work` and the `work` field of the RWPE checkpoint saved in Runs are removed. The RWPE update after each measured bit is scalar arithmetic, and `max_steps` bounds the number of updates.
- An explicit `max_work` of a QPE Method limits each planning stage whose work grows faster than its arrays, before the stage runs:
    - the SVD that forms the polar factor of a dense unitary input
    - each dense block
    - the pair scan of the Pauli commutation table and the commutator count
    - the analysis of QCELS, SPE and RFE
    - the classical routine
    - the dense-to-Pauli conversion

    An explicit `max_work` no longer limits the power schedule, the padding of a non-power-of-two input, the automatic choice of $\tau$ or a Suzuki step, which `max_bytes` bounds, or the RWPE loop. The exact rechecks of the common step and of independent powers are no longer counted against `max_work`. A refusal states what the stage needs beside each exceeded limit and, for an explicit limit, the value to increase it to, instead of both sizes and both limits.

- `QPEVerification` counts the eigendecomposition only when it computes one. In that case it counts `8*D**3 + 32*D**2` work units for a Hamiltonian or `13*D**3 + 32*D**2` for the complex Schur decomposition of a unitary, and `80*D**2` bytes. It counts `16*D` bytes for a reference direction it forms. It then counts the QR and projection of all eigenvalue clusters as one step, `2*D*g**2 + 24*D*g` units for each cluster of g eigenvectors summed over the clusters, with `48*D*g` bytes for the largest cluster.

    In v1.0.3.post2, it counted `32*D**3 + 32*D**2` units and `256*D**2 + 128*D` bytes whatever it reused. With `reuse_only=True`, it now counts only the QR and projection of the clusters. Each of the two steps is checked on its own. A refusal names the step, what it needs and, for an explicit limit, the value to increase it to.

- Classical Lanczos forms the Gershgorin frame of a dense, CSR or CSC matrix from the magnitudes $|a_{ij}|$ directly, instead of from the components divided by the largest one. The frame endpoints can change in their last bits, so the content hashes of Lanczos reconstructions and Plans with matrix input change, and `LanczosReconstruction.enclosure_source` names this frame `"gershgorin"` instead of `"scaled_gershgorin"`.
- `plan_block_encoding` with `implementation="auto"` selects the dense dilation of a dense matrix with more than $d^2/2$ nonzero Pauli coefficients from that count, without forming its Pauli terms, because the PREP pair of the Pauli construction alone then costs more CX. The `detail` of such a plan records `term_count` and `prep_pair_cx` instead of the Pauli gate counts, and its `decomposition` is None.
- On the `qsp_block_encoding` backend, LCHS prunes the Pauli coefficients of a dense $L$ and $H$ at one shared cutoff without forming Pauli terms. The plan of each child depends on its number of kept coefficients:
    - A child with more than $d^2/2$ kept coefficients is planned from its matrix, the part itself when no coefficient was pruned. It becomes a dense dilation unless it is circulant, its plan's `decomposition` is None, and its `term_count` is the number of kept coefficients.
    - A child with at most $d^2/2$ kept coefficients is planned from their Pauli terms, as before. When the comparison selects the dense dilation without any pruned coefficient, the plan uses the part itself.

    Planning checks $128d^2$ bytes for $L$, $H$, their coefficients and a dense reserve, instead of setting aside SELECT tables for two children with all $d^2$ terms. The work it counts against `max_select_work` includes the transforms and the stages that `plan_block_encoding` runs.

    Each child's `error_evaluation` names its encoding's bound plus the pruned Pauli-coefficient mass. Its `normalization_records` are those of `plan_block_encoding`, no longer divided by the largest kept coefficient.

- `cartesian_decomposition`, `generate_lchs_product_formula_select_plan`, `select_source_branches`, `LCHSCoefficientPlan.decompose_mps` and the quadrature builders in `nwqlib.algorithms.lchs.providers` default their work limits to `None`, which sets no limit, instead of 100,000,000 or 1,000,000,000. `resolve_lchs_coefficient_plan` checks the eigenvalues of $L$ under the spectral limit of a default `LCHS`, which sets none, so a dense $A$ of dimension above 464 no longer needs a separate limit for these helpers. The `work_ledger` of `generate_lchs_product_formula_select_plan` records the same work with or without a limit.
- A product-formula SELECT refusal states the work already counted and the limit of its caller, the `max_select_work` of `generate_lchs_product_formula_select_plan` or `LCHS.max_select_work`. Before, a refusal in a direct call of that helper derived its stated requirement from `LCHS.max_select_work`, which could differ from the limit the call passed.
- The quantum readout of an LCHS `QuadraticForm` or `NormalizedExpectation` accepts a dense observable of any dimension, instead of at most 16. Its exactly Hermitian matrix is converted once to its nonzero Pauli terms, at most $d^2$ of them, and the bytes of the transform and of the term labels are checked against `LCHS.max_bytes`. Sampled readout groups these terms under `LCHS.max_readout_work`.
- `LCHS.max_trotter_steps` defaults to `None`, which sets no limit, instead of 100,000. A `trotter_error_budgeted` Plan whose nodes need more steps is no longer refused, because its SELECT tables store one angle row per distinct repetition block and are checked against `max_bytes` and `max_select_work`.

    Building the SELECT circuit of such a Plan checks the circuit's instruction storage against `max_bytes` before the first repetition is appended. A branch-controlled SELECT is checked against `max_bytes` before its first branch is built, because Qiskit's control unrolls each whole branch with all its repetitions.

    Before the quantum `selected_grid` reference decomposes a product-formula branch, it counts 1024 bytes against `max_bytes` for each gate of its upper bound on the branch's gates, instead of 128, because Qiskit holds four copies of the gates during the decomposition.

    The Richardson and PTSC sampled-pair recipes find their least sufficient step count without a limit. A set limit that a node exceeds is refused with the step count the node needs.

- These limits default to `None`, which sets no limit:
    - `max_node_evaluations` of `LCHSVerification` and `LCHSRefinement`, instead of 4096
    - `LCHSVerification.max_pf_operations`, instead of 100,000
    - `LCHSRefinement.max_steps`, instead of 100,000

    The `max_bytes` of `LCHSVerification` and `LCHSRefinement` defaults to `None`, the physical memory, instead of 10 GB. A `"selected_grid"` reference or a `"fixed_pf"` refinement of a Plan with more than 4096 node evaluations therefore runs without explicit limits. The new defaults change the content hashes of these options, so facts from options of the earlier version do not answer the new options.

- For a dense Hermitian $A$, `LCHSRefinement` takes `||A||`, `||A + shift*I||` and `||H|| = 0` from the eigenvalues of $L$ computed at planning, for the Duhamel component and for `"spectral_norms"`, alone or together, without decomposing $A$ again. These `"spectral_norms"` values therefore come from the planned eigenvalues and can differ from the earlier singular values by rounding.

    For another dense $A$, `"spectral_norms"` computes `||A||` and `||A + shift*I||` from singular values on the original dimension and `||H||` from the eigenvalues of $H$, and the Duhamel component reuses `||A||`.

    The record counts eigenvalue computations as `spectral_eigvalsh_attempts` and `spectral_eigvalsh_completed`, and it counts the use of the planned eigenvalues as `planned_l_endpoint_norms`. It no longer has `duhamel_source_norms`, because the source norm is read from the source's stored norm.

- A positive LCHS error component below the binary64 range is reported as an upper bound of at least $2^{-1074}$ instead of as unknown, so it no longer makes `algorithmic_approximation` unknown. A component above the range remains unknown, and only an exactly zero factor gives zero.
- `nwqlib.algorithms.lchs.time_independent_terms` no longer has `generate_lchs_quadrature`. These inputs of `generate_lchs_product_formula_select_plan` come from fields of `nwqlib.algorithms.lchs.selection.select_dense(method, problem, backend=method.hamiltonian_evolution_backend)`:
    - the quadrature data from `quadrature`
    - the padded $L$ after its PSD shift from `dense.l_part`
    - the padded $H$ from `dense.h_part`

    `select_dense` computes them for a `LinearDynamics` problem as LCHS planning does, under the limits of the `LCHS` Method, and pads a dimension that is not a power of two with zeros.

- Dense LCHS planning and `cartesian_decomposition` take the smallest and largest eigenvalues of an exactly diagonal $L$ from its diagonal, as for a zero $L$, without an eigensolve or work counted against `max_spectral_work`. For an $A$ given with a real (integer or floating-point) dtype they come from the real symmetric $L$ instead of its complex form. The PSD shift, the norm of $L$ that sets the grid and the recorded smallest eigenvalue of such inputs can therefore change by rounding, and so can the grid and the content hashes of their Plans. Other dense $A$ keep one complex Hermitian eigenvalue solve.
- `decompose_state_to_mps` and `build_mps_circuit_state_preparation` default `max_svd_work` to `None`, which sets no limit, instead of 100,000,000. `nwqlib.subroutines.state_preparation.mps` no longer has `DEFAULT_MAX_SVD_WORK`. A `None` limit is passed through from `LCHS.max_svd_work` and `LCHSCoefficientPlan.decompose_mps` to the TT-SVD and the layered MPS construction.

    An explicit limit of `decompose_state_to_mps` is checked as before, against the dense-SVD work of the whole sweep before its first SVD. An explicit limit of `build_mps_circuit_state_preparation` or `LCHS.max_svd_work` bounds the sum of that sweep and the work of the circuit construction that the sweep's largest possible bond dimensions select, compared once before the first SVD. The two-qubit syntheses and the layered construction were each compared with the limit after the sweep, so a limit that accepted each of them separately can now refuse before any SVD.

- The `nodes`, `base_weights` and `coefficients` of `LCHSCoefficientPlan`, and the `nodes`, `base_weights` and `kernel_values` of `LCHSQuadraturePlan`, are read-only NumPy arrays (float64 nodes and weights, complex128 coefficients and kernel values) instead of tuples. A quadrature or kernel provider may still return sequences, which the plans convert. `LCHSKernelProvider` has an optional `coefficients` callable that evaluates the kernel at an array of k values. The built-in `near_optimal_eq7`, `cauchy_density` and `low_somma_f2` kernels provide it. A provider without it is evaluated node by node as before. The array evaluation of `near_optimal_eq7` and `low_somma_f2` can change coefficients by rounding, and the stored arrays change the content hashes of LCHS Plans.
- Automatic block encoding uses the banded construction for circulants within its roundoff window and includes the detected residual in `error_bound`. Exact readout, Pauli product-formula action, operator refinement and planning avoid repeated scalar work. QHD one-hot angle formation uses an a priori bound where its normal-range assumptions hold, so its reported bound and resource hash can change.

- The resource notebook's independent QLS CX formula includes the label exchange of the band encoding.
- The LCHS linear dynamics notebook estimates the no-photon probability of a decaying atom from sampled branch pairs.

### Formats

The shared archive formats are `nwqlib.run/24` and `nwqlib.result/17`. This version cannot load the `nwqlib.run/22` or `nwqlib.result/15` archives written by v1.0.3.post2. Keep v1.0.3.post2 available to read those archives or finish their pending runs, or replan and rerun with this version.

The method archives embedded for LCHS, QLS, QPE and ADAPT change as follows:

| Method | v1.0.3.post2 | v1.0.4 |
| --- | --- | --- |
| LCHS | `lchs/10` | `lchs/12` |
| QLS | `qls/7` | `qls/9` |
| QPE | `qpe/<estimator>/8` | `qpe/<estimator>/9` |
| ADAPT | `adapt/8` | `adapt/9` |

`qls/9` saves, among its other changes, `QLS.phase_residual_tolerance` and `QLSReconstruction.phase_tolerance`.

The ADAPT iteration state saved in Runs and in the data of ADAPT Results changes from `adapt_gcim/3` to `adapt_gcim/4`, which saves each record of the decision history as its own field. An ADAPT Run interrupted under v1.0.3.post2 is therefore finished with that version or replanned, and its saved Results are reanalyzed with that version.

`SubmissionRecord` schema 3 adds `terminal_without_result`. A saved Aer cache row records the estimate of its circuit.

The Plan and Result content hashes of existing LCHS configurations change, because the LCHS Method gains new fields with their defaults. The Plan and Result content hashes of QLS change with its Method and polynomial records, and those of QPE with its reconstruction record. Every other content hash, of Plans and of all other records, changes as well under the content-hash encoding of records, `nwqlib.record/2`, so a Plan made with v1.0.3.post2 is planned again to obtain its new hash. No function for reading the earlier hashes is kept.

Compare estimate numbers across versions, not estimate hashes. The longer `population` text of `adaptive_rounds` and `classical_work` changes the content ids of new `ResourceQuantity` and `WorkloadEstimate` records, and so of the records that embed them, such as a projection's `source_id` and `ConsumptionEvent.assessment_id` on a new Run. Their values and labels stay the same, and a saved record keeps its saved text. Saved `refresh_failure` text changes the content ids of the `SubmissionRecord` and `ExecutionTrace` that hold it. It does not change `Result.content_id`, although a saved Result's separate trace can contain that text, and on a completed submission it stays.

## v1.0.3.post2 (2026-10-25)

Relative to v1.0.3.post1, this release adds QFD, an eigenvalue method in a basis of time-evolved states, and new measurement, shot-allocation and basis-growth options for GCiM. It changes the default measurement of sampled ADAPT, the default pair preparation and quadratures of FixedGCIM and ADAPT, the default memory limit of the local simulator, the shared Run and Result archive formats and the saving of fermionic operators. It cannot load Run or Result archives written by v1.0.3.post1.

### QFD

`QFD` (`nwqlib.algorithms.QFD`) estimates the smallest eigenvalue of a Hermitian operator $A$ in the basis $V^{p}|\psi\rangle$ of integer powers $p$ of one fixed product-formula step $V$ applied to a reference state $|\psi\rangle$. It solves the Hamiltonian pencil of [Parrish and McMahon (2019)](https://arxiv.org/abs/1909.08925v1), Eqs. (5)–(8), with exact readout or with grouped shots. The measurement and the projected solve are those of FixedGCIM. You supply $A$, the reference, the time step and the powers.

By default $V$ is built from the Pauli terms of $A$, and `evolution="fermionic_blocks"` builds it from complete number-conserving fermionic blocks of a separate generator. `chemistry_evolution_terms` (in `nwqlib.algorithms.qfd`) builds such a generator from the integrals of `build_gcim_chemistry_problem` data. The [QFD guide](algorithms/qfd_guide.md) describes the workflow, its limits and what the result does not establish.

### GCiM measurement and its defaults

`PencilAcquisition`, passed as `acquisition=` to FixedGCIM, ADAPT and QFD, chooses how $H$ and $S$ are measured ([How matrix elements are obtained](algorithms/gcim_measurements.md#how-matrix-elements-are-obtained)). Its defaults change what an existing sampled script measures:

- Sampled ADAPT measures grouped joint states by default (`matrix_measurement="grouped"`), with one setting per qubit-wise commuting group and part, as FixedGCIM does. v1.0.3.post1 measured one Hadamard test per Pauli term and part. `PencilAcquisition(matrix_measurement="termwise", pair_preparation="controlled")` keeps that measurement as a comparison.
- `quadratures="auto"` measures only the real parts of the off-diagonal pairs when a proof from the stored inputs shows that $A$ and every state the method can prepare are real, and records the imaginary parts as exact zeros. Otherwise it measures both parts, which v1.0.3.post1 always did. Real-only measurement does not show that the imaginary parts are zero on a noisy device.
- `pair_preparation="prefix"` runs the blocks that both preparations of a pair begin with once without control and controls only the rest, with the same joint state. v1.0.3.post1 controlled both complete preparations of every pair, which `"controlled"` still does.

For ADAPT, `pair_preparation="vacuum_reference"` and `"vacuum_restore"` control only the reference preparation, when planning can show from the Pauli terms of every pool generator that its exponential maps the all-zero state to itself up to a phase. FixedGCIM and QFD refuse both values in quantum execution unless the Plan measures nothing.

### Shot allocation from a pilot stage

`sampling=PencilSampling(total_shots=..., pilot_fraction=...)` of FixedGCIM, ADAPT and QFD splits a shot budget into a uniform pilot stage and a main stage. The pilot pencil decides the shots per setting of the main stage. Only the main-stage measurements form the final $H$ and $S$. The pilot shots count toward the total, and `result.shot_allocation` records the decision ([Pilot and main shot allocation](algorithms/gcim_measurements.md#pilot-and-main-shot-allocation)). For ADAPT the two stages measure the basis that growth ended with, with a budget separate from the `shots=` of the growth. Without `sampling`, every setting gets `shots` shots, as before.

### ADAPT basis growth

`ADAPT(basis_growth=BoundedRitzGrowth(max_chain_length=L))` grows a basis of generator chains of at most $L$ generators, one chain per round, chosen by a score from the current Ritz pair. `basis_depth_limit` bounds the CX count of each chain ([Bounded Ritz growth](algorithms/gcim_adapt.md#bounded-ritz-growth)). This growth changes the trial space, so its energies are those of a different projected problem from the default growth. With shots, an extension is scored only when it passes an empirical eligibility rule on the sampled overlaps. Growth stops with `noise_inconclusive` when none of a round's extensions passes. The default growth, `basis_growth=None`, is unchanged.

### Circuit depth on IBM Runtime

`max_native_two_qubit_depth=D` of FixedGCIM, ADAPT and QFD refuses, before its submission, every circuit whose two-qubit depth after compilation for the device exceeds $D$ or is not qualified ([Native two-qubit depth](ibm.md#native-two-qubit-depth)). Only IBM Runtime computes this depth. IBM Runtime qualifies the depth only for counts circuits with dynamical decoupling and twirling off, under qiskit-ibm-runtime 0.49.0. With any other installed version a depth limit refuses every IBM circuit. After an upgrade of qiskit-ibm-runtime, the limit is therefore accepted again only once the re-check in [Maintenance](MAINTENANCE.md#dependency-follow-ups) has qualified the new version. The default `None` sets no limit.

### Other changes

- The default `ExecutionLimits.simulator_memory_mb` is 8192 MiB, raised from 1024. It is an upper limit that the memory needs of a local simulation are checked against.
- `ProjectedPencil.offset_free_eigenvalues` records the lowest one or two Ritz values before the identity coefficient is added back ([Read the result](algorithms/gcim_guide.md#inspect-numerical-diagnostics-and-error-bounds)).
- `nwqlib.estimate(plan)` of an ADAPT Plan, and of a FixedGCIM or QFD Plan with `sampling`, reports the counts that depend on the iteration or on the pilot as unavailable, with the reason that the new `Method.query_catalog_reason()` returns ([ADAPT queries](algorithms/gcim_guide.md#adapt-queries)).
- The shared archive now saves an ordered fermionic operator, such as one from `ingest_fermion`, in its own arrays. v1.0.3.post1 raised `ValueError` when an archive had to save one.
- The `coefficient_cutoff` documentation of `build_gcim_chemistry_problem` now states that OpenFermion's operator addition, which its Jordan–Wigner transform also uses, applies OpenFermion's own tolerance, in OpenFermion 1.8.1 deleting a term whose running coefficient has absolute value below 1e-8. A stored Pauli coefficient can therefore differ from the sum of its integral contributions by those deletions.
- The new example notebook `gcim_qfd_shallow_workflows` compares the measurement and basis options of GCiM and QFD on H2 and a stretched H4 chain and plans a 26-qubit model. The eigenvalue notebook adds QFD and the grouped and termwise finite-shot counts, and the resource notebook gives the real-only GCiM settings, shots and CX bound. The stored outputs of every example notebook come from this version, including the 8192 MiB memory default where a notebook prints it.

### Formats

The shared archive formats are `nwqlib.run/22` and `nwqlib.result/15`, and this release cannot load `nwqlib.run/21` or `nwqlib.result/14` archives written by v1.0.3.post1. Keep v1.0.3.post1 available to read those archives or finish their pending runs, or replan and rerun with this release. The Plan and Result content hashes of existing FixedGCIM and ADAPT configurations change, because their records gain the new fields with their defaults. No loading function for the earlier hashes is kept.

The method archives embedded in these files change from `fixed_gcim/6` to `fixed_gcim/7` for FixedGCIM and from `adapt/7` to `adapt/8` for ADAPT. The new QFD method archive uses `qfd/1`.

Package and citation source versions are `1.0.3.post2`.

## v1.0.3.post1 (2026-10-21)

Relative to v1.0.3, this maintenance release changes the test suite, the documentation, two extension interfaces, the shared Run and Result archive formats, the error for a missing compiler extra, the CX and rotation counts that follow Qiskit's gate definitions, QHD's projector choice at 7 qubits and the minimum Qiskit and qiskit-aer versions. It cannot load Run or Result archives written by v1.0.3. Default option values are unchanged.

The test suite holds 1,501 tests, against 3,259 in v1.0.3. It keeps the checks of computed quantities against independent references, the resource limits that refuse work before it starts, the normal save, load and resume paths, the checks against installed SDKs, the example notebooks and every test named by the mutation probes or by the documentation. Tests were removed when they were judged to check only message wording, printed text, internal records and helper calls, the rejection of misuse such as unknown options or edited saved files, or a case that another current test covers.

New tests follow a user's workflow through the public API:

- The Python examples on the README and documentation pages run as written. On 20 of these pages, the values the examples compute are compared with independent computations.
- The `nwqlib` command lists the registered Methods, reports the options each Method requires as its constructor does, and lists installed third-party Methods without importing them.
- LCHS and QLS solutions for a periodic stencil agree with the dense matrix exponential and linear solve within their stated error bounds. On Aer, a QLS solution scales with the magnitude, sign and phase of the right-hand side, and its physical scalars lie within their error bounds. A two-qubit Pauli operator `A` with a supplied `kappa` gives the same solution as its dense matrix, sampled indices follow the solution's distribution, and each accuracy setting in a comparison meets its own tolerance.
- A classical LCHS solution with a constant source lies within its refined error bound of the closed-form solution, and a sampled expectation value lies within its reported sampling radius.
- The `Solution` of a LinearSystem or LinearDynamics carries the Problem's unit, and its `NormSquared` carries the square of that unit. An Expectation's unit labels its normalized expectation, so a `QuadraticForm` output has an unspecified unit unless it declares one.
- QCELS estimates the H2 ground energy from a Pauli Hamiltonian with and without a constant offset. Lanczos keeps only the reachable directions when the requested Krylov dimension exceeds the subspace that the initial state generates. A saved sampled Lanczos result reanalyzes with its shot counts, and `scan` by requested shots and `logical_width` keeps both Plans of a shots-width trade-off in its nondominated set.

The LCHS guide states that `A` must be a dense matrix or a periodic stencil, and how to pass a SciPy sparse matrix or a Qiskit `SparsePauliOp` in dense form. The pages on comparing and ranking Plans state that ranking sampled Plans by width needs `ResourceContext(batch_schedule="serial")`. The Units section states that a unit-normalized StateVector is dimensionless for every Problem. The maintenance guide describes the documentation example check.

The documentation wording has been revised.

Two extension interfaces and the shared archive formats change:

- NWQLib passes `settings` to the Method's `prepare(plan, *, run, settings)` hook on every call. An override of that hook must therefore accept the keyword. In v1.0.3, NWQLib passed `settings` only for `"all"`, and the inherited `Method.prepare_all_refusal` refused `"all"` for an override without the keyword. The inherited `Method.prepare_all_refusal` now returns `None`, so a Method that cannot prepare every setting in advance overrides it, as [Adaptive Methods](algorithm_protocol.md#adaptive-methods) describes.
- The `prepares_from_templates` attribute of backend adapters and the `template_seed` fields of `NativePreparation` and `PreparedArtifact` are removed. No backend included with NWQLib set that attribute. An adapter that set it no longer receives the `construction_id`, `backend_context` and `template_seed` keyword arguments at `prepare` or `prepare_local`. These arguments have no replacement.
- Because preparation records change, the shared archive formats are `nwqlib.run/21` and `nwqlib.result/14`. This release cannot load earlier shared formats, including those written by v1.0.3. Keep the writer's NWQLib version available to read old results or finish pending runs, or replan and rerun with this release to create new archives. This also applies to Result and Run subfolders of QHD refinement and augmented-Lagrangian archives.

Without the `nwqec` extra, `compile_logical` raises `ModuleNotFoundError` with the install command before it starts its child process, and so does `estimate_physical` without the `qre` extra. In v1.0.3, the child process failed instead, and the error arrived as a `RuntimeError` that contained the child's traceback.

Every extra that installs Qiskit now requires Qiskit 2.6.0 or later, and the `aer` extra also requires qiskit-aer 0.18.0 or later. Upgrade with the extras you use, for example `python -m pip install -U "nwqlib[aer]"`, so that pip also upgrades Qiskit and qiskit-aer. With older Qiskit or qiskit-aer releases installed, the counts described below do not match the installed synthesis, and exact Aer readouts list "unchecked qiskit-aer version". The validated environment in `docs/ENVIRONMENT_LOCK.txt` changes only these two packages.

Without ancillas, Qiskit 2.6.0 synthesizes a multi-controlled X gate with 5 to 32 controls, and a multi-controlled phase gate with 5 or more controls, by the construction of [da Silva and Park (2022)](https://doi.org/10.1103/PhysRevA.106.042602), with $4k^2 - 4k + 2$ CX for $k$ controls. Qiskit 2.5.2 used more CX for these gates, for example 2,328 instead of 1,522 for an X gate with 20 controls. NWQLib's resource counts of the circuits that Qiskit builds follow the new definitions:

- The CX table of multi-controlled X gates, `MCX_CX_BY_CONTROLS`, has the new counts for 5 to 32 controls. The QLS CX estimates of projector flips and of the `Q_b'` and `A_t` predicates read it, and so do the LCHS SELECT bounds.
- The LCHS CX bounds count the CX of controlled phases and controlled U gates by the new definitions. The projector flip of a QSP pass with $k$ block ancillas, controlled on its parity qubit, costs $36k^2 - 34k + 20$ CX from $k = 5$. For example, it costs 750 at $k = 5$ against 746 with Qiskit 2.5.2, and 35,796 against 65,768 at $k = 32$.
- QHD's structured number projector uses Qiskit's multi-controlled phase from 7 qubits instead of from 8 qubits. At 7 qubits it costs 122 CX against 126 for the phase diagonal. Its CX and rotation counts follow the new construction. At 8 qubits it costs 170 CX against 220 with Qiskit 2.5.2, and for a generic angle it has 135 arbitrary rotations against 147 and 44 exact T gates against 116.

Qiskit 2.6.0 also corrects the global phase that the two-qubit peephole optimization of optimization levels 2 and 3 changed by pi for some CX patterns. The example notebooks were executed again with Qiskit 2.6.0 and qiskit-aer 0.18.0.

The probability windows of exact Aer readouts name qiskit-aer 0.18.0 as the checked release. Its statevector, fusion and gate-matrix sources are those of 0.17.2, so the windows themselves are unchanged.

On Linux, qiskit-aer 0.18.0 and PySCF bundle different builds of the OpenMP runtime. A Python process that loads both can fail when it loads the second, with "cannot allocate memory in static TLS block". On the Ubuntu 24.04 hosts of NWQLib's CI, such a process failed with qiskit-aer 0.18.0 and ran with qiskit-aer 0.17.2.

A process that uses the `aer` and `chemistry` extras together on Linux, such as the eigenvalue notebook, should therefore start with the OpenMP runtime of PySCF preloaded, as [Dependency issues](dependency_issues.md#openmp-runtime-with-pyscf-on-linux) describes.

Package and citation source versions are `1.0.3.post1`, with the project concept DOI.

## v1.0.3 (2026-10-19)

Relative to v1.0.2, this release includes the mathematical and planning updates first published in `1.0.2.post1` and the complete BSD-2-Clause license with the PNNL/DOE disclaimer.

### License and distribution

The root `LICENSE` contains the Battelle copyright notice, the two BSD redistribution conditions, and the PNNL/DOE disclaimer. Source and wheel distributions carry this file unchanged. The publishing workflow compares the packaged license with the repository file byte for byte before uploading to PyPI. Zenodo metadata uses the explicit `bsd-2-clause` license identifier.

### Mathematical and planning changes

- Periodic LCHS uses a Strang error coefficient derived for the order in which its circuit applies the operators. When steps are selected from a synthesis tolerance, pure diffusion on one or two system qubits selects one step with zero ideal product-formula synthesis error. Other error components, including quadrature and execution, remain separate.
- The `relaxed_prefix` Pauli bound uses weighted anticommutation degrees to tighten the previous suffix relaxation. The work and memory it counts against the limits include the additional degree passes and contraction work. A plan close to `max_work` or `max_bytes` can therefore be refused where v1.0.2 accepted it.
- The normalized-expectation error bound changes from $4w\delta/r$ to the sharp $2w\delta/r$, where $r$ is the norm of the computed physical vector, $\delta < r$ is its complete error budget, and $w$ bounds the observable norm. Scaled evaluation avoids intermediate overflow and false zero from underflow. An unrepresentable positive bound is reported as unavailable error evidence.
- Jacobi–Anger selection uses a tighter real-argument Bessel remainder and chooses the smallest usable polynomial degree within its finite search horizon. Ties select the smaller computed complete tail, then the earlier terminal. The search examines at most 202 terminals. A lower degree can have a larger reported tail. When the only passing candidates have an analytic remainder that underflows to zero, the polynomial remains available with unknown tail evidence. Phase fitting is unchanged.
- Five default planning limits increase as shown below. Independent byte and execution limits still apply, so passing the planning checks does not establish that a plan can be executed.

| Planning limit | v1.0.2 | v1.0.3 |
| --- | ---: | ---: |
| `AdmissionLimits.max_definitions` | 16,384 | 1,000,000 |
| `FixedGCIM.max_admission_steps` | 1,000,000 | 10,000,000 |
| `LCHS.max_select_work` | 100,000,000 | 1,000,000,000 |
| `LCHS.max_dense_select_slots` | 256 | 4,096 |
| `LCHSRefinement.max_structural_work` | 100,000,000 | 1,000,000,000 |

### Documentation and compatibility

The QHD documentation scopes the pre-expansion term-count bound to constants, symbols, addition, multiplication and nonnegative integer powers. General SymPy rewriting work and storage are outside that bound. The mathematics and algorithm guides clarify the distinction between component bounds and total error. The LCHS introduction and resource-estimation notebooks have updated outputs.

Saved-format labels are unchanged from v1.0.2. Loading saved construction data preserves the choices recorded in it. Replanning can change step counts, polynomial degrees, Pauli-triangle bound variants (`bound_variant`) and content hashes. Reanalyzing saved LCHS observations uses the factor-2 normalized-expectation bound. Scalar error propagation and Bessel-tail evaluation use ordinary floating-point rounding.

## v1.0.2.post1 (2026-10-08)

Relative to v1.0.2, this maintenance release tightens sufficient error bounds, improves scalar range handling and raises five planning limits. Saved format labels are unchanged. Replanning can select different step counts, polynomial degrees, Pauli-triangle bound variants (`bound_variant`) and content hashes. Loading saved construction data preserves the choices recorded in it.

- Periodic LCHS uses the matching-operator Strang coefficient for the factor order that its circuit applies. Pure diffusion on one or two system qubits has zero ideal product-formula synthesis error and selects one step. For larger grids its coefficient is no larger than the previous norm-cubed bound. It bounds the weighted finite-branch synthesis component. Kernel, quadrature, angle and execution components need their own error evidence.
- The pair-only `relaxed_prefix` Pauli bound uses weighted anticommutation degrees to limit nested mass. It encloses the full Pauli-triangle expression and is no larger than the previous suffix relaxation. The work and live storage it counts against the limits include the added degree passes and pair contraction. Because the relaxed count includes its degree passes, a configuration near `max_work` or `max_bytes` that v1.0.2 planned with `relaxed_prefix` can be refused. The full triangle expression can still exceed the actual evolution error.
- The normalized-expectation error bound uses the sharp factor $2w\delta/r$, for a complete supplied physical-vector budget $\delta < r$ and an observable norm bound $w$. Scale composition prevents avoidable intermediate overflow and false zero from underflow. A positive result outside the representable range has unavailable error evidence. This scalar propagation uses ordinary floating-point rounding, and unknown input components remain unknown. A new analysis of saved LCHS observations uses the factor-2 normalized-expectation bound.
- Jacobi–Anger selection uses a real-argument Bessel remainder and chooses the smallest usable degree within its existing finite horizon, then the smallest computed complete tail and the earliest terminal. The search examines at most 202 terminals. A lower degree can have a larger reported tail. Tail evaluation assumes ordinary floating-point rounding. If a selected polynomial's tail certificate is unrepresentable, the polynomial remains available with unknown tail evidence. Phase fitting and its convergence scope are unchanged.
- `AdmissionLimits.max_definitions` increases from 16,384 to 1,000,000, `FixedGCIM.max_admission_steps` from 1,000,000 to 10,000,000, `LCHS.max_select_work` from 100,000,000 to 1,000,000,000, `LCHS.max_dense_select_slots` from 256 to 4,096, and `LCHSRefinement.max_structural_work` from 100,000,000 to 1,000,000,000. Corresponding helper defaults agree. These limits allow more declarations, checking work, SELECT slots or counted construction work. Independent byte, native and execution limits still apply, and a planning count does not establish feasible execution.
- QHD's pre-expansion estimate is described as a nominal polynomial-skeleton charge. Its term-count proof covers constants, symbols, addition, multiplication and nonnegative integer powers. General SymPy rewriting, coefficient storage, symbolic temporaries and `Sum`/`Product` range work remain outside that proof. The symbolic decomposition and its scientific semantics are unchanged.
- Mathematical and algorithm documentation distinguishes:
    - quadrature-component looseness from total finite-action error,
    - a hypothetical shot-based Gram cutoff from sampled data,
    - Low–Somma node count from coefficient mass and postselection probability.

Package and citation source versions are `1.0.2.post1`, with the project concept DOI.

## v1.0.2 (2026-10-07)

Relative to v1.0.1.post1, this release simplifies the library's internals, rewrites its documentation, and changes ten saved formats and the public names, arguments, fields and keys listed below.

### Saved data

- The saved formats are `qls/7`, `qpe/<estimator>/8`, `lchs/10`, `expectation/6`, `fixed_gcim/6`, `adapt/7`, `lanczos/7`, `qhd/8`, `nwqlib.run/20` and `nwqlib.result/13`. This release cannot load archives written under the earlier labels of these formats. The format labels of QHD refinement and augmented-Lagrangian directories are unchanged, but loading or resuming such a directory written by an earlier release is refused where it opens a nested Run or Result saved under an earlier label. A Program, evidence options, a `QasmWriteReceipt`, an `IonQBackend` configuration, a profile or a forecast saved as standalone JSON by an earlier release is refused by record validation. Keep the writer's NWQLib version available to read old results or finish pending runs, or replan and rerun with this release to create new archives.

### Workflow and execution

- `load_run` no longer requires `backend`. When it is omitted or `None`, `load_run` reopens a classical Run and a Run on the default `AerBackend()`. A Run saved with any other backend still needs that backend. A backend that does not match the saved configuration is refused with a message that names the saved configuration and what to pass.
- `ObservationChunk` has no `readout()`. Read `chunk.observation`.
- `nwqlib.execution.prepare_experiment` no longer takes `reduction_allowance`. An extension sets the work allowance of its reductions through its Method's `reduction_allowance` hook.
- `python -m nwqlib.cli` no longer runs the command line. Use `python -m nwqlib` or the `nwqlib` console script.
- `check-method` and `check_method` no longer write a wrong Result into a temporary saved archive to show that it is refused. They still run the in-memory wrong-answer check and the save-and-load round trip.
- `third_party_registrations()` no longer takes `entries=`. It discovers the installed entry points as before.
- `ReducerOutput` no longer takes `index_width` and has no `payload_bytes`, and `nwqlib.core.planning.point_array_reservation` is removed. These have no replacement. Registered reducers make JSON values available, sized by dtype and shape.
- `Measure` has no `basis` field. Measurements are in the computational basis, and a basis change is a preceding block. A Plan whose Program contains a `Measure` therefore has a different `content_id` from the same Plan built by v1.0.1.post1.
- `ProjectedVerificationOptions`, `EnergyShiftOptions` and `NumberSectorOptions` no longer take `source`. Each class fixes its own source, so these options have different `content_id` values from those of v1.0.1.post1.

### QASM export and import

- `materialize_qasm3_file` refuses a `QasmWriteReceipt` whose `construction_id` differs from the construction's `content_id`, before it opens the file. The message names both content hashes and asks for the `QasmWriteReceipt` that the writer returned for this construction.
- `QasmMaterializationBudget` no longer takes `required_max_native_bytes` or `required_max_peak_rss`, whose only accepted value was `None`. `QasmMaterialization` and `QasmWriteReceipt` no longer have `native_bytes` or `peak_rss`, which were always `None`. The importer reports no memory bound.

### Eigenvalues and phases (QPE, Lanczos, GCiM)

- Classical QPE Plans no longer repeat the work and byte allowance of their classical routine as `numerical_work` and `numerical_payload` in `plan.reconstruction`. Read `numerical_work` from `plan.construction.kernels[0].invocation_work` and `numerical_payload` from `plan.construction.kernels[0].workspace[0].bytes`. A quantum QPE Plan has no entry in `plan.construction.kernels` and recorded 0 in both fields.
- A supplied initial state that `ADAPT`, `Lanczos` or `FixedGCIM` pads to a power-of-two dimension now needs `max_bytes` of at least 64 bytes per padded entry, plus the supplied state's stored size, plus 65,536 bytes. Previously it needed 32 bytes per padded entry. At the default 10 GB limit, only supplied states with more than $2^{26}$ entries are affected, and only `ADAPT` in classical execution pads a supplied state at that size.
- The refusal of a saved or reloaded `FixedGCIM` pencil whose overlap filter does not match its selected observations now reads "pencil overlap filter differs from its selected observations", in place of "pencil sampling policy differs from its selected observations".

### Linear systems (QLS)

- QLS Plans no longer store `encoding_id`, `preparation_id` and `encoding_operator` in `plan.reconstruction`. A quantum Plan names its selected encoding and preparation in `plan.construction.selections`, and a classical Plan's encoding follows from `plan.problem` and `plan.method`.
- QLS work records (`plan.reconstruction.work`) no longer list `matrix_products`, which was always 0, in classical and quantum Plans alike. A classical QLS Result's `applications[0].arguments` no longer include it either.
- A Plan in which the Method selects the block encoding, as quantum QLS does by default, now has the same `content_id` whenever it is built from the same inputs, in any process. An encoding that you wrap with `select_block_encoding` gets a new random label at each call, so Plans built from separate calls have different `content_id` values.

### Linear dynamics (LCHS)

- `nwqlib.algorithms.lchs` no longer exports `resolve_hamiltonian_evolution_backend` or `LCHS_HAMILTONIAN_EVOLUTION_IMPLEMENTATIONS`. The `LCHS.hamiltonian_evolution_backend` field chooses the backend of each branch (`"dense_exact"`, `"trotter"`, `"trotter_error_budgeted"` or `"qsp_block_encoding"`), as its description states.
- `LCHSAnalysis` no longer has the `references` field, which was always `"not_run"`. Reference checks are explicit verification calls.
- `LCHSCoefficientPlan.record()` no longer returns `lchs_kernel_quadrature_compatibility` or `lchs_kernel_quadrature_certificate_status`. Read the certificate status from `solution_error_certificate_status`. The compatibility key recorded only that an allowed provider combination was selected and has no replacement.
- `LCHSQuadraturePlan` and `LCHSQuadratureData` no longer have `effective_range_k`, which equaled `range_k` for every built-in quadrature rule, and `lchs_quadrature_summary` no longer returns the matching `effective_K` key. Read `range_k`, or the summary's `K` key.
- `LCHSProductFormulaSelectPlan` no longer has `max_step_count`. Read `repetitions`, which holds the same value.
- `generate_lchs_product_formula_select_plan` takes the quadrature data as `quadrature=` in place of `matrix=` and `_quadrature_plan=`. Build that data with `generate_lchs_quadrature(matrix=..., final_time=..., method=...)`. The function still refuses a dimension that is not a power of two.
- `nwqlib.algorithms.lchs.time_independent_common` no longer exports `complex_to_dict` or `is_power_of_two`. They have no public replacement.
- The refusal of LCHS exact-readout work gives the requested work, the limit and the minimum sufficient `LCHS.max_readout_work`, without the clauses about planning units and completed reduction units.

### Optimization (QHD)

- QHD archives preserve unevaluated SymPy `Sum` expressions through Result loading and refinement or augmented-Lagrangian continuation.
- `solve_augmented_lagrangian`, `plan_augmented_lagrangian`, `refine_box`, `constrained_grid_minimum` and the `ConstrainedQHDResult` constructor no longer raise a dedicated `TypeError` for an argument of the wrong type. Such an argument now fails where the layer first uses it, typically with an `AttributeError` that names the missing attribute. `refine_box` still raises `TypeError` for a problem that is not an `Optimization`.
- The description of `QHDVerification.max_bytes` states that, for observed counts or probabilities without a kept state, the bytes that `grid_minimum` counts against the limit omit histogram construction or loading, decoding and passing-weight storage at every readout width. This limit therefore does not bound the `minimum_success_mass` step.

### Subroutines

- The undocumented functions `nwqlib.subroutines.lcu.lcu_preparation_implementation_metadata` and `nwqlib.subroutines.block_encoding.block_encoding_implementation_metadata` are removed. Every block encoding records its selected implementation under `BlockEncoding.metadata["implementation_metadata"]`, and every LCU circuit under `LCUCircuit.preparation_metadata["implementation_metadata"]`. The registries `BLOCK_ENCODING_IMPLEMENTATIONS` and `LCU_PREPARATION_IMPLEMENTATIONS` list each selectable implementation's record.
- `coefficient_arithmetic` is removed from `TrotterStepSelection` (its attribute and `to_dict()` key), from QPE reconstructions and from LCHS Trotter node records. NWQLib evaluates the coefficient one way, which the records' descriptions now state. `bound_variant` identifies the enclosed expression, and QPE reconstructions keep the exact coefficient in `bound_coefficient`.
- `nwqlib.subroutines.trotterization.trotter_error_bound` is removed. Call `evaluate_trotter_bound(hamiltonian, time=t, steps=1, order=o)`, which returns the same bound under the same limits.
- Banded block encodings no longer repeat the band offsets as `metadata["band_offsets"]` or set `metadata["toeplitz"]`, which was always `True` and has no replacement. Read the offsets from `metadata["band_specification"]["offsets"]`.
- `resolve_number_projector_lowering` is removed from `nwqlib.subroutines.hamiltonian_evolution.pauli_evolution`. Call `structured_number_projector_provider(support_size)` from the same module, which returns the provider record that the removed function wrapped, with its CX count under `"cx"`. `wrapped_projector_phase` in the same module takes the angle alone and keeps no cache. `wrapped_phase_workspace_bytes` and `WRAPPED_PHASE_CACHE_ENTRIES` are removed with that cache.
- `nwqlib.subroutines.qsp.evolution` no longer exports `_reflection_about_ancilla_zero`, the reflection $I - 2|0\rangle\langle 0|$ on the ancilla register. It has no public replacement. `nwqlib.blocks.select_zero_reflection` builds the reflection of the opposite sign, $2|0\rangle\langle 0| - I$.

### Backends, device profiles and forecasts

- Resource forecasts compare by their declared fields, so saving and loading a `PlanEstimate` preserves equality regardless of cached lookups. `PlanEstimate` and `AssessmentContext` also allow the other object's equality comparison when its type differs.
- `IonQBackend` no longer takes `debiasing`. Requests are sent with debiasing disabled, as before.
- `TimeModel` and `TimePrediction` no longer have `form`. The model is the linear model that its coefficients, scope, domain and uncertainty describe.

### Documentation and examples

- The guides, the API reference and the docstrings are rewritten to describe the behavior of this release, and the API reference renders the records it names.
- The `resource_estimation_at_scale` notebook is regenerated and executed with this release.

Package and citation versions are synchronized at `1.0.2`.

## v1.0.1.post1 (2026-10-04)

This release simplifies validation and saved-data loading, and removes forwarding APIs and their supporting code.

- This release removes saved-record hash verification, unused ADAPT compiler hashes, QASM file digests and separate QPE/QLS Program checks. QHD loading compares the restored expressions directly with their saved descriptions.
- QASM import applies construction work limits to unchanged output from the same writer call and checks the file's actual size before reading.
- Use `plan.to_record()` in place of `ArchiveFiles.write_plan`, and `run.artifacts.get(manifest)` in place of `Run.hydrate`. `read_report` returns the saved metadata without the `metadata_validation` entry.
- `nwqlib.backends.capability_set`, `require_backend_capabilities` and `BackendTarget.missing_capabilities` are removed. Use a tuple of capabilities when constructing a target. To find missing capabilities, use `frozenset(required) - frozenset(target.capabilities or ())`. The adapter still checks the instructions and readout it can execute.
- `QasmWriteReceipt.digest` and `QasmPrefix.digest` are removed. `bytes_written` measures size, not the content hash. Remove the `digest` key from a `QasmWriteReceipt` saved separately as JSON before calling `QasmWriteReceipt.model_validate`.
- The shared archive formats are `nwqlib.run/19` and `nwqlib.result/12`. This release cannot load earlier shared formats, including those written by v1.0.1. Keep the writer's NWQLib version available to read old results or finish pending runs, or replan and rerun with this release to create new archives. This also applies to Result and Run subfolders of QHD refinement and augmented-Lagrangian archives. Package and citation versions are synchronized at `1.0.1.post1`.

## v1.0.1 (2026-10-03)

This release simplifies tests and the validation code they support. It removes 107 collected test cases while keeping independent checks of numerical results, resource limits and normal save, load and resume workflows.

- QLS uses the shared Program validation. Preparation and Qiskit circuit construction check their own work limits before any circuit is built, without a separate planning-time simulation of those checks.
- Several entry points stop explicitly rejecting incorrect shots types, unknown LCHS provider parameters, unknown analysis settings and unsupported chemistry reference names. Use the argument names and types listed in each Method's guide.
- GCiM analysis, Pauli grouping, the Pauli commutation tables of QPE, Trotter bounds and periodic LCHS stop computing additional bounds solely to recommend exact retry limits. Their work and memory checks remain in place.
- Result and Run loaders restore the current saved data with fewer repeated consistency checks. Save-time scientific associations, current format and array-layout checks, explicit Method selection and path restrictions continue to apply. Metadata reports expose the Result's association with its observations as `metadata_validation["result_observation_association"]`.
- The standalone analytical reference case, its test data and its CI checks are removed. Its independent Lanczos moments and projected pencil are checked through the library's own readout and reconstruction functions.
- QPE sampling tests compare directly with an independently known eigenvalue. Controlled-gate cost tests share circuit construction while checking the distinct gate costs. Other tests drop fixed strategy choices, duplicate cases, exact SDK-version assertions and diagnostics for obvious input misuse. Helpers and documentation used only by those tests are removed with them.

## v1.0.0.post3 (2026-10-02)

Counts-based QHD box refinement and augmented-Lagrangian runs with refinement now include lower bounds on the selected region mass in `print(result)` and `result.report()`. The default 95% confidence covers the configured run. The mass is conditional on valid decoding of the level's backend-sampled distribution. The report compares Hoeffding and one-sided Clopper–Pearson bounds after allocating half the failure budget to each method.

`BoxRefinementResult.report()` now defaults to `failure_probability=0.05`, and `ConstrainedQHDResult.report()` accepts the same parameter. Pass `None` to omit the statistical report. Each completed level records `region_axis_counts` and `region_count`.

The outer archive formats are `qhd.refinement/4` and `qhd.constrained/4`, and the formats of the outer record of a run directory (`controller.json`) are `qhd.refinement_run/6` and `qhd.constrained_run/5`. Earlier outer formats cannot be loaded or resumed by this release.

## v1.0.0.post2 (2026-10-01)

This release changes documentation, one error message and repository settings. Code that runs with v1.0.0.post1 runs unchanged, with the same results.

- The documentation is reorganized by reader, and old page addresses still work.
- The API reference is rewritten, with a summary, parameters and examples for its entries.
- The descriptions in the configuration schemas that `nwqlib options` prints have changed.
- The example notebooks use the documentation's terms, and their outputs come from a new run.
- The import error of `lcu_state_preparation="mps_circuit"` gives the install command of `scikit_tt`, which is not on PyPI.
- The CI, Full CI, Mutation Probes and Nexus Offline Qualification workflows give their `GITHUB_TOKEN` read-only access to the repository contents.
- Two test assertions that failed on Python 3.14 are removed. Both checked deeply nested JSON in a hand-edited `result.json`.

## v1.0.0.post1 (2026-09-30)

The README is rewritten for the PyPI page. Nothing else changed.

## v1.0.0 (2026-09-30)

NWQLib applies quantum algorithms to scientific inputs and returns the computed quantities with their methods, resources and error evidence. This is the first public release. The pages linked below hold the details.

**Algorithms**

- Linear systems: [QLS](algorithms/qls.md) with the QSVT inverse polynomial and the Dalzell kernel shortcut.
- Linear dynamics: [LCHS](algorithms/lchs.md) with the An–Childs–Lin, Cauchy and Low–Somma kernels on product-formula and QSP block-encoding evolution backends.
- Eigenvalues and phases: [Chebyshev Lanczos](algorithms/lanczos.md), [GCiM with `FixedGCIM` and `ADAPT`](algorithms/gcim.md), and [QPE](algorithms/qpe.md) with QCELS, RWPE, SPE and RFE.
- Expectation values of finite Pauli sums: [Expectation](algorithms/expectation.md).
- Optimization over a box: [QHD](algorithms/qhd.md) in one-hot and binary encodings, with box refinement and an augmented-Lagrangian method for equality and inequality constraints.

**Subroutines** ([API](api/index.md)): block encodings, LCU, QSP and QSVT phase selection, coherent QPE, Hamiltonian evolution, Trotterization with error budgets and Pauli commutation tables, state preparation including matrix product states, fermionic pools, and Pauli decomposition.

**End to end**

- One workflow for every method: `plan` selects the construction, `estimate` and `compare` give its resource counts before any circuit is built, `solve` runs it, and `prepare` and `submit` run it as a Run that can be saved, reopened and continued ([Plan, compare and solve](scientist.md), [Run on a backend](prepared_execution.md), [Continue an interrupted run](run_archives.md)).
- Resource estimates come from the gate-count formulas of the selected construction, are checked against compiled circuits at small size, and extend to sizes no simulator holds ([Estimate resources](resources.md)).
- Every limit on work, memory and stored data is checked before the work starts, and a refusal names the parameter and the amount ([Supply inputs](inputs.md)).
- Results carry their error evidence and references. Saved Results and Runs reload without planning or measuring again, a reopened Run can continue its unfinished work, and `result.analyze` reanalyzes the saved observations with new settings without new measurements ([Save, load and reanalyze results](saved_evidence.md), [Check accuracy and verify a result](verification.md)).
- Backends: local Aer, NWQ-Sim with Slurm submission, IBM Runtime, IonQ, Quantinuum Nexus, and QASM export ([Choose a backend](backends.md)). A command line lists the methods and prints their cards ([Use the command line](cli.md)).

**Documentation**: a [quickstart](quickstart.md), the user guides, one guide per algorithm with its source map from code to paper equations, the [mathematics page](mathematics.md) with the proofs and resource formulas, the backend guides, the [API reference](api/index.md), and the development pages from the [contribution policy](FRAMEWORK.md) to the [code tour](CODE_TOUR.md) and the [engineering constants](ENGINEERING_CONSTANTS.md).

**Examples** ([overview](examples.md)): eight executed notebooks. Four introductions cover a linear system, linear dynamics, eigenvalues and optimization. Three paper-derived studies cover collision relaxation with QLS, heat flow with a boundary penalty with LCHS, and constrained optimization with QHD. One notebook plans five problems at 80 to 100 qubits and estimates their resources without simulating a circuit.

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- da Silva, A. J., & Park, D. K. (2022). Linear-depth quantum circuits for multiqubit controlled gates. Physical Review A, 106(4), 042602. [doi:10.1103/PhysRevA.106.042602](https://doi.org/10.1103/PhysRevA.106.042602)
- Parrish, R. M., & McMahon, P. L. (2019). Quantum Filter Diagonalization: Quantum Eigendecomposition without Full Quantum Phase Estimation. [arXiv:1909.08925v1](https://arxiv.org/abs/1909.08925v1)
- Sünderhauf, C., Campbell, E., & Camps, J. (2024). Block-encoding structured matrices for data input in quantum computing. Quantum, 8, 1226. [arXiv:2302.10949v2](https://arxiv.org/abs/2302.10949v2) [doi:10.22331/q-2024-01-11-1226](https://doi.org/10.22331/q-2024-01-11-1226)
- Zheng, M., Peng, B., Li, A., Yang, X., & Kowalski, K. (2024). Unleashed from constrained optimization: quantum computing for quantum chemistry employing generator coordinate inspired method. npj Quantum Information, 10, 127. [arXiv:2312.07691v3](https://arxiv.org/abs/2312.07691v3) [doi:10.1038/s41534-024-00916-8](https://doi.org/10.1038/s41534-024-00916-8)
