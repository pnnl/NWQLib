# Saved Runs, Results and reports

A [Run](../glossary.md#run) folder records work that may still be pending. A [Result](../glossary.md#result) folder captures one analysis and the data it used. When changing a writer, check the matching reader and the [order of writes](execution.md#write-order-and-crash-windows). A reader must be able to recover the last committed work without submitting it again.

## Report reader limits {#report-reader-limits}

### Method discovery in the CLI and in Python

A missing or ambiguous registration raises an error, and discovery does not fall back to another registration. Discovery of the built-in Methods reads the same configuration as the Python exports. In Python, discovery returns the immutable registration records themselves, and a compact display does not replace them with strings.

### Saved report reader

`report PATH` reads `result.json` through the archive JSON reader, checks the shared format and prints the saved metadata. The observations were joined to their preparation records and attempts when the Result was saved. Arrays, native circuits and caches of the iteration code are not loaded.

## Saved run mechanics {#saved-run-mechanics}

### QHD constrained-run directories

With `solve_augmented_lagrangian(..., directory=path)`, every inner Run of the augmented-Lagrangian layer is created with `prepare(..., directory=...)` under `iterations/<k>/run/`, or `iterations/<k>/levels/<z>/run/` with refinement, and has its own run log ([Continue an interrupted run](../run_archives.md)). The directory also holds `problem.pickle` and the outer record `controller.json`, which stores the arguments of the run, the configuration of the backend of every inner Run and the rounds and levels that have completed.

A noisy Aer backend's model is saved once as `noise-model.json`, in the form that `run.save` uses ([Aer](../aer.md#noise)). After each completed round or level, and once more when the run ends, the layer writes the new outer record to a temporary file and renames it over the previous one, so an interruption leaves one of the two complete records.

The outer record repeats no observation of the Runs, and its size grows linearly with the completed rounds and levels. It is rewritten after each of them, so the bytes written over a run grow with the square of their number, while the directory keeps one copy. The per-level `tables.json` files contain generated table-stage data. Their total saved size is the sum of their UTF-8 file lengths and grows with the number of saved levels and their table sizes. They belong to the outer layer and are not counted against the inner Runs' `max_data_bytes`. Their save and load memory is checked against the level Method's `max_bytes`.

In a refinement run directory of `refine_box(..., directory=path)`, each level also writes its table-stage data once as `levels/<z>/tables.json`, which holds the search model's unscaled support tables, their evaluation count and, when it is rational, the refinement's constant C. A resumed level in progress reads these tables instead of evaluating them again, and the refinement takes C from the first level's file. Saving and loading a level file are checked against the level's `QHD.max_bytes`, with the earlier levels' Results counted as live data.

`resume_augmented_lagrangian(path, backend=...)` reads the constraint preprocessing and the check counts that the first call saved in `controller.json` and does not evaluate the setup's support tables and summand scans again. `resume_augmented_lagrangian` then binds the model saved in the directory, with its errors and basis gates, to its own copy of that backend for the Runs it creates, as `load_run` binds a Run's saved model for the reopened Run. Every round is therefore lowered to the Aer target of the original Runs. `resume_augmented_lagrangian` reads the files that the layer wrote as they are, including the saved preprocessing and check counts, which it does not recompute, and does not detect an edit.

### LCHS route names and records

The four route fields of `LCHS` (`ham_evo`, `init_prep`, `lcu_prep` and `estimator`) accept a route name or the record of that route's options (`src/nwqlib/algorithms/lchs/route_options.py`). Method validation replaces a name that has a record by the record with default options before the content hash is computed (`LCHS._route` in `src/nwqlib/algorithms/lchs/method.py`), so `"trotter"` and `Trotter()` give one Method, one content hash and one saved form. A saved record carries its fixed `kind` field, which selects the record type when the Method is loaded. Names without options, such as `"auto"` and `"direct"`, are saved as names.

### ADAPT reanalysis of saved observations {#adapt-reanalysis-of-saved-chunks}

During reanalysis, ADAPT checks each saved observation against its query. The `Plan` keeps only its most recent resolution, so a forward pass over Q distinct queries normally resolves Q points again, even when a query supplies several adjacent observations. Saving a quantum Result also derives the query constructions needed to check its saved data. These passes use the data already collected and do not run the quantum circuits again.

The matrix stage validates each original query before assembly and passes one current matrix to projection. That temporary matrix is released after use and is not saved as another history, and restoring an interrupted projection rebuilds it from the original observations. Mutable Qiskit `Gate` definitions stay in the private Run cache for continuation and are excluded from public Result data.

## Saved formats {#saved-formats}

### Checks at save, load, analysis and first read {#checks-at-save-load-analysis-and-first-read}

These checks of saved Results and Runs add to the checks that [Saved folders are read-only](../saved_evidence.md#saved-folders-are-read-only) lists for every load.

| Check | When |
| --- | --- |
| The Method's archive hook reconstructs its selected inputs and saved computation data. For example, LCHS (linear combination of Hamiltonian simulation) restores its selected `LCHSData` parameters, PREP tensors and periodic Strang payload ([LCHS guide](../algorithms/lchs_guide.md#explicit-checks-and-saved-results)) | Every load |
| A counts observation requests at most $2^{63} - 1$ shots, the int64 maximum of the weights that `ObservationChunk.histogram()` returns, and each of its counts and their exact total are at most its requested shots | When the observation is created and when it is loaded |
| The joins of observations to their preparation records and attempts, including the unit bound of exact probabilities | When an observation is created and before a Result is saved. Loading does not repeat them |
| QHD's observed masses against the roundoff window of their executions (`validate_analysis_masses`) | When QHD analyzes them, not when a Result is loaded |
| The block order and byte count of a reopened Run's saved array | When the array is first read from the run log. Reopening registers each saved array without reading it |

A trajectory readout is saved with the observation of every declared point. The collection of these observations, in the preparation record's point order, must be the one that the readout's completed attempt names.

### Run archive format {#run-archive-format}

Current loaders support Run format 29 (`nwqlib.run/29`) and Result format 21 (`nwqlib.result/21`) and refuse every other format with a message that names both. Its first remedy is the release that wrote the folder, which alone reads its Result or collects its pending jobs, and its second a new run, which repeats the work and its cost. In both, a classical routine declaration records `application_bytes`, the application record bytes that each invocation sets aside. Both formats keep the history of limit amendments, and a saved resource estimate holds the Plan's requested shots and measurement visits (`WorkloadEstimate` schema 3). The Run format includes a workflow row for each setting of a stage of an iterating Method, such as the pilot and main stages of `PencilSampling`, a `batching` row with the `with_batching` choice of an IBM Runtime Run, and a `container_change` row for each `Run.change_container`. A loaded Result of format 20 with shots whose Method is `FixedGCIM` or `QFD` itself, not a subclass, is taken to hold the moments of its saved counts, so its reanalysis at another overlap cutoff reuses them.

The Run format reserves the cache filename prefix for the Run. Each row of the run log stores the byte size of its JSON text in a column written with the text, and the size limits and saved-data totals read that column without reading the text. With each prepared Aer circuit, the format stores the prefix phases of its saved trajectory states and its thread cap. The run log keeps the initial limits and every later amendment.

In both formats, the ADAPT iteration state has the checkpoint format `adapt_gcim/7`, with one field per decision-history record ([Checkpoints of the iteration state](execution.md#controller-checkpoints)). A state of another checkpoint format is refused when a Run resumes, when it retries an interrupted analysis and when its saved data are reanalyzed. The refusal message names the unsupported format and differs from the message for a different Plan or runtime.

`run.json` contains `{format, selection, limits}`: the format, the name of the selection file and the execution limits in force when the folder was written. The manifest has a fixed set of scalar fields. The selection file, normally `selection.json`, holds the Method name and the record returned by the Method's archive hook. The built-in hooks put the `Plan` record in that record and hold or name the selected data there. The header of the run log stores the original Plan identity, which is compared with the Plan restored by the Method hook.

A Run writes the manifest as `run.json.partial` and then renames it to `run.json`, which replaces the file atomically within one filesystem, before it commits the header of its run log. A creation that a `max_data_bytes` refusal or an interruption stops before or during that write therefore leaves no `run.json`, and a folder with `run.json` holds a complete one. For a folder with `run.sqlite` and no `run.json`, `load_run` adds a note that the creation of the Run stopped before any preparation or measurement. The partial file stays and counts among the folder's saved file bytes.

`run.sqlite` is the run log, which holds the current limits, the preparation and observation records, cache references and the completed Result when present. An observation row leaves out its readout declaration, which its preparation record stores, and reopening restores the declaration from that record, so a readout with many labels is stored once per preparation. The adjacent `.lock` file lets only one process at a time hold the Run open.

The Result row records the numbers of preparation records, attempts, jobs, limit amendments and container changes at publication, along with the resource counters and cancellation state. `_published_data` restores those prefixes of the run log. An unresolved attempt or job may change status later, so `result_record` includes its record as it stood at publication. Additional counts use the ordinary preparation, reservation and retrieval steps. They add to the Run's trace without changing the original Result or its measurements.

These files and their referenced payloads form one Run, and `run.json` alone is not sufficient for continuation.

### Arrays and trajectory observations

Probability readouts store their numerical values in binary arrays. The observation (`ObservationChunk`) contains the array manifests, the outcome layout and scalar summaries of the probabilities. Dense probabilities use outcome positions as indices. Sparse probabilities use sorted unique integer indices.

The first selected probability qubit is least significant in its outcome index.

Saved reports describe these arrays without loading their values. Counts keep one JSON count record per stored outcome.

A trajectory readout saves one observation per point. Each names its point ID and resolved boundary, so a saved value maps to its body, point and preparation record after reload, and the point observations share the completion, preparation, shots and native work of their acquisition. A point observation stores only its own point's readout declaration and the content hash of the trajectory declaration, which the preparation record stores once.

A saved numerical array has one payload in the run log, committed with its manifest and completed observation. An in-memory Run saved later writes those same payload bytes and associations in one transaction, and no second NPY file is written for the array.

Run loading registers each saved array without reading it. Its first use reads the saved blocks once per payload digest into one read-only buffer. This read checks block order and byte count without recomputing the digest or scanning the values, and each manifest gets a view of its own dtype and shape. An array first used after the Run is closed is read through a read-only connection to the run log, and an array already read stays readable.

Run loading also registers the saved circuit file of each prepared circuit without decoding it, and the circuit is decoded at its first submission or inspection.

A reopened Run reads the bytes of an array already saved in the run log under the Run's data limit the first time the array is used, for example by `run.artifacts.get(manifest)` or `ObservationChunk.histogram()` of a probability observation, and keeps one copy of each payload for the Run's lifetime.

Loading a standalone Result checks each saved observation array against its manifest for shape, little-endian encoding (`<c16` for complex128, `<f8` for float64 or `<u8` for uint64 outcome indices), byte count and contiguity. A reopened Run checks the shape, encoding, block order and byte count of each array when it is first read from the run log. A mismatch is rejected.

Plan inputs and method-cache arrays, which are not observation arrays, are saved as single files. An explicit Run copy or standalone Result save is a separate requested output and may contain its own payload. Copying a saved Run whose cache rows are all committed copies the files that those rows name under the same names, without decoding or encoding the cached objects again.

### Result archive format

A saved Result directory contains `result.json` and its supporting payload files. The JSON object in `result.json` is `{format, selection, data, result}`, with format `nwqlib.result/21`. It is distinct from the human-readable dictionary returned by `result.report()`. That report is not a loadable archive.

The `selection` entry of this object holds the Method name and the record returned by the Method's archive hook. The built-in hooks put the `Plan` record in that record and hold or name the selected data there. A Method that uses `FixedCircuitArchive` of `nwqlib.algorithms.authoring` writes the record in format `nwqlib.fixed_circuit/1`. It holds the `Plan` record, the saved description of a built-in Problem and output, `null` in place of the Method's own Problem or output, whose fields the `Plan` record holds, and the saved blocks. Its loader reads no other format.

For example, LCHS saves its node tables, the actions of its classical routine (`host_actions`) and SELECT angle tables in their own JSON file with NPY arrays.

A Run folder uses its separate `run.json` and run-log format, described in [Run archive format](#run-archive-format).

### Circuit entries and Qiskit UCGate compatibility {#qiskit-ucgate-compatibility}

Ordinary native entries use QPY, Qiskit's binary circuit format, and entries containing UCGate or a direct state preparation use the versioned NWQLIB-QPY-UC1 container around a QPY storage representation.

In Qiskit 2.6.0, a native `UCGate` can be written by QPY but cannot be loaded, because QPY passes the gate's matrix table as separate positional constructor arguments, whereas `UCGate` expects one list. This is a constructor reconstruction defect and not evidence of a reversed qubit order.

NWQLib stores an encountered UCGate as a compact QPY instruction carrying its matrix table and explicit reconstruction fields. A file prefix `NWQLIB-QPY-UC1` identifies this versioned container. The reader restores the nominal number of qubits, existing simplified table, active controls, `up_to_diagonal`, label and any already materialized definition. Circuit phase and wire associations remain attached to their original circuit.

Under this SDK's convention, the target is wire 0 and simplified control indices are one-based within the gate, from 1 through `num_qubits - 1`.

Loading does not rerun multiplexor simplification or expand the table to all nominal controls. Saving does not synthesize a UCGate or construct its full matrix.

The same container stores a `DirectPreparationGate` as a QPY instruction of its width carrying its state vector, without its definition, and the reader rebuilds the gate with its definition unbuilt. Raw QPY would store the definition of this custom gate, its direct tree, so saving a Run's definition cache would build a tree of about 1 KiB per amplitude that the execution never used, whereas the state takes 16 bytes per amplitude.

A tree that a backend executed is saved with that backend's own translation, such as the translated definitions of Aer. A reopened Run therefore restores its definitions without building any tree. When it prepares a new point, it sets an opening preparation as the Aer initial state, as a new Run does.

Use NWQLib's archive loaders for these `.qpy` entries, because the prefix makes them containers rather than standalone input for `qiskit.qpy.load`. Circuit files without this adaptation remain ordinary QPY. An old raw QPY entry affected by the upstream bug still reports its original SDK failure, with the entry path. The loader cannot infer missing reconstruction fields from it.

The small `test_native_ucgate_qpy_limitation_canary` test exercises raw QPY on one two-qubit UCGate, without simulation or synthesis. If native loading succeeds or its failure changes, reassess the codec against simplified controls, diagonal flags and executable round trips on that SDK.

### Method record formats

The archives of the following built-in Methods use these formats:

| Method | Archive format | What the archive saves |
| --- | --- | --- |
| QLS (quantum linear system solver) | `qls/10` | The Plan stores `QLS.phase_tol` and the phase recipe `QLSReconstruction.phase_recipe`. The synthesized phases are saved once with the Run's data and with a saved Result, under the `qls_phases` context of the Method |
| ADAPT | `adapt/10` | The commutator rows of all pool members, once, as four NPY arrays beside the Plan record. `AdaptReconstruction` has schema version 8 |
| QSCI (quantum-selected configuration interaction) | `qsci/8` | A guided Plan saves the input and measured-basis Problems, its generated preparations and the allocations for each measured setting. A Plan of supplied counts stores them once as outcome, count and setting-boundary arrays with the setting records. The basis, coefficient and per-determinant arrays of the analysis are saved once as NPY files with the Run's data and with a saved Result. For frontier enrichment the final arrays cover the measured and added determinants, and the scalar records distinguish the original measured correction from the final Ritz solve |
| QPE | `qpe/<estimator>/9` | The archives also store the selected polar base of a unitary input. QCELS (quantum complex exponential least-squares) keeps analysis source `qpe.qcels.analysis` version 3, and the other estimators use `qpe.analysis` version 3 |

The preparation record of each QLS circuit lists the identity of the synthesized phases in `LogicalPreparationReceipt.evidence`. Earlier development formats require their original source code and environment.

The outer record of a QHD constrained run uses `qhd.constrained_run/8`, and that of a standalone refinement uses `qhd.refinement_run/9`. A saved constrained-result archive uses `qhd.constrained/5`, and a saved standalone refinement archive uses `qhd.refinement/5`, both with inner QHD Results in `qhd/8`. These format names belong to the layer and Method records, separately from the common Run and Result formats. A run directory holds inner Run folders, so a new Run format also raises both outer formats, and resume refuses a directory of another release before it writes anything.
