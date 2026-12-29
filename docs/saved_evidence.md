# Save, load and reanalyze results

<a id="saved-results-and-continuation"></a>Open a completed Result with `nwqlib.load_result(path)` to use its data without a backend. What you need to change determines which operation to use.

| What changes | Operation | New work |
| --- | --- | --- |
| Tolerance or confidence requirement | `result.assess(...)` | Compare existing error evidence with the criterion |
| An [analysis setting](#settings-that-analyze-accepts) such as the overlap cutoff | `result.analyze(...)` | Compute a new Result from the same observations |
| Quantum-selected configuration interaction (QSCI) determinant selection or solver | [`method.analyze_counts(...)`](algorithms/qsci_guide.md#reuse-a-measurement-with-different-caps) | Run a new classical analysis with the same counts and measurement Hamiltonian |
| Which additional counts to include | [`run.analyze(additional=[extra])`](run_archives.md#additional-measurements) | Combine selected measurements from the original Run without submitting a job |

The last operation needs the Run, so keep its folder if you might [measure a setting again or continue pending work](run_archives.md). Calling `run.measure_extra(source)` spends shots. You decide separately whether to include those counts.

## Save, load and reanalyze

```python
import nwqlib
from nwqlib.algorithms import ExpectationMethod
from nwqlib.evidence.binary import BinaryInferenceOptions

problem = nwqlib.Expectation(state=[1., 1.],
                             observable=[[1., 0.], [0., -1.]])
result = nwqlib.solve(problem, method=ExpectationMethod(), shots=256, seed=3)
path = result.save("expectation-result")

restored = nwqlib.load_result(path)
hoeffding = BinaryInferenceOptions(
    method="hoeffding", failure_probability=0.05,
    sampling_model="iid_bernoulli", independent_populations=True,
)
revised = restored.analyze(inference=hoeffding)
print(restored.value, revised.value)
print(revised.facts[0].fact.value.value)
print(revised.assess(absolute_tolerance=0.2, component="sampling").status)
```

```text
-0.03125 -0.03125
0.16976268946757744
INCONCLUSIVE
```

The exact expectation of Z in the state $(1, 1)/\sqrt{2}$ is 0, and 256 shots estimate it as -0.03125. The reanalysis applies Hoeffding's inequality ([Hoeffding (1963)](https://doi.org/10.1080/01621459.1963.10500830)) to the same 256 shots and records a sampling radius of about 0.170 at failure probability 0.05 in `revised.facts`. The radius is below 0.2, but the assessment stays INCONCLUSIVE, because the radius is a numerical estimate under the declared sampling model and its binary64 evaluation is not a proven enclosure ([sampling error by method](verification.md#sampling-error-by-method)).

- `result.save(path)` writes a new folder with `result.json` and its supporting files: the `Plan`, the Result, its observations, preparation records, execution trace and kept arrays. The destination must be a new folder whose parent already exists. Saving checks the following:
    - The `Plan`, the construction, the observations, the preparation records and the physical submissions belong together.
    - Probabilities from exact readout respect their unit bound. Exact readout is readout without shot sampling, subject to numerical rounding.
    - A `trajectory` readout has one saved observation for every declared point, and those observations are the ones its completed attempt names. Otherwise saving refuses the readout ([Saved formats](development/archives.md#saved-formats)).
- `nwqlib.load_result(path)` reconstructs the configured Method and the `Plan`, then loads the Result and its saved data. It needs no backend and does not call `plan`, `analyze`, backend compilation, an eigensolver or a reference computation.
- `restored.analyze(...)` explicitly computes a new analysis from the saved data. It keeps the original measurements and settings unless the Method supports a named setting that can be changed after measurement, such as binary inference. Each built-in Method refuses a setting name that it does not support, with a message that states which settings it accepts ([Settings that `analyze` accepts](#settings-that-analyze-accepts)). `analyze` makes no new measurements.
- `restored.assess(...)` applies a new stated accuracy criterion to the available [error evidence](glossary.md#error-evidence) ([check against a tolerance](verification.md#check-against-a-tolerance)). Neither `analyze` nor `assess` turns missing assumptions, numerical estimates or conditional intervals into a proven total error bound.

`result.report()` returns a dictionary for reading, which is not a loadable archive.

### Settings that `analyze` accepts {#settings-that-analyze-accepts}

The built-in Methods accept these setting names in `analyze`:

| Method | Setting names |
| --- | --- |
| `ExpectationMethod` | `inference` |
| `FixedGCIM` | `overlap_cutoff` |
| Quantum filter diagonalization (QFD) | `overlap_cutoff` |
| ADAPT-GCiM (`ADAPT`) | `overlap_cutoff` |
| Lanczos | `overlap_cutoff`, `cutoff_policy`, `noise_multiplier` and `overlap_fail_prob` |
| Quantum complex exponential least-squares (QCELS) | `grid_size` |
| Statistical phase estimation (SPE) | `grid_size` |
| Linear combination of Hamiltonian simulation (LCHS) | none |
| Quantum linear system solver (QLS) | none |
| Quantum Hamiltonian descent (QHD) | none |
| Quantum-selected configuration interaction (QSCI) | none. To change the selection or solver, [pass `result.acquisition` and `result.plan.reconstruction.measurement_problem` to `analyze_counts`](algorithms/qsci_guide.md#reuse-a-measurement-with-different-caps) |
| Randomized Fourier estimation (RFE) | none |
| Random-walk phase estimation (RWPE) | none |

For `FixedGCIM` and QFD with shots, the overlap cutoff enters only the final solve of the matrices that the saved group moments give. `analyze(overlap_cutoff=...)` therefore solves those moments again without decoding the count tables, for the Result that `nwqlib.solve`, `run.wait()` or `load_result` returns, for `run.result` of a Run that `load_run` reopens and for the Result of such a reanalysis. The new Result has the same scientific outputs as a full analysis of the same data at that cutoff. Call `analyze` on one of these Results, which carry their Plan and data. A copy made with `result.revise(...)` carries neither, so `analyze` refuses it.

A Method that subclasses `FixedGCIM` or QFD can return moments of its own, and a Run folder can hold them. The first reanalysis of its Result therefore reduces the moments again from the counts, after loading or reopening, and also in the same process when the subclass changed them. When the subclass overrides `analyze`, for example to apply another default cutoff, every reanalysis calls it, so its settings apply each time and the moments are reduced again from the counts. `result.save(...)` checks that the group moments of the Result are the reduction of its counts and refuses moments that differ. `run.save(...)` saves the Run's data without this check.

## Read a saved result without loading it

`read_report` reads the metadata of a saved Result without loading Method code or numerical arrays:

```python
from nwqlib.saved_evidence import read_report

metadata = read_report("expectation-result")
print(sorted(metadata))
```

```text
['data', 'format', 'result', 'selection']
```

`read_report` checks the format version and returns the saved metadata. `load_result` reconstructs the records through their Method and attaches the Result to its Plan and observations. Arrays are read when requested.

## Saved folders are read-only

Leave the saved files unchanged. A [Run folder](run_archives.md#files-arrays-and-recovery-limits) needs write access for NWQLib to lock it and record progress. The following checks support reconstruction of folders written by NWQLib. They do not certify that the files are unchanged.

| Check | When |
| --- | --- |
| The shared format version | Every load |
| The header of every backend input array and every saved Result array against its declaration (shape, encoding, byte count and contiguity) | Every load |
| Backend state and operator headers against their representation, dimensions and encoding. Real, complex, compact and sparse representations are kept without normalization, conversion to dense form or another input conversion | Every load |
| The Result against its Method's `validate_plan` and its observations | Every load |

The array header check reads no values. A mismatch is rejected, so a mismatched file is never read as data of the wrong shape.

Every load also reconstructs the Method's saved inputs and computation data, and checks the shot counts of each counts observation. Other checks run at other times:

- Observations are checked against their preparation records and attempts when they are created and before a Result is saved, and loading does not repeat these checks.
- QHD checks its observed probability masses when it analyzes them.
- A reopened Run checks a saved array when the array is first read.

[Saved formats](development/archives.md#saved-formats) gives each of these checks.

A missing trajectory point makes its dependent quantity incomplete, and loading and analysis never simulate the circuit again to supply it. These checks do not repeat the statistical inference or produce missing error evidence. Changing the input, circuit or measurement settings requires a new `Plan`. For changes to the analysis alone, use the [settings your Method accepts](#settings-that-analyze-accepts).

## Storage and loading cost

If saving fails, the new folder is removed.

Keep the folder available while you use a loaded Result. Saved arrays are loaded on first access as read-only memory maps, so opening a large saved Result reads its metadata and array headers, not all of its data. Backend input arrays, Method caches and QPY circuit files (Qiskit's binary circuit format) are also used as saved ([circuit files](run_archives.md#qiskit-ucgate-compatibility)). NWQLib imports the code it needs explicitly, and a saved `Source` never determines which code is imported.

The execution trace keeps the cumulative limits and the history of limit increases as they were when the Result was created. Later increases on the Run do not change it, including after the Result or the completed Run is saved and reopened ([raise a limit during a run](prepared_execution.md#raise-a-limit-during-a-run)). To [measure a setting again](run_archives.md#additional-measurements), keep the Run folder. You can save each combined Result independently. Its data include the extra counts you chose and the Run's history at the time of that analysis.

A Method saves extra data with a Result only when a later action uses them. For example, quantum phase estimation (QPE) verification may reuse the eigensystem and spectrum references it has already computed. Saving never computes additional references for possible future use. The full iteration state of an adaptive Run stays in the Run folder ([Continue an interrupted run](run_archives.md)).

[Saved formats](development/archives.md#saved-formats) describes the files of a saved Result.

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Hoeffding, W. (1963). Probability Inequalities for Sums of Bounded Random Variables. Journal of the American Statistical Association, 58(301), 13–30. [doi:10.1080/01621459.1963.10500830](https://doi.org/10.1080/01621459.1963.10500830)
