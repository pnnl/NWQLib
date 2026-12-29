# Maintenance

<a id="maintenance-runbook"></a>Choose a check that would fail if the change gave a scientist the wrong quantity, lost data or repeated work. [Set up, test and build](development/setup.md) covers installation. The [contribution policy](FRAMEWORK.md) gives the rules behind these checks.

| Change | Start with | What the check establishes |
| --- | --- | --- |
| A guide, example or API docstring | [Documentation checks](#documentation-checks) | Examples run in reading order, links resolve and the built reference includes its declared entries |
| A formula, default or limit | [Change recipes](#change-recipes) and [tolerance classes](#tolerance-classes-in-tests) | The public result and the cost agree with an independent calculation or an observed operation |
| Preparation, submission or saving | [Trace the affected operation](CODE_TOUR.md) and [check the restart point](development/execution.md#write-order-and-crash-windows) | Reopening uses the original job and counts the work once |
| An example notebook | [Notebook generation](#notebook-generation) | Committed cells match the source. The execution test separately checks the result against a reference. |
| An SDK or a platform | [Stable and latest environments](#stable-and-latest-environments) and [dependency follow-ups](#dependency-follow-ups) | The tested versions work together on the exercised paths. [Hosted checks](#hosted-simulator-checks) submit jobs separately. |

## Validation commands

First install the scientific dependencies that the chosen tests need. The `dev` extra supplies the test tools but not Qiskit, which the test suite's `conftest.py` imports during collection. `.[dev,aer]` is enough to collect the tests. The full suite needs the further extras of the [CI environment setup](#support-and-external-data-validation) below and, where applicable, separately built executables such as the NWQ-Sim runner. The SDK-free audit scripts run without those SDKs.

The commands below are a menu. Run the ones that check the relation your change affects, not every suite, [golden snapshot](#golden-snapshots) or example. Look at how much work a command does before running it, and reuse results that your change does not affect.

Use the environment described by `.python-version` and `docs/ENVIRONMENT_LOCK.txt`, and check exit codes. Check that `python` is the interpreter of that environment and that `nwqlib` imports from your checkout. Record the commit with the results.

Do not add expensive or poorly scaling checks to the default test run or to a library code path, because every pull request to `main` runs the full suite. Propose such a check in the pull request with its cost, and a maintainer decides whether to add it.

Each `check_*_records.py` script and `check_algorithm_protocol.py` runs its workflow in a fresh Python process that blocks vendor SDK imports. The script fails when the workflow attempts such an import. A line marked MUST fail runs a negative control, called a poison control. The control injects a vendor SDK import and catches the resulting error, so that the audit fails only if it detects the attempt. [Record audits and poison controls](#record-audits-and-poison-controls) describes these controls.

```bash
OMP_NUM_THREADS=1 python -m pytest -n auto --dist worksteal   # full suite, parallel workers
ruff check
python docs/scripts/policy_lint.py                            # source documentation contracts
python docs/scripts/check_core_records.py             # fresh-process SDK-free public records
python docs/scripts/check_prepared_records.py         # planning/preparation-record import-attempt audit
python docs/scripts/check_algorithm_protocol.py       # inert discovery and explicit Method selection, with poison controls
python docs/scripts/check_ordered_operator_records.py # ordered mapping/metadata SDK audit
python docs/scripts/check_ordered_operator_records.py --poison # MUST fail: caught SDK import
python docs/scripts/check_qasm_records.py             # direct writer import-attempt audit
python docs/scripts/check_scientist_records.py        # compare three methods and estimate their resources
python docs/scripts/check_qls_records.py              # explicit dense-dilation QLS classical models; archive/reanalysis import audit
python docs/scripts/check_qls_records.py --poison     # MUST fail: caught SDK import
python docs/scripts/check_qpe_records.py              # four QPE choices with injected work, no native acquisitions
python docs/scripts/check_qpe_records.py --poison     # MUST fail: caught SDK import
python docs/scripts/check_qhd_records.py              # QHD planning/injected host/readout and AL run/archive import audit
python docs/scripts/check_qhd_records.py --poison     # MUST fail: caught SDK import
python docs/scripts/check_adapt_records.py            # ADAPT planning/scalar comparison import audit
python docs/scripts/check_df_records.py               # supplied-factor conversion and FixedGCIM estimate
python docs/scripts/check_adapt_records.py --poison   # MUST fail: caught SDK import
python docs/scripts/check_lchs_records.py             # injected primary host workflow/import audit; no native evolution
python docs/scripts/check_lchs_records.py --poison    # MUST fail: caught SDK import negative control
python docs/scripts/check_scientist_records.py --poison # MUST fail: caught SDK import negative control
python examples/generators/build_notebooks.py --check  # read-only notebook freshness
python -m mkdocs build --strict                       # documentation composition
python docs/scripts/policy_lint.py --site-dir site     # source checks plus rendered API/link checks
python docs/scripts/mutation_probes.py --probe NAME   # affected scientific relation only; EXCLUSIVE
python docs/scripts/golden_snapshot.py --generate OUT_A   # before your change
python docs/scripts/golden_snapshot.py --generate OUT_B   # after
python docs/scripts/golden_snapshot.py --compare OUT_A OUT_B
```

The following notes apply to the test suite, the policy lint, the documentation build and the examples.

- The `-n auto` workers come from the `pytest-xdist` dev extra. With `--dist worksteal`, an idle worker takes tests queued on another worker, so the long notebook tests do not run one after another in a single queue. The `OMP_NUM_THREADS=1` setting stops each worker from spawning a full BLAS thread pool. Single-test invocations skip `-n`, because worker startup would dominate. Pytest's configured `addopts` already applies `-q`, and passing it a second time hides the summary line.
- Tests that run the NWQ-Sim executable require `NWQLIB_TEST_NWQSIM_EXECUTABLE` to identify a compatible executable. Record that condition and the passed and skipped counts, because a default environment with no executable does not check those relations.
- The strict MkDocs build checks documentation composition. Then run policy lint with `--site-dir site` to check API entries and links in the generated pages. The notebook freshness command separately checks notebooks against their percent-format sources.
- Default policy lint uses only the standard library. It checks:
    - documented dataclass fields,
    - implementation maps,
    - the code locations on the mathematics page and registered constant definitions,
    - internal Markdown file links at every documentation depth,
    - the `main` branch and the target path in the working tree for NWQLib GitHub links in Markdown and Python sources, including notebook generators,
    - the labels and document names that Python comments and strings cite, as [Cited labels and document names](#cited-labels-and-document-names) describes,
    - ```` ```math ```` fences, which must not contain `<` before a letter because MkDocs passes their content to the page unescaped.
- The optional rendered check reads an existing build, verifies directive targets and class/function documentation on API pages, and checks document links and HTML anchors. It performs no build, SDK import or network request. The default and the rendered checks do not determine whether explanatory prose accurately describes the code. That question still needs review.
- When a change affects an existing example output, compare its scientific meaning, defaults and decisions with the current expected values or with a bounded before/after capture. A documentation-only edit does not require running every scientific example.

### Documentation checks

For a change to one guide, run its example test by page path. The quotes protect the brackets in the test name. For example, the QSCI overview, full guide and Pauli example each run in a separate Python namespace.

```bash
OMP_NUM_THREADS=1 python -m pytest \
  'tests/test_examples.py::test_documentation_page_runs_and_matches_its_references[docs/algorithms/qsci.md]' \
  'tests/test_examples.py::test_documentation_page_runs_and_matches_its_references[docs/algorithms/qsci_guide.md]' \
  'tests/test_examples.py::test_documentation_page_runs_and_matches_its_references[docs/algorithms/qsci_pauli.md]' \
  tests/test_examples.py::test_every_page_with_checks_or_skips_is_collected
python -m mkdocs build --strict
python docs/scripts/policy_lint.py --site-dir site
```

Each algorithm overview in `docs/algorithms/` uses the family name, such as `qsci.md`. Put the runnable path, the meaning of the result and the cost of a common choice together there. Keep longer examples with their prerequisites in `qsci_guide.md` or the corresponding family guide. Link to the section that answers the next question. A reader who enters at that section needs to know where its inputs came from.

When moving a section, keep the inputs, assumptions and interpretation with the example. Run both pages. A code block that used a previous block's imports needs those imports on its new page. Check `DOC_CHECKS` and `EXPECTED_SKIPS` in `tests/test_examples.py` so that the reference calculation still runs beside its example. [Notebook generation](#notebook-generation) explains what the example tests skip.

Update the navigation in `mkdocs.yml` and links in guides, docstrings and notebook sources. For an existing bookmark, put the old section IDs in a `span` with class `section-links` immediately before the Markdown link to the new page. Keep each ID on the corresponding heading there. `docs/javascripts/section-links.js` follows the rendered link with the original fragment. Check the old URL as well as the direct link.

### Record audits and poison controls

The core, prepared and QASM audits normally run both a clean child process and a poison child process. Use `--child --poison` to run their failing control directly. The protocol audit's corresponding control is `--child --poison MODULE`. For scripts whose help lists a standalone `--poison`, that option directly runs the failing audit. A failing poison control counts as the expected result only when its failure reports the intended forbidden import. An argument or environment error is not evidence that the control worked.

The lightweight `CI` workflow directly runs the core and prepared record audits. Full CI runs the core, prepared and QASM record audits through `test_core_records.py` and the protocol audit through `test_algorithm_protocol.py`, both in the full suite. The other SDK-isolation audits and the poison controls of the menu are checks that you select explicitly. Their place in the menu does not mean that every CI job runs them.

### Cited labels and document names

The check of cited labels and document names reads the comments and string literals of the Python files under `src`, `tests`, `docs/scripts` and `examples`. It rejects these citations when a reader of the repository cannot open what they cite:

- a label of a numbered statement, such as `B7` or `MP3`,
- a document name in capitals that is followed by a section or item number or by a label, directly or after "of" or "of the",
- a document name in capitals that stands at the start of a parenthesis.

A label passes in five cases:

- The file declares it.
- Another module declares it and the file names that module.
- A Markdown page at the repository root or under `docs/` declares it and the file names that page with its extension, as in `lchs_derivations.md`.
- A word such as Eq., Lemma, Table or Sec. introduces it and the file cites a paper by arXiv identifier or DOI.
- The file defines it as a symbol by an equation, as in `E0 = ...`.

This project cites a paper as `Author (Year)` followed by the equation or theorem number. The full entry, including the arXiv identifier and version or the DOI, goes in the page's reference list or in the module docstring's `References:` block.

A module or a page declares its labels in either of these ways:

- in a sentence where the word "labels" is followed by them, such as `The labels P1–P4 and P6–P8 below name the relations of this module`,
- by tagging each equation with `\tag{G19}`, with `\text{(G19)}`, or with `(T1)` at the end of the line after at least two spaces.

On a page, an inline code span declares nothing, so a page can show this syntax. A tag inside a ```` ```math ```` fence counts as a declaration.

A document name passes when it is the file name, without `.md`, of a Markdown page at the repository root or under `docs/`, or an identifier of the Python code. When the check reports a formula symbol or a name from another library, add that name to `_NOT_CITATIONS` in `docs/scripts/policy_lint.py`.

A label of one letter and a number has the form of a formula symbol. The check therefore examines such a label only where it is used as a reference:

- in parentheses that start or end with a label,
- in a range or slash pair of labels,
- after a document name,
- before a colon at the start of a comment or string.

Such a label inside a sentence still needs review.

### Mutation probes

`mutation_probes.py` rewrites source files while it runs. Never run other work against that worktree concurrently, and check `git status` afterwards. Its internal per-probe pytest runs stay serial by design.

All selected source replacements must resolve before the baseline runs. In the baseline, which runs before the first write, the deduplicated selected tests must pass on unmodified source with no skips or expected failures. `--probe` limits both the baseline and the mutations, so unrelated optional tests are not required.

Only a genuine test failure after that baseline counts as a kill. A strict XPASS is unavailable evidence because the test body passed, even though pytest includes it in its failed count.

Missing selected extras, unavailable tests, and pytest infrastructure errors fail the campaign. A pytest run that takes longer than `PYTEST_TIMEOUT_SECONDS` (600 s) counts as a pytest infrastructure error. A mutant that makes a test loop therefore stops the campaign. The original source is restored before the campaign stops.

The hosted `Mutation Probes` workflow must install every module that a probe `requires` or that its selected tests import. It installs the `ibm` and `ionq` extras for that reason. The existing Mutation Probes workflow runs the whole current probe collection and its deduplicated baseline on main-targeting pull requests or manual dispatch, with a 90-minute timeout. Local `--probe` usage is the bounded alternative.

### Golden snapshots

`golden_snapshot.py --generate` saves the outputs of a fixed set of workloads, called a golden snapshot, so that the outputs before and after a change can be compared. These snapshots are not committed. When a recorded relation that your change affects needs a comparison, use the pre-change source in an isolated checkout and the same applicable workload. Verify both checkouts and their package import locations before comparing results. Do not generate snapshots of earlier versions for an unrelated change.

The snapshot tool supports explicit before/after comparisons of its chosen [LCHS](algorithms/lchs.md), [QLS](algorithms/qls.md) and [QHD](algorithms/qhd.md) workloads. It does not establish all-family, shot-path or provider qualification. No maintained collection of golden snapshots and no continuously passing golden CI job exists.

Snapshot generation fixes the UUIDs of runs, snapshots and attempts and the timestamps of its workloads for comparison. It keeps the complete provenance graph. These timestamps are not timing evidence. Identifiers and clocks in ordinary use of the library remain unchanged.

### Phase-solver characterization sweep

`qsp_phase_solver_sweep.py --help` describes an optional numerical characterization tool. It is not part of the ordinary validation menu or a default test. Run it only to answer a specific characterization question, with explicit `--degrees`, `--classes`, `--seeds`, `--taus` and `--epsilons`.

The tool's default selects 8 degrees × 4 coefficient classes × 3 seeds, or 96 phase solves. With `--evolution` it instead runs 1000 Hamiltonian-evolution preparations over its default `--taus` and `--epsilons`. On an Apple M3 Max with Python 3.12.14 and SciPy 1.18.1, a degree-128 `near_sup` solve took up to 21 seconds and the evolution default about 95 seconds.

## Change recipes

### Fixing a bug

Reuse or strengthen an existing test for the affected accuracy, consistency, scientific logic, public behavior, or material resource invariant of the library. Add a permanent test only for a distinct current failure mode that no existing test covers. Demonstrate pre-fix failure and post-fix success with proportional evidence, using golden-snapshot comparisons when recorded outputs are affected. Temporary scripts that reproduce the defect do not automatically become permanent tests.

### Deliberately changing recorded behavior

Mark the golden-snapshot comparison EXPECTED-DIFF and list the output files and fields expected to change before editing. Explain and verify anything outside that list before acceptance. Update the affected example expectations in the same change. Removing a comparison cannot turn unknown evidence into a stronger validation verdict. Establish the intended default, output and stopping behavior before adapting a failing assertion. An observed new value is not its own justification.

### Accepting scientific and resource changes

Acceptance connects a specific claim to evidence that could falsify it. Passing test totals, internal consistency, and a recorded implementation choice do not establish all public behavior. Scale the following checks to the relation that the change affects. They are development checks, not extra work in the library's algorithms.

- Establish the quantity's mathematical domain before assessing evidence, following [Mathematical definitions before evidence](FRAMEWORK.md#mathematical-definitions-before-evidence). When that boundary changes, check one invalid-domain case and a legal preservation case, a valid input that must still be accepted. A documented numerical-roundoff exception is distinct from accepting an impossible value as uncertain evidence.
- Follow the changed result to the code that uses it. A public circuit must preserve its intended action under the supported backend compilation and transpilation path as well as under the library's execution helper. Include control, inverse, global phase, or instruction-position cases when those transformations affect the claim. A helper's own matrix method is not an independent numerical reference.
- Compare expensive events at the same workload, accuracy, mode and environment. When the change affects them, count repeated preparation evolution, operator observations, compilation, shots and data growth across iterations or parameter updates. A forbidden-call test alone cannot detect repeated allowed work. Distinguish physical measurement settings, represented workloads, simulator trajectories and executed events in resource records.
- Derive resource projections from all operation classes in the selected construction, including the cost of adding controls to single-qubit gates and the projector/reflection work. A multiplicative calibration factor does not replace missing operations. A representative sample needs a structural relation to the full workload it represents. Zero terms, angle-specific simplification and compilation context can break apparent equivalence. Unknown cost remains distinct from zero and from an exact estimate.
- Compare against an independent scientific quantity or observed event, and include a legal-input case that could expose overcorrection. Expected widths, ranks, outcomes and costs must not be derived from the same possibly incorrect output. When changing cache behavior, exercise a real parameter update and the later code that reads the cache, not only a manually populated cache.
- Before deleting or renaming a test or mutation target, identify the relation that it currently protects and the evidence that will cover it. Retire obsolete implementation mechanisms without reviving unused work in the library. Update source replacements and selected test nodes together.
- Validate the final commit of the pull request, and record that commit and the environment with the results. Run the checks that apply, including the affected mutation probes when the change touches a probed relation. Listing a command here does not ask you to dispatch a hosted workflow or run a long campaign. Report skipped or unavailable checks separately from those that passed.
- A reviewer other than the author inspects every consequential change to scientific results, to behavior that users or other library code rely on, and to resource use. Reuse valid evidence that the change does not affect, and repeat an expensive check only when the change raises a new question about it.

Keep default execution, scientific validation and error-controlled claims distinct. Optional reference work stays explicit. A repair should correct the responsible numerical or execution code before considering an auxiliary check. The repair must not introduce reference solves, full states, automatic retries or expanding output capture merely to justify a status or report.

#### Scientific IV&V review selection

Scientific IV&V is scientific independent verification and validation, as [Testing and validation standard](FRAMEWORK.md#testing-and-validation-standard) defines it. For a substantive NWQLib change, acceptance must connect the selected [Problem](glossary.md#problem) and [Method](glossary.md#method) to the execution, requested output, saved result and the downstream code that uses it, where applicable. Assess independent-reference, metamorphic, resource, lifecycle, detector-strength (whether the tests can detect a defect) and convergence evidence according to the relation that the change affects. Classical and algebraic paths do not require backend execution. Complete the checks the change needs, and cite earlier evidence that still applies with its commit, environment and scope. Explain material exclusions or unresolved gaps.

In particular, these kinds of change need the following evidence:

| Change to | Evidence it needs |
| --- | --- |
| Operator conversion, physical recovery or composition | The applicable relations of [Metamorphic relations and their premises](#metamorphic-relations-and-their-premises) |
| [Run](glossary.md#run), collection, retry or save/load | Relevant failure and recovery cases |
| Loops, cache or preparation | Event and allocation/lifetime evidence, including growth with circuits and history |

A load/report that solves a reference problem or a checkpoint that repeatedly scans all history can violate its cost rule despite correct numerical output. The severity of a resource defect follows the violated rule and its impact.

Changes to approximation controls or stopping rules need their method's control-to-error or uncertainty relation at the requested quantity. Finite-shot error need not decrease for each seed as shots increase. Lower iterative energy alone does not prove correctness or ground-state identification. Targeted mutation follows the selection rule of the [contribution policy](FRAMEWORK.md#accuracy-and-tolerance-discipline) when the ability of the tests to detect a defect is uncertain. An applicable pre-fix failure or existing mutation may already establish detection.

Claims that an allocation, fallback or optimization improves outcomes need valid component controls at matched workload, accuracy and total cost. Empirical contribution claims can require ablation, while an independently justified operation-count reduction can use event evidence. Ordinary correctness repairs do not automatically require a study. Lint, type and dependency checks provide engineering evidence. Formal verification is used selectively, for precisely stated core properties.

For each material claim, report:

- its independent expected relation,
- a falsifying case,
- a legal preservation case when relevant,
- executed results or reusable evidence,
- uncovered scope.

These are review requirements, not additional runtime checks or a new result schema. The review and cost rules above still apply.

#### Metamorphic relations and their premises

Derive each relation from the documented behavior before choosing test values. Include domain-invalid inputs and a legal preservation case where the changed boundary could reject valid inputs. Choose tolerances before observing the new output, using the relevant approximation, conditioning and statistical model. Cross-representation agreement alone can miss a shared error, so connect the relation to an independent anchor when necessary.

| Transformation | Expected relation |
| --- | --- |
| QLS simultaneous scaling | For invertible $A$, $(A,b) \to (cA,cb)$ with nonzero $c$ preserves the exact physical solution. |
| RHS / output scaling | For fixed invertible $A$, $b \to cb$ gives $x \to cx$. For a fixed Hermitian observable $O$, $x^\dagger O x$ scales by $\lvert c\rvert^2$ and $x^\dagger O x/(x^\dagger x)$ is unchanged when both states are nonzero. |
| Representation equivalence | Dense, sparse and Pauli inputs representing the same operator must agree on the requested quantity within their justified errors on the common supported domain. |
| Wire permutation | Transform input, circuit and readout together. For a permutation $P$, use $P U P^\dagger$, $P \psi$ and $P O P^\dagger$ in the corresponding spaces. |
| Circuit composition | For supported control, inverse and workspace reuse, check the required operator action on discriminating inputs, including superpositions and relevant workspace sectors. |

**QLS simultaneous scaling.** Both instances must satisfy the selected Method's domain and numerical representation. Complex scaling need not preserve a Hermitian-only domain. Approximate results are compared under their physical error budgets, not by bitwise equality. Circuits, success probabilities and resource costs need not stay equal.

**RHS / output scaling.** At $c=0$ or $x=0$, the physical quadratic form can be zero but the normalized quantity is undefined. If `e0` bounds the physical L2 error of the computed solution `x0_hat` for $b$ and `e1` bounds that of `x1_hat` for $cb$, then the L2 norm of `x1_hat - c*x0_hat` is at most `e1 + abs(c)*e0`, plus justified numerical error in evaluating this solution discrepancy. Scalar output budgets need their own propagation.

**Representation equivalence.** Match physical coordinates and observable meaning. Different spectral enclosures, approximation choices or sparse access costs need not produce identical moments, ranks or resource records.

**Wire permutation.** Compare the mapped ordered amplitudes, marginals or measured quantity. Total probability alone cannot detect a misplaced wire.

**Circuit composition.** All-zero state preparation alone is insufficient. A global phase that is irrelevant to an isolated state can become a relative phase under control. Do not require an action outside the circuit's documented workspace domain.

Existing starting points include `test_original_matrix_scaling_preserves_selected_inverse_and_mass` and `test_inverse_preserves_physical_complex_rhs_scale` in `tests/test_qls_primary.py`, and `test_quadratic_form_preserves_magnitude_phase_and_zero` in `tests/test_expectation_current.py`. They cover specific selected inputs and paths, not every transformation in the table. When your change affects the relations that these tests protect, extend those relations instead of adding a duplicate suite.

MorphQ, by [Paltenghi and Pradel (2023)](https://arxiv.org/abs/2206.01111v2), studies quantum-specific metamorphic transformations for testing Qiskit. It motivates the testing approach. NWQLib's relations and acceptance limits follow from the library's own documented behavior.

### Adding an engineering constant

Register its value, the file that defines it, its rationale and its revisit condition in [ENGINEERING_CONSTANTS.md](ENGINEERING_CONSTANTS.md). Add a mutation probe only when an independent test detects a real scientific, numerical, or resource defect.

### Adding a scientific configuration field

Document its meaning, domain and effective default in the record that defines it and in the API reference. Add it to an example when it helps the example's scientific decision, not to complete an exhaustive field tour. Changing a default changes behavior, so verify the independent relation that the change affects and any applicable recorded output.

### Removing or renaming a public parameter

Remove the old spelling in the same change, as [API stability](FRAMEWORK.md#api-stability) describes. Update the algorithm guide with the replacement and check call sites in `src`, `tests`, `docs` and `examples`. Verify supported replacement behavior through an existing test that covers it. Do not add exact-signature snapshots or ordinary unknown-keyword `TypeError` tests solely to record the removal. Add evidence only for a distinct obligation of the library that remains uncovered. Renames of entry points follow [Public names](#public-surface) and need no compatibility alias.

### Adding an algorithm

Follow [Add a method](algorithm_protocol.md) for the interface and [Add an algorithm](FRAMEWORK.md#how-to-add-a-new-algorithm) for what a new algorithm needs before it is accepted, beyond passing the policy lint and the tests.

## Common maintenance errors

1. **Derive inventories from their definitions.** Never hand-copy a name list, gate list, or constant that exists elsewhere. Derive it from its definition. If a copy of part of it must exist, give that copy a direct test that fails when the two diverge. No repository-wide check of such lists provides this guarantee.
2. **Check documentation against the source.** Verify each named file, function, and behavior in the code it describes.
3. **Demonstrate that checks detect their target defects.** Run each new test or check against the defect it is intended to catch.
4. **Use the right source for expected values.** Derive relocatable paths and configuration limits from their definitions. Derive expected scientific quantities and structural counts independently. Copying a computed output or its implementation formula can hide a shared error.
5. **Test the claimed behavior.** Add a regression check that fails if the property a change promises stops holding.
6. **Keep SDK translation at its boundary.** Reuse an existing adapter when callers need the same translation, and do not create a generic wrapper for a hypothetical future dependency.
7. **Check rejection at the responsible module.** Tests of the responsible module exercise the exact planning or builder path so indirect simulation, dense-reference, resource-replay, and transpilation work is caught.

## Public names {#public-surface}

[Package imports](FRAMEWORK.md#package-import-surface) and [API stability](FRAMEWORK.md#api-stability) state the rules for public names, how to change them and the tests that check them. The API reference and the source document the current operations.

## Tolerance classes in tests

Tolerance classes and their numerical meaning are defined in [Accuracy and tolerance classes](FRAMEWORK.md#accuracy-and-tolerance-discipline). Choose instances with enough headroom that expected platform variation cannot cross the assertion boundary. A tolerance is justified by the independent oracle, approximation bound, or sampling variance. Copying an implementation literal into a test is not an independent justification.

### Numeric assertion forms

| Quantity | Required assertion form |
| --- | --- |
| libm or special-function floats | Use `pytest.approx(..., rel=..., abs=...)`. Derive `rel=` in an adjacent error-budget comment. |
| Identities between recorded fields | Compute once, share that same-run value, and compare exactly. |
| Synthesis or transpile counts | On seeded instances, assert bounds, ordering, or structural relations, never platform-specific literals. |
| Genuinely exact values | Use literal equality with a short comment naming the exactness argument. |

## Test runtime and platform variance

- Keep ordinary tests on the smallest instance that exercises the scientific relation under test. Run long external-data reproductions separately with the local checks below.
- Measure a slow test before weakening it. Preserve the independent oracle and reduce redundant setup, dimensions, or repeated transpilation first.
- Hosted-runner layouts and gate counts may vary with transpiler and platform. Pin exact counts only when the target and transpiler configuration are part of the documented behavior. Otherwise assert invariant structure or a documented band.
- Hosted-runner floating point can differ from a development machine. Prefer seeded generic-spectrum instances for transpilation, and do not require bitwise equality between independently evaluated floating-point reductions.
- When a derived integer is exact by construction, do not obtain it by flooring a platform-varying floating-point ratio. Otherwise document enough distance from the nearest rounding boundary that platform variation cannot flip it.
- Do not assert ordinary wall-clock performance. An elapsed-time assertion is reserved for detecting an order-of-magnitude slowdown and must name the failure class rather than claim a portable runtime.
- A policy change updates the document that states the policy and the check that enforces it together. Direct tests cover local behavior. The policy lint is reserved for cheap cross-file invariants.

## Support and external-data validation

NWQLib has one package version and codebase. Its `stable` and `latest` CI jobs name two execution environments. `pyproject.toml` sets the minimum versions of the base requirements and of each extra. [Qiskit and dependency policy](FRAMEWORK.md#qiskit-and-dependency-policy) lists the base requirements. Scientific extras declare their direct SDK requirements. The developer and notebook extras do not bring in every algorithm dependency.

### CI workflows

Each workflow runs at the events in this table. There are no scheduled runs.

| Workflow | When it runs |
| --- | --- |
| `CI` | Ordinary pushes, including the push after a merge, and pull requests targeting branches other than `main` |
| `Full CI` | Pull requests targeting `main` and manual dispatches |
| `Mutation Probes` | Pull requests targeting `main` and manual dispatches |
| `Nexus SDK checks` | The same main-target pull requests and manual dispatches |
| `Documentation` | The push after a merge |

Opening, reopening, or updating a `main` pull request runs the full checks before merge.

The lightweight `CI` workflow installs Ruff, jsonschema, Pydantic, NumPy, SciPy and SymPy under the lock-file constraints. It runs Ruff, the stdlib-only policy lint, and the import-attempt and interchange audits of public core records and real prepared records (`check_core_records.py` and `check_prepared_records.py`), with their poison controls. The prepared-record audit uses numerical inputs but performs no backend preparation or submission. This workflow does not install NWQLib or vendor SDKs, execute pytest, or build the documentation. The full test suite checks independent scientific relations through the library's own methods, along with record domain and revision invariants.

Both environment jobs of `Full CI` explicitly install the development, Aer, QASM, documentation, notebook, chemistry, IBM, IonQ, and tensor dependencies. They run `pip check`, import the provider SDK symbols without credentials, run Ruff, build the documentation with strict MkDocs checks, and run source and rendered-site policy lint. Both jobs execute the test suite without the example notebooks, list their 25 slowest tests and publish their resolved environment. The stable job also publishes report-only coverage. The `Notebooks (stable)` job executes the example notebooks in parallel with them, in the stable environment with the extras and the `scikit_tt` revision that the notebooks' install lines name.

`Mutation Probes` runs separately in the stable environment. The three `Full CI` jobs, `Mutation Probes` and `Nexus SDK checks` run on `ubuntu-latest`. The three `Full CI` jobs and `Mutation Probes` preload the OpenMP runtime of PySCF with `LD_PRELOAD` because the Linux wheels of Aer and PySCF have failed to load together ([Dependency issues](dependency_issues.md#openmp-runtime-with-pyscf-on-linux)). The preload stays until both load in one process without it.

The `Documentation` workflow builds the site with strict MkDocs checks and publishes it to GitHub Pages.

The separate `Nexus SDK checks` workflow installs the stable Nexus packages with the shared constraints, checks their dependency consistency and tests circuit conversion and preparation limits. The [Nexus guide](nexus.md#what-has-been-checked) records the emulator runs.

### Hosted simulator checks

The ordinary test suite and CI submit no cloud jobs. To test submission, retrieval and reopening a Run, install the corresponding provider extra alongside `.[dev,aer]`, configure access and name the file explicitly. Each command submits one small job to the indicated service and may consume account quota.

| Command | Target and measurement | Required access |
| --- | --- | --- |
| `python -m pytest tests/hosted/ibm.py` | IBM Quantum `mock_chicago`, 80 shots. Its random output checks job identity, format and shot accounting. | Set `NWQLIB_IBM_ACCOUNT_NAME` to a saved account name and `NWQLIB_IBM_INSTANCE` to the instance CRN. |
| `python -m pytest tests/hosted/ionq.py` | IonQ Direct `simulator`, `forte-1` noise model, 64 shots | Supply the API key through `NWQLIB_IONQ_API_KEY`. |
| `python -m pytest tests/hosted/nexus.py` | Nexus `H2-1LE`, 64 shots, with `max_cost_hqc=0` | Log in through qnexus and set `NWQLIB_NEXUS_PROJECT` to an existing project UUID. |

The IonQ and Nexus tests compute the expectation value independently from the counts each job returns. A passing test checks that calculation and the saved result. It gives no measure of how closely the simulator reproduces a QPU.

### Stable and latest environments

The stable environment uses the exact Python version in `.python-version`, currently 3.14.10. `docs/ENVIRONMENT_LOCK.txt` is a constraints snapshot of the validated stable environment. Use it with `-c` and `--build-constraint`, and select the desired NWQLib extras explicitly. The recorded `scikit_tt` URL supplies the audited tensor revision. To recreate the full stable CI environment from the repository root:

```bash
conda create -n nwqlib "python=$(cat .python-version)"
conda activate nwqlib
python -m pip install --upgrade -c docs/ENVIRONMENT_LOCK.txt pip
python -m pip install -c docs/ENVIRONMENT_LOCK.txt --build-constraint docs/ENVIRONMENT_LOCK.txt -e ".[dev,aer,qasm,docs,notebook,chemistry,ibm,ionq]" "$(sed -n '/^scikit_tt @ /p' docs/ENVIRONMENT_LOCK.txt)" pytest-cov
python -m pip check
```

#### Stable wheels on Apple Silicon {#macos-stable-wheels}

On macOS arm64 with CPython 3.14.10, the full scientific environment needs two locally built wheels. Build PySCF from the upstream v2.15.1 release commit, which includes the `libxcfun.patch` file missing from the PyPI source distribution. NWQEC 0.1.2 needs scikit-build-core's 0.7 compatibility setting. Run these commands in the chosen Python environment with the native build tools available:

```bash
python -m pip wheel --no-deps -w wheels "pyscf @ git+https://github.com/pyscf/pyscf.git@643c127ea6f86811de060a7845184bf51235e5be"
python -m pip wheel --no-deps -w wheels -Cminimum-version=0.7 nwqec==0.1.2
```

Add `--find-links wheels` to the constrained install command above. Include the `nexus`, `nwqec` and `qre` extras for the provider and fault-tolerant examples that use them.

#### Latest environment

The latest environment selects the latest stable Python and packages compatible with it, using `--upgrade --upgrade-strategy eager` with final dependency releases. It installs the `tensor` extra, and it installs `scikit_tt` from its upstream HEAD. It checks that selected direct index dependencies have not been downgraded below their latest stable releases compatible with that Python. Until h5py, which openfermion needs, publishes wheels for that Python, the job installs the system HDF5 library so that pip can build h5py from source. Its resolved environment and test results provide the evidence for that combination. Promote a newly validated environment to stable by updating `.python-version` and `ENVIRONMENT_LOCK.txt` together after the full checks pass.

Compatibility validation checks the latest stable Python and compatible direct dependencies and records the resolved environment. `pip check` establishes consistency between installed package requirements, while passing tests establish the exercised behavior. Transitive requirements still apply, including SymPy 1.14's `mpmath<1.4` constraint. Compatibility evidence applies to the tested combinations. Later upstream releases require a new check.

### Dependency follow-ups

[Dependency issues](dependency_issues.md) lists the dependency defects that change results or constrain installation, and how NWQLib handles each. The following checks keep that handling in step with upstream releases.

- **Qiskit QPY and `UCGate`.** `test_native_ucgate_qpy_limitation_canary` in `tests/test_qpy_archive.py` fails when loading with `qiskit.qpy.load` starts to succeed or its failure changes. Such a failure calls for a compatibility review of the `NWQLIB-QPY-UC1` container ([QPY and `UCGate`](dependency_issues.md#qpy-and-ucgate)). The decoder stays. Before the writer changes, the simplified controls, diagonal flags and executable round trips are verified.
- **qiskit-aer.** After an upgrade, compare the fusion pass, kernels and gate matrices with the roundoff derivation before adding the release to `_ROUNDOFF_CHECKED_AER_VERSIONS` ([qiskit-aer 0.18.0](dependency_issues.md#qiskit-aer-0180), [Aer](aer.md)). Until then, `test_the_installed_aer_release_is_one_that_the_roundoff_derivation_covers` fails with that instruction. So do the tests that read the state error of an exact readout, which involves no shot sampling but is subject to numerical rounding. These failures are how `Checks (latest)` reports a new release.
- **NWQ-Sim.** When upstream changes the files listed in `_ROUNDOFF_SOURCES` of `backends/nwqsim.py`, compare them with the roundoff derivation before moving `_ROUNDOFF_BASE_REVISION` to a later revision ([NWQ-Sim](dependency_issues.md#nwq-sim)).
- **qnexus.** The stable lock selects pandas 2.3.3, within the supported range of qnexus 0.52.0. The Nexus job requires `pip check` to succeed.

## When to split a file

Split a file when evidence shows that keeping two responsibilities in it hides which code is responsible for a behavior, couples independently changing behavior, or impedes debugging. Split it between those responsibilities while preserving the public workflow and scientific meaning. A fixed number of debugging sessions or a line count does not justify or prevent a split. Algorithm packages follow a common layout without cross-algorithm base classes.

## Notebook generation

The notebooks in `examples/` are generated from percent-format sources in `examples/generators/`. A `# %% [markdown]` line starts a markdown cell whose `# `-prefixed lines become text, and `# %%` starts a code cell. Images live in `examples/generators/assets/`. Edit a source, never the notebook JSON.

A `# %% jupyter={"source_hidden": true}` line starts a code cell whose source JupyterLab shows collapsed. An introduction can use it for its display helpers, so that the visible code is the problem, the calls to NWQLib and the analysis. The builder stores the marker as the nbformat cell metadata `jupyter.source_hidden`, and `--check` compares that metadata with the source. nbconvert HTML and GitHub ignore it and show the source. A notebook that uses it therefore places its helper cell after the cell with the minimal call, and a static reader still sees that call first.

`examples/generators/build_notebooks.py` rebuilds the notebooks without running them. A notebook whose cells already match its source keeps its stored outputs. A changed source replaces the notebook with an output-free version. `--execute` then runs the notebook in a Jupyter kernel started from the running interpreter and stores the outputs. The committed notebooks are produced this way. `--check` reports every notebook whose cells differ from its source, and positional names restrict the build to those notebooks:

```bash
python examples/generators/build_notebooks.py qls_linear_system_intro --execute
python examples/generators/build_notebooks.py --check
```

`tests/test_examples.py` checks that every notebook matches its source. It then executes each notebook in a kernel bound to the checked interpreter, verifies the interpreter and checkout origin inside the kernel, and appends a cell that compares the notebook's main result with a reference the notebook computes independently of the quantum method. A new notebook needs such a check in that file. The execution test keeps no output file.

The same file runs the Python examples of `README.md` and of every page under `docs/` in page order, with one namespace per page and a temporary working directory. For the pages listed in `DOC_CHECKS`, it compares the values the examples compute with values the test computes independently. When a checked example changes, update its entry in `DOC_CHECKS`.

The test skips:

- blocks that assign the placeholder `...`,
- submissions to provider backends,
- fragments that use an object the page does not define,
- pages that need an optional extra that is not installed.

The skipped blocks of each page must match its entry in `EXPECTED_SKIPS`. Another test fails when `DOC_CHECKS` or `EXPECTED_SKIPS` names a page without a `python` block. Full CI does not install the `nwqec`, `qre` or `nexus` extras, so `fault-tolerant-resources.md` and `nexus.md` run only where those extras are installed.

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Paltenghi, M., & Pradel, M. (2023). MorphQ: Metamorphic Testing of the Qiskit Quantum Computing Platform. 2023 IEEE/ACM 45th International Conference on Software Engineering (ICSE), 2413–2424. [arXiv:2206.01111v2](https://arxiv.org/abs/2206.01111v2) [doi:10.1109/ICSE48619.2023.00202](https://doi.org/10.1109/ICSE48619.2023.00202)
