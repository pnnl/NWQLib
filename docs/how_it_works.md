# How NWQLib works

For a calculation with `solve`, supply the scientific problem and choose a method. The table follows the [linear system](algorithms/qls_guide.md#solve-a-linear-system) $Ax=b$ through the five objects used by `solve`. A Plan describes the calculation before execution. A Run records what happened, and a Result gives the scientific answer from those observations.

| Object | What it is | Example |
| --- | --- | --- |
| [Problem](glossary.md#problem) | The scientific question, input data and requested output | `problem = LinearSystem(A=A, b=b)` |
| [Method](glossary.md#method) | A configured algorithm that plans, executes and analyzes the calculation | `method = QLS(epsilon_inv=0.01)` |
| [Plan](glossary.md#plan) | The construction and parameters the Method chose for this Problem, the random stream state and the data needed to reconstruct the output | `selected = plan(problem, method=method)` |
| [Run](glossary.md#run) | One execution of the Plan, including work set aside, submissions and returned observations | `prepared = prepare(selected)` opens `prepared.run` |
| [Result](glossary.md#result) | The output attached to the Plan and the execution data (`RunData`) used to compute it | `result = submit(prepared).wait()` gives the solution in `result.x` |

When controlling the steps yourself, use `with prepared.run as run:` around submission and waiting so the Run closes on exit. [Run on a backend](prepared_execution.md#run-locally-with-limits) shows the complete call sequence.

The [output field](problems.md#outputs) depends on the problem. For example, [LCHS](algorithms/lchs.md) returns the solution of a linear differential equation in `result.solution`, and [Lanczos](algorithms/lanczos.md) returns the projected eigenvalue in `result.eigenvalue`.

## How the objects connect

```text
Problem + Method --plan--> Plan
Plan --estimate--> resource counts before backend preparation
Plan --solve--> Result
Plan --prepare--> Prepared (with an open Run)
Prepared --submit--> same Run --wait--> Result
Run --save--> Run folder --load_run--> Run
Result --save--> Result folder --load_result--> Result
```

| Step | Call | What it does |
| --- | --- | --- |
| Plan | `plan(problem, method=...)` | The Method chooses its construction and computes the numerical data it needs. No measurement is taken |
| Compare | `compare(problem, methods=(...))` | Plans and estimates each Method for the same Problem without measuring anything. Every row stays visible, and the comparison chooses no winner |
| Estimate | `estimate(plan)` | Adds up the resource formulas of the Plan's construction, such as qubits, CX gates and shots, and labels each count as exact, an upper bound, an estimate, conditional or unavailable |
| Solve | `solve(problem, method=...)` or `solve(plan)` | Plans when given a Problem, executes, and returns the Result |
| Prepare and submit | `prepare(plan, backend=...)`, `submit(prepared)`, `run.wait()` | Builds the circuits, submits them in a Run and waits for the Result. Use these calls for a provider backend or to control execution yourself |
| Save and load | `result.save(path)`, `load_result(path)` | Saves a completed Result and reopens it for inspection and for reanalysis of its saved observations |
| Retrieve pending jobs | `refresh_submissions(run=run)` from `nwqlib.execution` | Checks existing jobs and saves any new observations without advancing the Method |
| Continue | `load_run(path, backend=...)`, then `run.resume()` or `run.wait()` | Reopens the Run and continues the Method, which can submit the remaining settings |

A Plan fixes what to do. Each call to `prepare(plan)` or `solve(plan)` starts a separate Run, even with the same seed. To continue work you already submitted, use the open Run or reopen its folder. To try another supported analysis on a completed Result, call [`result.analyze(...)`](saved_evidence.md#settings-that-analyze-accepts).

[Plan, compare and solve](scientist.md) walks through these calls for two eigenvalue methods. [Run on a backend](prepared_execution.md) covers prepare and submit, [Save, load and reanalyze results](saved_evidence.md) covers saved Results, and [Continue an interrupted run](run_archives.md) covers saved Runs. The [API reference](api/index.md) gives every signature.
