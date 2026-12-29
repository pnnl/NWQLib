# QHD guide {#qhd}

[Minimize an objective on a box](qhd.md) · [API](../api/algorithms/qhd.md)

<a id="qhd-guide"></a>Quantum Hamiltonian descent (QHD) is a quantum algorithm for minimizing an objective over a box, from [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1). NWQLib evolves a state on a finite grid of the box and reads out grid points. The evolution uses a grid form of the Hamiltonian of their Eq. (1), written here as $H(t) = a(t) T_{\rm kin} + b(t) V$, with $T_{\rm kin}$ the kinetic operator $-\Delta/2$, $V$ the objective and $a(t)$, $b(t)$ the weights of a [schedule](qhd_model.md#schedules-and-coefficient-rule).

QHD reports two points, which can differ. The most probable point is the grid point of largest readout probability, up to a numerical [tie window](#readout). The candidate is the observed valid point with positive weight that has the least evaluated objective. `valid_probability`, recorded as the field `valid_mass`, is the unconditional probability of the outcomes that encode a grid point. An observed candidate does not establish a continuous or global optimum.

Use QHD for an objective written as a SymPy expression with bounds on every variable. For $d$ variables with $K$ grid points each, classical evaluation stores $K^d$ amplitudes and a one-hot circuit uses $dK$ qubits, or $d\log_2(K)$ with [binary encoding](qhd_model.md#binary-encoding) on a periodic grid where $K$ is a power of two. Equality and inequality constraints go through the [augmented-Lagrangian layer](qhd_constrained.md#constrained-problems), and [box refinement](qhd_refinement.md#box-refinement) repeats QHD on shrinking boxes. [Terms](#terms) defines the words this guide uses in a narrow sense.

```python
import sympy as sp
from nwqlib import solve
from nwqlib.problems import Optimization
from nwqlib.algorithms.qhd import QHD

x = sp.Symbol("x", real=True)
problem = Optimization(objective=(x - 0.2)**2,
                       variables=(x,), bounds=((-1.0, 1.0),))
result = solve(problem, method=QHD(), seed=7)
analysis = result.analyze()
print(analysis.most_probable_coordinates, analysis.most_probable_objective)
print(analysis.candidate, analysis.objective, analysis.valid_probability)
```

```text
(0.33333333333333326,) 0.017777777777777767
(0.33333333333333326,) 0.017777777777777767 1.0
```

The default grid of [-1, 1] has the two interior points -1/3 and 1/3. The most probable point and the candidate are both 1/3, the grid point nearest the minimizer 0.2, and `valid_probability` is 1.0.

For this example the defaults run a two-qubit Aer circuit with two grid points per variable, one second-order step and total time 1. They use the quadratic schedule with $\gamma$ 0.3, midpoint coefficients and the kinetic ground state as initial state, prepared by the one-hot amplitude chain ([Initial states and preparation](qhd_model.md#initial-states-and-preparation)). Use `QHD(num_grid_points=3, num_steps=4)` to change the finite model. A positive `shots` gives counts of the full register. Without `shots` the result uses exact readout, which computes the probabilities without shot sampling, subject to numerical errors. `keep_state=True` also saves the computed amplitudes for a later fidelity comparison, which counts cannot supply.

| Guide | What to look up |
| --- | --- |
| [QHD grids, time evolution and encoding](qhd_model.md) | Choose a [grid](qhd_model.md#grids), [schedule](qhd_model.md#schedules-and-coefficient-rule) and [initial state](qhd_model.md#initial-states-and-preparation). Compare [binary](qhd_model.md#binary-encoding) and one-hot circuits. |
| [QHD with equality and inequality constraints](qhd_constrained.md) | Set up a constrained solve, choose an [inequality form](qhd_constrained.md#choosing-the-inequality-form), check [feasibility](qhd_constrained.md#feasibility-tolerance) or [resume a round](qhd_constrained.md#durable-constrained-runs). |
| [QHD box refinement](qhd_refinement.md) | Choose the [next box](qhd_refinement.md#how-each-level-chooses-the-next-box), interpret its [probability](qhd_refinement.md#confidence-bounds-for-selected-regions) or [resume a level](qhd_refinement.md#durable-refinement). |
| [QHD fault-tolerant resources](qhd_resources.md) | Estimate [rotations](qhd_resources.md#rotation-counts) and [T gates](qhd_resources.md#t-estimate), inspect the [evolution bound](qhd_resources.md#evolution-bound) and sum costs [across rounds](qhd_resources.md#totals-over-constrained-and-refinement-runs). |
| [QHD numerical guarantees and planning limits](qhd_limits.md) | Check [state budgets](qhd_limits.md#state-budgets), [roundoff](qhd_limits.md#window-sizes) and the [work and memory formulas](qhd_limits.md#planning-limits) behind a refusal. |

## Using QHD

- Read the most probable grid point, where QHD concentrated probability, from [`most_probable_coordinates`](#readout) and `most_probable_objective` of `result.analyze()`. The constrained and refinement layers use this point by default. A numerical tie window can select a point just below the largest computed probability.
- Read the candidate, the grid point with the least evaluated objective among those with positive observed weight, from `candidate` and `objective`. With exact readout it has the least evaluated objective over the whole grid when every grid point has positive weight. With counts it is the best sampled grid point.
- Estimate the cost before running ([Fault-tolerant resources](qhd_resources.md#fault-tolerant-resources)):
    - `plan(problem, method=QHD(...))` builds no circuit.
    - `nwqlib.estimate(plan)` reports the resource counts that the [`Plan`](../glossary.md#plan) records.
    - `circuit_resources(plan, synthesis_epsilon=E)`, from `nwqlib.algorithms.qhd`, gives the arbitrary rotations, a T estimate for the synthesis budget `E`, the evolution bound and the error sources of one circuit.
- Check the reported points against the finite grid. Import `QHDVerification` from `nwqlib.algorithms.qhd` and call `result.verify(checks=QHDVerification(comparisons=("grid_minimum",)))`. The check evaluates the original objective on all $K^d$ grid points and reports the gaps of the candidate and the most probable point from the least evaluated value. The least evaluated value describes the finite grid and not a continuous optimum ([Explicit verification](#explicit-verification)).
- Choose the [grid type](qhd_model.md#scientific-model-and-ordering) with `boundary` and `boundary_points` before setting `num_grid_points`, the number $K$ of points per variable. The default is the interior Dirichlet grid. `boundary_points=True` gives the endpoint grid and `boundary="periodic"` the periodic grid. Each grid is a different finite model. One-hot encoding uses $dK$ qubits for $d$ variables. `encoding="binary"` uses $d\log_2(K)$ qubits and requires a periodic grid with $K$ a power of two. Classical joint arrays have $K^d$ entries, while quantum simulation depends on the encoded qubit count.
- Use `total_time` to change evolution duration, `schedule` with `coefficient_rule` to select the schedule weights, and `initial_state` to select the start. These change the finite model, and so does `kinetic_model="spectral"` on the periodic grid. `encoding="binary"` and `binary_synthesis` change the circuit that approximates the model. The [QHD API](../api/algorithms/qhd.md) documents each configuration field and its limits on work and bytes. Work is counted in [work units](../glossary.md#work-units), a nominal measure of classical computation. No option implies a continuous global-optimization guarantee.
- For a classical run, pass `execution="classical"` to `solve` and choose `QHD(theory_flavor=...)`:
    - `"schrodinger"`, the default, evolves the finite-difference grid model directly. Its work grows with the schedule weights and the objective's range.
    - [`"split_step"`](qhd_model.md#split-step-classical-flavor) has work per step that depends on neither, but adds a splitting error. Check how its result changes as `num_steps` grows.
    - `"ir_product"` is the numerical reference for the product formula that the circuit applies ([one-hot](qhd_model.md#scientific-model-and-ordering), [binary](qhd_model.md#binary-encoding)).
- When a run is [rejected for its work or bytes](#cost-and-existing-evidence), raise each exceeded `max_work` or `max_bytes` to the amount that the error message reports:
    - With a limit set to a complete amount, one reported without “at least”, the run passes that check.
    - An amount reported as “at least” is a lower bound, because counting may have stopped early. The run can be rejected again with a limit set to it, so raise that limit further, for example to twice the amount.
- Instead of raising a limit, or after a rejection of another kind, follow the remedy that the error message gives. Recheck the model and its accuracy when the remedy changes the grid, schedule or objective scale. Explicit verification has separate limits in `QHDVerification`.
- Add constraints by passing a `ConstrainedOptimization` to [`solve_augmented_lagrangian`](qhd_constrained.md#constrained-problems). Repeat QHD on shrinking boxes with [`refine_box`](qhd_refinement.md#box-refinement) or the constrained solver's `refinement` option. Read feasibility, complementarity and `termination` alongside the objective. Neither procedure establishes a continuous global optimum. Both take only an instance of the built-in `QHD` class, because their results and resume rebuild it from its saved settings, and they refuse a subclass before they create a folder or run a round. Run a subclass one Plan at a time with `solve`, whose Run and Result save and reopen with that class.
- Save a [Result](../glossary.md#result) with `result.save(path)` and reopen it with [`load_result`](../run_archives.md). Reopen a constrained result with `load_augmented_lagrangian` and a standalone refinement result with [`load_box_refinement`](qhd_refinement.md#box-refinement). To continue constrained or refinement work after an interruption, run it with `directory=path` and resume it with [`resume_augmented_lagrangian`](qhd_constrained.md#durable-constrained-runs) or [`resume_box_refinement`](qhd_refinement.md#durable-refinement). Resuming depends on the recorded inner [Run](../glossary.md#run) being recoverable.

Each measured comparison, default, timing and bound figure in this guide gives its settings where it appears. [Measured evidence](#measured-evidence) gives the environment and the remaining settings and limits.

### Example notebooks

Three notebooks apply QHD:

- [`examples/qhd_optimization_intro.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/qhd_optimization_intro.ipynb) applies it to a nonconvex objective of two variables. Its Section 7 adds an inequality constraint on the unit disk and solves it with the [augmented-Lagrangian layer](qhd_constrained.md#constrained-problems).
- [`examples/qhd_scientific.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/qhd_scientific.ipynb) runs [box refinement](qhd_refinement.md#box-refinement) on the shifted Ackley function and the augmented-Lagrangian layer with refinement on a constrained Rastrigin function of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), on binary periodic grids. It reports the solution quality, the shots needed to find a good point and the cost.
- Section 4 of [`examples/resource_estimation_at_scale.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/resource_estimation_at_scale.ipynb), "QHD: one-hot versus binary encoding", compares the CX count, the arbitrary rotations and the evolution bound of one step of a three-variable quadratic in both encodings, up to a 96-qubit one-hot register at $K = 32$ ([fault-tolerant resources](qhd_resources.md#fault-tolerant-resources)).

### What a Plan fixes

`plan(problem, method=QHD(...))` computes the objective's [support tables](#terms) and the schedule's step weights once, without importing Qiskit, building a circuit or running a reference evolution. The returned `Plan` holds the chosen construction and its costs, computed before the backend prepares a circuit, together with its original [Problem](../glossary.md#problem), [Method](../glossary.md#method), output and readout. `prepare(plan).circuits` holds the built Qiskit circuit. `result.analyze()` reuses the same observations. It accepts no settings, because the Plan fixes every QHD setting. `result.analyze(total_time=0.9)` is therefore refused, and a changed setting needs a new `Plan`. Saving and loading use the tables and phases recorded in the `Plan`, without evaluating the objective again or replaying the schedule.

A `Plan` fixes its Method, output, accuracy, execution, shots and seed. Passing a non-`None` value for any of these to `solve(plan, ...)` raises an error. Call `plan` again to change them. The `backend`, `progress` and `limits` arguments of `solve` still apply to a `Plan`.

## Limits

- QHD reads out points of a finite model. A candidate, a most probable point or an evaluated grid minimum is not a continuous or global optimum. No option implies a continuous global-optimization guarantee ([Readout](#readout), [Explicit verification](#explicit-verification)).
- The binary encoding needs the periodic grid and $K$ a power of two. The one-hot periodic grid needs an even $K$ of at least 4, a limit of the current circuit construction of the one-hot kinetic step ([Binary encoding](qhd_model.md#binary-encoding), [Scientific model and ordering](qhd_model.md#scientific-model-and-ordering)).
- The spectral kinetic model needs the periodic grid. It runs only on the binary circuit, under the binary `theory_flavor="ir_product"` and under `theory_flavor="split_step"` ([Kinetic models](qhd_model.md#kinetic-models)).
- A classical evaluation of the model is not quantum execution. By itself it is not an independent baseline ([Scientific model and ordering](qhd_model.md#scientific-model-and-ordering)).
- With `init_prep="qiskit_state_preparation"`, which a Gaussian start needs on the binary encoding, the `Plan` records no CX count. The prepared circuit then holds a `unitary` instruction, which the derivation of the tie window excludes, so the readout has no tie window ([Circuit synthesis](qhd_model.md#circuit-synthesis), [Readout](#readout)).
- The T estimate carries no error bar, and a requested synthesis budget is not an achieved error. Achieved synthesis and compiler errors are unavailable for every circuit. A one-hot circuit with a number projector on 4 to 6 qubits or a binary circuit with a dense diagonal has no circuit error total ([Fault-tolerant resources](qhd_resources.md#fault-tolerant-resources)).
- The approximate quantum Fourier transform (AQFT) bound and the binary angle-formation bound assume at most one ulp of error in the sine and cosine functions they use, which has not been checked for NumPy's SIMD `sin` on Linux x86-64 hosts ([Fault-tolerant resources](qhd_resources.md#fault-tolerant-resources)).
- A stopping status of the augmented-Lagrangian layer does not assess optimality. The default stopping test does not include projected stationarity ([Constrained problems](qhd_constrained.md#constrained-problems)).
- Refinement masses describe each level's own distribution and do not show that the global minimizer lies in the next box. Search-model results make no claim about the dynamics of the original QHD Hamiltonian ([Box refinement](qhd_refinement.md#box-refinement)).
- A run directory covers process interruption, not power loss ([Continue an interrupted constrained run](qhd_constrained.md#durable-constrained-runs)).
- Two readout cases are not yet checked: the tie window with the NWQ-Sim per-instruction constant, and the readout roundoff of a QHD circuit that has ancilla qubits beyond its register ([Readout](#readout)).

[Limitations and open work](../ROADMAP.md#qhd) lists the current limitations and the open work of QHD.

## Readout

For probabilities or amplitudes, the candidate minimizes evaluated values over the positive-weight valid outcomes present in the readout. When every grid point has positive observed weight, it is a full-grid evaluated minimum. Otherwise the comparison guarantees minimization only over the observed positive-weight subset. Exact readout removes shot sampling, but does not make objective evaluation or evolution exact.

For counts, the candidate is the best sampled valid point and the most probable point is the most frequent valid point, with lexicographic tie handling. Pooling counts compares integer frequencies. It does not provide a bound on the mode of the underlying distribution.

An observation chunk (`ObservationChunk`) is one recorded batch of outputs, which can be sampled counts, exact simulator probabilities or amplitudes, or the results of a classical computation. Three fields report the valid outcomes and shots:

- `valid_count` records the number of returned outcomes that decode to a grid point, as an integer summed over all observation chunks.
- `returned_shots` records the number of shots returned, as an integer summed over all observation chunks.
- `valid_mass` is the quotient of `valid_count` and `returned_shots`, rounded once, when `returned_shots` is positive.

`valid_count` and `returned_shots` are `None` under exact readout.

### Most probable point and tie rule

Read the most probable point, which the numerical tie rule selects, through `most_probable_indices`, `most_probable_coordinates`, `most_probable_probability` and `most_probable_objective`.

Ties are decided among the valid points with positive observed probability, the same set from which the candidate is chosen. Analysis selects the most probable point in two steps:

1. It finds the computed maximum probability $M$.
2. It selects the lexicographically smallest grid-index tuple whose probability $p$ satisfies `M - p <= most_probable_tie_window`.

Every point is compared with $M$, because near-equality between neighbors is not transitive.

`most_probable_deficit` records the computed $M - p$ of the selected point, so a positive value means that a point within the window was chosen over the computed maximum. Other points can lie within the window even when the deficit is zero, so the selection does not identify a unique mode.

The window bounds how far a computed difference of two probabilities can lie from the difference in the model that the circuit or the chosen classical evaluation computes. [Numerical guarantees](qhd_limits.md#tie-window) derives the window from a state budget, and [State budgets](qhd_limits.md#state-budgets) gives the budget of the circuit and of each classical evaluation.

The analysis reports these fields of the probability ordering:

- `probability_maximizer_indices`, `probability_maximizer_coordinates`, `probability_maximizer_probability` and `probability_maximizer_objective` describe the computed probability maximizer, with the lexicographically first index on exact ties.
- The `most_probable_*` fields describe the most probable point, which the numerical tie rule selects.
- `mode_status` is `resolved` when the tie rule accepts only one positive observed valid point, `unresolved` when it accepts another, and `unavailable` when there is no positive valid outcome or no derived window. A zero deficit can still have unresolved status.

Resolved status means different things for the two kinds of readout:

- For exact readout, resolved status gives a unique computed maximum on the compared set of points. If the window bounds pairwise probability errors for the stated numerical reference, it also establishes that reference's unique maximum on that set. Omitted probabilities are covered only when the observation establishes their values and the same error bound separates them.
- For counts, resolved status means a unique largest pooled integer count. It supplies no confidence statement about the mode of the population, the distribution that the backend samples.

Assume that every pairwise probability difference has error at most the window $W$. The most probable point then has a deficit in model probability of at most $2W$ when its accepted subtraction is exact. For the other binary64 subtractions the bound is $W + W/(1-2^{-53})$, provided the subtraction is finite, and either bound can be capped at 1 for normalized probabilities ([Proposition 45](../mathematics.md#r45)). A resolved status uses strict rejection of every competitor and remains valid under the monotonicity of rounded subtraction. These statements concern probability ordering in the specified readout model, not objective optimality.

### Printed summary

The printed summary of a Result depends on the case:

- For a Result with its `Plan` and exact readout, the summary leads with the computed probability maximizer (the `probability_maximizer_*` fields). It follows with the most probable point (the `most_probable_*` fields) with its deficit and window, and with the mode status (`mode_status`), and then gives the candidate.
- For counts, the summary leads with the best sampled valid candidate and follows it with the same three lines. Its status line reads `Empirical mode status` and states that counts give no proof of the population mode.
- A Result without its `Plan` leads its summary with the candidate, described as the least evaluated objective among observed valid points, followed by the three lines.

The status line appears even when the deficit is zero. If no positive valid outcome is available, one line gives the unavailable reason in place of both points.

### Large or missing tie windows

With a small shifted-cubic parameter a window can exceed the gap between the most probable points of two wells, as the `Plan`'s window in the $K = 16$ example in [Numerical guarantees](qhd_limits.md#window-sizes) does. Inspect `mode_status` beside `most_probable_deficit` and `most_probable_tie_window`. The summary prints all three.

The window of the `expm_multiply` calls of `theory_flavor="schrodinger"` grows with the number of calls and steeply with each call's generator norm. That norm grows with the step duration, the inverse squared grid spacing and the objective's range. Evaluated from its formula ([measured evidence](#measured-evidence)), the window is about 3e-13 for three grid points and two steps, 1e-11 for a 3-by-3 grid with 80 steps and 3e-8 for 39 grid points with two steps. The split-step window grows with the number of steps and with the angles that the state's own modes and points pick up.

Exact Aer probabilities give windows of 2.8e-11 for 36 circuit instructions, 7.6e-11 for 98 and 1.5e-10 for 190 ([engineering constants](../ENGINEERING_CONSTANTS.md#numerical-guards-and-tolerances)). [Numerical guarantees](qhd_limits.md#window-sizes) compares the split-step windows with high-precision evaluations.

When the derivation of the tie window does not cover the prepared circuit, `most_probable_tie_window` is `None`, `most_probable_tie_window_unavailable` gives the reason, which the summary line repeats, and the computed probabilities are compared exactly. This happens, for example, because `init_prep="qiskit_state_preparation"` adds a `unitary` instruction that the derivation excludes, or because the circuit's instruction count is unknown. Roundoff then decides between points that the model makes equal, with no guarantee that the selected point is the model's most probable one.

Counts are pooled as integers per grid point over all observation chunks, compared exactly with window and deficit zero, and divided by the total returned shots only afterwards. Equal counts are equal observed frequencies, not evidence that the underlying probabilities are equal or statistically indistinguishable.

Two readout cases are not yet checked: the tie window with the NWQ-Sim per-instruction constant, and the readout roundoff of a QHD circuit that has ancilla qubits beyond its register ([Limitations and open work](../ROADMAP.md#qhd-core-models)).

### Position moments

`position_mean` and `position_standard_deviation` give, for each variable $j$, the mean and the standard deviation conditional on a valid outcome:

```text
<x_j> = sum_i x_j(i) m_j(i) / valid_mass
sigma_j = sqrt(sum_i (x_j(i) - <x_j>)**2 m_j(i) / valid_mass)
```

Here $x_j(i)$ are the grid coordinates and $m_j$ is the recorded unconditional marginal. [Liu et al. (2026)](https://arxiv.org/abs/2607.16996v1), Eq. (94), define these moments as expectations in the final state.

The marginal $m_j$ is row $j$ of `marginals.array`, the read-only $(d, K)$ float64 array of the `FrozenArray` field `marginals`. `marginals[j]` gives the same read-only row, and iteration over `marginals` gives the rows in the order of the variables. The moments are computed on demand from the marginals and the `Plan`'s grid. They are not saved with the result or computed by reports, and they are `None` when no valid probability was observed.

The moments describe a result and are no criterion for the agreement of two states or for optimization success. For example, the distributions {-1, +1} with probability 1/2 each and {-2, 0, +2} with probabilities {1/8, 3/4, 1/8} have the same mean 0 and variance 1 at total-variation distance 1, and they put probability 0 and 3/4 on the point 0.

On the periodic grid both moments use the coordinates of `[lower, upper)` and therefore depend on where the period is cut. Probability split between $x_0$ and $x_{K-1}$, which are neighbors through the wrap link, gives a mean near the middle of the box.

### Marginals, histogram and consistency checks

Each marginal entry is the accurately summed unconditional weight of its grid slice. Position moments and refinement rules use those entries. A change in reduction order can change the final bits and can change a decision at a numerical tie or threshold. The objective values compared for the candidate are the support-table entries combined by `objective_at`. The observed and valid probabilities are `fsum` sums over their outcomes, and counts are summed as integers before one division.

Analysis keeps the histogram of the full register, with its valid and invalid outcomes. To decode the raw readout directly, call `chunk.histogram()` on an observation chunk of probabilities or counts. Its `index_list()` gives the outcome indices, whose bit 0 is the first observed qubit for probabilities and classical bit 0 for counts. Its `weights` gives their probabilities or counts.

Without valid probability there is no candidate and no most probable point. Ties for the candidate go to the lexicographically smallest grid-index tuple. Marginals, candidate probability and most-probable probability are unconditional, and the expected objective is conditional on the observed valid probability. A positive-weight finite mean must lie between its observed minimum and maximum. An endpoint-difference evaluation handles overflow and cancellation without clipping an invalid result into the domain.

Before decoding, analysis checks that every observation chunk belongs to this `Plan` and its built circuit, by their content hashes, the measurement setting and the register maps. Attaching or loading a Result also checks the coordinates and objectives of the candidate and the most probable point against the `Plan`'s grid and the existing support tables. Negative objective values are accepted. These checks neither evolve a state nor search the grid. The selection of the most probable point takes a second pass over the observed points and keeps nothing per point.

## Cost and work limits {#cost-and-existing-evidence}

The structured one-hot preparation uses O(dK) gates and forms no $2^K$ vector. The structured binary preparation, one H per qubit, uses d b gates and prepares the uniform state only. The explicit `init_prep="qiskit_state_preparation"` alternative constructs $2^K$ one-hot or $K$ binary amplitudes per register. `init_prep="none"` plans a resource-only construction and builds no circuit.

### Work and memory limits

`max_work` and `max_bytes` limit the nominal work (counted in [work units](../glossary.md#work-units)) and memory of symbolic expansion, grid tables, circuit preparation and explicit reference evaluations. The default `max_work=None` sets no work limit, and the default `max_bytes=None` limits the known arrays to the physical memory of the computer. A Run also compares a coarse estimate of the circuit's memory with `max_bytes` when it prepares the circuit, before building it. A `Plan` can therefore succeed while its preparation is refused ([planning limits](qhd_limits.md#planning-tables-and-steps)).

Before `sympy.expand`, a nominal expansion-term count is compared with work and a 16-byte-per-term allowance. For numeric constants, symbols, sums, products and nonnegative integer powers, that count bounds formal polynomial terms. It does not bound arbitrary symbolic preprocessing time or memory, including function rewrites, denominator expansion, coefficient digits and temporary expressions. The later check of the expanded expression tree counts the work of evaluating its nodes on the tables, after the expansion has already taken place. [Open work](../ROADMAP.md#qhd-objective-expansion-check) describes the remaining gap.

The resident memory of the process and the undocumented internal workspace of the libraries that QHD calls are also outside these limits. The library-wide `ExecutionLimits` separately bound measurements and saved data.

The grid determines the evaluation block sizes and how QHD reads probabilities from a state kept during box refinement. Support tables, the grid checks of the augmented-Lagrangian layer and grid-minimum references are evaluated in blocks of at most 65,536 entries. NumPy's array and scalar evaluations of a function can differ in their last bits, so the block boundaries belong to the stored tables and the computed minima. A kept state on at most $2^{20}$ grid points is read through its dense probability grid, and a larger one in streamed blocks of 4096 points. The memory available for caching binary circuit components can change how often QHD rebuilds them, but the gates, rotation angles and table values stay the same.

### Rejected runs and remedies

When QHD rejects a run for its work or bytes, the error message names the stage, its count and the exceeded limits. Symbolic expansion and support-table limit checks can report lower bounds. Raise a limit as [Using QHD](#using-qhd) describes for a complete count and for a lower bound.

Raising a limit clears only its own check, so other planning or execution checks can still reject the run. Raising a limit beyond a lower bound, for example to twice the displayed amount, lets the count proceed further without guaranteeing that the next attempt succeeds.

An explicit verification request has its own `QHDVerification` work and byte limits, separate from the QHD Method's limits. Its work count can also be a lower bound, while its displayed byte amount is already complete.

Choose a remedy for the named stage:

- Fewer variables or grid points reduce array sizes.
- Fewer product steps reduce the repeated work of building the binary circuit at a fixed support structure.
- Changing an objective scale, schedule or grid changes the finite evolution as well as its cost, so recheck the resulting model and accuracy.

[Planning limits](qhd_limits.md#planning-limits) gives the work and byte counts behind each check.

### Cost of the one-hot potential

The one-hot potential applies one number projector per nonzero support-table entry. For a projector on s qubits the library's construction takes the cheaper of a multi-controlled phase and the phase diagonal of $2^s - 2$ CX. It therefore never needs more CX than the parity expansion of the same projector, $(s - 2) 2^s + 2$ CX. A tie selects the multi-controlled phase.

The diagonal is cheaper for s = 4 to 6 (14 against 20 CX at s = 4). The multi-controlled phase is cheaper again from s = 7 (122 against 126 CX), because its count grows quadratically in s while the diagonal's grows as $2^s$.

For example, on the shifted Ackley function of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), on a 32-by-32 periodic grid of [-5, 5)², every projector acts on two qubits, one in each register, and both counts are 2,048 CX per potential application. Projectors on more qubits can save CX, for example 1,890 against 3,942 for the product $(1 + x_1)(1 + x_2)(1 + x_3)(1 + x_4)$ on a three-point Dirichlet grid.

These counts exclude kinetic evolution and preparation. A second-order step applies the potential twice. The per-projector choice is not optimal over a joint synthesis of the whole potential.

## Explicit verification

### Grid-minimum comparison

Request the grid comparison with `result.verify(checks=QHDVerification(comparisons=("grid_minimum",)))`. The call returns `(receipt, facts)`. `receipt` is the verification record of the computation and its reference, and `facts` holds one checked entry for each comparison. `grid_minimum` reports the candidate's gap within a freshly evaluated binary64 objective grid, in the Problem's objective unit.

The explicit grid reference evaluates the original objective on the grid of the original variables, where every point is feasible. It chooses the lexicographically first point attaining the least computed objective. All reported reference values come from the same evaluated table. The result describes this finite numerical grid and supplies neither a continuous optimum nor a proven expression-evaluation error bound.

The table is one array evaluation of the original objective at the original coordinates. Its entries can therefore differ from a scalar evaluation of the same expression by an ulp or more, which can change a minimum or a tolerance decision near a threshold. The reported gap is an evaluated-value diagnostic. Converting it to a bound for the mathematical objective requires an objective-evaluation error bound.

The comparison can also report `minimum_success_mass`, the observed weight of grid points whose evaluated objective differs from the evaluated minimum by at most `minimum_tolerance`. With zero tolerance, this counts ties in the evaluated values. `minimum_success_mass` is computed from a kept state (`keep_state=True`), exact circuit probabilities or counts. A classical Result without a kept state reports it as unavailable.

When `minimum_success_mass` comes from exact circuit probabilities or counts without a kept state, the `max_bytes` limit of `QHDVerification` does not bound this computation. The bytes checked against `QHDVerification.max_bytes` leave out the memory for decoding the recorded outcomes and for the weights summed into `minimum_success_mass`. In a measured case with a 68-bit readout, the computation used several times the checked bytes (the `GRID_MINIMUM_MAX_BYTES` row of the [engineering constants](../ENGINEERING_CONSTANTS.md#qhd-augmented-lagrangian-defaults)).

`receipt` also reports `most_probable_gap`, the gap of the most probable point from the same evaluated grid. The augmented-Lagrangian and refinement layers use the most probable point by default. `Certificate.with_verification` compares the reported values with `objective_gap_tolerance` and the infidelity tolerances ([Check accuracy and verify a result](../verification.md#evidence-and-receipts)).

### Fidelity comparisons

The fidelity comparisons `schrodinger_fidelity` and `ir_product_fidelity` require an existing state and run only the named restricted model. `ir_product_fidelity` requires a product already selected in the `Plan`. The report gives the raw infidelity and the roundoff window of its summation. Only a negative value within that window can become zero. Neither a grid comparison nor conditional fidelity supplies missing discretization, leakage or global optimization guarantees.

`receipt` and each entry of `facts` record the computation that produced the Result and the reference it is compared with. The comparisons differ in what they measure:

- Repeating the original `theory_flavor` evolves the state again and compares it with the kept state. It checks consistency and can detect changed recorded data, but does not provide independent accuracy evidence.
- A different `theory_flavor` compares models on a shared grid and schedule.
- For a split-step Result, `schrodinger_fidelity` compares against the unsplit finite-difference model. It therefore measures the splitting error and, with `kinetic_model="spectral"`, also the difference between the two kinetic models.
- Comparing a quantum result with the one-hot `ir_product` checks the consistency of the circuit construction.
- Comparing a quantum result with `schrodinger` compares the circuit to the restricted evolution.
- Comparing a quantum result with the binary `ir_product` compares the readout with a numerical reference that applies the QFT operations of the circuit and computed phase arrays. Walsh phase reconstruction can differ from the exact product of the stored rotations, and its `R_W` bound is not propagated into this comparison's fidelity uncertainty. Passing the tolerance therefore has only the scope of this numerical-reference comparison.

Every requested evolution is checked against its work and byte limits. Reporting or loading verification records evolves no state.

Compare a circuit with a reference that uses the same kinetic model before reading a difference as an implementation error. The signed spectral kinetic, the finite-difference kinetic and an AQFT cutoff define separate comparisons.

For example, on the two-dimensional Ackley function of [Liu et al. (2026)](https://arxiv.org/abs/2607.16996v1), with $K = 8$ per axis and 512 second-order steps ([measured evidence](#measured-evidence)), the full-QFT binary circuit had fidelity 0.99999996 to its own finite-difference model. The finite-difference and spectral models differed by fidelity 0.977, and `aqft_cutoff=1` lowered the circuit's fidelity to 0.975.

### What to report with a result

Report fidelity and total-variation distance for dynamics, and for optimization an event with a stated tolerance, such as a feasible objective within a stated distance of a reference value. A sampled best point, the most probable point, an evaluated grid minimum under full positive-support exact readout and a continuous optimum are different quantities. State the sampling budget, the grid and time resolution, the preparation, every repeated circuit and any augmented-Lagrangian or refinement work with the result. Reproducing a published table also needs the configuration the authors ran and their data, which agreement on a different model does not supply.

## Terms {#terms}

This guide, the augmented-Lagrangian layer, box refinement and their docstrings use these words in narrow senses.

| Term | Meaning in NWQLib | Code |
| --- | --- | --- |
| layer, round, level | A layer of QHD is a function that runs a sequence of QHD `Plan` objects, `solve_augmented_lagrangian` or `refine_box`. A round is one step of the augmented-Lagrangian layer, and a level is one QHD `Plan` of a box refinement on one box. Details in the note below the table. | `algorithms/qhd/_outer.py`, `algorithms/qhd/onehot_schedule.py` `hopping_layers` |
| layer work | The augmented-Lagrangian layer's recorded preprocessing and original-function evaluation work, counted against its limits. Details in the note below the table. | `algorithms/qhd/constrained.py` `_setup`, `_admit_layer_work` |
| effective objective L_k | The normalized PHR objective of round k, with the multiplier and penalty terms of Eq. (10.3) of [Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365). It governs the projected outer update, and a round with an inequality representation evaluates it from the original functions at its projected point for `ALEvaluation.effective_value`. | `algorithms/qhd/constrained.py` `_effective_objective`, `_effective_value` |
| inner objective L(x, s), slack coordinate | The objective the round's inner problem uses, with the chosen PHR, quadratic, constant or slack term for each kept inequality. Converted inequalities add normalized nonnegative slack coordinates. Point selection and refinement compare this inner objective before projection to the original variables. [Proposition 54](../mathematics.md#r54) states its relation to $L_k$. | `algorithms/qhd/constrained.py` `_inner_objective`, `_round_problem`, `algorithms/qhd/constrained_records.py` `InnerRepresentation` |
| inner representation, cap scope | `InnerRepresentation` records each kept inequality's form, the ordered slack axes, grid convention, trial costs and the content hash of the inner objective. Its `cap_scope="grid"` refers to the preprocessed original grid and the tabulated representation, with the cap and arithmetic assumptions of [Proposition 54](../mathematics.md#r54). Register and refinement dimensions include its slack axes. | `algorithms/qhd/constrained_records.py` `InnerRepresentation`, `SlackAxis`, `FormTrial` |
| slack cap, slack box | For a kept normalized inequality whose preprocessing tables give the lower bound $\ell_j$, the cap is $U_{0,j} = [-\ell_j]_+$ ([Slack variables for inequality constraints](qhd_constrained.md#slack-variables-for-inequality-constraints)). A zero cap creates no slack axis. Details in the note below the table. | `algorithms/qhd/constrained.py` `_inequality_range`, `_slack_axis`, `algorithms/qhd/constrained_records.py` `SlackAxis` |
| inequality policy, automatic selection | `AugmentedLagrangian.inequality_form` sets the policy, which `InnerRepresentation.policy` records ([Slack variables for inequality constraints](qhd_constrained.md#slack-variables-for-inequality-constraints)). `auto` converts only under `execution="quantum"`, in one deterministic pass through kept inequalities in original order. Under `execution="classical"` or with a user-supplied `GaussianState`, automatic selection keeps every inequality in PHR form. | `algorithms/qhd/constrained_records.py` `AugmentedLagrangian`, `algorithms/qhd/constrained.py` `_round_problem`, `_planned_costs`, `_accepts` |
| planning-only entry | `plan_augmented_lagrangian(problem, *, qhd, options, execution, shots, seed)` returns `(preprocessing, representation, plan)` for an unrefined round 0 ([Slack variables for inequality constraints](qhd_constrained.md#slack-variables-for-inequality-constraints)). | `algorithms/qhd/constrained.py` `plan_augmented_lagrangian` |
| tentative and safeguarded multipliers | The tentative multipliers are `lambda+ = lambda + rho h` and `mu+ = max(0, mu + rho g)` at the point of a round. The next round uses them clipped to `MultiplierBounds`, the safeguarded multipliers, or unchanged without bounds. | `algorithms/qhd/constrained.py` |
| normalized residual, normalized infeasibility | A residual divided by its scale, $h_i/s_{h_i}$ or $g_j/s_{g_j}$. The normalized infeasibility is `max(||h||_inf, ||g_+||_inf)` over the normalized residuals. | `algorithms/qhd/constrained.py` |
| complementarity measure, penalty measure | Both are computed from normalized residuals. The complementarity measure `max(||h||_inf, max_j |min(-g_j, mu+_j)|)` with the tentative multipliers is the left side of the stopping test of [Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365), Eq. (10.7). The penalty measure `max(||h||_inf, ||V||_inf)` with $V_j = \min(-g_j, \mu_j/\rho)$ decides whether the penalty grows (Eq. (4.9)). | `algorithms/qhd/constrained.py` `_update` |
| point rule | The rule by which a layer reads one point from a QHD result, `most_probable`, `best_observed` or `mode_or_mean`. | `algorithms/qhd/_outer.py` |
| joint point, projected point | A converted QHD inner problem reads coordinates (x, s). The outer point is its projection x. The recorded point probability and mode tie diagnostics describe the joint point, while f, h, g and the PHR value are evaluated at x. | `algorithms/qhd/constrained.py` `_projected`, `algorithms/qhd/constrained_records.py` `ALEvaluation` |
| candidate, most probable point | The candidate is the observed valid point with positive weight that has the least evaluated objective. The most probable point describes the readout's mode representative, and the two can be different points. Details in the note below the table. | `algorithms/qhd/method.py` |
| tie window, tie-window ceiling | The bound `probability_difference_window` on the error of a computed difference of two probabilities. A classical evaluation records the window of its Plan's state budget as `tie_window_ceiling`, an upper limit that the window it observes must not exceed. Details in the note below the table. | `_validation.py` `probability_difference_window`, `algorithms/qhd/method.py` |
| observed state budget | The state budget of `theory_flavor="split_step"` that weights each phase-angle error by the state's own mode and point probabilities. It is at most the Plan's budget. | `algorithms/qhd/split_step.py` `evolve` |
| absorption, preprocessed box | Absorption turns a one-variable linear inequality into a box bound (`absorb_bounds=True`). The preprocessed box is the original-coordinate box after absorption. Each round starts from that x box and appends its selected slack boxes to form the inner box. | `algorithms/qhd/constrained.py` |
| run directory, outer record | A run directory is the directory given to a layer as `directory=`. It holds the inner Runs, the problem and the outer record, `controller.json`, which keeps the arguments, the configuration of the backend of every inner Run and the completed rounds or levels, together with a constrained round's saved inequality representation, and is saved by writing a temporary file and renaming it. | `algorithms/qhd/_durable.py` |
| unfinishable Run | An inner Run that cannot finish without new work counted against its limits. This happens when its preparation failed or was interrupted after its work was counted, or when its measurement or classical evolution cannot deliver its outcome, such as an interrupted local evolution or a lost acknowledgement that the backend cannot reconcile ([Continue an interrupted constrained run](qhd_constrained.md#durable-constrained-runs)). | `algorithms/qhd/_durable.py` `unrecoverable` |
| search model, potential gain | A search-model level solves the dimensionless objective $\kappa (F(a + D u) - c)/E$ on the unit box, and $\kappa$ is its potential gain. | `algorithms/qhd/refinement.py` |
| relative objective | $F - C$, the objective minus the constant term C of the first level's expansion. Refinement compares its recorded values between levels and split regions, and the least recorded relative value wins across completed levels, with the earlier level winning an exact tie. Details in the note below the table. | `algorithms/qhd/refinement_records.py` `RefinementLevel` |
| level `conditioning` | The sum of the largest absolute table values of a level divided by E, the sum of their ranges. For a search-model level it shows how much of the normalized potential can be rounding, and for a physical level how much of the potential variation can be rounding. Both the unscaled and the solved tables carry rounding of about `u_fp kappa conditioning` relative to the recorded objective. | `algorithms/qhd/refinement_records.py` `RefinementLevel` |
| level `numerically_unresolved` | Whether `4 u_fp conditioning >= 1`, the scale at which the estimated table rounding covers the whole normalized potential of a search-model level, or the whole objective variation of a physical level. It is a scale diagnostic, not an error bound, and it neither stops the refinement nor changes the selection. | `algorithms/qhd/refinement_records.py` `RefinementLevel` |
| width floor | The side length at which the rounded midpoints of adjacent grid coordinates no longer all lie strictly between them, with the first and last strictly inside the ends of the side. A level at its width floor stops the refinement. | `algorithms/qhd/refinement.py` |
| stall split, valley, resolution screen | A stall split divides a level whose box stops changing between two peaks of one axis marginal, at the valley between them, and continues on one side. The resolution screen accepts only valleys that the readout resolves, by the tie window or, for counts, a Hoeffding threshold. | `algorithms/qhd/refinement.py` |
| support expression, support table | A support expression holds the terms of the expanded objective whose variables form one support set S. Its support table holds its values on the grid tuples of S as one float64 array in C order, first variable of S most significant, which planning evaluates once and every grid computation reads by index, together with the minimum, maximum and largest magnitude taken from it. | `algorithms/qhd/objective.py` `ObjectiveDecomposer`, `algorithms/qhd/records.py` `SupportValues` |
| step weights, step averages | The step weights $(t_k, a_k, b_k)$ are the schedule values that step k applies under the coefficient rule. The step averages `A_k/dt` and `B_k/dt` of the interval integrals are the weights of the integrated rule. | `algorithms/qhd/schedules.py` `step_weights` |
| kept state | The final state saved with `keep_state=True`, whose global phase the phase rules of planning govern. | `algorithms/qhd/method.py` `QHD` |
| running phase total, identity event | The running phase total is the physical phase of a compiled QHD product, the sum of the identity parts that its blocks omit, with its rounding allowance. An identity event is one of those contributions, such as the identity part of one number projector. Details in the note below the table. | `algorithms/qhd/onehot_schedule.py`, `algorithms/qhd/method.py` |
| error sources | The entries of `QHDCircuitResources.error_sources`, one per error source of a circuit against its finite model, each with its status. | `algorithms/qhd/resources.py` |
| normal range, range rule, range check, lower-range omission | The normal range holds the binary64 magnitudes from the smallest normal number, $2^{-1022}$ (`sys.float_info.min`), to the largest binary64 number (`sys.float_info.max`). The range rule requires a formed product, quotient or power-of-two scaling to be exactly zero or in the normal range, and the range check is planning's check of that rule. Details in the note below the table. | `algorithms/qhd/validation.py`, `algorithms/qhd/records.py` `QHDRangeOmissions` |
| rotation classification | The classification of a circuit's rotations into Clifford gates, exact T gates and arbitrary rotations by their binary64 angles. | `algorithms/qhd/resources.py` `rotation_population` |
| Walsh block | One occurrence of a Walsh-rotation diagonal in a binary step, a support table or a kinetic phase. | `algorithms/qhd/binary.py` |
| link, wrap link | A link is a pair of neighboring grid points of one variable, which one hopping term of the one-hot kinetic operator couples and one step of the amplitude chain connects. The wrap link joins $x_{K-1}$ and $x_0$ of the periodic grid. | `algorithms/qhd/grid.py` |
| structured preparation, amplitude chain | The structured preparation is the library's exact initial-state circuit of each encoding. On the one-hot encoding it is the amplitude chain. Each link has one controlled RY and one CX, or three CX after decomposing the controlled RY. | `algorithms/qhd/initial_state.py` `append_amplitude_chain` |

### Notes on the terms

**layer, round, level.** Layer has a second sense. In the circuit construction of the one-hot kinetic step, a layer is a set of disjoint links applied as one commuting factor. A round consists of its QHD solve or refinement with the multiplier and penalty update that follows. The transform level count `ell_tr` of `theory_flavor="split_step"`, `ceil(log2 K)` for the FFT, is a quantity unrelated to a refinement level (`split_step.transform_levels`).

**layer work.** Preprocessing includes a nominal expansion-term count, support-table work $K^r (N+r)$ and original summand scans, with a whole-term scan when needed. A point evaluation with N tree nodes in $d$ original coordinates costs $N+d$ units. The layer charges preprocessing once. Each round checks the remaining `max_work` for its point evaluations and optional derivatives. Further refinement levels and splits check the additional points when needed. The work and memory of arbitrary SymPy rewriting are outside this count. QHD planning and the trials of inequality representations have separate checks.

**slack cap, slack box.** A Dirichlet slack box has upper end $U = U_0$. A periodic slack box uses the upward-rounded margin $U \ge K/(K-1) U_0$, so the ideal last node $U(1-1/K)$ reaches $U_0$. The cap conditions and the arithmetic qualification are in [Proposition 54](../mathematics.md#r54).

**candidate, most probable point.** QHD evolves a state on a finite grid and reports its valid readout outcomes. The most probable point can be below the computed maximum within the numerical tie window. [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Sec. V, call the grid point of largest probability the candidate solution, which NWQLib calls the most probable point.

**tie window, tie-window ceiling.** The mode representative is the first observed valid grid point with positive weight in lexicographic order whose computed probability deficit from the maximum over that same set of points passes the numerical tie window. Its computed probability can therefore be below the maximum.

**relative objective.** Within a constrained round, F is the round's inner objective, $L_k$ under the PHR policy and L(x, s) with an inequality representation. Within a level, `best_observed` selects the least observed table value of that level's solved objective, including its search normalization when selected.

**running phase total, identity event.** On the binary encoding, the running phase total holds the objective constant's phase alone, since the diagonal blocks keep their identity phases. [Fault-tolerant resources](qhd_resources.md#fault-tolerant-resources) states how the objective constant enters the error sources.

**normal range, range rule, range check, lower-range omission.** A lower-range omission drops a contribution formed from objective data or the initial state whose exact value would be nonzero and below the normal range, and adds its exact action to the error sources.

## Measured evidence

The measurements that this guide quotes ran with Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1, SymPy 1.14.0, Qiskit 2.5.2 and Aer 0.17.2 on macOS arm64, unless the table states otherwise. The [analytic rotation counts](qhd_resources.md#rotation-counts) use the Qiskit 2.6.0 gate definitions.

| Measurement and section | Settings that the text does not state |
| --- | --- |
| First- and second-order products on an 8-by-8 periodic grid ([Scientific model and ordering](qhd_model.md#scientific-model-and-ordering)) | Box `[0, 1.6) x [-0.7, 1.1)`, objective `3(x - 0.2)² + 2(y + 0.1)² + 0.7 x y + 0.2 cos(3x)`, the uniform initial state, which is the kinetic ground state of the periodic grid, the exact QFT and no pruning. The fidelity is $\lvert\langle\psi_{\rm ref}\vert\psi\rangle\rvert^2$ of normalized states, with `theory_flavor="schrodinger"` at the same step weights as the reference. |
| Convergence of the two coefficient rules ([Schedules and coefficient rule](qhd_model.md#schedules-and-coefficient-rule), [Split-step classical evaluation](qhd_model.md#split-step-classical-flavor)) | Quadratic schedule with gamma 0.3, step counts 16 to 256. The error is the phase-aligned 2-norm distance from a DOP853 solution with relative tolerance 2e-12. |
| Planning work of `theory_flavor="schrodinger"` and `theory_flavor="split_step"` ([Split-step classical evaluation](qhd_model.md#split-step-classical-flavor)) | Planning only, with `max_work = 1e20` and `max_bytes = 1e12` so that planning reports the count instead of rejecting the `Plan`, and the quadratic schedule with gamma 0.3 or `ShiftedCubicSchedule(s=2e-4)` where the text names it. |
| `theory_flavor="schrodinger"` and `theory_flavor="split_step"` at a common state error ([Split-step classical evaluation](qhd_model.md#split-step-classical-flavor)) | Details in the note below the table. |
| Augmented-Lagrangian runs on constrained Rastrigin with `theory_flavor="split_step"` ([Split-step classical evaluation](qhd_model.md#split-step-classical-flavor)) | Constrained Rastrigin of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Eqs. (17)–(18), the `most_probable` point, refinement of at most three levels per round with gain 8, `max_no_improve=2` and mass threshold 0.99, penalty from 1, at most 15 rounds, normalized tolerance 1e-6 and `max_work = max_bytes = 10**10`. |
| Defaults of the initial state, the point rule and the stopping test ([Initial states and preparation](qhd_model.md#initial-states-and-preparation), [Constrained problems](qhd_constrained.md#constrained-problems)) | Details in the note below the table. |
| Feasibility tolerance ([Constrained problems](qhd_constrained.md#constrained-problems)) | Details in the note below the table. |
| Penalty limits of classical planning ([Constrained problems](qhd_constrained.md#constrained-problems)) | The largest projector angle is that of quantum planning at rho = 1024. |
| Slack and PHR planning with eight and fourteen variables ([Slack variables for inequality constraints](qhd_constrained.md#slack-variables-for-inequality-constraints)) | Planning only, through `plan_augmented_lagrangian` with `execution="quantum"`, once with each of `inequality_form="phr"`, `"slack"` and `"auto"`, under `max_work = 100_000_000` and `max_bytes = 10_000_000_000`. |
| Comparison of the three inequality forms ([Slack variables for inequality constraints](qhd_constrained.md#slack-variables-for-inequality-constraints)) | Details in the note below the table. |
| Table II counts of [Liu et al. (2026)](https://arxiv.org/abs/2607.16996v1) ([Circuit synthesis](qhd_model.md#circuit-synthesis)) | Planning only, with first-order steps and midpoint weights. |
| Windows evaluated from their formulas ([Readout](#readout)) | The 3-by-3 grid with 80 steps gives 9.0e-12 at T = 1 and 1.3e-11 at T = 10. The Aer windows are those of the formula for 36, 98 and 190 circuit instructions. Each is a first-order bound, not a measured error. |
| Split-step windows and budgets ([State budgets](qhd_limits.md#state-budgets), [Window sizes](qhd_limits.md#window-sizes)) | Details in the note below the table. |
| Phase-error budgets of the running phase total ([Numerical guarantees](qhd_limits.md#objective-constant-and-running-phase-total)) | The Ackley replication is the two-dimensional Ackley function on [-5, 5]² mapped to the unit square, on the one-hot Dirichlet interior grid with T = 10, `theory_flavor="ir_product"` with `keep_state=True`, seed 7 and `max_work = 1e18`. The c = 1e17 case is `x² + c` with $K=3$, `QuadraticSchedule(gamma=0.0)`, two steps and T = 2. |
| Planning byte counts ([Planning limits](qhd_limits.md#planning-limits)) | Details in the note below the table. |
| Cost of the Clifford distance bound ([Fault-tolerant resources](qhd_resources.md#fault-tolerant-resources)) | Apple M3 Max, best of three runs, on 20,000 distances and on the 155,063 rotations of the one-hot Ackley circuit of [Liu et al. (2026)](https://arxiv.org/abs/2607.16996v1) at $K=64$ under `CubicSchedule(s=1)`, with E = 1e-4. |
| NWQEC compilations ([Fault-tolerant resources](qhd_resources.md#fault-tolerant-resources)) | NWQEC 0.1.2. |
| Tightness of the evolution and angle-formation bounds ([Fault-tolerant resources](qhd_resources.md#fault-tolerant-resources)) | Details in the note below the table. |
| Platform assumptions of the error sources ([Fault-tolerant resources](qhd_resources.md#fault-tolerant-resources)) | Full test suites on macOS arm64 and Linux aarch64. The Linux host had the same Python and package versions. The suites include the angle-formation and AQFT tests against exact evaluations. |
| Spatial models of the binary circuit ([Explicit verification](#explicit-verification)) | T = 1, the quadratic schedule with gamma 0.3 and midpoint weights. The references are DOP853 solutions of the same models with relative tolerance 2e-12. |
| Refinement examples ([Box refinement](qhd_refinement.md#box-refinement)) | Seed 7, seed 3 for the example with exact quantum readout and seed 11 with at most seven levels for the added-constant example. The gain comparison of the default used `max_work = max_bytes = 10**10`, and the sampled Ackley runs drew 256 outcomes per level from each computed distribution with seeds 7, 19 and 43. |

**`theory_flavor="schrodinger"` and `theory_flavor="split_step"` at a common state error.** The comparison used rho 1, 8, 64 and 512. The reference is the split-step product with 16,384 steps, within 2.1e-7 of 8,192 steps, and within 5.4e-8 of a DOP853 solution on four checked cases. A step count qualifies when its error plus that reference difference is below the target, and each ratio compares the least wall times among the qualifying step counts, from one timing per run that includes planning. The references of `ShiftedCubicSchedule(s=2e-4)` use 49,152 steps at $K=64$ and 65,536 at $K=32$.

**Defaults of the initial state, the point rule and the stopping test.** The runs used `theory_flavor="schrodinger"` with T = 10 and 200 steps, and `theory_flavor="split_step"` with 3,200 steps for constrained Rastrigin and 320 for the equality problem of [Proposition 51](../mathematics.md#r51), both with the quadratic schedule (gamma 0.3), midpoint weights and `max_work = max_bytes = 10**10` per solve.

Standalone refinement ran at most ten levels, with `max_no_improve=10` for the initial-state comparison and 2 for the point-rule comparison. Each augmented-Lagrangian round refined at most three levels with gain 8, `max_no_improve=2` and mass threshold 0.99, from penalty 1, for at most 15 rounds at normalized tolerance 1e-6. Sampled runs drew 256 outcomes per level from each computed distribution with seeds 7, 19 and 43, by composing one-level classical solves.

The stopping comparison continued each run to a stop on the penalty measure of Eq. (4.9) of [Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365). Its five problems with exact readout were constrained Rastrigin, the unit disk ($K=16$), the off-grid equality `x + y = 0.3` ($K=7$), the mixed-scale problem ($K=7$) and that equality problem, and its six sampled runs were that equality problem and constrained Rastrigin with the three seeds.

**Feasibility tolerance.** The runs used classical execution on the Dirichlet interior grid with `KineticGroundState` and `QuadraticSchedule(gamma=0.3)`, refinement in every round with the search model, gain 8, at most three levels and mass threshold 0.99, T = 10, `theory_flavor="schrodinger"` at 200 steps and `theory_flavor="split_step"` at 3,200. The unit disk used $K=16$ on [-1, 1]² and stopped at round 7, and constrained Rastrigin $K=32$ on [-5, 5]² and round 10.

The `mode_or_mean` disk run used that rule as both the inner point and the refinement point rule, midpoint coefficients, seed 11, `max_iterations=15` and equal feasibility and complementarity tolerances, under both `theory_flavor` values. Its stop under 1e-6 was read from the rounds of the run under 1e-9, because the tolerances enter only the stopping test, and a direct Schrodinger run under 1e-6 stopped after the same 11 rounds with the same violation.

**Comparison of the three inequality forms.** Each case named here minimizes `f = sum_i (x_i - 1/2)**2` on `[0, 1]**n` under one inequality `g <= 0`, and each ran with PHR, forced slack and `auto`.

Twelve of the twenty classical cases use the affine inequality `g = sum_i x_i - n/4` at n = 3, 4 and 6 with $K=4$ and at n = 3 with $K=8$, each on the one-hot Dirichlet interior grid, the one-hot Dirichlet endpoint grid and the binary periodic grid. Two cases at n = 3 on the binary periodic grid with $K=4$ use the squared-coordinate inequality `g = sum_i x_i**2 - 3/8` and the coupled inequality `g = x_0 x_1 + x_1 x_2 + x_0/4 - 1/4`.

The other six use the affine inequality at n = 3 and $K=4$ on the endpoint and periodic grids, with `inner_point="best_observed"`, with `inner_point="mode_or_mean"` or with three-level refinement. The three quantum cases are the affine cases at n = 3 and $K=4$ on the three grids.

Classical cases used `theory_flavor="split_step"` and quantum cases the circuit, both with the finite-difference kinetic, `KineticGroundState`, `QuadraticSchedule(gamma=0.3)`, midpoint coefficients, total time 6, 64 steps, exact readout, seed 7, and `max_work = 200_000_000` and `max_bytes = 268_435_456` per QHD check. The outer layer ran at most eight rounds from zero multipliers and penalty 1, with growth 2, reduction ratio 0.25, `penalty_update="on_insufficient_decrease"`, feasibility and complementarity tolerances `1e-6`, the default `max_penalty` of `1e9`, `absorb_bounds=False`, `stationarity=True`, unit scales and no multiplier safeguard.

Refinement used the search model, gain 8, three levels, `max_no_improve=2`, mass threshold 0.99, the `most_probable` point and no stall split. The quantum cases used the noiseless `AerBackend` with `shots=None`, the simulator-state limit `ExecutionLimits(simulator_memory_mb=256)` and the default 20-qubit simulation cap.

The round-0 planning cases with eight and fourteen variables used `g = sum_i x_i - 3` on the three grids with $K=4$, one step, total time 0.001, `max_work = 100_000_000` and the same `max_bytes`, and gave the same binary periodic values under the limits of the table row on slack and PHR planning with eight and fourteen variables. The trajectories, CX totals, elapsed times, objective gaps and memory figures come from executed runs.

**Split-step windows and budgets.** The runs used seed 7, and seed 1 for the $K=16$ example. The comparisons with 30-, 40- and 50-digit evaluations kept the state (`keep_state=True`) and used mpmath 1.3.0. The five-point example uses `f(x)=x**3/8-x**2/2+x/4+3/8` on the Dirichlet interior grid of `[-1.5,1.5]`, spacing `0.5`, three integrated steps to `T=0.75`, `ShiftedCubicSchedule(s=1e-3)`, the kinetic ground state, `keep_state=True` and seed 7.

The two eight-point periodic spectral examples use `(x-1/3)**2`, `[-1,1)`, three integrated steps and `GaussianState(center=(0.2,), widths=(0.3,))`. The `s=1e-150, T=1` case is rejected and the `gamma=0, T=1e150` case solves. These are `Plan` budget calculations, distinct from the five-point trajectory budget and measured state discrepancy.

**Planning byte counts.** Initial-state calibration used 64-bit CPython 3.12.14 and NumPy 2.5.2 on macOS arm64, with Gaussian states at $d$ = 1 to 3 and $K$ = 2 to 4096 and the kinetic ground state. The `336dK+477d+104+4096(d+1)` byte count covers one-variable grid entries. Peaks were traced with tracemalloc after one warm-up call, with Pydantic 2.13.5. The per-call size was traced with the classical evaluation that computes its generator norms and reads its compiled blocks one at a time, and a second trace of the same cases without the one-hot `ir_product` at $K\ge32$ gave at most 155,938 bytes. The cases are listed in [engineering constants](../ENGINEERING_CONSTANTS.md#budgets-and-mechanical-bounds).

**Tightness of the evolution and angle-formation bounds.** The six-point one-variable comparison used `f(x)=x**2/4+x**3/16+7/8`, four steps, total time `0.5`, Dirichlet `[-3.5,3.5]` or periodic `[-2.5,3.5)`, and a DOP853 reference with relative tolerance `2e-13`. The two-variable binary comparison used four points per axis on `[-1,1)**2`, four steps, total time `0.25`, `f(x,y)=x**2/4+y**2/8+x*y/3+7/8`, `gamma=0.3` and DOP853 relative tolerance `1e-12`. Its recorded ratios were 2.10–5.06 for finite differences and 5.38–11.92 for spectral kinetic energy.

The seven angle-formation cases plan `x**2/3 - x*y/5 + y/7 + 1/9` on the binary periodic grid of `[0, 1.7) x [-1, 1.2)` with three steps to total time `0.45`, `QuadraticSchedule(gamma=0.2)` and the uniform initial state, and compare with exact rational and 60-digit evaluations. The seven cases differ in these settings:

| K | Kinetic model | Synthesis of the potential and the kinetic phase | Order |
| --- | --- | --- | --- |
| 4 | finite difference | Walsh | 2 |
| 4 | spectral | Walsh | 1 |
| 4 | finite difference | dense | 2 |
| 4 | spectral | dense | 1 |
| 2 | finite difference | Walsh | 2 |
| 8 | finite difference | Walsh | 1 |
| 8 | finite difference | dense | 2 |

### Tests against independent references

The library's tests check QHD against independent references:

- 3- and 4-qubit amplitudes against independent finite differences, with the meaning of coordinates and phases.
- On the periodic grid, the classical model against a 30-digit eigendecomposition of an independently built circulant Hamiltonian, the hopping blocks of the circuit against the circulant stencil, exact 4-qubit circuit probabilities against the classical model as the step count doubles, and the grid reference of an augmented-Lagrangian run against an enumeration of the periodic points.
- The split-step evaluation against a 30-digit Strang product whose kinetic exponentials come from eigendecompositions of independently built stencils, the DST-I and Fourier eigenbases and the spectral energies, second-order time convergence against an adaptive ODE solution, exactness of the integrated rule for commuting terms, convergence to `theory_flavor="schrodinger"`, and SciPy's transforms against 80-digit sums.
- The full 4-qubit binary evolution operators, global phase included, against independently written products of both kinetic models for every synthesis choice, bit-reversal choice and product order, and the 6-qubit operators of both models with the default choices. Further binary checks cover the signed square, the CX counts against transpiled circuits, the AQFT bound against the measured truncation error at b = 6, and circuit amplitudes, circuit probabilities and the classical binary product against the independent state.
- Time-step refinement and sampled probabilities on 3- and 5-qubit circuits, and compact number-projector circuits of at most eight qubits.

## Source map

Rows marked standard or NWQLib have no paper location. The docstring of the code named in the row writes out the relation.

| Scientific step | Source and location | Code |
| --- | --- | --- |
| Time-dependent Hamiltonian `exp(phi_t)(-Delta/2) + exp(chi_t) f(x)` | [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1), Eq. (1), p. 3 | `compiler.QHDCompiler` |
| Quadratic schedule $a=1/(1+\gamma t^2)$, $b=1+\gamma t^2$ | [Kushnir et al. (2025)](https://arxiv.org/abs/2409.03121v1), Sec. 2.1, the form it recommends for general nonconvex problems. NWQLib uses this schedule by default and sets $\gamma=0.3$ as an illustrative value. | `schedules.QuadraticSchedule` |
| Cubic schedule $a=2/(s+t^3)$, $b=2t^3$ | [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1), Eq. (C.4), p. 32. [Liu et al. (2026)](https://arxiv.org/abs/2607.16996v1), Eq. (92), write it with s = 1 as QHD-C | `schedules.CubicSchedule` |
| Shifted cubic schedule $a=(2/(s+t))^3$, $b=2t^3$ | [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Eq. (15). Offered for replication with its own name, because its dynamics differ from those of Eq. (C.4) of [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1), which [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1) cite as its source. The code of [Liu et al. (2026)](https://arxiv.org/abs/2607.16996v1) runs this form as `qhd-c` for the QHD-C schedule of their Eq. (92), and with s = 1 only this form reproduces the Rz counts of their Table II | `schedules.ShiftedCubicSchedule` |
| Midpoint and integrated coefficient rules | NWQLib choice. The integrated step exponents are the first Magnus term of $H(t)$. [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1), Eq. (E.3) and Algorithm 1, use the left endpoint | `schedules.step_weights`, `compiler.QHDCompiler` |
| Interval integrals without cancellation, 16-point Gauss–Legendre panels for cubic A | NWQLib derivation in the code's docstrings | `schedules.QuadraticSchedule.kinetic_integral`, `schedules.CubicSchedule.kinetic_integral` |
| Central-difference kinetic stencil and diagonal grid potential | [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1), Eqs. (F.7) and (F.9), Remark 6, pp. 46–47, and Eq. (F.15), p. 47, for the potential of d variables | `onehot_schedule.hopping_layers`, `theory.restricted_kinetic_sparse` |
| Vanishing boundary values and the endpoint mesh | [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1), text after Eq. (F.4) and Eq. (F.5), p. 46 | `grid.OneHotGrid` |
| Periodic grid, wrap link and circulant kinetic matrix | [Liu et al. (2026)](https://arxiv.org/abs/2607.16996v1), Sec. III, Eq. (12), whose one-hot hopping includes the wrap term `X_(N-1) X_0 + Y_(N-1) Y_0`, and the grouping of its hopping strings into two commuting layers in the same section. The endpoint-exclusive coordinates are the mesh of [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1), Eq. (E.1), p. 43, and Algorithm 1 step 1, p. 44, which assumes a periodic boundary condition on the box (p. 44). The even-K condition is NWQLib's, derived in the code's docstrings | `grid.OneHotGrid`, `onehot_schedule.hopping_layers`, `theory.restricted_kinetic_sparse`, `method.QHD` |
| Sum over variables and the constant stencil diagonal as a phase | [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1), sentence introducing Eq. (F.14), p. 47 | `onehot_schedule.OneHotSchedule._step_phases` |
| One-hot occupation operators and the single-variable potential | [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Sec. IV.A, Eqs. (9)–(10), p. 5 | `onehot_schedule.OneHotSchedule.blocks` |
| Products of single-variable operators for product terms | [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Sec. IV.A, text after Eq. (10), p. 5 | `onehot_schedule.OneHotSchedule.blocks` |
| General support term tabulated over its grid tuples | NWQLib extension of the products of single-variable operators for product terms | `objective.ObjectiveDecomposer`, `onehot_schedule.OneHotSchedule.blocks` |
| Expansion that holds each exponential whole | NWQLib choice, with the binary64 range argument in the code's docstring | `objective.expand_holding_exponentials` |
| Special functions of an objective | SciPy `scipy.special`, each entry compared with mpmath at finite real grid points | `validation._lambdify_objective` |
| Regrouping a product of exponential factors and powers of positive constants | NWQLib choice, with the identity, its domain and its numerical qualification in the code's docstring | `validation._combined_product` |
| Expansion about the box point nearest the origin | NWQLib choice against cancellation, explained in the `expansion_centers` docstring | `objective.expansion_centers`, `compiler.QHDCompiler._objective_grid_values` |
| XX+YY hopping between neighboring one-hot states | Standard two-qubit identity | `onehot_schedule.hopping_layers` |
| First-order step with potential applied before kinetic | [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1), Eq. (E.3), p. 43, and Algorithm 1 step 5, p. 44 | `onehot_schedule.OneHotSchedule.blocks` |
| Default second-order step and odd/even link layers | Standard symmetric (Strang) splitting. [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1), Algorithm 1, use a first-order step. [Liu et al. (2026)](https://arxiv.org/abs/2607.16996v1), Sec. V A, build first- or second-order steps and split the one-hot hopping into even and odd link layers, as in their Eq. (13) | `onehot_schedule.OneHotSchedule.blocks`, `onehot_schedule.hopping_layers` |
| Uniform initial superposition | [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1), Algorithm 1 step 3, p. 44 | `initial_state.UniformState` |
| Kinetic ground state $\sin(\pi(i+1)/(K+1))$ on both Dirichlet grids | Standard eigenvectors of the tridiagonal stencil, derived in the code's docstring | `initial_state.KineticGroundState` |
| Gaussian warm start, its shifted exponents and its error bound | [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1), Algorithm 1 step 3, p. 44, name a Gaussian state as one possible start. NWQLib record for the Gaussian start of the code of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), with the derivation in the code's docstrings | `initial_state.GaussianState`, `initial_state._gaussian_beta` |
| Structured one-hot preparation: the amplitude chain, its zero-tail stop, its lower-range cutoff and its $3n_{\rm link}$ CX count, with $n_{\rm link}$ the number of links in the circuit | Standard linear W-state construction, generalized to nonnegative amplitudes in the code's docstring. The cutoff and its error are an NWQLib derivation in the code's docstring | `initial_state.append_amplitude_chain`, `initial_state.chain_selection`, `initial_state.chain_links` |
| Classical start vector and its construction error | NWQLib derivation in the code's docstrings | `initial_state.restricted_state`, `initial_state.restricted_state_error` |
| Number-projector phase and its CX count | Phase diagonal: [Shende et al. (2006)](https://arxiv.org/abs/quant-ph/0406176v5), Theorem 7, p. 10, with $2^k$ CX for a multiplexed Rz of k select bits by the count after their Theorem 8, p. 11. Multi-controlled phase: Qiskit's `MCPhaseGate` definition, no paper location | `nwqlib.subroutines.hamiltonian_evolution.pauli_evolution.structured_number_projector_provider` |
| Arbitrary rotations and exact T gates of the built circuit | Qiskit 2.6.0 gate definitions, including `synth_mcx_n_dirty_i15` and the construction of [da Silva and Park (2022)](https://doi.org/10.1103/PhysRevA.106.042602) in `synth_mcp_noaux_sp22`, and the phase-diagonal multiplexor, counted in the code's docstrings | `resources.rotation_population` |
| Clifford distance $2\sin(\lvert\delta\rvert/4)$, budgeted replacement and even split of the synthesis budget | Standard identities, derived in the code's docstrings | `resources.clifford_distance`, `resources.synthesis_projection` |
| Leading-order T count `3 log2(1/eps)` per synthesized rotation | [Ross and Selinger (2016)](https://arxiv.org/abs/1403.2975v3), typical T count of one Rz approximation | `resources.T_PER_PRECISION_BIT`, `resources.synthesis_projection` |
| Splitting bounds of the one-hot and binary first- and second-order products | [Childs et al. (2021)](https://doi.org/10.1103/PhysRevX.11.011020), [arXiv:1912.08854v3](https://arxiv.org/abs/1912.08854v3), Sec. 5.1, Propositions 15–16, Eqs. (145) and (152), applied to the operator groups of the circuit in the code's docstring | `evolution_bounds.evolution_bound` |
| Time-ordering and midpoint-quadrature bounds of a step, with the schedules' derivative bounds | Duhamel's identity and the midpoint-rule remainder ([Proposition 39](../mathematics.md#r39)), with the schedules' bounds in [QHD schedule values, integrals and derivative bounds](../mathematics.md#qhd-schedule-arithmetic) | `evolution_bounds._schedule_terms`, `schedules.QuadraticSchedule.derivative_bounds` |
| Commutator bounds from table ranges, link differences and the layer graph | Standard norm inequalities, derived in the code's docstrings | `evolution_bounds._norm_inputs`, `evolution_bounds._graph_constants` |
| Coefficient residual of the stored step exponents | Exponential perturbation inequality with exact midpoint and rational-integral discrepancies and the schedules' documented integral error, derived in the code's docstring | `evolution_bounds._coefficient_term` |
| Block-angle formation, omitted blocks, hopping parameters, the circuit's phase assignments and structured preparation | NWQLib derivations in the code's docstrings, with Qiskit 2.6.0's `rem_euclid` phase setter | `onehot_schedule.OneHotSchedule.summary`, `circuit_errors.phase_allowance`, `circuit_errors.preparation_error` |
| Binary angle formation: Walsh coefficients, kinetic coefficients and energies, dense phases and QFT angles | Butterfly rounding: [Higham (1993)](https://doi.org/10.1137/0914050), Sec. 3, Eq. (3.6), p. 788, and the pairwise summation bound of [Higham (2002)](https://doi.org/10.1137/1.9780898718027), Sec. 4.2, Eq. (4.6), p. 83. The enclosures and the stage chain are NWQLib derivations in the code's docstring | `circuit_errors.binary_angle_formation`, `circuit_errors.binary_phase_allowance` |
| Position measurement and valid/invalid register decoding | [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1), Algorithm 1 step 6, p. 44. Invalid-mass accounting is NWQLib's | `decoding.decode_onehot_basis_index`, `decoding.decode_basis_index`, `method._summarize` |
| Binary register, its decoding and the variable-axis permutation to lexicographic order | NWQLib, derived in the code's docstrings | `binary.decode_register_index`, `binary.lexicographic_register_array`, `binary.address_table` |
| QFT circuit and its bit reversal | [Nielsen and Chuang (2000)](https://assets.cambridge.org/97805216/35035/frontmatter/9780521635035_frontmatter.pdf), Sec. 5.1 and Fig. 5.1, in the gate order of Qiskit's `synth_qft_full` | `binary.qft_gates` |
| Relabeled phase table between the swap-free QFT and its inverse | NWQLib derivation, `W^dagger R D R W = F^dagger D F` | `binary.kinetic_table` |
| Approximate QFT | [Coppersmith (2002)](https://arxiv.org/abs/quant-ph/0201067v1). The operator-norm bound per QFT and its accumulation over conjugations are NWQLib's | `binary.qft_error_bound`, `binary.compile_binary_steps` |
| QFT sign of the binary kinetic factor | NWQLib derivation, `E_(-k mod K) = E_k` for both periodic energies | `binary.kinetic_table` |
| Quadratic low-momentum kinetic phase and its Pauli expansion | [Liu et al. (2026)](https://arxiv.org/abs/2607.16996v1), Sec. IV E, Eqs. (89)–(91), where Eq. (90) writes the unsigned index. NWQLib uses the signed index, the low-momentum form of Eq. (89) | `binary.signed_square_walsh` |
| Pauli expansion of the finite-difference kinetic phase | NWQLib derivation | `binary.kinetic_walsh` |
| Walsh expansion of a support-local diagonal, one parity-ladder rotation per Z string | [Liu et al. (2026)](https://arxiv.org/abs/2607.16996v1), Sec. IV A, Eqs. (53)–(54), with the rotation of Eqs. (57)–(58) and its CX count in the sentence after them. The CX count, the pruning rule and the per-table `min_cx` choice are NWQLib's | `binary.walsh_coefficients`, `binary.PhaseTable.synthesize` |
| Exact phase diagonal of a support table or kinetic phase, $2^n-2$ CX | [Shende et al. (2006)](https://arxiv.org/abs/quant-ph/0406176v5), Theorem 7, p. 10, with $2^k$ CX for a multiplexed Rz of k select bits by the count after their Theorem 8, p. 11 | `binary.PhaseTable.dense_cx`, `nwqlib.subroutines._multiplexors.append_control_diagonal_phases` |
| Classical binary product and its roundoff budget | NWQLib derivation in the code's docstrings | `theory.run_binary_product`, `theory.binary_product_state_error` |
| Most probable valid point and its tie window | NWQLib derivation in the docstrings of the named code | `method._summarize`, `method._readout_window`, `split_step.evolve` (observed split-step budget), `nwqlib._validation.probability_difference_window`, `nwqlib._validation.native_state_error`, `nwqlib.execution.PreparedArtifact.state_error` |
| Conditional position mean and standard deviation | [Liu et al. (2026)](https://arxiv.org/abs/2607.16996v1), Eq. (94), as expectations in the final state. The conditioning on a valid outcome is NWQLib's. Computed on demand and reported, not used as an agreement or success criterion, because distributions with equal moments can differ in total variation by 1 | `records.QHDAnalysis.position_mean`, `records.QHDAnalysis.position_standard_deviation` |
| Restricted Schrodinger reference | Standard exponential midpoint rule under the midpoint coefficient rule, and the first Magnus exponent of each step under the integrated rule | `method._evolve_restricted` |
| Objective constant as one global phase of `theory_flavor="schrodinger"` and `theory_flavor="split_step"` | NWQLib derivation in the code's docstring. $cI$ commutes with every step operator, so it factors out exactly | `method._constant_phase`, `method._admit_constant_phase`, `split_step.potential_diagonal` |
| Phase-error budget of the compiled physical phase and the pi rule for kept circuit-route states | NWQLib derivation in the code's docstrings. Details in the note below the table. | `onehot_schedule._Neumaier`, `method._compiled_phase_allowance`, `method._native_phase_allowance`, `method._admit_compiled_phase`, `binary.compile_binary_steps`, `binary.kinetic_identity_enclosure` |
| Range rule of planning and upward evaluation of budgets | [Higham (2002)](https://doi.org/10.1137/1.9780898718027), Theorem 2.2 and Eq. (2.4) for the relative rounding of a result in the normal range, and Eq. (2.8) for gradual underflow. Evaluating each budget upward, one binary64 number above each rounded sum, product or quotient, is NWQLib's rule, stated in the code's docstrings | `validation._normal_range`, `method._add_up` |
| Lower-range omission of contributions formed from objective data and the initial state, and their errors | NWQLib derivation in the code's docstrings, from `||exp(-i a G) - I|| <= |a| ||G||` for Hermitian G, the projector split `P = (P - 2**-s I) + 2**-s I` and the distance of a shortened amplitude chain | `validation._underflows`, `onehot_schedule.OneHotSchedule`, `binary.walsh_admission`, `binary.PhaseTable.synthesize`, `initial_state.chain_selection`, `records.QHDRangeOmissions` |
| State budget, mass window and tie window of the classical evaluations | [Al-Mohy and Higham (2011)](https://doi.org/10.1137/100788860), Algorithm 3.2, Eqs. (3.5)–(3.15), Table 3.1, Lemma 4.1 and Eq. (4.7), with the NWQLib first-order derivation in the `expm_multiply_call_roundoff` and `expm_multiply_state_error` docstrings. The stored-table Schrodinger budget is the NWQLib derivation in the `method._schrodinger_step_bounds` and `method._schrodinger_state_error` docstrings, the split-step budget the one in the `split_step.state_error` docstring, and the direct one-hot product budget the one in the `theory.onehot_product_state_error` docstring | `method._host_state_error`, `method._schrodinger_state_error`, `method._schrodinger_step_bounds`, `method._schrodinger_kinetic_bounds`, `theory.onehot_product_state_error`, `method._generator_norms`, `method._host_tie_window`, `initial_state.restricted_state_error`, `nwqlib._validation.expm_multiply_state_error`, `nwqlib._validation.state_mass_window`, `split_step.state_error` |
| Split-step product with the kinetic factor in its eigenbasis | [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1), Eq. (C.3), p. 32, the first-order pseudo-spectral step with left-endpoint weights. The symmetric placement is the splitting of [Strang (1968)](https://doi.org/10.1137/0705041), chosen because it is second order with the same number of transforms per step. The time-error terms and the equal potential halves of the integrated rule are NWQLib's derivation in the module docstring | `split_step.evolve`, `method._evolve_restricted` |
| DST-I and Fourier eigenbases of the stencils and the signed spectral index | Standard eigenvector identities, derived in the code's docstring. The orthonormal conventions are those of SciPy's `scipy.fft.dst`, `fft` and `fftfreq` | `split_step.kinetic_eigenvalues`, `split_step._transform` |
| Transform accuracy assumption and split-step work and bytes | NWQLib's assumed roundoff constant for SciPy 1.18.1's ducc0.fft backend, checked against 80-digit sums, a nominal work proxy and a byte count with a scratch allowance measured as high-water-mark growth with one transform worker | `split_step.TRANSFORM_ROUNDOFF`, `split_step.sizes` |
| Fidelity reduction roundoff window | NWQLib derivation in the standard rounding model of [Higham (2002)](https://doi.org/10.1137/1.9780898718027), Secs. 2.2, 3.1, 3.4 and 3.6 | `verification._infidelity`, `nwqlib._numerics.normalized_fidelity_with_window` |
| Hamming encoding, not used here | [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1), Definition 7 and Eq. (F.36), p. 55 | none |
| Augmented Lagrangian of equality constraints and the multiplier update | [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Sec. III.B, Eqs. (6)–(8), applied to normalized residuals, so that rescaling a constraint together with its scale leaves every decision unchanged in exact arithmetic, and in binary64 rounding can change a decision near a tie or a threshold ([Constrained problems](qhd_constrained.md#constrained-problems)) | `constrained._effective_objective`, `constrained._update` |
| PHR term of inequality constraints | [Rockafellar (1973)](https://doi.org/10.1007/BF01580138), and [Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365), Eq. (10.3), Sec. 10.1, p. 114. The default `phr` policy uses this term directly. Its constant $-\bar\mu_j^2/(2\rho)$ contributes a global phase and makes $L_k$ equal the normalized objective at an exactly feasible point complementary to the entering multipliers. Eq. (4.3) of Birgin and Martínez differs by the equality and inequality square-completion constants. Converted inner slack terms have the partial-minimization relation in [Proposition 54](../mathematics.md#r54), and the outer update stays PHR at the projected point | `constrained._effective_objective`, `constrained._effective_value`, `constrained._update` |
| Explicit inner slack variables, caps and finite-grid excess | [Proposition 54](../mathematics.md#r54), including its support-table arithmetic qualification and periodic cap margin. The identity concerns partial minimization and does not equate joint QHD dynamics with PHR dynamics | `constrained._inequality_range`, `constrained._slack_axis`, `constrained._branch`, `constrained._inner_objective` |
| Inequality representation selection and projected readout | NWQLib policy. Eligible quantum automatic selection requires no larger planned classical work and CX count with one strict improvement, or an accepted trial with a CX count when current planning is rejected. Inner point rules act on the joint problem and the outer update uses original functions at the projection | `constrained._planned_costs`, `constrained._accepts`, `constrained._round_problem`, `constrained._choose`, `constrained._refined_choice` |
| Initial-grid numerical finiteness check | NWQLib numerical rule. Finite support tables and a represented-range check, supplemented when required by complete supplied-summand scans and an addition bound, with a limit-checked whole-term fallback. Finite rounded values do not prove the exact real domain | `constrained._setup`, `constrained._support_tables`, `constrained._domain_check`, `constrained._addition_certificate`, `constrained._admit_layer_work` |
| Tentative multipliers, penalty test and multiplier safeguard | [Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365), Algorithm 4.1 and Eqs. (4.7)–(4.9), pp. 33–34. Details in the note below the table. | `constrained._update`, `constrained._next_penalty`, `constrained._safeguard` |
| Stopping test and projected-stationarity diagnostic | [Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365), Sec. 10.2.2, Eqs. (10.6)–(10.8), pp. 116–117, applied to normalized residuals and, for Eq. (10.6), in box coordinates. Eq. (10.6) is a diagnostic and not a stop, because a finite-grid minimizer generally has a positive projected stationarity | `constrained.solve_augmented_lagrangian`, `constrained._stationarity` |
| Multipliers in original units | KKT condition of the scaled problem, with the scaling of [Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365), Eq. (10.4) | `constrained.ConstrainedQHDResult.multipliers` |
| Normalized marginals and the per-axis interval of mass $\eta$ | [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Sec. V, Eqs. (12)–(13), p. 7. The paper breaks no ties, and the tie rules are NWQLib's | `refinement._axis_interval` |
| Next box from centered cells of the kept grid points, with faces at the midpoints of adjacent grid coordinates | NWQLib choice. [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Sec. V, Eq. (14), uses left-endpoint cells | `refinement._next_box` |
| Joint box mass lower bound $\max(0,1-\sum_j(1-m_j))$ | Standard union bound | `refinement._joint_mass_bound` |
| Simultaneous selected region coverage from Hoeffding and one-sided Clopper–Pearson bounds, each using half of alpha across all configured levels | NWQLib derives this bound in [Proposition 49](../mathematics.md#r49) from [Hoeffding (1963)](https://doi.org/10.1080/01621459.1963.10500830) and the one-sided bound of [Clopper and Pearson (1934)](https://doi.org/10.1093/biomet/26.4.404). The refinement procedure follows [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Sec. V. | `_coverage.interval_radius`, `_coverage.cp_lower`, `_coverage.bounds_from_counts`, `_coverage.coverage` |
| Search model `kappa (F(a + D u) - c)/E` on the unit box, its rounding budget and the potential gain kappa | NWQLib definition, derived in the code's docstring | `refinement._level_problem`, `_outer.range_bound` |
| Flat level (zero table ranges) and unresolved level (table ranges within the units in the last place of the table values), a resolution rule | NWQLib rule, stated in the code's docstring | `refinement._resolution_stop` |
| Box width floor, the binary64 resolution of adjacent grid coordinates, and the grid's check of its spacing and kinetic coefficient | NWQLib derivations in the code's docstrings | `refinement._resolved`, `grid.OneHotGrid.__post_init__` |
| Stall condition (both end cells above $1-\eta$) and the kept mass of a split, the valley ratio $\min(p_{\rm left},p_{\rm right})/p(v)$ defined under [Box refinement](qhd_refinement.md#box-refinement), its resolution screen (readout window, or Hoeffding's inequality for counts), the cut face and the choice of the lower-scoring side | NWQLib derivations in the code's docstrings | `refinement._stall_split`, `refinement._clearest_valley`, `refinement._valley_admission` |
| Point rules of both layers: the candidate, the most probable point, and the valid-mass mean when its objective is strictly smaller | [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Sec. V, states the most probable point, the default because it keeps a point that the computed distribution defines. The other two rules are NWQLib definitions, derived in the code's docstrings | `_outer.grid_point`, `_outer.mean_point` |

**Phase-error budget of the compiled physical phase and the pi rule for kept circuit-route states.** The NWQLib derivation in the code's docstrings covers the formation of each identity contribution and Neumaier's compensated summation ([Neumaier (1974)](https://doi.org/10.1002/zamm.19740540106)), whose recurrences are those of the cascaded summation of [Ogita et al. (2005)](https://doi.org/10.1137/030601818), Algorithm 4.1. [Ogita et al. (2005)](https://doi.org/10.1137/030601818), Proposition 4.5, bounds the equivalent Algorithm 4.4 by `u |X| + gamma_(M-1)**2 sum_j |x_j|`. The budget uses the slightly larger residual bound `u |X| + (1 + u) gamma_(M-1)**2 sum_j |x_j|` that `onehot_schedule._Neumaier` writes out.

The one-hot total adds the projector identities of each tile of table rows as one correctly rounded `math.fsum`, which multiplies that bound's coefficient by `1 + u` and adds `u sum_j |x_j|`. [Higham (2002)](https://doi.org/10.1137/1.9780898718027), Sec. 4.3, Eq. (4.10), gives a backward error bound for the same class of summation.

For the quantum circuit the derivation also counts each phase assignment's addition, reduction modulo the binary64 tau by Qiskit 2.6.0 and remainder rounding, `2u (Y + |physical_phase|) + 20u (B + 1)`. For the binary encoding, the derivation also covers the formation budget `F_W` of the Walsh identity phases and the reconstruction budget `R_W` of the phases in the circuit.

**Tentative multipliers, penalty test and multiplier safeguard.** The experiment code of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1) increases the penalty after every round. Section III.B, p. 4, of their paper gives the equality-multiplier update in Eq. (8) and cites [Nocedal and Wright (2006)](https://doi.org/10.1007/978-0-387-40065-5) for the choice of a fixed or increasing penalty. That growth is available as `every_iteration`. With the same growth factor the test never gives a round a larger penalty than growth after every round.

A larger penalty can increase the range of the augmented objective and, under `theory_flavor="schrodinger"`, the planning work counted from its generator norm. The range need not grow monotonically because the objective, linear multiplier term and quadratic penalty can cancel.

Clipping keeps the tentative multipliers whenever they lie inside the bounds, the choice of [Birgin and Martínez (2014)](https://doi.org/10.1137/1.9781611973365), Assumption 7.6 (Sec. 7.5, p. 64). Keeping rho when the test holds is the choice that its Theorem 5.2 (p. 42) and Theorem 7.2 with Assumption 7.9 (Sec. 7.7, p. 70) assume. Those convergence results also need a Step 1 point that satisfies the book's Assumption 5.1 (p. 41) or 6.1 (p. 48), which no point rule of the layer proves. In addition, `max_penalty` and the default `multiplier_bounds=None` depart from Algorithm 4.1 as those results assume it. For both reasons the layer claims none of these convergence results.

## Code map {#implementation-map}

- `method.py`: the QHD Method fields, planning (support tables, compiled schedules and operation-size checks), the classical restricted evolution and the readout analysis.
- `records.py`: the planning data of a `Plan` (support tables, compiled schedules, running phase total, pruning and AQFT bounds), the result record with its consistency checks, and the explicit verification options.
- `compiler.py`, `objective.py`, `potential.py`, `schedules.py`: grouping of the objective by variable support, the grid tables evaluated once, and the schedule records with their interval integrals and step weights.
- `onehot_schedule.py`: the one-hot product-formula blocks of each step, derived from the tables and step weights, the counts, phase total and error entries that planning records from them, and `step_blocks`.
- `binary.py`: the binary register order, the QFT gates and their AQFT bound, the Fourier energies of both kinetic models, the Walsh and dense syntheses of the phase diagonals with their CX counts, and the binary step compiler.
- `initial_state.py`, `native.py`: the initial-state records with their classical start vector and its construction error, the state-preparation circuits of both encodings, the Qiskit circuit of either encoding and the restored identity phase.
- `grid.py`, `decoding.py`, `theory.py`: coordinates, spacing, kinetic links and one-hot qubit order, decoding of full-register outcomes of either encoding, the restricted matrices of the classical references and the classical binary product.
- `split_step.py`: the split-step classical evaluation (`theory_flavor="split_step"`), its kinetic eigenvalues and transforms, its state budget and its work and byte counts.
- `archive.py`, `verification.py`: saving and loading, and the explicit grid and fidelity comparisons.
- `constrained.py`, `constrained_records.py`: the augmented-Lagrangian layer, support-table and original-summand preprocessing, inequality representation selection, slack ranges and error records, joint readout and projection, PHR outer updates, refinement of the inner problem, the original-grid reference, and constrained records and archives.
- `constrained.plan_augmented_lagrangian`: preprocessing, representation selection and an unrefined round-0 `Plan` without a Run, for resource planning.
- `refinement.py`, `refinement_records.py`: box refinement over repeated QHD `Plan` objects, its search model, box rule, stall split and stopping, and its options, level records, split record and result.
- `resources.py`, `evolution_bounds.py`, `circuit_errors.py`: the rotation count of the built circuit, the budgeted Clifford replacement and T estimate, the per-circuit error sources and the run totals, the splitting, schedule and coefficient bounds of the compiled product, and the block-angle, omitted-block, phase and preparation entries of the quantum circuit.
- `_outer.py`: the rules that the augmented-Lagrangian layer and box refinement share, namely their common arguments, the random streams of each inner `Plan`, the remainder of the cumulative limits, the counts read from an inner Run, the point that a point rule takes, and how a round's refinement ends the augmented-Lagrangian run.
- `_durable.py`: the run directory of both layers, namely its layout, the outer record, the inequality representation that it saves before measurement and its saving by writing a temporary file and renaming it, the directory lock, the backend of the inner Runs with its saved noise model, the reopening of an unfinished round's or level's Run on resume, and the counts of a Run whose preparation failed with an error.

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Al-Mohy, A. H., & Higham, N. J. (2011). Computing the action of the matrix exponential, with an application to exponential integrators. SIAM Journal on Scientific Computing, 33(2), 488–511. [doi:10.1137/100788860](https://doi.org/10.1137/100788860)
- Birgin, E. G., & Martínez, J. M. (2014). Practical Augmented Lagrangian Methods for Constrained Optimization. SIAM, Fundamentals of Algorithms 10. ISBN 978-1-611973-35-8. [doi:10.1137/1.9781611973365](https://doi.org/10.1137/1.9781611973365)
- Childs, A. M., Su, Y., Tran, M. C., Wiebe, N., & Zhu, S. (2021). Theory of Trotter error with commutator scaling. Physical Review X, 11, 011020. [doi:10.1103/PhysRevX.11.011020](https://doi.org/10.1103/PhysRevX.11.011020) [arXiv:1912.08854v3](https://arxiv.org/abs/1912.08854v3)
- Clopper, C. J., & Pearson, E. S. (1934). The Use of Confidence or Fiducial Limits Illustrated in the Case of the Binomial. Biometrika, 26(4), 404–413. [doi:10.1093/biomet/26.4.404](https://doi.org/10.1093/biomet/26.4.404)
- Coppersmith, D. (2002). An approximate Fourier transform useful in quantum factoring. IBM Research Report RC 19642 (1994). [arXiv:quant-ph/0201067v1](https://arxiv.org/abs/quant-ph/0201067v1)
- da Silva, A. J., & Park, D. K. (2022). Linear-depth quantum circuits for multiqubit controlled gates. Physical Review A, 106(4), 042602. [doi:10.1103/PhysRevA.106.042602](https://doi.org/10.1103/PhysRevA.106.042602)
- Higham, N. J. (1993). The accuracy of floating point summation. SIAM Journal on Scientific Computing, 14(4), 783–799. [doi:10.1137/0914050](https://doi.org/10.1137/0914050)
- Higham, N. J. (2002). Accuracy and Stability of Numerical Algorithms (2nd ed.). SIAM. [doi:10.1137/1.9780898718027](https://doi.org/10.1137/1.9780898718027)
- Hoeffding, W. (1963). Probability Inequalities for Sums of Bounded Random Variables. Journal of the American Statistical Association, 58(301), 13–30. [doi:10.1080/01621459.1963.10500830](https://doi.org/10.1080/01621459.1963.10500830)
- Kushnir, S., Leng, J., Peng, Y., Fan, L., & Wu, X. (2025). QHDOPT: A Software for Nonlinear Optimization with Quantum Hamiltonian Descent. INFORMS Journal on Computing, 37(1), 107–124. [arXiv:2409.03121v1](https://arxiv.org/abs/2409.03121v1) [doi:10.1287/ijoc.2024.0587](https://doi.org/10.1287/ijoc.2024.0587)
- Leng, J., Hickman, E., Li, J., & Wu, X. (2023). Quantum Hamiltonian Descent. [arXiv:2303.01471v1](https://arxiv.org/abs/2303.01471v1)
- Li, M., Fan, L., & Han, Z. (2025a). Quantum Hamiltonian Descent based Augmented Lagrangian Method for Constrained Nonconvex Nonlinear Optimization. [arXiv:2508.02969v1](https://arxiv.org/abs/2508.02969v1)
- Liu, C., Wang, M., Li, M., Zheng, M., Stein, S., & Chen, Y. (2026). Encoding Choices and Fault-Tolerant Resource Estimates for Digital Quantum Hamiltonian Descent. [arXiv:2607.16996v1](https://arxiv.org/abs/2607.16996v1)
- Neumaier, A. (1974). Rundungsfehleranalyse einiger Verfahren zur Summation endlicher Summen. Zeitschrift für Angewandte Mathematik und Mechanik, 54(1), 39–51. [doi:10.1002/zamm.19740540106](https://doi.org/10.1002/zamm.19740540106)
- Nielsen, M. A., & Chuang, I. L. (2000). Quantum computation and quantum information. Cambridge University Press. [ISBN 978-0-521-63503-5](https://assets.cambridge.org/97805216/35035/frontmatter/9780521635035_frontmatter.pdf).
- Nocedal, J., & Wright, S. J. (2006). Numerical Optimization (2nd ed.). Springer, Springer Series in Operations Research and Financial Engineering. ISBN 978-0-387-30303-1. [doi:10.1007/978-0-387-40065-5](https://doi.org/10.1007/978-0-387-40065-5)
- Ogita, T., Rump, S. M., & Oishi, S. (2005). Accurate sum and dot product. SIAM Journal on Scientific Computing, 26(6), 1955–1988. [doi:10.1137/030601818](https://doi.org/10.1137/030601818)
- Rockafellar, R. T. (1973). A dual approach to solving nonlinear programming problems by unconstrained optimization. Mathematical Programming, 5, 354–373. [doi:10.1007/BF01580138](https://doi.org/10.1007/BF01580138)
- Ross, N. J., & Selinger, P. (2016). Optimal ancilla-free Clifford+T approximation of z-rotations. Quantum Information and Computation, 16(11–12), 901–953. [arXiv:1403.2975v3](https://arxiv.org/abs/1403.2975v3)
- Shende, V. V., Bullock, S. S., & Markov, I. L. (2006). Synthesis of quantum-logic circuits. IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems, 25, 1000–1010. [arXiv:quant-ph/0406176v5](https://arxiv.org/abs/quant-ph/0406176v5) [doi:10.1109/TCAD.2005.855930](https://doi.org/10.1109/TCAD.2005.855930)
- Strang, G. (1968). On the construction and comparison of difference schemes. SIAM Journal on Numerical Analysis, 5(3), 506–517. [doi:10.1137/0705041](https://doi.org/10.1137/0705041)
- Wu, Z., Li, M., Zheng, M., Wang, M., Liu, J., Stein, S., Li, A., Chen, Y., & Liu, C. (2026). Benchmarking and Resource Analysis for Augmented-Lagrangian Quantum Hamiltonian Descent. [arXiv:2605.12066v1](https://arxiv.org/abs/2605.12066v1)
