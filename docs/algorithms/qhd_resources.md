# QHD fault-tolerant resources {#fault-tolerant-resources}

For a [quantum Hamiltonian descent (QHD) Plan](qhd_guide.md#what-a-plan-fixes), call `circuit_resources(plan, synthesis_epsilon=E)` from `nwqlib.algorithms.qhd` to estimate the T count for a synthesis budget `E`. Check the [error sources](#error-sources-of-one-circuit) separately. The estimate uses the requested budget. The compiler error remains unknown. [Measured evidence](qhd_guide.md#measured-evidence) gives the environments used for the comparisons.

For $d$ variables with $K$ grid points each, the [one-hot and binary encodings](qhd_model.md#binary-encoding) use different circuits. Keep the grid, step count and synthesis budget fixed when comparing their costs. See [QHD terms](qhd_guide.md#terms) for the support tables and the conventions for error budgets.

## Rotation counts

Planning a one-hot quantum circuit with the structured or no initial-state preparation also records an upper bound on the number of arbitrary rotations of that circuit. The bound is stored next to the CX count as a cost rule (`ResourceLaw`) with metric `arbitrary_rotations` in the `selected_logical` basis. The bound counts the single-axis rotations into which each gate of the circuit expands by its Qiskit 2.6.0 definition, or by NWQLib's phase-diagonal multiplexor. It counts them before any cross-gate simplification or routing, and without classifying an angle.

`circuit_resources` classifies the angles when it is given a synthesis budget. NWQLib's resource totals use the same classification ([resources](../resources.md#selected-laws-and-logical-bases)). The class of a rotation follows from its binary64 angle:

| Binary64 angle of the rotation | Class |
| --- | --- |
| equal to the stored value of $0$, $\pm\pi/2$, $\pm\pi$, $\pm 3\pi/2$ or $\pm 2\pi$ | Clifford gate |
| at $\pm\pi/4$ | exact T gate |
| every other nonzero angle | arbitrary rotation |

A fused hopping link has two rotations at its stored angle. A number projector on s qubits has the following rotations:

| Qubits s of the projector | Rotations |
| --- | --- |
| 1 | 1 |
| 2 | 3 |
| 3 | 7 |
| 4 to 6 | $2^s - 1$, with the phase-diagonal construction |
| 7 or more | $6 s - 9$ angle-dependent rotations of the multi-controlled phase, plus the fixed rotations of its controlled RX gates, which are $8 s - 20$ exact T gates, $4 ((s - 3)^2 - 1)$ arbitrary rotations and four Clifford gates |

From s = 7 the multi-controlled phase is Qiskit's construction of [da Silva and Park (2022)](https://doi.org/10.1103/PhysRevA.106.042602). For example, at s = 8 and a generic angle these are 135 arbitrary rotations and 44 exact T gates, where the $2^s - 1$ formula would give 255 rotations and no T gate.

The amplitude chain adds two rotations per link in the circuit, and for the uniform state the two of its last link are exact T gates. The bound counts all of these rotations, including Clifford and exact T angles. Rotations that `rotation_threshold` removed are absent from both counts. Their possible effect is the pruning entry of the [error sources](#error-sources-of-one-circuit), not a proved zero. With Qiskit's `StatePreparation` the `Plan` records no rotation count, as it records no CX count.

A binary `Plan` records its own rotation count ([circuit synthesis](qhd_model.md#circuit-synthesis)) in the same `selected_logical` basis, so the default resource estimate reports the rotation counts of both encodings. That count includes the rotation gates before angle classification and is therefore an upper bound on the arbitrary rotations of its circuit.

## Clifford replacement and synthesis budget

`circuit_resources(plan, synthesis_epsilon=E)` returns the per-circuit record `QHDCircuitResources` without building, transpiling or compiling a circuit. $E$ is the total operator-norm error budget of one circuit execution for replacing rotations by Clifford gates and for synthesizing the others. It has no default value, because the budget is the user's accuracy choice.

The record holds:

- the arbitrary rotations and exact T gates of the circuit, classified by angle when a synthesis budget is given and `None` without one
- `synthesis`, the budgeted Clifford replacement with its T estimate
- `evolution`, the evolution bound
- `error_sources`, the error sources

Without a budget, `synthesis` is `None`, with no Clifford replacement or T estimate, and no angle is classified. With a budget and a binary `Plan`, the call first checks the work and bytes of classifying its rotations against the `Plan`'s `max_work` and `max_bytes`, and raises `ValueError` when they are exceeded. `run_resources` with a budget checks each inner binary `Plan` the same way while the kept inner Results of the run are in memory ([rotation-count checks](qhd_limits.md#rotation-count-checks)).

With $N>0$ arbitrary rotations, every rotation whose distance $d_C=2\sin(|\delta|/4)$ from the nearest Clifford rotation is at most $q=E/N$ becomes that Clifford rotation. Such a replacement costs no T gate and adds its distance bound to the exact accumulated error $C$. Here $\delta$ is the rotation angle minus the nearest multiple of $\pi/2$, and $d_C$ is the phase-minimized operator distance.

The distance is evaluated outward, in exact rational arithmetic with the binary64 neighbors of $\pi$ and the alternating Taylor bound of the sine. The simpler bound $|\delta|/2$ would be at most 0.65 percent looser and about twice as fast ([measured evidence](qhd_guide.md#measured-evidence)). The enclosure of $\delta$ widens with the multiple of $\pi/2$, so a rotation by a huge angle is replaced only when the budget covers that width.

Let $E$ be the positive finite binary64 synthesis budget and $N$ the initial arbitrary-rotation count. If $N=0$, the replacement threshold and per-rotation tolerance are `None` and the replacement error is zero. For $N>0$, each possible Clifford replacement is tested against the exact rational share $q=E/N$. If $B$ replacements have exact accumulated distance bound $C$ and $M=N-B$ arbitrary rotations remain, the record holds

```math
 E_C=\operatorname{up64}(C),\qquad
 R=\operatorname{down64}(E-E_C).
```

Here $\operatorname{up64}$ and $\operatorname{down64}$ are the directed conversions to binary64, upward and downward. For $M>0$, the per-rotation synthesis tolerance is

```math
 \epsilon_{\rm rot}=\operatorname{down64}(R/M).
```

The subtraction and division are formed from exact rational values before their directed conversion. The synthesis entry of the error sources is the same stored $R$. Consequently the stored fields satisfy

```math
 E_C+M\epsilon_{\rm rot}\le E_C+R\le E.
```

With no remaining arbitrary rotations, no per-rotation tolerance is needed. If $M>0$ but the downward-rounded tolerance is zero, `circuit_resources` and `run_resources` reject that budget, and the `Plan` is unaffected. The stored per-rotation tolerance can be below the initial exact share $q$ because both directed roundings preserve the total budget.

The replacement describes an approximated construction, while the built circuit keeps every rotation. The record therefore reports both the count of the built circuit and the remaining rotation count $M$ (`rotations`), with the replacement error $E_C$ (`replacement_error`). [The allocation derivation](../mathematics.md#r52) distinguishes the real logarithmic allocation from the stored rounding.

## T estimate

The T estimate is $T_{\rm exact}+3M\log_2(1/\epsilon)$, where $T_{\rm exact}$ counts the exact T gates and $\epsilon$ denotes the stored per-rotation tolerance $\epsilon_{\rm rot}$. This is the leading term of the typical count of [Ross and Selinger (2016)](https://arxiv.org/abs/1403.2975v3), with intercept zero. It is a `ResourceLaw` with metric `t`, basis `clifford_t` and interpretation `estimate`, whose assumptions state that the circuit's angles are treated as typical Ross–Selinger instances. QHD's angles repeat and are structured, so a large rotation count gives the estimate no statistical support, and the estimate carries no error bar. The logarithmic model applies to per-rotation budgets below 1. For a larger budget the record gives the reason instead of an estimate.

For a binary `Plan` the record classifies the computed angles of every block the same way. The classified angles are:

- three phase gates at $\pi/2^{r+1}$ for each controlled phase of each QFT, which are exact T gates at r = 1
- one `Rz` per Walsh string
- the nonzero multiplexor angles of a dense diagonal, recomputed with the arithmetic of the diagonal's circuit construction

This classification costs one synthesis of each block of the `Plan`, the table transforms of planning, plus the Gray-code angles of every dense-diagonal occurrence, $O(n 2^n)$ on n qubits. It builds no circuit.

## Comparison with published and compiled counts

[Liu et al. (2026)](https://arxiv.org/abs/2607.16996v1), Sec. VI A, replace every rotation within an angle threshold of $0$, $\pm\pi/2$ or $\pi$ by a Clifford gate for their rotation counts of each encoding. Their analysis script (`experiments/res_ana/analyze_periodic_qasm_stats.py` of the authors' repository) sets that threshold to `1e-12`. They divide a total synthesis budget of `1e-4` evenly over the remaining rotations of each benchmark circuit (Sec. VI B).

The fixed `1e-12` window suits a rotation count. Its error per replacement is about `5e-13`, but its total grows with the number of replacements and is counted in no budget. NWQLib derives the replacement threshold from the user's budget instead, so every replacement is counted in that same budget, and the count of the built circuit compares angles exactly. The even split of [Liu et al. (2026)](https://arxiv.org/abs/2607.16996v1) is the rule here too, and their numerical budget is a benchmark setting rather than a library default.

For small circuits `nwqlib.backends.nwqec.compile_logical` gives the exact Clifford+T inventory of the compiled circuit, with no default limit on its input operations ([Estimate fault-tolerant resources](../fault-tolerant-resources.md)).

For example, on $(x - 1/5)^2$ over `[-1, 1]` with three interior points, one first-order step of duration 0.17, `QuadraticSchedule(gamma=0.0)` and the uniform start, the circuit has 8 arbitrary rotations and 2 exact T gates. At `E = 1e-4` no rotation is replaced, and the estimate is `2 + 24 log2(8e4) = 392.9` T. NWQEC 0.1.2 with `rz_err="total"` and `epsilon=1e-4` ([measured evidence](qhd_guide.md#measured-evidence)) compiled the same circuit to 348 T and T-inverse gates, at the synthesis stage before fusion and in the final compiled circuit alike. The estimate is 13% above that count on this one instance, a model discrepancy rather than an error bar.

Section 4 of the [resource estimation notebook](https://github.com/pnnl/NWQLib/blob/main/examples/resource_estimation_at_scale.ipynb) applies these counts and the evolution bound to one step of a three-variable quadratic in the one-hot and binary encodings at $K = 8$, 16 and 32, up to 96 one-hot qubits, without building a circuit.

A requested budget is not an achieved error. NWQEC 0.1.2 removes Rz angles within a fixed `1e-4` of trivial values, groups angles to four significant digits and passes them to its GridSynth as decimal strings (`std::to_string`), all outside the requested tolerance. Compiling H followed by `Rz(pi/2 + 5e-5)` with `rz_err="total"` and `epsilon=1e-8` ([measured evidence](qhd_guide.md#measured-evidence)) gave H followed by S, no T gate and a phase-aligned operator error of `2.5e-5`, 2500 times the request. `LogicalCompilation.requested_epsilon` is therefore labeled as requested, and the synthesis entry of the error sources is the requested budget, with the achieved synthesis and compiler errors unavailable.

## Error sources of one circuit

`QHDCircuitResources.error_sources` names every error source of the circuit against its finite model separately, in the order of the stages they compare. Each entry has the status `bound`, `estimate`, `requested`, `unavailable` or `not_applicable`. No entry concerns grid discretization or the optimization gap.

For a normalized input, entries that bound adjacent stages add by telescoping to a bound on the final state's 2-norm error, and a common measurement then changes by at most that amount in total variation. An estimate makes such a sum conditional, and an unavailable entry leaves it unavailable. The record forms no total. Sampling and device noise lie outside such a sum.

The finite model is the Hamiltonian $a(t) T_{\rm kin} + b(t) V$ on the valid one-hot subspace or the whole binary register, with the exact schedule functions, the support tables and constant of the `Plan` and the grid's binary64 spacings, over the nominal steps `[k dt, (k + 1) dt]` that end at the exact product `N dt`.

The first entry, `kinetic_model`, instead compares that finite model with the finite-difference one. It is not applicable to the finite-difference stencil, which every one-hot circuit applies, and unavailable for the spectral model of a binary circuit. The two kinetic operators differ by an operator norm that grows as 1/h², so the uniform bound `min(2, ||T_kin_sp - T_kin_FD|| ∫ |a(t)| dt)` on the change of the state can be weak. The trajectory information that could sharpen it ([split-step classical evaluation](qhd_model.md#split-step-classical-flavor)) is not part of the record.

## Evolution bound

`evolution_bound` (`QHDEvolutionBound`) bounds the first four stages in the operator norm, with the physical phase included. These stages are time ordering, midpoint quadrature, the coefficient residual and splitting.

The splitting bound applies the commutator bounds of [Childs et al. (2021)](https://doi.org/10.1103/PhysRevX.11.011020) ([arXiv:1912.08854v3](https://arxiv.org/abs/1912.08854v3), Sec. 5.1, Propositions 15–16) to the operator groups of the circuit ([Proposition 40](../mathematics.md#r40)). In these bounds $\alpha$ and $\beta$ are the exact products of dt and the stored kinetic and potential weights of the step. First order pays, per step, for the potential against the links and for the links among themselves,

```math
|\alpha \beta| C/2 + \alpha^2 \Gamma/2,
```

with $\Gamma = (K - 2) \sum_j w_j^2$ on the Dirichlet chain, $(K - 1) \sum_j w_j^2$ on the periodic cycle and $w_j = 1/(2 h_j^2)$. Second order pays

```math
\alpha^2 \beta D_T/12 + \alpha \beta^2 D_V/24 + \alpha^3 (J_E/12 + J_O/24),
```

whose last term is the split between the odd and even link layers and is nonzero even for a constant potential.

The binary product has no link term, because its exact QFT conjugation applies each variable's kinetic factor whole. With $K = 2$ included, its first order therefore pays $|\alpha \beta| C/2$ and its second order pays

```math
\alpha^2 \beta D_T/12 + \alpha \beta^2 D_V/24.
```

The commutator bounds $C$, $D_T$ and $D_V$ come from the table ranges and, for the finite-difference stencil of either encoding, from the largest potential change across each link, and the layer constants from the $K$-point graph. The spectral model takes the range bounds alone, with the kinetic spread $\pi^2/(4h^2)$ evaluated at the binary64 number above $\pi$.

The objective constant enters the error sources as a global phase. A large phase-sensitive bound can therefore include error that leaves the ideal readout probabilities unchanged, and such a bound does not by itself establish poor readout accuracy.

For each time step the time-ordering error budget uses the smaller of an available derivative bound and an available integral bound ([Proposition 39](../mathematics.md#r39)). For $H(t)=a(t)T_{\rm kin}+b(t)V$ with finite Hermitian kinetic operator $T_{\rm kin}$ and potential $V$, nonnegative $a,b$, step width $\Delta$ and a commutator bound $C\ge\|[T_{\rm kin},V]\|$, write $A=\int a$ and $B=\int b$ over that step. The integral budget is

```math
 w_{\rm int}=\min\{2,CAB/2\}.
```

If $a_*$ and $b_*$ bound the coefficients and $A_1$ and $B_1$ bound their first derivatives on the step, the derivative budget is

```math
 w_{\rm der}=\Delta^3(a_*B_1+b_*A_1)C/12.
```

NWQLib takes the per-step minimum of the available bounds, accumulates it with outward rounding and applies the unitary-distance cap of 2. Exact step integrals are used for the shifted cubic schedule and for the quadratic schedule with $\gamma=0$. Other schedules use the derivative bound alone. An unavailable commutator bound remains unavailable.

Under the midpoint rule the quadrature bound $\Delta^3(A_2\mu_T+B_2\mu_V)/24$ uses second-derivative bounds $A_2,B_2$ and raw operator-norm bounds $\mu_T\ge\|T_{\rm kin}\|,\mu_V\ge\|V\|$. The coefficient residual compares those values with the stored exponents. It is an exact rational discrepancy under the midpoint rule and for every rational interval integral. For the quadratic ($\gamma>0$) and cubic kinetic integrals it is a first-order estimate from the integral routine's documented error, which makes `evolution` conditional on it.

Computing `evolution_bound` costs one pass over the tables and steps of the `Plan`, $O(\sum_S |S| K^{|S|} + d K + N)$, with no state or matrix. Every value is evaluated outward from exact rationals of the binary64 inputs.

In a one-variable comparison on six grid points ([measured evidence](qhd_guide.md#measured-evidence)), the measured bound-to-distance ratios were 1.55 to 3.56 across the recorded schedules, rules, orders and boundaries. These are ratios from this comparison, not a bound on ratios for arbitrary inputs. The comparison used four steps and total time `0.5`, with the Dirichlet box `[-3.5, 3.5]` and the periodic box `[-2.5, 3.5)`, which give grid spacing 1 in both cases. For two binary variables at $K = 4$ and four steps to time 0.25, the bound exceeded the distance 2.10 to 5.06 times for finite difference and 5.38 to 11.92 times for the spectral model, over both coefficient rules and both orders.

## Later stages of a one-hot circuit

The later stages compare the split product with the quantum circuit, with $u = 2^{-53}$ in their bounds. For a one-hot circuit, three of their entries are:

- `angle_formation` bounds the stored angles of the kept blocks against their intended exponents at the nominal durations `dt` or `dt/2`. When the stored angle is the construction's own product and its rounded products and quotients lie strictly inside the normal binary64 range, the bound is the a priori rounding bound $3u/(1 - 6u)$ per radian of a hopping angle and $2u/(1 - 4u)$ of a projector's traceless part, derived from Higham's $\gamma_3$ and $\gamma_2$. Otherwise it is the exact discrepancy. Planning accepts `dt/2` as a normal number, so a stored half step is exact.
- `rotation_pruning` bounds the blocks the circuit omits, pruned by `rotation_threshold` or omitted below the normal range, at their exact intended exponents, since a hopping block differs from the identity by at most its exponent and a projector by at most $(1 - 2^{-s})$ times it.
- `gate_parameters` compares the fused hopping gate's own parameter with twice the stored angle. It is zero because the circuit construction doubles the stored angle's own product. It relies on the projector and chain rotations being exact power-of-two scalings of their stored angles, which planning accepts in the normal range.

Each of `angle_formation`, `rotation_pruning` and `gate_parameters` compares two products of unitaries and is capped at 2, the largest distance between two unitaries. A stage whose angle sum exceeds the binary64 range therefore takes the value 2.

The other entries of a one-hot circuit are:

- `identity_phase` bounds the global phase that the circuit assigns against the exact identity phase. Its bound comes from the phase-error budget of the running phase total ([Numerical guarantees](qhd_limits.md#objective-constant-and-running-phase-total)), from the budget of the circuit's phase assignments and from the identity phases of omitted projectors and constant contributions. The assignment budget is about $2u$ per radian plus $20u$ per assignment, with $21u$ more for each phase-diagonal projector.
- `state_preparation` is an estimate added once. Its direction term is zero for the uniform state and about $11u$ per register for the kinetic ground state on a Dirichlet grid. For a Gaussian it is the `Plan`'s aggregate initial-state error `u * initial_state_error` plus about $3u$ per register, capped at $\sqrt{2}$. The chain's rounding adds a first-order $(K (K - 1)/2 + \pi (K - 1)) u$ per register. A chain that stops before a link whose parameter would fall below the normal range adds the exact error of the omitted links.
- `diagonal_wrap` is unavailable when the circuit contains a projector on 4 to 6 qubits, because the phase-diagonal construction wraps the phase of every such projector through NumPy's complex exponential and argument, which document no uniform error constant. The potential construction and the rotation count compute this wrapped phase with the same $2^s$ phase array and NumPy operations as the circuit construction, `phases=(0,...,0,-angle)` followed by `numpy.angle(numpy.exp(1j*phases))`, so the final entry of the phase array is reproduced bit for bit. The range check accepts an exactly zero wrapped phase and requires a nonzero phase to remain normal after its power-of-two scaling.
- `aqft` is not applicable, because the one-hot circuit applies no Fourier transform.

## Later stages of a binary circuit

A binary circuit has its own later stages, in this order:

- `angle_formation` bounds the blocks built from their computed angles against the exact stored-weight split product, before pruning. The Walsh identity phases stay with `identity_phase`. The entry bounds:
    - every Walsh string, from the butterfly error $\gamma_n a$ of each coefficient of a support table, plus the coefficient itself when its normalization falls below the normal range, or an enclosure of each analytic kinetic coefficient, the exponent's rounding and the angle products
    - the dense phases, with enclosures of the kinetic energies
    - the QFT angles formed from binary64 $\pi$, `2 d N_s eps_pi (b - 2 + 2**(1-b))` over the kinetic conjugations
- `aqft` compares the full stored-angle QFTs with their truncation, the reconstruction's `aqft_error_bound`, when a cutoff truncates them, and is not applicable otherwise.
- `rotation_pruning` is the reconstruction's `pruning_error_bound`, half the dropped `Rz` angles plus the exact errors of the rotations and dense phase entries omitted below the normal range, capped at 2.
- `gate_parameters` is zero, because the Walsh angles and controlled phases reach their gates unchanged or halved exactly.
- `diagonal_wrap` is unavailable when the circuit contains a dense diagonal, for the same NumPy wrap and for the recursive means and Gray-code angles of its circuit construction.
- `identity_phase` adds the phase-error budget of the constant's running phase total, the formation budget of the Walsh identity phases and the circuit's assignments of those phases and of the physical phase (`method._native_phase_allowance`).
- `state_preparation` is zero, because the H layer prepares the uniform state exactly.

For the binary `angle_formation` entry, the table reductions return upper bounds on the exact absolute sums of the stored binary64 entries. A correctly rounded `fsum` is moved upward before division, and every later positive operation is evaluated outward. The kinetic enclosures reuse one analytic enclosure per distinct trigonometric factor and propagate interval products outward. The table sums can exceed their exact values by a few units in the last place and the propagated kinetic radii by more. The resulting budget may therefore be larger than an exact-rational evaluation but cannot be smaller under these arithmetic assumptions ([Proposition 44](../mathematics.md#r44)).

On seven small binary cases ([measured evidence](qhd_guide.md#measured-evidence)) the bound exceeded an independent exact evaluation of these errors 2.6 to 10.5 times, and 4.5 to 8.4 times on the four with $K = 4$.

## Circuit total and arithmetic assumptions

The Clifford replacement error $E_C$ is an outward bound that describes the approximated construction. The synthesis entry is the same stored $R=\operatorname{down64}(E-E_C)$, the only entry not capped at 2.

For a circuit without a dense phase diagonal, the entries after `kinetic_model` add to a total against its finite model, up to the quantum circuit and before Clifford replacement and synthesis. The total is conditional where an entry is an estimate. A one-hot circuit with a number projector on 4 to 6 qubits and a binary circuit with a dense diagonal have no such circuit total, because their `diagonal_wrap` entry is unavailable ([Limitations and open work](../ROADMAP.md#qhd-core-models)).

A binary circuit has a dense diagonal where `dense_diagonal` is chosen, or where `min_cx` picks it because it needs fewer CX, as for the finite-difference kinetic phase from b = 3. Beyond the quantum circuit, the achieved synthesis and compiler errors are unavailable for every circuit.

The bounds rest on platform assumptions that each entry states:

- round-to-nearest binary64 arithmetic with gradual underflow
- a correctly rounded `math.fsum` for the binary phase and Walsh sums
- at most one ulp of error in `math.sin` for the AQFT bound, and in `math.sin`, `math.cos` and NumPy's `sin` for the finite-difference enclosures of the binary angle formation, whose spectral enclosures need no trigonometric assumption

The one-ulp assumption is conditional. The bounds were tested against independent evaluations on macOS arm64 and Linux aarch64 ([measured evidence](qhd_guide.md#measured-evidence)). NumPy's SIMD `sin` on Linux x86-64 hosts has not been checked ([dependency issues](../dependency_issues.md#platform-math-libraries)).

Planning omits a contribution whose exact value would be nonzero and below the normal binary64 range, and adds its exact action to one entry of the error sources ([normal binary64 range](qhd_limits.md#normal-binary64-range)).

## Totals over constrained and refinement runs

Each augmented-Lagrangian round and refinement level uses its own tables, spacing and exponents. `ALResources.arbitrary_rotations` and `RefinementResources.arbitrary_rotations` sum the per-circuit count over the rounds or levels that prepared their circuit, one circuit each and not multiplied by shots, as their `cx` fields do. Other rounds and levels affect these sums as follows:

- A round or level that prepared no circuit contributes zero. Examples are a round or level that stopped before its preparation, one whose Run failed with an error while being created, before it wrote its run-log header, and one that ran classically.
- A round or level whose preparation failed with an error after that header was written, or whose preparation count is unknown, makes the sum unknown, since its record does not establish that the circuit was built.

For a quantum run these fields therefore equal the total `arbitrary_rotations` of `run_resources`, which counts each circuit once.

`run_resources(result, synthesis_epsilon=E)` reads each round, or each level of a round's refinement, and reports two totals:

- `arbitrary_rotations` and `t_estimate` count the compiled circuits once.
- `shot_arbitrary_rotations` and `shot_t_estimate` weight every circuit by the raw shots set aside for its attempts, an upper bound on the executed shots, each of which runs the whole circuit with its preparation.

The rotation counts come from the recorded resources and the T estimates from the `Plan` objects of the inner Results that the run result holds. A `Plan` of either encoding that records a rotation count records an upper bound, so such a run has the `rotation_interpretation` `upper_bound`, while its T estimates use the exact classification of each circuit. A round or level that adds a positive recorded count but whose inner Result the run result does not hold, such as a level that stopped the run, also makes it `upper_bound`, because its record does not keep that count's interpretation. A resumed run records the same counts as an uninterrupted one.

A value that is unknown for a round or level with a circuit, such as the T estimate of a level whose Run failed with an error and left no inner Result, makes the affected totals unavailable with the reason. The entries keep the per-circuit values of the others. Exact readout uses no shot sampling and is subject to numerical rounding. Hardware requires shots, so the corresponding shot totals are unavailable, with a reason that says to multiply each entry's per-circuit values by the intended shots.

The QHD circuit uses one measurement setting named `qhd`. A counts measurement with `S` repetitions counts as `S` shots, one setting and zero exact evaluations. Exact probabilities or amplitudes count as zero sampled shots, one setting and one exact evaluation.

Per-circuit resources describe one prepared circuit. Shot-weighted resource totals also depend on the requested repetitions. Zero sampled shots for an exact evaluation does not specify a hardware repetition budget, so a hardware cost that needs that budget can remain unknown with a reason.
