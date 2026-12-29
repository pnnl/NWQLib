# QHD numerical guarantees and planning limits

For [quantum Hamiltonian descent (QHD)](qhd.md), use the [tie window](#tie-window) to interpret a reported most probable point. To size a calculation, start with the [planning limits](#planning-limits) for your grid and execution mode. The [QHD glossary](qhd_guide.md#terms) defines the state budget, mass window and support tables.

The [grid model](qhd_model.md#scientific-model-and-ordering) has $d$ variables with $K$ grid points each. Its Hamiltonian is $a(t)T_{\rm kin}+b(t)V$, where the schedule weights multiply the kinetic operator and the objective respectively.

## Numerical guarantees

This section collects the roundoff budgets behind the phase rules for kept states ([Scientific model and ordering](qhd_model.md#scientific-model-and-ordering)), the mass window of each classical evaluation and the tie window of the most probable point ([Readout](qhd_guide.md#readout)). The docstrings of the functions that compute these budgets give the full derivations.

### Objective constant and running phase total

On `theory_flavor="schrodinger"` and `theory_flavor="split_step"`, the objective constant c contributes the global phase `exp(-i c sum_k dt b_k)`. The classical evaluation applies this phase to the kept state after it computes the probabilities. With finite intermediates, normal relative-error arithmetic and correctly rounded `math.fsum`, forming the constant's phase angle has error at most `(3u + 3u**2 + u**3) |c| sum_k |dt b_k|` rad, about `3u |c| sum_k |dt b_k|`.

If the final nonzero phase product is below the accepted normal range, the evaluation replaces it by zero and adds its exact omitted magnitude to the phase-error budget. Evaluating the exponential and multiplying the kept state have their own roundoff allowances. As [Scientific model and ordering](qhd_model.md#scientific-model-and-ordering) states, with `keep_state=True` planning rejects a constant whose phase-error budget, evaluated upward, reaches $\pi$, because the budget then gives no guarantee on the kept state's phase.

The kept states of the quantum circuit and the `ir_product` reference follow the same $\pi$ rule with the phase-error budget of their running phase total. The running phase total is the compiled identity phase. On the one-hot encoding it is the sum of the kinetic diagonal, the projector identities and the constant, and on the binary encoding it is the constant alone.

The budget counts contribution formation and accumulation, using Neumaier's compensated sum for the one-hot running phase total and `math.fsum` for the binary one. It also adds the magnitudes of identity contributions omitted below the normal range. For the quantum circuit, it additionally counts the circuit's phase assignments and their reduction modulo the binary64 tau. [Proposition 42](../mathematics.md#r42) derives this budget.

A binary diagonal keeps its identity phase inside its block, so the binary circuit and the binary `ir_product` reference add two terms from the Walsh diagonals. Identity-phase formation is counted for both.

Let X be the exact intended exponent, x its stored value, c0* the exact intended identity coefficient, c0 its accepted computed value, and phi the identity phase in the circuit. With `eps_x >= |x - X|` and `rho0 >= |c0 - c0*|`, the budget is `|X| rho0 + eps_x |c0| + |phi + x c0|`.

For a potential table on $n$ qubits, use `rho0 = gamma_n a + d0`, where $\gamma_n = n u/(1 - n u)$, $u = 2^{-53}$, $n u \lt 1$, a is the mean absolute table value, and d0 is the error of omitting the identity coefficient at normalization. Kinetic tables use the radius from `binary.kinetic_identity_enclosure`. For a potential table without normalization or phase omission, normal finite arithmetic gives the first-order estimate $(n + 2) u |x| a$. The general bound also covers cancellation and omitted identities.

For the binary circuit, the budget also counts each Walsh block's global-phase assignment. For the binary `ir_product` reference, it counts the reconstruction of each diagonal's phases from its kept rotation angles (`binary.WalshPhaseTerms`).

The budget is evaluated upward at every operation. For fixed contribution counts, the first-order formation-and-accumulation budget of the one-hot running phase total is $4u (S_C + S_P) + 6u S_K$, where the three S terms are the absolute sums of the constant, projector and kinetic contributions. One $u$ of each coefficient covers the rounding of each tile's sum of projector identities.

The implemented finite bound also contains $\gamma_{M-1}^2$ for M values added with compensation and the corresponding term for summing the kinetic coefficient over the variables. These terms depend on the counts and need not be negligible for long schedules. Omitted identities, binary block phases and circuit phase assignments carry their additional budgets.

For example, the budget is 1.5e-4 rad for the two-dimensional Ackley replication with $K = 32$ and 100 integrated steps of `ShiftedCubicSchedule(s=2e-4)` ([measured evidence](qhd_guide.md#measured-evidence)), whose phase of about -2.2e11 rad is almost all kinetic diagonal. In contrast, c = 1e17 over two unit steps gives 89 rad on the `ir_product` reference and 133 rad on the quantum circuit, so that kept state is rejected.

### Tie window

The tie window of [Readout](qhd_guide.md#readout) bounds how far a computed difference of two probabilities can lie from the difference in the evaluated model. It is formed from a state budget $\delta$ and the relative error $e$ of each computed probability. If the computed state differs from that model's unit state by at most $\delta$ in 2-norm, the window is $2\delta + \delta^2 + e(1 + \delta)^2$ ([Proposition 45](../mathematics.md#r45)).

The selection compares the computed $M - p$ with the window. The subtraction is exact when $p \ge M/2$ (Sterbenz's theorem, [Higham (2002)](https://doi.org/10.1137/1.9780898718027), Theorem 2.5). For smaller $p$, its rounding is at most $u (M - p)$, and the comparison adds no budget for it.

Rounding is monotone and the window is a binary64 number. An exact deficit at most the window therefore always rounds to at most the window, while a deficit just above the window can round down to it and be accepted. [Readout](qhd_guide.md#readout) states the resulting bound on the probability deficit of the selected point.

### State budgets

Every classical evaluation computes its probabilities as `np.abs(state)**2`, so $e = 5u$. The state budget $\delta$ comes from these sources:

- The Schrodinger evaluation takes $\delta$ from the same first-order budget as its mass window, described under [Schrodinger evaluation](#schrodinger-evaluation).
- A one-hot `ir_product` `Plan` takes $\delta$ from the direct block budget of [One-hot `ir_product` reference](#one-hot-ir-product-reference), applied to the exact initial state.
- The binary `ir_product` evaluation takes $\delta$ from the budget for the state operations on the computed phase arrays and the stored angles of the circuit's QFT operations, applied to the exact initial state.

#### Schrodinger evaluation

The Schrodinger state budget compares with the ordered exponentials of `dt*(a*Khat+b*diag(Vstar))`, where `Khat` is the stored kinetic matrix and `Vstar` is the exact sum of stored support entries. Its constant stored kinetic diagonal is reproduced by an ordered scalar sum. The budget adds broadcast summation error and generator-formation error to the SciPy numerical allowance. Generator formation includes the three-rounding relative term and an absolute budget for subnormal products under round-to-nearest binary64 arithmetic with gradual underflow and finite intermediates. The `max_work` check uses the same shifted generator norm. Unitary propagation adds the perturbations in state 2-norm. The budget is conditional and first order under the assumptions of `expm_multiply_state_error`, including its computed-trace-shift assumption.

If the intermediate `abs(total_time/num_steps)*(abs(a)*J+abs(b)*W_vec)` overflows before the $\gamma_3$ factor, use one of these remedies:

- lower `total_time` or increase `num_steps` at fixed weights,
- scale the objective down,
- widen the box at fixed `num_grid_points` to reduce the stored kinetic bound `J`.

Then recheck the potential magnitude bound `W_vec` and all recomputed schedule weights, so that the unscaled products and sum are finite and the intermediate is below the binary64 maximum with room for outward rounding. When the table and assembly check or the outward centering check rejects the `Plan`, the error reports `abs(dt)`, the step weights `a` and `b`, `J`, and `W_vec` at the failing step.

#### Binary `ir_product` evaluation

The first-order roundoff budget of the binary `ir_product` evaluation, relative to the computed phase arrays and the stored angles of the circuit's QFT operations, is `u (s + sum of block terms + 5)`. Here s is the construction bound of the start vector, 2 for the uniform state. The remaining terms are:

- 3 per H gate,
- 5 per controlled phase and per diagonal,
- $2 (3 b + 5 C_p) + 5$ for a kinetic block with $C_p$ controlled phases per QFT,
- 5 for a potential block,
- 5 for the final phase.

This budget gives the evaluation's mass window and the tie window of its most probable point, as the state budget of each other `theory_flavor` value does for its evaluation.

The binary `ir_product` floating-point budget describes state operations on the computed phase arrays and the stored angles of the circuit's QFT operations. Its first-order arithmetic model excludes phase-array formation and the discrepancy between a reconstructed Walsh array and the exact action of the stored rotations. The kept-state phase-error budget includes `R_W`, but `R_W` is not propagated into `ir_product` readout accuracy, the mode tie window or verification uncertainty.

#### One-hot `ir_product` reference {#one-hot-ir-product-reference}

The one-hot product reference is the ordered product of analytic projector and hopping blocks at their stored binary64 angles, applied to the exact initial state. Under normal round-to-nearest arithmetic and the stated one-ulp elementary-function assumption, its first-order state-operation budget is `u*(start+10*B_P+6*B_H+5)`. The counts include every executed occurrence and the final term covers the physical-phase application. Parameter formation, circuit construction, time splitting and grid errors are outside this budget. The mass and tie windows use the same state-to-probability conversions as the other classical evaluations.

#### Split-step evaluation

The mass window of the split-step evaluation and the upper limit of its tie window come from the `Plan`'s state budget ([Proposition 41](../mathematics.md#r41)). This budget is relative to the exact split-step product with the stored weights, the exact eigenvalues and the exact sum of the support tables, applied to the exact initial state. Like the budgets of the other `theory_flavor` values, it starts from the construction error of the initial vector.

Each step adds these terms to the budget, with $u = 2^{-53}$:

- `5 u ell_tr` for each of its $2d$ transforms, with `ell_tr = ceil(log2 K)` for the FFT or `ceil(log2(2 (K + 1)))` for DST-I,
- $5u$ for each of its $d + 2$ phase multiplications,
- `15 u |dt a_k| max E` per variable for rounding its phase angles,
- `(M + 1) u |dt b_k| W` for rounding the phase angles of the two potential halves, with $W = \sum_S \max |v_S|$ over the M support tables $v_S$.

The transform term is a stated assumption about SciPy's transform backend, ducc0.fft in SciPy 1.18.1, `||fl(F_tr x) - F_tr x|| <= 5 u ell_tr ||x||` for transform `F_tr` and input vector x. A test checks it against 80-digit sums on sample lengths without proving it for every length. The budget is first order in $u$. Its relative-roundoff terms assume round-to-nearest binary64 arithmetic without overflow, with normal nonzero quantities wherever a relative error is used. An evolution whose intermediate values underflow would therefore need absolute terms that the budget does not include.

The angle terms dominate when the kinetic integral is large near $t = 0$. With `ShiftedCubicSchedule(s=1e-3)` and the integrated rule on a five-point grid of spacing 1/2 ([measured evidence](qhd_guide.md#measured-evidence)), the first kinetic angles reach 3e7 rad, the evaluation's state from the kinetic ground state differs from a 30-digit evaluation of the same product by 4.3e-10, and the `Plan`'s budget is 5.0e-8. For this example, the trajectory-dependent budget that the evaluation observes is `3.6e-9`. That budget weights angle errors by the state's mode and point probabilities. The `Plan`'s `5.0e-8` budget instead uses an upper bound available before evolution.

`state_mass_window` and `probability_difference_window` convert the budget into the mass window and the upper limit of the tie window exactly as for the other `theory_flavor` values. A budget above about 1.3e154 makes both windows overflow although the evolution can finish. Planning therefore rejects every classical `Plan` whose budget or windows are not finite binary64 numbers, with a `ValueError` that names the window and the budget (`method._admit_host_windows`). A grid whose $K^d$ exceeds the binary64 range is also rejected with a `ValueError`. That error names the limit that rejects the `Plan` first, `max_work` or `max_bytes` of the check of the classical evaluation, and otherwise the grid size and `num_grid_points`.

For `f(x)=(x-1/3)**2` on eight periodic spectral points of `[-1,1)`, with `GaussianState(center=(0.2,), widths=(0.3,))` and three integrated split steps ([measured evidence](qhd_guide.md#measured-evidence)), `ShiftedCubicSchedule(s=1e-150)` to `T=1` gives a `Plan` budget of approximately `5.3e287` and is rejected because the required windows are nonfinite. With the same objective, grid, initial state and step rule, `QuadraticSchedule(gamma=0)` to `T=1e150` gives a budget of approximately `1.3e137` and solves. A finite budget this large does not give a useful accuracy guarantee.

The split-step evaluation takes $\delta$ from the budget that it observes on its own trajectory, relative to the exact split-step product applied to the exact initial state. It counts the same transform and phase-multiplication roundoff as the `Plan`'s budget, but it weights each phase-angle error by the state that the phase acts on:

- `15u |dt a_k| ||E_j z||` for the kinetic phase of axis j, with $z$ the normalized state after that axis's forward transform,
- `u |dt b_k/2| (2 ||V z|| + (M - 1) W)` for each potential half, with $W$ the sum of the largest magnitudes of the M support tables.

The potential phase of one step's second half keeps every magnitude of its input, so the first half of the next step reuses that input's moment $\|V z\|$, and N steps need N + 1 potential moments. Each weighted term is a root mean square of the angle errors over the state's own probabilities ([Proposition 41](../mathematics.md#r41)). This budget is at most the `Plan`'s budget, which counts the largest eigenvalue and table magnitude against the whole state and still sets the mass window and the upper limit of the tie window.

#### Recorded budgets and initial vectors

Every classical evaluation records its $\delta$ as the scalar `readout_state_error` and records the `Plan`'s window as `tie_window_ceiling` in its `KernelApplication`. Analysis and loading convert the scalar again and require the window to be at most that limit, without evolving anything. The budget starts from the construction error of the initial vector:

- $2u$ for the uniform state and for the kinetic ground state on the periodic grid,
- about $(9d - 1)u$ for the kinetic ground state on the Dirichlet grids,
- for a Gaussian, a finite bound computed from its exponents that grows with their size.

#### Circuit probabilities

Exact circuit probabilities take $\delta$ from the preparation record, `(G*c/2 + 5)*u` for the record's G circuit operations (on Aer, without save instructions), with the simulator's per-instruction roundoff constant c and $u = 2^{-53}$. They use $e = 2u$, plus a pooling term when several observation chunks are averaged. Saved circuit amplitudes use the same $\delta$ with $e = 5u$ for `np.abs(z)**2`. These windows are first-order worst-case bounds.

When several observation chunks are pooled into QHD's masses, analysis divides each of the M stored bin values by the chunk count (one rounding), adds it into running sums (at most M additions per value) and forms the valid mass with one `fsum` (one more rounding). Each mass therefore moves by at most $(M + 2)u$, with $u = 2^{-53}$. Each chunk's own total lies within the window of its preparation record, which bounds the simulator and readout roundoff. This allowance widens the mass check only.

The tie window of the most probable point has its own pooling term $\gamma_C = C u/(1 - C u)$ for the C roundings of each point's pooled probability. M counts the stored entries of each probabilities or counts chunk, which include stored zero values, so M is not the number of nonzero values. Another chunk adds its number of stored values.

A circuit whose preparation record contains a `unitary` instruction, which the derivation excludes, has no tie window ([Readout](qhd_guide.md#readout)). The instruction count does not supply a window, because the per-instruction roundoff allowance of the derivation does not cover an arbitrary dense `unitary`.

On a register of at most 6 qubits ($b \le 64$ amplitudes), the normwise rounding bound of applying the matrix, about $2 \sqrt{2} b^{1.5} u$, stays below Aer's roundoff allowance of about 3479u per instruction, with coefficients 181 at $b = 16$, 512 at 32 and 1448 at 64. There the obstacle is the error of the matrix that Qiskit supplies, which the record cannot bound. From 7 qubits on, the rounding bound alone exceeds the allowance, with coefficient 4096 at $b = 128$ ([Limitations and open work](../ROADMAP.md#qhd-core-models)).

### Window sizes

The split-step window is 4.1e-14, against the `Plan`'s 5.7e-14, for the objective `x³/8 - x²/2 + x/4` on the five-point interior grid of [-1.5, 1.5] with three steps over total time 0.75 under the quadratic schedule ([measured evidence](qhd_guide.md#measured-evidence)).

A run on the periodic spectral grid of [-1, 1) with $K = 16$ used the objective `(x² - 1/2)² + 5e-8 x`, `ShiftedCubicSchedule(s=2e-4)`, 1000 integrated steps and total time 10 ([measured evidence](qhd_guide.md#measured-evidence)). Its first kinetic integral is about 1.0e8. The `Plan`'s window, 1.05e-4, exceeds the gap of 6.65e-5 between the most probable points of the two wells and would let the lexicographic tie rule select the lower well. The observed window is 1.3e-11. A 40-digit evaluation of the same product puts the largest error of a computed probability at 1.5e-14, and the selection is the reference maximum.

The observed window includes a contribution from the transforms and phase multiplications. Its transform constant is an assumption about SciPy 1.18.1's transform backend, checked against 80-digit sums on sample lengths but not proved. Its phase-multiplication coefficient is derived under the assumptions of one-ulp sine and cosine and of round-to-nearest binary64 arithmetic. The angle terms can also stay far above the actual error, because an angle error on a mode that holds nearly all of the probability acts almost as a global phase, which the budget still counts.

On the disk potential of the [comparison of the classical evaluations](qhd_model.md#split-step-classical-flavor), the observed window is 2.9e-6 from the uniform state and 8.1e-7 from the kinetic ground state, against the `Plan`'s 2.1e-5 ([measured evidence](qhd_guide.md#measured-evidence)). These runs used a 7-by-7 Dirichlet interior grid at rho 1, `ShiftedCubicSchedule(s=2e-4)`, 200 integrated steps and $T = 1$. A 50-digit evaluation of the same product put the largest error of a probability difference at 4.8e-9 and 7e-16.

### Normal binary64 range

Planning establishes the range assumptions of the error sources. It checks that durations, weights, coefficients, angles and identity products are zero or normal binary64 numbers, where each is formed and before pruning, so half steps and projector scalings are exact. It also checks that the grid coordinates are distinct and increasing and that a Walsh diagonal's reconstruction cannot overflow.

The stored tables, the objective constant and the initial amplitudes need only be finite. A contribution formed from them whose exact value would be nonzero and below $2^{-1022}$ is omitted, and its exact action is counted in one entry of the error sources:

- A one-hot projector is omitted together with its identity phase, counted in `rotation_pruning` and `identity_phase`.
- A constant contribution is counted in `identity_phase`.
- A binary nonidentity Walsh coefficient is counted in `angle_formation`.
- A Walsh rotation or dense phase entry is counted in `rotation_pruning`.
- A Walsh identity coefficient or identity phase is counted in `identity_phase`.
- A structured one-hot chain stops before the first link whose parameter $\theta/2$ would be that small, counted in `state_preparation`.

`QHDReconstruction.range_omissions` reports the counts and their errors (its `*_charge` fields) with the policy name `lower_range_omission/1`.

For example, `-exp(-100 x**2)` on `[-5, 5]` with $K = 64$ has grid values near `1.6e-315` at the box edges. Its quantum `Plan` omits those projectors in both potential halves of a step, at a total error near `3.2e-315` per step.

Kinetic coefficients, energies and one-hot kinetic phases are not omitted, while the rotations and phase entries of a binary kinetic block follow the same product rule as a potential block's. Range failures raise errors as follows:

- A grid spacing $h$ and kinetic weight $a$ that put $a/h^2$ outside the admitted range cause a planning error, for example $K = 64$ on a periodic binary box of width `6.4e154`. Change the box or grid to bring the spacing into range. If the failure involves the schedule weight, the message also suggests changing `total_time` or the schedule.
- Under the integrated rule, a potential interval integral or step average outside the range names its remedy too. Below the range the remedy is fewer steps or a longer `total_time`, and above it a shorter `total_time`, because $b$ does not decrease in time and more steps reduce a late step's integral but not its average. For example, one step of either cubic schedule with s = 1 at `total_time=2e103` is rejected with a shorter `total_time` as the remedy, and `total_time=1e70` plans.
- A kinetic integral or step average outside the range names the quantity, the step and the schedule but no remedy, because a short first step, late times and a large s can each put it below the range, and a small s above it.
- Every other range failure raises an error that names the quantity, for example a step `total_time/num_steps` below $2^{-1021}$, a table `1e308 x` whose Walsh butterfly overflows or a box `[1e16, 1e16 + 4)` whose coordinates coincide.

Error bounds themselves may be subnormal and are rounded upward.
## Planning limits

QHD checks the work and bytes of each stage against `max_work` and `max_bytes` before it runs the stage. This section gives those counts. The work counts are in [work units](../glossary.md#work-units), not measured CPU instructions or elapsed time, and the byte counts are computed from size formulas, not measured peak memory ([engineering constants](../ENGINEERING_CONSTANTS.md)).

### Tables, schedule rows and initial state {#planning-tables-and-steps}

Planning checks the evaluation of the initial amplitudes and the memory that holds them, and runs it before any table work. This check counts $dK$ work units and the initial-state byte count given below (`method._initial_state_bytes`). Together with this check, and before any schedule row is formed, planning checks the schedule rows. The row check counts 2 work units per midpoint step or the schedule's `interval_work` per integrated step, and 768 bytes per step for each row and its share of the records (`method._STEP_BYTES`). Planning also counts 4096 bytes for each compiled block occurrence (`method._BLOCK_BYTES`).

A one-hot schedule stores no block. Its blocks are derived one step at a time, reading each table in tiles of at most 65,536 entries. Planning, `step_blocks`, circuit construction, the `ir_product` evaluation and the rotation count set aside the storage of that derivation, computed from the grid and the largest table's size (`onehot_schedule.derivation_bytes`).

Planning records a coarse byte estimate of the one-hot circuit construction. The estimate counts 1024 bytes for each Aer native position of the circuit, plus the derivation storage and any `StatePreparation` amplitudes (`native.ONEHOT_POSITION_BYTES`, `native._onehot_positions`). The Run compares the estimate with `max_bytes` when it prepares the circuit, and `construct_qhd` checks it before it allocates the circuit for a caller outside a Run. Planning therefore does not refuse on it (`native._onehot_native_bytes`). The estimate is calibrated on Aer only ([Prepared-circuit memory estimate](../ENGINEERING_CONSTANTS.md#prepared-circuit-memory-estimate)) and does not bound process memory.

Planning and the Schrodinger evaluation compute the generator norms of the steps one at a time, so no per-step norm is held (`method._generator_norms`).

The float64 entries of the support tables define the grid objective. The planning byte count includes the workspace of the supported expression evaluator as well as the final tables, and planning compares it with `max_bytes` before it forms the first table, so a refusal costs no table evaluation. The tables are evaluated in bounded C-order slabs.

QHD planning limits both support-table construction and the temporary storage used to compute the content hashes of records. The limit check includes the stored arrays, support metadata, evaluation workspace and array serialization. Construction and serialization use separate peak calculations because their temporary buffers have different lifetimes.

The initial-state byte count was calibrated with 64-bit CPython 3.12.14 and NumPy 2.5.2 on macOS arm64. For $d$ variables and $K$ points per variable, the byte count is

```math
 B_{\rm initial}=336dK+477d+104+4096(d+1)\ {\rm bytes}.
```

The coefficient multiplies the $dK$ one-variable grid entries, not the $K^d$ joint grid size. It is a fixed count of the bytes of Python objects and arrays, calibrated on that environment, not a platform-independent peak-memory theorem.

### Classical evaluations {#classical-kernel-work-and-bytes}

Planning counts each `expm_multiply` call of `theory_flavor="schrodinger"` by the shifted norm of its assembled generator. This norm is `dt (a H + b R)` plus twice the step's table and assembly perturbation, where H is the stored kinetic column bound and R bounds the sum of the support-table ranges of the objective. The work of one evolution therefore grows with `sum dt a` and `sum dt b`. The integrated rule adds the evaluation of its interval integrals, at most 129 work units per step for the cubic schedule and 2 otherwise.

The number of logical visits that the Schrodinger stencil construction counts is

```math
W_{\rm stencil}=28S+4M+(37d+12)D+40(d+1)
```

In this count:

- $D=K^d$.
- $S$ counts raw COO entries.
- $M$ counts final CSR entries.

The count covers the raw fill, index and mask passes, the sorted COO-to-CSR conversion as SciPy 1.18.1 implements it, duplicate reduction and possible compaction. The $40(d+1)$ term covers the scalar operations of the construction and five conversion endpoints. Planning uses the boundary-free upper counts $S=3dD$ and $M=(1+2d)D$, giving $(129d+16)D+40(d+1)$. These units count named element and record visits, not elapsed time. The docstring of `theory.restricted_kinetic_work` and the [engineering constants](../ENGINEERING_CONSTANTS.md) give the itemized count and its dependency assumptions.

The limit check of a classical evaluation adds 1024 bytes for each of its $dK+3d+13$ returned scalar records (`method._SCALAR_BYTES`). It also adds 262,144 bytes once per call for Python objects of bounded total size that no size formula counts, such as the fixed objects of the readout and of the returned records (`method._KERNEL_CALL_BYTES`).

Each allowance is set above sizes measured with tracemalloc ([measured evidence](qhd_guide.md#measured-evidence)). The measured sizes are about 400 to 500 bytes per step, 2,400 to 3,500 per block, 600 per scalar and at most 156,775 bytes per call of the classical evaluation beyond the arrays that its counts include. These measured sizes depend on the Python runtime ([engineering constants](../ENGINEERING_CONSTANTS.md#budgets-and-mechanical-bounds)).

The work count of each classical evaluation adds the work of forming the start vector from the recorded amplitudes once per evolution. This is $D$ work units for the uniform fill and $dK+\sum_{j=2}^{d}K^j+D$ for a product of the recorded factors (`initial_state.start_vector_work`).

The work count of `theory_flavor="split_step"`, in work units, is

```math
W_{\rm start}+D(d+M+7)+dK+N_s(2d\ell_{\rm tr}D+(2d+13)D+7dK+d+4).
```

Its byte count is

```math
64D+32(d+1)K+8T_{\rm max}+8N_s+1024K+4096(d+1).
```

In both counts:

- $D=K^d$.
- $W_{\rm start}$ is the work of the start vector's construction (`initial_state.start_vector_work`).
- $M$ is the number of support tables and $N_s$ the number of steps.
- $\ell_{\rm tr}$ is the transform level count, `ceil(log2 K)` for the FFT or `ceil(log2(2 (K + 1)))` for DST-I.
- $T_{\rm max}$ is the largest table.

The last two terms of the byte count are measured allowances for SciPy's transform scratch and Python objects (`split_step.sizes`). The transform term $2d\ell_{\rm tr}D$ is a nominal proxy, the level count times the entries transformed, not a count of the backend's operations.

The terms $7D$ once, $(d+7)D+4dK+d+4$ per step and $8N_s$ bytes count the reductions and per-step error terms of the observed state budget ([Numerical guarantees](#state-budgets)). The $N_s$ steps of that budget take $N_s+1$ potential moments.

Apart from the transform term, each per-step term counts one work unit per element of an array pass that the evaluation runs. For example, it counts four passes of $K$ per axis to weight a kinetic moment and two for a kinetic phase. The once-per-evolution terms are nominal counts. [Proposition 41](../mathematics.md#r41) derives the split-step work count.

### Binary circuit construction {#binary-construction-work}

Binary circuit construction counts, in work units, its scalar and array-element arithmetic, including phase wrapping and omitted-rotation error arithmetic. The [engineering constants](../ENGINEERING_CONSTANTS.md) give the complete count and define its unit.

Compact binary planning checks its compilation work against `max_work` before `BinaryModel` or `compile_binary_steps` runs. The count includes kinetic setup, identity enclosures, each potential table's absolute mean and identity radius, Walsh normalization losses, requested synthesis trials, omission-error arithmetic and final numerical reductions. A requested dense block with `N` entries costs at most `2N+7` work units. A Walsh-capable request costs at most `7N+80` work units, including a `min_cx` trial that ultimately selects dense synthesis.

Quantum binary planning, except with `init_prep="none"`, records a coarse estimate of the circuit-construction bytes. The estimate holds the source records, the binary model, 2048 bytes for each Aer native position, 16384 bytes for the circuit and register objects, the allowance of the dense syntheses and one block's construction arrays (`native.BINARY_POSITION_BYTES`, `native._binary_positions`). The Run compares that estimate with `max_bytes` when it prepares the circuit, and `construct_qhd` checks it before it allocates for a caller outside a Run. Planning does not refuse on it (`native._binary_native_bytes`, `QHD._select_binary_native`). Like the one-hot estimate, it is calibrated on Aer only and does not bound process memory.

Classical binary `ir_product` planning also checks the run's model phase against `QHD.max_bytes`. It sets aside bytes for the `Plan`'s source records, 48 bytes per grid state for the state buffers in memory, `16(sum_potential E_t + K + E_max)` bytes for phase buffers, and the binary model baseline. Here `E_t` is a potential table's size and `E_max=max(K,E_1,...,E_T)`. Other planning phases can require a larger limit. These amounts use the object sizes that the [engineering constants](../ENGINEERING_CONSTANTS.md) give, checked by measurement on the interpreter and library versions named there.

### Rotation-count checks {#rotation-count-checks}

With a synthesis budget and a binary `Plan`, `circuit_resources` first checks the classification of its rotations against the `Plan`'s `QHD.max_work` and `QHD.max_bytes`. It raises `ValueError` when the classification exceeds them. The classification synthesizes each distinct block of the `Plan` once and groups its angle magnitudes with `np.unique`. Its work and bytes cover the grouping of the `Plan`'s blocks, the angle formation of each dense diagonal by its full phase-table length even when no rotation remains, the grouping arrays, the Python magnitude and count objects, the final sort and the validation of the classified rotations (`resources._census_sizes`). The classification shares the byte limit with the binary model, its construction cache and the `Plan`'s source records.

Quantum binary planning checks the bytes of the binary model that `circuit_resources` builds without a budget, after compilation releases its own model, with the source tables counted once. A `Plan` that passed planning can therefore be refused when a budget asks for the classification.

With a budget, a one-hot `Plan` checks the bytes of its classification beside its source records and the classified rotations (`resources._admitted_onehot_population`).

`run_resources` with a budget checks each inner binary `Plan`'s classification the same way. During that check, the kept states of the run's inner Results and the tables of its other inner `Plan` objects are in memory. `run_resources` can therefore reject a `Plan` that passed planning when those kept Results do not fit beside the classification.

### Constrained and refinement runs {#planning-constrained-and-refinement}

For an unrefined run, the recorded sums of limits are `(4 R + t_W R + 1) W` work units and `(4 R + t_B R) B` array bytes, with R = `max_iterations`, W = `max_work` and B = `max_bytes`. For quantum `auto` without a user `GaussianState`, `t_W = 4m` and `t_B = 3m`, with m the number of kept inequalities. Both are zero otherwise.

Each category is checked against W or B when it runs, and that check refuses a run. The recorded sums of per-category limits refuse nothing and are not runtime or peak-memory bounds.

Each representation that automatic selection plans checks at most four work categories and three byte categories, since its circuit's bytes are checked only when a kept Plan's circuit is built, and the round reuses the Plan of the representation kept. The preprocessing and point evaluations of the augmented-Lagrangian layer share the final W limit. The extra t term covers the trials of automatic selection, whose number is bounded.

For a run with refinement, the sums of limits are `(a R n_lev + t_W R + 1) W` work units and `(a R n_lev + t_B R) B` array bytes. Here R = `max_iterations`, `n_lev` = `max_levels`, W = `max_work`, B = `max_bytes`, and a = 6 for search-model levels and a = 4 for physical levels. For quantum `auto` without a user `GaussianState`, `t_W = 4(m+1)` and `t_B = 3(m+1)` with m kept inequalities, since the levels plan separately from the selection. Otherwise both are zero. These are sums of per-category limits over attempts, not counts of limit checks or a peak-memory bound.

The following lie outside these bounds:

- The refinement's geometry.
- Its marginal and joint-mass processing.
- Its own decompositions and evaluations of the inner objective at its level points.
- The JSON from which the records' content hashes are computed.

The number of JSON values of the run record grows in proportion to the completed work. It is at most $14d+77$ per completed level of $d$ inner variables, including slack variables, and $8d+13$ more for a level that made a stall split. The bytes of the run record have no separate budget ([engineering constants](../ENGINEERING_CONSTANTS.md#record-identity-json)).

A kept state's dense probability grid is held in memory for a refinement level only when the level's `QHD.max_bytes` and `QHD.max_work` allow it. Otherwise each use streams the kept state in blocks of 4096 grid points and forms the same probabilities without the grid.
