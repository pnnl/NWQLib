# QPE work and memory limits {#numerical-scope-and-planning-limits}

In [quantum phase estimation (QPE)](qpe.md), the [choice of estimator](qpe_guide.md#choose-an-estimator) sets the powers of the unitary that can be queried. Check the largest power and the cost of constructing it separately from the number of [measurements](qpe_guide.md#scientific-choices-and-actual-cost).

`max_power` and `max_trotter_steps` default to `None`. Planning checks `max_power` against the largest power in the QCELS or RWPE schedule and the largest power actually drawn for SPE or RFE. The [RWPE](qpe_guide.md#rwpe) times increase with the step index, so the last step fixes the maximum before the first measurement. A smaller `max_steps` requests a shorter walk. An explicit `max_trotter_steps` limits each power's product-formula steps. With `max_steps=0`, RWPE returns the prior. Both limits still apply if you request the template query directly.

`max_work`, when set, bounds the [work units](../glossary.md#work-units) of each planning stage whose work grows faster than its arrays. Each stage uses its own work formula, evaluated from the problem sizes before the stage runs. These stages are:

- the SVD that forms the polar factor of a dense unitary input,
- each dense block,
- the pair scan of the Pauli commutation table and the commutator count,
- the analysis of QCELS, SPE and RFE,
- the classical routine,
- the dense-to-Pauli conversion.

Each stage is compared with `max_work` on its own, and their sum is not. `max_work=None` is the default and sets no work cap.

`max_bytes`, by default the physical memory of this computer, bounds the arrays whose sizes are known in advance and a coarse estimate of each circuit's memory ([Memory during planning and preparation](#memory-during-planning-and-preparation)). For the power schedule, the padding of a non-power-of-two input, the automatic choice of $\tau$ and each Suzuki step, the work grows no faster than these arrays, so `max_bytes` alone bounds them. The RWPE update after each measured bit is scalar arithmetic, and `max_steps` bounds the number of updates.

Neither `max_work` nor `max_bytes` bounds the CPU time or memory of LAPACK or Qiskit. The `ExecutionLimits` shared by all methods cover circuit preparation, measurement and data. Symbolic evolutions and repeated steps remain compact until the Qiskit circuits are built explicitly.

When a limit check fails, the error names each exceeded limit with its current value and the value the step needs.

`NUMERICAL_RELATION_RTOL` is a dimensionless tolerance of the library's input checks and not an accuracy setting of the method (defined in `nwqlib._validation`).

## Work count of the QCELS analysis

The QCELS analysis limit check counts at most `(1 + QCELS_BRACKET_EVALUATIONS)*G = 65*G` objective evaluations, the $G$ grid points plus one bracket for each possible local minimum. Each evaluation counts 32 scalar size units per complex point, so the QCELS formula is $32\cdot65\cdot GN$ units plus 64 per scalar quadrature sample for the reduction. Here $N$ counts distinct complex points after quadrature reduction. These are conservative operation-size units, not measured CPU instructions.

Grid and scores use $O(G)$ storage and row temporaries $O(N)$, without a $G\times N$ matrix. Limits are checked before the schedule is built or measured and again before reanalysis. $\tau$ and the options already fix $N$ and $G$, so planning checks this analysis before the SVD of a unitary input and before the dense-to-Pauli conversion. Other planning stages have separate limit checks.

For example, the default has $N=11$, $G=4096$ and 22 quadrature queries, and its count in units is

```math
32\cdot65\cdot4096\cdot11+64\cdot22=93{,}717{,}888
```

A limit of 90 million rejects this analysis count before measurement, while 100 million and the uncapped default `max_work=None` accept this check.

## Memory during planning and preparation {#memory-during-planning-and-preparation}

Before it draws a schedule, planning compares the size of that schedule with `max_bytes`. For SPE and RFE, planning groups repeated draws before checking the analysis arrays. Two quadratures of each distinct power contribute to the query count $Q$. Each refusal names the stage, its bytes and the settings that set them. Here $S$ is `num_samples`, $K$ is `num_frequencies`, $d$ is `fourier_degree`, $P$ is the largest QCELS power from [Choose num_times and max_time](qpe_guide.md#qcels-schedule) and $Q$ is the number of logical queries.

| Estimator | Schedule size | Analysis size | Settings that lower them |
| --- | --- | --- | --- |
| `QCELS` | `64*2*(1 + min(num_times, P))` | `32*G + 256*Q + 128*N`, with `G = max(grid_size, 8*(max(p) - min(p)) + 1)` for the powers $p$ and $N$ complex points | `num_times`, `max_time/tau` while $P$ sets the minimum or the grid, `grid_size` while it sets `G` |
| `SPE` | `64*(2*S + 2*d + 1)` | `160*grid_size + 128*Q` | `num_samples`, `fourier_degree`, `grid_size` |
| `RFE` | `128*S` | `160*K + 128*Q` | `num_samples`, `num_frequencies` |
| `RWPE` | `64*max(1, max_steps)` | None | `max_steps` |

The schedule includes the drawn entries and, for SPE, its filter weights. RFE uses $K$ as the upper limit of the integer draw and allocates its frequency grid during analysis.

The analysis arrays are not allocated until the analysis runs. A `Plan` used only for its resource estimates can therefore set a larger `max_bytes` for an array it does not hold. A refusal against the physical memory offers this option, with the amount, when the part of the analysis size that follows the samples fits that memory. This covers the analysis of QCELS and SPE when the grid drives its size, and RFE when $K$ drives it.

A refusal driven by samples or schedule storage offers smaller settings instead, because planning holds those samples and entries. A refusal against an explicit `max_bytes` also names the size of its own check, so the next check can ask for more.

An explicit `max_bytes` takes the place of the physical memory in every later check of that `Plan`, including the circuit-memory check of `prepare`. A value chosen to make a large schedule plan therefore also lets those checks pass at sizes the computer may not hold, and it does not make execution affordable. Solving such a `Plan` still needs the analysis arrays.

`max_bytes` does not count the `Plan`, query, power and [`Program`](../glossary.md#program) records, and it does not bound them or the memory of the process. No check refuses a `Plan` because of these records, so a very large query count can exhaust memory during planning, while the limit stays satisfied.

The count of logical queries is at most `2*min(S, K)` for RFE, `2*min(S, d + 1)` for SPE and `2*(1 + min(num_times, P))` for QCELS, and it equals `max(1, max_steps)` for RWPE. These bounds hold before the schedule is drawn. Whole-plan measurements of sampled RFE and QCELS, with Pauli input and the product-formula construction, gave these traced heap totals divided by $Q$:

| Input | $Q$ | Peak during planning | Kept after planning |
| --- | --- | --- | --- |
| RFE, two qubits, $S=500$ | 1000 | 30,434 bytes | 23,488 bytes |
| RFE, two qubits, $S=2000$ | 4000 | 30,411 bytes | 23,370 bytes |
| QCELS, two qubits, `num_times=1000` | 2002 | 30,101 bytes | 23,368 bytes |
| RFE, ten qubits, $S=500$ | 1000 | 30,107 bytes | 23,545 bytes |

The measured totals are about 30 to 31 KB at the peak and 23 to 24 KB kept, per logical query, on these inputs ([Measured evidence](qpe_guide.md#measured-evidence)). They are not sizes of isolated objects or bounds on process memory, and they do not describe the exact trajectory, classical execution or RWPE. The process footprint of these runs gave no clean slope, and no exhaustion has been measured, so the query count at which memory runs out is not known. [Open work](../ROADMAP.md#qpe-plan-record-scale-on-the-query-count-axis) records this limit.

A schedule that passes planning can still be refused at `prepare`. When a circuit is prepared, and before it is built, the Run compares a coarse estimate of its memory with `max_bytes`. The estimate counts 200 bytes for each Aer native position, with each product-formula step counted through `powers.step_memory_bytes` and each dense power through `powers.dense_memory_bytes`. The estimate is calibrated on Aer only ([Prepared-circuit memory estimate](../ENGINEERING_CONSTANTS.md#prepared-circuit-memory-estimate)), and it does not bound process memory.

## Commutator count and common step {#commutator-count-and-common-step}

The pair scan of the Pauli commutation table counts the nested tests that the full Pauli-triangle expression would make for each anticommuting pair, every later term included. Planning uses the full expression when that count, times the number of 64-bit mask words, is at most 1,300,000,000 (`nwqlib.subroutines.trotterization.error_budget.EXACT_CENSUS_WORD_TESTS`). Otherwise it uses the second-order degree-capped suffix relaxation, with pair tests and weighted degrees only. The `Plan` names the expression it used ([Proposition 36](../mathematics.md#r36)). The work and byte limits are checked for that expression and refuse it with the amount it needs. QPE has no option to request the relaxation instead.

The work depends on the anticommuting pairs of the table, not on its number of terms alone. If all $L$ terms on $q\le64$ qubits anticommute pairwise, $N_{\rm pair}=L(L-1)/2$ and $N_{\rm nested}=L(L-1)(2L-1)/6$. Packed tests and magnitude visits then give the work $2Lq+2(N_{\rm pair}+N_{\rm nested})$ for the full expression and $2Lq+5N_{\rm pair}+2L$ for the relaxation.

Such a table has at most $2q+1$ terms. To see this, write each nonidentity Pauli string as a vector in $\mathbb F_2^{2q}$. The symplectic Gram matrix of $m$ pairwise anticommuting strings has a zero diagonal and ones elsewhere, so its rank over $\mathbb F_2$ is $m$ for even $m$ and $m-1$ for odd $m$, and that rank is at most $2q$.

At $q=20$ the bound and the formulas give at most 41 terms, 820 pairs, 22,140 nested tests and 47,560 work units for the full expression. A table with more terms has commuting pairs and makes no more tests than the formulas give at its $L$, so at a larger $L$ they are upper bounds on its counts and do not describe a real table. The limit checks use the counts of the table you supply.

An exact-trajectory `Plan` must also meet every power's error budget with one common step, within `max_trotter_steps` when that is set, so the commutator count does not set its term limit. Other planning work, storage and step limits also apply.

The exact trajectory's common-step selection computes the sum of the absolute values of the kept coefficients and the one-step rotation-angle discrepancy once for each step count it checks. It adds each identity phase that the circuit uses once to the exact running prefix. Each prefix is accepted only when its complete exact subtotal fits its error budget. The arithmetic reductions of each check take $O(L+K)$ visits for $L$ kept terms and $K$ requested powers. Neither these rechecks nor those of independent powers are compared with `max_work`.

The first step count inverts only the product-formula and pruning terms, so the rounding terms of the emitted step, phases and angles can exceed the margin those terms leave, as happens at tight budgets and long evolution times. Planning then checks the next count on the same grid and, if that also fails, one count from a conservative upper bound on the rounding terms. This takes at most two more checks and no new commutator count or circuit.

The count from the upper bound holds the product-formula term to at most half of the budget left after an upper bound on the terms that do not depend on the step count. It is a sufficient count, not the smallest one that fits.

For example, the default exact QCELS trajectory of $0.34\,ZI-0.11\,IZ+0.57\,ZZ+0.09\,XX+0.09\,YY$ at `ctrl_power_budget=1e-11` uses 5,350,300 steps, where the first count of 3,782,040 and the next count of 3,782,050 fail their checks.

The powers of one trajectory share one propagated state, so the correction changes their common grid and never one power's count alone. When no checked count fits, planning refuses, and the message names the power, each contribution and the margin. Such a refusal shows that this rule confirmed no count, not that the target error is unattainable. A larger `ctrl_power_budget` can be tried, with no guarantee that it passes, because each budget has its own counts and its own exact check.

## Dense powers {#dense-powers}

Let $d$ be the original dimension and $D$ the dimension of the system register after padding. Planning forms the polar factor $V$ of a unitary input once per `Plan` from one SVD of the original block, counted as $9d^3+8d^2$ units of planning work. The identity block stays unchanged. Classical execution and verification diagonalize $V$, not $A$. The exact trajectory constructs one block per distinct positive gap between consecutive powers, and a sampled `Plan` one block per distinct nonzero power. A gap of $k$ powers is constructed by repeated squaring of $V$ and built as a controlled dense block.

Each gap's limit check covers its matrix work, its synthesis and the cached matrices held in memory. Planning counts each block's matrix arithmetic in $D^3$ units per product of two $D$-square matrices:

- A unitary gap or power $k$ counts the $\mathrm{bit\_length}(k)+\mathrm{popcount}(k)-2$ products of an independent repeated squaring, although the squares of $V$ are shared within the `Plan` and a later block forms only the squares it lacks. Its bytes include every cached square, $16JD^2$ for the largest square index $J$ of the `Plan`'s exponents.
- A Hamiltonian power takes one product and also counts the eigendecomposition of the original block, $8d^3+32d^2$ units, because the first power that is constructed computes it and the others reuse it.

Planning adds $11\cdot8^m+(m^2+5m+256)\cdot4^m$ units for the synthesis on $m=n+1$ qubits with $n$ system qubits. Each block is checked against `max_work` on its own, so an explicit `max_work=1_000_000_000` accepts dense blocks on up to seven system qubits. The `Plan`'s total over its blocks is not compared with `max_work`.
