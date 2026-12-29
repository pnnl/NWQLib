# LCHS work and memory limits {#planning-limits}

When a [linear combination of Hamiltonian simulation (LCHS)](lchs.md) calculation reaches a limit, identify which operation needs more work or memory. In $du/dt=-Au+b$, the [input representation](lchs_guide.md#inputs) and [evolution method](lchs_evolution.md#native-methods-and-physical-coordinates) determine which formulas apply.

The Method's `max_select_work`, `max_spectral_work`, `max_quadrature_work`, `max_svd_work` and `max_readout_work` default to `None`, which sets no work limit. A positive integer sets a limit on the same counted work. `max_bytes` defaults to `None`, the physical memory of the computer, which each step reads when it checks its arrays, and a positive integer sets an explicit byte limit. Work units count planned classical operations and do not predict runtime.

Each limit applies to one construction at a time, so every pair of an [automatic kernel and grid choice](lchs_accuracy.md#automatic-kernel-and-grid) is checked on its own, and planning stops at the first pair that exceeds a limit. `max_bytes` is checked against coarse estimates of the large numerical arrays a step is about to form. Python objects and SDK, compiler and process memory are not counted, so `max_bytes` does not bound the peak memory of the process.

## Quadrature selection {#quadrature-selection}

For the composite Gauss rule, planning first completes the scalar panel search. It then checks `max_quadrature_work` against the search work, 32 units per chosen node and the quadratic Gauss-rule construction work, before allocating the node arrays. A refusal names the complete work of that rule. The limit therefore covers the search plus the construction of the chosen rule, not every scalar probe.

With `dense_exact` and quantum execution, planning next compares the rule's node count $2mQ$, rounded up to a power of two, with `DenseExact.max_select_slots`. It refuses before computing any node or weight when that count exceeds the limit. A limit equal to the rounded count passes. The count is a lower bound on the address slots of the final layout, because each operator application that planning keeps holds one slot per node, zero amplitudes included, and at least one application stays.

Once the layout is known, planning compares its exact address slots with the same limit. This is the only check on other $k$ grids. A constant-source layout can therefore pass the first comparison and be refused by the second, whose message gives the exact branch, address-slot and qubit counts. Classical execution, the other backends and `resolve_lchs_coefficient_plan` have no such limit.

## Dense SELECT construction {#dense-select-construction}

The CX formula of the `dense_exact` backend depends on how the address bits control each branch:

- With gate-wise control, it bounds the gate count of the exact synthesis and counts each gate at Qiskit's CX count for that gate with the address controls added.
- With whole-matrix control, it is the CX bound of the whole-matrix synthesis on the system qubits and the address bits.

Planning counts the classical work and bytes of these steps against `max_select_work` and `max_bytes` ([exact synthesis check](../development/dense_synthesis.md#admission-of-the-exact-synthesis)):

- each node eigensystem and branch matrix ([Engineering constants](../ENGINEERING_CONSTANTS.md#numerical-choices-and-representation-sizes)),
- each branch synthesis,
- Qiskit's control of the synthesized gates with the address bits.

With one address bit, whole-matrix control counts the whole-matrix synthesis on the system qubits plus one instead. This work depends on the system dimension, the node and branch counts and the address width, not on the norm of the branch generator. [Sizes under explicit limits](lchs_guide.md#what-fits-the-default-limits) gives the resulting branch counts for generic dense branches.

Planning counts each dense-dilation block encoding that `qsp_block_encoding` calls against the same limits. Wherever an evolution query controls such an encoding, NWQLib synthesizes it exactly and Qiskit controls each synthesized gate.

The `dense_exact` backend computes one Hermitian eigensystem for each distinct $kL+H$ and reuses it for every elapsed time, including the source nodes. Classical evaluation applies the eigenphases to vectors without forming each dense propagator. A quantum SELECT forms one elapsed-time branch matrix at a time and synthesizes it within its work and byte limits. Its memory count includes the eigensystem factors in memory, matrix-formation workspace, synthesis and control workspace and completed branch circuits. Classical vector actions and explicit branch matrices have different operation counts, and the resource record counts the operations each performs. PSD recovery uses each application's elapsed time.

"Dense exact" names the ideal matrix function. Its binary64 evaluation and circuit synthesis carry eigensolver, phase-evaluation, contraction and synthesis errors, which are separate from the real-arithmetic LCHS approximation budget.

## Product-formula planning {#product-formula-planning}

Dense product-formula planning decomposes $L$ and $H$ once with the recursive Pauli block transform. Its work and output conversion grow as $qd^2$ for $d=2^q$. At `max_select_work=1_000_000_000`, decomposition sets aside 385,888,256 units at $d=1024$ and 1,686,179,840 at $d=2048$, accepting at most ten system qubits at this stage. At ten qubits, decomposition leaves 614,111,744 of these units for SELECT coefficient selection, whose limit on the label union follows from the work of the full Pauli-triangle expression in the [example at order two](#example-at-order-two).

These figures assume no identity coefficient, $p$ entries in each support of $L$ and $H$ and the full pair upper bound. They include support alignment and the work set aside for the dropped coefficient magnitudes. Angle-table work, bytes and circuit construction remain separate limits on a complete `Plan`.

### Commutator-bound expression

Product-formula selection builds one Pauli commutation table over the ordered union of the Pauli labels of $L$ and $H$, shares it across $k$-nodes and evaluates each node's bound coefficient once. A node's magnitudes are zero at the labels it prunes, which removes their contributions exactly. Each node's exact triangle coefficient therefore equals that of a separate Pauli commutation table on its kept terms with the same expression. Its outward-rounded value can differ from that of a separate table in the last bits, because the rounding factors count the pruned labels, and one count over the union chooses the expression for every node. Initial and source applications reuse that coefficient at their own elapsed times, pruning bounds and step counts.

At second order, the pair scan counts the $N(A)$ nested tests of the full Pauli-triangle expression once for all nodes, because its nested masks are formed once and reused by every node contraction. With $w=\lceil q/64\rceil$ mask words, the masks take $wN(A)$ word tests, and the contractions of the $K_n$ distinct nodes take $K_nN(A)$ weight products. Selection uses the full expression when the larger count, $N(A)\max(w,K_n)$, is at most 1,300,000,000. Otherwise it uses, for every node, the degree-capped suffix relaxation `bound_variant="relaxed_prefix"`, which uses $\min(S_i,D_i+D_j-a_i)$ for anticommuting $i<j$, with later mass $S_i$ and weighted anticommuting degree $D_v$ ([Trotter API](../api/subroutines/trotterization.md#the-error-bound)).

The selection count is a proxy that counts a weight product like a word test, not a measured time. $K_n$ counts the distinct $k$-nodes with kept terms, the same nodes in planning and in `LCHSRefinement` of the saved table, so both choose the same expression. The work and byte limits refuse the chosen expression with its requirement and never change it.

LCHS has no option to request either expression ([open work](../ROADMAP.md#explicit-pauli-triangle-expression-for-lchs)). The relaxation keeps the bound an upper bound on the commutator sum, and its larger value can raise step counts. The only recorded comparison, on one 400-term QCELS (quantum complex exponential least-squares) Hamiltonian rather than an LCHS table, gave 630 steps with the full expression and 870 with the relaxation.

Each node record gives the chosen expression as `bound_variant`, and the product-formula error summary lists the expressions in `trotter_bound_variants`. A classical plan records `census_word_tests`, `census_selection_count` and the $K_n$ `census_contractions` in `plan.reconstruction.classical_work`.

Fewer distinct nodes or kept terms lower the selection count but also change the quadrature and pruning error terms. The packed tests are counted once, while each of the $K_n$ distinct nodes adds $E+N$ contraction visits for the full expression or $2p+4E$ for the relaxation, with $E$ anticommuting label pairs and $N$ nested tests. The byte check includes the combined-node records and the arrays in memory.

### Example at order two

At order two, consider 200 distinct active $k$-nodes, nine active applications and one shared sorted union of $p$ nonidentity labels, with no identity coefficient. Use $p$ entries in each dictionary of $L$ and $H$ and at every node, with the pair and nested-test upper bounds $E=P$ and $N=J$. The table below uses one billion work units for each stage. Fixed-step refinement uses `LCHSRefinement.max_structural_work`, while the classical and SELECT stages use `LCHS.max_select_work`.

For $P=p(p-1)/2$, $J=p(p-1)(2p-1)/6$ and these widths, the full expression and its contractions cost $201(P+J)$. Each stage adds its preparation and application work. Selection takes the full expression whenever $200J\le1{,}300{,}000{,}000$, that is for $p\le269$. For $p$ above a stage's entry in the table and up to 269, that stage refuses the full expression and states the work it needs, and LCHS cannot request the relaxation instead. From $p=270$ selection takes the relaxation, $P+200(2p+4P)$ with its contractions, which costs 29,196,315 units at $p=270$ and stays below one billion units before preparation up to $p=1580$.

| System qubits | Stage | Largest $p$ for the full expression |
| --- | --- | --- |
| 20 | Proven fixed-step bounds | 244 |
| 20 | Classical stage | 246 |
| 20 | SELECT coefficient selection (4096 address slots) | 246 |
| 9 | Proven fixed-step bounds | 245 |
| 9 | Classical stage | 246 |
| 9 | SELECT coefficient selection (4096 address slots) | 246 |

The figures in the table are work-only stage upper limits, before decomposition, the classical actions, SELECT angle tables and circuit construction. The full limit check also includes the data in memory and the storage of the Pauli commutation table, so these figures do not imply that a complete dense `Plan` fits. At 20 qubits a single dense complex128 matrix has $2^{40}$ entries and needs 16 TiB before workspace. Compare that requirement with the machine's physical memory, which supplies the default byte limit.

A homogeneous 200-node SELECT uses 256 address slots, while the field-padded layout with an initial state and eight source applications uses 4096. Padding adds address-slot records and angle storage but no $k$ nodes. The work and byte formulas of the Pauli commutation table are applied to the shared structure and the distinct node contractions ([Engineering constants](../ENGINEERING_CONSTANTS.md#other-numerical-guards)). Each caller adds its own preparation and application work.

### Pauli pruning {#pauli-pruning}

A product-formula backend removes a Pauli term of a node generator $k_jL+H$ when its combined coefficient has magnitude at most $10^{-12}\max_l\max(|h_l|,|k_jl_l|)$, the largest coefficient of $H$ or $k_jL$ at that node over all labels, the identity included. The rule is homogeneous, so changing the unit by $A\to\sigma A$, $T\to T/\sigma$ keeps the same terms. It removes the rounding residual of an exact cancellation, and it can also remove a real small term beside a large one, including a rotation beside a large identity.

For example, for $A=i\,2^{40}I+\begin{pmatrix}.5&.125\\.125&.5\end{pmatrix}$, $T=10^{-3}$ and `Trotter(steps=8)`, the off-diagonal term is removed at every node with $|k|\lesssim8.8$, and `trotter_pruning` reports 3.2982e-4.

At node $j$, the stored value $d_j$ (`upper_dropped_mass`) bounds the sum of the absolute values of the dropped Pauli coefficients from above. Each Pauli has unit operator norm, so $d_j$ also bounds the norm of the removed terms. Duhamel's formula bounds their effect on one branch evolving for time $t$ by $td_j$. For fixed-step `trotter`, summing over the nodes and the operator applications gives the physical L2 bound

```math
\texttt{trotter\_pruning}=\sum_a|w_a|\,\lVert\psi_a\rVert\,e^{st_a}\sum_j|c_j|\,|t_a|\,d_j,
```

with $w_a$ the Duhamel weight of application $a$ (one for the initial state), $\psi_a$ its input vector, $s$ the PSD shift and $t_a$ its elapsed time. This is a bound on one part of the product-formula error, which stays unknown at a fixed step count, so the total error stays unknown. `print(result)` shows a nonzero value as `Pauli pruning bound: ... in the physical solution; a part of the unknown product-formula error, not total physical-output error`. A zero or unknown value prints no line, and an unknown value keeps its reason in `plan.facts`. The periodic construction, `trotter_error_budgeted` and sampled branch pairs have no such entry.

With `trotter_error_budgeted`, the product of the summed magnitudes of the dropped coefficients and the evolution time is reported, rounded upward, as the pruning bound. The product formula is selected against the requested error budget minus that pruning bound, rounded downward. Its formula bound and the combined pruning-plus-formula bound are reported rounded upward. These directions ensure that the exact sum of the reported contributions and the reported total do not exceed the requested error budget. Selection can require additional steps or fail when no positive representable formula error budget remains.

## Circuit memory estimate {#circuit-memory-estimate}

`max_bytes` defaults to the physical memory of the computer. Besides the array checks of [Planning limits and numerical scope](#planning-limits), `prepare` compares it with an estimate of the circuits' memory before building them. The estimate is coarse and is not a bound on process memory. Its coefficients come from calibration on the local Aer simulator, and other backends use the same count without a calibration of their own. A refusal states the bytes needed and names any calls the estimate could not count. The comparison continues for the other calls, so such a call adds nothing to the estimate. A Run keeps the limit of its Method, so a larger limit needs a new plan with a larger `max_bytes`.

| Construction | Estimate | Calibration on Aer, measured peak over the estimate |
| --- | --- | --- |
| Periodic stencil | 1024 bytes per counted top-level circuit instruction | At $q=10$, 1.43 at $T=1$ for an estimate of 85 MB, 1.05 at $T=3$ for 417 MB and 0.95 at $T=10$ for 2.5 GB |
| Sampled product-formula rows on Aer | An allowance of $16384+256N+1024C$ bytes per shared template, for $N$ instruction entries and $C$ CX gates, counted with its copies during compilation, plus 32 KiB per row | 3.98 for 8 rows of 64 steps and an estimate of 6.4 MB, and 1.62 for 8 rows of 256 steps and an estimate of 24 MB. The ratio at the smaller size includes load and grouping allocations |
| Coherent `qsp_block_encoding`, `dense_exact` and direct preparations | Partial. Direct preparations and the blocks with a declared size are counted | No calibration of the whole construction |

These points used Python 3.12.14 and Aer 0.18.0 on an Apple M3 Max. They do not calibrate the estimate for other constructions or for a computer with less memory. These cases have no calibrated estimate:

- sampled rows with a QSP bank,
- supplied or product-state inputs inside a row,
- controlled band and Pauli encodings,
- supplied encodings,
- X gates with more than three controls.

A template left in Aer by an earlier request is not counted by a later request that does not name it.

## Classical product-formula evaluation {#classical-product-formula-evaluation}

For a classical Pauli product formula, planning records the coefficient table once per $k$ node and the elapsed time, step count and evaluation choice per operator application. Each rotation angle is computed when the action is applied, as coefficient times elapsed time divided by steps, in that order. The limit check takes the largest of the decomposition, node-table construction and action phases, and every saved table still in memory stays counted.

Each operator application uses one of two evaluations, with these work estimates for dimension $D$, $r$ effective repetitions and $R$ rotations per step:

- Vector evaluation applies each rotation as `cos(a)*v - i*sin(a)*P@v`. Its work estimate is `r*R*(W_action + 2*D)`, where `W_action` is the work count of one single-label Pauli action on a $D$-entry vector. The vector update adds one $D$-entry scaling and one $D$-entry scaled addition per rotation, with the scalar trigonometric preparation included in `W_action` and in those two passes.
- Dense evaluation, which a large repetition count can select instead, uses one dense step and binary powering. Its work estimate is `R*D**2 + (floor(log2(r))+popcount(r)-1)*D**3 + D**2`.

Effective repetitions are `max(1, steps)` for the saved step count.

The evaluation with the smaller work estimate is chosen, the vector evaluation when they are equal, independently of `max_bytes` and `max_select_work`. Both evaluations apply the same saved product formula and differ only in the order of floating-point evaluation. The limits accept or refuse the chosen evaluation, with its arrays counted beside every saved table still in memory. A cheaper dense evaluation that does not fit is therefore refused rather than replaced by the vector evaluation. The work estimates are operation-size estimates, not timing predictions.

The node table, per-node steps, evaluation choices and their work are saved in `LCHSData.host_actions` of the `Plan`. Construction work and aggregate action work are in `plan.reconstruction.classical_work`. `result.applications` holds one record per operator application with its schedule and component error evidence. The classical evaluation gives an upper bound on the JSON size of these records, so the Run sets aside their bytes together with the outputs.

Reading a report or a saved result neither chooses an evaluation again nor evaluates an action. Constant-source nodes use their own elapsed time and PSD recovery. The `dense_exact` backend instead forms one Hermitian eigensystem per node and uses it for every operator application, the nonzero initial state and each constant-source node, each at its own elapsed time.

## Readout {#readout}

With quantum execution, the readout evaluates the observable from its Pauli terms. A dense observable must be exactly Hermitian, and its matrix, zero-padded to the $N$ encoded coordinates, is converted once to its nonzero Pauli terms, at most $N^2$ of them, with $O(N^2\log N)$ work.

An exact scalar readout (`shots=None`) fixes the method's success and physical-condition bits and excludes dummy coordinates. A Pauli observable with $n_{\rm P}$ terms then needs $O(n_{\rm P}N)$ classical work on the $N$-coordinate encoded system. The normalized expectation divides the projected quadratic moment by the physical-slice mass. A physical quadratic form also applies the method's recovery factor.

With exact readout, the simulator reduces the saved state to scaled scalar statistics without shot sampling, subject to numerical rounding. The reduction sums the complete mass (the squared norm of the whole simulated state) and the success mass over array views. When the direct sum is too small or nonfinite, it uses a scaled scan in bounded tiles. It shares the physical mass when the two sets of outcomes coincide, and it evaluates the observable on the success-and-physical slice. Scaled statistics carry the recovery information needed for reanalysis. [Readout tolerance branches](../error_evidence.md#readout-tolerance-branches) explains which tolerance checks the masses.

Before the circuit runs, the saved state and the reduction's main arrays, for gathering the slice, the packed observable and the grouped action, are checked against the Run's `simulator_memory_mb` ([projected reduction workspace](../ENGINEERING_CONSTANTS.md#readout-allowances)). `max_select_work` covers SELECT construction. `max_readout_work`, whose default `None` sets no work limit, covers sampled-readout grouping comparisons.

Finite-shot observable readout of the coherent estimator groups qubit-wise-commuting Pauli terms into shared local bases. `shots` is the number of shots per group. Terms in a group share outcomes, so uncertainty calculations use the weighted group outcome and its covariance. Grouping reduces the number of settings. The variance of the grouped estimate at fixed total shots depends on the state, coefficients and allocation.

A padded normalized output also measures its physical-coordinate mass in an unrotated basis. Every counts setting measures all success and system qubits into one shared classical layout. A group decodes each label's parity from the coordinates of that label's support. The grouping comparisons count against `max_readout_work`.

The Result records each group's labels, basis, returned shots, shots postselected on success and weighted moments. The reported sampling radius sums Hoeffding radii over the settings, from the returned shots of each. Assume independent, stationary shots within each setting. The number of shots returned and any choice among repeated measurements must be independent of the outcomes. Under these assumptions the probability that the radius fails is at most `Coherent.fail_prob` (default 0.05). This failure probability is split equally over the settings that acquire counts, which include the physical-mass setting of a padded normalized output. The radius covers the shot noise of the finite circuit's moment, not its approximation error.

`Samples` holds its original-coordinate indices and counts as two integer arrays. Sampled group decoding and `Samples` read outcomes of at most 64 measured bits.

## Arrays and numerical range {#arrays-and-numerical-range}

Classical observable outputs use one action of the observable in its own dense, sparse or Pauli storage, with binary scaling combined with the vector's physical recovery before producing the scalar. A representable quadratic form can therefore remain available when its normalized moment or physical norm squared is not. If a common observable scale would erase a nonzero entry, the original unscaled action is used, chosen before execution, with no second action and no implicit dense conversion. Binary64 cancellation and heterogeneous-range limitations remain. An unrepresentable result is unavailable rather than a clipped value. Work and workspace include the observable copy and scans.

The PSD recovery `exp(shift*T)` can exceed binary64 while the physical solution does not, for example when strong growth acts on a tiny input. The coefficients and arrays then hold each recovery divided by `2**e`, with `e = floor(shift*T/ln 2)`, and `2**e` joins the binary output scale, so a representable solution is still returned.

Each weighted error component is formed from each application's recovery, input norm, Duhamel weight and operator bound using integer exponents. It is converted to binary64 once when complete, so a large recovery and a small input can still give a number. A completed component above the binary64 range is unknown with the reason `nonfinite_stage:<stage>`, and a positive component below that range is rounded up to a positive number. Exact zero stays zero. A recovery whose exponent `shift*elapsed/ln 2` is not a finite number leaves the components unknown with the reason `unrepresentable_psd_recovery:applications`.

NWQLib forms the Cartesian parts $L=(A+A^\dagger)/2$ and $H=(A-A^\dagger)/(2i)$ from one conjugate-transpose workspace. The parts are private arrays and become read-only after the PSD decision and any diagonal shift. Input whose dimension is not a power of two is padded as $A\oplus0$, with the known zero eigenvalue added to the original spectral endpoints. Sequential padding and in-place scaling bound the declared array storage by four encoded complex matrices plus the vector workspace explicitly set aside.

When only the coefficient table is requested, as by `resolve_lchs_coefficient_plan(problem)`, the spectral endpoints of the unpadded $L$ come from the same spectral function as in planning, and the padding zeros are added analytically. The limit check of that request counts the known NumPy arrays and excludes the linked eigensolver's queried workspace. PSD compensation remains part of the coefficients.

## Reference work {#reference-work}

The classical `selected_grid` reference reads the coefficient table at most once per distinct $k$-node with a nonzero coefficient. Fixed-step refinement reads every distinct $k$-node of the table once. Reading a row of the shared table without copying it costs one logical visit, and reading the identity coefficient and the upper bound on the summed magnitudes of the dropped coefficients costs two visits per node. The table is counted in the memory of the phase that reads it.

Preparation of the Pauli commutation table, application phases and bounds, vector actions and requested dense validation have separate work counts. Fixed-step refinement evaluates the saved step counts using the saved coefficients and the bounds on the dropped coefficient magnitudes. The work of the quantum `selected_grid` reference follows each executed gate's contraction arity, and its workspace includes state rearrangement copies.
