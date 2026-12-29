# Exact dense synthesis

This page is for contributors and for readers who check NWQLib's CX counts and work formulas. It describes how NWQLib builds a circuit that equals a dense unitary matrix to rounding, and its controlled form, where Qiskit's own synthesis is not exact. It also covers:

- how the control-route option chooses between the two controlled routes, as `DenseExact.control_route` in LCHS (linear combination of Hamiltonian simulation) and as `dense_control_route` in QLS (the quantum linear system solver) and `build_control_diagonal_generator_encoding`,
- how each construction counts the synthesis work against its limits,
- how an uncontrolled multiplexer is inverted.

The user guide for blocks is [Compose blocks](../blocks.md).

## Controlled dense unitaries

Lowering (building the Qiskit circuit from a [Program](../glossary.md#program)), the controlled constructions of LCHS, QLS and QSP (quantum signal processing), the dense LCU (linear combination of unitaries) SELECT and the QPE (quantum phase estimation) powers all add controls through `subroutines/qiskit_compat.controlled`. Qiskit 2.6.0 controls a composite gate by unrolling its definition and controlling each gate. It unrolls a dense `UnitaryGate` on two or more qubits through its own synthesis, which is not exact to rounding.

That synthesis replaces the Weyl coordinates of a two-qubit unitary by those of a special class whenever the average gate fidelity of the replacement is at least `1 - 1e-9`. A two-qubit unitary close to the identity thus loses its entangling part, with entry errors measured up to 4.2e-5 ([dependency issues](../dependency_issues.md)). Qiskit's quantum Shannon decomposition also omits multiplexed rotations of at most 1e-10 rad.

`controlled` therefore first replaces each such unitary in the definition, at any depth, by the circuit of `subroutines/_dense_synthesis.dense_unitary_circuit`, which equals it to rounding. No operator is formed to check the result.

A two-qubit unitary uses its KAK decomposition in the magic basis and at most three CX. A larger one uses the block-ZXZ quantum Shannon decomposition down to two-qubit blocks, with the CX savings of [Krol and Al-Ars (2024)](https://arxiv.org/abs/2403.13692v2) and optimization A.2 of [Shende et al. (2006)](https://arxiv.org/abs/quant-ph/0406176v5). A generic $n$-qubit unitary then takes $(22/48)\,4^n - (3/2)\,2^n + 5/3$ CX, the same count as Qiskit's `qs_decomposition`. A two-qubit block with a small second Weyl coordinate can keep one more CX, because moving the diagonal (optimization A.2 of [Shende et al. (2006)](https://arxiv.org/abs/quant-ph/0406176v5)) cannot remove the block's last coordinate exactly.

Only a Weyl coordinate, a one-qubit gate or a block entry within $2^{-46}$ of zero, of the identity or of an exact special value is replaced by that value, and each replacement changes the operator by an amount of that order (`ROUNDING_WINDOW`, [engineering constants](../ENGINEERING_CONSTANTS.md#dense-synthesis-rounding-window)). `tests/test_dense_synthesis.py` checks the entry error for one to five qubits, the CX counts and the special classes, and `tests/test_scientist_lchs.py` compares controlled LCHS branches with SciPy exponentials.

A `UnitaryGate` that is controlled directly, as in the dense LCU SELECT, the dense QPE powers and the coherent QPE powers, is synthesized from its whole controlled matrix by `subroutines/_dense_synthesis.controlled_unitary_circuit`. Qiskit's own `UnitaryGate.control` synthesizes the same matrix by quantum Shannon decomposition and keeps the result when `numpy.allclose` with `atol=1e-7` and `rtol=1e-5` accepts it, and otherwise falls back to an `Isometry` circuit.

For one-qubit X, Y and Z rotations by 1e-8 to 1e-2 with one to three controls, the kept results of `UnitaryGate.control` erred by up to 7.9e-6 per entry, and for `RX(1e-7)` with three controls the fallback raised `ValueError`. The sweep used Qiskit 2.5.2, and the `ValueError` occurred again with 2.6.0 ([dependency issues](../dependency_issues.md)). For a random 512 × 512 unitary with one control, [dependency issues](../dependency_issues.md#controlled-unitarygate) compares the time and gate count of this synthesis with those of Qiskit's `qs_decomposition` and `UnitaryGate.control`.

The controlled matrix is block diagonal with respect to each control qubit, so the exact synthesis demultiplexes it at the top ([Shende et al. (2006)](https://arxiv.org/abs/quant-ph/0406176v5), Theorem 12) and synthesizes the two halves without optimization A.2 of that work. On $m \ge 3$ qubits this takes at most $(25/96)\,4^m - 2^m + 4/3$ CX, the largest count that Qiskit 2.5.2 reached for the same controlled matrices in tests, and at most $(11/16)\,4^m - 2^{m+1}$ instructions. A base matrix that is not unitary to rounding is synthesized as its unitary polar factor, which differs from it by the order of its unitarity defect.

Controlling each gate of the synthesized base unitary instead takes about four times as many CX with one control, the case of every QPE power. In tests on up to seven qubits it took fewer only with four or more controls, for example 1476 instead of 4140 CX for a two-qubit branch with five controls. For `U = expm(-i t G)` with t from 1e-10 to 10, one to three system qubits and one to three controls, the entry error stayed below 4.1e-14, also after decomposition into U and CX. The software versions, the platform and the generators G of these tests were not recorded, so this value describes those tests and is not an error bound.

`subroutines/_dense_synthesis.controlled_synthesis_size` derives the work and bytes that the LCU and QPE limit checks and the coherent QPE builder count for this synthesis. `inverse()` of the resulting gate follows Qiskit's `ControlledGate.inverse` and synthesizes the adjoint through `UnitaryGate.control` again. `subroutines/qiskit_compat.inverse_realized_gate`, which lowering uses for adjoint blocks, reverses the exact definition instead.

An uncontrolled `UnitaryGate` stays a matrix in the logical circuit, and Aer applies that matrix directly. Before compiling, the following targets replace each dense `UnitaryGate` outside control-flow blocks and annotated operations by the same exact synthesis (`qiskit_compat.exact_dense_unitaries`):

- the Nexus preparation,
- NWQ-Sim,
- IonQ with its QIS gateset,
- IBM at optimization levels 0 and 1,
- Aer with a noise model whose gate basis omits the unitary instruction.

Optimization levels 2 and 3 of NWQ-Sim, IonQ and IBM resynthesize two-qubit blocks with Qiskit's own synthesis, so they receive the logical circuit as given, and remote compilers such as Nexus apply their own passes. The MPS state preparation (`subroutines/state_preparation/mps_circuit.py`) synthesizes its two-qubit gates with `dense_unitary_circuit` too.

## Dense control route

The `control_route` option of `DenseExact`, the LCHS `dense_exact` backend, and the `dense_control_route` option of `QLS` and `build_control_diagonal_generator_encoding` select one of two routes by which a construction adds controls to a dense unitary on two or more qubits (`subroutines/_dense_synthesis.select_dense_control_route`).

| Value | Route |
| --- | --- |
| `"gatewise"` | Synthesize the unitary with `dense_unitary_circuit` and let Qiskit control each synthesized gate |
| `"whole_matrix"` | Synthesize the controlled matrix with `controlled_unitary_circuit`, as for a directly controlled `UnitaryGate` |
| `"auto"` (default) | The whole-matrix route for one control and the gate-wise route for two or more (`AUTO_WHOLE_MATRIX_MAX_CONTROLS`, registered with its derivation in [engineering constants](../ENGINEERING_CONSTANTS.md#circuit-free-synthesis-laws)) |

The option is part of the Method and of the `Plan`'s identifier. Planning, the limit checks, the resource formulas and lowering read the same route.

For Haar-random unitaries on 2 to 5 qubits (Qiskit 2.5.2), the whole-matrix route took fewer CX than the gate-wise route by these factors:

| Controls | Times fewer CX on the whole-matrix route |
| --- | --- |
| one | 3.2 to 4.0 |
| two | 3.6 to 3.8 |
| three | 1.9 to 2.1 |

The classical work of the whole-matrix route is about $88 M^3$ units with one control, against about $28 M^3$ for the synthesis of the $M$-square unitary alone. The work grows about eight times and the bytes four times per added control. Both routes give the controlled matrix to rounding (`tests/test_dense_control_route.py`).

The route applies to three constructions that hold the dense matrix:

- an LCHS `dense_exact` branch on its address bits,
- the controlled QLS query of a planned dense dilation,
- a `dense_dilation` child controlled by the combine qubit of a two-child `build_control_diagonal_generator_encoding` generator.

On the whole-matrix route an LCHS constant-source branch is one unitary, its evolution times the matrix of its input preparation. On that route, a joint-generator branch is controlled part by part, the child through its controlled dilation and the diagonal rotation gate-wise, with the branch's global phase as a phase gate on the control (`qiskit_compat.controlled`).

A one-qubit unitary keeps Qiskit's exact definition on both routes. A supplied circuit, such as a supplied encoding circuit (`encoding.native`), a supplied preparation or the ADAPT-GCiM reference, is controlled gate-wise on every route, because its matrix is not known and it may hold operations without one. The parity control of a QSP pass controls the whole pass and is gate-wise on every route. The evolutions of the LCHS `qsp_block_encoding` backend control a `dense_dilation` child gate-wise on every route as well.

## Limit checks of the exact synthesis {#admission-of-the-exact-synthesis}

For one `dense_unitary_circuit` on $m$ qubits, with $M = 2^m$, `subroutines/_dense_synthesis.dense_synthesis_size` gives:

- the work, $113 M^3/4 + (m^2 + 16 m + 512) M^2$ units,
- the working bytes, $320 M^2 + 65536$,
- the kept bytes, $352 M^2 + 16384$.

These formulas are derived in the docstring of `dense_synthesis_size` and registered in [engineering constants](../ENGINEERING_CONSTANTS.md#circuit-free-synthesis-laws). `controlled_synthesis_size` gives those of a directly controlled matrix. `subroutines/qiskit_compat.dense_synthesis_widths` lists the syntheses that a rewrite would make, without making them. A Haar-random unitary on 8 qubits took 0.57 s and one on 9 qubits 2.6 s on one core (Apple-silicon Mac, Qiskit 2.5.2, one thread, `dense_synthesis_size` docstring).

### Gate-wise control formula

On the gate-wise route, when a construction controls a composite gate that holds dense unitaries, `qiskit_compat.controlled` replaces each by its exact synthesis, and Qiskit then controls every synthesized gate, once for every place where the synthesis occurs in the gate. This control step has its own counting formula, the gate-wise control formula of `gatewise_control_counts` and `gatewise_control_size`.

For one synthesis on $m$ qubits with $k$ controls, `gatewise_control_counts` bounds two counts: the gates that Qiskit unrolls (the gate count of `dense_synthesis_gate_census` plus the global phase) and the instructions that it produces. Qiskit 2.6.0 turns a U gate and an RZ gate into these numbers of instructions:

| Controls | Instructions from a U gate | Instructions from an RZ gate |
| --- | --- | --- |
| 1 | 1 | 1 |
| 2 | 21 | 8 |
| 3 | 86 | 36 |
| 4 | 193 | 64 |
| 8 | 829 | 276 |

A CX or the global phase becomes one instruction and an H seven, for every $k$. `CONTROLLED_U_INSTRUCTIONS` and `CONTROLLED_RZ_INSTRUCTIONS` store these counts for 1 to 64 controls.

`gatewise_control_size` counts 2048 units of planning work for each unrolled gate and 16 for each produced instruction. Its kept-byte formula allows 320 bytes for each instruction, a coarse allowance above the 67 to 267 bytes of resident memory per instruction that kept controlled gates held. `qiskit_compat.dense_control_counts` adds these counts over the occurrences of the dense unitaries in a gate.

Haar-random syntheses on 4 to 7 qubits with one to eight controls (Qiskit 2.5.2, Apple-silicon Mac, one thread) gave these results:

- The formula counted 1.0 to 1.19 times the produced instructions.
- Qiskit's control call took 4.4 to 35 ns per unit of planning work, against 1.6 to 15 ns per unit for the synthesis itself.
- Together, the kept-byte formulas of the synthesis and of this step allowed at least 1.7 times the memory that the kept controlled gates held.
- The working and kept bytes of this step allowed at least 2.1 times the peak increase of resident memory during the call, wherever that increase exceeded 0.1 MB.

The formulas of the synthesis and of this step are checked against the same limits, which count units of planning work, not time.

For a random 512 × 512 unitary, the size of the dense dilation of a 256-dimensional QLS system, the results were these (Qiskit 2.5.2, Apple-silicon Mac, one thread):

- the synthesis gave 326,146 gates, 119,383 of them CX, in 2.6 s,
- Qiskit's control took 3.8 s with one control and 27 s with two,
- the controlled circuit held 391,679 and 2,914,498 instructions, where the formula counts 424,445 and 3,400,957.

### Where each construction checks the synthesis

The table lists the constructions that synthesize dense unitaries and how each checks the cost of those syntheses against its limits.

| Construction | Syntheses | Checked against |
| --- | --- | --- |
| QLS query of a dense dilation with controls on given control values, in the Hermitian dilation of a non-Hermitian inverse and in both shortcuts | The forward and the adjoint dilation on $\log_2(p) + 1$ qubits for padded dimension $p$, each once per Run, and Qiskit's control of each with one control, or two in `shortcut_dilation`. On the whole-matrix route, which `"auto"` takes for one control, the forward and the adjoint controlled dilation instead | `QLS.max_work` and `max_bytes` at planning |
| Supplied QLS encoding (`encoding.native`) in a query with controls on given control values, and a supplied RHS circuit in a shortcut | The dense unitaries of the supplied circuit and Qiskit's control of them, gate-wise, in each controlled version, two for the encoding, two for the RHS of `shortcut_native_svp` and four for that of `shortcut_dilation` | `QLS.max_work` and `max_bytes` at planning |
| LCHS `dense_exact` SELECT with address bits, with or without a constant source | One on the $q$ system qubits per physical branch, none for $q = 1$, and Qiskit's control of each branch with the address bits. On the whole-matrix route one controlled branch on $q + a$ qubits per physical branch on $q \ge 2$ qubits, after the matrix of a constant-source branch's input preparation is formed | `LCHS.max_select_work` and `max_bytes` at planning |
| LCHS `qsp_block_encoding` evolution with a dense-dilation child | For each distinct controlled or adjoint form of the generator query that the chosen route builds, one synthesis for each controlled call of a dense child in that form, two for a call of its adjoint, with Qiskit's control of the synthesized gates, gate-wise on every route (`parameters._dense_child_syntheses`) | `LCHS.max_select_work` and `max_bytes` at planning |
| `build_qsp_evolution_encoding` and `build_control_diagonal_generator_encoding` | Those in the passes or branches that they control, and Qiskit's control of every occurrence, except the second control of a gate that an earlier control unrolled, which neither builder counts | Their own `max_work` and `max_bytes` |
| Dense QPE powers, `build_coherent_qpe_circuit` and the dense LCU SELECT | One controlled matrix per power or branch | QPE `max_work` and `max_bytes` at planning, the builder's own limits and `_admit_lcu` |
| ADAPT reference preparation from a supplied circuit | The dense unitaries of the circuit and Qiskit's control of them, once per Run for the Hadamard-test and joint-state queries | `ADAPT.max_products` and `max_bytes` at planning |
| Explicit ADAPT verification of a quantum `Plan` with a supplied reference circuit | The dense unitaries of the uncontrolled reference, once | `AdaptVerificationOptions.max_products` and `max_bytes`, before the synthesis |
| Controlled transform (`transform_block`) of a dense-dilation encoding, a supplied encoding circuit (`encoding.native`) or a supplied preparation, such as a FixedGCIM basis state | The dense unitaries of the base and Qiskit's control of them, once per base and Run, shared by its controlled forward and adjoint | The physical memory, or the `max_bytes` of a standalone `lower_qiskit`, before the synthesis. A Run counts the work in `ExecutionTrace.synthesis_work` once the preparation is saved, and the transformed record includes the same work in its `construction_work` |
| Compilation to the gate basis by NWQ-Sim, Nexus, IonQ with the QIS gateset, IBM at levels 0 and 1, and Aer with a noise model whose basis omits the unitary instruction | Each distinct uncontrolled dense matrix once per Run object, through the Run's synthesis cache | The physical memory, with the kept bytes of the Run's synthesis cache, before the syntheses. The Run counts the work of the matrices missing from the cache in `ExecutionTrace.synthesis_work` once the preparation is saved |
| MPS preparation on n qubits | At most `layers * (n - 1)` two-qubit syntheses, none when every bond dimension the sweep can keep is one | The builder's `max_svd_work`, once with the TT-SVD and the layered construction before the first SVD, and its `max_bytes` before the first synthesis. LCHS planning compares the same total with `LCHS.max_svd_work` |

QLS counts the forward and the adjoint synthesis of a controlled dense query and their control against `max_work` and `max_bytes` at planning. An explicit `max_work=1_000_000_000` permits at most 64 padded coordinates for this route.

LCHS counts its `dense_exact` branches and dense-dilation QSP children against `max_select_work` and `max_bytes`, whose defaults are `None` (no work cap) and `None` (the physical memory). With an explicit billion-unit work cap and the default limit of 4096 address slots (`DenseExact.max_select_slots`, the basis states of the address register), the formulas of the dense SELECT stage for generic homogeneous branches permit at most 16 power-of-two branches at $q=6$, 64 at $q=5$, 256 at $q=4$ and 1024 at $q=3$. At $q=5$ and $q=6$, the next power-of-two branch count exceeds that work cap, and planning reports bytes first when they also exceed `max_bytes`. Independent spectral and PREP checks and complete execution remain separate, as the [LCHS limits table](../algorithms/lchs_guide.md#what-fits-the-default-limits) explains.

### Synthesis cache of a Run

Compilation to the gate basis synthesizes through `Run._exact_dense_unitaries`, which keeps the circuit of every synthesis until the Run is closed, keyed by the shape, dtype and bytes of its matrix. A later preparation that holds the same matrix, even in new gate objects, receives a copy of that circuit, which equals a new synthesis because the synthesis is deterministic. A reopened Run starts with an empty cache.

The `Plan` of a QLS inverse of an 8-dimensional Hermitian dense system with a random dense observable has 35 readout settings, and its 35 preparations on NWQ-Sim make two syntheses, one for each of its two distinct dense unitaries.

Before compilation to the gate basis starts a batch of syntheses, the Run compares the largest working allowance of the batch, plus the kept allowances of the batch and of every circuit in its cache, with the physical memory. When the cache alone takes the sum over the physical memory, the Run empties the cache and checks the syntheses of every dense matrix of the circuit by themselves. Emptying the cache changes no circuit, but a later preparation synthesizes those matrices again and counts them again. A batch that does not fit is refused before its first synthesis, and the preparation fails as any failed preparation does.

The Run counts the work of the syntheses that compilation to the gate basis or a controlled transform makes for a preparation. It saves this work with the preparation's [charge](../glossary.md#charge) in the transaction that first saves the preparation's lowering result. That transaction saves the preparation record of a local preparation and the local data of a remote one.

A preparation that fails or is interrupted before that transaction counts no synthesis. When it left circuits in the cache, later preparations reuse them without counting them, so `ExecutionTrace.synthesis_work` is a lower bound on the synthesis work of the Run. A reopened Run synthesizes a matrix again and counts it again.

Qiskit also controls the other gates of a controlled composite, such as the projector phases and multiplexers of a QSP pass or the input preparation of a controlled LCHS source branch, and a backend later compiles the controlled circuit to its gate basis. These costs lie outside the formulas above, and [Limitations and open work](../ROADMAP.md#controlled-dense-query-construction) lists them as open work.

## Adjoint multiplexers

An uncontrolled, complete multiplexer can be adjointed by conjugate-transposing each stored target matrix and keeping the same address order. Aer applies that table directly when its target supports the `multiplexer` instruction (Aer 0.18.0 `QubitVector::apply_multiplexer`, [source](https://github.com/Qiskit/qiskit-aer/blob/0.18.0/src/simulators/statevector/qubitvector.hpp#L1305-L1340)). The table route copies each conjugate-transposed 2×2 entry, allocating $64 \cdot 2^k$ new array bytes for $k$ controls, and forms no dense operator.

The adjoint identity holds for the stored matrices. Equality to an inverse also requires unitary table blocks, so a forward/adjoint pair of `multiplexer` instructions has the table's Gram defect in addition to execution error.

An outer control expands the multiplexer into a gate circuit. QSP evolution and controlled QLS queries therefore construct the inverse by reversing the built forward definition before copying repeated child queries. This reuses the forward synthesis of the uniformly controlled gate (UCG). Gate-wise control still processes each query occurrence. Uncontrolled uses of the `multiplexer` instruction, including Lanczos readout and direct block adjoints, keep their adjoint tables.

`inverse_realized_gate(..., native_ucg=False)` selects the reversed-definition route when a caller knows the inverse will be controlled or decomposed. With `native_ucg=True`, execution of the `multiplexer` instruction itself remains conditional on the later transformations and backend target. A backend that decomposes an adjoint table constructs a separate numerical synthesis whose error must be assessed in that representation.

## Source map

The CX counts and work formulas above rest on these sources. The selection relations of blocks are mapped in [Compose blocks](../blocks.md#source-map).

| Relation | Source | Location | Code |
| --- | --- | --- | --- |
| KAK decomposition of a two-qubit unitary in the magic basis, with the real and imaginary parts of the symmetric unitary sharing a real eigenbasis | [Shende et al. (2004)](https://arxiv.org/abs/quant-ph/0308033v3) | Proposition IV.3 and its proof | `subroutines._dense_synthesis._weyl`, `subroutines._dense_synthesis._local_factors` |
| Three-CX circuit of exp(i(a XX + b YY + c ZZ)), with every rotation angle negated for Qiskit's rotation convention | [Vatan and Williams (2004)](https://arxiv.org/abs/quant-ph/0308006v3) | Sec. V and Fig. 6 | `subroutines._dense_synthesis._two_qubit_plans` |
| Two-CX circuit after a diagonal that makes the trace of $\gamma$ real | [Shende et al. (2004)](https://arxiv.org/abs/quant-ph/0308033v3) | Proposition V.2 | `subroutines._dense_synthesis._two_qubit_up_to_diagonal` |
| Block-ZXZ decomposition and demultiplexing | [Krol and Al-Ars (2024)](https://arxiv.org/abs/2403.13692v2) | Secs. 4.1 and 4.2, Eqs. (5)-(10) | `subroutines._dense_synthesis._block_zxz`, `subroutines._dense_synthesis._demultiplex` |
| Demultiplexing a block-diagonal matrix, $U_0 \oplus U_1 = (I \otimes V)(D \oplus D^\dagger)(I \otimes W)$ with $U_0 U_1^\dagger = V D^2 V^\dagger$, the top step for a controlled unitary | [Shende et al. (2006)](https://arxiv.org/abs/quant-ph/0406176v5) | Theorem 12 | `subroutines._dense_synthesis._demultiplex`, `subroutines._dense_synthesis.controlled_unitary_circuit` |
| CX count $(25/96)\,4^m - 2^m + 4/3$ and instruction count $(11/16)\,4^m - 2^{m+1}$ of a controlled unitary on $m \ge 3$ qubits | NWQLib derivation from the recursion | `_dense_synthesis` module docstring (CX) and `controlled_synthesis_size` docstring (instructions) | `subroutines._dense_synthesis.controlled_synthesis_size` |
| Closing CX of the outer multiplexers merged into the central block as CZ gates, similar to optimization A.1 of [Shende et al. (2006)](https://arxiv.org/abs/quant-ph/0406176v5) | [Krol and Al-Ars (2024)](https://arxiv.org/abs/2403.13692v2) | [Krol and Al-Ars (2024)](https://arxiv.org/abs/2403.13692v2), Sec. 5.2, Eq. (11) | `subroutines._dense_synthesis._split`, `subroutines._dense_synthesis._append_gates` |
| Diagonal moved between consecutive two-qubit blocks (optimization A.2) | [Shende et al. (2006)](https://arxiv.org/abs/quant-ph/0406176v5) | Appendix A | `subroutines._dense_synthesis._apply_a2` |
| CX count $(22/48)\,4^n - (3/2)\,2^n + 5/3$ of a generic $n$-qubit unitary | [Krol and Al-Ars (2024)](https://arxiv.org/abs/2403.13692v2) | Abstract and Sec. 5.3 | `subroutines._dense_synthesis.dense_unitary_circuit` |
| Work $113 M^3/4 + (m^2 + 16 m + 512) M^2$, working bytes $320 M^2 + 65536$ and kept bytes $352 M^2 + 16384$ of one exact synthesis on $m$ qubits | NWQLib derivation from the recursion | `dense_synthesis_size` docstring | `subroutines._dense_synthesis.dense_synthesis_size` |

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Krol, A. M., & Al-Ars, Z. (2024). Beyond quantum Shannon: circuit construction for general n-qubit gates based on block ZXZ-decomposition. [arXiv:2403.13692v2](https://arxiv.org/abs/2403.13692v2)
- Shende, V. V., Bullock, S. S., & Markov, I. L. (2006). Synthesis of quantum-logic circuits. IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems, 25, 1000–1010. [arXiv:quant-ph/0406176v5](https://arxiv.org/abs/quant-ph/0406176v5) [doi:10.1109/TCAD.2005.855930](https://doi.org/10.1109/TCAD.2005.855930)
- Shende, V. V., Markov, I. L., & Bullock, S. S. (2004). Minimal universal two-qubit controlled-NOT-based circuits. Physical Review A, 69, 062321. [arXiv:quant-ph/0308033v3](https://arxiv.org/abs/quant-ph/0308033v3)
- Vatan, F., & Williams, C. (2004). Optimal quantum circuits for general two-qubit gates. Physical Review A, 69, 032315. [arXiv:quant-ph/0308006v3](https://arxiv.org/abs/quant-ph/0308006v3)
