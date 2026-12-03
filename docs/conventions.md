# Conventions

These conventions fix the sign of time evolution, phase units, qubit and bit order, units, normalization and error metrics in every NWQLib method. Rows named after a method give a convention specific to that method. Paper notation often differs. The docstring of the implementing function states each departure, and each algorithm guide's source map links its steps to paper equations. The Code column names the module whose docstring states the convention.

Frequent lookups: [count keys and Pauli labels](#pauli-labels-count-keys-printed-kets), [occupation strings](#occupation-strings), [sign of time evolution](#evolution-sign), [`Eigenphase` in turns](#eigenphase), [units are labels](#units-are-labels), [norms of each error](#norms-and-metrics) and [block encodings and QSP phases](#block-encoding-and-qsp-conventions).

## Time evolution, phases and Hadamard tests

| Convention | Statement | Code |
| --- | --- | --- |
| <a id="evolution-sign"></a>Evolution sign | A Hermitian generator $H$ evolves as $\exp(-i t H)$. This covers Pauli-evolution blocks and product formulas, quantum signal processing (QSP) evolution of a block encoding of $A$ ($\exp(-i t A)$ at effective time $\alpha t$), the controlled powers $U = \exp(-i \tau H)$ of [QPE](algorithms/qpe.md), each [LCHS](algorithms/lchs.md) branch $\exp(-i t (k L + H))$ with $A = L + i H$, and each [QHD](algorithms/qhd.md) step. | `subroutines/hamiltonian_evolution/pauli_evolution.py`, `subroutines/qsp/evolution.py`, `algorithms/qpe/method.py`, `algorithms/lchs/time_independent_terms.py`, `algorithms/qhd/compiler.py` |
| <a id="qhd-schedule"></a>QHD schedule | `QHD.schedule` is a record whose `kind` names the formula of the weights in $H(t) = a(t) K + b(t) V$, with $K$ the kinetic operator and $V$ the objective. Details in the note below the table. | `algorithms/qhd/schedules.py` `step_weights` |
| <a id="linear-dynamics"></a>Linear dynamics | `LinearDynamics` is `du/dt = -A u + source`, so the homogeneous solution is `expm(-A (time - initial_time)) initial_state`. | `problems/records.py` `LinearDynamics` |
| <a id="adapt-generators"></a>ADAPT generators | Pool members are anti-Hermitian generators $A_j$. Basis states apply $\exp(\theta A_j)$ to the reference, and the screening gradient is $\langle [H, A_j] \rangle$. At a fixed angle, replacing $A_j$ by $-A_j$ changes the basis. | `subroutines/fermionic_pool.py`, `algorithms/gcim/adapt_acquisition.py` |
| <a id="eigenphase"></a>Eigenphase | `Eigenphase` is $\phi$ in turns, in $[0, 1)$, with $U v = \exp(2 \pi i \phi) v$. For a Hamiltonian, $U = \exp(-i \tau H)$ and $\phi = -\tau E / (2 \pi)$ modulo 1, so the phase order need not follow the energy order. Details in the note below the table. | `problems/records.py` `Eigenphase`, `algorithms/qpe/records.py` `energy_phase_turns` |
| <a id="estimator-target"></a>Estimator target | An `Eigenproblem` asks for the smallest eigenvalue in its full space or explicit sector, while a QPE estimator returns one eigencomponent of the prepared state. Details in the note below the table. | `problems/records.py` `Eigenproblem`, `algorithms/qpe/method.py` `SPE`, `algorithms/qpe/numerical.py` `spe`, `algorithms/qpe/verification.py` |
| <a id="hadamard-test"></a>Hadamard test | The ancilla starts in $\lvert + \rangle$, controls the operation and is measured in Z after a final Hadamard. With ancilla phase $s$ before the final Hadamard, the mean $P(0) - P(1)$ is $\operatorname{Re}(\exp(i s) z)$, so $s = 0$ gives $\operatorname{Re} z$ and $s = -\pi/2$ (S†) gives $+\operatorname{Im} z$. Details in the note below the table. | `algorithms/qpe/method.py` `_quantum_program`, `algorithms/gcim/adapt_acquisition.py`, `algorithms/gcim/fixed_basis.py` `_sampled_construction`, `algorithms/gcim/pencil.py` |
| <a id="joint-state-branches"></a>Joint-state branches | The joint state of a pair is `(|0>|left> + |1>|right>)/sqrt(2)` with the ancilla on qubit 0, so the zero branch holds the left state and the one branch the right state. For `FixedGCIM` and [QFD](algorithms/qfd.md), left and right are the basis positions $i < j$. Details in the note below the table. | `algorithms/gcim/fixed_basis.py` `PairPreparation`, `algorithms/gcim/adapt_acquisition.py` `_matrix_entries`, `_append_vacuum_pair` |
| <a id="parity-readout"></a>Parity readout | Outcome 0 of a measured Pauli parity is the eigenvalue +1, so a mean is `(n0 - n1)/n`. | `evidence/binary.py`, `algorithms/expectation.py` |
| <a id="controlled-phases"></a>Controlled phases | Under control, a global phase becomes a relative phase, so no identity term is dropped. Details in the note below the table. | `blocks/selection.py`, `algorithms/qpe/method.py` `_split_pauli_terms`, `algorithms/lchs/time_independent_terms.py` `_combined_trotter_terms`, `subroutines/_dense_synthesis.py` |

**QHD schedule.** The three kinds have these weights:

| `kind` | Weight of $K$ | Weight of $V$ |
| --- | --- | --- |
| `"quadratic"` | $a = 1/(1 + \gamma t^2)$ | $b = 1 + \gamma t^2$ |
| `"cubic"` | $a = 2/(s + t^3)$ | $b = 2t^3$ |
| `"shifted_cubic"` | $a = (2/(s + t))^3$ | $b = 2t^3$ |

The record holds only its own parameter, which belongs to the model and stays fixed when `num_steps` changes, and its `kind` enters the content hash of the [Method](glossary.md#method). Step $k$ covers `[k dt, (k+1) dt]`. The `"midpoint"` coefficient rule takes $a$ and $b$ at the step midpoint, and `"integrated"` takes the step averages of their interval integrals.

**Eigenphase.** `result.eigenvalue` is the estimator's energy itself, and `phase` is computed from it. Converting `phase` back fixes $E$ only modulo $2 \pi / \tau$. For a unitary, `estimator_value` is a principal angle in radians.

**Estimator target.** QCELS (quantum complex exponential least squares), RFE (randomized Fourier estimation) and RWPE (random-walk phase estimation) are verified against the cluster of largest prepared weight.

SPE, statistical phase estimation, locates the lowest component on its coordinate. For a Hamiltonian that is the lowest energy. For a unitary it is the lowest principal eigenphase, which for $U = \exp(-i \tau H)$ is the highest energy when $\tau$ times the spectral radius keeps every prepared phase inside $(-\pi/2, \pi/2)$, the interval that the scan covers. Supplying $H$, or $U^\dagger = \exp(i \tau H)$, targets the lowest energy. SPE verification compares the lowest cluster of the dense spectrum and checks its prepared weight against `overlap_lower_bound`, unless `QPEVerification.minimum_overlap` is set.

**Hadamard test.** The methods apply this sign convention as follows:

- QPE measures $z_p = \langle\psi|U^p|\psi\rangle$. Its exact readout (`shots=None`, in which the simulator computes these values without shot sampling, subject to numerical rounding) with fixed power positions reads the same two quadratures as the ancilla X and Y expectations at each power position of one controlled trajectory, with no phase or final Hadamard.
- Under `matrix_measurement="termwise"`, an explicit comparison measurement, the sampled queries of ADAPT-GCiM are Hadamard tests of $z = \langle\phi_i|P|\phi_j\rangle$ for the Pauli words $P$ of the Eigenproblem operator $A$. The recorded pencil entries are therefore $H_{ij} = \langle\phi_i|A|\phi_j\rangle$ and $S_{ij} = \langle\phi_i|\phi_j\rangle$.
- By default, sampled `FixedGCIM`, ADAPT and QFD obtain the same entries from grouped joint-state counts, one system group at a time. Their ancilla's imaginary-part setting applies S† and then a Hadamard, which gives $+\operatorname{Im} z$ under the same sign convention.
- Exact `FixedGCIM`, ADAPT and QFD obtain them from each pair's saved state.

**Joint-state branches.** ADAPT takes the two generator chains of a pair in the order in which Python compares them as tuples of `(pool index, angle)` items, which can reverse the basis order, and then conjugates the pair's entries of $H$ and $S$ back to basis order. In the [vacuum constructions](glossary.md#vacuum-constructions), a control on ancilla value 0 is the control on value 1 between two X gates on the ancilla, and the phase gates of the vacuum correction act on the ancilla before its measurement basis change.

**Controlled phases.** QPE applies the identity coefficient $c_I$ of a Pauli Hamiltonian on the control through phase increments $P(-c_I (p_k - p_{k-1}) \tau)$ between adjacent fixed power positions, and as $P(-p \tau c_I)$ at an RWPE time. Each LCHS product-formula branch applies $\exp(-i t c_I(k))$, where $c_I(k)$ is the identity coefficient of $k L + H$. Dense powers and branches keep $c_I$ inside their matrices, and their controlled matrices are synthesized exactly because Qiskit's controlled `UnitaryGate` can err ([Dependency issues](dependency_issues.md)).

## Qubit, bit and mode order

"Little-endian" refers to index significance, $k = \sum_q b_q 2^q$. Strings are described by the position of qubit 0 rather than by an endianness adjective, because the index order and the written order of a label run in opposite directions.

| Object | Order | Code |
| --- | --- | --- |
| <a id="coordinate-index"></a>Coordinate index | Qubit 0 is the least significant bit and the rightmost tensor factor. | `operators/inputs.py` `ORDER` |
| <a id="pauli-labels-count-keys-printed-kets"></a>Pauli labels, count keys, printed kets | Qubit 0, or classical bit 0, is the rightmost character. | `operators/inputs.py`, `execution.py` `CountBin` |
| <a id="probability-keys"></a>Probability keys | The first requested qubit is the rightmost character. A backend adapter's dense float64 array or `(indices, values)` pair takes the first requested qubit as the least significant index bit. | `backends/connection.py`, `_prepared_execution.py` |
| <a id="samples-arrays"></a>`Samples` arrays | `Samples` arrays hold increasing int64 original-coordinate indices with their int64 counts. Bit 0 of an index is coordinate qubit 0. | `_quantum_readout.py` `reduce_sample_arrays` |
| <a id="compact-labels"></a>Compact labels | `x0z2` is X on qubit 0 and Z on qubit 2. | `subroutines/hamiltonian_evolution/pauli_labels.py` |
| <a id="occupation-strings"></a>Occupation strings | Qubit 0 is the leftmost character. `"10"` occupies qubit 0, has index 1 and prints as the ket `|01>`. A count key read as an occupation string must be reversed first. A `Samples` index is the coordinate index itself. | `problems/inputs.py` `ingest_occupation` |
| <a id="product-state-rows"></a>Product-state rows | Row $j$ belongs to qubit $j$. | `problems/inputs.py` `ingest_product` |
| <a id="fermionic-modes"></a>Fermionic modes | Mode $j$ is qubit $j$, and an occupied mode is $\lvert 1 \rangle$. The Jordan–Wigner image is $a_j = (\prod_{k \lt j} Z_k)(X_j + i Y_j)/2$, and the rightmost operator of an ordered ladder string acts first. | `operators/_fermion.py`, `subroutines/fermionic_pool.py` |
| <a id="spin-orbitals"></a>Spin orbitals | Spin orbital $(p, \sigma)$ is mode $2p + \sigma$, with $\sigma = 0$ for alpha. The chemistry builder, the named ADAPT pools and the sector checks use this interleaved order, and a Hamiltonian in blocked order does not match them. | `subroutines/fermionic_pool.py`, `algorithms/gcim/chemistry.py`, `operators/df.py`, `algorithms/gcim/sector.py` |
| <a id="ancilla-index-and-control-registers"></a>Ancilla, index and control registers | They occupy the low-order qubits, before the system register. Papers write the ancilla register first, as in $(\langle 0^a \rvert \otimes I) U (\lvert 0^a \rangle \otimes I)$ and $\sum_j \lvert j \rangle \langle j \rvert \otimes U_j$. In NumPy order the first is the block `U[::2**a, ::2**a]` of stride $2^a$ that `block_encoding_top_left` returns, and the second is `sum_j kron(U_j, |j><j|)`. | `subroutines/block_encoding/core.py`, `subroutines/lcu/core.py`, `blocks/selection.py` |
| <a id="padding"></a>Padding | A non-power-of-two input of dimension $d$ occupies coordinates 0 to $d-1$, and the dummy coordinates follow. The dummy diagonal is `alpha` in [QLS](algorithms/qls.md), zero in LCHS, the mean diagonal `trace(A)/d` in padded Lanczos, [GCiM](algorithms/gcim.md), ADAPT and QPE Hamiltonians, and one for a QPE unitary. Outputs and `Samples` exclude the dummy coordinates. | `algorithms/qls/host_planning.py`, `algorithms/lchs/time_independent_terms.py`, `algorithms/_eigen_inputs.py`, `algorithms/qpe/method.py`, `amplitudes.py`, `_quantum_readout.py` `reduce_sample_arrays` |
| <a id="qhd-registers"></a>QHD registers | `QHD.encoding` selects the register, `"one_hot"` by default or `"binary"`, which requires `boundary="periodic"` and $K$ a power of two. Details in the note below the table. | `algorithms/qhd/grid.py`, `algorithms/qhd/binary.py`, `algorithms/qhd/decoding.py`, `algorithms/qhd/theory.py`, `algorithms/qhd/split_step.py`, `algorithms/qhd/records.py` |

**QHD registers.** For $d$ variables with $K$ grid points each, the two encodings differ as follows:

- One-hot encoding uses $d K$ qubits. Grid point $i$ of variable $j$ is qubit $j K + i$. The full one-hot Hilbert space also contains invalid states.
- Binary encoding uses $d \log_2 K$ qubits and requires $K = 2^b$ with $b \ge 1$ on a periodic grid. Bit $l$ of the grid index of variable $j$ is qubit $j b + l$, so the statevector index is $\sum_j n_j K^j$. Binary encoding uses every basis state for a grid point.

Both encodings have $K^d$ valid grid states. Changing boundary conditions or grid size changes the finite problem. A local quantum simulation on Aer checks the memory of the encoded state against `simulator_memory_mb` before the circuit is counted against a limit or built.

Classical restricted arrays order grid-index tuples lexicographically, with variable 0 most significant. A full-register statevector, where variable 0 holds the low-order qubits, and a restricted array therefore give variable 0 opposite significance. The binary conversion reverses the variable axes and keeps the bits within each variable.

## Units and frames

| Convention | Statement | Code |
| --- | --- | --- |
| <a id="units-are-labels"></a>Units are labels | `Problem.unit` labels the primary result and `LinearDynamics.time_unit` labels time. No conversion is performed. Details in the note below the table. | `problems/records.py` `OutputRecord.frame`, `core/records.py` `Unit` |
| <a id="time-units"></a>Time | `A * time` and $\tau E$ are dimensionless, so QPE's `tau` carries the inverse energy unit. | `problems/records.py`, `algorithms/qpe/method.py` |
| <a id="chemistry-units"></a>Chemistry | `build_gcim_chemistry_problem(...).eigenproblem()` is in `"Hartree"` and includes the constant energy offset. | `algorithms/gcim/chemistry.py` |
| <a id="lanczos-frame"></a>Lanczos | `H = center I + alpha K` with the spectrum of $K$ in $[-1, 1]$, where center is the identity coefficient of a Pauli input or the Gershgorin center of a matrix. Details in the note below the table. | `algorithms/lanczos/method.py`, `algorithms/_eigen_inputs.py` `gershgorin_frame`, `algorithms/lanczos/numerical.py`, `algorithms/lanczos/records.py` |
| <a id="gcim-and-adapt-identity-offset"></a>GCiM and ADAPT identity offset | The projected solve uses `H0 = H - c S`, where $H$ is the projected matrix and $c$ the identity component of the Eigenproblem operator $A$ (its Pauli identity coefficient, or `trace(A)/d` for a dense or sparse matrix), and adds $c$ to the Ritz values. Details in the note below the table. | `algorithms/gcim/fixed_basis.py`, `algorithms/gcim/adapt_acquisition.py`, `_projected_eigensolver.py` |
| <a id="qhd-units"></a>QHD | The Hamiltonian uses the kinetic operator $-\Delta/2$ on the box coordinates ($\hbar = 1$, unit mass) and the objective's numerical values. A unit label does not rescale the dynamics, and rescaling the objective or the box changes the dynamics at fixed `total_time`. | `algorithms/qhd/onehot_schedule.py`, `algorithms/qhd/compiler.py` |
| <a id="qhd-constraints"></a>QHD constraints | `ConstrainedOptimization` records each constraint as a residual, $h_i(x) = 0$ for an equality and $g_j(x) \le 0$ for an inequality, so `Eq(p, q)` and `Le(p, q)` become `p - q` and `Ge(p, q)` becomes `q - p`. Details in the note below the table. | `problems/records.py` `ConstrainedOptimization`, `algorithms/qhd/constrained.py` |
| <a id="qhd-augmented-lagrangian-scales"></a>QHD augmented-Lagrangian scales | Every tolerance, the penalty measure and the complementarity test act on the normalized $f/s_f$, $h_i/s_{h_i}$ and $g_j/s_{g_j}$, with the scales `objective_scale`, `equality_scales` and `inequality_scales`, whose default 1 assumes a dimensionless problem. Details in the note below the table. | `algorithms/qhd/constrained_records.py` `AugmentedLagrangian`, `algorithms/qhd/constrained.py` |
| <a id="qhd-refinement-coordinates"></a>QHD refinement coordinates | With `BoxRefinement.scaling="physical"` a level solves the original objective on the level box in original coordinates. With `"search_model"`, the default, a level solves on the unit box $u \in [0, 1]^d$. Details in the note below the table. | `algorithms/qhd/refinement.py`, `algorithms/qhd/refinement_records.py` `RefinementLevel` |
| <a id="error-frames"></a>Error frames | `OutputRecord.frame` fixes the quantity, metric, unit, scope and conditioning in which [error evidence](glossary.md#error-evidence) about an output is stated. `ErrorFrame` adds the domain, and two frames are compatible only when all six fields agree. | `problems/records.py`, `evidence/error_model.py` `ErrorFrame` |

**Units are labels.** Error frames match units only when symbol and dimension agree exactly, so `"Ha"` and `"Hartree"` differ, and a plain string (dimension `custom`) differs from a `Unit` with dimension `energy`. An output record's `unit` labels only a quantity that neither the [Problem](glossary.md#problem) nor the output kind labels. A `unit` with another symbol than the Problem-defined or fixed one, such as `Eigenvalue(unit="eV")` for a Problem in `"Hartree"` or any unit other than `"turn"` on `Eigenphase`, raises `ValueError` at planning.

**Lanczos.** Moments, the Gram matrix, its cutoff, `gram_sampling_bound`, `empirical_gram_noise_frobenius_rms` and `projected_backward_error` are dimensionless quantities of $K$. An identity offset of a Pauli input leaves them unchanged. For a matrix input the Gershgorin frame widens its enclosure by a roundoff allowance proportional to `|center|`, so an offset $c$ changes $\alpha$, and these quantities, by a relative amount of order `eps |c| / alpha`. `hamiltonian`, `eigenvalue` and `eigenvalues` are in the physical unit.

**GCiM and ADAPT identity offset.** Quantum queries never measure the identity term, and classical queries remove $c$ from the Pauli table or the stored diagonal before they project. `projected_backward_error` is computed on the physical pencil $(H, S)$ with `H = H0 + c S`, so an identity offset changes it, unlike the Lanczos value.

**QHD constraints.** The augmented-Lagrangian outer iteration evaluates the original residuals at the projected point $x$ and uses the normalized tentative multipliers `lambda+ = lambda_bar + rho H(x)` and `mu+ = max(0, mu_bar + rho G(x))`. With $F=f/s_f$, $H=h/s_h$ and $G=g/s_g$, where the original functions are differentiable, the vector `grad F + J_H^T lambda+ + J_G^T mu+` is the gradient of the Powell–Hestenes–Rockafellar (PHR) effective objective $L_k$ at $x$. This holds also when the inner problem uses slack coordinates. Its stationarity diagnostic works in the unit coordinates $u$ of the box $[a, b]$, with $x = a + D u$ and $D = \operatorname{diag}(b - a)$.

**QHD augmented-Lagrangian scales.** The multipliers and `MultiplierBounds` belong to this scaled problem, and `ConstrainedQHDResult.multipliers` converts them to original units with `lambda_i = (s_f/s_{h_i}) lambda~_i` and `mu_j = (s_f/s_{g_j}) mu~_j`. The record keeps the original-unit residuals next to the normalized ones.

**QHD refinement coordinates.** With `"search_model"`, the variables are named `u_<name>`, and $x = a + D u$ for the lower corner $a$ and side lengths $D = \operatorname{diag}(L_j)$ of the level box. The objective is $\kappa (F(a + D u) - c)/E$, where $\kappa$ is `BoxRefinement.gain`, the explicit `potential_gain` or 8 without one, and $E$ (`energy_scale`) and $c$ (`energy_shift`) are in the units of $F$. Its kinetic $-1/2 \sum_j d^2/du_j^2$ is the same at every level and is not the original kinetic. Every reported point and box face comes from the level grid's coordinates. A search-model level records its unit coordinate as `unit_point` and reports `point`, the image $a + D u$ rounded once to binary64.

## Normalization

| Convention | Statement | Code |
| --- | --- | --- |
| <a id="states"></a>States | A vector input keeps its physical norm and phase. For a nonzero vector, the input check forms the direction $v/\lVert v \rVert$ once. A zero vector is accepted with zero norm and no direction. `PhysicalScale` represents a norm as a binary mantissa and exponent. | `problems/inputs.py` |
| <a id="outputs"></a>Outputs | `Solution` and a physical `StateVector` carry the physical scale and phase. A unit `StateVector` has norm one. `modulo_global_phase` leaves the returned amplitudes unchanged. It changes the comparison metric to `phase_aligned_l2` and the declared phase of the output array. The QLS shortcut solvers accept a `StateVector` only in this form. `NormSquared` is $u^\dagger u$, `QuadraticForm` is $u^\dagger O u$ and `NormalizedExpectation` is $u^\dagger O u/u^\dagger u$. | `problems/records.py` |
| <a id="block-encodings"></a>Block encodings | The all-zero ancilla block is $A/\alpha$, and `error_bound` bounds `||A - alpha * block||_2` in the units of $A$. For a linear combination of unitaries (LCU), $\alpha = \sum_j \lvert c_j \rvert$, PREP prepares $\sum_j \sqrt{\lvert c_j \rvert/\alpha} \lvert j \rangle$ and SELECT applies the coefficient phases. A combination of block encodings with subnormalizations $\alpha_j$ has $\alpha = \sum_j \lvert c_j \rvert \alpha_j$. | `subroutines/block_encoding/core.py`, `subroutines/lcu/core.py`, `subroutines/qsp/evolution.py`, [Block encodings and QSP](#block-encoding-and-qsp-conventions) |
| <a id="qls-recovery"></a>QLS recovery | For the default `qsvt_inverse` solver and a Hermitian $A$, `x = ||b|| (polynomial_kappa s / alpha) (P/s)(A/alpha) b_hat` with `b_hat = b/||b||`. $P$ is the polynomial recorded in `polynomial.coefficients` and $s$ its `rescale`. Details in the note below the table. | `algorithms/qls/method.py`, `algorithms/qls/numerical.py` `inverse_polynomial_action` |
| <a id="lchs-recovery"></a>LCHS recovery | Without a source the physical solution, the solution in the problem's own scale and units, is $\alpha$ times the QSP amplitude factor times `||u0||` times the success-projected amplitudes. With a constant source the branch coefficients already contain the input norms. Details in the note below the table. | `algorithms/lchs/quantum.py` `plan_quantum`, `algorithms/lchs/source_selection.py`, `algorithms/lchs/primary_records.py` |
| <a id="recovery-scale-of-an-observation"></a>Recovery scale of an observation | `ObservationChunk.physical_scale` is the norm of the output vector in LCHS and in QLS with the `qsvt_inverse` solver, which analysis multiplies into the unit solution direction, and the norm of the supplied input state in Expectation, Lanczos and QPE. Details in the note below the table. | `execution.py` `ObservationChunk`, `blocks/kernels.py` `KernelOutput` |
| <a id="masses-and-samples"></a>Masses and samples | A mass or success probability is an unconditional probability over all returned outcomes. `Samples` bins are conditional on the method's success event and exclude dummy coordinates. QHD `expected_objective` is conditional on an outcome that encodes a grid point, which every binary outcome does. | `amplitudes.py`, `_quantum_readout.py`, `algorithms/qhd/records.py` |
| <a id="reused-symbols"></a>Reused symbols | $\alpha$ is a block-encoding subnormalization or LCU one-norm, except in Lanczos, where it is the half-width of the spectral enclosure, and in binary inference, where $\alpha = \delta/F$ is the failure probability of one of $F$ settings. $s$ is the QLS rescale, the squared state norm in Expectation, the PSD shift and the Duhamel source time in LCHS, and the ancilla phase in QPE. Details in the note below the table. | `algorithms/qls/host_planning.py`, `algorithms/expectation.py`, `evidence/binary.py`, `algorithms/lchs/solution_error_budget.py`, `algorithms/lanczos/records.py`, `algorithms/qpe/method.py` |

**QLS recovery.** For a general matrix $A = U \Sigma V^\dagger$, the polynomial acts on the singular values through the Hermitian dilation:

```text
x = ||b|| (polynomial_kappa s / alpha) V (P/s)(Sigma/alpha) U† b_hat
```

The circuit implements $P/s$. The shortcut solvers return a unit direction without a physical norm.

**LCHS recovery.** A PSD shift multiplies each coefficient by `exp(shift * t)` for its elapsed time $t$, and when that factor exceeds binary64 a power of two moves from the coefficients into the recovery. `coefficient_l1_norm` is therefore dimensionless for the kernel table of a classical or source-free [Plan](glossary.md#plan), and in the solution's unit for the branch layout of a quantum constant-source Plan.

**Recovery scale of an observation.** For QHD, `FixedGCIM` and ADAPT, an observation computed by a classical routine (a host kernel in the code) records `None` with a reason, because their scalars need no recovery. A QLS shortcut observation records `None` because the shortcut recovers no physical norm. Observations of quantum circuits other than amplitude output carry `None`.

**Reused symbols.** The following definitions complete the list of reused symbols:

- `kappa_be = max(1, alpha/sigma_min)` when `kappa="auto"` and the singular endpoints are known, and the supplied `kappa` otherwise.
- `polynomial_kappa = max(kappa_be, 1.01)`, except that the analytic periodic encoding with `kappa="auto"` uses `alpha / min(sigma_min, encoded gap)` rounded outward.
- `condition_number = sigma_max/sigma_min`.

## Block encodings and QSP {#block-encoding-and-qsp-conventions}

A unitary $U$ on $a + n$ qubits is an $(\alpha, a, \epsilon)$ block encoding of $A$ when the all-zero ancilla block approximates $A / \alpha$, equivalently

```math
\lVert A - \alpha (\langle 0^a| \otimes I) U (|0^a\rangle \otimes I) \rVert \le \epsilon
```

Every `BlockEncoding` records `alpha`, ancilla and system widths, its operator-error bound, and the resolved implementation as canonical fields. Polynomial transformations act on $A / \alpha$, so simulating $\exp(-i A t)$ uses effective time $\alpha t$. Products multiply subnormalizations, while an LCU combination has subnormalization $\sum_j |c_j| \alpha_j$.

Tensor formulas in these docs and in docstrings write the ancilla, label or control register first, as the papers do, for example $(\langle 0^a| \otimes I) U (|0^a\rangle \otimes I)$ above and $\mathrm{SELECT} = \sum_j |j\rangle\langle j| \otimes \operatorname{sign}(c_j) P_j$. The circuits place that register on the low-order qubits, starting at qubit 0. A dense matrix of such a circuit in Qiskit's Kronecker order, whose qubit 0 is the least significant index, therefore reads $(I \otimes \langle 0^a|) U (I \otimes |0^a\rangle)$ and $\sum_j \operatorname{sign}(c_j) P_j \otimes |j\rangle\langle j|$. The written order is notation, and the recorded register order decides the qubit positions. Saved relation strings keep the paper order.

The project uses the Wx QSP convention

```math
W(x) = \begin{pmatrix} x & i \sqrt{1-x^2} \\ i \sqrt{1-x^2} & x \end{pmatrix}
```

with phases applied as $\exp(i \phi Z)$. Since Qiskit uses $\mathrm{RZ}(\theta) = \exp(-i \theta Z / 2)$, a direct $\exp(i \phi Z)$ is $\mathrm{RZ}(-2 \phi)$.

The projector-phase circuit of `build_qsvt_circuit` applies reflection-convention phases $\phi'$ instead. `wx_phases_to_reflection` computes them from the Wx phases as $\phi'_0 = \phi_0 - \pi/4$, $\phi'_d = \phi_d - \pi/4$ and $\phi'_j = \phi_j - \pi/2$ for $0 < j < d$ ([Martyn et al. (2021)](https://arxiv.org/abs/2105.02859v5), Eq. (14) and App. A.2, Eq. (A5)).

Each phase step flips the signal qubit onto the projector subspace $\Pi$, applies $\mathrm{RZ}(+2 \phi'_j) = \exp(-i \phi'_j Z)$ and flips back, which realizes $\exp(i \phi'_j (2 \Pi - 1))$. The circuit's global phase $d \pi / 2$ multiplies the reflection-form product by $i^d$, which makes the encoded block the Wx polynomial. This global phase stays correct under control. The all-zero Wx phase vector of length $d + 1$ realizes the Chebyshev polynomial $T_d(x)$ for $x$ in $[-1, 1]$.

Composition combines only errors with compatible mathematical metrics, domains and assumptions. A sum of multiplicities times unitary operator-norm bounds needs the applicable telescoping relation and is not a general total-error rule. State-preparation agreement on the all-zero input does not establish full-unitary equivalence under control, adjoint or workspace reuse. Solver residual criteria, physical operator error and model/cost uncertainty remain distinct.

Code: `subroutines/block_encoding/core.py`, `subroutines/lcu/core.py`, `subroutines/qsp/phases.py` `wx_phases_to_reflection`, `subroutines/qsp/evolution.py`.

## Error quantities

| Convention | Statement | Code |
| --- | --- | --- |
| <a id="absolute-or-relative"></a>Absolute or relative | An output's error metric is absolute (`OutputRecord.metric` defaults to `absolute_error`). A relative criterion or a `relative_l2` metric divides the error by the magnitude or norm of the reference. Without explicit tolerances, the QLS inverse-error and mass checks report a discrepancy divided by its allowance (`relative_error_over_method_allowance`, `heuristic_mass_window_discrepancy_ratio`), while `shortcut_direction` reports its raw discrepancy. | `problems/records.py` `OutputRecord.metric`, `Accuracy`, `evidence/error_model.py` `accuracy_threshold`, family `verification.py` modules |
| <a id="norms-and-metrics"></a>Norms and metrics | Vector discrepancies use the Euclidean norm in the original coordinates, `phase_aligned_l2` for a `modulo_global_phase` `StateVector`. Operator bounds for block encodings, product formulas, QSP evolution and the LCHS kernel and quadrature use the spectral norm. The Lanczos Gram noise uses the Frobenius norm. `Eigenphase` discrepancies use the circular distance in turns, `Samples` the total variation distance and `OptimizationCandidate` the objective gap. | `problems/records.py` output metrics, `subroutines/block_encoding/core.py`, `subroutines/trotterization/error_budget.py`, `algorithms/lanczos/numerical.py` |
| <a id="bounds-and-intervals"></a>Bounds and intervals | A component bound is a one-sided upper bound on a nonnegative error. Hoeffding intervals ([Hoeffding (1963)](https://doi.org/10.1080/01621459.1963.10500830)) are two-sided, and a family failure probability is divided among the predeclared settings or moments by a union bound. The RWPE 95 percent interval comes from its Gaussian model and carries no frequentist coverage guarantee. | `evidence/error_model.py` `ErrorTerm`, `ErrorModel.assess`, `evidence/binary.py`, `algorithms/lanczos/numerical.py`, `algorithms/qpe/numerical.py` |
| <a id="sampling-with-exact-readout"></a>Sampling with exact readout | With exact readout, as with `shots=None`, the `sampling` error source is zero only for a Method whose estimate averages or emulates no random draw, and [Sampling error by method](verification.md#sampling-error-by-method) gives the rule for each method. | `evidence/error_model.py` `exact_readout_sampling`, `ErrorModel.assess`, `algorithms/qpe/method.py` |
| <a id="lchs-frames"></a>LCHS frames | `approx_tol` sets operator-norm allowances for a unit input to the shifted propagator, and the reconstruction fields `kernel_approximation_bound` and `quadrature_bound` are the bounds chosen at planning in that frame. The entries `kernel_approximation` and `k_quadrature` of `Plan.facts`, which a classical [Result](glossary.md#result) also carries in `Result.facts`, are physical L2 bounds. Each sums, over the physical applications, the input norm times the Duhamel weight times `exp(shift * t)` times the operator bound. | `algorithms/lchs/primary_records.py`, `algorithms/lchs/solution_error_budget.py` |
| <a id="combination"></a>Combination | `Result.assess` adds component bounds by the triangle inequality and their failure probabilities by a union bound. It combines only error evidence stated in a frame compatible with the output's frame. | `evidence/error_model.py` |
| <a id="verification-verdicts"></a>Verification verdicts | `result.verify(checks=options)` returns `(receipt, facts)` for every options type. Except for `LCHSRefinement`, the entries of `facts` correspond to the options' `verification_checks`, and `Certificate.with_verification` with the same options compares each entry with its check's threshold. `Certificate.with_verification` gives PASS or FAIL, or INCONCLUSIVE when the check has no threshold, the value is unavailable or an assumption is unchecked, as for an `LCHSVerification` without `threshold`. | `core/analysis.py` `Result.verify`, `evidence/verification.py` `witness_check_facts`, `evidence/error_model.py` `Certificate.with_verification` |

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Hoeffding, W. (1963). Probability Inequalities for Sums of Bounded Random Variables. Journal of the American Statistical Association, 58(301), 13–30. [doi:10.1080/01621459.1963.10500830](https://doi.org/10.1080/01621459.1963.10500830)
- Martyn, J. M., Rossi, Z. M., Tan, A. K., & Chuang, I. L. (2021). Grand unification of quantum algorithms. PRX Quantum, 2, 040203. [arXiv:2105.02859v5](https://arxiv.org/abs/2105.02859v5)
