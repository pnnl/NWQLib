# QLS circuit costs and planning limits

For a [quantum linear system solver (QLS)](qls.md) applied to $Ax=b$, the encoding of $A$ and preparation of $b$ determine which operations the circuit needs. Use the [compact example](#plan-and-estimate-beyond-simulation) to estimate a large system without forming the full matrix or solution. The [output choice](qls_guide.md#methods-and-outputs) determines the readout cost.

## Circuit construction and resource counts {#actual-construction-and-resource-meaning}

One circuit description, a [`Program`](../glossary.md#program) (NWQLib's description of a circuit as named steps), holds these parts:

- the state preparation
- the forward and adjoint queries of the original $A$
- the controls with their control values
- the global phase
- every QSP phase as an RZ rotation
- the bit conditions that define the projectors
- the circuits of the augmented system of the shortcuts and of its projectors ([Dalzell (2024)](https://arxiv.org/abs/2406.12086v2))
- the measurement.

Each query has exactly the meaning of its base block encoding.

The QSVT sequence of degree $d$ is one block whose resource description lists its parts and how often each occurs, so resource estimates need no phase values. Starting with a projector-controlled phase $J$, the sequence appends a forward query and $J$ at each odd query index and an adjoint query and $J$ at each even one. It therefore holds $\lceil d/2\rceil$ forward queries, $\lfloor d/2\rfloor$ adjoint queries and $d+1$ phases.

Each $J$ consists of two flips of the signal qubit conditioned on the projector bits, two pair-controlled conjugations and one RZ rotation. The pair qubit of the real-part construction adds one H gate at each end and a Z gate when $d$ is odd, and the sequence carries the global phase $d\pi/2$ of the reflection convention. Equal counts of $J$ do not mean equal angles. The circuit receives the $d+1$ angles, in order, from the phases of its Run ([Phase synthesis in a Run](qls_guide.md#phase-synthesis-in-a-run)).

With this structure, the solvers call the original $A$ and the preparation of $b$ as follows:

- A Hermitian inverse calls the original $A$ $d$ times and prepares $b$ once.
- The dilation of a non-Hermitian inverse calls the original $A$ $2d$ times.
- Within the sequence, `shortcut_native_svp` calls the original $A$ $d$ times and the preparation of $b$ $2d$ times.
- Within the sequence, `shortcut_dilation` calls the original $A$ $2d$ times and the preparation of $b$ $4d$ times.

For a square matrix $M$, write its Hermitian dilation as

```math
H(M)=\begin{pmatrix}0&M\\M^\dagger&0\end{pmatrix},
```

so $H(A)$ is the matrix $H$ defined under [Inputs, scale and padding](qls_guide.md#inputs-scale-and-padding), and $G_t$ is defined under [Methods and outputs](qls_guide.md#methods-and-outputs). The circuit descriptions of $H(A)$ and $H(G_t)$ contain the controlled operations they are built from. Inspection, resource estimation and circuit building all use that same description, including its parameters and qubit registers. None of them therefore treats QLS as one opaque block or plans it again.

CX counts are exact, estimated or unknown, depending on the gate:

- One-qubit gates and singly controlled X gates are counted exactly.
- The known CX formulas per query are estimates, including the formula that a caller declares for the family of its own encoding.
- A multi-controlled X with `2 <= k <= 64` controls, such as a projector flip or the X gate that flags one basis state in `Q_b'` or `A_t`, is counted at the CX count of Qiskit 2.6.0's synthesis of that gate (`MCX_CX_BY_CONTROLS`, registered under [circuit-free synthesis laws](../ENGINEERING_CONSTANTS.md#circuit-free-synthesis-laws)). The count is an estimate because another Qiskit version can synthesize the gate differently.
- A multi-controlled X with more than 64 controls, other controlled gates, controlled queries, workspace that the compiler adds and hardware routing have no CX formula, and their CX counts remain unknown.

The shortcut circuits and the dilation of a non-Hermitian inverse contain such controlled operations, so their logical CX total is unknown. Only the Hermitian inverse can report a concrete total. Resource estimation gives the number of applications of each block. Inspecting a prepared circuit counts the gates of that circuit separately.

Pass `ResourceContext(basis="cx")` to `estimate` to obtain these CX counts. [Resource estimation](../resources.md) shows the call. This call does not prepare or transpile a circuit.

## Plan and estimate beyond simulation

A periodic stencil for $A$ and a product state for $b$ are represented in a compact form that grows at most linearly with the number of qubits, so `plan` and `estimate` work at sizes that no simulator holds. The example below only plans and estimates resources. Nothing is solved or simulated at these sizes, and no dense matrix or full state vector is formed.

```python
import numpy as np
from nwqlib import LinearSystem, estimate, plan
from nwqlib.algorithms import QLS
from nwqlib.operators import PeriodicStencil, operator_input
from nwqlib.problems import ingest_product
from nwqlib.resources import ResourceContext

q = 40  # 2**40 unknowns on a ring
# A = 0.1 I + 0.1 (2I - S - S†)
A = operator_input(PeriodicStencil(q, mass=0.1, diffusion=0.1))
# Row j holds the two amplitudes of qubit j.
b = ingest_product([[np.cos(0.3 + 0.1 * j), np.sin(0.3 + 0.1 * j)]
                    for j in range(q)])
selected = plan(LinearSystem(A=A, b=b), method=QLS(epsilon_inv=0.01), seed=7)
workload = estimate(selected, context=ResourceContext(basis="cx"))
print(selected.reconstruction.kappa_be, selected.reconstruction.degree)
width = workload.quantity("logical_width", location="logical_device")
print(width.fact.value.numerator, workload.quantity("cx").fact.value.value)
```

```text
5.0 27
44 92381.0
```

| Unknowns | Encoded inverse-gap parameter `kappa_be` | Polynomial degree | Qubits | CX gates, estimate |
| --- | --- | --- | --- | --- |
| $2^{10}$ | 5 | 27 | 14 | 7,331 |
| $2^{20}$ | 5 | 27 | 24 | 24,881 |
| $2^{40}$ | 5 | 27 | 44 | 92,381 |

The rows set `q` to 10, 20 and 40 in the example above. With mass $m=0.1$ and diffusion coefficient $\nu=0.1$, the spectrum of $A$ lies in $[m,m+4\nu]=[0.1,0.5]$ at every size, and the chosen normalization is `alpha = 0.5`. The encoded inverse-gap parameter `kappa_be` and the polynomial degree therefore stay fixed while the width grows with `q`.

The CX counts use Qiskit 2.6.0's multi-controlled X counts, so another Qiskit version can give other counts. The $b$ chosen here is not an eigenvector of the periodic stencil, so $x$ is not proportional to $b$. The CX counts assume this product-state $b$. A general $b$ with $2^{40}$ amplitudes costs far more to prepare and cannot be stored as an array.

Each plan with its estimate took under 0.25 s after the imports, with Python 3.12.14, NumPy 2.5.2 and Qiskit 2.6.0 on an Apple M3 Max (macOS arm64).

## Planning limits and numerical scope {#planning-limits}

### Polynomial and dense-dilation work {#polynomial-and-dense-dilation-work}

The inverse and kernel-reflection polynomials of degree $d$ take $O(d\log d)$ operations and $O(d)$ memory, and their arrays are checked against `max_bytes` before they are formed. The phase synthesis checks the arrays of each transform length the same way.

In the Hermitian dilation of a non-Hermitian inverse and in both shortcuts, the query of a dense-dilation encoding is controlled. Its base dilation unitary acts on $\log_2(p)+1$ qubits for padded dimension $p$. The forward and adjoint versions each require one exact synthesis per Run. `dense_control_route` chooses between two syntheses:

- synthesizing the controlled matrix on $\log_2(p)+1+c$ qubits for $c$ controls
- synthesizing the base unitary on $\log_2(p)+1$ qubits before Qiskit controls each synthesized gate.

Planning counts both syntheses against `max_work` and `max_bytes`, with one control, or with two controls in `shortcut_dilation`. With gate-wise control, it also counts Qiskit's control of the synthesized gates ([exact synthesis check](../development/dense_synthesis.md#admission-of-the-exact-synthesis)). This check runs before the SVD of the original $A$ when the dense dilation is requested or required by the input. It runs after the encoding is chosen when automatic choice or a supplied encoding yields a dense dilation.

#### Messages for ill-conditioned matrices

These errors state `polynomial_kappa`, on which the polynomial degree depends, and `sigma_min` and `sigma_max` when planning computed them:

- a planning refusal at a memory or work limit, once the polynomial domain is known
- a failed phase synthesis.

They add a remark when $\sigma_{\min}/\sigma_{\max}\le D\,\epsilon_{\rm mach}$, with $D$ the dimension of $A$ and $\epsilon_{\rm mach}$ the binary64 machine epsilon. If the computed singular values are the exact singular values of $A+\Delta A$ with $\lVert\Delta A\rVert_2\le\eta\lVert A\rVert_2$, singular-value perturbation gives

```math
\lvert\hat\sigma_{\min}-\sigma_{\min}\rvert/\sigma_{\min}\le\eta\,\sigma_{\max}/\sigma_{\min}
```

for $\sigma_{\min}>0$. Here $D\,\epsilon_{\rm mach}$ is a diagnostic scale for $\eta$ that certifies no LAPACK implementation. At this ratio the analysis therefore gives no relative-accuracy guarantee for `sigma_min`, and that is all the ratio establishes. $A$ may be singular, but a tiny representable diagonal entry can also be returned accurately, as for $\mathrm{diag}(1,10^{-20})$, so no singularity cutoff follows. An ill-conditioned $A$ is refused only by these limits, and the remark changes no decision.

#### Controlled dense dilations

`dense_control_route` selects how a controlled query controls a planned dense dilation ([dense control route](../development/dense_synthesis.md#dense-control-route)):

| Value | Construction |
| --- | --- |
| `"whole_matrix"` | Synthesize the controlled dilation |
| `"gatewise"` | Let Qiskit control each synthesized gate |
| `"auto"` (default) | Synthesize the forward and the adjoint controlled dilation for the one control of the Hermitian dilation and of `shortcut_native_svp`, and control gate-wise for the two controls of `shortcut_dilation` |

A supplied encoding circuit (`encoding.native`) in a controlled query is controlled gate-wise for every value of `dense_control_route`, and the dense unitaries it contains are counted. The same holds for a supplied circuit that prepares $b$. `shortcut_native_svp` uses that circuit in two controlled versions (forward and adjoint), and `shortcut_dilation` in four (forward and adjoint for each value of the dilation qubit).

The Hermitian inverse applies its query without controls, so its construction synthesizes nothing. A backend that compiles the circuit to a gate basis makes the synthesis, whose work the Run records.

A saved run contains the SVD arrays of the original $A$ once and, after its first circuit preparation, the QSP phases once. It also contains the query gates already built in QPY, Qiskit's binary circuit format. The [engineering constants registry](../ENGINEERING_CONSTANTS.md#qls-construction-and-readout-limits) records these defaults with the condition under which each should be revisited.

### Circuit memory estimate {#circuit-memory-estimate}

`max_bytes` defaults to the physical memory of the computer. Planning checks the arrays it forms. `prepare` compares `max_bytes` with an estimate of the memory of the circuit before it builds the circuit, so a plan and its resource estimate stay available when the circuit would not fit.

The estimate counts 1500 bytes for each top-level circuit instruction, by operation class, plus the tables the circuit holds, and it counts a dense unitary at every occurrence. Before building a QSVT sequence of degree $d$ for the first time, the estimate allows 72,000 bytes for each of its $d+1$ potentially distinct rotation definitions.

A later preparation discounts definitions when the Run can identify the same composite among the gates it still holds. After reopening, a Run uses the saved content hashes of its gates for this test. Missing hashes make the estimate count that memory again. The saved phase record can still supply the same angles without another phase synthesis.

The shortcut's planning step also counts LAPACK's internal workspace:

- $128a^2+192a+32n$ bytes for the augmented decomposition of size $a$ on a system of size $n$
- $16a^2+64h^2+224h+32n$ bytes on the dilation of size $h$.

#### Calibration and refusals

This estimate is coarse and is not a bound on process memory. Its coefficient comes from calibration on the local Aer simulator with `PeriodicStencil(8, mass=m, diffusion=.25)` on an Apple M3 Max. The measured peak over the estimate was 0.72 at `m=.001`, for an estimate of 1.4 GB, and 0.71 at `m=.0003`, for an estimate of 4.7 GB.

The size of a phase index comes from `LinearSystem(A=[[1, 0], [0, 1/k]], b=[1, 1])` with the dense dilation, whose Aer stage grew by 68,308 bytes per added phase index between $k=100$ and $k=1000$. The table gives the measured peak growth for the entire first preparation divided by the estimate on that system with Qiskit 2.6.2 and Aer 0.18.2. A ratio above one means the estimate was too low. Exact readout returns the solution vector without shot sampling, subject to numerical rounding.

| System parameter | Readout | Measured peak growth / estimate |
| --- | --- | --- |
| $k=100$ | Exact, solution vector | 1.27 |
| $k=1000$ | Exact, solution vector | 1.01 |
| $k=1000$ | Sampled | 0.66 |

Other backends use the same count without a calibration of their own. These calibration points do not test the estimate on other computers or constructions.

A refusal states the bytes needed and the limit, and names any calls the estimate could not count. Calls without an estimate include controlled band and Pauli encodings, supplied encodings, controlled right-hand-side preparations and X gates with more than three controls. The comparison with `max_bytes` continues for the other calls, so such a call adds nothing to the estimate.

A Run keeps the limit of its Method, so a larger limit needs a new plan with a larger `max_bytes`. The larger limit lifts the refusal and makes no more memory available.

### Spectral data and classical evaluation {#spectral-data-and-classical-evaluation}

Classical execution of dense QLS computes one spectral factorization of the original $A$ when it needs both the singular endpoints and the factors for the polynomial or the norm model, and uses it for both. A general inverse uses the original SVD to apply the odd polynomial in the correct singular vectors. Hermitian input uses signed eigenvalues. Positive dummy padding needs no additional decomposition. The projected augmented matrix $G_t$ of a shortcut needs its own decomposition, whose work is counted separately. Numerical singular endpoints remain estimates, not proven spectral bounds.

For classical execution, planning computes only the spectral data it needs, and supplying both `alpha` and `kappa` avoids that computation. The inverse and the linear norm model take their endpoints from the original factorization they later reuse. When supplied assumptions make spectral selection unnecessary, the classical evaluation computes that factorization once and counts it against its own work. It then compares `alpha` and `kappa` with the endpoints in the relative window of `1e-12`. A value they contradict raises the `ApplicabilityError` of quantum planning before the evaluation uses the factors. This comparison checks consistency with the computed endpoints and is not a certified enclosure of the spectrum.

A shortcut with a numeric `t`, `grid` or `noisy_binary_search` needs endpoints only. With `alpha` and `kappa` also supplied it holds no factorization, so only a requested `spectral_domain` comparison checks them, and the result depends on these assumptions. The `grid` and `noisy_binary_search` models make one reference solve, and a zero pivot in that solve raises the same `ApplicabilityError`.

Spectral selection first rescales $A$ by a power of two. Hermitian input takes all eigenvalues with `eigvalsh` and uses their magnitudes, so the smallest magnitude of a spectrum that spans zero is included. General matrices use the singular-values-only SVD. No QLS construction squares $A$ to infer its gap.

The `Plan` records the factorization it used in `spectral_method` and `spectral_calls`, and `QLSWork` counts the decompositions of one classical evaluation. When supplied assumptions replace the singular endpoints, the Result summary states that these assumptions were not checked independently during planning. The dense quantum encoding may already have computed the endpoints needed to reject a false assumption, whereas classical or compact planning computes no additional spectrum for such a check.

#### Rounding in the classical evaluation

The classical factor-reuse and rank-one formulas compute the same polynomial model in exact arithmetic. Floating-point results can differ because factorizations, basis changes and reductions use different arithmetic. A numerical comparison depends on the encoded matrix scale, polynomial coefficients and the squared norm of the success branch. Discrete choices can change at numerical thresholds, and normalization of a small success branch can amplify an otherwise small vector discrepancy.

The classical evaluation of an observable combines the observable's binary scale with the vector recovery before converting the requested scalar to binary64. It applies the observable once, and its work count includes one copy of the observable, scaled by a power of two in the observable's own storage format, and the scans of that copy. If the scaling would turn a nonzero entry of the copy into zero, the unscaled observable is applied instead, with no second attempt and no entry removed. The scaling extends the range of representable results, but it does not bound the accuracy lost to cancellation or cover entries spread over an arbitrarily wide range of magnitudes. Unrepresentable outputs remain unavailable.

### Readout {#readout}

An exact scalar readout (`shots=None`) fixes the method's success and physical-condition bits and excludes dummy coordinates. A Pauli observable with $L$ terms then needs $O(LN)$ classical work on the $N$-coordinate encoded system.

Exact scalar readout evaluates the Pauli form $\tilde O$ of the observable on the success-and-physical slice $v$ of the state. It returns the squared norm $p=v^\dagger v$ of the physical slice and the projected moment $q=v^\dagger\tilde O v$. The normalized expectation is $q/p$ for positive $p$, and a physical quadratic form also applies the method's recovery scale.

A dense observable is extended by zeros on the dummy coordinates and then converted to Pauli coefficients. The conversion error contributes separately to the error against the original dense observable. Projected and full-block Pauli sums coincide for an exact zero-extension representation. Rounded coefficients can change the cancellation of dummy-coordinate contributions. Recovery and numerical reduction errors follow their own bounds.

The `Plan` of an exact scalar output has one experiment, `projected_moments`. It runs the circuit without measurement, saves the final state and reduces that state to its squared norms and projected moment. Its parameters fix the success bits, condition bits, coordinate order, original dimension and the Pauli form of the observable.

`QLSAnalysis.reduction` contains these values of that one readout:

- the squared norm of the whole simulated state
- the success-only squared norm `p_alg`
- the physical-slice squared norm `p`
- the projected moment `q`.

`physical_slice_mass` is `p`. These squared norms are computed by a scaled squared-norm routine with its own classical error budget. Before projection, the squared norm of the whole state is checked against the record of the preparation that produced the state. Because the physical slice lies within the success branch, the success-only and physical-slice squared norms of the same computed state are checked for that nesting.

A squared norm held as a binary mantissa and exponent keeps its nonzero magnitude outside the ordinary binary64 range, and physical recovery scales both the squared norm and its error budget. Reloading analyzes these saved statistics without a new simulation. [Readout tolerance branches](../error_evidence.md#readout-tolerance-branches) explains which tolerance checks the squared norms.

#### Sampled readout

Sampled observable readout groups qubit-wise-commuting Pauli terms into shared local bases. `shots` is the number of shots per group. Terms in a group share outcomes, so uncertainty calculations use the weighted group outcome and its covariance. Grouping reduces the number of settings. Its variance at fixed total shots depends on the state, coefficients and allocation.

For a padded system, a normalized output also measures the probability of the physical coordinates in the computational basis. A group whose basis has no X or Y supplies that probability, and otherwise a separate computational-basis `physical_mass` setting measures it.

Each group measures the coordinate qubits in its support and the selector bits whose values define the success and physical conditions. `Samples`, `physical_mass` and the computational-basis group that supplies the probability of the physical coordinates of a padded system measure every coordinate qubit. All settings write their outcomes in one classical register layout sized for the largest measured register, with unused trailing bits fixed at zero. Planning requires at most 64 measured bits in every setting, so a group with small support can use a circuit wider than its count register.

`QLSAnalysis.groups` records each group's labels, basis, returned and selected shots and measurement. `mass_contribution_id` identifies the measurement that supplies the probability of the success branch, and its returned shots are the ones the success-probability comparison uses. A conditional sample requires a positive number of selected shots.
