# LCHS guide {#lchs}

[Solve a linear ODE](lchs.md) · [API](../api/algorithms/lchs.md)

<a id="lchs-for-linear-dynamics"></a>LCHS (linear combination of Hamiltonian simulation) computes the solution at time $T$ of the linear ODE $du/dt=-Au+b$ for a constant matrix $A$, an initial vector $u(0)$ and an optional constant source $b$. It splits $A=L+iH$ into the Hermitian parts $L=(A+A^\dagger)/2$ and $H=(A-A^\dagger)/(2i)$ and, for positive semidefinite (PSD) $L$ and the default near-optimal kernel $g_\beta$, writes the propagator as a weighted integral of unitary evolutions,

```math
e^{-AT}=\int_{\mathbb R}g_\beta(k)\,e^{-iT(kL+H)}\,dk,
```

which NWQLib truncates to $|k|\le K$ and replaces by a finite quadrature sum ([An et al. (2026)](https://arxiv.org/abs/2312.03916v2), Eqs. (3)–(4), (6)–(7) and Theorem 6, stated as [Result 25](../mathematics.md#r25)). A constant source adds the Duhamel term $\left(\int_0^Te^{-As}\,ds\right)b$ of their Eq. (2).

Use LCHS for the state of a linear dynamical system at a given time. For a steady state $Ax=b$, use the quantum linear system solver [QLS](qls.md). For the default kernel–quadrature pair, `approx_tol=0.01` limits two discretization error components, the cutoff tail and the $k$ quadrature. It does not bound the total error of the output ([Selection and accuracy](lchs_accuracy.md#selection-and-accuracy)). [LCHS derivations](lchs_derivations.md) gives the relations behind sampled scores and radii, node and joint encodings, constant-source and analytic preparation and the Apel–Berntson kernel.

$A$ can be a dense matrix or a compact form that LCHS never expands into a matrix of the system dimension: a Pauli sum, a periodic band operator, its Hermitian parts $L$ and $H$ given separately, a block-encoding circuit you supply, or a periodic stencil ([Inputs](#inputs)). The default coherent estimator applies the whole finite sum in one circuit and returns any of the [outputs](#outputs). For a norm or an observable of $u(T)$, `estimator="sampled_pairs"` instead runs circuits that each hold two terms of the sum ([Sampled branch pairs](lchs_evolution.md#sampled-branch-pairs)).

| Guide | What to look up |
| --- | --- |
| [LCHS selection and accuracy](lchs_accuracy.md) | Choose a [kernel and grid](lchs_accuracy.md#automatic-kernel-and-grid), set an [accuracy target](lchs_accuracy.md#accuracy-requests) or interpret a [heat-flow error budget](lchs_accuracy.md#error-budget). |
| [LCHS evolution and sampled branch pairs](lchs_evolution.md) | Match the [evolution](lchs_evolution.md#branch-evolution-backends) to your operator or use [pairs of branches](lchs_evolution.md#sampled-branch-pairs) for scalar outputs. |
| [LCHS work and memory limits](lchs_limits.md) | Locate the cost of [quadrature](lchs_limits.md#quadrature-selection), [product formulas](lchs_limits.md#product-formula-planning), [circuits](lchs_limits.md#circuit-memory-estimate) or [readout](lchs_limits.md#readout). |

## Solve a linear ODE {#solve-a-linear-ode}

For a mechanical example that starts from masses, spring constants and a loading history, see [Energy of a damped oscillator network](../oscillators.md).

```python
from nwqlib import LinearDynamics, solve
from nwqlib.algorithms import LCHS

problem = LinearDynamics(A=[[.4, .15], [.05, .25]],
                         initial_state=[1, 0], time=.1)
result = solve(problem, method=LCHS())
print(result.solution)
```

```text
[ 0.96006038-1.54322207e-12j -0.00513885+3.63418780e-13j]
```

The matrix exponential gives $e^{-0.1A}(1,0)^T\approx(0.96082565,-0.00484022)$, so this default finite approximation has absolute L2 discrepancy about `.000821472` ([measured values](lchs_accuracy.md#measured-values)).

Replace `A`, `initial_state` and `time` to solve your own system. The default output is the physical solution, the solution in the problem's own scale and units, in the original coordinate order.

Each term $c_je^{-iT(k_jL+H)}$ of the finite sum is a branch. The quantum circuit applies the sum as a linear combination of unitaries (LCU) block ([An et al. (2026)](https://arxiv.org/abs/2312.03916v2), Appendix A.3, Lemma 24, Eq. (178)). In this block a SELECT operation applies the branch whose index a binary address register holds. Each computational basis state of the address register is an address slot, and slots without a branch carry zero coefficient.

In a flat layout, which lists the branches consecutively, the number of address slots is the branch count rounded up to a power of two. Problems without a source have a flat layout, and so does the branch-controlled SELECT, the only one that `dense_exact` uses. Other SELECT implementations of a constant-source problem use a field-padded layout instead. This layout pads the $k$-node and Duhamel-node fields separately and, when both inputs are present, adds one bit to distinguish the initial state from the source.

The default plan of this example builds one nine-qubit dense SELECT with 204 branches and 256 address slots. NWQLib computes each branch matrix classically from its node's Hermitian eigensystem and inserts it as a controlled circuit. This is a finite construction for small systems. Larger problems need a supported structured construction with its own limit check. `execution="classical"` evaluates the planned finite sum classically and reports classical outputs.

<a id="constant-source-example"></a>For a constant source, add `source` to `LinearDynamics`. This example fits the default limits in classical execution and uses the imports from the preceding block.

```python
source_problem = LinearDynamics(A=[[.6, .1], [.1, .3]],
    initial_state=[1., 0.], time=.1, source=[.2, -.1])
source_result = solve(source_problem, method=LCHS(), execution="classical")
print(source_result.solution)
```

```text
[ 0.9601867 -2.75336530e-17j -0.01971285-4.21653001e-18j]
```

This classical solve evaluates a finite LCHS and Duhamel sum. The closed-form solution $e^{-AT}u_0+\left(\int_0^Te^{-As}\,ds\right)b$ is approximately $(0.96127277,-0.0195092)$, and the observed absolute L2 discrepancy is about `.00110499` ([measured values](lchs_accuracy.md#measured-values)).

The quantum plan of this problem needs 1836 branches, 2048 address slots and 12 qubits. Building its SELECT takes 42,558,888 [work units](../glossary.md#work-units) (NWQLib's count of planned classical operations) and 729,694,960 known peak bytes (the declared peak allowance for the numerical arrays and circuit data counted during SELECT construction). By default there is no work limit, and the byte limit is the physical memory of the computer. Classical execution evaluates the finite sum directly.

The linear dynamics notebook (`examples/lchs_linear_dynamics_intro.ipynb`) applies LCHS to advection-diffusion. It separates product-formula error from quadrature error and compares kernels, quadratures, and exact and matrix-product-state (MPS) state preparation by their errors, success probabilities and gate counts. Its section Go deeper E estimates the probability that a driven, decaying atom has not emitted a photon, from sampled branch pairs on a Pauli-sum $A$.

The LCHS scientific notebook (`examples/lchs_scientific.ipynb`) applies a constant source and imaginary boundary penalty to four-coordinate heat flow. Running its cells performs one ten-qubit quantum solve and separates LCHS approximation error from finite-penalty error. The notebook is generated from `examples/generators/lchs_scientific.py`.

## Supported problems and limits {#supported-problems-and-limits}

- $A$ and the source are time-independent. General time-dependent $A$ or source is not implemented ([open work](../ROADMAP.md#time-dependent-lchs)).
- With $A$ given as a [periodic stencil](lchs_evolution.md#periodic-stencils), the problem must have no source, and the backend must be `"trotter"` with a step count or a synthesis tolerance.
- With the coherent estimator, a compact $A$ (a Pauli sum, Cartesian parts, a band operator or a supplied block encoding) runs on the `qsp_block_encoding` backend with quantum execution only, and planning fits its quantum signal processing (QSP) phases. The default coherent estimator refuses a supplied encoding asserted Hermitian, given as $A$ or as a part of `ingest_cartesian`, whenever the state evolves ([Inputs](#inputs)).
- Sampled branch pairs estimate only `NormSquared`, `QuadraticForm` and `NormalizedExpectation`, with quantum execution. Their covering radii hold for the complete planned set of rows ([Sampled branch pairs](lchs_evolution.md#sampled-branch-pairs)).
- With finite `shots`, the analysis of counts reads each outcome as one 64-bit integer, so planning raises `ApplicabilityError` for a circuit that measures more than 64 qubits. The coherent estimator with `QuadraticForm`, `NormalizedExpectation` or `Samples` measures its success and system qubits. Sampled branch pairs measure the branch qubit, the system qubits and, with `qsp_block_encoding`, the success flag qubits. The analysis of a coherent `NormSquared` reads outcomes of any width.
- $L$ must be PSD. By default (`make_l_psd=True`) NWQLib shifts $L$ and restores the physical growth factor ([Inputs](#inputs)). With `make_l_psd=False`, a negative eigenvalue beyond the numerical window `psd_tol*||L||_2` is rejected. A lower bound of $L$ that you know can remove the shift of a compact $A$ ([Stating a lower bound of $L$](#declared-lower-bound)).
- For a dense $A$ with quantum execution, the default backend `dense_exact` is refused above 4096 address slots, the default of `DenseExact.max_select_slots`, independently of its work and byte limits. Each dense branch is a controlled, classically computed matrix exponential.
    - Planning never changes the grid, `duhamel_nodes` or the tolerance to fit, because fewer Duhamel or $k$ nodes would change the approximation.
    - The refusal names the limit to raise. It also names your other choices, which are product-formula evolution and, on a $k$ grid chosen from the time and tolerance, a shorter time or a looser tolerance.
    - The default `ham_evo="auto"` carries no options, so a larger limit needs the backend written out ([variants and their options](lchs_evolution.md#route-options)), as in `LCHS(ham_evo=DenseExact(max_select_slots=8192))`.
    - An explicit $k$ grid such as `signed_binary_uniform` has the same size at any time or tolerance.
    - [Quadrature selection](lchs_limits.md#quadrature-selection) gives the order of these checks.
- For dense $A$ whose $L$ is neither zero nor diagonal, the spectral check accepts physical dimension at most 464 with an explicit `max_spectral_work=100_000_000`. A zero or diagonal $L$ gives its eigenvalue endpoints from its diagonal without this check. A [periodic stencil](lchs_evolution.md#periodic-stencils) has an analytically PSD $L$ with a known norm bound, so its compact construction does no dense spectral solve and this limit does not apply.
- `approx_tol` is a requested tolerance. The selected kernel and quadrature can supply separate error bounds when their assumptions hold. Those bounds cover only their contributions to the physical-output error, which also depends on input scaling, PSD recovery, preparation, evolution and numerical errors.

The [technical roadmap](../ROADMAP.md#lchs) lists the current limitations of LCHS and the [planned scalable SELECT](../ROADMAP.md#scalable-lchs-select).

## Sizes under explicit limits {#what-fits-the-default-limits}

| Case | System qubits | Branches (address slots), dimension or work units | Limit used for this row | Outcome |
| --- | --- | --- | --- | --- |
| First example, default settings | 1 | 204 (256), nine qubits in total | `DenseExact.max_select_slots=4096` | fits |
| First example, `approx_tol=.001` | 1 | 396 (512), ten qubits in total | `DenseExact.max_select_slots=4096` | SELECT phase fits at 7,729,128 work units and 127,244,160 known peak bytes |
| Constant-source example, quantum | 1 | 1836 (2048), 12 qubits in total | `DenseExact.max_select_slots=4096` | SELECT phase fits, classical execution also available |
| Spectral check of dense $A$ whose $L$ is neither zero nor diagonal (none for a [periodic stencil](lchs_evolution.md#periodic-stencils)) | 8, or 9 after padding | physical dimension at most 464 | `max_spectral_work=100_000_000` | a power-of-two input reaches 256 coordinates, dimensions 257 to 464 pad to 512 |
| Pauli decomposition of dense $L$ and $H$ for product formulas | at most 10 | 385,888,256 units at $d=1024$, 1,686,179,840 at $d=2048$ | `max_select_work=1_000_000_000` | eleven qubits are refused at this stage |

For a dense $A$ with generic branches, the `dense_exact` SELECT on a signed-binary $k$ grid has the following SELECT-phase upper limits under `max_select_work=1_000_000_000`, `max_bytes=10_000_000_000` and 4096 address slots:

| System qubits $q$ | Power-of-two branch counts | Work units | Known peak bytes | The next branch count exceeds |
| --- | --- | --- | --- | --- |
| 3 | at most 512 | 346,804,224 | 5,019,079,232 | the byte limit |
| 4 | at most 256 | 702,578,688 | 9,316,842,560 | both limits, the byte limit reported first |
| 5 | at most 64 | 514,477,056 | 4,525,086,784 | both limits, the byte limit reported first |
| 6 | at most 16 | 492,054,784 | 2,430,063,680 | the work limit |

These work and byte counts of the generic dense SELECT exclude the separate spectral and coefficient-preparation (PREP) checks. The figures depend on system dimension, node and branch counts and address width, and use the default `DenseExact(control_route="auto")`. [Planning limits](lchs_limits.md#planning-limits) gives each stage's work.

Work limits default to `None`, so the numerical work limits in these tables are explicit examples. Work units do not predict runtime. These per-stage limits set no memory aside by themselves, and a problem within them is not guaranteed to run to completion.

## Inputs {#inputs}

| `LinearDynamics` field | Meaning |
| --- | --- |
| `A` | A finite square dense matrix, a Pauli sum (`ingest_pauli`, or a Qiskit `SparsePauliOp` passed directly), its Hermitian parts given separately (`ingest_cartesian`), a Hermitian periodic band operator (`ingest_band`), a block-encoding circuit you supply (`ingest_block_encoding`) or a [periodic stencil](lchs_evolution.md#periodic-stencils). A SciPy sparse $A$ has no input form of its own. Pass it as `A.toarray()`, and the [dense limits](#what-fits-the-default-limits) then apply |
| `initial_state` | Physical $u$ at `initial_time`, including magnitude and phase |
| `time` | Final time, at least `initial_time` |
| `source` | Optional constant physical source $b$. `None` means zero |
| `initial_time` | Initial time, default 0 |
| `time_unit` | Optional label. The numerical product of `A` and `time` must be dimensionless |

[Supply inputs](../inputs.md) and the [inputs API](../api/inputs.md) describe each form.

### Compact input forms

For a Pauli sum, Cartesian parts, a Hermitian band or a supplied block encoding, `LCHS()` selects `qsp_block_encoding` for coherent evolution. A `PeriodicStencil` has its own compact Strang circuit. This backend builds block encodings of $L$ and $H$ without a matrix of the system dimension. Planning ranks the eligible circuits using the cost for the requested output, then fits phases only for the selected construction. A route is the circuit construction selected by `QSPBlockEncoding.route` ([Evolution backends](lchs_evolution.md#native-methods-and-physical-coordinates)).

Planning takes the PSD shift and the norm bound that the kernel and quadrature need from structural bounds. It computes these structural bounds from the Pauli or band coefficients or from the stated bounds of a supplied encoding, with work proportional to the number of terms or bands and no eigensolve. A lower bound you know can replace the structural one ([Stating a lower bound of $L$](#declared-lower-bound)).

A negative lower bound of $L$ from these bounds does not show that $L$ has a negative eigenvalue, so `make_l_psd=False` refuses it with `ApplicabilityError`, and `make_l_psd=True` shifts $L$ by minus that bound. A positive lower bound is known decay, which the same signed shift takes out of every application under either value of `make_l_psd` ([constant-source preparation](lchs_derivations.md#source-preparation)).

### Block encodings you supply

A supplied encoding of a general $A$ (`hermitian=False`) needs a known error bound, because the shift and the kernel grid use the eigenvalue bounds of $L$ that it gives. The coherent estimator evolves such an encoding from its one circuit.

`hermitian=True` is your statement that the operator is Hermitian. NWQLib neither checks it nor records the encoded block as Hermitian, so the QSP error bounds that use it are conditional on it. The evolution builders warn that they assume it. The coherent estimator builds no evolution under an encoding asserted Hermitian, given as $A$ or as a part of `ingest_cartesian`. Planning refuses such an encoding with `ApplicabilityError` when the elapsed time is positive and the initial state or source is nonzero. The sampled estimator evolves both forms ([Sampled branch pairs](lchs_evolution.md#sampled-branch-pairs)).

Planning reads the definitions in a supplied circuit only when they are already built, so it builds no definition. Some Qiskit gates, such as `StatePreparation` and `Isometry`, build theirs only when asked. For such a gate, planning cannot count the synthesis of its controlled queries. To have this work counted when planning, expand the circuit before `ingest_block_encoding`, for example with `circuit.decompose()`, so that the gates it holds carry built definitions.

For a gate whose definition is not yet built, the [Plan](../glossary.md#plan) records `select_work` and the construction work of the block that builds those queries as `None`, with the reason in the block's `cost_context`. It refuses an explicit `max_select_work`, which it cannot check. Preparation builds the definition and checks the synthesis against `max_bytes` before NWQLib synthesizes anything. The preparation records and the trace of the [Run](../glossary.md#run) keep the construction work as `None`.

### PSD shift, padding and zero cases

`make_l_psd` decides what happens to known negative spectral endpoints of $L$. The default shifts $L$ by $s$ and multiplies the result by the physical growth factor, $e^{-AT}=e^{sT}e^{-(A+sI)T}$ ([Result 25](../mathematics.md#r25)). `make_l_psd=False` rejects a violation beyond the numerical PSD window `psd_tol*||L||_2`. This window is the scale of the eigensolver's rounding ([Anderson et al. (1999)](https://doi.org/10.1137/1.9780898719604), Sec. 4.7), so the decision does not depend on the time unit. No [Method](../glossary.md#method) option bypasses a PSD assumption known to be false. The lower-level `cartesian_decomposition(..., eigcheck=False)` only decomposes $A$. It does not establish PSD or replace the Method's check.

For a dimension that is not a power of two, the encoded problem is $A\oplus0$, with zero-padded initial and source vectors. PSD shifting includes the dummy coordinates coherently. The original spectral endpoints and the analytic zero endpoint determine the padded problem, so no second eigensolve is needed. Results are projected back to the original coordinates. Constant sources keep their Duhamel times, weights, physical input norms and elapsed-time PSD compensation.

An exactly zero $L$ has known spectral endpoints `(0,0)`, so its eigensolve and the cubic-work limit check of that eigensolve are skipped. A near-zero nonzero $L$ follows the ordinary spectral and PSD rules. Small nonzero dissipation remains a quadrature problem, while exactly zero $L$ uses the unitary identity.

When `time` equals `initial_time`, there is no evolution. Known input vectors and norms are used directly. A requested quantum observable or sample still uses its state preparation and readout. With finite `shots`, the probability that the sampling radius of that readout fails is at most a failure probability that is split equally over its measurement settings, as in [Readout](lchs_limits.md#readout). This failure probability is the `fail_prob` of the Method's estimator, `Coherent.fail_prob` or `SampledPairs.fail_prob`, or `1 - confidence` when an [accuracy request](lchs_accuracy.md#accuracy-requests) chose the shots.

A `NormSquared` at zero elapsed time, and a `NormSquared` or `QuadraticForm` of zero inputs, is known from the input, measures nothing and has a zero sampling error in its [error evidence](../glossary.md#error-evidence). With classical execution, an observable of an initial state given as an explicit vector is computed once, and analysis and loading a saved result reuse that value.

A zero initial state given in a compact representation rather than as a vector has no normalized state to prepare. Normalized outputs are then undefined, and a requested physical solution is formed once as a zero array, within its limits, and saved.

### Stating a lower bound of $L$ {#declared-lower-bound}

For a compact $L$ written as a Pauli sum $L=c_II+\sum_{P\ne I}c_PP$, planning has only the structural bound $\ell_{\rm struct}=c_I-\sum_{P\ne I}|c_P|$, which can lie far below $\lambda_{\min}(L)$. The shift it implies can raise the shots of the routes of the kernel sum by many orders of magnitude. If you know a bound $\ell_u\le\lambda_{\min}(L)$ that the coefficients do not show, for example $\ell_u=0$ for a Laplacian, pass it to `ingest_cartesian` as `dissipative_lower_bound`:

```python
import numpy as np
from qiskit.quantum_info import SparsePauliOp
from nwqlib import Accuracy, LinearDynamics, NormSquared, plan
from nwqlib.algorithms import LCHS
from nwqlib.operators import ingest_cartesian, ingest_pauli

ring_shift = np.roll(np.eye(32), 1, axis=0)
ring_terms = SparsePauliOp.from_operator((2 * np.eye(32) - ring_shift - ring_shift.T) / 4)
ring_L = ingest_pauli(tuple(zip(ring_terms.paulis.to_labels(), ring_terms.coeffs)), num_qubits=5)
ring_request = dict(method=LCHS(approx_tol=.1), output=NormSquared(), seed=1,
                    accuracy=Accuracy(absolute_tolerance=.01, component="sampling", confidence=.95))
for ring_A in (ring_L, ingest_cartesian(ring_L, dissipative_lower_bound=0.)):
    ring_plan = plan(LinearDynamics(A=ring_A, initial_state=np.eye(32)[0], time=5.), **ring_request)
    print(ring_plan.reconstruction.psd_premise, ring_plan.reconstruction.psd_shift, ring_plan.shots)
```

```text
certified_bound 0.75 60536839482
user_assertion 0.0 66713
```

Planning then uses $\ell=\max(\ell_{\rm struct},\ell_u)$. For the fixed matrix $A=L+iH$ and $t\ge0$,

```math
e^{-At}=e^{-\ell t}\,e^{-(A-\ell I)t},
```

so `psd_shift` is $\max(0,-\ell)$ and `scalar_decay` is $\max(0,\ell)$. For a time-independent $A$ and an integrable source, the source at time $v$ has its own factor $e^{-\ell(t-v)}$, and the constant source of `LinearDynamics` is a special case.

The stated value $\ell_u$ is your assumption. NWQLib does not verify it and computes no spectrum for it. A value at or below the structural bound does not change the route, the grid or `psd_premise`, which reads `"certified_bound"`. A larger value makes `psd_premise` read `"user_assertion"`. Then `print(plan)`, `print(result)`, `plan.assumptions` and the `assumptions` of the error evidence say that the shift, the kernel grid and the error bounds that use them are conditional on the stated value.

An input that NWQLib builds itself can instead carry a lower bound of $L$ that NWQLib computed exactly from the stored coefficients. `OscillatorNetwork.dynamics` with `representation="pauli"` records one as `computed_lower_bound` of `A.cartesian_parts()` ([Energy of a damped oscillator network](../oscillators.md#damping-between-masses-in-the-pauli-representation)). Planning uses it in place of a smaller structural bound, and `psd_premise` stays `"certified_bound"`.

The stored coefficients can contradict a stated value. For a Hermitian matrix $L$ of dimension $D$, its smallest eigenvalue is at most the mean $\operatorname{tr}(L)/D$. Equality holds only when $L$ is a multiple of the identity. That mean is $c_I$ for a Pauli sum and the offset-0 coefficient for a band. Planning therefore refuses a value above it, or equal to it when $L$ is not a multiple of the identity, with `ApplicabilityError`, a subclass of `ValueError`. Planning does not detect false values strictly below the mean and plans with them as if they were true.

For example, $L=.5I+.3X$ has the eigenvalues .2 and .8, so planning refuses $\ell_u=.5$ and accepts the false $\ell_u=.25$. An accepted value is therefore still unverified.

A stated lower bound needs $L$ to be a Pauli sum or a band operator, since a supplied encoding states its own `lower_bound`. The band form of a periodic $L$ can have a tighter structural bound. For this ring it is zero up to the outward rounding of the bound, so the default shift is negligible. `make_l_psd=False` refuses any negative $\ell$, including one of that size, because it would need a positive shift, and accepts a nonnegative one.

#### Shots and the recovery factor

The [recovery factor](../glossary.md#recovery-scale) $\Gamma$ in `plan.reconstruction.recovery` multiplies the measured success amplitudes. For the norm squared, the finite circuit's value is $q=\|u_{\rm approx}\|^2$, with $\|u_{\rm approx}\|\le\Gamma$ and $\Gamma$ fixed before the shots. By the two-sided Hoeffding bound, the estimate from $N$ independent stationary shots lies within $\epsilon$ of $q$ with probability at least $1-\delta$ when $N$ is a positive integer with

```math
N\ge\frac{\Gamma^4}{2\epsilon^2}\log\frac2\delta.
```

This count controls sampling about $q$, not the error against the exact solution. For a single-shot physical range of width $R$, $R^2$ replaces $\Gamma^4$.

A quadratic form has width $2\Gamma^2A_g$ in each of its $G$ measurement groups. With an equal share of the failure probability, its radius is

```math
\Gamma^2\sum_gA_g\sqrt{2\log(2G/\delta)/N}
```

which is what [accuracy requests](lchs_accuracy.md#accuracy-requests) invert. Three comparisons follow, each under its own condition:

- Between two shifts $s_1$ and $s_2$, the sufficient count before rounding up scales by $e^{4(s_2-s_1)T}$. This holds for one common duration $T$, with $\Gamma(s)=\Gamma_0e^{sT}$ and the same absolute radius, failure probability, observable range and setting allocation. With a source, the applications have different durations and do not share this factor, so compare the recovery factors of the actual Plans.
- At fixed $N$ and statistical model, the radius scales exactly as $\Gamma^2$.
- The accepted probability of a success-conditional output is $q/\Gamma^2$, so it scales as $\Gamma^{-2}$ only if $q$ is the same. Different kernels and filters can change $q$.

For the ring Laplacian of [Stating a lower bound of $L$](#declared-lower-bound), planning gives the values below, with 5 system qubits, $T=5$, `approx_tol=.1` and a radius of .01 at confidence .95 (Python 3.12.14, Qiskit 2.6.0 on macOS arm64). No circuit was run. Each route is requested by name:

| Route | $\Gamma$, structural bound $-0.75$ | Shots, structural bound $-0.75$ | $\Gamma$, stated bound 0 | Shots, stated bound 0 |
| --- | --- | --- | --- | --- |
| `"shared_raw"` | 117.6 | $3.53\times10^{12}$ | 2.766 | $1.08\times10^{6}$ |
| `"shared_oaa"` | 58.64 | $2.18\times10^{11}$ | 1.379 | $6.67\times10^{4}$ |
| `"laurent"` | 58.89 | $2.22\times10^{11}$ | 1.385 | $6.78\times10^{4}$ |
| `"gqet"` | 704.3 | $4.54\times10^{15}$ | 16.58 | $1.39\times10^{9}$ |
| `"imaginary_gqet"` | 42.56 | $6.05\times10^{10}$ | 42.56 | $6.05\times10^{10}$ |

#### Routes that do not gain

The recovery factor of `"imaginary_gqet"` comes from the normalization of its encoding. For a fixed centered encoding with normalization $\alpha$ and identity coefficient $c_L$, its signed shift is $\alpha-c_L$. The stated bound changes neither, so it gives this route no automatic improvement, as the `"imaginary_gqet"` row of the table shows.

With fixed `shots`, automatic selection still ranks routes by CX count per circuit, so in this example it chooses `"imaginary_gqet"`. `print(plan)` and `print(result)` then report the route with the smallest recovery factor among those compared. They also report the factor by which the radius widens at equal shots, here 952.6. `plan.reconstruction.fixed_shot_precision` holds these values unrounded.

To gain from the stated bound, make an [accuracy request](lchs_accuracy.md#accuracy-requests), which chooses `"shared_oaa"` here, or name the route, as in `ham_evo=QSPBlockEncoding(route="shared_oaa")`.

#### A wrong stated value

With $\ell_u>\lambda_{\min}(L)$ the kernel's assumption that $L-\ell I$ is PSD fails, and the reported error bounds, which assume it, do not show this.

For example, take $L=.35I+.65Z$, whose lowest eigenvalue is $-0.3$, with $u_0=(.6,.8)$, $T=2$, `approx_tol=.05` and exact readout (without shot sampling, subject to numerical rounding). Stating $\ell_u=0$ gave an absolute L2 error of .84 on `"shared_raw"` against `scipy.linalg.expm`, whose solution has norm 1.46. The same route gave $5.0\times10^{-3}$ without the stated bound. `"imaginary_gqet"`, whose evolution does not read the stated bound, gave $5.3\times10^{-4}$ with and without it (Python 3.12.14, Qiskit 2.6.0 and Aer 0.18.0 on macOS arm64).

A numerical Ritz value below your stated value only suggests that the value is wrong, because sampling and an ill-conditioned Gram solve can break the variational property. Your value is refuted when a nonzero state has a Rayleigh quotient $R$ of $L$ with an estimate $\widehat R$ and $|\widehat R-R|\le\eta_R$ such that $\widehat R+\eta_R\lt\ell_u$. Finding no such state does not confirm the value.

## Outputs {#outputs}

| Output | Value | Notes |
| --- | --- | --- |
| `Solution` (default), `StateVector(normalization="physical")` | $u(T)$ in the original coordinates | Keeps the physical phase and norm |
| `StateVector(normalization="unit")`, `NormSquared`, `QuadraticForm`, `NormalizedExpectation` | The state direction or a scalar of $u(T)$ | Each comes from its own readout. Normalized outputs are unavailable when the physical mass is zero |
| `Samples` | Measured original-coordinate indices and counts | Excludes dummy coordinates. Counts do not recover a complex vector |

Three fields of a [Result](../glossary.md#result) count the shots of the measurements used in that analysis. To check the cost of all attempts, including other measurements of the same settings, inspect `run.trace.events`.

- `submitted_shots` gives the shots requested from the backend.
- `returned_shots` gives the shots the backend returned, which can be fewer.
- `selected_shots` gives the returned shots kept for the physical output (for sampled branch pairs, the shots of the completed rows).

They are filled for `Samples`, for a coherent `NormSquared` with finite `shots` and for sampled branch pairs. They are `None` for classical execution, for `shots=None`, for vector outputs and for a `NormSquared` evaluated directly from the input (zero elapsed time, or both the initial state and source zero), which measures nothing. A coherent `QuadraticForm` or `NormalizedExpectation` also leaves them `None`. For these outputs, `groups` gives the returned and selected shots of each measurement setting, and `result.plan.shots` is the request for each setting.

With finite `shots`, a coherent `NormSquared` keeps the shots whose success qubits read zero and whose coordinate lies inside the problem's dimension. Its value is the square of the recovery factor in `plan.reconstruction.recovery` times the kept fraction of the returned shots, and its sampling radius uses the returned count. With returned shots but none kept, the value is zero with that radius. With no returned shot, the value is unavailable.

For the coherent estimator with `shots=None` (exact readout), a scalar observable is evaluated from one simulation of the circuit without shot sampling, so it has no finite-shot error. The rounding errors of the circuit, the observable action and the normalization remain separate error contributions.

With finite `shots`, Pauli terms that commute qubit-wise share a measurement basis, and `shots` is the number of shots per group. [Readout](lchs_limits.md#readout) gives the details, and [readout tolerance branches](../error_evidence.md#readout-tolerance-branches) explains how the masses of an exact readout are checked. [Sampled branch pairs](lchs_evolution.md#sampled-branch-pairs) instead use `shots` for the number of independent rows times the shots of each row.

`plan(...)` returns a `Plan`, the chosen construction and its costs, computed before any circuit exists. The fields `coefficient_l1_norm`, `physical_branches` and `padded_branches` of `plan.reconstruction` describe its coefficient table. These fields differ between the classical and quantum `Plan` objects of a constant-source problem.

For example, the classical `Plan` of the constant-source example in [Solve a linear ODE](#solve-a-linear-ode) evaluates the initial state and each of the eight Duhamel nodes with the same 204 kernel coefficients. It reports their dimensionless one-norm 1.40368 and 204 branches. A quantum `Plan` prepares all 1836 branches in one SELECT, each kernel coefficient multiplied by the initial-state norm or by a Duhamel weight times the source norm, so its one-norm, approximately 1.43507 at the defaults, is in the solution's unit. The field `coefficient_l1_norm` holds that one-norm divided by a power of two determined by the input norms, here one. `plan.reconstruction.recovery` holds the complete physical scale.

Each discretization bound is reported in two forms:

| Name | Where | Meaning |
| --- | --- | --- |
| `kernel_approximation_bound`, `quadrature_bound` | Fields of `plan.reconstruction` | Operator norm of the error for a unit input vector, before the PSD growth factor. The Result summary labels them "per unit input before PSD growth" |
| `kernel_approximation`, `k_quadrature` | Entries of `plan.facts` (values that planning attaches to the `Plan`, here error bounds), and of `result.facts` for a classical Result | Physical L2 bounds. Each multiplies the field by the input norm, the Duhamel weight and `exp(psd_shift*t)` of each operator application (the propagator applied to the initial state, or to the source at one Duhamel node) and sums over the applications |
| `trotter_pruning` | Entry of `plan.facts` for fixed-step `trotter` with a Pauli decomposition, for any requested output, and of `result.facts` for a classical Result. The `result.facts` of a quantum Result refer to the quantity and unit of its output, so they do not repeat this entry | Physical L2 bound on the Pauli terms removed from each node generator ([Pauli pruning](lchs_limits.md#pauli-pruning)). It is one part of the unknown product-formula error and enters no total |

For `initial_state=[20, 0]` with the first matrix, the entries `kernel_approximation` and `k_quadrature` are twenty times the fields.

The kernel term is the error of replacing the exact propagator by the finite kernel integral. For the kernel of [An et al. (2026)](https://arxiv.org/abs/2312.03916v2), Eq. (7), this is the cutoff tail. For the Low–Somma kernel it also includes the approximate-identity term that is independent of the cutoff $K$ ([Low and Somma (2025)](https://arxiv.org/abs/2508.19238v2), [Theorem 1, Eq. (8)](https://arxiv.org/html/2508.19238v2)). Increasing the cutoff alone therefore does not remove that second contribution.

`plan(...)` keeps the nodes, coefficients, PSD conversion, input directions and numerical products it chose. It does not compute a solution or run a reference comparison. `estimate(plan)` adds up the resource formulas of the planned circuit without building it. Numerical errors whose bounds are unavailable remain unknown.

## Explicit checks and saved results

This example checks the `result` of [Solve a linear ODE](#solve-a-linear-ode).

```python
from nwqlib.algorithms.lchs import LCHSVerification
from nwqlib.evidence import Certificate

checks = LCHSVerification(reference="expm", metric="absolute_l2", threshold=.01)
receipt, facts = result.verify(checks=checks)  # The only reference computation.
print(facts[0].fact.value.value)  # This comparison emits a Float64 discrepancy.
certificate = Certificate(plan_id=result.plan_id, result_id=result.content_id,
    assessment=result.assess(absolute_tolerance=.01), checks=())
certificate = certificate.with_verification(
    result, options=checks, evidence=facts)
print(certificate.checks[0].status)  # PASS: .000821... is below .01.
result.save("lchs-result")
```

```text
0.0008214720329497726
PASS
```

Checks are explicit extra computations. Choose the reference with `reference`:

| `reference` | Compares the result with | Applies to |
| --- | --- | --- |
| `expm` | $e^{-AT}u_0$ | Problems without a source |
| `ivp` | An RK45 solve of $du/dt=-Au+b$, with explicit `rtol`, `atol` and `max_rhs_calls` | Problems with a constant source |
| `closed_form` | $e^{-AT}u_0+\left(\int_0^Te^{-As}\,ds\right)b$, both terms of [An et al. (2026)](https://arxiv.org/abs/2312.03916v2), Eq. (2) | Problems with a constant source |
| `ivp_closed_form` | Both of the above, with their signed consistency | Problems with a constant source |
| `selected_grid` | The exact saved finite sum, including the saved product-formula steps, so its discrepancy excludes the kernel-integral, $k$- and Duhamel-quadrature and product-formula errors. The sum leaves out the source applications or slots that planning omitted from the circuit under `source_drop`, whose contribution is bounded by the planning error bound `source_range_omission` | Problems with or without a source |

Every reference needs a dense physical `A`, and no reference converts `A` to a dense matrix implicitly. `closed_form` evaluates one exponential of the augmented matrix `[[-A*T, b*T], [0, 0]]`, whose top-right block is the Duhamel term. This block equals $A^{-1}(I-e^{-AT})b$ for invertible $A$ and is defined for singular $A$ as well. Computing it from the augmented exponential avoids the cancellation of forming $I-e^{-AT}$ when $\|A\|T$ is small.

The `expm` and `closed_form` references use `scipy.linalg.expm`, or `scipy.sparse.linalg.expm` for a triangular matrix, because the dense routine `scipy.linalg.expm` loses accuracy on triangular input with close diagonal entries ([dependency issues](../dependency_issues.md#triangular-matrix-exponential)). A reference whose matrix has a one-norm above $2^{37}$, or whose exponential is not finite in binary64, is reported as unknown. The quantum `selected_grid` reference evolves the input vector of each operator application through the decomposed branch circuit. Reference discrepancies are empirical numerical evidence, not a complete proven error bound. [Reference work](lchs_limits.md#reference-work) gives the work each reference counts.

`LCHSRefinement` requests component-bound analysis with its own explicit limits. Both limits default to `None`, which sets no work limit:

- `max_structural_work` (optional) covers the shared Pauli commutation table, the anticommuting Pauli label pairs and the nested commutation indicators over which the triangle-inequality commutator bound sums ([Product-formula planning](lchs_limits.md#product-formula-planning)), and its contractions at each node.
- `max_dense_work` separately limits requested dense validation, which checks the order-1 and order-2 commutator bounds and is refused for a higher order.

With `pf_bound="signed_transport"`, `"fixed_pf"` also evaluates the [signed transport certificate](../api/subroutines/trotterization.md#signed-transport) of every node at its saved elapsed time and step count, with Taylor degree `transport_degree`. Each node keeps the smallest of the commutator bound, the signed enclosure and the step-norm sum of the same local model, and its record names the one it kept. The certificate uses what remains of `max_structural_work`, and of `max_bytes` above the data held for the refinement. A node whose certificate stops at a limit keeps its commutator bound in `trotter_synthesis`, and `<name>.signed_transport_synthesis` (with the default `name`, `refinement.signed_transport_synthesis`) is then unknown with the reason. When every certificate completes, the two values are equal. The verification record counts the certificate work, its byte estimate and how many nodes each bound decided. Periodic stencils and sampled-pair Plans have no saved Pauli node table, and their refinement refuses this option.

The verification record of `LCHSRefinement` contains all observations, while the returned `facts` contain only the error evidence about the output that is suitable for assessment. A request for `"spectral_norms"` alone therefore leaves `facts` empty.

`result.verify` returns the verification record `receipt` and the [error evidence](../glossary.md#error-evidence) `facts`. The check assessment in the example of this section applies its threshold to the same error evidence and Result, without calling `verify` again. This error evidence applies only to the options in `checks`. Another threshold, metric or reference needs `result.verify(checks=...)` with the new options, which computes the reference again ([Check accuracy and verify a result](../verification.md#facts-belong-to-the-options-that-produced-them)). The aggregate accuracy assessment can remain INCONCLUSIVE independently of this check ([Check against a tolerance](../verification.md#check-against-a-tolerance)).

### Loading a saved result

`load_result(...)` restores the original Method, `Plan`, computed output, saved phases, MPS cores and numerical data. Loading does not synthesize phases, solve an eigensystem, recompute a reference or reselect a grid. A sampled-pair Plan saves its drawn rows and, with `qsp_block_encoding`, its synthesized phase bank, so loading and replaying it neither draws rows again nor synthesizes phases.

The saved plan names a separate JSON file with NPY arrays for the data that grows with the grid and schedule: node and coefficient tables, `LCHSData.host_actions` ([classical product-formula evaluation](lchs_limits.md#classical-product-formula-evaluation)) and SELECT angle tables. Loading gives each circuit block the same data that planning gave it:

- SELECT uses those tables and the Problem's elapsed time.
- The periodic Strang blocks use the saved periodic Strang data.
- The input preparation uses the Problem's initial state.
- A state-preparation block uses its saved tensor.

## Coefficient MPS analysis

This example uses the `problem` of [Solve a linear ODE](#solve-a-linear-ode).

```python
from nwqlib.algorithms.lchs import resolve_lchs_coefficient_plan

coefficients = resolve_lchs_coefficient_plan(problem)
decomposition = coefficients.decompose_mps(max_bond_dim=4)
```

`resolve_lchs_coefficient_plan(problem)` returns the coefficient table of the finite sum for a problem without a source, and `resolve_lchs_coefficient_plan(plan)` the table that a `Plan` of such a problem executes. Neither call builds a circuit. `decompose_mps` returns an `MPSDecomposition` with the TT (tensor-train) cores, the bond dimensions and the discarded weight, the sum of the squared singular values discarded across the TT-SVD sweep of the normalized coefficient preparation tensor. To prepare the coefficient state with an MPS circuit in a solve, pass `LCHS(lcu_prep=MPSCircuit(max_bond_dim=...))`, with `MPSCircuit` imported from `nwqlib.algorithms.lchs`.

The coefficient state-preparation target is the ordered normalized magnitude tensor `sqrt(abs(c) / sum(abs(c)))`. Complex coefficient phases stay in SELECT. A kernel, quadrature or tolerance choice passed to `resolve_lchs_coefficient_plan` together with a `Plan` is refused, so another coefficient table requires a new `Plan`.

Positive scaling permits reuse of identical normalized tensor data, while a decomposition passed as `reuse` for a reordered or changed tensor raises `ValueError`. TT compression error and layered MPS circuit fidelity are different quantities. Another kernel–quadrature pair has its own coefficient tensor and needs its own decomposition.

With a constant source, quantum construction prepares the initial state and the source directly. It prepares the coefficient state directly as well, except on `qsp_block_encoding`, where `lcu_prep="mps_circuit"` prepares the kernel factor and the application factor of the coefficient state as two separate MPS circuits.

Finite-layer MPS state preparation may change the LCU block even when the TT-SVD discarded weight is zero. Its circuit error remains unevaluated until an explicit validation of that circuit, and the summary that `print(result)` shows states this scope.

That summary reports the saved MPS layer count, largest bond dimension, core bytes and construction work. Circuit fidelity validation still performs an explicit statevector simulation, and explicit MPS reference analysis may reconstruct the tensor. Printing the summary calls neither.

`max_svd_work` bounds the prospective TT-SVD and the layered circuit construction. The work formula of that construction follows the scikit_tt sweeps that `mps_circuit.mps_to_circuit` repeats after every extracted gate (`mps.layered_construction_size`). The direct MPS builder checks both before it starts. LCHS planning checks the layered construction of each `mps_circuit` state preparation against the Method's `max_svd_work` and `max_bytes`, the limits that building the circuit applies again. The internal workspace of scikit_tt remains unknown.

## Resource inspection

`estimate(plan)` adds up the resource formulas of the plan. To count CX gates, call `estimate(plan, context=ResourceContext(basis="cx"))`, as shown in [resources](../resources.md). Neither call prepares a circuit. The same formulas give a breakdown by block, here for the `result` of [Solve a linear ODE](#solve-a-linear-ode):

```python
from nwqlib.algorithms.lchs.quantum_resources import resource_breakdown

breakdown = resource_breakdown(result.plan)
```

Each entry of the breakdown is one measurement batch, which is either a readout setting of a Plan with shots or the single body of a vector or exact-reduction Plan. An entry has these fields:

- `settings`, the count of settings. For a sampled-pair Plan, whose one measurement setting runs over $B$ row values, it is $B$.
- `repetitions`, the shots of each setting.
- `blocks`, which gives for each block its signature name, its `calls` per execution of the body, its `laws` and its `decomposition`. The `laws` are the block's per-call cost rules in the requested basis (`basis="cx"` by default), empty when the block declares none there. The `decomposition` is the exact gate sequence that `estimate` counts when no rule applies.

A dense exact SELECT's CX rule is the value-independent upper count of the library synthesis and of the address control that `DenseExact.control_route` selects, summed over its branches. `dense_representative_envelope(q, a, route)` gives that count for one branch in the CX, U, RZ and H bases. A block with neither a rule in the basis nor a decomposition, such as one that calls a supplied encoding, leaves its count unknown rather than zero.

The breakdown counts the emitted construction before transpilation, without angle-specific cancellation or cross-block optimization. The counts of a compiled circuit come from inspecting it with `prepare(plan).inspect_resources(index=...)` or with `inspect_circuit_resources` from `nwqlib.backends.inspection`, which runs no simulation and transpiles only when asked to. For a sampled-pair Plan, `sampled_pair_resources` counts the rows. No resource calculation establishes solution accuracy.

The coherent SELECT of `qsp_block_encoding` is one polynomial transformation of a joint generator. `plan_joint_generator` combines the encodings of $L$ and $H$, with their identity terms removed, under a node diagonal and, with a source, an application-time diagonal. `plan_single_a_generator` uses one encoding of a general $A$ ([block-encoding API](../api/subroutines/block_encoding.md#joint-generators-and-access-facts), [normalizations and error relations](lchs_derivations.md#joint-generators)). The joint generator adapts Section IV of [Pocrnic et al. (2025)](https://arxiv.org/abs/2506.20760v2) to separate encodings of $L$ and $H$.

`estimate` counts its CX gates without building a circuit. The count covers:

- the generator calls that the chosen route makes, each at the generator's own count with or without one control,
- the gates the evolution adds around those calls,
- the coefficient preparation, its inverse and the phase diagonal ([LCHS circuit-free synthesis laws](../ENGINEERING_CONSTANTS.md#lchs-circuit-free-synthesis-laws)).

A block of this SELECT without a CX formula, such as a supplied block encoding, leaves the count unknown rather than zero. The count describes the emitted construction before transpilation. Route selection compares these counts before any phase is synthesized.

## Source map

Code paths are in `src/nwqlib/algorithms/lchs/` unless they name another directory. "NWQLib" marks a derivation stated in the docstring of the function in the Code column or on the [derivations page](lchs_derivations.md).

| Scientific step | Source | Location | Code |
| --- | --- | --- | --- |
| `A = L + iH` and the PSD assumption | [An et al. (2026)](https://arxiv.org/abs/2312.03916v2) | Eqs. (3)-(4), Lemma 21 Eq. (162) | `time_independent_terms.cartesian_decomposition` |
| Numerical PSD window and shift, recovery `exp(shift*T)` | NWQLib, from [An et al. (2026)](https://arxiv.org/abs/2312.03916v2), Eq. (4), window from [Anderson et al. (1999)](https://doi.org/10.1137/1.9780898719604), Sec. 4.7 | `exp(-AT) = exp(sT) exp(-(A+sI)T)`, window `psd_tol*norm(L, 2)` | `solution_error_budget._numerical_psd_decision`, `providers._homogeneous_coefficient_plan` |
| Recovery beyond binary64 carried as a power of two | NWQLib | `exp(sT) = (exp(sT)*2**-e)*2**e`, `e = floor(sT/ln 2)` | `solution_error_budget.psd_recovery_exponent`, `solution_error_budget.psd_recovery_part` |
| Rounding refusal for a large coefficient 1-norm | NWQLib, with [Higham (2002)](https://doi.org/10.1137/1.9780898718027) | Eq. (4.4) | `providers._admit_coefficient_rounding` |
| Encoding `A ⊕ 0` for a non-power-of-two dimension | NWQLib, from [An et al. (2026)](https://arxiv.org/abs/2312.03916v2), Eq. (4) | `L ⊕ 0` and `H ⊕ 0`, zero endpoint added without a second eigensolve | `time_independent_terms._prepare_decomposition` |
| LCHS identity with kernel `f(k)/(1-ik)` | [An et al. (2026)](https://arxiv.org/abs/2312.03916v2) | Eq. (6), Theorem 6 Eq. (12), Eq. (60) | `providers.eq7_coefficient` |
| Near-optimal kernel and `C_beta` | [An et al. (2026)](https://arxiv.org/abs/2312.03916v2) | Eq. (7), same as Eq. (32), `C_beta` from Eq. (33) | `providers.eq7_kernel_function`, `providers.eq7_cbeta` |
| Default `beta=.75` | NWQLib, the midpoint of the practical range of [An et al. (2026)](https://arxiv.org/abs/2312.03916v2) | Sec. 2.2, p. 14, range [0.7, 0.8] | `providers._resolve_eq7` |
| Cauchy kernel | [An et al. (2023)](https://doi.org/10.1103/PhysRevLett.131.150603), restated by [An et al. (2026)](https://arxiv.org/abs/2312.03916v2) | [An et al. (2026)](https://arxiv.org/abs/2312.03916v2), Eqs. (5) and (181) | `providers._cauchy_provider_coefficient` |
| Equal tail and quadrature budgets, `epsilon/2` each | NWQLib default | none | `providers._build_composite_gauss` |
| Finite-budget cutoff `K` | Bound of [An et al. (2026)](https://arxiv.org/abs/2312.03916v2), inverted by NWQLib | Eq. (186), with `E1(x)<=exp(-x)/x` | `providers.eq7_truncation_range` |
| Tail bound | [An et al. (2026)](https://arxiv.org/abs/2312.03916v2), closed form by NWQLib ([Proposition 26](../mathematics.md#r26)) | Eqs. (185)-(186), and Lemma 10 Eq. (62) for `K >= 1` | `providers.eq7_tail_bound` |
| Composite Gauss nodes and weights | [An et al. (2026)](https://arxiv.org/abs/2312.03916v2) | Eq. (61), panel map of Appendix A.4 | `providers.composite_gauss_grid` |
| Gauss panel selection | [Trefethen (2013)](https://people.maths.ox.ac.uk/trefethen/ATAP/), Chapter 19, applied by NWQLib (strip bound and panel sum, [Proposition 27](../mathematics.md#r27)) | Theorem 19.3, Eq. (19.8) for the `(n+1)`-point Gauss rule, `n=Q-1` | `providers._ellipse_rule` |
| Lower bound on the address slots of a composite Gauss rule | NWQLib | one application's `2*m*Q` slots, rounded up to a power of two | `providers._build_composite_gauss`, `parameters.select_parameters` |
| Allowed kernel-quadrature pairs and their bound scope | NWQLib | none | `providers.LCHS_KERNEL_QUADRATURE_COMPATIBILITY` |
| Low–Somma kernel `j=2, y=1` | [Low and Somma (2025)](https://arxiv.org/abs/2508.19238v2) | Eq. (6) | `providers.low_somma_fhat_2` |
| Low–Somma default `c=1` | [Low and Somma (2025)](https://arxiv.org/abs/2508.19238v2) | Theorem 2 (any `c > 0`), Figure 1 as discussed on p. 6 | `providers._resolve_low_somma_f2` |
| `gamma`, `R`, `h`, `J` and the `epsilon/3` split | [Low and Somma (2025)](https://arxiv.org/abs/2508.19238v2) | Theorems 2-4, pp. 5-6 | `providers._resolve_low_somma_pair_profile` |
| Symmetric uniform trapezoid grid | [Low and Somma (2025)](https://arxiv.org/abs/2508.19238v2) | Theorem 3, Eq. (11) | `providers._build_symmetric_uniform_trapezoid` |
| Signed-binary grid | NWQLib | none | `providers._build_signed_binary` |
| LCU block `sum_j c_j U_j / alpha` | [An et al. (2026)](https://arxiv.org/abs/2312.03916v2), with the complex phases moved from the PREP pair into SELECT by NWQLib | Appendix A.3, Lemma 24, Eq. (178) | `quantum.plan_quantum`, `native.construct_select` |
| Duhamel integral and its quadrature | [An et al. (2026)](https://arxiv.org/abs/2312.03916v2) | Eq. (2), Eq. (72) with one panel | `source_selection.select_source_branches`, `inhomogeneous_theory.duhamel_quadrature` |
| Duhamel remainder | DLMF §3.5 and [An et al. (2026)](https://arxiv.org/abs/2312.03916v2) | DLMF Eqs. 3.5.19 and 3.5.21, and [An et al. (2026)](https://arxiv.org/abs/2312.03916v2), Eq. (162), for exact Gauss nodes and weights | `inhomogeneous_theory._duhamel_quadrature_error_bound` |
| Product-formula step bounds and budgeted step counts | [Childs et al. (2021)](https://doi.org/10.1103/PhysRevX.11.011020) | Propositions 9-10, Eqs. (120)-(121), and the smallest-r rule of Sec. V B | `time_independent_terms._fixed_trotter_certificate_records`, `time_independent_terms._budgeted_trotter_node_record` |
| Dense branch evolution from one Hermitian eigensystem per node | [An et al. (2026)](https://arxiv.org/abs/2312.03916v2), evaluated by NWQLib | Eq. (70), `U(T,s,k)=exp(-i(T-s)(kL+H))`, with `kL+H=V diag(lambda) V†` | `time_independent_terms._node_eigensystem`, `time_independent_terms._branch_unitary`, `time_independent_terms.spectral_lchs_sum` |
| Shared Pauli commutation table across $k$-nodes | NWQLib, on the triangle expansions of [Childs et al. (2021)](https://doi.org/10.1103/PhysRevX.11.011020) | pruned labels have zero magnitude, so one contraction of the shared pairs and nested masks with all node magnitudes gives each node's coefficient on its kept terms | `time_independent_terms._node_bound_coefficients`, `trotterization/error_budget.coefficient_up` |
| Pruning bound `T*m` and its upward-rounded composition | NWQLib | operator norm of `exp(-iTH)-exp(-iTH')` at most `T` times that of `H-H'`, the triangle inequality, and directed rounding of the reported pruning, remainder and total | `time_independent_terms._budgeted_trotter_node_record`, `error_budget.upper_dropped_mass`, `error_budget.upper_pruning_error`, `error_budget.upper_combined_error` |
| Node cutoff and fixed-step physical pruning bound | NWQLib | [Pauli pruning](lchs_limits.md#pauli-pruning) | `time_independent_terms._combined_trotter_terms`, `solution_error_budget.pruning_stage` |
| Per-branch identity phase `exp(-i t c_I)` | NWQLib | `c_I` depends on `k` through `k*tr(L)/2**q` | `time_independent_terms._combined_trotter_terms` |
| Shared product-formula schedule and repetition blocks | NWQLib, on Qiskit's Lie-1 and Suzuki-2 templates | angle `m*t_j*c_P(k_j)/r_j` of address slot `j` | `time_independent_terms._build_product_formula_select_plan`, `time_independent_terms._repetition_blocks` |
| Structured SELECT on the signed-binary grid | NWQLib | `k_j` affine in the address bits, so each angle table is affine | `time_independent_terms._attach_affine_pauli_structure` |
| Classical Pauli actions | NWQLib | `exp(-iaP) = cos(a) I - i sin(a) P` | `host_pf.apply_node` |
| Periodic Strang bound | [Childs et al. (2021)](https://doi.org/10.1103/PhysRevX.11.011020), specialized by NWQLib to matching-operator commutators | Proposition 10, Eq. (121), with the factors in circuit order (potential, even matching, odd matching), [Proposition 36](../mathematics.md#r36) | `periodic.select_periodic_parameters` |
| Periodic Strang step count from `Trotter.synthesis_tol` | Smallest-r rule of [Childs et al. (2021)](https://doi.org/10.1103/PhysRevX.11.011020), applied by NWQLib to the weighted periodic bound | Sec. V B, `r = ceil(sqrt(ceil(B/eps)))` in exact rational arithmetic | `periodic.select_periodic_parameters`, `subroutines/trotterization/error_budget._smallest_step_count` |
| Parts $L$ and $H$ of a compact $A$ and their structural bounds, signed PSD shift without an eigensolve | NWQLib | `A = L + iH`, lower bound of $L$ from Pauli, band or stated encoding bounds, a stated `dissipative_lower_bound` or a `computed_lower_bound` of a built input, [constant-source preparation](lchs_derivations.md#source-preparation) | `operators/cartesian.cartesian_access`, `operators/cartesian._with_declared_lower`, `operators/cartesian.scalar_compensation`, `selection.compact_common`, `problems/oscillators._stored_lower_bound` |
| Sampling radius and shots against the recovery factor, and the fixed-shot consequence of a route | [Hoeffding (1963)](https://doi.org/10.1080/01621459.1963.10500830), Theorem 2, applied by NWQLib | [Stated lower bound and sampling](lchs_derivations.md#stated-lower-bound) | `analysis.sufficient_counts`, `coherent_selection._fixed_shot_consequence`, `quantum._fixed_shot_precision`, `primary_records.LCHSReconstruction._fixed_shot_line` |
| Node address maps, completions and normalizations | NWQLib, with the comparator mechanism of [Low and Somma (2025)](https://arxiv.org/abs/2508.19238v2), Lemma 18 | [Node encodings](lchs_derivations.md#node-encodings) | `subroutines/block_encoding/nodes.uniform_node_recipes`, `subroutines/block_encoding/nodes.build_uniform_node_query` |
| Joint generator of the QSP SELECT | [Pocrnic et al. (2025)](https://arxiv.org/abs/2506.20760v2), adapted to separate $L$ and $H$ encodings | Section IV, Eqs. (61)-(65), and [Joint generators](lchs_derivations.md#joint-generators) for the error relations | `subroutines/block_encoding/joint.plan_joint_generator`, `subroutines/block_encoding/joint.plan_single_a_generator` |
| Source elapsed times in the generator diagonals, factorized coefficient state and recovery | NWQLib | time factors `q_a = t_a / T_e` on the application register, [constant-source preparation](lchs_derivations.md#source-preparation) | `subroutines/block_encoding/joint.plan_joint_generator`, `subroutines/block_encoding/source_prep.plan_factorized_source_preparation` |
| Analytic kernel preparation | [Low and Somma (2025)](https://arxiv.org/abs/2508.19238v2), Lemmas 18–19, and [Brassard et al. (2002)](https://arxiv.org/abs/quant-ph/0005055v1), Sec. 2.1, with NWQLib's finite parameters and component relations | [Analytic Low–Somma preparation](lchs_derivations.md#analytic-preparation) | `subroutines/block_encoding/analytic_prep.prepare_analytic_kernel`, `subroutines/block_encoding/analytic_prep.build_analytic_kernel_query` |
| Phase targets of the shared routes | NWQLib | [`(A - tail)/(2 s)` raw and `(Phi_{1/2}^{-1}(A) - tail)/(2 s)` amplified](lchs_evolution.md#shared-route-phase-target) | `coherent_selection._phi_half_inverse` |
| Route choice by CX count before any phase synthesis, and preparation of the chosen route only | NWQLib, derivation in the module docstring | CX counts of shared QSVT and the qubitized walk | `coherent_selection.select_coherent_route`, `coherent_selection.prepare_selected_coherent_route`, `subroutines/qsp/evolution._shared_census`, `subroutines/qsp/evolution._qubitized_census` |
| Automatic kernel and grid choice | NWQLib, an engineering list of at most 12 pairs | none | `quantum.choose_provider` |
| Apel–Berntson kernel and tanh–sinh rule | [Apel and Berntson (2026)](https://arxiv.org/abs/2610.03669v1) (preprint) | Theorem 4 and Proposition 10 for the fixed-radius kernel, Theorem 6 for the default radius, Theorem 8 for the rule's error and Corollary 9 for its coefficient mass at that radius. [Supplied-radius conditions](lchs_derivations.md#apel-berntson-sources) | `providers.apel_berntson_kernel`, `providers._build_tanh_sinh` |
| Extra radius of the automatic choice | NWQLib, a heuristic proposal | [Stationary equations](lchs_derivations.md#apel-berntson-radius) | `providers.kk6_radius` |
| Shots of an accuracy request | Hoeffding's inequality, inverted by NWQLib | `N = max(1, ceil(2 Gamma**4 A**2 log(2G/delta)/epsilon**2))` per setting of a quadratic form, when each setting returns at least N independent shots | `selection.accuracy_shots`, `analysis.sufficient_counts` |
| Sampled branch pairs and their signed scores | [An et al. (2023)](https://doi.org/10.1103/PhysRevLett.131.150603) and [Chakraborty (2024)](https://arxiv.org/abs/2302.13555v4) | [An et al. (2023)](https://doi.org/10.1103/PhysRevLett.131.150603), [arXiv:2303.01029v2](https://arxiv.org/abs/2303.01029v2), Supplement IV, and [Chakraborty (2024)](https://arxiv.org/abs/2302.13555v4), Sec. 3.2, with [the integer-law scores](lchs_derivations.md#sampled-scores) | `sampled_rows.pair_laws`, `sampled_rows.draw_pair_rows`, `sampled_moments.row_scores` |
| Integer sampling laws `count/2**52` | NWQLib | exact rational probabilities of the drawn law | `sampled_rows.integer_categorical` |
| Covering radius of the row means and the bias bound | Hoeffding's inequality, with the deterministic bias by NWQLib | radius of $B$ independent row means plus the bias, [rows, variance and confidence](lchs_derivations.md#sampled-confidence), [bias relations](lchs_derivations.md#sampled-bias) | `sampled_moments.hoeffding_radius`, `sampled_moments.pair_confidence` |
| Richardson, paired Taylor-series compensation and multi-product recipes | [Watson and Watkins (2024)](https://arxiv.org/abs/2408.14385v2), Sec. 5, [Zeng et al. (2025)](https://arxiv.org/abs/2212.04566v2), Sec. IV.2, and [Bark et al. (2026)](https://arxiv.org/abs/2607.12225v1), Sec. IV | [Finite recipes](lchs_derivations.md#sampled-recipes) | `sampled_recipes.select_richardson`, `sampled_recipes.select_ptsc`, `sampled_recipes.select_mpf` |
| Finite phase bank of sampled branch pairs with `qsp_block_encoding` | NWQLib, derivation in the module docstrings | paired-shell members, common recovery, actual-law mean error, [conditional member factorization](lchs_derivations.md#sampled-recipes) | `sampled_qsp_bank.plan_sampled_qsp_bank`, `sampled_qsp.forecast_qsp` |
| Rows of an accuracy request and their early check | Hoeffding's inequality, inverted by NWQLib | `B = max(1, ceil(2 (H/epsilon)**2 log(2/delta)))` | `sampled_plan._sufficient_rows`, `sampled_plan.sampled_accuracy_shots` |
| Exact synthesis of a dense branch before its address controls | Two-qubit KAK and block-ZXZ Shannon decompositions, with the sources in the [exact dense synthesis source map](../development/dense_synthesis.md#source-map) | See that map | `subroutines/qiskit_compat.controlled`, `subroutines/_dense_synthesis.dense_unitary_circuit` |
| CX formula of the controlled dense branches | NWQLib, from that synthesis's gate count and Qiskit 2.6.0's `add_control` | `_dense_synthesis.py` recursion and Qiskit 2.6.0 `qiskit/circuit/_add_control.py::apply_basic_controlled_gate`, derivation in the docstring | `native.dense_branch_select_cx` |
| Constant-source closed-form reference | [An et al. (2026)](https://arxiv.org/abs/2312.03916v2), integrated by NWQLib for constant $A$ | Eq. (2): `exp(-AT)u0 + (integral_0^T exp(-As) ds) b`, which is `A^{-1}(I - exp(-AT))b` for invertible $A$, evaluated as `expm([[-AT, bT], [0, 0]])` | `references.closed_form_reference` |
| Matrix exponential of the `expm` and `closed_form` references | [Al-Mohy and Higham (2009)](https://doi.org/10.1137/09074721X) | Algorithm 5.1, and Code Fragment 2.1 for triangular input | `references._exponential` |
| Propagation of the component errors to the requested output | NWQLib | Norm inequalities and sharp projector trace-norm bridge in [Proposition 30](../mathematics.md#r30) | `solution_error_budget.propagate_physical_error` |

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Al-Mohy, A. H., & Higham, N. J. (2009). A new scaling and squaring algorithm for the matrix exponential. SIAM Journal on Matrix Analysis and Applications, 31(3), 970–989. [doi:10.1137/09074721X](https://doi.org/10.1137/09074721X)
- An, D., Childs, A. M., & Lin, L. (2026). Quantum algorithm for linear non-unitary dynamics with near-optimal dependence on all parameters. Communications in Mathematical Physics, 407(1), 19. [arXiv:2312.03916v2](https://arxiv.org/abs/2312.03916v2)
- An, D., Liu, J.-P., & Lin, L. (2023). Linear combination of Hamiltonian simulation for nonunitary dynamics with optimal state preparation cost. Physical Review Letters, 131(15), 150603. [doi:10.1103/PhysRevLett.131.150603](https://doi.org/10.1103/PhysRevLett.131.150603) [arXiv:2303.01029v2](https://arxiv.org/abs/2303.01029v2)
- Anderson, E., Bai, Z., Bischof, C., Blackford, L. S., Demmel, J., Dongarra, J., Du Croz, J., Greenbaum, A., Hammarling, S., McKenney, A., & Sorensen, D. (1999). LAPACK Users' Guide (3rd ed.). Society for Industrial and Applied Mathematics. [doi:10.1137/1.9780898719604](https://doi.org/10.1137/1.9780898719604)
- Apel, H., & Berntson, B. K. (2026). Optimal kernel functions for linear combination of Hamiltonian simulation. [arXiv:2610.03669v1](https://arxiv.org/abs/2610.03669v1)
- Bark, C. B., Lee, S., Ahn, K. J., Cheon, S., Park, M. J., & Kim, Y. (2026). Constant-Depth Multi-Product Formula for Trotter Error Mitigation in Near-Term Digital Quantum Simulation. [arXiv:2607.12225v1](https://arxiv.org/abs/2607.12225v1)
- Brassard, G., Høyer, P., Mosca, M., & Tapp, A. (2002). Quantum Amplitude Amplification and Estimation. In S. J. Lomonaco, Jr. (Ed.), Quantum Computation and Quantum Information, Contemporary Mathematics, 305, 53–74. [arXiv:quant-ph/0005055v1](https://arxiv.org/abs/quant-ph/0005055v1) [doi:10.1090/conm/305/05215](https://doi.org/10.1090/conm/305/05215)
- Chakraborty, S. (2024). Implementing any Linear Combination of Unitaries on Intermediate-term Quantum Computers. Quantum, 8, 1496. [arXiv:2302.13555v4](https://arxiv.org/abs/2302.13555v4) [doi:10.22331/q-2024-10-10-1496](https://doi.org/10.22331/q-2024-10-10-1496)
- Childs, A. M., Su, Y., Tran, M. C., Wiebe, N., & Zhu, S. (2021). Theory of Trotter error with commutator scaling. Physical Review X, 11, 011020. [doi:10.1103/PhysRevX.11.011020](https://doi.org/10.1103/PhysRevX.11.011020) [arXiv:1912.08854v3](https://arxiv.org/abs/1912.08854v3)
- Higham, N. J. (2002). Accuracy and Stability of Numerical Algorithms (2nd ed.). SIAM. [doi:10.1137/1.9780898718027](https://doi.org/10.1137/1.9780898718027)
- Hoeffding, W. (1963). Probability Inequalities for Sums of Bounded Random Variables. Journal of the American Statistical Association, 58(301), 13–30. [doi:10.1080/01621459.1963.10500830](https://doi.org/10.1080/01621459.1963.10500830)
- Low, G. H., & Somma, R. D. (2025). Optimal quantum simulation of linear non-unitary dynamics. [arXiv:2508.19238v2](https://arxiv.org/abs/2508.19238v2)
- Pocrnic, M., Johnson, P. D., Katabarwa, A., & Wiebe, N. (2025). Constant-Factor Improvements in Quantum Algorithms for Linear Differential Equations. [arXiv:2506.20760v2](https://arxiv.org/abs/2506.20760v2)
- Trefethen, L. N. (2013). Approximation Theory and Approximation Practice. SIAM. [ISBN 978-1-61197-239-9](https://people.maths.ox.ac.uk/trefethen/ATAP/).
- Watson, J. D., & Watkins, J. (2024). Exponentially Reduced Circuit Depths Using Trotter Error Mitigation. [arXiv:2408.14385v2](https://arxiv.org/abs/2408.14385v2)
- Zeng, P., Sun, J., Jiang, L., & Zhao, Q. (2025). Simple and high-precision Hamiltonian simulation by compensating Trotter error with linear combination of unitary operations. PRX Quantum, 6(1), 010359. [arXiv:2212.04566v2](https://arxiv.org/abs/2212.04566v2) [doi:10.1103/PRXQuantum.6.010359](https://doi.org/10.1103/PRXQuantum.6.010359)
