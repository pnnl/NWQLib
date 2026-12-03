# QLS

<a id="quantum-linear-systems"></a>QLS (quantum linear system solver) approximates the solution $x=A^{-1}b$ of a linear system by quantum singular value transformation (QSVT) of the block-encoded matrix $A/\alpha$. The default solver `qsvt_inverse` applies an odd polynomial $P$ that approximates the inverse on the polynomial domain,

```math
\bigl|\kappa_{\mathrm{poly}}\,z\,P(z)-1\bigr|\le\epsilon_{\mathrm{inv}}\quad\text{for }1/\kappa_{\mathrm{poly}}\le|z|\le1,
```

and rescales the result to the physical solution ([Gilyén et al. (2019)](https://arxiv.org/abs/1806.01838v1), Theorem 17 and Corollary 18). The physical solution is the solution in the problem's own scale and units. The polynomial is the relative minimax approximation built in closed form from a Chebyshev polynomial. Its degree is the smallest odd degree that meets the tolerance, unless the numerical check of its stored coefficients needs a larger degree ([Inverse polynomial accuracy](#inverse-polynomial-accuracy)). Two shortcut solvers return only the solution direction, following [Dalzell (2024)](https://arxiv.org/abs/2406.12086v2).

`LinearSystem(A=A, b=b)` describes the original equation $Ax=b$. `solve(problem, method=QLS())` runs `qsvt_inverse` on the local Aer simulator and returns the physical `result.x` in the original coordinates, including scale and phase. `QLS()` uses `epsilon_inv=0.01` as the residual tolerance of its inverse polynomial. `phase_tol` separately limits the error of the quantum signal processing (QSP) phases that implement that polynomial ([Error components](#error-budget)). Neither tolerance bounds the total physical error. For the time evolution of a linear ODE, use [LCHS](lchs.md) (linear combination of Hamiltonian simulation).

## Solve a linear system {#solve-a-linear-system}

```python
from nwqlib import LinearSystem, solve
from nwqlib.algorithms.qls import QLS

problem = LinearSystem(A=[[1.1, .1], [.1, .9]], b=[1., .25])
result = solve(problem, method=QLS(), seed=7)
print(result)
x = result.x
```

```text
Physical solution: [0.89730923-3.6260524e-16j, 0.18153095-7.2521048e-17j]; shape=(2,), physical, phase=physical
Array acquisition: quantum circuit
QLS solver: qsvt_inverse; selected finite polynomial model
Inverse polynomial: target epsilon_inv=0.01; numerical check value 0.00566
Phase synthesis: residual 0.000208 (numerical estimate, no arithmetic enclosure) against target 0.000691; polynomial_kappa=1.32943, rescale=1.08818
Relative inverse error relation, given the spectral assumption: at most 0.00566 + 0.0003/||y||, ||y|| in [1, 1.32943], so at most 0.00596 (nominal worst case, not the error of this result); encoding, execution and sampling errors are not included
Method: qls; execution: quantum
first target: aer_statevector; data: 1/1 chunks used; 1 attempts
accuracy not assessed
```

The two eigenvalues are $1\pm\sqrt{2}/10$, and the exact solution is $(25/28, 5/28)\approx(0.892857, 0.178571)$. This small system exercises both eigenspaces and a non-unit physical solution norm. The computed vector approximates that solution, and `solve` runs no exact solve for comparison. Full amplitudes are a simulator output, not a hardware measurement. The output above was printed with Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1, Qiskit 2.6.0 and Aer 0.18.0 on macOS arm64.

The printed polynomial and phase lines are computed from values saved with the [Plan](../glossary.md#plan) and its [Run](../glossary.md#run) (one execution of a Plan) and are explained under [Error components](#error-budget).

Replace `A` and `b` to solve your own system. Select `execution="classical"` to evaluate the planned polynomial classically instead of running the quantum circuit.

The linear system notebook (`examples/qls_linear_system_intro.ipynb`) solves a discretized steady heat equation and reports its physical solution, condition number, polynomial degree, success probability and resources. It also estimates a quadratic form of the solution from finite shots, compares the Dalzell kernel shortcut for several norm guesses and shows how the requested accuracy sets the CX count.

The QLS scientific notebook (`examples/qls_scientific.ipynb`) builds a 15-coordinate history system from single-node D1Q3 collision. Running its cells performs one solve with the Dalzell kernel shortcut ([Dalzell (2024)](https://arxiv.org/abs/2406.12086v2)) on ten qubits. The notebook supplies the norm guess `t=4`, an estimate of the encoded solution norm made before the run (the norm itself is 4.18). It compares the computed unit direction with an Euler reference and a no-evolution baseline. The notebook is generated from `examples/generators/qls_scientific.py`. The example notebooks simulate at most 12 qubits.

## Inspect the plan before running {#inspect-the-plan-before-running}

```python
from nwqlib import plan, estimate

selected = plan(problem, method=QLS(), seed=7)
resources = estimate(selected)
print(selected.reconstruction.degree)
print(selected.reconstruction.alpha, selected.reconstruction.kappa_be)
```

```text
5
1.1414213562373097 1.3294313392598154
```

`plan(...)` returns a `Plan`, the chosen construction and its costs, computed before any circuit exists. Planning chooses the polynomial once, within the limits set by the fields of `QLS`. It also fixes the residual target of the QSP phases that implement the polynomial, in `selected.reconstruction.phase_recipe`. Planning computes no phases, runs no reference solve and builds or submits no circuit. `solve(selected)` runs that `Plan` without choosing again.

`alpha` is the encoding normalization, and `kappa_be` is that normalization divided by the smallest singular value of $A$ when that value is known.

`print(selected)` states the number of phases, here 6 for degree 5, and the target of their residual. It also evaluates the error relation of [Error components](#error-budget) at that target, on the condition that the synthesis meets it. A [Result](../glossary.md#result) prints the residual that the synthesis reached instead.

`prepare(selected).circuits` returns copies of the built Qiskit circuits for inspection. `prepare` builds the circuits, whereas `estimate` alone builds and compiles none.

### Phase synthesis in a Run {#phase-synthesis-in-a-run}

The first circuit preparation of a Run, by `prepare`, `submit` or `solve`, computes the QSP phases once and keeps them with the Run. It does so before any circuit is compiled, uploaded or submitted. The other measurement settings of that Run, and the same Run reopened with `load_run`, use those phases without computing them again. Another Run of the same `Plan` computes its own. Calls to `plan`, `estimate`, `compare` and `print`, saving a Plan and reopening a Run that has prepared nothing compute no phases.

The [preparation record](../glossary.md#preparation-record) of each circuit names the phases its angles came from. The Result copies that name to `result.phase_record` and their residual $\delta$ to `result.phase_error`. If the Run's data no longer hold the record that its circuits name, `result.phase_error` is `None` and `print(result)` names the missing record. The phase term of `QLSVerification` is then unknown, and no phases are computed again. A standalone [`lower_qiskit`](../blocks.md) call computes phases for that call only.

A phase synthesis that misses its residual target raises `ValueError` from the preparation, and one stopped by the `max_bytes` of the [Method](../glossary.md#method) raises `ResourceLimitError`. Both errors report the transform lengths that were tried and point to `QLS(phase_tol=...)`. They occur before any circuit reaches a backend and leave the `Plan` unchanged. `compare` plans every applicable row without computing phases, so such a refusal appears only when that row is solved.

A Run saves its phases together with the record of the first preparation that uses them, before any submission. Interrupted and later preparations then behave as follows:

- When an interruption stops that first preparation before its record is saved, the reopened Run holds no phases. `run.resume()` refuses to continue, and `run.resume(rebuild_preparations=True)` computes the phases again and builds the circuit with them.
- When a later setting is rebuilt in a Run that has already saved its phases, the rebuild reads those phases and computes none ([Rebuild an interrupted preparation](../run_archives.md#rebuild-an-interrupted-preparation)).
- If saved phases that a preparation record names cannot be read again, for example because the Run has no folder, the next preparation is refused before its circuit is built.

A Result contains its `Plan` and the data of its run. `result.save(path)` saves the plan and the observations, `load_result(path)` restores them, and `result.analyze()` analyzes those observations again. Saving the Run or the Result keeps the phases, and loading either computes none. Loading runs no QSP phase synthesis, eigendecomposition, polynomial construction or reference solve.

For a quantum QLS Result, `recipe = result.plan.reconstruction.phase_recipe` identifies the polynomial and synthesis convention. The corresponding `QLSPhaseRecord`, available also after `load_result`, is `result.data.method_context["qls_phases"][recipe.content_id]`. Its `phases` are the synthesized Wx angles in radians ([Sources and code map](#sources-and-code-map)). The circuit converts them to reflection-form rotation angles. For the achieved residual alone, use `result.phase_error`.

## Inputs, scale and padding

`block_encoding` selects one explicit encoding family, `"pauli_lcu"`, `"multiplexed_pauli"`, `"banded"` or `"dense_dilation"`, which the input must support. With the default `"auto"`, QLS chooses the family from the form of $A$, as [Accepted forms of the matrix](#accepted-forms-of-the-matrix) describes. See the [QLS API](../api/algorithms/qls.md) for the solver and work-limit fields.

| Input or option | Size | Limit used for this row |
| --- | --- | --- |
| Dense $A$ whose query is a controlled dense dilation (the Hermitian dilation of a non-Hermitian inverse, and both shortcuts) | At most 64 padded coordinates with the explicit work cap of the last column | `max_work=1_000_000_000`, which counts the exact synthesis of the dilation |
| Quantum execution on the local simulator | Limited by simulator memory | `simulator_memory_mb=None` (physical memory) |
| Periodic stencil $A$ with a product-state $b$ | `plan` and `estimate` at $2^{40}$ unknowns, 44 qubits ([example](#plan-and-estimate-beyond-simulation)) | represented compactly, with no dense arrays |

`max_work` defaults to `None` (no work cap), and `max_bytes` to `None`, the physical memory of the computer. `max_work` counts operations, in [work units](../glossary.md#work-units), and `max_bytes` counts the bytes of the arrays held at the same time. Neither bounds elapsed time or process memory (RSS).

When set, `max_work` limits each planning stage separately, so no stage counts the work of another. [Planning limits](#planning-limits) gives the work each stage counts. The stages include:

- spectral selection, which computes the extreme singular values (the singular endpoints) that set `alpha` and `kappa_be`
- dense completion, which completes $A/\alpha$ to the unitary of the dense dilation
- encoding construction
- the grouping of Pauli terms for sampled readout.

`prepare` also compares `max_bytes` with an estimate of the circuit's memory before building the circuit, so `plan` and `estimate` stay available for a circuit too large to build ([Circuit memory estimate](#circuit-memory-estimate)).

### Accepted forms of the matrix

QLS accepts these forms of $A$:

- **Dense array.** QLS uses the dense block-encoding constructor that planning chooses. The automatic choice selects among banded, Pauli and dense encodings, each with its own normalization and cost meaning. The conversion of a dense $A$ to Pauli terms may use a numerical routine of the installed Qiskit version.
- **Pauli operator.** QLS computes no singular values of a Pauli $A$, so it needs `QLS(kappa=K)` with $K\ge\alpha/\sigma_{\min}(A)$, where $\alpha$ is the Pauli coefficient one-norm. Classical execution needs the dense matrix. To run a Pauli $A$ classically, pass its dense matrix (for a Qiskit `SparsePauliOp`, `A.to_matrix()`), which must fit within `max_bytes`.
- **Supplied encoding.** Pass a `SelectedBlock` block encoding of the original $A$, with its declared operator, as `QLS(encoding=...)`. Its projected block $B$ must satisfy $\lVert A-\alpha B\rVert\le\epsilon_{\mathrm{enc}}$, where $\epsilon_{\mathrm{enc}}$ is the error bound of the encoding in the units of $A$. This relation is an assumption you supply, and QLS does not test it against a dense matrix. QLS computes no singular values of a non-dense $A$ with a supplied encoding, so it also needs `QLS(kappa=K)` with $K\ge\alpha/\sigma_{\min}(A)$, where $\alpha$ is the normalization of the supplied encoding.
- **Compact periodic stencil.** See [Compact periodic stencil](#compact-periodic-stencil).
- **Sparse matrix.** QLS has no CSR or CSC construction. A SciPy sparse $A$ whose dense copy fits in memory can be passed as `A.toarray()`, and the dense construction then applies the Method's `max_bytes` and `max_work` limits to it. Otherwise quantum QLS needs Pauli access, the compact periodic stencil or a supplied encoding.

Automatic dense-to-Pauli decomposition keeps every nonzero coefficient. Automatic circulant detection accepts differences within its roundoff window and includes their residual in the encoding error bound. Tiny terms can increase the displayed term count or change the chosen encoding and cost.

### Normalization and physical recovery

The encoded inverse-gap parameter `kappa_be` is the ratio $\alpha/\sigma_{\min}(A)$ or an accepted user bound $K$ on that ratio, where $\alpha$ is the encoding normalization and $\sigma_{\min}(A)$ the smallest singular value of the original matrix. It differs from the original condition number $\sigma_{\max}(A)/\sigma_{\min}(A)$, where $\sigma_{\max}(A)$ is the largest singular value, whenever the encoding normalization or the supplied bound makes `kappa_be` larger.

| Field | Meaning |
| --- | --- |
| `alpha` | Normalization of the chosen encoding |
| `kappa_be` | Encoded inverse-gap parameter, computed as $\max(1,\alpha/\sigma_{\min}(A))$ for automatic dense spectral selection, or the accepted user bound. Compact periodic selection uses the analytic endpoints described under [Compact periodic stencil](#compact-periodic-stencil). |
| `condition_number` | Original $\sigma_{\max}/\sigma_{\min}$ |
| `polynomial_kappa` | Separate polynomial domain parameter, at least 1.01 |

None of `alpha`, `kappa_be` and `condition_number` includes the polynomial-domain floor. For a perfectly conditioned matrix, `condition_number` is 1. If the encoding is normalized by $\sigma_{\max}(A)$ and the computed inverse gap is 1, the polynomial uses the floor of 1.01. A larger encoding normalization or supplied gap bound can increase `polynomial_kappa` even for this matrix. Physical recovery uses the polynomial's own parameter:

```math
 x_{\mathrm{selected}}=
 \|b\|\frac{\kappa_{\mathrm{poly}}s}{\alpha}
 \Bigl(\frac{P}{s}\Bigr)(A/\alpha)\frac{b}{\|b\|}.
```

Here $x_{\mathrm{selected}}$ is the recovered physical solution, $P$ is the inverse polynomial and $s$ the positive rescale chosen to put $P/s$ within the QSP amplitude bound $\lvert P(z)/s\rvert\le1$ for every $z\in[-1,1]$. Planning sets $s=(1+10^{-3})B_P$, where $B_P$ is the Chebyshev norming bound on $\sup_{z\in[-1,1]}|P(z)|$. This rescale gives a strict interior margin in exact arithmetic ([Martyn et al. (2021)](https://arxiv.org/abs/2105.02859v5), App. A.1, Theorem 10, condition (iii)). The bound $B_P$ is evaluated in binary64, not interval arithmetic.

For Hermitian $A$, the success branch of the circuit, or of the classical model, carries $(P/s)(A/\alpha)b/\lVert b\rVert$. General input uses the lower block of the Hermitian-dilation action described under [Padding and the Hermitian dilation](#padding-and-the-hermitian-dilation). In both cases, recovery multiplies that computed vector by $\lVert b\rVert\kappa_{\mathrm{poly}}s/\alpha$.

QLS composes these scale factors as binary mantissas and exponents. Overflow or loss of nonzero components makes the affected physical quantity unavailable. A valid unit direction can remain available independently.

`alpha` and the encoded inverse-gap parameter `kappa_be` describe the same operator in the classical polynomial model and in the quantum query. In both, the squared norm of the success branch is a probability, and the physical scale of the solution is applied separately.

### Checks against the computed singular endpoints

When the original singular endpoints are computed, their comparisons with the chosen `alpha` and `kappa` allow a relative numerical window of `1e-12`, with no absolute floor. This window prevents roundoff at a unitary endpoint from rejecting `alpha=1`. It is not a proven spectral enclosure or an added physical-error budget. The plan records both the computed endpoints and the chosen normalization. Automatic `kappa` is at least one, its mathematical minimum.

Two inputs are rejected with `ApplicabilityError`:

- an assumed `alpha` or `kappa` that lies below the value the computed endpoints require by more than this window
- a matrix whose computed smallest singular value is zero.

When planning computes those endpoints, `compare` gives that Method a row with the reason. Classical execution with both `alpha` and `kappa` supplied compares them at evaluation instead ([Spectral data and classical evaluation](#spectral-data-and-classical-evaluation)), so `compare` gives it a row with a Plan and `solve` raises this error.

### Padding and the Hermitian dilation

General or non-power-of-two dense $A$ uses the dense dilation with explicit normalization. For quantum execution, planning computes the full SVD of the original $A$ once and keeps its left singular vectors and its conjugate-transposed right singular vectors. It pads $A$ with the known positive block $\alpha I$, and $b$ gets zero entries in the added (dummy) coordinates. Dense completion appends the analytically known singular vectors of the dummy block to that SVD, so QLS neither decomposes the padded matrix nor solves a padded reference system to obtain a scale. The output excludes all dummy coordinates. A system of dimension 1 is padded in the same way.

QLS treats $A$ as Hermitian only when its supplied entries satisfy $A=A^\dagger$ exactly. A matrix that is Hermitian only up to rounding is treated as general input. For a general inverse, QLS forms

```math
 H=\begin{pmatrix}0&A\\A^\dagger&0\end{pmatrix},\qquad
 b_H=(b,0),
```

and takes the second half after the polynomial action. The dummy padding and this embedding leave the supplied `LinearSystem` unchanged.

### Compact periodic stencil

A compact periodic stencil $A=mI+\nu(2I-S-S^\dagger)$ requires positive mass and zero `potential`. Here $m$ is the mass, $\nu\ge0$ is the diffusion coefficient, $I$ is the identity and $S$ is the cyclic shift on the periodic grid. For one qubit, the banded encoding merges the wrapped edges.

The original endpoints stay $m$ and $m+4\nu$. Exact rational arithmetic bounds outward the rounding of the binary64 coefficients and normalization of the encoding ([Proposition 20](../mathematics.md#r20)), and `polynomial_kappa` also covers the rounded encoding gap. For inputs of large width (many qubits) described only by the stencil parameters, planning stays compact. Compact planning does not permit or claim simulation at those widths.

### Inverse polynomial accuracy {#inverse-polynomial-accuracy}

With $\kappa_{\mathrm{poly}}$ and $z$ as in the opening polynomial-domain condition, write $a=1/\kappa_{\mathrm{poly}}$ and $\beta=2\operatorname{artanh}a$. Among odd polynomials of degree $2m-1$, the smallest maximum of $\lvert\kappa_{\mathrm{poly}}zP(z)-1\rvert$ over $a\le\lvert z\rvert\le1$ is $\mu_m=\operatorname{sech}(m\beta)$, attained by

```math
P(z)=\frac{1-T_m\bigl(t(z^2)\bigr)/\cosh(m\beta)}{\kappa_{\mathrm{poly}}\,z},\qquad
t(u)=\frac{1+a^2-2u}{1-a^2},
```

whose residual alternates $m+1$ times with magnitude $\mu_m$. QLS takes the smallest $m$ with $\mu_m\le\epsilon_{\mathrm{inv}}$ and computes the Chebyshev coefficients of $P$ from its values at $2m$ Chebyshev zeros.

The table of stored coefficients defines a polynomial $\hat P$ that differs from $P$ by rounding. QLS evaluates the degree-$2m$ polynomial $E(z)=\kappa_{\mathrm{poly}}z\bigl(\hat P(z)-P(z)\bigr)$ at $8m+4$ Chebyshev zeros and multiplies their largest magnitude by the norming factor at degree $2m$ ([Norming factor](#norming-factor)). In exact arithmetic this product bounds $\max_{[-1,1]}\lvert E\rvert$, and $\lvert\kappa_{\mathrm{poly}}z\hat P(z)-1\rvert\le\mu_m+\max\lvert E\rvert$ on the domain. Evaluated in binary64, it gives the rounding term $F$ (`formation` in error messages), an estimate that can fall below $\max\lvert E\rvert$.

The residual check value of the table is $\mu_m+2F+R$, computed in binary64 as $(\mu_m+F)+(F+R)$, where the evaluation resolution $R$ is four machine epsilons times the bit length of $8m+4$. The second $F$ and $R$ allow for the error of the estimate. QLS compares the check value with $\epsilon_{\mathrm{inv}}$:

- When the check value is at most $\epsilon_{\mathrm{inv}}$, QLS uses the table.
- When the check value exceeds $\epsilon_{\mathrm{inv}}$, QLS builds one more table at the smallest larger $m$ with $\mu_m\le\epsilon_{\mathrm{inv}}-8F-R$, which leaves room for a rounding term up to four times the first. `polynomial.ideal_degree` then stays below the degree of the second table.
- When $\epsilon_{\mathrm{inv}}-8F-R$ is not positive, or the second table also fails the same check, QLS raises `ValueError`. The error reports the tolerance as unresolved and gives the check value and its terms.

Raising the degree lowers $\mu_m$ but not $F+R$, so such a refusal means that the binary64 check cannot decide the table for $\epsilon_{\mathrm{inv}}$, not that the tolerance is unattainable. `polynomial.residual_check_value` records the check value of the table that QLS uses. It has no arithmetic enclosure, so it is a numerical check of the table and not a bound on its residual.

For example, at $\kappa_{\mathrm{poly}}=1.01$ the degree-13 table has check value $6.9\times10^{-15}$, while an exact rational bound on its residual over the domain is $1.03\times10^{-15}$. The tolerance $3\times10^{-15}$ is therefore refused although this table meets it ([open work](../ROADMAP.md#qls-inverse-tolerances-below-the-check-value)).

The rounding term grows roughly in proportion to $\kappa_{\mathrm{poly}}$. A sweep covered 25 values of $\kappa_{\mathrm{poly}}$ from 1.01 to 3000 and 300 tolerances from $10^{-14}$ to 0.5. In every case that needed a second table, that table passed the check, and the refused tolerances were all below these values:

- $5.5\times10^{-14}$ for $\kappa_{\mathrm{poly}}\le10.4$
- $4.5\times10^{-13}$ for $\kappa_{\mathrm{poly}}\le107$
- $1.4\times10^{-11}$ up to 3000.

Near these limits the outcome depends on rounding, so a tolerance can pass while a slightly larger one is refused.

The polynomial minimizes the relative residual at its degree. It does not minimize the rescale, the success probability or the cost of the phase synthesis. Errors in the spectral assumptions and in the quantum phases remain separate from this polynomial residual.

Because the residual is relative, it bounds the error of the polynomial step in each spectral component of the solution. When every eigenvalue (or, through the dilation, singular value) of $A/\alpha$ lies in the polynomial domain, the transformed vector $v$ satisfies

```math
\lVert v-(\kappa_{\mathrm{poly}}A/\alpha)^{-1}b\rVert\le\epsilon_{\mathrm{inv}}\lVert(\kappa_{\mathrm{poly}}A/\alpha)^{-1}b\rVert.
```

For a general matrix, the polynomial step is the singular-value transform $VP(\Sigma)U^\dagger$ of $A/\alpha=U\Sigma V^\dagger$, not an ordinary evaluation of $P$ on a nonnormal matrix.

#### Norming factor

The norming factor depends on the grid nodes. Satz 2 of [Ehlich and Zeller (1964)](https://doi.org/10.1007/BF01111276), Eqs. (12)–(14), proves the factor `sec(pi*d/(2*N))` for a polynomial of degree $d$ sampled at $N$ Chebyshev zeros. The residual check and the rescale use that theorem ([Proposition 22](../mathematics.md#r22)). Satz 1 of [Ehlich and Zeller (1964)](https://doi.org/10.1007/BF01111276) treats an equidistant $x$ grid separately.

[Sünderhauf et al. (2025)](https://arxiv.org/abs/2507.15537v1), Eq. (25), states the Chebyshev factor for equidistant $x$ points, where it fails.

For example, at degree 20 and $N=500$, a linear program in the Chebyshev coefficients gives a polynomial with absolute value at most 1 at every point $x_j=-1+2j/499$. Its value at $x=.999$ is greater than 1.0254, while the claimed factor is less than 1.002. Converting the linear-program coefficients to exact rational numbers, dividing by their exact grid maximum and evaluating the Chebyshev recurrence at all 500 nodes and at .999 confirms this counterexample without relying on solver tolerances. Proposition 22 gives a shorter exact counterexample of degree one.

## Error components {#error-budget}

These questions have different answers:

| Question | Quantity | What answers it |
| --- | --- | --- |
| Does the polynomial meet its requested target? | `residual_check_value <= epsilon_inv` | Planning, with the numerical check of [Inverse polynomial accuracy](#inverse-polynomial-accuracy) |
| Do the phases implement the polynomial? | `result.phase_error <= phase_recipe.tolerance` | The phase synthesis at the first circuit preparation of a Run, by rebuilding the polynomial's coefficients from the phases |
| Does the measured discrepancy fit the polynomial and phase components? | $\text{raw}\le e+\kappa_{\rm poly}s\delta/\lVert y_{\rm ref}\rVert$ | The default `inverse_relative_error` comparison, described under [Explicit verification and evidence](#explicit-verification-and-evidence) |
| Is the measured discrepancy below a tolerance of your choice? | $\text{raw}\le\tau$ | `QLSVerification(relative_tolerance=tau)` |

None of these quantities bounds the total physical error. QLS forms no combined output-error bound, so `result.assess(absolute_tolerance=.01)` for the first example is INCONCLUSIVE, with the sources `algorithmic_approximation`, `floating_point` and `native_execution` unknown ([Check against a tolerance](../verification.md#check-against-a-tolerance)).

### Phase residual control

Write $k=\kappa_{\rm poly}$ and let $s$ be the rescale. With `phase_tol=None`, `qsvt_inverse` asks phase synthesis for the residual $\max(10^{-12},\,0.1\,\epsilon_{\rm inv}/(ks))$, and a shortcut solver asks for $10^{-12}$. A `phase_tol` you supply is used as given. It can be above or below the default, which also lowers or raises the memory and time of the phase synthesis. Classical execution has no phase synthesis, so the value has no effect on it. `epsilon_inv` sets the polynomial in every case, and the phase control does not change the polynomial or its degree.

The two components combine as follows. Write $A_0=A/\alpha$, $\hat b=b/\lVert b\rVert$ and $y=A_0^{-1}\hat b$, and suppose the relevant singular values lie in $[1/k,1]$. If $|kz P(z)-1|\le e_P$ for every scalar $z$ in that domain and the implemented transformation differs from $P/s$ by at most $\delta_P$ in operator norm, then the recovered vector $\tilde y$ obeys

```math
\frac{\lVert\tilde y-y\rVert}{\lVert y\rVert}\le e_P+\frac{ks\,\delta_P}{\lVert y\rVert},\qquad 1\le\lVert y\rVert\le k.
```

The first term follows by expanding the error of the polynomial step in the singular basis, and the second from the triangle inequality with recovery scale $ks$. When the default target is its second argument, the phase term is at most $0.1\,\epsilon_{\rm inv}$, because $\lVert y\rVert\ge1$. When the default target is $10^{-12}$, that statement does not hold, and `print(result)` gives the actual values.

This relation holds for genuine bounds $e_P$ and $\delta_P$. The library substitutes `residual_check_value` and `result.phase_error`, which have no arithmetic enclosure, so every printed combination is nominal. The worst case that `print(result)` shows takes $\lVert y\rVert=1$ and can exceed `epsilon_inv` for a valid computation. It leaves out encoding, execution and sampling errors, and it is not the error of the result.

A phase residual above its target raises `ValueError` at the first circuit preparation, with the transform lengths that were tried. `QLS(phase_tol=...)` chooses another target ([Phase synthesis in a Run](#phase-synthesis-in-a-run)). The Plan keeps the target, and the Run and a saved Result keep the phases, their residual and the transform lengths.

### Components of the first example

The following code continues the first example:

```python
from nwqlib.algorithms.qls import QLSVerification

reconstruction = result.plan.reconstruction
print(reconstruction.polynomial.residual_check_value, result.phase_error)
receipt, facts = result.verify(
    checks=QLSVerification(comparisons=("inverse_relative_error",)))
for item in receipt.applications[0].facts:
    print(item.fact.quantity, item.fact.value.value)
```

```text
0.0056568089950258076 0.00020768540253277012
reference.inverse_relative_error.raw_relative_error 0.0058712600057108134
reference.inverse_relative_error.method_allowance 0.00595479177095633
reference.inverse_relative_error 0.9859723448848486
```

The first line gives the residual check value of the chosen polynomial and the phase residual $\delta$. `method_allowance` is the sum of the polynomial and phase components defined under [Explicit verification and evidence](#explicit-verification-and-evidence), and the last line is the measured discrepancy divided by it. The output above was printed with Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1, Qiskit 2.6.0 and Aer 0.18.0 on an Apple M3 Max (macOS arm64), after the quantum solve of the first example on the default local Aer statevector.

The ratio on the last line is close to one here because the two eigenvalues of $A/\alpha$ are the two endpoints of the polynomial domain, where the minimax residual reaches its largest magnitude. For every $b$ the polynomial then contributes its full residual, so the measured discrepancy is close to the check value plus part of the phase term.

| Quantity | Value | How it is obtained |
| --- | --- | --- |
| Inverse polynomial | Odd relative minimax polynomial of degree 5, solver `qsvt_inverse` | Default `QLS()` |
| Encoding normalization $\alpha$ | 1.14142 | Normalization of the dense encoding chosen at planning |
| Encoded inverse-gap parameter `kappa_be` and polynomial domain `polynomial_kappa` | 1.32943 and 1.32943 | $\alpha/\sigma_{\min}(A)$, from the singular values of $A$ at planning |
| Residual tolerance `epsilon_inv` | 0.01 | Default |
| Residual check value of the chosen polynomial, `residual_check_value` | 0.00565681 | $\mu_m+2F+R$ of [Inverse polynomial accuracy](#inverse-polynomial-accuracy), a binary64 check of $\lvert\kappa_{\rm poly}zP(z)-1\rvert$ for $1/\kappa_{\rm poly}\le\lvert z\rvert\le1$ that planning compared with `epsilon_inv` |
| Phase target, `phase_recipe.tolerance` | 0.000691 | $\max(10^{-12},0.1\,\epsilon_{\rm inv}/(\kappa_{\rm poly}s))$ with rescale $s=1.08818$, fixed at planning |
| Phase residual $\delta$, `result.phase_error` | 0.000208 | Coefficient one-norm of the polynomial rebuilt from the QSP phases minus $P/s$, a numerical estimate recorded with the phases at the first circuit preparation |
| Allowance of the polynomial and phase components, `method_allowance` | 0.00595479 | $e+\kappa_{\rm poly}s\delta/\lVert y_{\rm ref}\rVert$, with $e$ the residual check value, $s$ the rescale and $y_{\rm ref}=(A/\alpha)^{-1}b/\lVert b\rVert$. It is a nominal value that assumes every eigenvalue of $A/\alpha$, or every singular value for a non-Hermitian $A$, lies in the polynomial domain |
| Measured relative discrepancy, `raw_relative_error` | 0.00587126 | $\lVert x-A^{-1}b\rVert/\lVert A^{-1}b\rVert$ against the dense solve of `QLSVerification`, with $A^{-1}b=(25/28,5/28)$. It also contains the rounding in the simulated circuit and the reference, which the allowance leaves out |
| Error sources `algorithmic_approximation`, `floating_point` and `native_execution` | Unknown | Listed by the Result, with no combined output-error bound |

### Effect of the residual tolerance

A smaller `epsilon_inv` raises the degree and the CX count and lowers the default phase target. For the periodic stencil of [Plan and estimate beyond simulation](#plan-and-estimate-beyond-simulation) with `q = 40` (44 qubits), planning and resource estimation give:

| `epsilon_inv` | Degree | Residual check value of the polynomial | Phase target | CX estimate per attempt |
| --- | --- | --- | --- | --- |
| 0.1 | 15 | 0.0779183 | 0.00216 | 51,329 |
| 0.01 | 27 | 0.00685089 | 0.000175 | 92,381 |
| 0.001 | 37 | 0.000902186 | 1.53e-5 | 126,591 |
| 0.0001 | 49 | 0.0000792043 | 1.35e-6 | 167,643 |

At `q = 10` and `q = 20` the degree, the check value and the phase target are the same, and only the qubit and CX counts change. The phase residual $\delta$ exists only after a Run prepares a circuit, which these 44-qubit plans are not meant for. The CX estimates use Qiskit 2.6.0's multi-controlled X counts, so another Qiskit version can give other counts.

`python docs/scripts/error_budget_figures.py --qls` prints the values of [Error components](#error-budget). The option `--qls` is needed because the script's ordinary invocation runs only the LCHS calculation.

### Larger conditioning

The following table follows the default target to large polynomial degree. Its rows are finite observations, each from one plan with its phase synthesis and an independent high-precision evaluation at five spectral modes. They are not a uniform or total bound.

| Problem | Degree | `polynomial_kappa` | Check value | Phase target | Phase residual | Largest recovered residual at five modes |
| --- | --- | --- | --- | --- | --- | --- |
| `A = tridiag(-1, 2, -1)` with $N=256$, $b$ all ones | 354,581 | 66,922 | 0.00999908 | 1.34e-8 | 3.16e-12 | 0.00999892 |
| `PeriodicStencil(40, mass=1e-5, diffusion=.25)`, Linux arm64 virtual machine | 529,843 | 100,001 | 0.00999937 | 8.96e-9 | 1.68e-9 | 0.00999905 |

The saved polynomial and phases were evaluated at 60 digits at those modes, with no circuit, full solution vector or second phase synthesis. Both rows used Python 3.12.14, NumPy 2.5.2 and SciPy 1.18.1. These historical runs synthesized phases during planning. In the current quantum workflow, planning sets the polynomial and phase target. The first circuit preparation that needs the phases synthesizes them.

The first plan and its phase synthesis took 142 s together on an Apple M3 Max with a process footprint of 4.6 GB. The second took 1887 s in the virtual machine with heavy paging, so that time says little about a computer with enough memory. At the highest mode of the second row, the relation $e_P+ks\delta_P/\lVert y\rVert$ evaluates to 0.0102, above `epsilon_inv`, which remains the target of the polynomial alone.

### Cost of planning and of the first preparation

`plan` and `estimate` compute the polynomial and no phases, so a Plan used only for its resource estimate does not pay for the phase synthesis. The first circuit preparation of a Run pays for it, and building the circuit from the phases then takes longer than computing them.

The following table uses `QLS()` and `seed=7` on the local Aer simulator, one process per row. The system has exact solution $(1,k)$ and is `LinearSystem(A=[[1, 0], [0, 1/k]], b=[1, 1])`.

| $k$ | Degree | `plan` | `estimate` | Phase synthesis | Circuit build | Submission | Peak memory after `estimate` | Peak memory after `prepare` | Peak memory after submission |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $10^2$ | 529 | 0.32 s | 0.009 s | 0.081 s | 0.60 s | 0.042 s | 0.14 GB | 0.21 GB | 0.22 GB |
| $10^3$ | 5,299 | 0.31 s | 0.009 s | 0.83 s | 4.9 s | 0.37 s | 0.15 GB | 0.58 GB | 0.69 GB |
| $10^4$ | 52,983 | 0.41 s | 0.010 s | 11.5 s | 52.5 s | 3.9 s | 0.27 GB | 4.38 GB | 4.95 GB |
| $10^5$ | 529,843 | 1.35 s | 0.009 s | Not run | Not run | Not run | 1.42 GB | Not run | Not run |

The memory is the high-water mark of the process (RSS) after each stage, in units of $10^9$ bytes. `max_bytes` bounds the arrays of each phase-synthesis attempt and not this memory. Each Run computed its phases once. The three solved rows reached these relative errors against $(1,k)$ and these phase residuals:

| $k$ | Relative error against $(1,k)$ | Phase residual | Phase target |
| --- | --- | --- | --- |
| $10^2$ | 0.009981 | $2.7\times10^{-9}$ | $9.0\times10^{-6}$ |
| $10^3$ | 0.009983 | $6.5\times10^{-8}$ | $9.0\times10^{-7}$ |
| $10^4$ | 0.009999 | $1.6\times10^{-11}$ | $9.0\times10^{-8}$ |

At $k=10^5$, with the same phase solver in a separate process, the synthesis for the default target was refused at `max_bytes=2_000_000_000` because the arrays of the next transform length needed 3.26 GB. With `phase_tol=1e-4` the synthesis took 160.2 s and 7.77 GB. With the [circuit memory estimate](#circuit-memory-estimate), `prepare` refuses the $k=10^5$ row on this computer before it computes the phases, because the estimate, about 47.0 GB, exceeds its physical memory.

These are finite observations on one input, with Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1, Qiskit 2.6.2 and Aer 0.18.2 on an Apple computer with 36 GB of memory and one thread, and they do not bound other inputs.

## Methods and outputs

For the shortcuts, let $B$ be $A/\alpha$ after input padding, let $\hat b$ be the corresponding normalized, zero-padded right-hand side, and let $e$ be the unit vector at the first added coordinate when this space is doubled. Then

```math
A_t=(B\oplus0)+ee^\dagger/t,\qquad
b'=((\hat b\oplus0)+e)/\sqrt2,\qquad
G_t=(I-b'b'^\dagger)A_t,
```

where $t$ is the encoded solution-norm estimate, the direct sums add a zero block of the same dimension and $I$ is the identity on the doubled space ([Dalzell (2024)](https://arxiv.org/abs/2406.12086v2), Eqs. (8)–(11) and App. A.6).

| Configuration | Action | Available output |
| --- | --- | --- |
| `QLS()` | Odd relative minimax inverse polynomial with the numerical check of its residual, applied by a QSVT circuit of phases, projectors and queries | Physical `Solution`, physical or unit `StateVector`, `NormSquared`, `QuadraticForm`, `NormalizedExpectation`, `Samples` |
| `QLS(solver="shortcut_native_svp", norm_estimate=t)` | Dalzell kernel reflection on the right singular vectors of $G_t$ | Unit `StateVector` modulo global phase, `NormalizedExpectation`, `Samples` |
| `QLS(solver="shortcut_dilation", norm_estimate=t)` | Even polynomial on the Hermitian dilation of $G_t$ | Same unit-only outputs |

### Unit direction from a shortcut

For the problem of the first example, an explicitly supplied `t=1.2` makes a valid request for the unit direction:

```python
from nwqlib import StateVector

shortcut = QLS(solver="shortcut_native_svp",
               norm_estimate=1.2)
direction = StateVector(normalization="unit",
                        global_phase="modulo_global_phase")
direction_result = solve(problem, method=shortcut, output=direction, seed=7)
print(direction_result)
```

```text
State vector: [0.9805597+6.093214e-15j, 0.19622099+6.1581375e-16j]; shape=(2,), unit, phase=modulo_global_phase; unit=1
Normalized direction; physical solution magnitude is not supplied by these amplitudes
Array acquisition: quantum circuit
QLS solver: shortcut_native_svp; selected finite polynomial model
Kernel-reflection polynomial: eta=0.00707; t=1.2
Phase synthesis: residual 1.23e-16 (numerical estimate, no arithmetic enclosure) against target 1e-12; polynomial_kappa=1.32943, rescale=1.00124
Unit-direction relation, given the spectral assumption: the phase synthesis adds at most 2.54e-16 relative to the selected polynomial, for ||y|| in [1, 1.32943] and t=1.2; the polynomial's own direction error is not included
shortcut supplies no physical reconstruction scale
Method: qls; execution: quantum
first target: aer_statevector; data: 1/1 chunks used; 1 attempts
accuracy not assessed
```

The exact unit direction is $(5,1)/\sqrt{26}\approx(0.980581,0.196116)$. That `t` is specific to this example and does not provide a physical solution magnitude.

<a id="shortcut-direction-relation"></a>The polynomial of a shortcut has `epsilon_inv` as $\sqrt2$ times the kernel-reflection parameter $\eta$, and its phase target defaults to $10^{-12}$ unless `phase_tol` is set. The printed unit-direction relation bounds only the effect of the phases on the direction. For an ideal selected vector $v$ of norm $m$ and a phase perturbation $\delta<m$, the two normalized vectors differ by at most $2\delta/m$. The success lower bound of [Dalzell (2024)](https://arxiv.org/abs/2406.12086v2), App. C, Theorem 1, gives

```math
m^2s^2\ge\Lambda=\sin^2(2\theta)\bigl((1-\eta)/(1+\eta)\bigr)^2
```

with $\theta=\arctan(\lVert y\rVert/t)$. As a function of $n=\lVert y\rVert$, $\sin^2(2\theta)=4t^2n^2/(t^2+n^2)^2$ rises and then falls, so its minimum over $[1,\kappa_{\rm poly}]$ lies at an endpoint. That minimum gives the printed term $2s\delta/\sqrt\Lambda$.

The printed term is conditional on the spectral assumption and the kernel-reflection relation, and the supplied $t$ is not treated as a proved solution norm. It leaves out the polynomial's own direction error, the numerical formation of the stored reflection table and execution, so it is not a bound on the total direction error. The `shortcut_direction` comparison is a separate numerical check against a reference.

### Norm estimates for the shortcuts

Shortcut methods need an explicit numeric `1 <= t <= polynomial_kappa` for quantum execution. Classical execution also accepts `"grid"`, `"noisy_binary_search"` and `"linear_kappa_sequence"` as values of `norm_estimate`, not of `solver`. These named norm searches evaluate their success-probability model classically and report its solves, decompositions and search rows, one row for each probe of $t$ that the search evaluates.

Planning computes each model's search rows, trials and queries from `polynomial_kappa` before the model runs, and checks them against the limits. It uses the same exponent `ceil(log2(polynomial_kappa))` as the model, so that planning and the model count the same search rows. The planned trials and queries are the quantum trials and queries that the model predicts for the search, and no quantum job runs.

The linear model (`"linear_kappa_sequence"`) evaluates its recurrence from the factorization of the original $A$. That factorization is computed at planning or, when supplied `alpha` and `kappa` make spectral selection unnecessary, once during the evaluation. Grid and noisy search use one solve of the encoded system for all their probes, and the evaluation records the norm of that solution as the encoded reference norm. No shortcut uses a reference to reconstruct a missing physical magnitude or physical global phase.

### Classical execution, shots and outputs

`execution="classical"` evaluates the planned inverse or shortcut model numerically, and its Result makes no claim of quantum execution. `Samples` requires quantum execution with a positive `shots`. Vector outputs require exact readout (`shots=None`), in which the amplitudes are computed without shot sampling, subject to numerical rounding.

With exact readout, a scalar observable is evaluated from one simulation of the circuit, with no finite-shot error. Rounding in the simulated circuit, in the action of the observable and in the normalization remains a separate error contribution.

With finite `shots`, Pauli terms that commute qubit-wise share a measurement basis, and `shots` is the number of shots per group. Normalized outputs are unavailable when the physical part of the success branch has zero mass. [Readout](#readout) gives the details, and [readout tolerance branches](../error_evidence.md#readout-tolerance-branches) explains how the squared norms of an exact readout are checked.

For `Samples`, returned shots count all shots of the measurement. `samples` contains only the outcomes in the success-and-physical subset, as increasing int64 original-coordinate indices and their positive int64 counts. Read `algorithm_selected_shots` (shots that satisfy algorithmic success) and `physical_selected_shots` (shots that also satisfy the conditions and lie in original coordinates) together with the observed fractions of shots that the Result displays as `Observed selection masses`. A modeled success probability is a different quantity and cannot replace these observed counts.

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

Each $J$ consists of two flips of the signal qubit conditioned on the projector bits, two pair-controlled conjugations and one RZ rotation. The pair qubit of the real-part construction adds one H gate at each end and a Z gate when $d$ is odd, and the sequence carries the global phase $d\pi/2$ of the reflection convention. Equal counts of $J$ do not mean equal angles. The circuit receives the $d+1$ angles, in order, from the phases of its Run ([Phase synthesis in a Run](#phase-synthesis-in-a-run)).

With this structure, the solvers call the original $A$ and the preparation of $b$ as follows:

- A Hermitian inverse calls the original $A$ $d$ times and prepares $b$ once.
- The dilation of a non-Hermitian inverse calls the original $A$ $2d$ times.
- Within the sequence, `shortcut_native_svp` calls the original $A$ $d$ times and the preparation of $b$ $2d$ times.
- Within the sequence, `shortcut_dilation` calls the original $A$ $2d$ times and the preparation of $b$ $4d$ times.

For a square matrix $M$, write its Hermitian dilation as

```math
H(M)=\begin{pmatrix}0&M\\M^\dagger&0\end{pmatrix},
```

so $H(A)$ is the matrix $H$ defined under [Inputs, scale and padding](#inputs-scale-and-padding), and $G_t$ is defined under [Methods and outputs](#methods-and-outputs). The circuit descriptions of $H(A)$ and $H(G_t)$ contain the controlled operations they are built from. Inspection, resource estimation and circuit building all use that same description, including its parameters and qubit registers. None of them therefore treats QLS as one opaque block or plans it again.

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

## Explicit verification and evidence

```python
from nwqlib.algorithms.qls import QLSVerification
receipt, facts = result.verify(checks=QLSVerification(
    comparisons=("spectral_domain", "inverse_relative_error", "inverse_success")
))
```

The verification record (`receipt` in the example) contains the numerical call counts and every computed [fact](../glossary.md#fact) (a named quantity with its value). `facts` holds the principal fact of each requested comparison, the value that its check compares with the threshold.

The comparisons of one call share one solve of the original $A/\alpha$ with the normalized original $b$. They reuse singular endpoints of the original $A$ that the plan already has, and a call with only `spectral_domain` solves nothing. When the plan has no singular endpoints of the original $A$, they are computed only for an explicitly requested `spectral_domain` comparison.

When the comparisons need only the norm of that solution, as the shortcut's `eq17` comparison does, they reuse the encoded reference norm that a grid or noisy-search norm model recorded from its own solve. That norm is an intermediate value of the model itself, not independent evidence, and the reference description of each such check says so.

Before any solve, the call checks these conditions:

- the compared vector is available
- each comparison belongs to the plan's solver
- the reference work and arrays fit within `max_work` and `max_bytes`.

When the solve fails, for example on a singular $A$, each comparison that needs it gives an unknown fact with the reason, which a `Certificate` reads as INCONCLUSIVE. The inverse error compares the physical solution including its sign and phase. The shortcut direction is compared modulo global phase, as its output declares.

A new spectral or solution reference requires the original $A$ as a dense matrix. QLS does not convert compact Pauli or sparse input to a dense matrix itself, and it rejects such a request with an error that names the alternatives. A `spectral_domain` comparison alone can reuse endpoints that the plan already computed, without a dense matrix or a solve. Otherwise, plan again from dense input when its construction and reference costs are acceptable.

### Inverse error against the allowance

Without user tolerances, the inverse error is compared with the polynomial and phase components. That relative allowance is

```math
e+\kappa_{\rm poly}s\delta/\lVert y_{\rm ref}\rVert
```

with these symbols:

- $e$ is the polynomial's `residual_check_value`. It is the check of the chosen polynomial, not its requested target `epsilon_inv`.
- $\delta$ is the phase residual, zero for `execution="classical"`.
- $s$ is the rescale.
- $y_{\rm ref}=(A/\alpha)^{-1}b/\lVert b\rVert$ is the reference solution of the verification solve.

This comparison is nominal. It asks whether the measured discrepancy fits the numerical values of those two components. The measured discrepancy also contains the rounding of the circuit, the reference solve, normalization and recovery, which the allowance leaves out.

A reading of FAIL therefore means only that the measured discrepancy exceeds this allowance. It does not say which contribution is responsible, it does not show that the polynomial missed `epsilon_inv`, and it is not a failed accuracy assessment.

For example, a FAIL can occur when the raw discrepancy is below `epsilon_inv`. For `A=diag(1, .1)`, `b=(1, 0)` and `epsilon_inv=1e-10`, a run gave a raw discrepancy of 8.55e-11 against an allowance of 8.52e-11 (ratio 1.0028), with Python 3.12.14, Qiskit 2.6.0 and Aer 0.18.0 on an Apple M3 Max. Such near-one ratios depend on rounding and can differ on other hardware.

To test the measured discrepancy against a number of your choice, pass `relative_tolerance`. The raw discrepancy is compared with $10^{-9}$ by `QLSVerification(comparisons=("inverse_relative_error",), relative_tolerance=1e-9)`. That number is your verification criterion, not a proved total bound.

Without an explicit relative tolerance, the principal fact of the `inverse_relative_error` comparison uses the metric `relative_error_over_method_allowance`, the raw relative discrepancy divided by the allowance. A value such as 0.986, printed under [Error components](#error-budget), means 0.986 of that allowance, not 98.6% physical inverse error. The verification record's `.raw_relative_error` fact keeps the relative discrepancy itself. Print that fact's scalar value together with the check metric, rather than the whole nested verification record.

### Success-probability and direction checks

The `inverse_success` comparison uses the same $e$. With $n=\lVert y_{\rm ref}\rVert$ and $q=n/(\kappa_{\rm poly}s)$, it predicts the success probability $q^2$. It compares the discrepancy of the observed success probability with $(2q+a)a+S$. Here $S$ is a window of four predicted standard deviations, zero without shots, and $a=eq+\delta$ follows from

```math
|\lVert v+\Delta\rVert^2-\lVert v\rVert^2|\le2\lVert v\rVert a+a^2
```

The check is a heuristic success-probability window, with no established confidence coverage. `probability_tolerance=tau` instead compares the raw discrepancy of the success probability with `tau`.

The shortcut's default $5\epsilon_{\rm inv}$ direction window and the success-probability windows are heuristic. These checks do not bound the total physical error or establish confidence coverage.

In the `eq17` comparison ([Dalzell (2024)](https://arxiv.org/abs/2406.12086v2), Eq. (17)), the phase error widens both endpoints of the success window, and the reported raw discrepancy still refers to the unwidened window. The binomial term uses the predicted reference rate and the returned shots of the measurement of the success probability. Without shot sampling, the binomial term is zero, and the deterministic part of the allowance can still be available.

An allowance is unknown in these cases:

- For a sampled success-probability comparison, a predicted rate outside $[0,1]$ is not treated as a Bernoulli probability, so its binomial term and the allowance of that comparison are unknown.
- A required phase residual is missing.
- Known singular endpoints of the original $A$ show that `alpha` or `kappa_be` falls short of covering them by more than `spectral_tolerance`.

Missing singular endpoints do not by themselves make the allowance unknown, and the allowance then remains conditional on the supplied spectral assumption. Raw quantities that do not depend on a missing bound are still reported.

### Check thresholds and status

Each requested comparison is one check of `QLSVerification.verification_checks`. Its threshold is the comparison's explicit tolerance, or `spectral_tolerance` for `spectral_domain`, or $5\epsilon_{\rm inv}$ for a shortcut direction without `direction_tolerance`. An inverse or success-probability comparison without its tolerance compares the ratio to its allowance with 1.

[Check accuracy and verify a result](../verification.md#evidence-and-receipts) shows how `Certificate.with_verification` turns `facts` into a PASS or FAIL for each check, or INCONCLUSIVE when a value is unavailable. That status of one check is separate from the accuracy assessment of the `Certificate`, which stays INCONCLUSIVE for these Results whatever the check reports. A verdict against the default direction window or a heuristic success-probability window remains heuristic.

### What NWQLib's tests check

NWQLib's tests check the inverse polynomial against an exact rational evaluation of the minimax polynomial and against the reference polynomial of [Childs et al. (2017)](https://arxiv.org/abs/1511.02306v2). They run the closed-form polynomial and the phase synthesis through small Qiskit circuits and keep fixed reference values for the kernel-reflection, right-singular-vector and search arithmetic. They check the quantum circuits against independent polynomial recurrences. They also cover:

- physical phase and scale
- padding of a noncommuting complex 3×3 system
- rejection of an SVD that belongs to another input, including one of the same shape
- valid reuse of cached gates
- the query and control counts
- the shortcut $G_t$ query block with one controlled synthesis per control value and adjoint flag
- one exact readout reduction against an independently computed slice of the circuit state
- the measurement settings of grouped Pauli terms
- the check of the squared norm of the whole state against the preparation record
- rejection of squared norms outside their valid range or nesting
- saved results that load without planning again.

The [examples guide](../examples.md) lists the QLS notebooks.

## Limits

- `epsilon_inv` sets the residual tolerance of the inverse polynomial and `phase_tol` that of its phases. Neither bounds the total physical error, and QLS forms no combined output-error bound ([Error components](#error-budget)).
- The shortcut solvers return only the unit solution direction, and quantum execution needs an explicit numeric `1 <= t <= polynomial_kappa` ([Methods and outputs](#methods-and-outputs)). Their printed phase relation covers only the phase synthesis, relative to the chosen polynomial. QLS has no assessment of the total direction error ([Shortcut direction relation](#shortcut-direction-relation)).
- The circuit memory estimate is calibrated at a few points on the Aer simulator and is not a bound on memory. Some calls have no estimate ([Circuit memory estimate](#circuit-memory-estimate)).
- QLS computes no singular values of a Pauli $A$ or of a non-dense $A$ with a supplied encoding, so these inputs need `QLS(kappa=K)` with $K\ge\alpha/\sigma_{\min}(A)$. QLS has no CSR or CSC construction ([Inputs, scale and padding](#inputs-scale-and-padding)).
- Only the Hermitian inverse can report a concrete CX total ([Circuit construction and resource counts](#actual-construction-and-resource-meaning)).
- The shortcut's default $5\epsilon_{\rm inv}$ direction window and the success-probability windows are heuristic, and the verification checks do not bound the total physical error or establish confidence coverage ([Explicit verification and evidence](#explicit-verification-and-evidence)).
- Compact periodic planning at large widths does not permit or claim simulation at those widths ([Plan and estimate beyond simulation](#plan-and-estimate-beyond-simulation)).

[Limitations and open work](../ROADMAP.md#qls) lists the open items for this method.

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

The size of a phase index comes from `LinearSystem(A=[[1, 0], [0, 1/k]], b=[1, 1])` with the dense dilation, whose Aer stage grew by 68,308 bytes per added phase index between $k=100$ and $k=1000$. On that system, with Qiskit 2.6.2 and Aer 0.18.2, the measured peak growth of the whole first preparation over the estimate was:

- 1.27 at $k=100$ for the solution vector by exact readout
- 1.01 at $k=1000$ for the solution vector by exact readout
- 0.66 at $k=1000$ for sampled readout.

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

## Sources and code map

Equation and section numbers refer to the arXiv versions linked in the Source column. [References](../references.md) lists the full citations. Rows marked NWQLib are the library's own constructions, derived in the named docstrings.

| Step | Source | Location | Code |
| --- | --- | --- | --- |
| Wx QSP convention, where zero phases give `T_d` | [Martyn et al. (2021)](https://arxiv.org/abs/2105.02859v5) | Sec. II.A, Eqs. (1)–(3), Theorem 1, App. A.1 | `subroutines/qsp/phases.py` `evaluate_qsp_polynomial` |
| Wx to reflection phases | [Martyn et al. (2021)](https://arxiv.org/abs/2105.02859v5) | Eq. (14) and App. A.2, Eq. (A5), with `i^d` kept as a global phase | `subroutines/qsp/phases.py` `wx_phases_to_reflection` |
| Phase synthesis of the rescaled polynomial | [Laneve (2025)](https://arxiv.org/abs/2503.03026v2), Sections 3–5, and [Alexis et al. (2026)](https://arxiv.org/abs/2407.05634v3), Propositions 17–23 | [Canonical phase synthesis](qsp_phase_derivation.md) | `subroutines/qsp/phases.py` `solve_wx_qsp_phases` |
| Sup norm from Chebyshev samples | [Ehlich and Zeller (1964)](https://doi.org/10.1007/BF01111276) | [Ehlich and Zeller (1964)](https://doi.org/10.1007/BF01111276), Satz 2, Eqs. (12)–(14), pp. 42–43. The equidistant-$x$ statement of [Sünderhauf et al. (2025)](https://arxiv.org/abs/2507.15537v1), Eq. (25), is not valid ([Proposition 22](../mathematics.md#r22)) | `subroutines/qsp/phases.py` `chebyshev_polynomial_sup_bound` |
| Projector-controlled phase and QSVT sequence | [Martyn et al. (2021)](https://arxiv.org/abs/2105.02859v5) and [Gilyén et al. (2019)](https://arxiv.org/abs/1806.01838v1) | [Martyn et al. (2021)](https://arxiv.org/abs/2105.02859v5), Eq. (27), Fig. 3, Theorems 3–4. [Gilyén et al. (2019)](https://arxiv.org/abs/1806.01838v1), Theorem 17, Lemma 19 | `subroutines/qsp/evolution.py` `build_qsvt_circuit`, `algorithms/qls/quantum.py` |
| Real part through the `+Phi`/`-Phi` pair | [Gilyén et al. (2019)](https://arxiv.org/abs/1806.01838v1) | Corollary 18, Eq. (33) | `subroutines/qsp/evolution.py` `build_real_chebyshev_encoding`, `algorithms/qls/quantum.py` |
| Relative minimax inverse polynomial and the residual check of its stored coefficients | NWQLib, from the alternation of Chebyshev polynomials | `subroutines/qsp/inverse.py` module docstring | `subroutines/qsp/inverse.py` `InverseChebyshevPolynomial` |
| Reference `1/x` polynomial for tests | [Childs et al. (2017)](https://arxiv.org/abs/1511.02306v2) | Lemmas 17–19 | `tests/_qsp_references.py` |
| Rescale and physical recovery | NWQLib, with the QSP bound of [Martyn et al. (2021)](https://arxiv.org/abs/2105.02859v5) | App. A.1, Theorems 9–10, condition (iii) | `algorithms/qls/host_planning.py` `select_polynomial`, `algorithms/qls/method.py` |
| Spectral assumptions, padding and Hermitian dilation | NWQLib | `select_inputs` and `_spectrum` docstrings, and [Padding and the Hermitian dilation](#padding-and-the-hermitian-dilation) | `algorithms/qls/host_planning.py`, `algorithms/qls/method.py`, `algorithms/qls/quantum.py` |
| Reuse of the original factorization for the inverse and the linear norm model | NWQLib | `inverse_polynomial_action`, `original_factor_laws` and `selected_work` docstrings | `algorithms/qls/numerical.py` `inverse_polynomial_action`, `linear_model_weights`, `algorithms/qls/host_planning.py` `_original_factors`, `selected_work` |
| Kernel-reflection polynomial and `eta` | [Dalzell (2024)](https://arxiv.org/abs/2406.12086v2) | Eqs. (6), (22), App. B.2, Eqs. (51)–(54) and Lemma 1, App. B.3, Eq. (62) and Lemma 3. The closed form `T_ell(z0) = cosh(ell arccosh z0)` and the proof that Eq. (6) gives `F(Delta) <= eta` are in the `_realize_kernel_reflection` docstring. | `subroutines/qsp/shortcut.py` `plan_kernel_reflection`, `dalzell_eta_from_precision` |
| Augmented system $A_t$, $b'$, $G_t$ and their circuits | [Dalzell (2024)](https://arxiv.org/abs/2406.12086v2) | Eqs. (8)–(11), App. A.1–A.4 and A.6. With the augmented coordinate on its own qubit, preparing $b'$ needs no extra ancilla, unlike App. A.3. | `algorithms/qls/numerical.py` `shortcut_matrix`, `projected_augmented_inplace`, `algorithms/qls/quantum.py` |
| Algorithm 1 (prepare $e_n$, reflect, project) | [Dalzell (2024)](https://arxiv.org/abs/2406.12086v2) | Algorithm 1, p. 5, and App. B.1, Eq. (50) | `algorithms/qls/numerical.py` `shortcut_polynomial_action`, `hermitian_dilation`, `project_shortcut_branch` |
| Success-probability check tolerance | [Dalzell (2024)](https://arxiv.org/abs/2406.12086v2) | Eqs. (7), (17) | `algorithms/qls/norm_search.py`, `algorithms/qls/verification.py` |
| Norm search: grid, noisy binary search, linear-in-kappa sequence | [Dalzell (2024)](https://arxiv.org/abs/2406.12086v2) | Sec. 5.1, Eqs. (23)–(25). Sec. 5.2, Eqs. (26)–(29), (44). Sec. 5.3, Eqs. (31)–(36), (41)–(42) | `algorithms/qls/norm_search.py`, `algorithms/qls/numerical.py` `linear_model_weights` |
| Periodic stencil gap and error accounting | NWQLib ([Proposition 20](../mathematics.md#r20)) | `select_periodic_encoding` docstring | `algorithms/qls/periodic.py` |
| Verification allowances | NWQLib, with [Dalzell (2024)](https://arxiv.org/abs/2406.12086v2), Eq. (17) | `_comparisons` docstring | `algorithms/qls/verification.py` `QLSVerification` |
| Default phase target | NWQLib, an engineering ratio of 0.1 with a floor of `1e-12` | [Error components](#error-budget) | `algorithms/qls/quantum.py` `_phase_tolerance`, `algorithms/qls/constants.py` |
| Phase recipe fixed at planning, synthesis at the first circuit preparation of a Run and the phase record of its circuits | NWQLib | [Phase synthesis in a Run](#phase-synthesis-in-a-run), `QLSPhaseRecipe` and `QLSPhaseRecord` docstrings | `algorithms/qls/primary_records.py` `QLSPhaseRecipe`, `QLSPhaseRecord`, `algorithms/qls/quantum.py` `_phase_record`, `_synthesize_phases`, `_phase_evidence` |
| Counts of the QSVT sequence: queries, projector phases, H, Z and global phase | NWQLib, with the Wx-to-reflection conversion of [Martyn et al. (2021)](https://arxiv.org/abs/2105.02859v5) | [Circuit construction and resource counts](#actual-construction-and-resource-meaning) | `algorithms/qls/quantum.py`, `blocks/records.py` `StructuredCall`, `resources/fold.py` |
| Polynomial, phase and shortcut lines of `print(result)` | NWQLib, with [Dalzell (2024)](https://arxiv.org/abs/2406.12086v2), App. C, Theorem 1, for the shortcut | [Shortcut direction relation](#shortcut-direction-relation) | `algorithms/qls/primary_records.py` `_component_lines` |
| CX count of a multi-controlled X | Qiskit 2.6.0 synthesis, tabulated. From 5 to 32 controls it is the construction of [da Silva and Park (2022)](https://doi.org/10.1103/PhysRevA.106.042602). Smaller gates use Qiskit's dedicated circuits, and larger gates have no paper location | `MCX_CX_BY_CONTROLS` registry entry | `algorithms/qls/quantum.py`, `subroutines/_mcx_counts.py` |

The noisy binary search eliminates candidates above a probe whose predicted success probability exceeds 1/2, the direction implied by Eq. (44) of [Dalzell (2024)](https://arxiv.org/abs/2406.12086v2). The text of its Sec. 5.2 states the opposite direction.

Lemma 3, item 2, of [Dalzell (2024)](https://arxiv.org/abs/2406.12086v2) prints the kernel-reflection bound $-1+4\eta/(1+\eta)$ for $|K(x)|$, which is negative for $\eta<1/3$. The proof through Eq. (63) and the statement on p. 4 bound $K(x)$ itself on $1/\kappa\le x\le1$:

```math
-1\le K(x)\le-1+4\eta/(1+\eta)
```

That signed bound is the one behind Eqs. (5) and (17), and so behind the Eq. (17) success window of `QLSVerification`.

[Costa et al. (2026)](https://arxiv.org/abs/2604.22185v2) compare the shortcut and adiabatic solvers numerically and find the shortcut better for non-Hermitian matrices when the solution norm is known. Their constants and the discrete-adiabatic and initial-state-query solvers are cited as background, and NWQLib does not implement these solvers.

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Alexis, M., Lin, L., Mnatsakanyan, G., Thiele, C., & Wang, J. (2026). Infinite quantum signal processing for arbitrary Szegő functions. Communications on Pure and Applied Mathematics, 79(1), 123–174. [arXiv:2407.05634v3](https://arxiv.org/abs/2407.05634v3) [doi:10.1002/cpa.70007](https://doi.org/10.1002/cpa.70007)
- Childs, A. M., Kothari, R., & Somma, R. D. (2017). Quantum algorithm for systems of linear equations with exponentially improved dependence on precision. SIAM Journal on Computing, 46(6), 1920–1950. [arXiv:1511.02306v2](https://arxiv.org/abs/1511.02306v2)
- Costa, P. C. S., Dalzell, A. M., An, D., & Berry, D. W. (2026). Constant factor analysis of optimal quantum linear solvers in practice. [arXiv:2604.22185v2](https://arxiv.org/abs/2604.22185v2)
- da Silva, A. J., & Park, D. K. (2022). Linear-depth quantum circuits for multiqubit controlled gates. Physical Review A, 106(4), 042602. [doi:10.1103/PhysRevA.106.042602](https://doi.org/10.1103/PhysRevA.106.042602)
- Dalzell, A. M. (2024). A shortcut to an optimal quantum linear system solver. [arXiv:2406.12086v2](https://arxiv.org/abs/2406.12086v2)
- Ehlich, H., & Zeller, K. (1964). Schwankung von Polynomen zwischen Gitterpunkten. Mathematische Zeitschrift, 86, 41–44. [doi:10.1007/BF01111276](https://doi.org/10.1007/BF01111276)
- Gilyén, A., Su, Y., Low, G. H., & Wiebe, N. (2019). Quantum singular value transformation and beyond: exponential improvements for quantum matrix arithmetics. STOC 2019. [arXiv:1806.01838v1](https://arxiv.org/abs/1806.01838v1)
- Laneve, L. (2025). Generalized Quantum Signal Processing and Non-Linear Fourier Transform are equivalent. [arXiv:2503.03026v2](https://arxiv.org/abs/2503.03026v2)
- Martyn, J. M., Rossi, Z. M., Tan, A. K., & Chuang, I. L. (2021). Grand unification of quantum algorithms. PRX Quantum, 2, 040203. [arXiv:2105.02859v5](https://arxiv.org/abs/2105.02859v5)
- Sünderhauf, C., Németh, Z., Walayat, A., Patterson, A., & Berntson, B. K. (2025). Matrix inversion polynomials for the quantum singular value transformation. [arXiv:2507.15537v1](https://arxiv.org/abs/2507.15537v1)
