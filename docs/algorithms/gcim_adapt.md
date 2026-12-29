# ADAPT-GCiM basis growth and verification

Start with a reference state and anti-Hermitian generators. The adaptive [generator-coordinate-inspired method (GCiM)](gcim.md) selects generators to expand a trial basis. Its reported energy is the lowest Ritz value in the subspace kept after the overlap cutoff. Check [why growth stopped](#defaults-and-stopping) separately from [how well the state approximates an eigenstate](#verify-an-adapt-result).

## Adaptive generator coordinates

```python
from nwqlib import Eigenproblem, solve
from nwqlib.algorithms.gcim import ADAPT
from nwqlib.operators import ingest_pauli

problem = Eigenproblem(A=[[1, 0], [0, -1]])
pool = (ingest_pauli((("Y", 1j),), num_qubits=1),)
method = ADAPT(initial_state=[1, 1], pool=pool)
result = solve(problem, method=method, seed=7)
print(result.selected, result.stop_reason, result.eigenvalue)
```

```text
(0,) pool_exhausted -0.999999999999999
```

ADAPT screens the current product state with $\langle[A,A_j]\rangle$, chooses the largest absolute gradient, then expands the generator-coordinate basis. The gradients are evaluated on the product state, not on the projected Ritz state. In the example, the full operator is $A=Z$ and the sole pool generator is $A_j=iY$, where $X$, $Y$ and $Z$ are the one-qubit Pauli matrices. This gives $[Z,iY]=2X$, so the gradient on the initial state $|+\rangle$ is 2. The expanded basis reaches the eigenvalue $-1$ before the one-generator pool is exhausted.

For $k\ge2$ selections, write $U_\ell=\exp(\theta_\ell A_{j_\ell})$ with the selected pool indices and angles of the product state $|\chi_k\rangle$ defined in the [introduction](gcim_guide.md#gcim-and-adapt). The ordered basis then lists these states:

1. the reference $|\phi_{\rm ref}\rangle$,
2. the $k$ individual states $U_\ell|\phi_{\rm ref}\rangle$, in selection order,
3. the full product $U_k\cdots U_1|\phi_{\rm ref}\rangle$,
4. the prefixes $U_r\cdots U_1|\phi_{\rm ref}\rangle$ for $r=2,\ldots,k-1$, in increasing order.

This gives $1+k+1+(k-2)=2k$ entries. At $k=1$ the basis contains the reference and $U_1|\phi_{\rm ref}\rangle$, and at $k=0$ it contains only the reference. The count is the number of listed states, not their rank.

ADAPT obtains every number it needs through queries. A query is one evaluation at fixed generators and angles, on the backend or by the classical routine. Examples are the screening gradients of one product state, the matrix elements of one pair of basis states and one product-state energy. With `shots`, the queries cover these measurements:

- A matrix-element query covers one grouped measurement setting, for one pair of basis states, one group of Hamiltonian terms and one real or imaginary part. Under termwise measurement it covers one Hadamard test of a pair, for one Pauli term or the overlap and one real or imaginary part.
- A screening or energy query covers one measurement group of its labels.

Pool order decides only between absolute gradients that are equal as binary64 numbers, and the lowest index wins. Gradients that are equal in exact arithmetic, for example because a symmetry of $A$, the reference and the pool maps one generator to another, usually differ in binary64 by roundoff. The summation order, such as the order of the Hamiltonian's Pauli terms, can therefore decide which of them wins. When a symmetry relates the tied generators, each choice gives the same energies in exact arithmetic.

For example, take six qubits on a ring with $A=\sum_j(h_1Z_j+h_2X_jX_{j+1}+h_3X_j)$, where $h_1=\sqrt2/3$, $h_2=\pi/7$ and $h_3=e/5$ on every site. The reference is the product state with $\cos(0.3)|0\rangle+\sin(0.3)|1\rangle$ on every qubit, and the pool holds the generators $iY_j$. The six gradients agree to 50 digits. Classical screening gives five different binary64 values and selects $iY_5$ when the Pauli terms are passed through `ingest_pauli` in the order of this sum for $j=0,\ldots,5$, with qubit 0 as the rightmost character of each label. Reversing the order of the terms gives four values and selects $iY_3$ ([Measured evidence](gcim_guide.md#measured-evidence)).

### Defaults and stopping {#defaults-and-stopping}

Defaults are `theta=pi/4`, `overlap_cutoff=1e-12`, `stop_criterion="flat_counter"` and `max_iterations=8`, with the energy thresholds of [Energy thresholds and units](#energy-thresholds-and-units). With `execution="classical"`, `stop_criterion="residual_norm"` instead tests whether the normalized Ritz state $\psi$ of the current basis satisfies $\lVert(A-EI)\psi\rVert_2\le\texttt{residual_tol}$ after at least one selection. The residual has the energy unit of $A$, so this rule needs an explicit `residual_tol` in that unit, and `ADAPT` raises `ValueError` without one. These defaults and stopping criteria are operational settings, not guarantees of convergence or of ground-state coverage.

With a fixed angle, the selected generators and the energy after a given iteration depend on the sign of each generator. Replacing a generator $A_j$ by $-A_j$ replaces the factor $\exp(\theta A_j)$ by $\exp(-\theta A_j)$ in the product state $|\chi_k\rangle$ of the [introduction](gcim_guide.md#gcim-and-adapt), where $\theta$ is the fixed angle. The spanned subspace and the later screening can therefore differ.

#### Flat-counter stopping rule {#flat-counter-stopping-rule}

The default flat-counter stopping rule takes its form from [Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3), Methods. It compares consecutive projected-energy changes with `energy_tol` and stops after the following number of flat rounds:

```text
min(t_auto_fraction * unselected_count, t_user)
```

The defaults are `t_auto_fraction=.2` and `t_user=10`. The threshold $T$ of flat rounds is recomputed after each selection from the current number of unselected generators, and because the flat count is an integer, the rule stops as soon as it is at least $\lceil T\rceil$. Counting starts with the change from the reference energy to the energy of the first basis, and it resets after a large or unavailable change.

The flat counter is a heuristic and does not prove a bound on the physical energy error. [Replacing it with better-supported stopping evidence](../ROADMAP.md#adapt-gcim-stopping-beyond-the-flat-counter) is planned research work.

[Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3) set $T_{\mathrm{usr}}$ to 10 for H4 and to 25 for the other molecules, so reproducing another molecule also needs `t_user=25`. The paper's tolerance is the absolute value $10^{-6}$ Ha, which you reach for a Hamiltonian in Hartree by passing `energy_tol=1e-6`. The default is $10^{-6}\Omega$ ([Energy thresholds and units](#energy-thresholds-and-units)), so the two differ by the factor $\Omega$ in Hartree. That factor is 0.486 for H4 at 2 Å in STO-3G, and for hydrogen fluoride in STO-3G it is 4.47 with a frozen core and 23.79 with all electrons ([Measured evidence](gcim_guide.md#measured-evidence)).

With both default limits, `max_iterations=8` and `t_user=10`, the flat counter can fire only if the original pool has at most 42 generators. After $k$ selections a pool of $P$ generators has $P-k$ unselected members and a flat count of at most $k$, so the stop needs $k\ge.2(P-k)$. The iteration cap is checked first and ends the run at step 8. Step 7 is therefore the last step at which this stop can fire, which gives $P\le42$. Larger pools reach the iteration cap before this particular stop can fire. The limit of 42 generators does not affect the other stopping conditions.

The [QuGCM implementation, `adapt_gcim.py`, lines 303–398](https://github.com/pnnl/QuGCM/blob/c5efcb0171eaed8a51b75b2dff78440a820f903c/ADAPT-GCIM/adapt_gcim.py#L303-L398) that accompanies [Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3) selects each pool index at most once, and NWQLib follows this selection convention. Reusing a fixed-angle generator would repeat its single-generator reference basis vector, although its cumulative product vector could be new. Allowing reuse would therefore change the trial-space construction and the pool-exhaustion rule. Step 7 of ADAPT-VQE in [Grimsley et al. (2019)](https://arxiv.org/abs/1812.11173v2) addresses a different ansatz with optimized parameters. The same QuGCM source uses `max(10, floor(.1*unselected))` and an initial warmup for stopping, which differs from the published Methods rule of [Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3). NWQLib's flat counter has the form of the published rule.

### Energy thresholds and units {#energy-thresholds-and-units}

`pauli_cutoff`, `gradient_norm_floor` and `energy_tol` have the energy unit of $A$. Their default `None` stands for these values:

| Threshold | Value of the default `None` |
| --- | --- |
| `pauli_cutoff` | $10^{-14}\Omega$ |
| `gradient_norm_floor` | $10^{-8}\Omega$ |
| `energy_tol` | $10^{-6}\Omega$ |

Here the energy scale $\Omega$ is

```math
\Omega=\frac{\lVert A-cI\rVert_F}{\sqrt d},\qquad c=\frac{\operatorname{tr}(A)}{d},
```

and $d$ is the dimension of the `Eigenproblem`, before any padding to a power of two.

A number that you pass is used as given, as an absolute value in the unit of $A$, so convert it when you change the unit.

For a Pauli sum, $\Omega$ is the 2-norm of the nonidentity coefficients $c_P$. Planning computes $\Omega$ once from the operator as you gave it, by a scan of the $J$ Pauli coefficients of a Pauli sum, the $d^2$ entries of a dense matrix, or the $d$ lines and stored entries of a sparse matrix. It uses no Pauli decomposition or eigensolve, so the three forms of one operator give the same $\Omega$ up to rounding. `plan.reconstruction` records `energy_scale` and the three values in use, and `plan.method` keeps what you passed.

$\Omega$ defines a scale for these defaults, and the constants are heuristic. It is neither a bound on an energy error nor an optimal tolerance. It lies between $\max\lvert c_P\rvert$ and $\sqrt J\max\lvert c_P\rvert$, so it can grow with the system. For example, $J$ equal orthogonal terms of coefficient $c_P$ give $\Omega=\lvert c_P\rvert\sqrt J$.

An operator that is a multiple of the identity has $\Omega=0$, and this holds only for such an operator. Its energy is the same on every state, so the run ends after the reference with `stop_reason="constant_hamiltonian"`, under the default growth and under [bounded Ritz growth](#bounded-ritz-growth) alike. Thresholds left at their default are recorded as zero.

#### Change of energy unit or offset

For $a>0$ and real $b$, replacing $A$ by $aA+bI$ multiplies $\Omega$, the three defaults, the gradients and the energy changes by $a$, and [product-state optimization](#optional-product-state-optimization) receives the same dimensionless function. The run then selects the same generators in the same order and returns $aE+b$ in place of $E$ under these conditions:

- identical ordered numerical generators and identical dimensionless angle coordinates,
- the same reference and other dimensionless options,
- any threshold you passed converted with the unit,
- exact arithmetic,
- with shots, also the corresponding measured outcomes, not only the same seed.

Rescaling the numerical generators with the unit changes the parameterization, which is outside this relation. Rounding, runs with separately drawn shots, ties, degenerate eigenspaces and a restart with a different history are also outside it. A scale $a<0$ exchanges the minimum and the maximum. A large identity offset can still lose information in floating point. The relation covers the selected generators and the energy, not every diagnostic. The window of the sampled enclosure diagnostic is not centered, so an identity shift can change its flag.

#### Pauli coefficient cutoff

For Pauli input, and for quantum execution of a dense or sparse matrix, which is first converted to Pauli terms, the cutoff `pauli_cutoff` removes the nonidentity coefficients of $A$ at or below it. The identity coefficient stays whole, so a shift by $bI$ moves the energy by $b$ on either side of the cutoff. A classical run of a dense or sparse matrix removes nothing, so the operators processed from different forms can differ even when their $\Omega$ is equal.

The sum $\delta_H$ of the removed magnitudes is `plan.reconstruction.hamiltonian_dropped_l1`, and `print(result)` shows it when it is nonzero. Each Pauli word has norm 1, so the removed operator has norm at most $\delta_H$. The energy of a fixed normalized state, the lowest eigenvalue of $A$ and the lowest Ritz value in one fixed trial subspace therefore each change by at most $\delta_H$, and the gradient of $A_j$ on a fixed state by at most $2\delta_H\lVert A_j\rVert_2$. ADAPT can choose another trial space because of the removal, so $\delta_H$ does not bound the error of the final energy. The small size of a coefficient does not show that it is only rounding.

Quantum execution of the default growth also applies the cutoff to the coefficients of each commutator $[A,A_j]$. Each pool member records its removed sum as `commutator_dropped_l1`, which adds at most that amount to the gradient of $A_j$ on a fixed state and is not added to $\delta_H$.

### Generator pools {#generator-pools}

Pass a named pool to `pool` as one of the strings `"spin_adapted_sd"`, `"uccsd_sd"`, `"qeb_sd"` or `"ceo_ovp"` (the OVP-CEO pool). A named pool needs `n_spatial_orbitals`, and pools other than `"spin_adapted_sd"` need an occupation-number reference state. The named pools keep their established ordering and preparation restrictions ([Source and code map](gcim_guide.md#source-and-code-map)). The Pauli coefficient cutoffs and any anti-Hermitian correction of a pool generator within `symmetry_tol` are recorded with the size of what they removed and the identifier of the original input.

For a named pool, `max_products` limits the cumulative work of mapping ladder operators to Pauli terms. NWQLib counts the strings it is about to map before each conversion. The `max_bytes` check includes the generators already built and the current mapping arrays.

The default spin-adapted pool uses the signed operators of [Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3), Appendix E.1, Eqs. (E1)–(E3). It enumerates spatial pairs with $p\le q$, $r\le s$ and the first pair no later than the second in lexicographic order. NWQLib builds each double excitation from interleaved ladder operators, so its signs follow from anticommutation, subtraction of the adjoint and normalization with a positive coefficient together. NWQLib's tests compare every operator in Table V (Table 5 in the npj version) with the pool, including signs and repeated indices. The $q<p$ convention of Eq. (E4) describes elementary circuit decomposition and does not prescribe the spin-adapted pool's enumeration.

### Bounded Ritz growth {#bounded-ritz-growth}

Bounded Ritz growth replaces the default gradient screening and basis of [Adaptive generator coordinates](#adaptive-generator-coordinates) with a basis of short generator products. The basis grows by one product per round, chosen by a score computed from the current Ritz pair. Select it with `ADAPT(basis_growth=BoundedRitzGrowth(max_chain_length=L))`. Every basis state then needs at most $L$ generator exponentials after the reference, and `basis_depth_limit` can also bound their CX count. The Result records what each round examined and what it obtained.

In the following example, $A=0.5\,ZZ+ZI+0.7\,IZ+0.3\,XX+0.2\,XI$, with qubit 0 as the rightmost character of each label. The reference is $|00\rangle$, and the pool holds $iYI$, $iIY$ and $iXY$ with indices 0, 1 and 2:

```python
from math import pi

from nwqlib import Eigenproblem, solve
from nwqlib.algorithms.gcim import ADAPT, BoundedRitzGrowth
from nwqlib.operators import ingest_pauli
from nwqlib.problems import ingest_occupation

terms = (("ZZ", .5), ("ZI", 1.0), ("IZ", .7), ("XX", .3), ("XI", .2))
pool = tuple(ingest_pauli(((p, 1j),), num_qubits=2) for p in ("YI", "IY", "XY"))
growth = BoundedRitzGrowth(max_chain_length=3, basis_depth_limit=2)
method = ADAPT(initial_state=ingest_occupation((0, 0), num_qubits=2), pool=pool, theta=pi / 8,
               max_iterations=3, basis_growth=growth)
result = solve(Eigenproblem(A=ingest_pauli(terms, num_qubits=2)), method=method, seed=7)
print([[index for index, _ in chain] for chain in result.basis])
for row in result.history[:-1]:
    print([([index for index, _ in c.chain], c.reason, c.depth_bound) for c in row.candidates])
print(result.stop_reason, result.eigenvalue)
```

```text
[[], [2], [2, 1], [2, 1, 0]]
[([0], 'ranked', 0), ([1], 'ranked', 0), ([2], 'accepted', 2)]
[([2, 0], 'ranked', 2), ([2, 1], 'accepted', 2), ([2, 2], 'above_depth_limit', 4)]
[([2, 1, 0], 'accepted', 2), ([2, 1, 1], 'below_independence_cutoff', 2), ([2, 1, 2], 'above_depth_limit', 4)]
max_iterations -1.2769679189111813
```

#### Basis chains and rounds {#basis-chains-and-rounds}

Each basis state is a chain $\exp(\theta A_{g_k})\cdots\exp(\theta A_{g_1})|\phi_{\rm ref}\rangle$ of $k\le L$ pool generators at the fixed angle $\theta$, and the reference is the empty chain. `result.basis` lists the chains in basis order, each as a tuple of `(pool index, theta)` items, with the generator that acts first listed first. The example prints only their pool indices.

A round extends one chain of the basis, its parent, by one more generator, which acts last, and the resulting chain is an extension of that parent. The parents of a round are the reference and the `parent_window - 1` chains added last (default `parent_window=4`), except chains that already have $L$ generators. A round proceeds in these steps:

1. The round visits the parents in turn, repeatedly, in order of basis position. Each visit extends the parent by its next pool generator, so each parent continues through the pool in pool order from where it stopped. The turn also continues across rounds, because a round starts with the first parent after the one whose extension the previous round examined last, and wraps to the reference when no later parent remains.
2. The examination stops after `candidates_per_round` (default 4) extensions that are new to the basis and within the depth limit, after `max_candidate_scans` (default 256) examined extensions, or when no parent has a generator left.
3. The round evaluates each of these extensions $v$. It obtains the matrix elements of $v$ with the $b$ current basis states and its diagonal element, and computes its score ([Score of an extension](#score-of-an-extension)).
4. The round adds the extension with the largest score, the earliest examined one among equal scores, and the enlarged basis is solved with ADAPT's `overlap_cutoff`.

The default basis holds the reference, the single-generator states and the prefixes of one product, while a bounded basis can hold products that start from different parents, so its states need not be prefixes of one another.

In the example, $\exp(\theta\,iYI)$ and $\exp(\theta\,iIY)$ are one-qubit rotations without CX gates, and $\exp(\theta\,iXY)$ has a decomposition into one-qubit gates and two CX gates. Therefore `basis_depth_limit=2` excludes every chain with two $iXY$ factors, whose CX count bound is 4 ([CX count limit](#cx-count-limit)). The first round examines the three single generators, all from the reference. The reference then has no generator left, so the second round extends only `[2]` and the third only `[2, 1]`.

The adjacent repeat `[2, 1, 1]` is the state $\exp(2\theta\,iIY)\exp(\theta\,iXY)|00\rangle$. It lies in the span of the three basis states in exact arithmetic, because the rotations $\exp(\varphi\,iIY)$ of $\exp(\theta\,iXY)|00\rangle$ stay in one plane. Its part outside that span is therefore at rounding level, and it is not scored. The four chains span the two-qubit space, and the final value is the lowest eigenvalue of $A$ up to roundoff.

#### Score of an extension {#score-of-an-extension}

The score uses the current lowest Ritz value $E$ and Ritz state $\psi$. Let $q$ be the normalized part of $v$ outside the kept overlap subspace, and $\eta$ the squared norm of that part before normalization. The kept overlap subspace is the span of the overlap directions that the current solve keeps above its cutoff. With $\delta=\langle q|A|q\rangle-E$ and $\rho=\lvert\langle q|A-E|\psi\rangle\rvert$, the score is

```math
(\sqrt{\delta^2+4\rho^2}-\delta)/2
```

The score is the amount by which the lowest eigenvalue of $A$ projected on $\psi$ and $q$ lies below $E$. The kept subspace together with $q$ contains both states, so by Rayleigh–Ritz its lowest Ritz value is at or below that eigenvalue. The score is therefore a lower bound on the decrease that an exact solve of the current kept subspace together with $q$ would give.

The score does not rank the extensions by the energy that a solve of each enlarged basis would give. The solve that follows can keep a different overlap subspace. The decrease it gives, recorded as `energy_decrease` in the next entry of `result.history`, can therefore differ from the score, and is negative when the energy rose.

A score of zero does not show that an extension cannot lower the energy, because an extension coupled only to an excited Ritz state has $\rho=0$ while adding it can lower the lowest Ritz value. The score is formed from $A_0=A-cI$ and the Ritz value before $c$ is added, as in the solve ([How matrix elements are obtained](gcim_measurements.md#how-matrix-elements-are-obtained)), so a large identity coefficient cannot round it away. An extension is scored only when $\eta$ exceeds `independence_cutoff`, whose default is ADAPT's `overlap_cutoff`. This floor does not guard against sampling noise, so with `shots` the [sampled eligibility rule](#sampled-eligibility-rule) decides which extensions are scored.

#### Sampled eligibility rule {#sampled-eligibility-rule}

With `shots`, the matrix elements of the extension and of the current basis are sample means. The division by $\sqrt\eta$ and $\eta$ in the score can enlarge their noise without bound, also when the sampled $\eta$ exceeds `independence_cutoff`. Each evaluated extension is then scored only when it passes a sampled eligibility rule, which uses only overlap settings already measured, among the current basis states and between them and the extension. The rule uses these definitions:

- $T$ maps coordinates of the kept overlap subspace to the basis, with $T^\dagger ST=I$.
- $s_i=\langle\phi_i|v\rangle$ are the sampled overlaps of the extension $v$ with the basis states, $t=T^\dagger s$ and $a=Tt$.
- $\hat\eta=1-t^\dagger t$ is the sampled squared norm of the part of $v$ outside the kept subspace. It can be negative and is not clipped.

Each measured real or imaginary part of an overlap, with sample-mean variance $V$ from the $N$ shots of its setting, enters as $\tilde V=\max\{V,(N+1)^{-2}\}$. Here $1/(N+1)$ is a chosen scale for the resolution of one count among outcomes in $[-1,1]$, and its square keeps a part whose $N$ outcomes were all equal from counting as noise-free. This square is not a lower bound on the true variance. The diagonal entries $S_{ii}=1$ and the imaginary parts that real-only measurement leaves out are exact and contribute nothing. With the fixed multiplier $k=3$, the rule forms the following quantities:

- The first-order spread $\sigma$ of $\hat\eta$, from the first-order change $a^\dagger(\delta S)a-2\operatorname{Re}(a^\dagger\delta s)$ of $\eta$ under errors $\delta S$ of the current overlap matrix and $\delta s$ of the extension's overlaps. $\sigma^2$ sums, over the measured parts, the squared derivative of this change with respect to the part times its $\tilde V$.
- The ratio $\epsilon=k\sqrt{\nu_S}/\lambda_*$, where $\nu_S$ is the largest, over the rows of $S$, of the sum of $\tilde V$ over the measured parts of the row's off-diagonal entries, and $\lambda_*$ the smallest overlap eigenvalue that the current solve keeps.
- $d=k\sqrt{b_s}$, where $b_s=\sum_i\lVert T_{i,:}\rVert^2(\tilde V_{i,\mathrm{re}}+\tilde V_{i,\mathrm{im}})$ collects the extension's overlap terms, and $x=\lVert t\rVert$.

An extension passes the rule when $\epsilon<1/2$ and the margin $\hat\eta-R$ exceeds `independence_cutoff`, with the resolution

```math
R=k\sigma+(d+\epsilon x)^2/(1-\epsilon)
```

For $\epsilon<1$, the second term of $R$ bounds the change of $\eta$ beyond first order whenever $\lVert T^\dagger(\delta S)T\rVert\le\epsilon$ and $\lVert T^\dagger\delta s\rVert\le d$. It also accounts for the noise at $t=0$, where the first-order spread vanishes.

The rule computes $\epsilon$ and $d$ from variance estimates rather than from such norm bounds, and it assumes independently measured settings. It is therefore an empirical rule, not a confidence interval or a proof that the extension is linearly independent. The rule does not cover the rotation of the kept subspace by the noise of $S$, the choice of the extension from earlier data, or device bias and drift.

An extension that fails the rule has one of these reasons:

| Reason | When it is given |
| --- | --- |
| `screening_noise_unknown` | A setting has fewer than two shots or no finite nonnegative variance, or one set of counts serves two different overlap entries. |
| `screening_metric_unresolved` | $\epsilon\ge1/2$, or a needed quantity is not finite. |
| `screening_independence_unresolved` | The margin is at most `independence_cutoff`. This reason does not show that the extension depends on the basis. |

The rule's work is of order $b^2$ for each extension, and the rule adds no shot or repeated measurement and no full-state computation. It does not control the noise of the Hamiltonian elements or of the current Ritz pair, so the score of an extension that passes is a raw estimate, not a validated energy decrease. The round ranks the extensions that pass by this score, as with exact elements.

More basis states add terms to the row sums $\nu_S$, and a small $\lambda_*$ enlarges $\epsilon$. As a rough planning estimate, not a recommended shot count, real-only overlaps with $\tilde V\approx1/N$ give $\epsilon<1/2$ only when each setting has $N>36(b-1)/\lambda_*^2$ shots. For $\lambda_*\approx1$ this is $N>540$ at $b=16$ and $N>1116$ at $b=32$, and measuring both parts doubles these numbers. Each extension's margin still decides whether it is scored.

When no evaluated extension of a round passes the rule, growth stops with `noise_inconclusive` on the current basis. Without `sampling` the run then reports the energy of that basis's last solve and adds no shots. With `ADAPT.sampling` the pilot and main stages of [Pilot and main shot allocation](gcim_measurements.md#pilot-and-main-shot-allocation) measure that basis again, and a completed main stage gives the reported energy.

#### Repeated generators {#repeated-generators}

A generator can occur several times in a chain, also twice in a row, because applying $\exp(\theta A_g)$ twice to a parent state gives $\exp(2\theta A_g)|\psi\rangle$, which can differ from the once-transformed state $\exp(\theta A_g)|\psi\rangle$. Each occurrence counts toward $L$ and toward the CX count. For a generator with $A_g^2=-I$, such as $i$ times one Pauli word, like $iXY$ in the example, $\exp(\theta A_g)^2=2\cos\theta\,\exp(\theta A_g)-I$. So if a basis chain $\beta$ extends a basis chain $\alpha$ by $g$, repeating $g$ gives the state $2\cos\theta\,|\beta\rangle-|\alpha\rangle$, which adds no direction to the span of the basis. Its part outside the kept overlap subspace is zero whenever that subspace contains both states.

A round ends the growth in these cases, according to what happens to its only evaluated extension:

| Setting | Only evaluated extension | Stop reason |
| --- | --- | --- |
| `candidates_per_round=1`, without `shots` | Does not pass `independence_cutoff` with a finite score | `no_admissible_candidate` |
| With `shots` | Fails the sampled eligibility rule | `noise_inconclusive` |
| With `shots` | Passes the rule without a finite score | `no_admissible_candidate` |

A new parent starts at pool generator 0. So after a first added chain of generator 0, the second round examines the repeat of generator 0 first only when that round is reached, `max_chain_length` is at least 2 and `parent_window` is at least 2. The reason is that a chain that already has `max_chain_length` generators, or one outside the window, is not a parent. The round evaluates the repeat only when the repeat is within the depth limit.

A larger `candidates_per_round` lets a round evaluate other extensions as well, but does not guarantee that one of them passes `independence_cutoff`, or with `shots` the sampled eligibility rule, with a finite score. An extension equal to a chain of the basis is not examined further.

#### Cost of a round {#cost-of-a-round}

Each evaluated extension needs $b$ off-diagonal pairs and one diagonal pair, so with $b$ basis states a round obtains the matrix elements of at most `candidates_per_round * (b + 1)` new pairs of states. With nonidentity Hamiltonian terms, each pair takes one query under exact readout, which uses no shot sampling and is subject to numerical rounding. For $G\ge1$ measurement groups with shots, each extension takes $G(b+1)$ grouped settings under real-only measurement and $G(2b+1)$ otherwise. When the processed Hamiltonian has only an identity term ($G=0$), only the $b$ off-diagonal overlaps need measurements. These take $b$ exact queries, or $b$ real-only settings or $2b$ settings with both quadratures under sampled measurement ([Number of circuits and shots](gcim_measurements.md#number-of-circuits-and-shots)).

When the next round obtains the matrix elements of its basis, it finds those of the added chain already obtained. The other evaluated extensions are not used again, while their work stays counted in the Run and their observations stay in its data. In the example the three rounds obtain 7, 6 and 8 pairs, the 7 including the reference's diagonal element.

Without `basis_depth_limit`, examining an extension only compares chains. With it, the CX count of each examined generator is read from the compiler data of its circuit, without building the circuit, and the count is kept for later rounds. Bounded growth screens no gradients and forms no commutators $[A,A_j]$, so `gradient_norm_floor` has no effect.

#### CX count limit {#cx-count-limit}

`basis_depth_limit=D` excludes every extension whose CX count bound exceeds $D$, and a bound equal to $D$ is allowed. The bound adds the CX counts of the reference preparation and of every generator occurrence of the chain. Each of these is decomposed into one-qubit gates and CX before routing, with no cancellation between them, so the sum bounds the CX depth of the chain's preparation. An occupation or product reference counts 0. Every direct vector on $n$ qubits counts $2(2^n-2)$, including a computational basis state given as a vector, because the amplitudes are not read.

With the limit, planning raises these errors:

- `ResourceLimitError` for a supplied or matrix-product-state reference, whose count is unknown, and for a reference whose count exceeds $D$,
- `ValueError` for classical execution.

The counts are read from the generator circuits that quantum execution builds, so the limit is supported for quantum execution only. Classical bounded growth without a limit is unaffected. An extension whose generator circuit contains an instruction without a known CX count is excluded like one above $D$.

The limit changes the basis that ADAPT can reach. It is not the [native two-qubit depth](../ibm.md#native-two-qubit-depth) of the executed circuits, which `ADAPT.max_2q_depth` limits. Joint-state preparation and routing add to that depth.

#### Stop reasons {#stop-reasons}

These operational limits end bounded growth:

- `max_basis_size` or `max_iterations`: the basis reached `max_basis_size` states or `max_iterations` rounds each added a chain. A round that adds no chain ends the run with one of the reasons below, so the basis holds at most `min(max_basis_size, max_iterations + 1)` states.
- `flat_counter`: the energy changes stayed below `energy_tol` as in [Defaults and stopping](#defaults-and-stopping), with the pool size as a fixed scale in place of the number of unselected generators.
- `basis_depth_limit`: the round examined at least one extension that is not already in the basis, and every such extension exceeds `basis_depth_limit` or has no CX count.
- `parent_window_exhausted`: no parent of the round has a generator left, and every extension the round examined was already in the basis.
- `candidate_scans_exhausted`: the round examined `max_candidate_scans` extensions, all already in the basis.
- `no_admissible_candidate`: without `shots`, no evaluated extension has $\eta$ above `independence_cutoff` and a finite score. With `shots`, at least one evaluated extension passed the sampled eligibility rule and none of these has a finite score.
- `noise_inconclusive`: with `shots`, no evaluated extension passed the sampled eligibility rule.

None of these limits shows that the energy has converged or reached a requested accuracy. A small score among the examined extensions says nothing about the extensions that no round examined. An operator that is a multiple of the identity ends the run earlier, with `constant_hamiltonian` ([Energy thresholds and units](#energy-thresholds-and-units)).

When a round finds no extension to evaluate, `basis_depth_limit` takes precedence over `parent_window_exhausted`, and `parent_window_exhausted` over `candidate_scans_exhausted`. Each of these three reasons describes only the extensions the round examined. Without `shots`, a solve that keeps no overlap direction also stops the run with `no_usable_overlap_subspace`. With `shots`, a solve that the eigensolver rejects, including one that keeps no overlap direction, stops it with `invalid_sampled_evidence`. `result.stop_reason` can also hold execution states such as `pending_acquisition`, `cancelled` and `native_depth_refused`.

#### Recorded fields {#recorded-fields}

`result.history[k].candidates` lists the extensions that the round after analysis $k$ examined, in examination order. Each entry has these fields:

- `chain`, `reason`, `depth_bound` and `score`.
- `eta`, which is $\eta$, or the unclipped $\hat\eta$ with `shots`.
- `coupling`, which is $\rho$, and `gap`, which is $\delta$.
- With `shots`, also the quantities of the eligibility rule, such as `eta_sigma` ($\sigma$), `metric_epsilon` ($\epsilon$), `eta_resolution` ($R$) and `eta_margin`.

The added extension has reason `"accepted"`. `history[k].energy_decrease` and `history[k].kept_rank` give the decrease and the kept overlap rank of each solve, without clipping a rise. `result.frontier_cursor` holds, for each parent of the last round, its basis position and the next pool index it would take. Its entries are ordered so that the parent whose extension the round examined last comes last, and the next round starts after it.

Saving, loading, `run.resume()` and reanalysis at another cutoff keep the chains, the cursor and these records, examine no completed round again and obtain no matrix element twice. `result.verify` raises `ValueError` for residual and sector checks, which rebuild the default basis, while supplied-reference-energy checks and `ProjectedVerificationOptions` apply to a bounded basis.

#### Unsupported combinations {#unsupported-combinations}

`ADAPT` raises `ValueError` for `BoundedRitzGrowth` together with product-state optimization or `stop_criterion="residual_norm"`, because bounded growth keeps every angle at $\theta$ and computes no full-space residual. With `shots`, bounded growth is implemented for the default grouped measurement, whose first group's settings supply the overlap variances of the eligibility rule, and planning raises `ValueError` when termwise measurement is requested with `acquisition=PencilAcquisition(matrix_measurement="termwise", pair_preparation="controlled")`. Use the grouped measurement, or the default growth `basis_growth=None` for a termwise comparison.

#### Run limits and resume {#run-limits-and-resume}

Each round of bounded Ritz growth adds at most one chain. Including the reference, the basis has at most `min(max_basis_size, max_iterations + 1)` states. The Run checks the work of the current round once it knows which extensions to measure.

- Each new query needs one preparation and one circuit run.
- With shots, each new query also needs `shots` shots.
- With exact readout, the work of the [pair reductions](gcim_measurements.md#how-matrix-elements-are-obtained) must fit `max_products`.

If a round exceeds a circuit or shot limit, the Run stops before its first new query. When you call `run.resume()`, the Run checks all the remaining queries of the round together, as it does for a [matrix stage](#continue-and-reanalyze).

### Optional product-state optimization {#optional-product-state-optimization}

Optional optimization requires a period, an iteration count and a finite limit on total energy evaluations. The limit counts the distinct inputs that the optimizer evaluates. An input consists of the selected generators in order with their angles and, for a Pauli-insertion derivative, the position, Pauli term and sign of the insertion. All energy groups of one input, and a classical energy with its gradient, count as one evaluation. Quantum optimization uses the bounded generalized or Pauli-insertion shift rules ([Proposition 15](../mathematics.md#r15)). Classical product optimization evaluates energy and gradient together with a forward and backward sweep, sharing one Hamiltonian action per parameter point. The derivative is taken of the same generator action and normalization that build the product state.

BFGS minimizes the surrogate product energy $\langle\chi_k|A|\chi_k\rangle$ over the angles of the product state $|\chi_k\rangle$ defined in the [introduction](gcim_guide.md#gcim-and-adapt). BFGS receives this energy in the dimensionless form $(E-c)/\Omega$, with its gradient divided by $\Omega$, where $c$ is the identity component and $\Omega$ the energy scale of [Energy thresholds and units](#energy-thresholds-and-units), the same $\Omega$ in every round. The recorded energies stay in the unit of $A$, and the angles are never rescaled. BFGS stops when every derivative of this energy in the selected angles is at most $10^{-5}\Omega$ in magnitude, unless an iteration or evaluation limit or a failed line search ends it first.

This test is a stationarity heuristic. It does not bound the residual or the ground-energy error. Because the threshold grows with $\Omega$, the test is not a local precision independent of system size. With shots it applies to the estimated gradient and gives no confidence statement about the true one.

The [Method](../glossary.md#method) saved in `result.plan.method` records these settings:

- `optimize_every_m`, the optimization period in selected generators,
- `optimize_rounds_n`, the largest number of iterations of one BFGS run,
- `max_evals`, the largest total number of energy evaluations.

`result.optimizer_rounds` counts completed BFGS iterations. `result.energy_queries` counts distinct optimizer inputs against `max_evals` across all rounds. Each input counts once, even if it needs several measurement groups or the Run stops after recording the request but before completing the evaluation. `result.history` records both counters at each projected analysis.

After optimization, the projected GCiM energy is obtained by solving the pencil for the basis at the optimized angles. An input that the optimizer has already evaluated is reused without new seeds and without counting again. Different sampled energies can still lead the optimizer to different angles. SciPy's BFGS keeps no internal state that a resumed Run could restore, so after a resume it restarts from the best completed point. The result records the restart, because the search path may then differ.

### Continue and reanalyze {#continue-and-reanalyze}

`result.history` keeps the settings, choices and observations that drove each decision. Post-hoc cutoff analysis cannot rewrite that history. `run.resume()` retrieves the jobs already submitted before it starts new work, and `run.resume(reanalyze=True)` explicitly recovers an interrupted projected analysis from complete saved data. A job whose state is unknown is not submitted again.

`result.history[k].contribution_ids` lists the measurements first used in round $k$. These include the optimizer's energy evaluations since the previous selection, the matrix elements of the round's basis and the residual and screen queries that follow its analysis. With `BoundedRitzGrowth`, the round includes the new matrix elements of each extension it evaluated. Unless a main stage has been analyzed, `result.contribution_ids` lists the measurements of all rounds.

ADAPT reuses only measurements that the iteration itself requested. A [measurement submitted directly](../run_archives.md#settings-submitted-directly) stays readable in the Run and counts against its limits. If ADAPT later needs the same setting, it measures it again at additional cost. A separate submission can use a seed that would otherwise go to ADAPT, so subsequent samples can differ. Reopening keeps the choices and measurements that ADAPT has already made.

If you cancel after a preparation starts but before submission, `run.cancel().wait()` returns the last solved pencil without submitting the circuit. The preparation stays counted. To continue after an interrupted local preparation that left no saved circuit, call `run.resume(rebuild_preparations=True)`. A remote compilation that failed or was cancelled stops the Run with that status.

The first Result of a Run, a Result after `run.cancel()` and a reanalysis all come from the `analyze` of the Plan's Method. A subclass of `ADAPT` whose `analyze` sets another default, such as `overlap_cutoff`, therefore reports all of them in the same way, while the selections, the history and the allocation stay as the Run decided them at the Method's own `overlap_cutoff`.

Each ADAPT round begins with its matrix stage, which obtains the matrix elements of the current basis. Before the matrix stage of quantum ADAPT starts its first query, the Run checks a lower bound on the stage's new queries against its preparation, circuit and shot limits. It counts one preparation and one circuit for each query, and with shots `shots` shots for each query. What a query is depends on the execution:

- With exact readout, a query is one pair reduction (`pencil.pair_count`). The classical work of reducing these pairs is also checked against `max_products`.
- With shots a query is one grouped setting under the default grouped measurement (`fixed_basis.sampled_setting_count`). A query is one scalar Hadamard test only under `PencilAcquisition(matrix_measurement="termwise")` (`pencil.matrix_element_count`).

The bound leaves out the pairs of basis states that earlier stages obtained. When $s$ of the $b$ current basis states belong to earlier bases, it is the count for a complete pencil on $b$ states minus the count on $s$ states, both as given in [Number of circuits and shots](gcim_measurements.md#number-of-circuits-and-shots). Without product-state optimization each basis contains the one before it. For example, the stage that grows the basis from four to six states then has a bound of $20G$ grouped settings for $G$ measurement groups, or $11G$ under real-only measurement. When resuming a partly measured stage, ADAPT counts the queries it still needs.

If the bound exceeds a limit, the Run stops before the first query of the stage. A Run limit refusal gives the counted, requested and needed totals. Raise the limit with `run.extend_limits(...)` and continue with `run.resume()`. Before starting more work, `run.resume()` checks all remaining queries of the stage together. It excludes observations already obtained and counts an existing preparation or submitted query only once. Retrying an unchanged budget refusal therefore spends no more shots. The Run also checks the work of the remaining exact pair reductions against `ADAPT.max_products`. That limit belongs to the Method, so changing it requires a new Plan.

A gradient screen checks the missing groups needed to compare the remaining generators. An energy evaluation checks its missing groups at the current angles. The next matrix stage depends on the selected generators and angles, so the Run checks it when it starts. An energy evaluation counts against `max_evals` once even if a Run limit interrupts it. After `run.cancel()`, `run.wait()` returns the last solved pencil, if any.

`result.save(...)` and loading in the current format keep the pool, the compiler data of the selected generators (the angle-independent data from which their circuits are built) and enough observations to analyze the Result again, without planning again.

## Verify an ADAPT result {#verify-an-adapt-result}

The verification options are:

- `AdaptVerificationOptions`, passed to `result.verify(checks=...)`, selects residual, sector or supplied-reference-energy checks.
- `ProjectedVerificationOptions` checks only the saved projected data.
- For FixedGCIM, `EnergyShiftOptions.for_result` uses the original dense, CSR or CSC matrix in both classical and quantum execution. The [energy-shift check](../verification.md#two-result-energy-shift) compares complex entries and implicit zeros without a Pauli conversion or a new solve. If you change `overlap_cutoff` in one analysis, the two Ritz values may refer to different subspaces even with the same preparations.

A zero residual can belong to an excited eigenstate ([Result 17](../mathematics.md#r17)). Sector expectations are not membership proofs. The signed spin contamination keeps its sign. A sampled result carries no joint statistical coverage or ground-state claim that was not supplied with it.

The residual check of a non-sampled result reports $\sigma=\lVert(A_{\rm p}-EI)\psi\rVert_2$, where $A_{\rm p}$ is the processed Hamiltonian, $A$ after the cutoff, and $\psi$ is its normalized Ritz state. For any real $E$, some eigenvalue of $A_{\rm p}$ lies in $[E-\sigma,E+\sigma]$. The interval does not identify which eigenvalue. It is a conditional reading of the computed number in exact arithmetic, not a rigorously rounded enclosure. For the original operator it widens to $\sigma+\delta_H$, with $\delta_H$ the sum of the removed magnitudes of [Energy thresholds and units](#energy-thresholds-and-units).

`residual_tolerance` is an absolute tolerance in the unit of $A$, and it has no default, because no number suits every energy unit. With it, the check also reports `residual_threshold_met`, `pool_limited` and `stalled`. Without it, these three are reported as unavailable with a reason that names the option, and the residual and its interval are still reported. `pool_limited` and `stalled` are labels derived from the stop reason when the tolerance is not met, and do not show that the pool cannot improve the answer. A sampled result leaves the three unavailable in either case.

### Cost of verification {#cost-of-verification}

Circuit-level residual and sector checks rebuild each basis state as a full statevector of $2^n$ amplitudes on $n$ qubits. Circuit-level verification builds one Qiskit circuit for each selected generator, applied after the reference preparation, and records that construction work. Classical verification reuses the prefix states $U_r\cdots U_1|\phi_{\rm ref}\rangle$ saved with the Result, also after the Result is loaded from a file. Both accumulate the Ritz state in basis order, and both keep a basis or prefix state only until it has contributed to the sum and the next state has been evolved from it. Their check against `max_bytes` covers these states, the arrays the saved Result already holds and, for circuit-level verification, the largest gate matrix applied at once.

Before any state is computed, verification builds and decomposes, once, each circuit it will simulate. Each dense unitary in a supplied reference circuit is first replaced by its exact synthesis, whose work is counted against `max_products` and `max_bytes` before it starts and adds to the total (`_dense_synthesis.dense_synthesis_size`). The limit check then counts each decomposed $k$-qubit gate as $1+4^k+2^n(2^k+2)$ operations, for its instruction copy, its matrix, its application and two state copies. It adds $2^n$ for the reference's zero state and for each nonzero global phase. The decomposition itself and Qiskit's workspace are outside this count. With an occupation reference, the count gives these sizes:

| Check | Qubits | Operations |
| --- | --- | --- |
| Circuit-level check on the spin-adapted pool, any selection of up to eight generators | 8 | at most 91.1 million, plus the shared Pauli action of the Hamiltonian for a residual |
| One shared-index double | 12 | up to 104 million |
| One four-distinct double | 12 | up to 56.7 million |
| One pair-split double | 12 | up to 10.3 million |
| A direct-vector reference alone | 12 | about 335 million |

These counts depend on Qiskit's decomposition of the circuits. The Qiskit version and the circuits of each row, including the generator selection that gives the maximum in the row for the spin-adapted pool, were not recorded. The counts indicate the size of a check, and another Qiskit version can decompose the circuits into other gates and give other counts.

`AdaptVerificationOptions.max_products` optionally limits the counted state and operator work of verification, including the exact synthesis of dense unitaries in a supplied reference circuit. Its default `None` sets no limit on this work.
