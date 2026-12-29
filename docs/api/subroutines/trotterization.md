# Trotterization {#trotterization-api}

Choose the number of Trotter steps for a Pauli Hamiltonian, an evolution time and an operator-norm error budget, evaluate the product-formula error bound behind that choice, and build the product-formula circuit. For a small number of qubits, a [signed transport certificate](#signed-transport) can also decide a budget at repetition counts that you name, often far below the selected count. Import the functions from `nwqlib.subroutines.trotterization`.

```python
from qiskit.quantum_info import SparsePauliOp
from nwqlib.subroutines.trotterization import (
    build_trotter_evolution_circuit,
    select_trotter_step_count,
)

H = SparsePauliOp(["XI", "ZZ"], [0.5, 0.5])
selection = select_trotter_step_count(H, time=2.0, error_budget=0.01, order=2)
print(selection.step_count, round(selection.bound_value, 10))
circuit = build_trotter_evolution_circuit(H, selection)
print(selection.synthesis_method, circuit.num_qubits)
```

```text
8 0.0078125
suzuki_trotter 2
```

The second-order coefficient of this $H$ is $1/16$, and 8 is the smallest $r$ with $(1/16)\cdot2^3/r^2\le0.01$.

To compare this circuit with a reference matrix, use `qiskit.quantum_info.Operator(circuit.decompose())`. Qiskit 2.6.0 and 2.6.2 evaluate the undecomposed `Operator(circuit)` from the exact exponential of the `PauliEvolutionGate`. For the example above, the decomposed circuit differs from `scipy.linalg.expm(-2j * H.to_matrix())` by about 0.004286 in operator norm on Qiskit 2.6.2. The undecomposed comparison agrees to roundoff.

To use fourth order, pass `order=4` when selecting the step count. This example uses the same Hamiltonian at a tighter error budget.

```python
fourth = select_trotter_step_count(H, time=2.0, error_budget=1e-6, order=4)
fourth_circuit = build_trotter_evolution_circuit(H, fourth)
print(fourth.step_count, fourth.bound_variant, f"{fourth.bound_value:.3g}")
```

```text
35 two_block 9.33e-07
```

The two terms anticommute. The fourth-order commutator bound gives 35 repetitions of five Strang stages each. The fourth-order norm bound gives 66 repetitions, and the second-order bound gives 708 repetitions of one Strang stage each. These bounds cover the ideal product formula. To assess the accuracy of a hardware run, account separately for changes introduced by compilation and for noise on the device.

## The error bound

- [Childs et al. (2021)](https://doi.org/10.1103/PhysRevX.11.011020) give the first-order bound in Proposition 9, Eq. (120), and the second-order bound in Proposition 10, Eq. (121). One application of the order-`o` formula obeys `bound(t) = W_up * t**(o + 1)`.
- For an evolution at one supplied time, the step count is the smallest one allowed by the rule of [Childs et al. (2021)](https://doi.org/10.1103/PhysRevX.11.011020), Sec. V B. With $r$ steps, the total is at most `r * bound(t / r)`.
- At orders 1 and 2, the bound expands each commutator norm over Pauli strings by the triangle inequality, with $\lVert[P,Q]\rVert=2$ when $P$ and $Q$ anticommute and $\lVert[P,[Q,R]]\rVert=4$ when both commutators are nonzero. Scaled binary64 upper products and sums followed by rational rescaling bound this expression from above.
- At each supported order $p$, the selector chooses the smallest integer $r\ge1$ with $W_\mathrm{up}t^{p+1}/r^p\le\varepsilon$ for its computed upper coefficient $W_\mathrm{up}$. It compares exact rational values and rounds the reported bound upward to binary64. A positive bound stays positive and the selected bound stays within the supplied budget.

### Second-order bound variants

At second order, `bound_variant` chooses the Pauli-triangle expression from which the bound is evaluated:

- `bound_variant="exact_census"` uses the full Pauli-triangle expression. For $p$ ordered terms on $q$ qubits, with $w=\lceil q/64\rceil$ mask words and $e_i$ the anticommuting partners $j>i$ of term $i$, that expression tests every $k>i$, $j$ included, for each anticommuting pair. This makes $w\cdot N(A)$ word tests with $N(A)=\sum_i e_i\cdot(p-i-1)$.
- The default `"auto"` counts these word tests from the pair scan, before any nested test. It uses the full expression when the count is at most 1,300,000,000 (`nwqlib.subroutines.trotterization.error_budget.EXACT_CENSUS_WORD_TESTS`) and `"relaxed_prefix"` above it. Linear combination of Hamiltonian simulation (LCHS) contracts $K$ node weightings with the same masks and compares $N(A)\cdot\max(w,K)$ with the same threshold ([LCHS product-formula planning](../../algorithms/lchs_limits.md#product-formula-planning)).
- `bound_variant="relaxed_prefix"` uses pair tests and weighted degrees only. It replaces each nested sum of coefficient magnitudes by $\min(S_i,D_i+D_j-a_i)$, where $a_i$ is the coefficient magnitude of term $i$, $S_i$ the sum of the coefficient magnitudes of the later terms and $D_v$ the sum of the coefficient magnitudes of the terms that anticommute with term $v$. It can choose more steps than the full expression. [Proposition 36](../../mathematics.md#r36) gives the proof. Its work is `w*P+2*p+4*E`, with `P = p(p-1)/2` possible pairs and E anticommuting pairs.

The full expression costs `w*(P+N(A))` word tests and `E+N(A)` contraction visits and forms its nested masks 32 pairs at a time.

### Fourth and higher even orders

At every even order $p\ge4$, `bound_variant="auto"` evaluates the norm bound below and the [connected-support bound](#connected-support-bound), and at order 4 also the two-block bound, and uses the smallest coefficient. For the two-block bound, it checks whether the nonzero Pauli terms, in their supplied order, form at most two contiguous blocks of qubit-wise commuting terms. Within each block, all nonidentity letters on a given qubit must use the same axis. The first block ends immediately before the first incompatible term. If all terms fit in one block, the ideal splitting error is zero. If two blocks suffice, the [fourth-order commutator bound](../../mathematics.md#fourth-order-suzuki-bound-for-two-pauli-blocks) applies. A structural bound that does not apply, or whose evaluation does not fit an explicit `max_work` or `max_bytes`, is left out of the automatic choice, and the norm bound is used when it fits. Use `bound_variant="two_block"` or `"connected_tree"` to require one structural bound, which raises `ValueError` or `ResourceLimitError` when it does not apply or fit, or `"suzuki_norm"` to request the norm bound alone. The circuit always uses the original term order.

The norm bound uses $\lambda=\sum_j|c_j|$ for $H=\sum_j c_j P_j$. With at most one nonzero term the formula is exact. A circuit with $r$ repetitions contains $r\,5^{p/2-1}$ Strang stages before gate merging. Compare that total when choosing an order. The selector reports an unavailable estimate if the stage count of a single step exceeds `sys.maxsize`.

To derive the bound, let $A_p$ be the sum of the absolute durations of the Strang stages in one order-$p$ step of unit duration. Start from $A_2=1$. At recursion level $k=4,6,\ldots,p$, four copies of the previous step have duration $u_k=1/(4-4^{1/(k-1)})$ and one has duration $1-4u_k$. This gives $A_k=(4u_k+|1-4u_k|)A_{k-2}$. The recursion and its order conditions are given in [Childs et al., arXiv:1912.08854v3, Sec. 2.3, Eq. (14)](https://arxiv.org/pdf/1912.08854v3#page=12).

The exact evolution and the order-$p$ step have the same derivatives at time zero through degree $p$. Along real time, their derivatives of degree $p+1$ have norms at most $\lambda^{p+1}$ and $(A_p\lambda)^{p+1}$, respectively. For the product, the Leibniz rule distributes the derivatives over its exponential factors. Each derivative on a factor contributes its generator norm times its absolute time coefficient, and all undifferentiated exponentials are unitary. The multinomial sum therefore gives the stated power of $A_p\lambda$. Adding the two integral Taylor remainders for a step of duration $h=t/r$ and summing the errors of the $r$ unitary steps gives

$$\left\|S_p(t/r)^r-e^{-itH}\right\|\leq \frac{\lambda^{p+1}(1+A_p^{p+1})}{(p+1)!}\,\frac{t^{p+1}}{r^p}.$$

The selector rounds each root $4^{1/(k-1)}$ upward before computing $A_p$. The factor $4u_k+|1-4u_k|=8u_k-1$ increases with that root, so this gives an upper coefficient for the displayed bound. `bound_value` covers splitting error with exact Suzuki coefficients and exact term exponentials. Floating-point rotation angles, compiler approximations and device noise require separate accounting. `dense_trotter_bound_coefficient` evaluates the first- and second-order commutator expressions.

### Connected-support bound {#connected-support-bound}

The norm bound grows as $\lambda^{p+1}$, so its step count grows with the number of terms even when each term anticommutes with only a few others. The connected-support bound keeps one factor $\lambda$ and replaces the others by the anticommuting weight around a single term. Write $w_a=|c_a|$, and let $D$ be at least the largest summed weight $\sum_b w_b$ of the terms $b$ that anticommute with one term $a$ of nonzero weight. For the Lie formula ($p=1$, $A_1=1$) and every even order $p$,

$$\left\|S_p(t/r)^r-e^{-itH}\right\|\leq \frac{2^p(p+1)^{p-1}A_p^{p+1}\lambda D^p}{(p+1)!}\,\frac{t^{p+1}}{r^p}.$$

NWQLib derives the one-step coefficient from Theorem 1, Eqs. (6) and (9)–(10), of [Schubert and Mendl, arXiv:2306.10603v2](https://arxiv.org/abs/2306.10603v2). The theorem bounds the error by a sum of norms of nested commutators. At its pivot $s=1$, with the individual Pauli exponentials listed in application order, NWQLib bounds that sum from above by counting connected terms, so the result can exceed the theorem's own sum. A nested commutator of Pauli terms is nonzero only when the anticommutation graph of its $p+1$ terms is connected, and its norm is then at most $2^p$ times the product of their weights. Such a graph contains a spanning tree, and there are $(p+1)^{p-1}$ labelled trees. Choose a root. Sum over the term at one nonroot leaf, then remove that leaf. Each of the $p$ successive sums contributes a factor of at most $D$, and summing over the term at the root gives $\lambda$. To compute $D$, NWQLib first sums the weights for each nonidentity Pauli letter at each qubit. A second pass bounds each term’s neighbor weight by adding the weights of conflicting letters at its occupied qubits. A neighbor can contribute at several qubits. For each term $a$, the smaller of this sum and $\lambda-w_a$ is still an upper bound. The largest of these upper bounds gives $D$.

For a chain with nearest-neighbor terms, $D$ does not grow with the length of the chain, while $\lambda$ does. On an open chain of 16 qubits with $Z_jZ_{j+1}$ bonds of coefficient 1, then fields $0.8X_j$, then fields $0.37Z_j$, at $t=0.9$ and budget $10^{-6}$, sixth order needs 768 repetitions with the norm bound and 546 with the connected-support bound:

```python
n = 16
label = lambda sites, letter: "".join(letter if q in sites else "I" for q in reversed(range(n)))
chain = SparsePauliOp.from_list(
    [(label({j, j + 1}, "Z"), 1.0) for j in range(n - 1)]
    + [(label({j}, "X"), 0.8) for j in range(n)]
    + [(label({j}, "Z"), 0.37) for j in range(n)]
)
for variant in ("suzuki_norm", "connected_tree", "auto"):
    sixth = select_trotter_step_count(chain, time=0.9, error_budget=1e-6, order=6, bound_variant=variant)
    print(variant, sixth.step_count, sixth.bound_variant)
```

```text
suzuki_norm 768 suzuki_norm
connected_tree 546 connected_tree
auto 546 connected_tree
```

When the terms form two contiguous qubit-wise commuting blocks, the order-4 two-block bound is usually the smallest. Without the $0.37Z_j$ fields, the same 16-qubit chain needs 131 fourth-order repetitions with the two-block bound, 735 with the connected-support bound and 1,534 with the norm bound.

## Signed transport certificate {#signed-transport}

The bounds above add the norms of the $r$ one-step errors. When the error of one step is undone in part by the next steps, the error of the whole product can be much smaller than that sum. `signed_transport_bound` encloses $\lVert S_p(t/r)^r-e^{-itH}\rVert$ at one repetition count $r$ while keeping the signs of the one-step errors, and `select_signed_transport_steps` decides a budget at each repetition count in a list that you give. Both apply to the ideal product of `select_trotter_step_count` with the same term order, and neither is used by `bound_variant="auto"`.

For three Ising spins with bonds of coefficient 1 and transverse fields 0.8, at $t=0.9$, budget $10^{-6}$ and order 4, the certificate proves 14 repetitions sufficient and 13 insufficient, where the selector's bound needs 65:

```python
from nwqlib.subroutines.trotterization import select_signed_transport_steps

ising = SparsePauliOp.from_list([("ZZI", 1.0), ("IZZ", 1.0), ("XII", 0.8), ("IXI", 0.8), ("IIX", 0.8)])
chosen = select_signed_transport_steps(ising, time=0.9, error_budget=1e-6, candidates=(13, 14), order=4, degree=12)
print([bound.decision for bound in chosen.bounds], chosen.step_count)
at_14 = chosen.bounds[-1]
print(f"{at_14.lower:.3e} {at_14.upper:.3e} {at_14.unsigned_upper:.3e}")
print(select_trotter_step_count(ising, time=0.9, error_budget=1e-6, order=4).step_count)
```

```text
['excluded', 'sufficient'] 14
9.641e-07 9.708e-07 2.944e-06
65
```

The error at 14 repetitions lies between `lower` and `upper`. `unsigned_upper`, the sum of the step-error norms of the same local model, is above the budget. `chosen.minimal` is False because counts 1 to 12 were not tested. With `candidates=range(1, 15)`, it becomes True only if every smaller count is excluded. A small count can stay undetermined at this degree, because its long steps leave a large Taylor remainder.

### How the enclosure is formed

With $h=t/r$, $U=e^{-ihH}$ and $V=S_p(h)$, the global error is $V^r-U^r=\sum_{j<r}U^{r-1-j}(V-U)V^j$. The certificate approximates the one-step error $V-U$ by a Pauli polynomial $F$ and the exact step $U$ by a contraction $B$, and forms

$$L_r=\sum_{j<r}B^{\,r-1-j}FB^{\,j}$$

in $O(\log(1+r))$ binary compositions. Each composition uses at most three sparse polynomial products. The norm is taken after summing the signed terms. $F$ is the part of degrees $p+1$ to $d$ of the difference between the Taylor polynomials of $V$ and $U$ in $h$, with Taylor degree $d$ (`degree`, default $p+8$). The polynomial of $V$ is the product of the exponential series of the Strang occurrences, and each higher order combines five copies of the lower-order polynomial, so no Suzuki stage is expanded. With $\lVert L_r\rVert\in[l,u]$, the global error lies in $[\max(0,l-R),\min(2,u+R)]$, where

$$R=r\,b+\binom{r}{2}\delta^2+r(r-1)\beta f$$

collects the truncation $b$ of one step (the Taylor remainders and the arithmetic radius of $F$), the change from replacing $V^j$ by $U^j$ with $\lVert V-U\rVert\le\delta$, and the change from replacing $U$ by $B$ with $\lVert U-B\rVert\le\beta$ and $\lVert F\rVert\le f$. These are `local_remainder`, `nonlinear_remainder` and `transport_remainder` of the record. The norm of a Pauli polynomial $Z$ is enclosed from $Y=(Z^\dagger Z)^k$ with $k$ = `gram_power`. The identity coefficient of $Y$ gives the lower end and the sum of its coefficient magnitudes the upper end, each to the power $1/(2k)$. The coefficients are exact rationals rounded to 160 significant bits relative to the one-norm of their polynomial, and every rounding is added to a tracked radius, so the enclosure covers the arithmetic.

A count is `"sufficient"` when `decision_upper`, the smaller of `upper` and `unsigned_upper`, is at most the budget, `"excluded"` when `lower` exceeds it and `"undetermined"` otherwise. `limiting_term` names the largest part of the enclosure. When it is `"local"`, a larger `degree` can lower the Taylor remainder in it, and when it is `"enclosure_width"`, a larger `gram_power` can narrow the norm enclosure of $L_r$. Neither guarantees a narrower total enclosure, because the arithmetic radius and the other terms remain.

### Cost and size

Every polynomial is a set of Pauli labels. With $g$ the binary rank of the term labels, a polynomial holds at most $2^g$ labels, and a product of two polynomials with $S$ labels each takes $S^2$ coefficient products. `max_work` limits the coefficient products of the whole call, and `max_bytes` the live polynomials, estimated at 256 bytes per label for $3(d+1)+12$ polynomials of the largest support reached. Each sparse product is checked before it runs. A product that would exceed a limit stops the calculation, and the record has `status="resource_limited"`, the work and largest support consumed so far, the stage that stopped (`limit_stage`) and the reason. Later counts of a selection are not attempted.

On open chains of $n$ qubits with $Z_jZ_{j+1}$ bonds of coefficient 1 and fields $0.8X_j$, the rank is $2n-1$. The polynomials reached all $2^{2n-1}$ labels at 4 and 5 sites. The table gives one `select_signed_transport_steps` call per row, single-threaded with CPython 3.14.10 on an Apple arm64 computer, at $t=0.9$ and budget $10^{-6}$, with `gram_power=8` in the first four rows and 2 in the others. The last column is the count of `select_trotter_step_count` at the same order.

| Chain | Order, degree | Decisions | Work and time | Selector |
| --- | --- | --- | --- | --- |
| 4 sites | 2, 3 | 800 undetermined, 1,200 and 1,685 sufficient | 612,133 products, 3.7 s | 1,685 |
| 4 sites | 4, 10 | 16, 20 and 24 sufficient | 626,699 products, 4.0 s | 80 |
| 5 sites | 4, 10 | 16 undetermined, 20 sufficient | 5,412,127 products, 33.2 s | 93 |
| 4 sites with fields $0.37Z_j$ added | 4, 12 | 16 and 20 sufficient | 4,684,173 products, 36.2 s | 308 |
| 6, 8, 16 and 32 sites | 2, 3, at $r=2$ | Stopped by `max_work=200_000` after 48,914, 19,689, 198,715 and 199,090 products, with largest supports of 1,486, 1,122, 4,526 and 15,226 labels | Under 3 s each | 2,205, 2,624, 3,869 and 5,581 |

At four sites on the transverse-field chain, the certificate proves 16 fourth-order repetitions sufficient. At five sites it proves 20 sufficient. At the same five sites, the Taylor remainder leaves the result for 16 repetitions undetermined (`limiting_term="local"`). The reported enclosures for the first four rows contain the errors found independently with dense matrices. In the 6- to 32-site trials, the work limit stopped the calculation. Each extra site adds two to the binary rank of the transverse-field chain, so the upper limit on the number of labels increases fourfold. The cost of a product depends on the labels its two factors actually contain.

## Functions and records

::: nwqlib.subroutines.trotterization.select_trotter_step_count
    options:
      heading_level: 3

::: nwqlib.subroutines.trotterization.build_trotter_evolution_circuit
    options:
      heading_level: 3

::: nwqlib.subroutines.trotterization.trotter_bound_coefficient
    options:
      heading_level: 3

::: nwqlib.subroutines.trotterization.evaluate_trotter_bound
    options:
      heading_level: 3

::: nwqlib.subroutines.trotterization.dense_trotter_bound_coefficient
    options:
      heading_level: 3

::: nwqlib.subroutines.trotterization.TrotterStepSelection
    options:
      heading_level: 3

::: nwqlib.subroutines.trotterization.signed_transport_bound
    options:
      heading_level: 3

::: nwqlib.subroutines.trotterization.select_signed_transport_steps
    options:
      heading_level: 3

::: nwqlib.subroutines.trotterization.SignedTransportBound
    options:
      heading_level: 3

::: nwqlib.subroutines.trotterization.SignedTransportSelection
    options:
      heading_level: 3

## Cost and limits

A coefficient or fixed-step bound above the largest binary64 number raises `ValueError`.

The keyword arguments `max_work` (default `None`, no limit) and `max_bytes` (default `None`, the physical memory) apply before label conversion. For $p$ terms on $q$ qubits, the higher-order norm bound counts $16p(q+1)+p$ units of label preparation and coefficient work and checks $128p(q+1)$ bytes for label conversion. At order 4 the two-block scan adds $3p(q+1)+4q$ work units and stores two axes and two integer coefficient sums per qubit. The connected-support bound adds $2pq+2p+4q$ work units and checks $128p(q+1)+128p+128q$ bytes for its site weights. No term pairs or nested commutators are enumerated. Orders 1 and 2 also check the cost of their commutation tables as follows:

| Checked quantity | Limit | When |
| --- | --- | --- |
| Label conversion, $128\cdot p\cdot(q+1)$ bytes | `max_bytes` | Before the labels are converted |
| Pair rows | `max_bytes` | As the rows grow |
| Label conversion and pair scan | `max_work` | Before the labels are converted |
| Work of the chosen expression | `max_work` | After the pair scan and before any nested test |
| Dominant arrays of the chosen expression, $272\cdot p+16\cdot p\cdot w+8\cdot E$ bytes, plus $16\cdot p$ for the relaxation or $40\cdot T\cdot w$ for the largest tile of nested masks of the full expression | `max_bytes` | After the pair scan and before any nested test |

The largest tile holds `T = max_i min(32, e_i)*(p-i-1)` mask entries, zero when no pair anticommutes.

- The Pauli commutation table stores the anticommuting pairs as one row of later partners per term, so its storage grows with the number of anticommuting pairs. The full expression forms its nested masks one tile of pairs at a time.
- For the full second-order expression, a rejection states the required work or bytes and the limit. It also gives the cost of `bound_variant="relaxed_prefix"`, which can be requested explicitly.

## Common time grid of QPE powers

A quantum phase estimation (QPE) trajectory on a common time grid uses a common step duration for all positive powers. Each prefix repeats that step to reach its own power position. At each requested power, the circuit prefix, meaning all steps up to that power position, is checked against that power's allowance for the sum of the product-formula, pruning, time-displacement, identity-phase and rotation-angle error bounds. The [QPE implementation map](../../algorithms/qpe_guide.md#implementation-map) lists where controlled product-formula powers use these bounds.

- `val(tau)` denotes the exact real value of the stored binary64 time unit, and a nonnegative integer power `p` targets the time `p * val(tau)`.
- If $h$ is the exact real value of the binary64 step that the circuit uses and $r$ is its cumulative count, the second-order product-formula bound is $r\,W_{\rm up}|h|^3$, using the second-order prefactor for the ordered Pauli terms kept after pruning. The discrepancy between $r\cdot h$ and the target contributes a separate operator bound.
- A complete controlled-power bound also includes pruning and the applicable identity-phase and rotation-angle formation terms. The `common_*` fields of `TrotterStepSelection` record this choice.
- The first step count inverts only the product-formula and pruning terms, so rounding can push a complete bound above its allowance. The selection then checks at most two larger counts on the same grid and uses a count only when every complete bound fits its allowance ([Commutator count and common step](../../algorithms/qpe_limits.md#commutator-count-and-common-step)). A rejection shows that this rule confirmed no count, not that the target error is unattainable.

## Proposition numbering

Unless marked as [arXiv:1912.08854v3](https://arxiv.org/abs/1912.08854v3), every proposition, equation and section number on this page and in the docstrings follows the Phys. Rev. X version of [Childs et al. (2021)](https://doi.org/10.1103/PhysRevX.11.011020). The preprint [arXiv:1912.08854v3](https://arxiv.org/abs/1912.08854v3), titled "A Theory of Trotter Error", numbers the same results Proposition 15/Eq. (145) (p. 38), Proposition 16/Eq. (152) (p. 39) and Sec. 5.2 (p. 40).

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Childs, A. M., Su, Y., Tran, M. C., Wiebe, N., & Zhu, S. (2021). Theory of Trotter error with commutator scaling. Physical Review X, 11, 011020. [doi:10.1103/PhysRevX.11.011020](https://doi.org/10.1103/PhysRevX.11.011020) [arXiv:1912.08854v3](https://arxiv.org/abs/1912.08854v3)
- Schubert, A., & Mendl, C. B. Trotter error with commutator scaling for the Fermi-Hubbard model. [arXiv:2306.10603v2](https://arxiv.org/abs/2306.10603v2)
