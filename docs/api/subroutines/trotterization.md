# Trotterization {#trotterization-api}

Choose the number of Trotter steps for a Pauli Hamiltonian, an evolution time and an operator-norm error budget, evaluate the product-formula error bound behind that choice, and build the product-formula circuit. Import the functions from `nwqlib.subroutines.trotterization`.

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

## The error bound

- [Childs et al. (2021)](https://doi.org/10.1103/PhysRevX.11.011020) give the first-order bound in Proposition 9, Eq. (120), and the second-order bound in Proposition 10, Eq. (121). One application of the order-`o` formula obeys `bound(t) = W_up * t**(o + 1)`.
- For an evolution at one supplied time, the step count is the smallest one allowed by the rule of [Childs et al. (2021)](https://doi.org/10.1103/PhysRevX.11.011020), Sec. V B. With $r$ steps, the total is at most `r * bound(t / r)`.
- The bound expands each commutator norm over Pauli strings by the triangle inequality, with $\lVert[P,Q]\rVert=2$ when $P$ and $Q$ anticommute and $\lVert[P,[Q,R]]\rVert=4$ when both commutators are nonzero. It upper-bounds the theorem's tail-sum norms and is not the evolution error itself.
- The prefactor `W_up` bounds the chosen expression from above and can exceed it, because it is evaluated with scaled binary64 upper products and sums followed by rational rescaling. The chosen count is minimal for `W_up`. A returned bound is rounded upward to binary64, which keeps a nonzero bound positive and the bound at the chosen count at most the budget. The bound and the step inversion use exact rationals formed from `W_up` and the binary64 time and budget, so no intermediate rounds to zero or overflows.

### Second-order bound variants

At second order, `bound_variant` chooses the Pauli-triangle expression from which the bound is evaluated:

- `bound_variant="exact_census"` uses the full Pauli-triangle expression. For $p$ ordered terms on $q$ qubits, with $w=\lceil q/64\rceil$ mask words and $e_i$ the anticommuting partners $j>i$ of term $i$, that expression tests every $k>i$, $j$ included, for each anticommuting pair. This makes $w\cdot N(A)$ word tests with $N(A)=\sum_i e_i\cdot(p-i-1)$.
- The default `"auto"` counts these word tests from the pair scan, before any nested test. It uses the full expression when the count is at most 1,300,000,000 (`nwqlib.subroutines.trotterization.error_budget.EXACT_CENSUS_WORD_TESTS`) and `"relaxed_prefix"` above it. Linear combination of Hamiltonian simulation (LCHS) contracts $K$ node weightings with the same masks and compares $N(A)\cdot\max(w,K)$ with the same threshold ([LCHS product-formula planning](../../algorithms/lchs.md#product-formula-planning)).
- `bound_variant="relaxed_prefix"` uses pair tests and weighted degrees only. It replaces each nested sum of coefficient magnitudes by $\min(S_i,D_i+D_j-a_i)$, where $a_i$ is the coefficient magnitude of term $i$, $S_i$ the sum of the coefficient magnitudes of the later terms and $D_v$ the sum of the coefficient magnitudes of the terms that anticommute with term $v$. It can choose more steps than the full expression. [Proposition 36](../../mathematics.md#r36) gives the proof. Its work is `w*P+2*p+4*E`, with `P = p(p-1)/2` possible pairs and E anticommuting pairs.

The full expression costs `w*(P+N(A))` word tests and `E+N(A)` contraction visits and forms its nested masks 32 pairs at a time.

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

## Cost and limits

A coefficient or fixed-step bound above the largest binary64 number raises `ValueError`.

The keyword arguments `max_work` (default `None`, which sets no limit) and `max_bytes` (default `None`, which means the physical memory) limit the Pauli commutation table, the anticommuting pairs and nested commutation indicators from which the bound is evaluated. They are checked as follows:

| Checked quantity | Limit | When |
| --- | --- | --- |
| Label conversion, $128\cdot p\cdot(q+1)$ bytes | `max_bytes` | Before the labels are converted |
| Pair rows | `max_bytes` | As the rows grow |
| Label conversion and pair scan | `max_work` | Before the labels are converted |
| Work of the chosen expression | `max_work` | After the pair scan and before any nested test |
| Dominant arrays of the chosen expression, $272\cdot p+16\cdot p\cdot w+8\cdot E$ bytes, plus $16\cdot p$ for the relaxation or $40\cdot T\cdot w$ for the largest tile of nested masks of the full expression | `max_bytes` | After the pair scan and before any nested test |

The largest tile holds `T = max_i min(32, e_i)*(p-i-1)` mask entries, zero when no pair anticommutes.

- The Pauli commutation table stores the anticommuting pairs as one row of later partners per term, so its storage grows with the number of anticommuting pairs. The full expression forms its nested masks one tile of pairs at a time.
- A rejection reports the required work or bytes and the limit. For the full second-order expression, chosen or requested, it also states the work or bytes of `bound_variant="relaxed_prefix"`, which can be requested explicitly. A limit never changes the chosen expression.

## Common time grid of QPE powers

A quantum phase estimation (QPE) trajectory on a common time grid uses a common step duration for all positive powers. Each prefix repeats that step to reach its own power position. At each requested power, the circuit prefix, meaning all steps up to that power position, is checked against that power's allowance for the sum of the product-formula, pruning, time-displacement, identity-phase and rotation-angle error bounds. The [QPE implementation map](../../algorithms/qpe.md#implementation-map) lists where controlled product-formula powers use these bounds.

- `val(tau)` denotes the exact real value of the stored binary64 time unit, and a nonnegative integer power `p` targets the time `p * val(tau)`.
- If $h$ is the exact real value of the binary64 step that the circuit uses and $r$ is its cumulative count, the second-order product-formula bound is $r\,W_{\rm up}|h|^3$, using the second-order prefactor for the ordered Pauli terms kept after pruning. The discrepancy between $r\cdot h$ and the target contributes a separate operator bound.
- A complete controlled-power bound also includes pruning and the applicable identity-phase and rotation-angle formation terms. The `common_*` fields of `TrotterStepSelection` record this choice.
- The first step count inverts only the product-formula and pruning terms, so rounding can push a complete bound above its allowance. The selection then checks at most two larger counts on the same grid and uses a count only when every complete bound fits its allowance ([Commutator count and common step](../../algorithms/qpe.md#commutator-count-and-common-step)). A rejection shows that this rule confirmed no count, not that the target error is unattainable.

## Proposition numbering

Unless marked as [arXiv:1912.08854v3](https://arxiv.org/abs/1912.08854v3), every proposition, equation and section number on this page and in the docstrings follows the Phys. Rev. X version of [Childs et al. (2021)](https://doi.org/10.1103/PhysRevX.11.011020). The preprint [arXiv:1912.08854v3](https://arxiv.org/abs/1912.08854v3), titled "A Theory of Trotter Error", numbers the same results Proposition 15/Eq. (145) (p. 38), Proposition 16/Eq. (152) (p. 39) and Sec. 5.2 (p. 40).

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Childs, A. M., Su, Y., Tran, M. C., Wiebe, N., & Zhu, S. (2021). Theory of Trotter error with commutator scaling. Physical Review X, 11, 011020. [doi:10.1103/PhysRevX.11.011020](https://doi.org/10.1103/PhysRevX.11.011020) [arXiv:1912.08854v3](https://arxiv.org/abs/1912.08854v3)
