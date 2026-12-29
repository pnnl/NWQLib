# QSP and QSVT {#qsp-and-qsvt-api}

Compute quantum signal processing (QSP) phase factors for a real Chebyshev target or a complex Laurent polynomial, and build circuits that apply the polynomial to a block-encoded matrix:

- a real Chebyshev transform
- the Hamiltonian evolution $\exp(-itA)$ by shared real quantum singular value transformation (QSVT) or by a qubitized walk
- the imaginary-time filter $\exp(-\beta(1-x))$
- the $1/x$ polynomial of the quantum linear system solver (QLS)
- the Dalzell kernel reflection

The [conventions](../../conventions.md#block-encoding-and-qsp-conventions) define the normalization and phase signs used here. Import the functions and records from `nwqlib.subroutines.qsp`, except six entries that import only from their submodule:

| Submodule | Entries |
| --- | --- |
| `nwqlib.subroutines.qsp.phases` | `chebyshev_norming_sup_bound` |
| `nwqlib.subroutines.qsp.evolution` | `QSPPreparedEvolution`, `prepare_qsp_evolution`, `qsp_evolution_error_terms`, `plan_laurent_target` |
| `nwqlib.subroutines.qsp.shortcut` | `plan_kernel_reflection` |

```python
import numpy as np
from qiskit.quantum_info import Operator
from nwqlib.subroutines.block_encoding import build_block_encoding
from nwqlib.subroutines.qsp import (
    build_real_chebyshev_encoding,
    solve_wx_qsp_phases,
)

solution = solve_wx_qsp_phases([0.0, 0.0, 0.0, 0.5])  # f = T_3 / 2
encoding = build_block_encoding(np.diag([0.6, -0.2]))  # alpha = 0.6
circuit = build_real_chebyshev_encoding(encoding, solution.phases)
stride = 2 ** (circuit.num_qubits - encoding.system_qubits)
block = Operator(circuit).data[::stride, ::stride]
print(np.round(block.real, 6))
```

```text
[[0.5      0.      ]
 [0.       0.425926]]
```

`A / alpha` is `diag(1, -1/3)`, and `T_3(x)/2` is `0.5` at `1` and `23/54 = 0.425926...` at `-1/3`. The ancilla qubits come first, so the block is read at the stride of their dimension.

## Phase synthesis

Two solvers return phase factors:

- `solve_wx_qsp_phases` synthesizes a real definite-parity Chebyshev target in the Wx convention of [Martyn et al. (2021)](https://arxiv.org/abs/2105.02859v5).
- `solve_laurent_qsp_phases` synthesizes a complex Laurent polynomial on the unit circle with a supplied strict bound below one.

Both use a canonical inverse nonlinear Fourier transform and check the returned angles by reconstructing the polynomial coefficients. [Canonical phase synthesis](../../algorithms/qsp_phase_derivation.md) derives the construction and its conventions. The transform length doubles from the smallest power of two above twice the degree until the reconstructed coefficient residual meets `residual_tolerance`. The reconstructed residual is numerical evidence, not a floating-point certificate.

The solve fails in these cases:

- A length that an ideal-arithmetic bound calls sufficient still misses the tolerance.
- The next length would exceed an explicit `max_fft`.
- The arrays of the next length would exceed `max_bytes`, which defaults to the physical memory.

::: nwqlib.subroutines.qsp.phases
    options:
      show_root_heading: false
      heading_level: 3

## Hamiltonian evolution and circuit construction

`build_qsvt_circuit` and `build_real_chebyshev_encoding` apply given Wx phases to a block encoding. The functions for the evolution $\exp(-itA)$ are:

- `build_qsp_evolution_encoding` builds a block encoding of $\exp(-itA)$ from one of a Hermitian $A$.
- `jacobi_anger_expansion` computes the polynomial of this evolution without Qiskit, for finite real `tau>0` and `0<epsilon<1`.
- `prepare_qsp_evolution` prepares the two real parity targets of the shared QSVT construction under one common scale. `residual_tolerance` limits each parity's coefficient residual, relative to the normalized target. [Phase targets of the shared routes](../../algorithms/lchs_evolution.md#shared-route-phase-target) gives the choice from a known total allowance, which differs with and without amplitude amplification.
- `qsp_evolution_error_terms` gives the error terms without a circuit.

`jacobi_anger_expansion` first finds the smallest analysis terminal `T` whose analytic Bessel remainders beyond `T` meet `epsilon`. It then returns the smallest degree whose complete tail, the omitted finite orders through `T` plus those remainders, meets `epsilon` ([Proposition 24](../../mathematics.md#r24)). The Bessel values are computed once through order `T`, and their `96*(T+2)` bytes of arrays are checked against `max_bytes` before allocation. The bounds are evaluated in ordinary binary64 arithmetic. A positive bound below the binary64 range is reported as `None` with its logarithm kept.

For a qubitized walk, these functions run in order:

1. `plan_jacobi_anger_laurent` describes the two-sided and `plan_jacobi_anger_gqet` the one-sided Laurent target of the walk, before any phase is synthesized.
2. `with_phase_allowance` attaches the residual allowance and memory limit of the phase synthesis of that target.
3. `prepare_qubitized_target` synthesizes the phases.
4. `build_qubitized_evolution` applies the result to a block encoding.

The [assumptions and limits](#assumptions-and-limits-of-the-evolution-builders) below apply to the builders.

::: nwqlib.subroutines.qsp.evolution
    options:
      show_root_heading: false
      heading_level: 3
      filters: ["!^_", "!^compiled_select_resource_law$"]

## Imaginary-time filter

`imaginary_time_expansion` and `select_imaginary_time_degree` choose the modified-Bessel polynomial of $\exp(-\beta(1-x))$ on $[-1,1]$ from a tail bound, and `prepare_imaginary_time_filter` fits its phases. [LCHS](../../algorithms/lchs.md) uses this filter for `QSPBlockEncoding(route="imaginary_gqet")` when $H$ is a multiple of the identity, so the solution needs no k quadrature.

::: nwqlib.subroutines.qsp.imaginary_time
    options:
      show_root_heading: false
      heading_level: 3

## Inverse polynomials

::: nwqlib.subroutines.qsp.inverse
    options:
      show_root_heading: false
      heading_level: 3
      filters: ["!^_"]

## Dalzell kernel reflection

::: nwqlib.subroutines.qsp.shortcut
    options:
      show_root_heading: false
      heading_level: 3
      filters: ["!^_"]

## Assumptions and limits of the evolution builders

### Hermitian assumption of `build_qsp_evolution_encoding` {#hermitian-assumption}

- `build_qsp_evolution_encoding` requires Hermitian target and encoded generators. These two assumptions support the QSVT polynomial calculus and the perturbation bound of [Gilyén et al. (2019)](https://arxiv.org/abs/1806.01838v1), Lemma 61, p. 53.
- The check of this assumption reads existing construction metadata. Real Pauli coefficients and conjugate-paired periodic shifts establish the assumption from their terms.
- For an external encoding without this metadata, the default mode assumes that the caller has checked both operators, issues a warning and records `hermitian_premise="caller_assumption"`. The numerical error bound is then conditional on that assumption. `require_hermitian_evidence=True` instead requires both metadata entries. An explicit non-Hermitian entry is rejected in either mode.
- The check does not expand a circuit or apply an operator. A dense complex128 matrix needs $16\cdot4^n$ bytes before ancillas or temporary arrays, which is 16 TiB at 20 system qubits and 16 PiB at 25. An optional numerical check of an external operator is therefore left to the caller, in the caller's representation and within the caller's resource budget. A declaration for the target alone does not establish that an approximate encoded block is Hermitian.

### Synthesis limits of the controlled passes and branches

- Controlling a parity pass of `build_qsp_evolution_encoding`, or a branch of `build_control_diagonal_generator_encoding`, synthesizes each dense `UnitaryGate` that it holds exactly, such as the unitary of a `dense_dilation` [child encoding](block_encoding.md#joint-generators-and-access-facts). With gate-wise control, which the parity control of a pass always uses, Qiskit then controls the synthesized gates at every occurrence.
- Both builders take `max_work` (default `None`, which sets no limit) and `max_bytes` (default `None`, which means the physical memory), and they check the work and bytes of those syntheses and of Qiskit's control of them before the first synthesis ([checks of the exact synthesis](../../development/dense_synthesis.md#admission-of-the-exact-synthesis)).
- `build_control_diagonal_generator_encoding` takes `dense_control_route`, whose default `"auto"` synthesizes a `dense_dilation` child encoding together with the combine qubit's control and controls the branch's diagonal rotation gate-wise ([dense control route](../../development/dense_synthesis.md#dense-control-route)). The parity control of a pass is gate-wise for every value of `dense_control_route`.
- A gate that an earlier control already synthesized or unrolled, such as a branch of a two-child joint generator, is controlled again by each pass outside this count. Neither builder counts that control. Counting it is left to the caller that composes the builders.

### Missing error bounds

- When a mathematically nonzero analytic tail is unrepresentable in binary64, the expansion's tail bounds and slack are `None`. Circuit construction remains available. The `BlockEncoding.error_bound` of the circuit and the dependent error claims of oblivious amplitude amplification (OAA) are `None`, while the known normalization, recovery scale and query counts remain available.
- A missing error bound of a child encoding propagates only to claims that depend on that child encoding.
- NaN, infinity and negative physical error inputs are invalid, not missing bounds.

## Source map

The evolution steps follow [Gilyén et al. (2019)](https://arxiv.org/abs/1806.01838v1). The [QLS source map](../../algorithms/qls_guide.md#sources-and-code-map) collects the phase-convention, phase-solving, inverse-polynomial and kernel-reflection rows. [Canonical phase synthesis](../../algorithms/qsp_phase_derivation.md) derives the inverse nonlinear Fourier transform of the Wx and Laurent solvers. The engineering constants record the solver sweeps of the [evolution targets](../../ENGINEERING_CONSTANTS.md#qsp-phase-synthesis-and-evolution-targets) and the [QLS targets](../../ENGINEERING_CONSTANTS.md#qls-1x-polynomial-and-phase-pipeline).

| Step | Source | Location | Code |
| --- | --- | --- | --- |
| Jacobi–Anger expansion of `cos(tau x)` and `sin(tau x)`, parity tails | [Gilyén et al. (2019)](https://arxiv.org/abs/1806.01838v1) | Lemma 57, Eqs. (53)-(54) | `jacobi_anger_expansion` |
| Bessel remainder beyond the analysis terminal | [Gilyén et al. (2019)](https://arxiv.org/abs/1806.01838v1) and [Pocrnic and Motlagh (2026)](https://arxiv.org/abs/2608.02734v1) | Real-argument inequality in Eq. (55) of [Gilyén et al. (2019)](https://arxiv.org/abs/1806.01838v1), derived from DLMF 10.9.4, and the Kapteyn and Watson bounds collected in [Pocrnic and Motlagh (2026)](https://arxiv.org/abs/2608.02734v1), each summed as a geometric suffix in [Proposition 24](../../mathematics.md#r24) | `jacobi_anger_expansion` |
| Parity combination with coefficients $(1/2,-i/2)$ and 3-step OAA | [Gilyén et al. (2019)](https://arxiv.org/abs/1806.01838v1) | Proof of Theorem 58, and Theorem 28 with $n=3$ | `build_qsp_evolution_encoding` |
| Child encoding error in physical time | [Gilyén et al. (2019)](https://arxiv.org/abs/1806.01838v1) | Lemma 61 | `qsp_evolution_error_terms` |
| OAA residual and amplitude-deficit bound | NWQLib | Derivation in the docstring | `qsp_evolution_error_terms` |
| Reference query scaling | [Gilyén et al. (2019)](https://arxiv.org/abs/1806.01838v1) | Corollary 60 | `jacobi_anger_expansion` |

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Childs, A. M., Kothari, R., & Somma, R. D. (2017). Quantum algorithm for systems of linear equations with exponentially improved dependence on precision. SIAM Journal on Computing, 46(6), 1920–1950. [arXiv:1511.02306v2](https://arxiv.org/abs/1511.02306v2)
- Dalzell, A. M. (2024). A shortcut to an optimal quantum linear system solver. [arXiv:2406.12086v2](https://arxiv.org/abs/2406.12086v2)
- Ehlich, H., & Zeller, K. (1964). Schwankung von Polynomen zwischen Gitterpunkten. Mathematische Zeitschrift, 86, 41–44. [doi:10.1007/BF01111276](https://doi.org/10.1007/BF01111276)
- Gilyén, A., Su, Y., Low, G. H., & Wiebe, N. (2019). Quantum singular value transformation and beyond: exponential improvements for quantum matrix arithmetics. STOC 2019. [arXiv:1806.01838v1](https://arxiv.org/abs/1806.01838v1)
- Low, G. H., & Chuang, I. L. (2019). Hamiltonian simulation by qubitization. Quantum, 3, 163. [arXiv:1610.06546v3](https://arxiv.org/abs/1610.06546v3)
- Martyn, J. M., Liu, Y., Chin, Z. E., & Chuang, I. L. (2023). Efficient Fully-Coherent Quantum Signal Processing Algorithms for Real-Time Dynamics Simulation. The Journal of Chemical Physics, 158(2), 024106. [arXiv:2110.11327v6](https://arxiv.org/abs/2110.11327v6) [doi:10.1063/5.0124385](https://doi.org/10.1063/5.0124385)
- Martyn, J. M., Rossi, Z. M., Tan, A. K., & Chuang, I. L. (2021). Grand unification of quantum algorithms. PRX Quantum, 2, 040203. [arXiv:2105.02859v5](https://arxiv.org/abs/2105.02859v5)
- Motlagh, D., & Wiebe, N. (2024). Generalized Quantum Signal Processing. PRX Quantum, 5(2), 020368. [arXiv:2308.01501v2](https://arxiv.org/abs/2308.01501v2) [doi:10.1103/PRXQuantum.5.020368](https://doi.org/10.1103/PRXQuantum.5.020368)
- Pocrnic, M., & Motlagh, D. (2026). Improved constant factors for qubitized Hamiltonian simulation. [arXiv:2608.02734v1](https://arxiv.org/abs/2608.02734v1)
- Pocrnic, M., Johnson, P. D., Katabarwa, A., & Wiebe, N. (2025). Constant-Factor Improvements in Quantum Algorithms for Linear Differential Equations. [arXiv:2506.20760v2](https://arxiv.org/abs/2506.20760v2)
- Sünderhauf, C. (2023). Generalized Quantum Singular Value Transformation. [arXiv:2312.00723v1](https://arxiv.org/abs/2312.00723v1)
- Sünderhauf, C., Németh, Z., Walayat, A., Patterson, A., & Berntson, B. K. (2025). Matrix inversion polynomials for the quantum singular value transformation. [arXiv:2507.15537v1](https://arxiv.org/abs/2507.15537v1)
