# References

This page lists the bibliographic references and equation locations for NWQLib's algorithms, subroutines, and research comparisons. Each algorithm guide explains which constructions are implemented and which assumptions apply. Entries marked as background describe related work rather than an available method. Equation numbers refer to the linked paper versions.

## Where each source is used

Each page below gives the paper, equation or section behind the implemented steps. The algorithm guides and the pages on block encoding, linear combinations of unitaries (LCU), state preparation and Pauli decomposition also name the code that computes each step and state where NWQLib departs from the paper.

| Topic | Source map |
| --- | --- |
| Finite Pauli expectation and binary inference | [Expectation guide](algorithms/expectation_guide.md#source-and-code-map) |
| Chebyshev Lanczos | [Lanczos guide](algorithms/lanczos_guide.md#source-and-code-map) |
| Linear combination of Hamiltonian simulation (LCHS) | [LCHS guide](algorithms/lchs_guide.md#source-map) |
| Estimators of quantum phase estimation (QPE), product-formula powers and coherent QPE | [QPE guide](algorithms/qpe_guide.md#implementation-map), [Trotterization](api/subroutines/trotterization.md), [Coherent QPE](api/subroutines/qpe.md#source-map) |
| Quantum linear system solver (QLS), quantum signal processing (QSP) phases and quantum singular value transformation (QSVT) evolution | [QLS guide](algorithms/qls_guide.md#sources-and-code-map), [QSP and QSVT](api/subroutines/qsp.md) |
| Generator-coordinate-inspired method (GCiM) and ADAPT-GCiM | [GCiM guide](algorithms/gcim_guide.md#source-and-code-map), [Fermionic pools](api/subroutines/fermionic_pool.md#compact-generator-circuits) |
| Quantum-selected configuration interaction (QSCI), its selection, configuration recovery and preparations | [QSCI guide](algorithms/qsci_guide.md#sources-and-code-map) |
| Quantum Hamiltonian descent (QHD), its augmented-Lagrangian layer and box refinement | [QHD guide](algorithms/qhd_guide.md#source-map) |
| Block encodings, LCU, state preparation, Pauli decomposition and Pauli evolution | [Block encoding](api/subroutines/block_encoding.md#source-map), [LCU](api/subroutines/lcu.md#source-map), [State preparation](api/subroutines/state_preparation.md#source-map), [Pauli decomposition](api/subroutines/pauli_decomposition.md#source-map), [Hamiltonian evolution](api/subroutines/hamiltonian_evolution.md#source-map) |
| Selected blocks, CX formulas and fault-tolerant resource models | [Compose blocks](blocks.md#source-map), [Exact dense synthesis](development/dense_synthesis.md#source-map), [Estimate resources](resources.md#source-map), [Estimate fault-tolerant resources](fault-tolerant-resources.md#models-and-sources) |
| Bounds, resource formulas and error budgets, with the proof or source of each | [Mathematics](mathematics.md) |
| Operator conventions: Pauli order, Jordan–Wigner images, double factorization | [Inputs](inputs.md#conventions-and-derivations) |
| Scientific example notebooks | [Examples](examples.md#scientific-notebooks) and [Scientific examples](#scientific-examples) below |

The rules for saving, loading, running and backends come from NWQLib's design and have no paper source. [Design rationale](development/design_rationale.md) indexes the failure each one prevents and the page that defines it.

## Expectation and sampling

- Hoeffding, W. (1963). Probability Inequalities for Sums of Bounded Random Variables. Journal of the American Statistical Association, 58(301), 13–30. [doi:10.1080/01621459.1963.10500830](https://doi.org/10.1080/01621459.1963.10500830)
    - A scan of the journal pages is at [www.cs.rpi.edu](https://www.cs.rpi.edu/academics/courses/spring06/random/hoefding.pdf). Page numbers below are journal pages.
    - Theorem 1, Eq. (2.3), p. 15: P(mean - mu >= t) <= exp(-2 n t^2) for independent 0 <= X_i <= 1 and 0 < t < 1 - mu. The paragraph after Eq. (2.4) on that page replaces t by t/(b-a) when a <= X_i <= b, so outcomes in [-1,1] give exp(-n t^2/2).
    - Theorem 2, Eq. (2.6), p. 16: both bounds directly for every t > 0, with b_i - a_i = 1 or 2.
    - Eq. (1.4), p. 13: the lower tail, which doubles the bound for a two-sided deviation.
    - Eq. (2.18), p. 18, and its surrounding paragraph extend Theorems 1 and 2 to centered partial sums that form a martingale. This extension covers the fixed conditional-mean assumption used in [Proposition 1](mathematics.md#r1).
    - The shot counts and binary intervals of the Expectation method cite Theorem 1, and the Lanczos Gram sampling bound cites Theorem 2.
    - The count screen that accepts a stall-split valley in QHD box refinement applies Theorem 1 with both tails and a union bound over cells and levels.
    - Eqs. (4.11) and (4.16), p. 22, in the proof of Theorem 2: the exponential bound behind that count screen. The paper notes that this proof also gives a direct derivation of Eq. (2.3).
    - The Hoeffding bound for the coverage of QHD's selected regions ([Proposition 49](mathematics.md#r49)) applies Theorem 1 and Eqs. (1.4), (2.3) with a union bound over contiguous index intervals and levels, using half the total failure budget.
    - NWQLib's binary inference uses the bounded-variable convention X in [-1,1]. Weighted Pauli sums apply the triangle inequality and a union bound over the predeclared setting family.
    - Sampling-model assumptions and binary64 evaluation remain explicit, as described in the [expectation guide](algorithms/expectation_guide.md).

- Clopper, C. J., & Pearson, E. S. (1934). The Use of Confidence or Fiducial Limits Illustrated in the Case of the Binomial. Biometrika, 26(4), 404–413. [doi:10.1093/biomet/26.4.404](https://doi.org/10.1093/biomet/26.4.404)
    - The Clopper–Pearson bound for the coverage of QHD's selected regions uses one-sided binomial-test inversion, with a union bound over all candidate joint boxes and levels. It receives the other half of the failure budget in [Proposition 49](mathematics.md#r49).

## ADAPT-VQE

Gradient measurement references distinguish generator-spectrum assumptions, commuting measurement groups, and shot costs.

- Grimsley, H. R., Economou, S. E., Barnes, E., & Mayhall, N. J. (2019). An adaptive variational algorithm for exact molecular simulations on a quantum computer. Nature Communications, 10(1), 3007. [arXiv:1812.11173v2](https://arxiv.org/abs/1812.11173v2) [doi:10.1038/s41467-019-10988-2](https://doi.org/10.1038/s41467-019-10988-2)
    - Section II.B of the arXiv version: the gradient-screening loop.
- Anastasiou, P. G., Mayhall, N. J., Barnes, E., & Economou, S. E. (2023). How to really measure operator gradients in ADAPT-VQE. [arXiv:2306.03227v3](https://arxiv.org/abs/2306.03227v3)
    - Eq. (2): each gradient as the commutator expectation ⟨[H, A]⟩.
    - Sections III.A–III.E: commuting groups and conditional cost comparisons.
- Wierichs, D., Izaac, J., Wang, C., & Lin, C. Y.-Y. (2022). General parameter-shift rules for quantum gradients. Quantum, 6, 677. [arXiv:2107.12390v3](https://arxiv.org/abs/2107.12390v3)
    - Sections 3.2–3.5 and Appendix B: finite-frequency derivative rules. A primitive two-shift rule does not automatically apply to an entire spin-adapted unitary.
- Schuld, M., Bergholm, V., Gogolin, C., Izaac, J., & Killoran, N. (2019). Evaluating analytic gradients on quantum hardware. Physical Review A, 99, 032331. [arXiv:1811.11184v1](https://arxiv.org/abs/1811.11184v1)
    - Sec. III.A, Theorem 1, Eq. (8) and Eqs. (13)–(14): the two-eigenvalue identity behind the Pauli-insertion derivative.
    - Sec. III.B, Eqs. (16)–(17): the decomposition of a derivative over unitaries, here the Pauli terms of a generator. NWQLib inserts each Pauli factor after the complete generator exponential.
- Romero, J., Babbush, R., McClean, J. R., Hempel, C., Love, P. J., & Aspuru-Guzik, A. (2019). Strategies for quantum computing molecular energies using the unitary coupled cluster ansatz. Quantum Science and Technology, 4(1), 014008. [arXiv:1701.02691v2](https://arxiv.org/abs/1701.02691v2)
    - Eqs. (8)–(9) and (17): the UCCSD singles and doubles comparison pool.
- Yordanov, Y. S., Armaos, V., Barnes, C. H. W., & Arvidsson-Shukur, D. R. M. (2021). Qubit-excitation-based adaptive variational quantum eigensolver. Communications Physics, 4, 228. [arXiv:2011.10540v2](https://arxiv.org/abs/2011.10540v2)
    - Eqs. (17)–(18): the qubit-excitation comparison pool.
- Ramôa, M., Anastasiou, P. G., Santos, L. P., Mayhall, N. J., Barnes, E., & Economou, S. E. (2025). Reducing the Resources Required by ADAPT-VQE Using Coupled Exchange Operators and Improved Subroutines. npj Quantum Information, 11, 86. [arXiv:2407.08696v3](https://arxiv.org/abs/2407.08696v3)
    - Sec. II.B.3, Eqs. (23)–(24): the OVP-CEO comparison pool.

## Generator-Coordinate-Inspired Method (GCiM)

- Zheng, M., Peng, B., Wiebe, N., Li, A., Yang, X., & Kowalski, K. (2023). Quantum algorithms for generator coordinate methods. Physical Review Research, 5(2), 023200. [arXiv:2212.09205v1](https://arxiv.org/abs/2212.09205v1) [doi:10.1103/PhysRevResearch.5.023200](https://doi.org/10.1103/PhysRevResearch.5.023200)
    - Eq. (13) and Eqs. (14)–(15): the discretized Hill–Wheeler problem and matrix elements. These numbers follow the arXiv version.
- Zheng, M., Peng, B., Li, A., Yang, X., & Kowalski, K. (2024). Unleashed from constrained optimization: quantum computing for quantum chemistry employing generator coordinate inspired method. npj Quantum Information, 10, 127. [arXiv:2312.07691v3](https://arxiv.org/abs/2312.07691v3) [doi:10.1038/s41534-024-00916-8](https://doi.org/10.1038/s41534-024-00916-8)
    - The numbering below follows the arXiv version.
    - METHODS: the adaptive basis growth.
    - Appendix E: the operator pool.
    - Appendix F: positive-eigenvalue truncation.
    - Appendix G: the Hadamard-test estimators.
- Epperly, E. N., Lin, L., & Nakatsukasa, Y. (2022). A theory of quantum subspace diagonalization. SIAM Journal on Matrix Analysis and Applications, 43(3), 1263–1290. [arXiv:2110.07492v2](https://arxiv.org/abs/2110.07492v2)
    - Algorithm 1.1: thresholding.
    - Theorem 2.7: the analysis of thresholding for noisy projected matrices.
- Magoulas, I., & Evangelista, F. A. (2026). Spin-Adapted Fermionic Unitaries: From Lie Algebras to Compact Quantum Circuits. [arXiv:2511.13485v2](https://arxiv.org/abs/2511.13485v2)
    - Section III, Eqs. (3)–(7): the singlet spin-adapted generators, defined from the spin-orbital excitations of Eqs. (1)–(2).
    - Sections V–VI: the compact fermionic factorizations, with closed-form Wei–Norman parameters in Tables I–II, the Lie-algebra basis elements those parameters multiply in Supplemental Tables SI–SII and gate counts in Table III.
    - The tabulated gate counts do not include every routing and outer-control cost in a library circuit.
- Jain, P., Izmaylov, A. F., & Kjellgren, E. R. (2026). Exact Factorization of Unitary Transformations with Spin-Adapted Generators. [arXiv:2511.14914v3](https://arxiv.org/abs/2511.14914v3)
    - Sections II.3–II.4 and Table I: alternative factorizations, used as comparison background.
- Sun, Q., Berkelbach, T. C., Blunt, N. S., Booth, G. H., Guo, S., Li, Z., Liu, J., McClain, J. D., Sayfutyarova, E. R., Sharma, S., Wouters, S., & Chan, G. K.-L. (2018). PySCF: the Python-based simulations of chemistry framework. Wiley Interdisciplinary Reviews: Computational Molecular Science, 8(1), e1340. [arXiv:1701.08223](https://arxiv.org/abs/1701.08223) [doi:10.1002/wcms.1340](https://doi.org/10.1002/wcms.1340)
    - Chemistry reference calculations.
- Møller, C., & Plesset, M. S. (1934). Note on an Approximation Treatment for Many-Electron Systems. Physical Review, 46, 618–622. [doi:10.1103/PhysRev.46.618](https://doi.org/10.1103/PhysRev.46.618)
    - MP2 background.
- Purvis, G. D., III, & Bartlett, R. J. (1982). A full coupled-cluster singles and doubles model: The inclusion of disconnected triples. Journal of Chemical Physics, 76, 1910–1918. [doi:10.1063/1.443164](https://doi.org/10.1063/1.443164)
    - CCSD background.
- Abraham, V., Senapati, P., Pathak, H., & Peng, B. (2025). Elucidating many-body effects in molecular core spectra through real-time approaches: Efficient classical approximations and a quantum perspective. [arXiv:2511.17985v1](https://arxiv.org/abs/2511.17985v1)
    - Core-spectra background.
- Tsuchimochi, T., Mori, Y., & Ten-no, S. L. (2020). Spin-projection for quantum computation: A low-depth approach to strong correlation. Physical Review Research, 2(4), 043142. [arXiv:2004.12024v2](https://arxiv.org/abs/2004.12024v2) [doi:10.1103/PhysRevResearch.2.043142](https://doi.org/10.1103/PhysRevResearch.2.043142)
    - Spin-projection background.
- Zhu, P., Argentati, M. E., & Knyazev, A. V. (2013). Bounds for the Rayleigh quotient and the spectrum of self-adjoint operators. SIAM Journal on Matrix Analysis and Applications, 34(1), 244–256. [arXiv:1207.3240v2](https://arxiv.org/abs/1207.3240v2) [doi:10.1137/120884468](https://doi.org/10.1137/120884468)
    - Section 2, Eqs. (2.6) and (2.3): the residual inclusion and Temple bounds that [Mathematics, Result 17](mathematics.md#r17) states for the ADAPT residual check.
- Cohn, J., Motta, M., & Parrish, R. M. (2021). Quantum Filter Diagonalization with Compressed Double-Factorized Hamiltonians. PRX Quantum, 2(4), 040352. [doi:10.1103/PRXQuantum.2.040352](https://doi.org/10.1103/PRXQuantum.2.040352)
    - Cited in [GCiM options for correlation recovery](development/gcim_options.md).
- Huggins, W. J., Lee, J., Baek, U., O'Gorman, B., & Whaley, K. B. (2020). A Non-Orthogonal Variational Quantum Eigensolver. New Journal of Physics, 22(7), 073009. [arXiv:1909.09114v2](https://arxiv.org/abs/1909.09114v2) [doi:10.1088/1367-2630/ab867b](https://doi.org/10.1088/1367-2630/ab867b)
    - Cited in [GCiM options for correlation recovery](development/gcim_options.md).
- Huggins, W. J., McClean, J. R., Rubin, N. C., Jiang, Z., Wiebe, N., Whaley, K. B., & Babbush, R. (2021). Efficient and Noise Resilient Measurements for Quantum Chemistry on Near-Term Quantum Computers. npj Quantum Information, 7(1), 23. [arXiv:1907.13117v4](https://arxiv.org/abs/1907.13117v4) [doi:10.1038/s41534-020-00341-7](https://doi.org/10.1038/s41534-020-00341-7)
    - Cited in [GCiM options for correlation recovery](development/gcim_options.md).
- Nakamura, Y., Yano, Y., & Yoshioka, N. (2024). Adaptive measurement strategy for quantum subspace methods. New Journal of Physics, 26(3), 033028. [arXiv:2311.07893v2](https://arxiv.org/abs/2311.07893v2) [doi:10.1088/1367-2630/ad2c3b](https://doi.org/10.1088/1367-2630/ad2c3b)
    - Cited in [GCiM options for correlation recovery](development/gcim_options.md).
- Yoshioka, N., Amico, M., Kirby, W., Jurcevic, P., Dutt, A., Fuller, B., Garion, S., Haas, H., Hamamura, I., Ivrii, A., Majumdar, R., Minev, Z., Motta, M., Pokharel, B., Rivero, P., Sharma, K., Wood, C. J., Javadi-Abhari, A., & Mezzacapo, A. (2025). Diagonalization of large many-body Hamiltonians on a quantum processor. Nature Communications, 16(1), 5014. [arXiv:2407.14431v3](https://arxiv.org/abs/2407.14431v3) [doi:10.1038/s41467-025-59716-z](https://doi.org/10.1038/s41467-025-59716-z)
    - Cited in the [GCiM guide](algorithms/gcim_guide.md), [GCiM options for correlation recovery](development/gcim_options.md) and the [Glossary](glossary.md).

## Linear Combination of Hamiltonian Simulation (LCHS)

The algorithm guide states the scope of NWQLib's finite quadrature and error information.

- An, D., Childs, A. M., & Lin, L. (2026). Quantum algorithm for linear non-unitary dynamics with near-optimal dependence on all parameters. Communications in Mathematical Physics, 407(1), 19. [arXiv:2312.03916v2](https://arxiv.org/abs/2312.03916v2)
    - Eq. (7): the kernel.
    - Eq. (61): the composite quadrature.
    - Eqs. (185)–(186): the pointwise decay. NWQLib integrates that decay and applies $E_1(x) \le \exp(-x)/x$, then selects the cutoff by scalar bisection.
    - The step rule of Lemma 11, Eqs. (64)–(65), assumes T·max‖L‖ ≥ 32/e, so NWQLib selects Gauss panels with Theorem 19.3 of [Trefethen (2013)](https://people.maths.ox.ac.uk/trefethen/ATAP/).
    - Sec. 2.2 (p. 14): the practical range [0.7, 0.8], in which the default `beta=.75` lies.
- Trefethen, L. N. (2013). Approximation Theory and Approximation Practice. SIAM. [ISBN 978-1-61197-239-9](https://people.maths.ox.ac.uk/trefethen/ATAP/).
    - Chapter 19, Theorem 19.3 and Eq. (19.8), as numbered in the [chapter source](https://www.chebfun.org/ATAP/chap19.m).
- An, D., Liu, J.-P., & Lin, L. (2023). Linear combination of Hamiltonian simulation for nonunitary dynamics with optimal state preparation cost. Physical Review Letters, 131(15), 150603. [doi:10.1103/PhysRevLett.131.150603](https://doi.org/10.1103/PhysRevLett.131.150603) [arXiv:2303.01029v2](https://arxiv.org/abs/2303.01029v2)
    - The original LCHS identity with the Cauchy kernel, which [An et al. (2026)](https://arxiv.org/abs/2312.03916v2) restate as Eq. (5) and NWQLib offers as `cauchy_density`.
- Low, G. H., & Somma, R. D. (2025). Optimal quantum simulation of linear non-unitary dynamics. [arXiv:2508.19238v2](https://arxiv.org/abs/2508.19238v2)
    - Eq. (6) with the parameters of Theorems 2–4: the fixed `j=2, y=1` kernel.
- NIST Digital Library of Mathematical Functions (DLMF), [§3.5(v)](https://dlmf.nist.gov/3.5).
    - Eq. 3.5.19: the Gauss quadrature remainder.
    - Eq. 3.5.21: the Gauss–Legendre constants.
    - The constant-source remainder combines DLMF Eqs. 3.5.19 and 3.5.21.
- Al-Mohy, A. H., & Higham, N. J. (2009). A new scaling and squaring algorithm for the matrix exponential. SIAM Journal on Matrix Analysis and Applications, 31(3), 970–989. [doi:10.1137/09074721X](https://doi.org/10.1137/09074721X)
    - Algorithm 5.1: the algorithm of both SciPy routines that the `expm` and `closed_form` references use.
    - Code Fragment 2.1 recomputes the diagonal and first superdiagonal of a triangular input during squaring.
- Higham, N. J. (2008). Functions of Matrices: Theory and Computation. SIAM. [doi:10.1137/1.9780898717778](https://doi.org/10.1137/1.9780898717778)
    - Eq. (10.42), as `_eq_10_42` in SciPy's `scipy/sparse/linalg/_matfuncs.py` cites it, evaluates the first superdiagonal of Code Fragment 2.1 of [Al-Mohy and Higham (2009)](https://doi.org/10.1137/09074721X) without cancellation.
- Anderson, E., Bai, Z., Bischof, C., Blackford, L. S., Demmel, J., Dongarra, J., Du Croz, J., Greenbaum, A., Hammarling, S., McKenney, A., & Sorensen, D. (1999). LAPACK Users' Guide (3rd ed.). Society for Industrial and Applied Mathematics. [doi:10.1137/1.9780898719604](https://doi.org/10.1137/1.9780898719604)
    - Cited in the [LCHS guide](algorithms/lchs_guide.md) and [Engineering constants](ENGINEERING_CONSTANTS.md).
- Apel, H., & Berntson, B. K. (2026). Optimal kernel functions for linear combination of Hamiltonian simulation. [arXiv:2610.03669v1](https://arxiv.org/abs/2610.03669v1)
    - Cited in the [LCHS guide](algorithms/lchs_guide.md), [LCHS derivations](algorithms/lchs_derivations.md) and the [LCHS API](api/algorithms/lchs.md).
- Bark, C. B., Lee, S., Ahn, K. J., Cheon, S., Park, M. J., & Kim, Y. (2026). Constant-Depth Multi-Product Formula for Trotter Error Mitigation in Near-Term Digital Quantum Simulation. [arXiv:2607.12225v1](https://arxiv.org/abs/2607.12225v1)
    - Cited in the [LCHS guide](algorithms/lchs_guide.md) and [LCHS derivations](algorithms/lchs_derivations.md).
- Brassard, G., Høyer, P., Mosca, M., & Tapp, A. (2002). Quantum Amplitude Amplification and Estimation. In S. J. Lomonaco, Jr. (Ed.), Quantum Computation and Quantum Information, Contemporary Mathematics, 305, 53–74. [arXiv:quant-ph/0005055v1](https://arxiv.org/abs/quant-ph/0005055v1) [doi:10.1090/conm/305/05215](https://doi.org/10.1090/conm/305/05215)
    - Cited in the [LCHS guide](algorithms/lchs_guide.md) and [LCHS derivations](algorithms/lchs_derivations.md).
- Chakraborty, S. (2024). Implementing any Linear Combination of Unitaries on Intermediate-term Quantum Computers. Quantum, 8, 1496. [arXiv:2302.13555v4](https://arxiv.org/abs/2302.13555v4) [doi:10.22331/q-2024-10-10-1496](https://doi.org/10.22331/q-2024-10-10-1496)
    - Cited in the [LCHS guide](algorithms/lchs_guide.md) and [LCHS derivations](algorithms/lchs_derivations.md).
- Ni, H., & Ying, L. (2026). Quantum Eigenvalue Transformation via Linear Combination of Hamiltonian Simulation: A Weyl Calculus Approach. [arXiv:2606.29848v1](https://arxiv.org/abs/2606.29848v1)
    - Cited in the source files `src/nwqlib/algorithms/lchs/coefficient_artifact.py` and `src/nwqlib/algorithms/lchs/providers.py`.
- Trefethen, L. N. (2019). Approximation Theory and Approximation Practice, Extended Edition. Society for Industrial and Applied Mathematics. [doi:10.1137/1.9781611975949](https://doi.org/10.1137/1.9781611975949)
    - Cited in [LCHS derivations](algorithms/lchs_derivations.md).
- Watson, J. D., & Watkins, J. (2024). Exponentially Reduced Circuit Depths Using Trotter Error Mitigation. [arXiv:2408.14385v2](https://arxiv.org/abs/2408.14385v2)
    - Cited in the [LCHS guide](algorithms/lchs_guide.md) and [LCHS derivations](algorithms/lchs_derivations.md).
- Zeng, P., Sun, J., Jiang, L., & Zhao, Q. (2025). Simple and high-precision Hamiltonian simulation by compensating Trotter error with linear combination of unitary operations. PRX Quantum, 6(1), 010359. [arXiv:2212.04566v2](https://arxiv.org/abs/2212.04566v2) [doi:10.1103/PRXQuantum.6.010359](https://doi.org/10.1103/PRXQuantum.6.010359)
    - Cited in the [LCHS guide](algorithms/lchs_guide.md) and [LCHS derivations](algorithms/lchs_derivations.md).

### Related differential-equation algorithms and simulation constructions

- Pocrnic, M., Johnson, P. D., Katabarwa, A., & Wiebe, N. (2025). Constant-Factor Improvements in Quantum Algorithms for Linear Differential Equations. [arXiv:2506.20760v2](https://arxiv.org/abs/2506.20760v2)
    - Lemma 3 inverts the weaker bound of [An et al. (2026)](https://arxiv.org/abs/2312.03916v2), Eq. (62), with Lambert W, whereas NWQLib integrates the pointwise decay of that paper.
    - Section IV, Eqs. (61)–(65): the effective Hamiltonian used by the QSP-based construction.
- Aftab, J., An, D., & Trivisa, K. (2026). Linear Combination of Hamiltonian Simulation with Commutator Scaling. [arXiv:2606.11475v1](https://arxiv.org/abs/2606.11475v1)
    - Multiproduct-formula and quadrature background.
- An, D., Onwunta, A., & Yang, G. (2024). Fast-forwarding quantum algorithms for linear dissipative differential equations. [arXiv:2410.13189v2](https://arxiv.org/abs/2410.13189v2)
    - Truncated-Dyson background.

### LCHS sources listed in other sections

- [Childs et al. (2021)](https://doi.org/10.1103/PhysRevX.11.011020), listed under [Subroutines](#subroutines): Propositions 9–10, for the product-formula steps.

## Lanczos

- Kirby, W., Motta, M., & Mezzacapo, A. (2023). Exact and efficient Lanczos method on a quantum computer. Quantum, 7, 1018. [arXiv:2208.00567v4](https://arxiv.org/abs/2208.00567v4) [doi:10.22331/q-2023-05-23-1018](https://doi.org/10.22331/q-2023-05-23-1018)
    - Sections 2.1–3.1, Eqs. (2)–(4), (6)–(7) and (13)–(27), numbered as in the arXiv version: the signed Pauli encoding, the qubitized walk, the Chebyshev pencil and the parity readout. NWQLib uses a coherent SELECT-basis readout variant.
- Oumarou, O., Ollitrault, P. J., Polla, S., & Gogolin, C. (2026). Optimizing and Comparing Quantum Resources of Statistical Phase Estimation and Krylov Subspace Diagonalization. [arXiv:2603.15552v1](https://arxiv.org/abs/2603.15552v1)
    - Section 2, Eqs. (1) and (4): the shift and rescaling.
    - Eqs. (14)–(15): the assembly of the projected matrices from moments.
    - Eqs. (16)–(18): reading the moments from walk powers.
    - Section 3.3.2, Eqs. (59)–(60), motivates sensitivity allocation. NWQLib's pilot-dependent allocation and independent main samples have the conditional variance argument described in the [Lanczos guide](algorithms/lanczos_guide.md).
    - Appendix A.3: a real-THC construction, distinct from the signed-Pauli encoding used here.

### Lanczos sources listed in other sections

- [Epperly et al. (2022)](https://arxiv.org/abs/2110.07492v2), listed under [GCiM](#generator-coordinate-inspired-method-gcim), Algorithm 1.1: overlap thresholding. NWQLib's default cutoff uses empirical Gram noise for exploratory regularization.
- [Hoeffding (1963)](https://doi.org/10.1080/01621459.1963.10500830), Theorem 2, listed under [Expectation and sampling](#expectation-and-sampling). NWQLib's Lanczos separately reports a bound from this theorem and a union bound on the sampled moments entering the Gram matrix. Its explicit confidence policy cuts at twice that bound.

## Quantum Hamiltonian Descent (QHD)

- Leng, J., Hickman, E., Li, J., & Wu, X. (2023). Quantum Hamiltonian Descent. [arXiv:2303.01471v1](https://arxiv.org/abs/2303.01471v1)
    - Eq. (1): the time-dependent Hamiltonian.
    - Eq. (C.4): NWQLib's cubic schedule.
    - Eq. (E.3) and Algorithm 1: first-order product-formula evolution.
    - Eqs. (F.7) and (F.9): the finite-difference stencil and grid potential.
    - Eq. (C.3), p. 32: the first-order pseudo-spectral step with the left-endpoint weights of Eq. (C.2), p. 31. NWQLib's split-step variant applies its symmetric (Strang) form ([Strang (1968)](https://doi.org/10.1137/0705041)), with which [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Sec. VI, p. 7, simulate their benchmarks.
    - Algorithm 1, p. 44, meshes the box with the endpoint-exclusive grid of Eq. (E.1), p. 43, which NWQLib's periodic grid uses. Its step 3 names the uniform and a Gaussian state as possible starts.
    - Eq. (F.15), p. 47: the diagonal potential of d variables.
    - Eq. (F.36): the tensor-product Hamming encoding, which NWQLib does not use.
- Kushnir, S., Leng, J., Peng, Y., Fan, L., & Wu, X. (2025). QHDOPT: A Software for Nonlinear Optimization with Quantum Hamiltonian Descent. INFORMS Journal on Computing, 37(1), 107–124. [arXiv:2409.03121v1](https://arxiv.org/abs/2409.03121v1) [doi:10.1287/ijoc.2024.0587](https://doi.org/10.1287/ijoc.2024.0587)
    - Sec. 2.1 of the arXiv version: NWQLib's default quadratic schedule, given as an example. The paper reports that schedules of this form work well for many test problems.
- Wu, Z., Li, M., Zheng, M., Wang, M., Liu, J., Stein, S., Li, A., Chen, Y., & Liu, C. (2026). Benchmarking and Resource Analysis for Augmented-Lagrangian Quantum Hamiltonian Descent. [arXiv:2605.12066v1](https://arxiv.org/abs/2605.12066v1)
    - Sec. V, Eqs. (12)–(14), gives the adaptive box-refinement procedure. NWQLib derives its simultaneous coverage bound for the selected regions from the Hoeffding and one-sided Clopper–Pearson bounds in [Proposition 49](mathematics.md#r49).
    - Eq. (15), Sec. VI, p. 7: the shifted cubic schedule.
    - Section IV.A, Eqs. (9)–(10): the one-hot occupation-operator encoding that NWQLib's potential follows.
    - Sec. III.B, Eqs. (6)–(8): the equality terms and multiplier update of the augmented-Lagrangian layer, whose inequality term comes from [Rockafellar (1973)](https://doi.org/10.1007/BF01580138).
    - [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1) keep the penalty fixed or increase it by update rules that they cite from [Nocedal and Wright (2006)](https://doi.org/10.1007/978-0-387-40065-5).
    - The layer's `every_iteration` option reproduces the growth after every round of the authors' code.
    - Sec. V, Eqs. (12)–(13), p. 7: box refinement normalizes each marginal by the valid mass and keeps on each axis an interval that holds a chosen fraction of it. Their Eq. (13) states no tie rule, so the tie rules are NWQLib's.
    - Eq. (14), p. 7: each kept point represents the cell to its right, where NWQLib uses the cell centered on it.
    - The paper links no code, and the experiment code behind its published results has no public location.
- Liu, C., Wang, M., Li, M., Zheng, M., Stein, S., & Chen, Y. (2026). Encoding Choices and Fault-Tolerant Resource Estimates for Digital Quantum Hamiltonian Descent. [arXiv:2607.16996v1](https://arxiv.org/abs/2607.16996v1)
    - Eq. (92): the cubic schedule with $s = 1$, written as their QHD-C schedule. Their code runs the shifted cubic form under that name.
    - Sec. III, Eq. (12): the one-hot hopping Hamiltonian with the wrap term that NWQLib's periodic grid uses.
    - Eq. (94): the position mean and standard deviation in the final state, which QHD analysis reports conditional on a valid outcome.
    - Sec. IV A, Eqs. (53)–(54): the expansion of a support-local potential block in Pauli-Z strings, which NWQLib's binary encoding offers as Walsh-rotation synthesis beside the exact phase diagonal of [Shende et al. (2006)](https://arxiv.org/abs/quant-ph/0406176v5), Theorem 7.
    - Sec. IV E, Eqs. (89)–(91): the quadratic low-momentum kinetic phase with an unsigned momentum index. NWQLib uses the signed index.
    - The paper links no code and makes additional information available from the corresponding author on request.
    - The QHD guide and docstrings name files of the code of [Liu et al. (2026)](https://arxiv.org/abs/2607.16996v1) or [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1) only to state which settings that code ran.
- Strang, G. (1968). On the construction and comparison of difference schemes. SIAM Journal on Numerical Analysis, 5(3), 506–517. [doi:10.1137/0705041](https://doi.org/10.1137/0705041)
    - The symmetric splitting of the split-step variant.
- Coppersmith, D. (2002). An approximate Fourier transform useful in quantum factoring. IBM Research Report RC 19642 (1994). [arXiv:quant-ph/0201067v1](https://arxiv.org/abs/quant-ph/0201067v1)
    - The approximate quantum Fourier transform that the binary kinetic factor can use.
- Rockafellar, R. T. (1973). A dual approach to solving nonlinear programming problems by unconstrained optimization. Mathematical Programming, 5, 354–373. [doi:10.1007/BF01580138](https://doi.org/10.1007/BF01580138)
    - The Powell–Hestenes–Rockafellar form: the inequality term of the augmented-Lagrangian layer.
- Nocedal, J., & Wright, S. J. (2006). Numerical Optimization (2nd ed.). Springer, Springer Series in Operations Research and Financial Engineering. ISBN 978-0-387-30303-1. [doi:10.1007/978-0-387-40065-5](https://doi.org/10.1007/978-0-387-40065-5)
    - The source of the penalty update rules that [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1) cite.
- Birgin, E. G., & Martínez, J. M. (2014). Practical Augmented Lagrangian Methods for Constrained Optimization. SIAM, Fundamentals of Algorithms 10. ISBN 978-1-611973-35-8. [doi:10.1137/1.9781611973365](https://doi.org/10.1137/1.9781611973365)
    - Algorithm 4.1 and Eqs. (4.7)–(4.9): the layer's tentative multipliers, default penalty test and multiplier safeguard.
    - Eq. (10.4): the layer's scaled multipliers.
    - Eq. (10.3), Sec. 10.1, p. 114: the layer's effective objective.
    - Sec. 10.2.2, Eqs. (10.6)–(10.8): the layer's stopping test and stationarity diagnostic.
    - The docstrings of the layer also cite the book's Problem 4.6 (p. 38) for placing a bound constraint in the box or among the relaxed constraints, Problem 4.8 (p. 38) for the multiplier update from a squared slack, and Problem 4.9 (p. 39) for the alternative V of the complementarity test.
    - For the conditions of the book's convergence results, which the layer states and does not claim, the docstrings cite Assumption 5.1 (p. 41), Theorems 5.1 and 5.2 (pp. 41–42), Assumption 6.1 (p. 48), Sec. 7.5 with Assumptions 7.6 and 7.7 (p. 64), and Sec. 7.7 with Theorem 7.2 and Assumption 7.9 (p. 70).
- Li, M., Fan, L., & Han, Z. (2025a). Quantum Hamiltonian Descent based Augmented Lagrangian Method for Constrained Nonconvex Nonlinear Optimization. [arXiv:2508.02969v1](https://arxiv.org/abs/2508.02969v1)
    - Augmented-Lagrangian QHD background. The paper also combines an augmented Lagrangian with QHD and simulates the QHD dynamics on classical hardware with the simulated bifurcation algorithm.
- Ross, N. J., & Selinger, P. (2016). Optimal ancilla-free Clifford+T approximation of z-rotations. Quantum Information and Computation, 16(11–12), 901–953. [arXiv:1403.2975v3](https://arxiv.org/abs/1403.2975v3)
    - The leading term `3 log2(1/eps)` of the typical T count of one z-rotation, which the T estimate of a QHD circuit uses.
- Al-Mohy, A. H., & Higham, N. J. (2011). Computing the action of the matrix exponential, with an application to exponential integrators. SIAM Journal on Scientific Computing, 33(2), 488–511. [doi:10.1137/100788860](https://doi.org/10.1137/100788860)
    - Algorithm 3.2: SciPy's `expm_multiply`, which computes the matrix-exponential action in the classical QHD evolution.
    - Eqs. (3.5)–(3.15), Table 3.1, Lemma 4.1 and Eq. (4.7): the error analysis that supports the derived [mass window](glossary.md#mass-window) of that evolution.
- Neumaier, A. (1974). Rundungsfehleranalyse einiger Verfahren zur Summation endlicher Summen. Zeitschrift für Angewandte Mathematik und Mechanik, 54(1), 39–51. [doi:10.1002/zamm.19740540106](https://doi.org/10.1002/zamm.19740540106)
    - The compensated summation that the QHD compiler uses for its running phase total and that Python uses in its float `sum` since 3.12.
- Ogita, T., Rump, S. M., & Oishi, S. (2005). Accurate sum and dot product. SIAM Journal on Scientific Computing, 26(6), 1955–1988. [doi:10.1137/030601818](https://doi.org/10.1137/030601818)
    - Algorithm 4.1, the cascaded summation: the recurrences of Neumaier's compensated summation.
    - Proposition 4.5: the error bound of the equivalent Algorithm 4.4. This bound gives the error bounds of the QHD running phase total and of the kinetic coefficient's `sum` that the phase allowance for kept states in QHD circuits uses.
- Higham, N. J. (1993). The accuracy of floating point summation. SIAM Journal on Scientific Computing, 14(4), 783–799. [doi:10.1137/0914050](https://doi.org/10.1137/0914050)
    - Sec. 3, Eq. (3.6), p. 788: the rounding bound that the QHD binary angle formation applies to the butterfly sums of the Walsh–Hadamard transform.

## Quantum Linear Solver (QLS)

- Childs, A. M., Kothari, R., & Somma, R. D. (2017). Quantum algorithm for systems of linear equations with exponentially improved dependence on precision. SIAM Journal on Computing, 46(6), 1920–1950. [arXiv:1511.02306v2](https://arxiv.org/abs/1511.02306v2)
    - Lemmas 17–19: inverse-polynomial approximation bounds from which the degree formula d = O(κ log(κ/ε)) follows.
- Sünderhauf, C., Németh, Z., Walayat, A., Patterson, A., & Berntson, B. K. (2025). Matrix inversion polynomials for the quantum singular value transformation. [arXiv:2507.15537v1](https://arxiv.org/abs/2507.15537v1)
    - Theorem 1, Eqs. (4)–(7): the odd polynomial with the smallest absolute error $|p(x) - 1/x|$, which differs from the relative minimax polynomial that NWQLib uses.
    - Eq. (25): its equidistant-$x$ statement is not valid.
- Golub, G. H., & Varga, R. S. (1961). Chebyshev semi-iterative methods, successive overrelaxation iterative methods, and second order Richardson iterative methods, Part I. Numerische Mathematik, 3, 147–156. [doi:10.1007/BF01386013](https://doi.org/10.1007/BF01386013)
    - The scaled Chebyshev polynomials of Chebyshev semi-iteration, whose extremal property gives the relative minimax inverse polynomial of [Proposition 23](mathematics.md#r23).
- Ehlich, H., & Zeller, K. (1964). Schwankung von Polynomen zwischen Gitterpunkten. Mathematische Zeitschrift, 86, 41–44. [doi:10.1007/BF01111276](https://doi.org/10.1007/BF01111276)
    - Satz 2, Eqs. (12)–(14), pp. 42–43, on Chebyshev-zero nodes: the norming factor used by NWQLib. A scan of the journal pages is at [gdz.sub.uni-goettingen.de](https://gdz.sub.uni-goettingen.de/dms/resolveppn/?PPN=GDZPPN002394847).
- Dalzell, A. M. (2024). A shortcut to an optimal quantum linear system solver. [arXiv:2406.12086v2](https://arxiv.org/abs/2406.12086v2)
    - The Dalzell kernel shortcut.
    - The [QLS guide](algorithms/qls_guide.md#sources-and-code-map) records two errata in the paper, the elimination direction of Sec. 5.2 and the absolute value in Lemma 3, item 2.
- Costa, P. C. S., Dalzell, A. M., An, D., & Berry, D. W. (2026). Constant factor analysis of optimal quantum linear solvers in practice. [arXiv:2604.22185v2](https://arxiv.org/abs/2604.22185v2)
    - The paper examines the practical constants of the Dalzell kernel shortcut.
- Harrow, A. W., Hassidim, A., & Lloyd, S. (2009). Quantum algorithm for linear systems of equations. Physical Review Letters, 103(15), 150502. [arXiv:0811.3171v3](https://arxiv.org/abs/0811.3171v3) [doi:10.1103/PhysRevLett.103.150502](https://doi.org/10.1103/PhysRevLett.103.150502)
    - Related background.
- Low, G. H., & Su, Y. (2026). Quantum linear system algorithm with optimal queries to initial state preparation. Quantum, 10, 2041. [arXiv:2410.18178v2](https://arxiv.org/abs/2410.18178v2)
    - Related background.
- Costa, P. C. S., An, D., Sanders, Y. R., Su, Y., Babbush, R., & Berry, D. W. (2022). Optimal scaling quantum linear systems solver via discrete adiabatic theorem. PRX Quantum, 3, 040303. [arXiv:2111.08152v1](https://arxiv.org/abs/2111.08152v1)
    - Related background.
- [Gilyén et al. (2019)](https://arxiv.org/abs/1806.01838v1), listed under [Block encoding and quantum signal processing](#block-encoding-and-quantum-signal-processing).

## Quantum Phase Estimation (QPE)

The [QPE guide](algorithms/qpe_guide.md#implementation-map) gives the exact versions, the code that computes each step and the feedback-sign derivation of random-walk phase estimation (RWPE).

- Ding, Z., & Lin, L. (2023). Even Shorter Quantum Circuit for Phase Estimation on Early Fault-Tolerant Quantum Computers with Applications to Ground-State Energy Estimation. PRX Quantum, 4(2), 020331. [arXiv:2211.11973v2](https://arxiv.org/abs/2211.11973v2) [doi:10.1103/PRXQuantum.4.020331](https://doi.org/10.1103/PRXQuantum.4.020331)
    - Eq. (2), numbered as in the arXiv version: the quantum complex exponential least-squares (QCELS) objective.
    - Eqs. (11)–(12): the elimination of its amplitude. NWQLib implements one level.
    - Theorems 1–2 assume the squared overlap $p_0 > 0.71$.
    - Section IV: Fourier filtering for smaller overlaps.
- Wan, K., Berta, M., & Campbell, E. T. (2022). Randomized quantum algorithm for statistical phase estimation. Physical Review Letters, 129, 030503. [arXiv:2110.12071v2](https://arxiv.org/abs/2110.12071v2)
    - PDF Eqs. (A1)–(A2), HTML Eqs. (16)–(17): the Fourier filter of the approximate CDF, Eq. (6), for statistical phase estimation (SPE).
    - Algorithm 1 compares the sampled approximate CDF with the threshold η/2.
    - Theorem 3 with PDF Eqs. (A6)–(A7) and (A12), HTML Eqs. (21)–(22) and (27): the filter domain that NWQLib checks.
    - NWQLib synthesizes the controlled evolutions of SPE with a model separate from the paper's randomized LCU compiler.
- Kshirsagar, R., Katabarwa, A., & Johnson, P. D. (2024). On proving the robustness of algorithms for early fault-tolerant quantum computers. Quantum, 8, 1531. [arXiv:2209.11322v3](https://arxiv.org/abs/2209.11322v3) [doi:10.22331/q-2024-11-20-1531](https://doi.org/10.22331/q-2024-11-20-1531)
    - Equation numbers follow the arXiv version, which also carries the sign correction to Eq. (4) and to the output line of Algorithm 1.
    - Algorithm 1 and Eq. (7): the largest sampled Fourier coefficient for randomized Fourier estimation (RFE).
    - Theorem 2.1: a sample count that the finite default does not meet.
- Granade, C., & Wiebe, N. (2022). Using random walks for iterative phase estimation. [arXiv:2208.04526v1](https://arxiv.org/abs/2208.04526v1)
    - Algorithm 1 and Eq. (7): the Gaussian moments and one-bit updates for RWPE.
    - Algorithm 2: the unwinding, which the QPE guide distinguishes from basic RWPE.
- Cleve, R., Ekert, A., Macchiavello, C., & Mosca, M. (1998). Quantum algorithms revisited. Proceedings of the Royal Society of London A, 454, 339–354. [arXiv:quant-ph/9708016v1](https://arxiv.org/abs/quant-ph/9708016v1) [doi:10.1098/rspa.1998.0164](https://doi.org/10.1098/rspa.1998.0164)
    - Section 5, Fig. 6 and Eq. (5.1) of the arXiv version: the phase register that the coherent QPE subroutine prepares with controlled powers of U.
    - Eqs. (5.2)–(5.4): for an eigenvector input, the inverse quantum Fourier transform (QFT) then yields the nearest phase estimate on the register's grid with probability at least 4/π².
    - The [coherent QPE API](api/subroutines/qpe.md#source-map) maps their bit order to Qiskit's.
- Higham, N. J. (2002). Accuracy and Stability of Numerical Algorithms (2nd ed.). SIAM. [doi:10.1137/1.9780898718027](https://doi.org/10.1137/1.9780898718027)
    - Lemma 3.1: the constant $\gamma_n = nu/(1-nu)$ for unit roundoff $u$. The QPE projector roundoff window uses it, and so does the exact-probability window that bounds QPE `raw_mean` and the QLS and QHD reported masses.
    - For QHD, NWQLib also cites:
        - Theorem 2.2, p. 38, and Eq. (2.4), p. 40, for the rounding of a result in the normal range.
        - Eq. (2.8), p. 56, for gradual underflow, the basis of the range rule of planning.
        - Theorem 2.5, p. 45 (Sterbenz), for the exact subtraction in the choice of the most probable point.
        - Sec. 4.2, Eq. (4.6), p. 83, for the pairwise summation bound of the Walsh coefficients.
        - Sec. 4.3, Eq. (4.10), p. 85, for the backward error of compensated summation.

## Quantum-selected configuration interaction (QSCI)

- Kanno, K., Kohda, M., Imai, R., Koh, S., Mitarai, K., Mizukami, W., & Nakagawa, Y. O. (2023). Quantum-Selected Configuration Interaction: classical diagonalization of Hamiltonians in subspaces selected by quantum computers. [arXiv:2302.11320v1](https://arxiv.org/abs/2302.11320v1)
    - Sec. II.B, Eqs. 2–4 and 6: the lowest eigenvalue of the Hamiltonian projected onto measured determinants, and its variational bound. The shots select the determinants, and NWQLib reports no sampling interval for the energy.
- Schriber, J. B., & Evangelista, F. A. (2016). An adaptive configuration interaction approach for strongly correlated electrons with tunable accuracy. [arXiv:1603.08063v1](https://arxiv.org/abs/1603.08063v1)
    - Eqs. 4–5: the two-state energy estimate of a candidate determinant, which QSCI uses to rank measured candidates up to each cap.
- Robledo-Moreno, J., Motta, M., Haas, H., Javadi-Abhari, A., Jurcevic, P., Kirby, W., Martiel, S., Sharma, K., Sharma, S., Shirakawa, T., Sitdikov, I., Sun, R.-Y., Sung, K. J., Takita, M., Tran, M. C., Yunoki, S., & Mezzacapo, A. (2024). Chemistry Beyond the Scale of Exact Diagonalization on a Quantum-Centric Supercomputer. [arXiv:2405.05068v3](https://arxiv.org/abs/2405.05068v3)
    - Materials and Methods, Eq. (18): the weights with which the configuration recovery of `SpinStrings(halves="recovered")` fills and empties orbitals. The filling of one spin and the breakpoint for emptying are NWQLib's conventions ([QSCI guide](algorithms/qsci_selection.md#configuration-recovery)).
- Kool, W., van Hoof, H., & Welling, M. (2019). Stochastic Beams and Where to Find Them: The Gumbel-Top-k Trick for Sampling Sequences Without Replacement. ICML 2019. [arXiv:1903.06059v2](https://arxiv.org/abs/1903.06059v2)
    - Sec. 2.4, Theorem 1: adding independent Gumbel noise to the logarithms of the weights and keeping the k largest perturbed values selects k items with the same probabilities as drawing them one at a time, each with probability proportional to its weight among those left. The configuration recovery of QSCI draws its orbitals this way.

## Subroutines

Equation and figure numbers follow the listed arXiv versions. The exact synthesis of a dense unitary draws on four papers: [Shende et al. (2004)](https://arxiv.org/abs/quant-ph/0308033v3), [Vatan and Williams (2004)](https://arxiv.org/abs/quant-ph/0308006v3), [Krol and Al-Ars (2024)](https://arxiv.org/abs/2403.13692v2) and [Shende et al. (2006)](https://arxiv.org/abs/quant-ph/0406176v5). NWQLib uses this synthesis for a controlled gate, inside a controlled definition, in the matrix product state (MPS) preparation and before a backend translates the circuit to its gate basis.

- Childs, A. M., & Wiebe, N. (2012). Hamiltonian simulation using linear combinations of unitary operations. Quantum Information and Computation, 12, 901–924. [arXiv:1202.5822v1](https://arxiv.org/abs/1202.5822v1)
    - Lemma 2: the two-term linear combination of unitaries that the PREP–SELECT–PREP† standard form of [Low and Chuang (2019)](https://arxiv.org/abs/1610.06546v3) generalizes.
- Childs, A. M., Su, Y., Tran, M. C., Wiebe, N., & Zhu, S. (2021). Theory of Trotter error with commutator scaling. Physical Review X, 11, 011020. [doi:10.1103/PhysRevX.11.011020](https://doi.org/10.1103/PhysRevX.11.011020) [arXiv:1912.08854v3](https://arxiv.org/abs/1912.08854v3)
    - Proposition 9/Eq. (120) and Proposition 10/Eq. (121): product-formula error bounds.
    - Section V B: the smallest-step-count rule.
    - These numbers follow the Physical Review X version. The arXiv preprint, titled "A Theory of Trotter Error", numbers the same results Proposition 15/Eq. (145), Proposition 16/Eq. (152) and Section 5.2.
- Shende, V. V., Bullock, S. S., & Markov, I. L. (2006). Synthesis of quantum-logic circuits. IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems, 25, 1000–1010. [arXiv:quant-ph/0406176v5](https://arxiv.org/abs/quant-ph/0406176v5) [doi:10.1109/TCAD.2005.855930](https://doi.org/10.1109/TCAD.2005.855930)
    - Theorems 7–8 and 13, Eq. (19) and Table 1: the multiplexor and dense-unitary CX counts.
    - Theorem 4: the two-CX singly controlled rotation used when an affine angle table replaces a rotation multiplexor.
    - Appendix A, optimization A.2: the diagonal moved between two-qubit blocks.
    - Theorem 12: a controlled unitary is block diagonal in each control qubit. The theorem demultiplexes it at the top.
- Shende, V. V., & Markov, I. L. (2009). On the CNOT-cost of TOFFOLI gates. Quantum Information and Computation, 9, 461–486. [arXiv:0803.2316v1](https://arxiv.org/abs/0803.2316v1)
    - In Fig. 1 and Theorem 1, [Shende and Markov (2009)](https://arxiv.org/abs/0803.2316v1) reproduce the textbook six-CX Toffoli circuit of [Nielsen and Chuang (2000)](https://assets.cambridge.org/97805216/35035/frontmatter/9780521635035_frontmatter.pdf), which the controlled CX formulas use, and prove that no circuit of CX and one-qubit gates implements the Toffoli with fewer.
- Nielsen, M. A., & Chuang, I. L. (2000). Quantum computation and quantum information. Cambridge University Press. [ISBN 978-0-521-63503-5](https://assets.cambridge.org/97805216/35035/frontmatter/9780521635035_frontmatter.pdf).
    - The textbook source of the six-CX Toffoli circuit, cited here through its reproduction by [Shende and Markov (2009)](https://arxiv.org/abs/0803.2316v1).
- Bergholm, V., Vartiainen, J. J., Möttönen, M., & Salomaa, M. M. (2005). Quantum circuits with uniformly controlled one-qubit gates. Physical Review A, 71, 052330. [arXiv:quant-ph/0410066v2](https://arxiv.org/abs/quant-ph/0410066v2)
    - Section III and Fig. 6(a): the decomposition that Qiskit's `UCGate` implements, which realizes a uniformly controlled one-qubit gate with $k$ controls by $2^k$ one-qubit gates and $2^k - 1$ CX up to a diagonal gate.
- Shukla, A., & Vedula, P. (2024). An efficient quantum algorithm for preparation of uniform quantum superposition states. Quantum Information Processing, 23, 38. [arXiv:2306.11747v2](https://arxiv.org/abs/2306.11747v2) [doi:10.1007/s11128-024-04258-4](https://doi.org/10.1007/s11128-024-04258-4)
    - Algorithm 1 and Section 2.5: the uniform-superposition preparation and gate counts that Qiskit's `UniformSuperpositionGate` implements.
- Möttönen, M., Vartiainen, J. J., Bergholm, V., & Salomaa, M. M. (2005). Transformation of quantum states using uniformly controlled rotations. Quantum Information and Computation, 5, 467. [arXiv:quant-ph/0407010v1](https://arxiv.org/abs/quant-ph/0407010v1)
    - Sections II–III: the uniformly controlled rotations and state-preparation angles.
- Ran, S.-J. (2020). Encoding of matrix product states into quantum circuits of one- and two-qubit gates. Physical Review A, 101, 032310. [arXiv:1908.07958v2](https://arxiv.org/abs/1908.07958v2)
    - Section II, Eqs. (6)–(9): one MPS disentangling layer, applied layer by layer in Section III.
- Oseledets, I. V. (2011). Tensor-train decomposition. SIAM Journal on Scientific Computing, 33(5), 2295–2317. [doi:10.1137/090752286](https://doi.org/10.1137/090752286)
    - Algorithm 1 (TT-SVD, p. 2301) produces the MPS cores.
    - Theorem 2.2 (p. 2299): the orthogonal splitting in its proof, which Eq. (2.5) states as a bound, gives the truncation error estimate of the MPS compression analysis. The norm and fidelity estimates of that analysis add NWQLib's inner-product step from the same orthogonality.
    - NWQLib drops each singular value at or below a fixed threshold instead of keeping the paper's delta-rank.
- Shende, V. V., Markov, I. L., & Bullock, S. S. (2004). Minimal universal two-qubit controlled-NOT-based circuits. Physical Review A, 69, 062321. [arXiv:quant-ph/0308033v3](https://arxiv.org/abs/quant-ph/0308033v3)
    - Proposition IV.3 and its proof: the KAK decomposition of a two-qubit unitary in the magic basis.
    - Proposition V.2: a diagonal gate whose product with the unitary needs only two CX.
- Vatan, F., & Williams, C. (2004). Optimal quantum circuits for general two-qubit gates. Physical Review A, 69, 032315. [arXiv:quant-ph/0308006v3](https://arxiv.org/abs/quant-ph/0308006v3)
    - Sec. V and Fig. 6: the three-CX circuit of exp(i(a XX + b YY + c ZZ)).
- Krol, A. M., & Al-Ars, Z. (2024). Beyond quantum Shannon: circuit construction for general n-qubit gates based on block ZXZ-decomposition. [arXiv:2403.13692v2](https://arxiv.org/abs/2403.13692v2)
    - Eqs. (5)–(10): the block-ZXZ form of the quantum Shannon decomposition.
    - Sec. 5.2 and Eq. (11): the merging of two CX into its central block.
- Litinski, D. (2019). Magic state distillation: Not as costly as you think. Quantum, 3, 205. [arXiv:1905.06903v3](https://arxiv.org/abs/1905.06903v3)
    - Background for the distillation-factory model that the [QDK](fault-tolerant-resources.md) physical projection applies.
- Horsman, D., Fowler, A. G., Devitt, S., & Van Meter, R. (2012). Surface code quantum computing by lattice surgery. New Journal of Physics, 14, 123011. [arXiv:1111.4022v3](https://arxiv.org/abs/1111.4022v3)
    - Sec. 7.1: the rotated-lattice data qubits behind the QDK patch size.
    - Sec. 6: the d rounds of error correction per operation.
- Wang, D. S., Fowler, A. G., & Hollenberg, L. C. L. (2011). Quantum computing with nearest neighbor interactions and error rates over 1%. Physical Review A, 83, 020302(R). [arXiv:1009.3686v1](https://arxiv.org/abs/1009.3686v1)
    - Figs. 1(b) and 2: the four-CNOT syndrome circuit behind the QDK code cycle.
    - The paper reports thresholds of 1.1% to 1.4%.
- Fowler, A. G., Mariantoni, M., Martinis, J. M., & Cleland, A. N. (2012). Surface codes: Towards practical large-scale quantum computation. Physical Review A, 86, 032324. [arXiv:1208.0928v2](https://arxiv.org/abs/1208.0928v2)
    - Eqs. (10) and (11): the empirical logical error rate whose 0.03 prefactor and exponent the QDK model uses.
- da Silva, A. J., & Park, D. K. (2022). Linear-depth quantum circuits for multiqubit controlled gates. Physical Review A, 106(4), 042602. [doi:10.1103/PhysRevA.106.042602](https://doi.org/10.1103/PhysRevA.106.042602)
    - Cited in the [QHD guide](algorithms/qhd_guide.md), the [QLS guide](algorithms/qls_guide.md), [Engineering constants](ENGINEERING_CONSTANTS.md), [Dependency issues](dependency_issues.md) and the [Release notes](release_notes.md).
- Huang, K., & Palsberg, J. (2024). Compiling Conditional Quantum Gates without Using Helper Qubits. Proceedings of the ACM on Programming Languages, 8(PLDI), 1463–1484. [doi:10.1145/3656436](https://doi.org/10.1145/3656436)
    - Cited in [Dependency issues](dependency_issues.md).

### Subroutine sources listed in other sections

- [Low and Chuang (2019)](https://arxiv.org/abs/1610.06546v3), listed under [Block encoding and quantum signal processing](#block-encoding-and-quantum-signal-processing), Lemma 5: the single-register PREP–SELECT–PREP† standard form.

## Block encoding and quantum signal processing

- Gilyén, A., Su, Y., Low, G. H., & Wiebe, N. (2019). Quantum singular value transformation and beyond: exponential improvements for quantum matrix arithmetics. STOC 2019. [arXiv:1806.01838v1](https://arxiv.org/abs/1806.01838v1)
    - Definition 43 and Corollary 60: the block-encoding definition and Hamiltonian-simulation degree bounds.
    - Corollary 18: QSVT by real polynomials.
    - Theorem 28: robust oblivious amplitude amplification.
    - Lemma 57: the Jacobi–Anger truncation.
    - Lemma 61: the perturbation bound for Hermitian Hamiltonian simulation.
    - These numbers follow the arXiv version.
- Low, G. H., & Chuang, I. L. (2019). Hamiltonian simulation by qubitization. Quantum, 3, 163. [arXiv:1610.06546v3](https://arxiv.org/abs/1610.06546v3)
    - The qubitized walk and its eigenphase relation.
- Low, G. H., & Chuang, I. L. (2017). Optimal Hamiltonian simulation by quantum signal processing. Physical Review Letters, 118, 010501. [arXiv:1606.02685v2](https://arxiv.org/abs/1606.02685v2)
    - QSP background.
- Martyn, J. M., Rossi, Z. M., Tan, A. K., & Chuang, I. L. (2021). Grand unification of quantum algorithms. PRX Quantum, 2, 040203. [arXiv:2105.02859v5](https://arxiv.org/abs/2105.02859v5)
    - QSP conventions.
- Haah, J. (2019). Product decomposition of periodic functions in quantum signal processing. Quantum, 3, 190. [arXiv:1806.10236v4](https://arxiv.org/abs/1806.10236v4)
    - Comparison background.
- Camps, D., & Van Beeumen, R. (2022). FABLE: fast approximate quantum circuits for block-encodings. IEEE Quantum Computing and Engineering. [arXiv:2205.00081v2](https://arxiv.org/abs/2205.00081v2)
    - Comparison background.
- Camps, D., Lin, L., Van Beeumen, R., & Yang, C. (2024). Explicit quantum circuits for block encodings of certain sparse matrices. SIAM Journal on Matrix Analysis and Applications, 45, 801. [arXiv:2203.10236v4](https://arxiv.org/abs/2203.10236v4)
    - Theorem 4.1 and Sec. 4.2: the banded-circulant circuit, comparison background. The banded encoding is compared with its normalization.
- Draper, T. G. (2000). Addition on a quantum computer. [arXiv:quant-ph/0008033v1](https://arxiv.org/abs/quant-ph/0008033v1)
    - The QFT adder behind the shift operators of the banded block encoding.
- Motlagh, D., & Wiebe, N. (2024). Generalized Quantum Signal Processing. PRX Quantum, 5(2), 020368. [arXiv:2308.01501v2](https://arxiv.org/abs/2308.01501v2) [doi:10.1103/PRXQuantum.5.020368](https://doi.org/10.1103/PRXQuantum.5.020368)
    - Background for the planned LCHS construction in the [Limitations and open work page](ROADMAP.md#scalable-lchs-select).
- Alexis, M., Lin, L., Mnatsakanyan, G., Thiele, C., & Wang, J. (2026). Infinite quantum signal processing for arbitrary Szegő functions. Communications on Pure and Applied Mathematics, 79(1), 123–174. [arXiv:2407.05634v3](https://arxiv.org/abs/2407.05634v3) [doi:10.1002/cpa.70007](https://doi.org/10.1002/cpa.70007)
    - Cited in the [QLS guide](algorithms/qls_guide.md) and [Canonical phase synthesis](algorithms/qsp_phase_derivation.md).
- Cuccaro, S. A., Draper, T. G., Kutin, S. A., & Moulton, D. P. (2004). A new quantum ripple-carry addition circuit. [arXiv:quant-ph/0410184v1](https://arxiv.org/abs/quant-ph/0410184v1)
    - Cited in the source file `src/nwqlib/subroutines/block_encoding/nodes.py`.
- Laneve, L. (2025). Generalized Quantum Signal Processing and Non-Linear Fourier Transform are equivalent. [arXiv:2503.03026v2](https://arxiv.org/abs/2503.03026v2)
    - Cited in the [QLS guide](algorithms/qls_guide.md) and [Canonical phase synthesis](algorithms/qsp_phase_derivation.md).
- Martyn, J. M., Liu, Y., Chin, Z. E., & Chuang, I. L. (2023). Efficient Fully-Coherent Quantum Signal Processing Algorithms for Real-Time Dynamics Simulation. The Journal of Chemical Physics, 158(2), 024106. [arXiv:2110.11327v6](https://arxiv.org/abs/2110.11327v6) [doi:10.1063/5.0124385](https://doi.org/10.1063/5.0124385)
    - Cited in the source file `src/nwqlib/subroutines/qsp/imaginary_time.py`.
- Ni, H., Sarkar, R., Ying, L., & Lin, L. (2025). Inverse nonlinear fast Fourier transform on SU(2) with applications to quantum signal processing. [arXiv:2505.12615v1](https://arxiv.org/abs/2505.12615v1)
    - Cited in [Canonical phase synthesis](algorithms/qsp_phase_derivation.md).
- Pocrnic, M., & Motlagh, D. (2026). Improved constant factors for qubitized Hamiltonian simulation. [arXiv:2608.02734v1](https://arxiv.org/abs/2608.02734v1)
    - Cited in the [QSP and QSVT API](api/subroutines/qsp.md) and [Mathematics](mathematics.md).
- Sünderhauf, C. (2023). Generalized Quantum Singular Value Transformation. [arXiv:2312.00723v1](https://arxiv.org/abs/2312.00723v1)
    - Cited in the source file `src/nwqlib/subroutines/qsp/evolution.py`.
- Sünderhauf, C., Campbell, E., & Camps, J. (2024). Block-encoding structured matrices for data input in quantum computing. Quantum, 8, 1226. [arXiv:2302.10949v2](https://arxiv.org/abs/2302.10949v2) [doi:10.22331/q-2024-01-11-1226](https://doi.org/10.22331/q-2024-01-11-1226)
    - Cited in the [Block encoding API](api/subroutines/block_encoding.md) and the [Release notes](release_notes.md).

## Testing

The metamorphic relations of the [Maintenance page](MAINTENANCE.md#metamorphic-relations-and-their-premises) follow the testing approach of MorphQ ([Paltenghi and Pradel (2023)](https://arxiv.org/abs/2206.01111v2)), which checks Qiskit by transforming quantum programs in ways whose effect on the output is known. NWQLib's relations and their acceptance limits come from its own design rules.

- Paltenghi, M., & Pradel, M. (2023). MorphQ: Metamorphic Testing of the Qiskit Quantum Computing Platform. 2023 IEEE/ACM 45th International Conference on Software Engineering (ICSE), 2413–2424. [arXiv:2206.01111v2](https://arxiv.org/abs/2206.01111v2) [doi:10.1109/ICSE48619.2023.00202](https://doi.org/10.1109/ICSE48619.2023.00202)

## Scientific examples

The three scientific notebooks develop problems from [Schleich et al. (2025)](https://arxiv.org/abs/2506.21751v1) and [Li et al. (2025b)](https://doi.org/10.1103/PhysRevResearch.7.013036), listed below, and from [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), listed under [Quantum Hamiltonian Descent](#quantum-hamiltonian-descent-qhd). [Examples](examples.md#scientific-notebooks) states the question each one answers.

- Schleich, P., Kharazi, T., Li, X., Liu, J.-P., Aspuru-Guzik, A., & Wiebe, N. (2025). Arbitrary Boundary Conditions and Constraints in Quantum Algorithms for Differential Equations via Penalty Projections. [arXiv:2506.21751v1](https://arxiv.org/abs/2506.21751v1)
    - Section III.B.1, Eqs. (130)–(134): the two-dimensional heat equation with Dirichlet and Neumann boundaries. Fig. 5 shows its case of vanishing Dirichlet boundaries.
    - Section II.B, Problem 7, Eq. (14): the imaginary penalty $-i\lambda P_c$.
    - Section IV, Eq. (140), restates the constrained equation that `examples/lchs_scientific.ipynb` solves on a four-point rod.
    - The arXiv HTML version numbers Sections II.B and III.B.1 as II.2 and III.2.1.
- Li, X., Yin, X., Wiebe, N., Chun, J., Schenter, G. K., Cheung, M. S., & Mülmenstädt, J. (2025b). Potential quantum advantage for simulation of fluid dynamics. Physical Review Research, 7, 013036. [doi:10.1103/PhysRevResearch.7.013036](https://doi.org/10.1103/PhysRevResearch.7.013036) [arXiv:2303.16550v3](https://arxiv.org/abs/2303.16550v3)
    - Eq. (3) of the published article: the forward-Euler history-state system with padding steps.
    - The Appendix with Fig. 2 of the published article: the single-node D1Q3 collision at relaxation time τ = 1 and time step τ/10 that `examples/qls_scientific.ipynb` reduces to a 15-dimensional system.
    - The arXiv version numbers them Eq. (2), Appendix A and Fig. 3.
- Krovi, H. (2023). Improved quantum algorithms for linear and nonlinear differential equations. Quantum, 7, 913. [arXiv:2202.01054v4](https://arxiv.org/abs/2202.01054v4) [doi:10.22331/q-2023-02-02-913](https://doi.org/10.22331/q-2023-02-02-913)
    - [Li et al. (2025b)](https://doi.org/10.1103/PhysRevResearch.7.013036) use the linear-ODE algorithm of [Krovi (2023)](https://arxiv.org/abs/2202.01054v4) in their complexity analysis, which `examples/qls_scientific.ipynb` does not reproduce.
    - The Quantum article's journal page names arXiv v4 as its published version.

## Other works cited in the documentation

- Golub, G. H., & Van Loan, C. F. (2013). Matrix Computations (4th ed.). Johns Hopkins University Press. [ISBN 978-1-4214-0794-4](https://doi.org/10.56021/9781421407944).
    - Cited in [Engineering constants](ENGINEERING_CONSTANTS.md).
- Jordan, P., & Wigner, E. (1928). Über das Paulische Äquivalenzverbot. Zeitschrift für Physik, 47(9–10), 631–651. [doi:10.1007/BF01331938](https://doi.org/10.1007/BF01331938)
    - Cited in the source file `src/nwqlib/algorithms/qfd/construction.py`.
- Leal-Sánchez, E., Vain, F., Ha, J.-K., & MacDonell, R. J. (2026). Symmetry conservation with Trotterization and Quantum Phase Estimation. [arXiv:2607.01560v1](https://arxiv.org/abs/2607.01560v1)
    - Cited in the [QFD guide](algorithms/qfd_guide.md).
- Parrish, R. M., & McMahon, P. L. (2019). Quantum Filter Diagonalization: Quantum Eigendecomposition without Full Quantum Phase Estimation. [arXiv:1909.08925v1](https://arxiv.org/abs/1909.08925v1)
    - Cited in the [QFD guide](algorithms/qfd_guide.md), the [QFD API](api/algorithms/qfd.md) and the [Release notes](release_notes.md).
