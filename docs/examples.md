# Examples

The notebooks in [`examples/`](https://github.com/pnnl/NWQLib/tree/main/examples) apply NWQLib to complete scientific problems. Each introductory and scientific notebook solves its problem with a quantum algorithm and shows on its first screen the answer, its comparison with an independent classical reference and its cost.

The resource-estimation notebook plans problems too large to simulate and reports only their cost. The notebooks in the repository include their outputs, so they can be read on GitHub without running them.

The QSCI notebook runs the [guided workflow](algorithms/qsci_guide.md#guided-ground-state) from a Hamiltonian, a reference and a total shot budget. Section 4 shows how to supply circuits, import counts, replay a Result or run on IBM hardware.

## Start from the problem you have

| You have | Notebook | Methods | Largest simulated circuit | Run time | Extras |
| --- | --- | --- | --- | --- | --- |
| A linear system, $A x = b$ | [`examples/qls_linear_system_intro.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/qls_linear_system_intro.ipynb): steady heat in a plate | QSVT (quantum singular value transformation) inverse, Dalzell kernel shortcut ([Dalzell (2024)](https://arxiv.org/abs/2406.12086v2)) | 12 qubits | about 12 s | `aer,notebook` |
| A linear ODE, $du/dt = -A u + b$ | [`examples/lchs_linear_dynamics_intro.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/lchs_linear_dynamics_intro.ipynb): a pulse carried and spread by a flow | LCHS (linear combination of Hamiltonian simulation) kernels, quadratures and state preparation | 12 qubits | about 29 s | `aer,notebook,tensor` |
| A Hamiltonian | [`examples/gcim_lanczos_qpe_eigenvalue_intro.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/gcim_lanczos_qpe_eigenvalue_intro.ipynb): ground-state energy of a stretched H4 chain | ADAPT-GCiM (generator coordinate inspired method), QFD (quantum filter diagonalization), Chebyshev Lanczos, QCELS | 9 qubits | about 15 s | `aer,notebook,chemistry` |
| An active-space Hamiltonian, supplied circuits or occupation counts | [`examples/qsci_active_space_intro.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/qsci_active_space_intro.ipynb): a guided two-site ground energy, custom circuits and counts, and a selection comparison on six- and eight-site Hubbard chains | QSCI (quantum-selected configuration interaction) with measured and spin-string candidates | 4 and 12 qubits on Aer, plus recorded 16-qubit IBM counts | about 15 s | `aer,notebook` |
| An objective, bounds and optional constraints | [`examples/qhd_optimization_intro.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/qhd_optimization_intro.ipynb): a two-valley function of two variables and a quadratic on the unit disk | Quantum Hamiltonian descent (QHD), augmented Lagrangian for constraints | 12 qubits | about 31 s | `aer,notebook` |
| A molecule, and a limit on circuit depth or measurement cost | [`examples/gcim_qfd_shallow_workflows.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/gcim_qfd_shallow_workflows.ipynb): measurement and basis choices for H2 and a stretched H4 chain, and a planned 26-qubit model | ADAPT-GCiM with default and bounded growth, `FixedGCIM`, QFD | 9 qubits | about 37 s | `aer,notebook,chemistry` |
| A problem from a paper: heat flow with a boundary penalty | [`examples/lchs_scientific.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/lchs_scientific.ipynb) | LCHS with a constant source | 10 qubits | about 22 s | `aer,notebook` |
| A problem from a paper: collision relaxation in a fluid | [`examples/qls_scientific.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/qls_scientific.ipynb) | Dalzell kernel shortcut | 10 qubits | about 8 s | `aer,notebook` |
| A problem from a paper: precise and constrained optimization on a coarse grid | [`examples/qhd_scientific.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/qhd_scientific.ipynb) | Quantum Hamiltonian descent with box refinement, augmented Lagrangian with refinement in every round | 4 qubits, and 10-qubit grid models evolved classically | about 55 s | `aer,notebook` |
| A problem at 80 to 100 system qubits, and the question of what it would cost | [`examples/resource_estimation_at_scale.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/resource_estimation_at_scale.ipynb): a linear system, heat flow, two spin chains, a parity Hamiltonian and a three-variable quadratic, planned only | QLS (quantum linear system solver), LCHS, QCELS, `FixedGCIM`, QHD in one-hot and binary encodings | none. Planned circuits reach 109 qubits in total, for LCHS at 100 system qubits | about 21 s | `aer,notebook` |

Run times are the wall times of executing each notebook with `examples/generators/build_notebooks.py`, kernel start included, on an Apple M3 Max with 36 GiB of memory. The first cell of each notebook names the Python, Qiskit and Aer versions of that run.

`python -m nwqlib algorithms` lists every method with the outputs it supports, and `python -m nwqlib card qls` prints one method's declared inputs, references and limitations. [Why NWQLib](why_nwqlib.md) compares NWQLib's problem-level workflow with other quantum software packages.

To connect a notebook step to its paper, open the guide of the method it calls. The guide's source map lists each implemented step with its paper equation and the function that computes it. The [code tour](CODE_TOUR.md#find-the-source-and-reason-for-a-line-of-code) explains how to follow a line of code back to its source and to the reason for any departure.

To run a Method on an IBM device, start from [Run a Method on an IBM device](#ibm-hardware-workflow).

## Run the notebooks {#running-the-notebooks}

Download a notebook from the [`examples/`](https://github.com/pnnl/NWQLib/tree/main/examples) folder on GitHub, or clone the repository to get all of them:

```bash
git clone https://github.com/pnnl/NWQLib.git
```

Install NWQLib with the extras that the notebook needs, listed in [Start from the problem you have](#start-from-the-problem-you-have). The linear-system notebook, for example, needs the simulator and notebook extras:

```bash
python -m pip install "nwqlib[aer,notebook]"
```

The QSCI notebook and the IBM hardware notebook both read three example files. `examples/qsci_design.py` reads the QSCI measurement design, and `examples/ibm_hardware_data.py` reads the recorded `ibm_boston` counts from `examples/data/ibm_boston_hubbard_counts.json`. Installing NWQLib, with any extras, does not install these example files. To get them, do one of the following:

- Clone the repository.
- Use the `examples` folder of an extracted NWQLib source distribution.
- Download the three files next to the notebook, with the JSON file in a `data` folder.

The `tensor` extra of the linear-ODE notebook also needs `scikit_tt`, installed separately as [Install and first result](quickstart.md#install) shows.

Open the notebook in Jupyter and run all cells. With the supplied inputs, the introductory and scientific notebooks simulate circuits of at most 12 qubits. The [IBM hardware notebook](#ibm-hardware-workflow) also runs a 16-qubit QSCI simulation on Aer. The parameter cell near the top holds the inputs and method settings that the text refers to.

The notebooks are generated from the percent-format sources in `examples/generators/`. The [maintenance guide](MAINTENANCE.md#notebook-generation) explains how to edit and rebuild them.

## Introductory notebooks

The result cards in the QLS, LCHS, GCiM and QHD introductions give the answer, the error against a classical reference, the quantum cost and the classical cost. The quantum cost counts qubits, CX gates and shots. The classical cost gives memory, planning work and seconds on the computer that ran it. Planning work is counted in [work units](glossary.md#work-units), a nominal measure of classical computation.

In the QLS, LCHS, GCiM and QHD introductions, Sections 1 to 5 cover whether a problem will run, its cost and accuracy, its largest practical size and the method's assumptions. Section 1 gives a request that reaches a limit and shows how to change it.

These four notebooks show how to substitute your own input in Section 6. Their Go deeper sections explain the parameters that control accuracy and cost. Their appendices give the full resource estimate or, for the GCiM eigenvalue notebook, circuit counts, and show how to reopen and reanalyze a saved result. The QSCI introduction takes a Hamiltonian in its first cell. Section 4 covers custom circuits, external counts, saved Results and optional IBM execution.

The notebook names start with the algorithms they cover, followed by the mathematical problem, so a reader with an equivalent problem from another field can find them.

| Notebook | Problem |
| --- | --- |
| [`examples/qls_linear_system_intro.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/qls_linear_system_intro.ipynb) | Steady heat in a square plate, a 16-unknown linear system |
| [`examples/lchs_linear_dynamics_intro.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/lchs_linear_dynamics_intro.ipynb) | A pulse carried and spread by a flow, a non-unitary linear ODE |
| [`examples/gcim_lanczos_qpe_eigenvalue_intro.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/gcim_lanczos_qpe_eigenvalue_intro.ipynb) | Ground-state energy of a stretched H4 chain, 8 qubits. Hamiltonian from a molecular geometry or a Pauli sum. |
| [`examples/qsci_active_space_intro.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/qsci_active_space_intro.ipynb) | Ground energy of a two-site Hubbard model and determinant selection on six- and eight-site chains |
| [`examples/qhd_optimization_intro.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/qhd_optimization_intro.ipynb) | A two-valley function of two variables, and a quadratic on the unit disk |

### Algorithms and choices shown in each introduction

The QLS introduction, `qls_linear_system_intro.ipynb`, shows:

- the answer with its quantum and classical cost
- a refusal by `max_work` and its remedy
- a more ill-conditioned system and its larger polynomial degree
- predicted CX counts against compiled CX counts
- the error against the polynomial's allowance
- QSVT inverse polynomial, condition number and polynomial degree
- a finite-shot quadratic form
- the Dalzell kernel shortcut and its norm guess
- accuracy against CX count

The LCHS introduction, `lchs_linear_dynamics_intro.ipynb`, shows:

- the answer with its quantum and classical cost
- a refusal by `max_quadrature_work` and its remedy
- predicted CX counts against compiled CX counts
- the error beside the Plan's kernel and quadrature bounds
- LCHS with the An–Childs–Lin ([An et al. (2026)](https://arxiv.org/abs/2312.03916v2)), Cauchy and Low–Somma ([Low and Somma (2025)](https://arxiv.org/abs/2508.19238v2)) kernels
- Gauss and uniform quadratures
- Trotter error against quadrature error
- exact and matrix-product-state loading of the coefficient and initial states
- a driven oscillator with a constant source

The GCiM eigenvalue introduction, `gcim_lanczos_qpe_eigenvalue_intro.ipynb`, shows:

- the answer with its quantum and classical cost
- a refusal of QCELS by `max_work` and its remedy
- ADAPT-GCiM ([Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3))
- convergence against HF, MP2, CCSD and FCI
- reanalysis of the stored matrix elements with another overlap cutoff
- the same algorithm run as quantum circuits on H2
- the grouped and termwise setting counts with finite shots
- Chebyshev Lanczos, QCELS and QFD from the fermionic step on the H4 Hamiltonian

The QSCI introduction, `qsci_active_space_intro.ipynb`, starts from a Hamiltonian, shows the total and per-circuit shot budgets, and reanalyzes counts in their measurement orbitals. It also compares determinant selection rules on a six-site chain and on recorded eight-site counts from `ibm_boston`.

The QHD introduction, `qhd_optimization_intro.ipynb`, shows:

- the answer with its quantum and classical cost and the budget of the gradient-descent baseline
- a refusal of a 22-qubit circuit and the classical-execution remedy
- quantum Hamiltonian descent on a one-hot grid
- the most probable point and the best observed point (`candidate`)
- mechanism comparison with gradient descent
- predicted CX counts against compiled CX counts
- finite-shot sampling
- the effect of the schedule
- an inequality constraint by an augmented-Lagrangian sequence of QHD solves with its evaluated finite-grid reference
- the circuit of each round compared with its classical evolution at the same step count
- slack variables for inequality constraints

## Measurement and basis choices for small molecules

[`examples/gcim_qfd_shallow_workflows.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/gcim_qfd_shallow_workflows.ipynb) compares two kinds of input on H₂ and the stretched H₄ chain of the eigenvalue notebook: the inputs that change only how ADAPT-GCiM, `FixedGCIM` and QFD measure their matrix elements, and the inputs that change the basis. Each energy is compared with FCI, and each choice with its settings, shots, compiled CX gates or pairs of basis states. A 26-qubit model is planned without running it.

| Notebook | Problems |
| --- | --- |
| [`examples/gcim_qfd_shallow_workflows.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/gcim_qfd_shallow_workflows.ipynb) | H₂ at 0.74 Å, a stretched H₄ chain and a 26-qubit spin model, planned only |

The notebook shows these algorithms and choices:

- the answer with its quantum and classical cost
- prefix and controlled pair preparation with compiled CX counts
- real-only and complex measurement with their settings and shots
- default and bounded ADAPT growth with their basis sizes, longest products and pairs of basis states
- three and five QFD powers
- a 26-qubit `FixedGCIM` and QFD plan with exact CX counts
- your own Pauli sum
- a refusal of real-only QFD measurement

## Scientific notebooks

Each scientific notebook develops a problem from a published paper. Its first screen answers the paper's question, compares the quantum result with the references needed to interpret it and gives the quantum and classical cost.

The main path then asks whether the problem will run, what it costs, how accurate the answer is, how large the problem can grow and what the method assumes. Appendices hold the construction details and further checks.

| Notebook | Source paper | Question |
| --- | --- | --- |
| [`examples/lchs_scientific.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/lchs_scientific.ipynb) | [Schleich et al. (2025)](https://arxiv.org/abs/2506.21751v1) | How much of the error in a heated rod comes from an imaginary boundary penalty, and how much from solving the penalized equation with LCHS? |
| [`examples/qls_scientific.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/qls_scientific.ipynb) | [Li et al. (2025b)](https://doi.org/10.1103/PhysRevResearch.7.013036) | Does the Dalzell kernel shortcut, applied to a small collision history, resolve its relaxation better than a no-evolution baseline? |
| [`examples/qhd_scientific.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/qhd_scientific.ipynb) | [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1) | How close do box refinement on the shifted Ackley function, and an augmented Lagrangian with refinement on a constrained Rastrigin function, come to the known optima on small binary grids, and how many shots find such a point? What separates a passed stopping test from a met accuracy target? |

## Run QCELS on the Quantinuum H2 emulator

The [Quantinuum Nexus notebook](https://github.com/pnnl/NWQLib/blob/main/examples/quantinuum_nexus_run.ipynb) estimates an eigenvalue from six circuits. The default cells compare an Aer result with measurements from the Nexus-hosted H2-1LE emulator. To run your own circuits, the notebook shows how to save a login, switch accounts, select or create a project, and reopen a submitted Run.

## Measure an energy on IonQ's Forte 1 noise-model simulator

The [IonQ notebook](https://github.com/pnnl/NWQLib/blob/main/examples/ionq_emulator_run.ipynb) measures a two-qubit energy from one circuit of 64 shots. The default cells analyze counts that IonQ's cloud simulator returned with the `forte-1` noise model, which simulates Forte 1 errors classically, and show how the order of the qubits in a count changes the energy. To run it yourself, the notebook shows how to provide or switch your IonQ API key, submit the same Plan to the simulator and reopen the saved Result. It needs the `ionq` and `notebook` extras.

## Run a Method on an IBM device {#ibm-hardware-workflow}

[`examples/ibm_hardware_run.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/ibm_hardware_run.ipynb) shows how to run a Plan on an IBM device with your own account, limit its circuits, shots and execution time, and reopen it after an interruption without sending its jobs again.

Its first example analyzes with both candidate rules the counts that QSCI measured on `ibm_boston` for an eight-site Hubbard chain, then rehearses the same Plan on the Aer simulator, including closing and reopening the Run. Its second example puts one particle on two sites, in a state with one angle that the notebook chooses on your computer by minimizing the state's energy. At that angle the energy equals the lowest energy of the two-site model, −√5/2 in units of the hopping amplitude, compared with −1/2 for the particle on the lower-energy site.

With the default `LIVE = None`, running all cells submits nothing to IBM, needs no IBM account and uses the `aer` and `notebook` extras. To run on a device, choose one Plan per Run folder.

- `LIVE = "sampler"` sends the three QSCI circuits in one [Sampler job](ibm.md), because each requests 2,000 shots. The circuits share the 20-second job limit. The recorded `ibm_boston` measurements used three jobs.
- `LIVE = "estimator"` sends one Estimator job for the energy at the chosen angle.
- `LIVE = "my_plan"` sends the Plan you defined in Section 4.

A live run needs all three items below.

- the `ibm` extra
- an IBM Quantum Platform account, using a saved profile or a session key as shown in Section 5
- the full CRN of your instance ([IBM Runtime credentials](ibm.md#credentials))

Each introduction says in one place what its Method measured in its IBM run, listed in [Runs on IBM hardware](ibm.md#runs-on-ibm-hardware), and how that differs from the notebook's own simulation:

| Introduction | Section | What its IBM run measured |
| --- | --- | --- |
| QLS | Go deeper B | The normalized expectation of $Z$ for a $2\times2$ system from one circuit of 4000 shots, instead of the solution vector of the plate |
| LCHS | Go deeper E | A quadratic form of a one-qubit problem from 1024 one-shot rows sent as one job, instead of the vector $u(T)$ of the pulse |
| GCiM eigenvalue | Go deeper B | One ADAPT-GCiM iteration on a one-qubit operator, instead of the energy of the H4 chain |
| QHD | Go deeper B | The probability kept on the best point of a four-point grid, instead of the probability of every grid point |
| QSCI | Section 5 | Both candidate rules on one set of device counts of an eight-site Hubbard chain on 16 qubits |

## Resource estimation at scale

[`examples/resource_estimation_at_scale.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/resource_estimation_at_scale.ipynb) plans QLS, LCHS, two spin chains for QPE (quantum phase estimation) and one fixed GCiM trial basis at 80, 90 and 100 system qubits. The largest of these circuits, LCHS for heat flow at 100 system qubits, has 109 qubits in total. The notebook also estimates the cost of one QHD step for a three-variable quadratic on 8 to 32 grid points per variable, in the one-hot and binary encodings. At 32 points per variable, the one-hot encoding uses 96 logical qubits and the binary encoding 15. The notebook simulates no circuit.

Its opening cells give the quantum and classical cost of each 100-qubit plan. They compare the CX counts given by the formulas with those of compiled circuits of periodic QLS and periodic LCHS at 4 to 16 system qubits and of QCELS on the Ising and Heisenberg chains at 4 and 8 spins. There are 14 checks in all, and the counts are equal in each. The 80- to 100-qubit counts rest on the same formulas.

The notebook reports qubits, encoding queries, branches, product-formula steps, shots and CX gates with their labels (exact count, upper bound, estimate or unavailable), the error bounds obtained at these costs, and the state-vector memory these sizes would need. Its summary states what the plans do not establish.

Appendix A rederives the CX counts, the QPE logical operations, the LCHS bounds, the QHD counts and evolution bounds, and the LCHS and QPE step counts independently of NWQLib. Appendix E lists every compiled comparison with its compiler settings, including three small QHD circuits and a three-qubit GCiM plan.

| Notebook | Problems |
| --- | --- |
| [`examples/resource_estimation_at_scale.ipynb`](https://github.com/pnnl/NWQLib/blob/main/examples/resource_estimation_at_scale.ipynb) | A screened Poisson system on a ring, heat flow on a ring, periodic Ising and Heisenberg chains, and a parity Hamiltonian, at 80 to 100 system qubits, and a coupled quadratic in three variables on 8 to 32 grid points per variable |

The notebook shows these algorithms and choices:

- each plan's quantum and classical cost
- CX counts of the formulas against compiled circuits at small sizes
- a construction-limit refusal
- QLS degree and CX against the requested tolerance
- an LCHS error budget and its Strang step count
- QCELS step counts from the Hamiltonian's commutators with a commuting counterexample
- the settings, shots and CX bound of a two-state GCiM basis
- the largest state vector that fits on this machine
- the qubit, CX and rotation tradeoff of one-hot and binary QHD with its ideal-evolution bound

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- An, D., Childs, A. M., & Lin, L. (2026). Quantum algorithm for linear non-unitary dynamics with near-optimal dependence on all parameters. Communications in Mathematical Physics, 407(1), 19. [arXiv:2312.03916v2](https://arxiv.org/abs/2312.03916v2)
- Dalzell, A. M. (2024). A shortcut to an optimal quantum linear system solver. [arXiv:2406.12086v2](https://arxiv.org/abs/2406.12086v2)
- Li, X., Yin, X., Wiebe, N., Chun, J., Schenter, G. K., Cheung, M. S., & Mülmenstädt, J. (2025b). Potential quantum advantage for simulation of fluid dynamics. Physical Review Research, 7, 013036. [doi:10.1103/PhysRevResearch.7.013036](https://doi.org/10.1103/PhysRevResearch.7.013036) [arXiv:2303.16550v3](https://arxiv.org/abs/2303.16550v3)
- Low, G. H., & Somma, R. D. (2025). Optimal quantum simulation of linear non-unitary dynamics. [arXiv:2508.19238v2](https://arxiv.org/abs/2508.19238v2)
- Schleich, P., Kharazi, T., Li, X., Liu, J.-P., Aspuru-Guzik, A., & Wiebe, N. (2025). Arbitrary Boundary Conditions and Constraints in Quantum Algorithms for Differential Equations via Penalty Projections. [arXiv:2506.21751v1](https://arxiv.org/abs/2506.21751v1)
- Wu, Z., Li, M., Zheng, M., Wang, M., Liu, J., Stein, S., Li, A., Chen, Y., & Liu, C. (2026). Benchmarking and Resource Analysis for Augmented-Lagrangian Quantum Hamiltonian Descent. [arXiv:2605.12066v1](https://arxiv.org/abs/2605.12066v1)
- Zheng, M., Peng, B., Li, A., Yang, X., & Kowalski, K. (2024). Unleashed from constrained optimization: quantum computing for quantum chemistry employing generator coordinate inspired method. npj Quantum Information, 10, 127. [arXiv:2312.07691v3](https://arxiv.org/abs/2312.07691v3) [doi:10.1038/s41534-024-00916-8](https://doi.org/10.1038/s41534-024-00916-8)
