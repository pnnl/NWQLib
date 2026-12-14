# Example notebooks

Each notebook solves one scientific problem with NWQLib, compares the answer with a classical reference and reports what the quantum circuits cost. The exception is the resource-estimation notebook, which plans problems too large to simulate and reports only their cost. The notebooks in this folder include their outputs, so they can be read without running them.

For the default QSCI ground energy from a Hamiltonian, run [qsci_ground_state.py](qsci_ground_state.py) with a total shot budget. The [QSCI notebook](qsci_active_space_intro.ipynb) runs the default workflow and shows how to supply circuits, import counts or replay a saved Result.

## Start from the problem you have

To **add shots after seeing a result**, start with Section 4 of the [IBM notebook](ibm_hardware_run.ipynb) on local Aer. Pick a count table, call `run.measure_extra` to measure that setting again, then use `run.analyze(additional=[extra])` to compare the original and combined estimates. The [H₂ measurement example](gcim_qfd_shallow_workflows.ipynb) shows how to add shots to a single group in FixedGCIM or QFD. The [eigenvalue introduction](gcim_lanczos_qpe_eigenvalue_intro.ipynb) covers Lanczos, RFE and SPE. The [IonQ](ionq_emulator_run.ipynb) and [Nexus](quantinuum_nexus_run.ipynb) notebooks show how to repeat an expectation measurement or a QCELS query on a hosted simulator.

| You have | Notebook | Methods | Largest simulated circuit | Run time | Extras |
| --- | --- | --- | --- | --- | --- |
| A linear system, $A x = b$ | [qls_linear_system_intro](qls_linear_system_intro.ipynb): steady heat in a plate | QSVT (quantum singular value transformation) inverse, Dalzell kernel shortcut ([Dalzell (2024)](https://arxiv.org/abs/2406.12086v2)) | 12 qubits | about 12 s | `aer,notebook` |
| A linear ODE, $du/dt = -A u + b$ | [lchs_linear_dynamics_intro](lchs_linear_dynamics_intro.ipynb): a pulse carried and spread by a flow | LCHS (linear combination of Hamiltonian simulation) kernels, quadratures and state preparation | 12 qubits | about 29 s | `aer,notebook,tensor` |
| A Hamiltonian | [gcim_lanczos_qpe_eigenvalue_intro](gcim_lanczos_qpe_eigenvalue_intro.ipynb): ground-state energy of a stretched H4 chain | ADAPT-GCiM (generator coordinate inspired method), QFD (quantum filter diagonalization), Chebyshev Lanczos, QCELS | 9 qubits | about 15 s | `aer,notebook,chemistry` |
| An active-space Hamiltonian, supplied circuits or occupation counts | [qsci_active_space_intro](qsci_active_space_intro.ipynb): a guided two-site ground energy, custom circuits and counts, and a selection comparison on six- and eight-site Hubbard chains | QSCI (quantum-selected configuration interaction) with measured and spin-string candidates, groups of double excitations and two mixing windows | 4 and 12 qubits on Aer, plus recorded 16-qubit IBM counts | about 15 s | `aer,notebook` |
| An objective, bounds and optional constraints | [qhd_optimization_intro](qhd_optimization_intro.ipynb): a two-valley function of two variables and a quadratic on the unit disk | Quantum Hamiltonian descent (QHD), augmented Lagrangian for constraints | 12 qubits | about 31 s | `aer,notebook` |
| A molecule, and a limit on circuit depth or measurement cost | [gcim_qfd_shallow_workflows](gcim_qfd_shallow_workflows.ipynb): measurement and basis choices for H2 and a stretched H4 chain, and a planned 26-qubit model | ADAPT-GCiM with default and bounded growth, `FixedGCIM`, QFD | 9 qubits | about 37 s | `aer,notebook,chemistry` |
| A problem from a paper: heat flow with a boundary penalty | [lchs_scientific](lchs_scientific.ipynb): [Schleich et al. (2025)](https://arxiv.org/abs/2506.21751v1) | LCHS with a constant source | 10 qubits | about 22 s | `aer,notebook` |
| A problem from a paper: collision relaxation in a fluid | [qls_scientific](qls_scientific.ipynb): [Li et al. (2025b)](https://doi.org/10.1103/PhysRevResearch.7.013036) | Dalzell kernel shortcut | 10 qubits | about 8 s | `aer,notebook` |
| A problem from a paper: precise and constrained optimization on a coarse grid | [qhd_scientific](qhd_scientific.ipynb): [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), shifted Ackley and constrained Rastrigin | Quantum Hamiltonian descent with box refinement, augmented Lagrangian with refinement in every round | 4 qubits, and 10-qubit grid models evolved classically | about 55 s | `aer,notebook` |
| A problem at 80 to 100 system qubits, and the question of what it would cost | [resource_estimation_at_scale](resource_estimation_at_scale.ipynb): a linear system, heat flow, two spin chains, a parity Hamiltonian and a three-variable quadratic, planned only | QLS (quantum linear system solver), LCHS, QCELS, `FixedGCIM`, QHD in one-hot and binary encodings | none. Planned circuits reach 109 qubits in total, for LCHS at 100 system qubits | about 21 s | `aer,notebook` |

Each notebook in the table has one of these roles:

- The introductions, `qls_linear_system_intro`, `lchs_linear_dynamics_intro`, `gcim_lanczos_qpe_eigenvalue_intro`, `qsci_active_space_intro` and `qhd_optimization_intro`, each show how to put in your own problem.
- `gcim_qfd_shallow_workflows` compares the GCiM and QFD inputs that change only the measurement with the inputs that change the basis, on small molecules.
- `lchs_scientific`, `qls_scientific` and `qhd_scientific` develop problems from published papers.
- `resource_estimation_at_scale` plans QLS, LCHS, QPE (quantum phase estimation) and GCiM at 80 to 100 system qubits, beyond state-vector simulation, and estimates the cost of one three-variable QHD step whose one-hot encoding takes up to 96 qubits. It labels each count as exact, an upper bound, an estimate or unavailable.

Run times are the wall times of executing each notebook with `generators/build_notebooks.py`, kernel start included, on an Apple M3 Max with 36 GiB of memory. The first cell of each notebook names the Python, Qiskit and Aer versions of that run.

## Run on the Quantinuum H2 emulator

The [Quantinuum Nexus notebook](quantinuum_nexus_run.ipynb) estimates an eigenvalue from six circuits. The default cells compare an Aer result with recorded H2-1LE measurements. The optional live example shows how to save or switch your login, create a project or use an existing one, and submit and reopen a Run.

## Run on IonQ's Forte 1 noise-model simulator

The [IonQ notebook](ionq_emulator_run.ipynb) measures a two-qubit energy from one circuit of 64 shots. The default cells analyze counts that IonQ's cloud simulator returned with the `forte-1` noise model, show how the order of the qubits in a count changes the energy, and submit nothing. The optional live example shows how to provide or switch your IonQ API key, submit the same Plan to the simulator and reopen the saved Result. It needs the `ionq` and `notebook` extras.

## Run on an IBM device

[ibm_hardware_run](ibm_hardware_run.ipynb) shows how to run a Plan on an IBM device with your own account, limit its circuits, shots and execution time, and reopen it after an interruption without sending its jobs again.

Its first example analyzes with both candidate rules the counts that QSCI measured on `ibm_boston` for an eight-site Hubbard chain, then rehearses the same Plan on the Aer simulator, including closing and reopening the Run. Its second example puts one particle on two sites, in a state with one angle that the notebook chooses on your computer by minimizing the state's energy. At that angle the energy equals the lowest energy of the two-site model, −√5/2 in units of the hopping amplitude, compared with −1/2 for the particle on the lower-energy site.

Running all cells submits nothing, needs no IBM account and needs the `aer` and `notebook` extras. A live run starts only when you switch it on in the notebook. The QSCI example sends its three circuits in one Sampler job. The Estimator example sends one job to estimate the energy at the chosen angle. A live run needs:

- the `ibm` extra
- an IBM Quantum Platform account that you have saved on your computer under a name of your choice
- the full CRN of your instance ([IBM Runtime credentials](https://pnnl.github.io/NWQLib/ibm/#credentials))

Each of the five introductions says in one place what its Method measured in its IBM run, listed in [Runs on IBM hardware](https://pnnl.github.io/NWQLib/ibm/#runs-on-ibm-hardware).

## Run a notebook

Download a notebook from this folder, or clone the repository to get all of them:

```bash
git clone https://github.com/pnnl/NWQLib.git
```

Install NWQLib with the extras in the notebook's row, for example for the linear-system notebook:

```bash
python -m pip install "nwqlib[aer,notebook]"
```

The linear-ODE notebook compares matrix-product-state loading, which needs the `tensor` extra and `scikit_tt`, installed separately as [Install and first result](https://pnnl.github.io/NWQLib/quickstart/#install) shows.

The `chemistry` extra supplies the molecular Hamiltonian of the eigenvalue notebook. That notebook also runs circuits on Aer, so on Linux, start Jupyter with the OpenMP runtime of PySCF preloaded, as [Dependency issues](../docs/dependency_issues.md#openmp-runtime-with-pyscf-on-linux) shows.

The QSCI notebook and the IBM hardware notebook both read [qsci_design.py](qsci_design.py), [ibm_hardware_data.py](ibm_hardware_data.py) and [data/ibm_boston_hubbard_counts.json](data/ibm_boston_hubbard_counts.json) from this folder. `qsci_design.py` reads a QSCI measurement design, applies the design's orbital rotation to your integrals and builds the preparations of its mixing windows and groups of double excitations. You can copy it for your own design. `ibm_hardware_data.py` reads the recorded `ibm_boston` counts from the JSON file.

Installing NWQLib, with any extras, does not install these example files. To get them, do one of the following:

- Clone the repository.
- Use the `examples` folder of an extracted NWQLib source distribution.
- Download the three files next to the notebook, with the JSON file in a `data` folder.

Open the notebook in Jupyter and run all cells.

`python -m nwqlib algorithms` lists every method with the outputs it supports, and `python -m nwqlib card qls` prints one method's declared inputs, references and limitations. [Why NWQLib](../docs/why_nwqlib.md) compares NWQLib's problem-level workflow with other quantum software packages.

## Edit a notebook

The notebooks are generated from the percent-format sources in `generators/`. After editing a source, rebuild and execute its notebook from the repository root:

```bash
python examples/generators/build_notebooks.py qls_linear_system_intro --execute
```

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Dalzell, A. M. (2024). A shortcut to an optimal quantum linear system solver. [arXiv:2406.12086v2](https://arxiv.org/abs/2406.12086v2)
- Li, X., Yin, X., Wiebe, N., Chun, J., Schenter, G. K., Cheung, M. S., & Mülmenstädt, J. (2025b). Potential quantum advantage for simulation of fluid dynamics. Physical Review Research, 7, 013036. [doi:10.1103/PhysRevResearch.7.013036](https://doi.org/10.1103/PhysRevResearch.7.013036) [arXiv:2303.16550v3](https://arxiv.org/abs/2303.16550v3)
- Schleich, P., Kharazi, T., Li, X., Liu, J.-P., Aspuru-Guzik, A., & Wiebe, N. (2025). Arbitrary Boundary Conditions and Constraints in Quantum Algorithms for Differential Equations via Penalty Projections. [arXiv:2506.21751v1](https://arxiv.org/abs/2506.21751v1)
- Wu, Z., Li, M., Zheng, M., Wang, M., Liu, J., Stein, S., Li, A., Chen, Y., & Liu, C. (2026). Benchmarking and Resource Analysis for Augmented-Lagrangian Quantum Hamiltonian Descent. [arXiv:2605.12066v1](https://arxiv.org/abs/2605.12066v1)
