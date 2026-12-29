# NWQLib: Northwest Quantum Library

[![PyPI](https://img.shields.io/pypi/v/nwqlib.svg)](https://pypi.org/project/nwqlib/)    [![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://pypi.org/project/nwqlib/)    [![License](https://img.shields.io/badge/license-BSD--2--Clause-blue.svg)](https://github.com/pnnl/NWQLib/blob/main/LICENSE)    [![Documentation](https://img.shields.io/badge/docs-pnnl.github.io%2FNWQLib-blue.svg)](https://pnnl.github.io/NWQLib/)    [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23074265.svg)](https://doi.org/10.5281/zenodo.23074265)

NWQLib applies quantum algorithms to scientific problems. You state the problem and choose a method, and NWQLib plans the circuit construction, runs it on the backend you choose and returns the result with its resource counts and what is known about its error. Circuits are built with Qiskit.

Documentation: <https://pnnl.github.io/NWQLib/>

## Installation

NWQLib requires Python 3.12 or later. Install the package with the local Aer simulator:

```bash
python -m pip install "nwqlib[aer]"
```

This command installs everything you need for [First result](#first-result). For another task, choose the extras in brackets.

| To do this | Install |
| --- | --- |
| Run a local example notebook | `python -m pip install "nwqlib[aer,notebook]"`. Download the notebook and its data from the [examples folder](https://github.com/pnnl/NWQLib/tree/main/examples). The [examples guide](https://pnnl.github.io/NWQLib/examples/) lists the extras for each notebook. |
| Build a molecular Hamiltonian in a notebook | `python -m pip install "nwqlib[aer,notebook,chemistry]"` |
| Run the IBM hardware notebook | `python -m pip install "nwqlib[aer,notebook,ibm]"`. For IBM Runtime in a Python script, `nwqlib[ibm]` is sufficient. |
| Build circuits or run on another provider | Use `nwqlib[qiskit]` to build circuits, `nwqlib[ionq]` for IonQ, or `nwqlib[nexus]` for Quantinuum Nexus. Each includes Qiskit. |

For classical evaluation with numerical inputs, install the base package with `python -m pip install nwqlib`. It supports `execution="classical"` for these methods, on their supported inputs and options:

- LCHS, linear combination of Hamiltonian simulation
- QLS, quantum linear system solver
- the quantum phase estimation (QPE) methods QCELS, SPE (statistical phase estimation), RFE (randomized Fourier estimation) and RWPE (random-walk phase estimation)
- QHD, quantum Hamiltonian descent
- Expectation and Lanczos
- `FixedGCIM` and `ADAPT`, the generator coordinate inspired method (GCiM) with a fixed basis and ADAPT-GCiM

The base package can also describe methods and plan LCHS with its default settings. If your initial or trial state is defined by a circuit, add `qiskit` to expand it.

Pip chooses compatible packages using the [declared dependency ranges](pyproject.toml). To reproduce the stable test environment, use the [version constraints](docs/ENVIRONMENT_LOCK.txt) for Python 3.14.10, Qiskit 2.6.2 and Qiskit Aer 0.18.4. See the [full list of extras](https://pnnl.github.io/NWQLib/quickstart/#install), [backend support](https://pnnl.github.io/NWQLib/backends/) or [development setup](https://pnnl.github.io/NWQLib/development/setup/) for other installations.

## First result

To solve `du/dt = -A u` with a small physical input:

```python
from nwqlib import LinearDynamics, solve
from nwqlib.algorithms import LCHS

problem = LinearDynamics(
    A=[[0.4, 0.15], [0.05, 0.25]],
    initial_state=[1.0, 0.0],
    time=0.1,
)
result = solve(problem, method=LCHS())
print(result.solution)
```

```text
[ 0.96006038-1.54057280e-12j -0.00513885+3.61491025e-13j]
```

With its default settings, LCHS uses nine qubits to approximate the solution vector at the requested time, including its scale and phase. [Install and first result](https://pnnl.github.io/NWQLib/quickstart/) compares it with an independent reference and shows how to change the approximation. Each method accepts its own input forms and conversions, which its algorithm guide describes.

The [example notebooks](https://github.com/pnnl/NWQLib/tree/main/examples) solve complete scientific problems from input to result, error and circuit cost: molecular ground-state energy, a linear system, linear dynamics and optimization. Another notebook compares the GCiM and QFD (quantum filter diagonalization) inputs that change only the measurement with the inputs that change the basis, on small molecules. The [examples guide](https://pnnl.github.io/NWQLib/examples/) points you to the notebook that matches your problem.

The resource-estimation notebook estimates the resources of a linear system, heat flow, two spin chains and a GCiM trial basis at 80 to 100 system qubits. Its largest circuit, LCHS for heat flow, has 109 qubits in total. It also estimates one QHD step on a three-variable grid of 32 points per variable, which takes 96 qubits in the one-hot encoding.

The [mathematics page](https://pnnl.github.io/NWQLib/mathematics/) states the bounds, resource formulas and error budgets that NWQLib uses, each with its proof or source and the code that implements it.

## Choose a task

| Task | Read |
| --- | --- |
| Install and get a first result | [Install and first result](https://pnnl.github.io/NWQLib/quickstart/), [examples](https://pnnl.github.io/NWQLib/examples/) |
| Learn what Problem, Method, Plan, Run and Result are | [How NWQLib works](https://pnnl.github.io/NWQLib/how_it_works/) |
| Choose a problem and output | [Choose a problem and output](https://pnnl.github.io/NWQLib/problems/) |
| Compare NWQLib with other quantum packages | [Why NWQLib](https://pnnl.github.io/NWQLib/why_nwqlib/) |
| Compare methods and inspect results | [Plan, compare and solve](https://pnnl.github.io/NWQLib/scientist/) |
| Supply operators and states | [Supply inputs](https://pnnl.github.io/NWQLib/inputs/) |
| Estimate qubits, gate counts, shots and memory | [Estimate resources](https://pnnl.github.io/NWQLib/resources/) |
| Estimate an energy from existing counts | [Fermionic occupations](https://pnnl.github.io/NWQLib/algorithms/qsci_guide/#analyze-counts-measured-elsewhere), [bitstrings for a Pauli Hamiltonian](https://pnnl.github.io/NWQLib/algorithms/qsci_pauli/) |
| Check a result against a reference or tolerance | [Check accuracy and verify a result](https://pnnl.github.io/NWQLib/verification/) |
| Run locally or submit to a provider | [Run on a backend](https://pnnl.github.io/NWQLib/prepared_execution/), [Choose a backend](https://pnnl.github.io/NWQLib/backends/) |
| Save results or continue an interrupted run | [Save, load and reanalyze results](https://pnnl.github.io/NWQLib/saved_evidence/), [Continue an interrupted run](https://pnnl.github.io/NWQLib/run_archives/) |
| Retrieve jobs without submitting more circuits | [Retrieve jobs or continue the Plan](https://pnnl.github.io/NWQLib/run_archives/#retrieve-jobs-or-continue-the-plan) |
| Run your own circuit or compare your own method | [Run your own circuit](https://pnnl.github.io/NWQLib/own_circuit/), [Add a method](https://pnnl.github.io/NWQLib/algorithm_protocol/) |
| List methods or use the command line | [Use the command line](https://pnnl.github.io/NWQLib/cli/) |
| Look up a signature | [API reference](https://pnnl.github.io/NWQLib/api/) |
| Check known defects in Qiskit and other dependencies, and how NWQLib handles them | [Dependency issues](https://pnnl.github.io/NWQLib/dependency_issues/) |
| Trace code to its paper, equation and reason | [Code tour](https://pnnl.github.io/NWQLib/CODE_TOUR/#find-the-source-and-reason-for-a-line-of-code), [references](https://pnnl.github.io/NWQLib/references/) |
| Find the bound, resource formula or error budget behind a result, its proof or source, and its code | [Mathematics](https://pnnl.github.io/NWQLib/mathematics/) |
| Maintain NWQLib | [Set up, test and build](https://pnnl.github.io/NWQLib/development/setup/), [contribution policy](https://pnnl.github.io/NWQLib/FRAMEWORK/), [Contributing](https://github.com/pnnl/NWQLib/blob/main/CONTRIBUTING.md) |

Each method's tests are in `tests/`, in files named after the method, such as `tests/test_lchs_*.py` and `tests/test_qls_*.py`. The [examples guide](https://pnnl.github.io/NWQLib/examples/) lists the notebook of each method.

## Algorithms

| Scientific task | Methods |
| --- | --- |
| Normalized expectation of a finite real Pauli sum | [Expectation](https://pnnl.github.io/NWQLib/algorithms/expectation/) |
| Energy estimates from moments or a chosen subspace | [Chebyshev Lanczos](https://pnnl.github.io/NWQLib/algorithms/lanczos/) ([Kirby et al. (2023)](https://arxiv.org/abs/2208.00567v4)), [GCiM with a fixed basis and ADAPT](https://pnnl.github.io/NWQLib/algorithms/gcim/) ([Zheng et al. (2023)](https://arxiv.org/abs/2212.09205v1) for the fixed basis, [Zheng et al. (2024)](https://arxiv.org/abs/2312.07691v3) for ADAPT), [QFD in a basis of time-evolved states](https://pnnl.github.io/NWQLib/algorithms/qfd/) ([Parrish and McMahon (2019)](https://arxiv.org/abs/1909.08925v1)) |
| Lowest energy of an active space from measured occupations | [QSCI, quantum-selected configuration interaction](https://pnnl.github.io/NWQLib/algorithms/qsci/) ([Kanno et al. (2023)](https://arxiv.org/abs/2302.11320v1), with the selection of [Schriber and Evangelista (2016)](https://arxiv.org/abs/1603.08063v1)) |
| Phase or energy estimation | [QPE: QCELS, RWPE, SPE and RFE](https://pnnl.github.io/NWQLib/algorithms/qpe/) (QCELS: [Ding and Lin (2023)](https://arxiv.org/abs/2211.11973v2), RWPE: [Granade and Wiebe (2022)](https://arxiv.org/abs/2208.04526v1), SPE: [Wan et al. (2022)](https://arxiv.org/abs/2110.12071v2), RFE: [Kshirsagar et al. (2024)](https://arxiv.org/abs/2209.11322v3)) |
| Time-independent linear dynamics | [LCHS](https://pnnl.github.io/NWQLib/algorithms/lchs/) ([An et al. (2026)](https://arxiv.org/abs/2312.03916v2)) |
| Linear systems | [QLS: QSVT (quantum singular value transformation) inverse polynomial (`qsvt_inverse`, the default) and the Dalzell kernel shortcut (`shortcut_native_svp`, `shortcut_dilation`)](https://pnnl.github.io/NWQLib/algorithms/qls/) (QSVT: [Gilyén et al. (2019)](https://arxiv.org/abs/1806.01838v1), Dalzell kernel shortcut: [Dalzell (2024)](https://arxiv.org/abs/2406.12086v2)) |
| Box-constrained optimization | [QHD](https://pnnl.github.io/NWQLib/algorithms/qhd/) ([Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1)) |
| Optimization over a box with equality or inequality constraints | [QHD augmented Lagrangian](https://pnnl.github.io/NWQLib/algorithms/qhd_constrained/#constrained-problems) ([Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1)) |

Each method reports the quantity it obtained and any accuracy conditions that remain unresolved. A projected energy, a local statistical interval or a completed simulation does not by itself establish the full requested scientific claim.

Each method is checked on small cases against independent references, and [Limitations and open work](https://pnnl.github.io/NWQLib/ROADMAP/) lists what has been checked for each method and its current limitations. The resource-estimation notebook runs no circuit.

State preparation, block encoding, LCU (linear combination of unitaries), QSP/QSVT (quantum signal processing and quantum singular value transformation) and evolution subroutines have their own [API reference pages](https://pnnl.github.io/NWQLib/api/).

## Backend support

| Backend | Runs where | Tested against the live service |
| --- | --- | --- |
| [Aer](https://pnnl.github.io/NWQLib/aer/) | Locally | Not applicable |
| [NWQ-Sim](https://pnnl.github.io/NWQLib/nwqsim/) | Locally, with the NWQ-Sim build described in its guide. CPU execution, and continuing a run after Python exits, were tested on macOS and Linux with that build | Not applicable |
| [Slurm](https://pnnl.github.io/NWQLib/slurm/#perlmutter-quickstart) | NWQ-Sim on your cluster, with explicit site configuration | Yes. All 13 built-in Methods completed small CPU/SV problems on NERSC Perlmutter. The [site guide](https://pnnl.github.io/NWQLib/slurm/#what-has-been-checked) lists the runner builds and numerical checks. |
| [IBM Runtime](https://pnnl.github.io/NWQLib/ibm/) | IBM Quantum service | Yes. All 13 IBM-supported built-in Methods completed a small problem on an IBM QPU, covering both Sampler and Estimator. Try the [IBM hardware notebook](https://github.com/pnnl/NWQLib/blob/main/examples/ibm_hardware_run.ipynb) or see the [results for all 13 Methods](https://pnnl.github.io/NWQLib/ibm/#runs-on-ibm-hardware). |
| [IonQ](https://pnnl.github.io/NWQLib/ionq/) | IonQ Quantum Cloud | Yes(emulator). All 13 built-in Methods completed a small problem on IonQ's cloud simulator with the Forte 1 noise model. Try the [IonQ simulator notebook](examples/ionq_emulator_run.ipynb) or see the [results for all 13 Methods](https://pnnl.github.io/NWQLib/ionq/#what-has-been-checked). |
| [Quantinuum Nexus](https://pnnl.github.io/NWQLib/nexus/) | Quantinuum H2 | Yes(emulator). All 13 built-in Methods completed a small problem on the Nexus-hosted H2-1LE emulator. Try the [Quantinuum emulator notebook](examples/quantinuum_nexus_run.ipynb) or see the [results for all 13 Methods](https://pnnl.github.io/NWQLib/nexus/#what-has-been-checked). |

A backend runs a method only when it supports that method's circuits and readout. [Choose a backend](https://pnnl.github.io/NWQLib/backends/) gives the details.

## Citation

If you use NWQLib in your work, please cite it through its Zenodo record, which resolves to the latest version:

```bibtex
@software{nwqlib,
  author  = {Zheng, Muqing and Liu, Chenxu and Song, Zhixin and Wu, Zeguan and Li, Xiangyu and Li, Mingze and Bauman, Nicholas P. and Stein, Samuel A. and M{\"u}lmenst{\"a}dt, Johannes and Chen, Yousu and Wiebe, Nathan and Li, Ang and Kowalski, Karol},
  title   = {NWQLib},
  year    = {2026},
  version = {1.0.6.post1},
  doi     = {10.5281/zenodo.23074265},
  url     = {https://github.com/pnnl/NWQLib}
}
```

The [references page](https://pnnl.github.io/NWQLib/references/) lists the papers behind each algorithm and subroutine, with the equations NWQLib implements.

## Authors and Developers

For questions, bug reports or collaboration, contact Muqing Zheng (muqing.zheng@pnnl.gov).

Affiliations are those at the time of contribution.

 - Muqing Zheng, Pacific Northwest National Laboratory
 - Chenxu Liu, Pacific Northwest National Laboratory
 - Zhixin Song, Pacific Northwest National Laboratory and Georgia Institute of Technology
 - Zeguan Wu, Pacific Northwest National Laboratory and University of Pittsburgh
 - Xiangyu Li, Pacific Northwest National Laboratory
 - Mingze Li, Pacific Northwest National Laboratory
 - Nicholas P. Bauman, Pacific Northwest National Laboratory
 - Samuel A. Stein, Pacific Northwest National Laboratory
 - Johannes Mülmenstädt, Pacific Northwest National Laboratory
 - Yousu Chen, Pacific Northwest National Laboratory
 - Nathan Wiebe, Pacific Northwest National Laboratory and University of Toronto
 - Ang Li, Pacific Northwest National Laboratory and University of Washington
 - Karol Kowalski, Pacific Northwest National Laboratory

## Acknowledgements

This work was supported by Pacific Northwest National Laboratory's Quantum Algorithms and Architecture for Domain Science (QuAADS) Laboratory Directed Research and Development (LDRD) Initiative. This material is based upon work supported by the U.S. Department of Energy, Office of Science, National Quantum Information Science Research Centers, Quantum Science Center (QSC). The Pacific Northwest National Laboratory is operated by Battelle for the U.S. Department of Energy under Contract DE-AC05-76RL01830.

NWQLib is released under the BSD 2-Clause License, given in [`LICENSE`](https://github.com/pnnl/NWQLib/blob/main/LICENSE). Information release number PNNL-SA-227989.

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- An, D., Childs, A. M., & Lin, L. (2026). Quantum algorithm for linear non-unitary dynamics with near-optimal dependence on all parameters. Communications in Mathematical Physics, 407(1), 19. [arXiv:2312.03916v2](https://arxiv.org/abs/2312.03916v2)
- Dalzell, A. M. (2024). A shortcut to an optimal quantum linear system solver. [arXiv:2406.12086v2](https://arxiv.org/abs/2406.12086v2)
- Ding, Z., & Lin, L. (2023). Even Shorter Quantum Circuit for Phase Estimation on Early Fault-Tolerant Quantum Computers with Applications to Ground-State Energy Estimation. PRX Quantum, 4(2), 020331. [arXiv:2211.11973v2](https://arxiv.org/abs/2211.11973v2) [doi:10.1103/PRXQuantum.4.020331](https://doi.org/10.1103/PRXQuantum.4.020331)
- Gilyén, A., Su, Y., Low, G. H., & Wiebe, N. (2019). Quantum singular value transformation and beyond: exponential improvements for quantum matrix arithmetics. STOC 2019. [arXiv:1806.01838v1](https://arxiv.org/abs/1806.01838v1)
- Granade, C., & Wiebe, N. (2022). Using random walks for iterative phase estimation. [arXiv:2208.04526v1](https://arxiv.org/abs/2208.04526v1)
- Kanno, K., Kohda, M., Imai, R., Koh, S., Mitarai, K., Mizukami, W., & Nakagawa, Y. O. (2023). Quantum-Selected Configuration Interaction: classical diagonalization of Hamiltonians in subspaces selected by quantum computers. [arXiv:2302.11320v1](https://arxiv.org/abs/2302.11320v1)
- Kirby, W., Motta, M., & Mezzacapo, A. (2023). Exact and efficient Lanczos method on a quantum computer. Quantum, 7, 1018. [arXiv:2208.00567v4](https://arxiv.org/abs/2208.00567v4) [doi:10.22331/q-2023-05-23-1018](https://doi.org/10.22331/q-2023-05-23-1018)
- Kshirsagar, R., Katabarwa, A., & Johnson, P. D. (2024). On proving the robustness of algorithms for early fault-tolerant quantum computers. Quantum, 8, 1531. [arXiv:2209.11322v3](https://arxiv.org/abs/2209.11322v3) [doi:10.22331/q-2024-11-20-1531](https://doi.org/10.22331/q-2024-11-20-1531)
- Leng, J., Hickman, E., Li, J., & Wu, X. (2023). Quantum Hamiltonian Descent. [arXiv:2303.01471v1](https://arxiv.org/abs/2303.01471v1)
- Parrish, R. M., & McMahon, P. L. (2019). Quantum Filter Diagonalization: Quantum Eigendecomposition without Full Quantum Phase Estimation. [arXiv:1909.08925v1](https://arxiv.org/abs/1909.08925v1)
- Schriber, J. B., & Evangelista, F. A. (2016). An adaptive configuration interaction approach for strongly correlated electrons with tunable accuracy. [arXiv:1603.08063v1](https://arxiv.org/abs/1603.08063v1)
- Wan, K., Berta, M., & Campbell, E. T. (2022). Randomized quantum algorithm for statistical phase estimation. Physical Review Letters, 129, 030503. [arXiv:2110.12071v2](https://arxiv.org/abs/2110.12071v2)
- Wu, Z., Li, M., Zheng, M., Wang, M., Liu, J., Stein, S., Li, A., Chen, Y., & Liu, C. (2026). Benchmarking and Resource Analysis for Augmented-Lagrangian Quantum Hamiltonian Descent. [arXiv:2605.12066v1](https://arxiv.org/abs/2605.12066v1)
- Zheng, M., Peng, B., Li, A., Yang, X., & Kowalski, K. (2024). Unleashed from constrained optimization: quantum computing for quantum chemistry employing generator coordinate inspired method. npj Quantum Information, 10, 127. [arXiv:2312.07691v3](https://arxiv.org/abs/2312.07691v3) [doi:10.1038/s41534-024-00916-8](https://doi.org/10.1038/s41534-024-00916-8)
- Zheng, M., Peng, B., Wiebe, N., Li, A., Yang, X., & Kowalski, K. (2023). Quantum algorithms for generator coordinate methods. Physical Review Research, 5(2), 023200. [arXiv:2212.09205v1](https://arxiv.org/abs/2212.09205v1) [doi:10.1103/PhysRevResearch.5.023200](https://doi.org/10.1103/PhysRevResearch.5.023200)
