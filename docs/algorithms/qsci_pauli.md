# QSCI for a Pauli Hamiltonian {#pauli-hamiltonian}

Use `pauli_qsci` for a [quantum-selected configuration interaction (QSCI)](qsci.md) calculation in the computational basis of a qubit Hamiltonian. For occupation measurements of a fermionic Hamiltonian with specified electron numbers, use [occupation counts](qsci_guide.md#analyze-counts-measured-elsewhere).

Supply an `Eigenproblem` on the full computational basis, leaving `sector` and `subspace` unset. For a spin Hamiltonian supplied as a sum of Pauli words, a computational-basis bit labels a spin and its value can change under the Hamiltonian. Pass computational-basis counts to `pauli_qsci` to include observed configurations of every Hamming weight. The rightmost character of a Pauli word or a bitstring in a counts mapping corresponds to qubit 0. For `OccupationCounts`, the rightmost bit is classical bit 0, and `stratum.modes[k]` identifies the qubit measured into classical bit `k`.

```python
from nwqlib import Eigenproblem
from nwqlib.algorithms.qsci import pauli_qsci
from nwqlib.operators import ingest_pauli

h = ingest_pauli([("ZI", 0.3), ("XX", 0.5)], num_qubits=2)
spin_problem = Eigenproblem(A=h)
spin_result = pauli_qsci(spin_problem, reference=0, counts={"00": 60, "11": 40})
print(round(spin_result.energy, 6))  # -0.583095
```

The reference and the measured bitstrings span the two states $|00\rangle$ and $|11\rangle$. The diagonal energies are $0.3$ and $-0.3$, and $XX$ couples the states with amplitude $0.5$. The lower eigenvalue is $-\sqrt{0.3^2+0.5^2}$.

With `counts`, [`pauli_qsci`](../api/algorithms/qsci.md#nwqlib.algorithms.qsci.pauli.pauli_qsci) forms the sampled subspace from all bitstrings with positive counts, the reference and any `initial` configurations. Each distinct bitstring contributes one basis state. If the dimension fits the last cap (512 by default), a single diagonalization includes them all. For example, $ZZ$ gives energies $+1$ and $-1$ on $|00\rangle$ and $|01\rangle$. Even though $ZZ$ does not couple the two states, observing both gives energy $-1$ with reference `"00"`.

If the dimension exceeds the last cap, nested adaptive configuration interaction (ACI) starts from the reference and `initial` configurations and ranks measured configurations with nonzero residual by their [two-state energy gain](qsci_selection.md#selection). This can leave out disconnected states, so adding a bitstring that takes the sample over the cap can raise the reported energy. Pass `caps=None` to request the entire union. The projection still has to fit the workspace limit `max_bytes`, which defaults to the physical memory of the computer. With finite caps and no `counts`, ACI can add any connected configuration.

Print `spin_result` to see the energy in the Hamiltonian's unit, the solver and the dimension. With counts, `observed_used=1/512` means that the basis contains one of 512 distinct observed bitstrings. An unobserved reference or initial configuration contributes to the dimension only. Read the sorted basis indices from `spin_result.states` and their coefficients from `spin_result.vector`.

A single solve gives `stop_reason="sampled_subspace"` and one row in `spin_result.curve`. For more than two configurations, a diagonal Hamiltonian needs only a scan for the smallest diagonal entry. A coupled sparse projection uses an iterative solve. Subtracting the largest diagonal entry makes the lowest eigenvalue negative because the lower eigenvalue of any coupled pair lies below its larger diagonal entry. The solver then divides by a power of two that puts the largest absolute real or imaginary component in $[1,2)$. Both operations preserve the eigenvectors. Rescaling keeps the convergence test useful even for small values in joules. The Rayleigh quotient and residual use the original projected Hamiltonian in the input unit.

Nested ACI gives one row per cap and uses dense matrices whose storage grows quadratically with the selected dimension. Pauli words that flip the same bits contribute to the same matrix element. For three or more contributions the solver uses `math.fsum` on each component to reduce cancellation error before testing for a zero coupling.

If the initial projection is diagonal and several starting configurations share the minimum energy, any normalized combination of them is a lowest Ritz vector. A particular combination can have zero coupling to a bitstring $x$ even when each configuration couples to it. For the first selection, `pauli_qsci` therefore uses the largest coupling magnitude over those combinations. For the set $D$ of tied configurations, this is $\sqrt{\sum_{j\in D}|H_{xj}|^2}$ by the Cauchy–Schwarz inequality. If the basis stays unchanged, the result gives the normalized equal superposition on $D$. After the first expansion, selection uses the current Ritz vector.
