"""Independent NumPy/SciPy oracles for sorted-Pauli product formulas."""

from __future__ import annotations

from itertools import product

import numpy as np
import scipy.linalg


_SINGLE_QUBIT_PAULIS = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex),
    "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex),
    "Z": np.diag([1.0, -1.0]).astype(complex),
}



def pauli_matrix(label: str) -> np.ndarray:
    matrix = np.array([[1.0]], dtype=complex)
    for character in label:
        matrix = np.kron(matrix, _SINGLE_QUBIT_PAULIS[character])
    return matrix


def sorted_pauli_suzuki_2_reference(
    l_part: np.ndarray,
    h_part: np.ndarray,
    *,
    k_value: float,
    final_time: float,
    reps: int,
) -> np.ndarray:
    """Build ``exp(-i T c_I) S_2(T / reps)**reps`` independently."""

    combined = np.asarray(h_part, dtype=complex) + k_value * np.asarray(
        l_part,
        dtype=complex,
    )
    dimension = combined.shape[0]
    num_qubits = int(np.log2(dimension))
    identity_label = "I" * num_qubits
    identity_coefficient = 0.0j
    traceless_terms: list[tuple[np.ndarray, complex]] = []
    for characters in product("IXYZ", repeat=num_qubits):
        label = "".join(characters)
        matrix = pauli_matrix(label)
        coefficient = complex(np.trace(matrix.conj().T @ combined) / dimension)
        if label == identity_label:
            identity_coefficient = coefficient
        elif coefficient != 0.0:
            traceless_terms.append((matrix, coefficient))

    step_time = final_time / reps
    half_steps = [
        scipy.linalg.expm(-0.5j * step_time * coefficient * matrix)
        for matrix, coefficient in traceless_terms
    ]
    step = np.eye(dimension, dtype=complex)
    for half_step in half_steps:
        step = half_step @ step
    for half_step in reversed(half_steps):
        step = half_step @ step
    return np.exp(-1.0j * final_time * identity_coefficient) * np.linalg.matrix_power(
        step,
        reps,
    )


def sorted_pauli_lie_1_reference(
    l_part: np.ndarray,
    h_part: np.ndarray,
    *,
    k_value: float,
    final_time: float,
    reps: int,
) -> np.ndarray:
    """Build ``exp(-i T c_I) S_1(T / reps)**reps`` independently."""

    combined = np.asarray(h_part, dtype=complex) + k_value * np.asarray(
        l_part,
        dtype=complex,
    )
    dimension = combined.shape[0]
    num_qubits = int(np.log2(dimension))
    identity_label = "I" * num_qubits
    identity_coefficient = 0.0j
    factors: list[np.ndarray] = []
    for characters in product("IXYZ", repeat=num_qubits):
        label = "".join(characters)
        matrix = pauli_matrix(label)
        coefficient = complex(np.trace(matrix.conj().T @ combined) / dimension)
        if label == identity_label:
            identity_coefficient = coefficient
        elif coefficient != 0.0:
            factors.append(
                scipy.linalg.expm(-1.0j * final_time * coefficient * matrix / reps)
            )
    step = np.eye(dimension, dtype=complex)
    for factor in factors:
        step = factor @ step
    return np.exp(-1.0j * final_time * identity_coefficient) * np.linalg.matrix_power(
        step,
        reps,
    )


def suzuki_stage_weights(terms: int, order: int) -> list[tuple[int, float]]:
    """Return ``(term index, weight)`` of one order-p step from Suzuki's recursion, in 50-digit arithmetic.

    Childs et al., arXiv:1912.08854v3, Eqs. (13)-(14): Lie applies each term
    once; Strang applies terms 0..m-2 for half a step, term m-1 for a full
    step and the halves again in reverse; order p > 2 concatenates the
    order-(p-2) step at scales u, u, 1-4u, u, u with u = 1/(4 - 4**(1/(p-1))).
    The weights are formed here with mpmath, independently of the library's
    schedule and of Qiskit, and rounded to binary64 once at the end.
    """
    import mpmath

    mpmath.mp.dps = 50

    def stages(level, scale):
        if level == 1:
            return [(index, scale) for index in range(terms)]
        if level == 2:
            halves = [(index, scale / 2) for index in range(terms - 1)]
            return halves + [(terms - 1, scale)] + halves[::-1]
        u = 1 / (4 - mpmath.power(4, mpmath.mpf(1) / (level - 1)))
        outer = stages(level - 2, scale * u)
        return outer + outer + stages(level - 2, scale * (1 - 4 * u)) + outer + outer

    return [(index, float(weight)) for index, weight in stages(order, mpmath.mpf(1))]


def ordered_suzuki_reference(terms, *, identity: float = 0.0, final_time: float, reps: int, order: int) -> np.ndarray:
    """Build ``exp(-i T identity) S_p(T/reps)**reps`` for ordered ``(label, coefficient)`` terms.

    The first term acts first. Each factor is ``scipy.linalg.expm`` of the
    dense Pauli matrix, and the stage weights come from
    ``suzuki_stage_weights``.
    """
    width = len(terms[0][0])
    step = np.eye(1 << width, dtype=complex)
    h = final_time / reps
    for index, weight in suzuki_stage_weights(len(terms), order):
        label, coefficient = terms[index]
        step = scipy.linalg.expm(-1.0j * weight * h * coefficient * pauli_matrix(label)) @ step
    return np.exp(-1.0j * final_time * identity) * np.linalg.matrix_power(step, reps)


def sorted_pauli_reference(l_part, h_part, *, k_value, final_time, reps, order):
    """Build ``exp(-i T c_I) S_p(T / reps)**reps`` over the lexically sorted Pauli terms of ``k*L + H``."""
    combined = np.asarray(h_part, dtype=complex) + k_value * np.asarray(l_part, dtype=complex)
    num_qubits = int(np.log2(combined.shape[0]))
    identity, terms = 0.0, []
    for characters in product("IXYZ", repeat=num_qubits):
        label = "".join(characters)
        coefficient = complex(np.trace(pauli_matrix(label) @ combined) / combined.shape[0])
        if label == "I" * num_qubits:
            identity = coefficient
        elif coefficient != 0.0:
            terms.append((label, coefficient))
    if not terms:
        return np.exp(-1.0j * final_time * identity) * np.eye(combined.shape[0])
    return ordered_suzuki_reference(terms, identity=identity, final_time=final_time, reps=reps, order=order)


def fixed_trotter_product_circuit(operator, *, num_qubits, final_time, reps, order=2):
    """Build a fixed-step sorted-Pauli Lie-1 or Suzuki-2 product circuit."""
    from nwqlib.subroutines.hamiltonian_evolution.sparse_pauli_product import build_sparse_pauli_product_circuit

    return build_sparse_pauli_product_circuit(
        operator.to_list(),
        num_qubits=num_qubits,
        time_step=final_time,
        evolution_synthesis="lie_trotter" if order == 1 else "suzuki_trotter",
        reps=reps,
        order=order,
    )


def fixed_trotter_term_unitary_with_record(*, final_time, k_value, method, trotter_paulis):
    """One fixed-step sorted-Pauli node matrix and its PF accounting record, built from its circuit."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator, SparsePauliOp
    from nwqlib.algorithms.lchs.time_independent_terms import _LCHSTrotterNodeRecord, _combined_trotter_terms

    combined = _combined_trotter_terms(trotter_paulis, k_value=k_value)
    trotter = method.ham_evo
    if combined.traceless_terms:
        step_circuit = fixed_trotter_product_circuit(
            SparsePauliOp.from_list(combined.traceless_terms),
            num_qubits=trotter_paulis.num_qubits,
            final_time=final_time / trotter.steps,
            reps=1,
            order=trotter.order,
        )
        step_count = int(trotter.steps)
    else:
        step_circuit = QuantumCircuit(trotter_paulis.num_qubits)
        step_count = 0
    step_product = np.asarray(Operator(step_circuit.decompose()).data)
    product = np.linalg.matrix_power(step_product, trotter.steps)
    phase = np.exp(-1.0j * final_time * combined.identity_coefficient)
    return phase * product, _LCHSTrotterNodeRecord(
        pf_bound_value=None,
        pruned_l1_mass=combined.pruned_l1_mass,
        combined_bound_value=None,
        step_count=step_count,
        selection=None,
    )
