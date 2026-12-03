"""Exact preparation of a state vector by direct circuit construction.

Exact basis, full-uniform, and supported prefix-uniform states use exact
fast paths. A prefix-uniform state has equal amplitudes on a prefix
``0, ..., m - 1`` of the indices. General vectors use conditional magnitude
rotations and a phase diagonal without synthesis cutoffs.

The general path follows Möttönen et al. (2005), Sec. III. It applies a
binary tree of uniformly controlled RY rotations with the angles of their
Eq. (8) and then the phases. Here all phases form one diagonal after the
magnitude tree.

For a state on n qubits, the tree and the diagonal cost ``2**n - 2`` CX
each, ``2 * (2**n - 2)`` in total for a complex state. A nonnegative
vector, such as the coefficient state of a linear combination of unitaries
(LCU), omits the diagonal entirely.

Möttönen et al. (2005) interleave phase-equalizing RZ multiplexors
(Eqs. (4) and (5)) with the RY levels. They cancel one CX from each
multiplexor, two at each of the ``n - 1`` levels with at least one control.
This reaches ``2**(n+1) - 2n - 2`` CX when one end is a basis state, half of
the general ``2**(n+2) - 4n - 4`` stated on p. 4.

References:
    Equation, theorem, section and page numbers in this module refer to the version that
    each entry names first, unless the text names another version.

    Möttönen, M., Vartiainen, J. J., Bergholm, V., & Salomaa, M. M. (2005).
    Transformation of quantum states using uniformly controlled rotations. Quantum
    Information and Computation, 5, 467. arXiv:quant-ph/0407010v1
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Gate
from qiskit.circuit.library.data_preparation import UniformSuperpositionGate

from nwqlib._limits import ResourceLimitError, check_memory
from nwqlib._numerics import normalize_state_vector
from nwqlib.subroutines._multiplexors import (
    append_control_diagonal_phases,
    append_uniformly_controlled_ry,
)


@dataclass(frozen=True, kw_only=True)
class DirectStatePreparation:
    """A circuit that prepares a normalized state vector exactly, with the input norm.

    [`build_qiskit_state_preparation`][nwqlib.subroutines.state_preparation.direct.build_qiskit_state_preparation]
    returns it. Its `circuit` field holds the result. The fields below are
    read-only.

    Attributes:
        circuit: Circuit that prepares `normalized_state` from `|0...0>`.
        normalized_state: Normalized target-state amplitudes.
        input_norm: 2-norm of the original input vector.
        preparation_l2_error: Phase-sensitive construction error in the
            ideal-gate model. Zero means no algorithmic approximation.
            Circuit construction does not measure floating-point synthesis
            and execution roundoff.
        num_qubits: Number of qubits in the prepared register.
        method: Name of the construction, `"qiskit_state_preparation"`.
    """

    circuit: QuantumCircuit
    normalized_state: np.ndarray
    input_norm: float
    num_qubits: int
    preparation_l2_error: float = 0.0
    method: str = "qiskit_state_preparation"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-like preparation summary."""

        return {
            "method": self.method,
            "input_norm": self.input_norm,
            "num_qubits": self.num_qubits,
            "dimension": int(self.normalized_state.shape[0]),
            "fidelity_to_target": None,
            "preparation_error_model": "ideal_gate_construction",
            "bond_dimensions": None,
            "num_layers": None,
            "preparation_l2_error": self.preparation_l2_error,
            "circuit_depth": self.circuit.depth(),
            "gate_counts": {
                name: int(count) for name, count in self.circuit.count_ops().items()
            },
        }


def build_qiskit_state_preparation(vector: Any) -> DirectStatePreparation:
    """Build a circuit that prepares a state vector exactly from `|0...0>`.

    Basis states, uniform states and uniform prefixes use exact fast paths.
    General vectors use a binary magnitude tree and a phase diagonal.

    Pairwise hypot reductions avoid squared-magnitude underflow. For n
    qubits, the construction uses `O(n * 2**n)` classical arithmetic and
    `O(2**n)` numerical storage in memory, without a target unitary or
    state simulation.

    Args:
        vector (array_like): Complex state amplitudes of power-of-two
            length. The input may be unnormalized. The returned record keeps
            its norm, so algorithms can rescale scientific outputs after
            quantum-state normalization.

    Returns:
        preparation (DirectStatePreparation): The circuit in
            `preparation.circuit` and the input norm in
            `preparation.input_norm`.

    Examples:
        `[3, 0, 0, 4j]` has norm 5, and the circuit prepares
        `[0.6, 0, 0, 0.8j]`:

        >>> import numpy as np
        >>> from qiskit.quantum_info import Statevector
        >>> from nwqlib.subroutines.state_preparation import (
        ...     build_qiskit_state_preparation)
        >>> preparation = build_qiskit_state_preparation([3, 0, 0, 4j])
        >>> print(preparation.input_norm, preparation.num_qubits)
        5.0 2
        >>> state = Statevector(preparation.circuit).data
        >>> print(np.allclose(state, [0.6, 0, 0, 0.8j]))
        True
    """

    normalized_state, input_norm = normalize_state_vector(vector)
    return _build_normalized_state_preparation(
        normalized_state,
        input_norm=input_norm,
        register_name="system",
    )


def _build_normalized_state_preparation(
    normalized_state: np.ndarray,
    *,
    input_norm: float,
    register_name: str,
) -> DirectStatePreparation:
    """Build the exact preparation circuit of an already normalized state.

    Fast paths apply only to exact structure. A single basis state uses X
    gates, equal amplitudes on every index use H gates, and equal amplitudes
    on a prefix ``0, ..., m - 1`` use Qiskit's ``UniformSuperpositionGate``.
    Each carries the common amplitude phase as the circuit global phase, so a
    controlled preparation keeps it as a relative phase. The general path
    computes block norms with pairwise ``hypot``. At qubit ``t`` the RY angle
    for a block is ``2 * atan2(n1, n0)``, where ``n0`` and ``n1`` are the
    norms of its entries with bit ``t`` equal to zero and one. This equals
    Mottonen et al., quant-ph/0407010v1, Eq. (8), and gives angle zero for an
    all-zero block. Qubit
    ``t`` is controlled by qubits ``t + 1, ..., n - 1`` with qubit ``t + 1``
    least significant, which matches Qiskit's little-endian index.
    """

    num_qubits = int(np.log2(normalized_state.shape[0]))
    register = QuantumRegister(num_qubits, register_name)
    circuit = QuantumCircuit(register, name="state_preparation")
    nonzero = np.flatnonzero(normalized_state != 0.0)
    common_amplitude = normalized_state[nonzero[0]]
    common_phase = float(np.angle(common_amplitude))
    if nonzero.size == 1:
        basis_index = int(nonzero[0])
        for qubit in range(num_qubits):
            if basis_index & (1 << qubit):
                circuit.x(register[qubit])
        circuit.global_phase = common_phase
    elif nonzero.size == normalized_state.size and np.all(
        normalized_state == common_amplitude
    ):
        circuit.h(register)
        circuit.global_phase = common_phase
    elif (
        1 < nonzero.size < normalized_state.size
        and np.array_equal(nonzero, np.arange(nonzero.size))
        and np.all(normalized_state[nonzero] == common_amplitude)
    ):
        circuit.append(
            UniformSuperpositionGate(int(nonzero.size), num_qubits=num_qubits),
            list(register),
        )
        circuit.global_phase = common_phase
    else:
        norms = [np.abs(normalized_state)]
        for _ in range(num_qubits):
            pairs = norms[-1].reshape(-1, 2)
            norms.append(np.hypot(pairs[:, 0], pairs[:, 1]))
        for target in reversed(range(num_qubits)):
            pairs = norms[target].reshape(-1, 2)
            angles = 2.0 * np.arctan2(pairs[:, 1], pairs[:, 0])
            if np.any(angles != 0.0):
                append_uniformly_controlled_ry(
                    circuit, register[target], list(register)[target + 1 :], angles
                )
        phases = np.angle(normalized_state)
        if np.any(phases != 0.0):
            append_control_diagonal_phases(circuit, list(register), phases)
    return DirectStatePreparation(
        circuit=circuit,
        normalized_state=normalized_state,
        input_norm=input_norm,
        num_qubits=num_qubits,
    )


def direct_tree_bytes(qubits) -> int:
    """Return a coarse memory estimate of the direct magnitude/phase tree on ``qubits`` qubits.

    The tree holds one RY multiplexor per qubit and a phase diagonal of one
    RZ multiplexor per qubit. A multiplexor with ``k`` controls holds at
    most ``2 * 2**k`` gates. With q = ``qubits`` and one wrapper instruction
    per multiplexor and diagonal, the tree has fewer than
    ``4 * 2**q + 2 * q`` instructions. Each instruction is counted at the
    256 bytes of the memory check of circuit building
    ([Selected block lowering limits](../../ENGINEERING_CONSTANTS.md#selected-block-lowering-limits)).
    """
    return 256 * ((4 << qubits) + 2 * qubits)


class DirectPreparationGate(Gate):
    """A gate that builds the direct magnitude and phase tree of one normalized state when its definition is first read.

    ``state`` is the normalized direction, global phase included. The
    definition is the exact preparation circuit of ``state``
    (``_build_normalized_state_preparation``), so a backend that decomposes
    the gate, and its controlled and inverse forms, see the same tree.

    A noiseless Aer statevector execution whose first instruction holds this
    gate sets ``state`` directly instead and builds no tree
    (``backends.qiskit_aer._initial_state``).

    Only this gate builds the tree, so its memory check covers every path to
    the tree: a Run, a backend called directly, resource inspection and a
    circuit of ``prepare_qiskit`` that the caller transpiles.
    """

    def __init__(self, state):
        self.state = state
        super().__init__("direct_state_preparation", int(state.shape[0]).bit_length() - 1, [])

    def _define(self):
        try:
            check_memory(direct_tree_bytes(self.num_qubits), None,
                         f"the direct state preparation tree on {self.num_qubits} qubits")
        except ResourceLimitError as error:
            raise ResourceLimitError(
                f"{error}. Use a compact state preparation, such as a product state or a supplied "
                "circuit, or on the noiseless Aer statevector target make it the first instruction of "
                "the circuit, which Aer sets as the initial state without building the tree") from None
        self.definition = _build_normalized_state_preparation(
            self.state, input_norm=1.0, register_name="system").circuit


def direct_preparation_circuit(normalized_state, *, register_name):
    """Return a circuit of one ``DirectPreparationGate`` on all its qubits, which is how circuit construction represents a direct preparation."""
    gate = DirectPreparationGate(normalized_state)
    circuit = QuantumCircuit(QuantumRegister(gate.num_qubits, register_name), name="state_preparation")
    circuit.append(gate, circuit.qubits, copy=False)
    return circuit


__all__ = [
    "DirectStatePreparation",
    "build_qiskit_state_preparation",
]
