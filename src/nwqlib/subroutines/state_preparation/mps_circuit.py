"""Circuit-level matrix product state (MPS) preparation via layered disentangling.

The layered disentangling scheme implemented here follows Ran (2020),
Sec. III, steps 1-4. It truncates the state to bond dimension 2, extracts a
layer of local unitaries and repeats on the residual state. Eqs. (6)-(9) of
Ran (2020) complete each truncated tensor to a local unitary.

This module constructs a Qiskit circuit without calling Qiskit's dense
``StatePreparation`` synthesis. The NumPy tensor-train singular value
decomposition (TT-SVD) and its compression analysis are
[`decompose_state_to_mps`][nwqlib.subroutines.state_preparation.mps.decompose_state_to_mps]
and
[`analyze_mps_state_compression`][nwqlib.subroutines.state_preparation.mps.analyze_mps_state_compression].

References:
    Equation, theorem, section and page numbers in this module refer to the version that
    each entry names first, unless the text names another version.

    Ran, S.-J. (2020). Encoding of matrix product states into quantum circuits of one-
    and two-qubit gates. Physical Review A, 101, 032310. arXiv:1908.07958v2
"""

from __future__ import annotations

from nwqlib._limits import ResourceLimitError, exceeds, optional_limit

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.quantum_info import Statevector
from qiskit.synthesis import OneQubitEulerDecomposer

from nwqlib._numerics import stable_vector_norm
from nwqlib.subroutines._dense_synthesis import dense_unitary_circuit
from nwqlib.subroutines._registry_utils import package_versions
from nwqlib.subroutines.state_preparation import mps as mps_module
from nwqlib.subroutines.state_preparation.mps import (
    MPSDecomposition,
)

def _require_scikit_tt() -> tuple[Any, Any]:
    """Import optional ``scikit_tt`` objects or raise a user-facing error."""

    try:
        import scikit_tt.tensor_train as tt
        from scikit_tt import TT
    except ImportError as exc:
        raise ImportError(
            "lcu_prep='mps_circuit' requires the optional tensor "
            "dependency scikit_tt, which is not on PyPI. Install it with "
            "`python -m pip install 'scikit_tt @ git+https://github.com/PGelss/scikit_tt.git'`."
        ) from exc
    return tt, TT


def _complete_unitary_from_fixed_columns(
    matrix: np.ndarray,
    fixed_cols: tuple[int, ...],
    *,
    atol: float = 1.0e-9,
) -> np.ndarray:
    """Complete a partially filled unitary using an SVD null-space basis.

    The fixed columns hold normalized MPS tensor entries, and the remaining
    columns become an orthonormal basis of their orthogonal complement, as
    in Ran (arXiv:1908.07958v2), Eqs. (7)-(9). ``atol`` is the canonical-form
    tolerance for the norms and overlaps of the fixed columns. Its default
    ``1e-9`` is an untuned tolerance for accepting a fixed column,
    registered in docs/ENGINEERING_CONSTANTS.md.
    """

    completed = np.asarray(matrix, dtype=complex).copy()
    fixed_vectors = []
    for column in fixed_cols:
        vector = completed[:, column].copy()
        norm = np.linalg.norm(vector)
        if abs(norm - 1.0) > atol:
            raise ValueError("MPS is not in canonical form; fixed column is not normalized")
        fixed_vectors.append(vector)

    for index, first in enumerate(fixed_vectors):
        for second in fixed_vectors[index + 1 :]:
            if abs(np.vdot(first, second)) > atol:
                raise ValueError("MPS is not in canonical form; fixed columns are not orthogonal")

    fixed_matrix = np.column_stack(fixed_vectors)
    _, singular_values, vh_matrix = np.linalg.svd(fixed_matrix.conj().T)
    rank = int(np.sum(singular_values > atol))
    complement = vh_matrix[rank:].conj().T
    remaining_cols = [column for column in range(completed.shape[1]) if column not in fixed_cols]
    if complement.shape[1] < len(remaining_cols):
        raise ValueError("Unable to complete MPS local tensor to a unitary")

    for basis_index, column in enumerate(remaining_cols):
        completed[:, column] = complement[:, basis_index]
    return completed


def _product_state_circuit_from_cores(cores: tuple[np.ndarray, ...]) -> QuantumCircuit:
    """Build single-qubit gates for a rank-1 product-state MPS.

    Each core has shape ``(1, 2, 1, 1)``, giving a two-component amplitude
    vector. The unitary whose first column matches the amplitude is decomposed
    into a Qiskit ``u`` gate. Core ``i`` maps to qubit ``n - 1 - i`` to preserve
    the MSB-first flattened basis order.
    """

    num_qubits = len(cores)
    circuit = QuantumCircuit(num_qubits, name="mps_circuit_state_preparation")
    decomposer = OneQubitEulerDecomposer("U")
    for site, core in enumerate(cores):
        vector = core.flatten()
        norm = np.linalg.norm(vector)
        if norm <= 0.0:
            raise ValueError("MPS product-state core has zero norm")
        vector = vector / norm
        unitary = np.zeros((2, 2), dtype=complex)
        unitary[:, 0] = vector
        unitary[:, 1] = [-np.conj(vector[1]), np.conj(vector[0])]
        circuit.compose(
            decomposer(unitary, simplify=False), qubits=[num_qubits - 1 - site], inplace=True
        )
    return circuit


def _scikit_tt_mps_from_cores(
    cores: tuple[np.ndarray, ...],
    *,
    tt_class: Any,
) -> Any:
    """Build and right-canonicalize a ``scikit_tt.TT`` from existing cores."""

    mps = tt_class([np.asarray(core, dtype=complex).copy() for core in cores])
    mps.ortho()
    return mps


def mps_to_circuit(mps: Any, *, num_layers: int = 1) -> QuantumCircuit:
    """Convert a right-canonical matrix product state (MPS) to a Qiskit circuit by disentangling.

    At each layer, the MPS is truncated to bond dimension 2. Local one- and
    two-qubit unitaries are extracted, and their inverses are applied back to
    the MPS so the next layer works on a less-entangled residual state.

    This is Ran (2020), Sec. III, steps 1-4. Site ``i`` of the n MSB-first
    cores acts on qubit ``n - 1 - i``. The gate of a site depends on its
    bonds:

    - A site with bonds ``(1, 2)`` becomes a two-qubit unitary whose first
      column is the core (Eq. (9)).
    - A site with bonds ``(2, 2)`` fixes the two columns given by its
      left-bond slices (Eq. (7)).
    - A site with bonds ``(2, 1)`` is the one-qubit gate formed from its
      core (Eq. (6)).
    - A product site is one one-qubit gate.

    Each new layer is composed at the front, so the finished circuit applies
    the last extracted layer first and the first extracted layer last.

    Each two-qubit unitary is synthesized exactly to rounding with at most
    three CX, so the synthesis adds only rounding to the error of the
    layered construction.

    Qiskit's ``TwoQubitBasisDecomposer`` replaces a unitary by a class with
    fewer CX whenever the average gate fidelity between them is at least
    ``1 - 1e-9``. For states within about 1e-5 of a product state, it saved
    one or two CX per unitary and erred by about the distance from the
    product state. This was observed for distances 1e-9 to 1e-5 with Qiskit
    2.6.0 in NWQLib's test
    ``test_mps_two_qubit_gates_are_exact_near_a_product_state``. The exact
    synthesis keeps those CX.

    Args:
        mps (scikit_tt.TT): Right-canonical tensor train with cores of shape
            `(a, 2, 1, b)`.
        num_layers (int): Default `1`. Number of disentangling layers.

    Returns:
        circuit (QuantumCircuit): Circuit that approximates the MPS state
            from ``|0...0>``. A finite layer count can leave a residual even
            when the discarded weight of the original tensor-train singular
            value decomposition (TT-SVD) is zero. This function measures no
            circuit error.
    """

    if num_layers < 1:
        raise ValueError("num_layers must be a positive integer")
    tt, TT = _require_scikit_tt()

    num_sites = len(mps.cores)
    circuit = QuantumCircuit(num_sites, name="mps_circuit_state_preparation")
    one_qubit_decomposer = OneQubitEulerDecomposer("U")
    working_mps = mps.copy()

    for layer_index in range(num_layers):
        if max(working_mps.ranks) == 1:
            product_mps = (1.0 / working_mps.norm()) * working_mps
            product_circuit = _product_state_circuit_from_cores(tuple(product_mps.cores))
            circuit.compose(product_circuit, front=True, inplace=True)
            break

        layer_circuit = QuantumCircuit(num_sites)
        truncated_mps = working_mps.copy()
        truncated_mps.ortho(max_rank=2)
        cores = ((1.0 / truncated_mps.norm()) * truncated_mps).cores
        extracted_unitaries = []

        for site, core in enumerate(cores):
            left_bond, _, _, right_bond = core.shape

            if left_bond <= 1 and right_bond <= 1:
                vector = core.flatten()
                unitary = np.zeros((2, 2), dtype=complex)
                unitary[:, 0] = vector
                unitary[:, 1] = [-np.conj(vector[1]), np.conj(vector[0])]
                layer_circuit.compose(
                    one_qubit_decomposer(unitary, simplify=False),
                    qubits=[num_sites - 1 - site], inplace=True,
                )
                extracted_unitaries.append(("1q", unitary.conj().T, site))

            elif left_bond <= 1 and right_bond == 2:
                unitary = np.zeros((4, 4), dtype=complex)
                unitary[:, 0] = core.flatten()
                unitary = _complete_unitary_from_fixed_columns(unitary, (0,))
                layer_circuit.compose(
                    dense_unitary_circuit(unitary),
                    qubits=[num_sites - 2 - site, num_sites - 1 - site],
                    inplace=True,
                )
                extracted_unitaries.append(("2q", unitary.conj().T, site))

            elif left_bond == 2 and right_bond <= 1:
                unitary = core.reshape((2, 2)).T
                layer_circuit.compose(
                    one_qubit_decomposer(unitary, simplify=False),
                    qubits=[num_sites - 1 - site], inplace=True,
                )
                extracted_unitaries.append(("1q", unitary.conj().T, site))

            else:
                unitary = np.zeros((4, 4), dtype=complex)
                unitary[:, 0] = core[0, :, :, :].flatten()
                unitary[:, 2] = core[1, :, :, :].flatten()
                unitary = _complete_unitary_from_fixed_columns(unitary, (0, 2))
                layer_circuit.compose(
                    dense_unitary_circuit(unitary),
                    qubits=[num_sites - 2 - site, num_sites - 1 - site],
                    inplace=True,
                )
                extracted_unitaries.append(("2q", unitary.conj().T, site))

        circuit.compose(layer_circuit, front=True, inplace=True)

        # The residual is consumed only by the next layer.
        if layer_index + 1 == num_layers:
            break

        for gate_type, inverse_unitary, core_position in reversed(extracted_unitaries):
            if gate_type == "1q":
                operator_tt = TT(inverse_unitary.reshape((2, 2)))
                left_sites = core_position
                right_sites = num_sites - core_position - 1
            else:
                operator_tt = TT(inverse_unitary.reshape((2, 2, 2, 2)))
                left_sites = core_position
                right_sites = num_sites - core_position - 2

            mpo = operator_tt
            if left_sites > 0:
                mpo = tt.eye([2] * left_sites).concatenate(mpo)
            if right_sites > 0:
                mpo = mpo.concatenate(tt.eye([2] * right_sites))

            working_mps = mpo.dot(working_mps)
            # Right-orthonormalize the residual, with a 1e-12 threshold on the
            # reduced SVDs, before the next layer's rank-2 truncation.
            working_mps.ortho(threshold=1.0e-12)

    return circuit


@dataclass(frozen=True, kw_only=True)
class MPSCircuitStatePreparation:
    """A layered matrix product state (MPS) preparation circuit with its compression data and optional evaluated fidelity.

    [`build_mps_circuit_state_preparation`][nwqlib.subroutines.state_preparation.mps_circuit.build_mps_circuit_state_preparation]
    returns it with the fidelity fields unset, and
    [`validate_mps_circuit_state_preparation`][nwqlib.subroutines.state_preparation.mps_circuit.validate_mps_circuit_state_preparation]
    returns a copy with them evaluated. Its `circuit` field holds the
    result.

    It holds the decomposition and the normalized target with which
    `validate_mps_circuit_state_preparation` compares the circuit output.
    It holds no compression-analysis object or other reconstructed vector.
    The fields below are read-only.

    Attributes:
        circuit: The layered MPS disentangling state-preparation circuit.
        decomposition: Compressed target tensor used by circuit
            construction.
        target_state: Normalized target input in the original flattened
            basis order.
        prepared_state: Explicitly evaluated circuit output, or None when no
            circuit simulation was requested.
        input_norm: Original input magnitude removed before normalized
            preparation.
        fidelity_to_target: Evaluated circuit fidelity to target, or None if
            not evaluated.
        preparation_l2_error: Evaluated phase-sensitive circuit-to-target
            distance ``||prepared - target||``, or None if unavailable.
        num_layers: Number of disentangling circuit layers.
        max_bond_dim: Optional requested upper limit on the compression
            rank.
        threshold: Individual singular-value truncation threshold used by
            compression.
        circuit_fidelity_status: `"evaluated"` or `"not_evaluated"` for the
            circuit fidelity. Compression estimates do not fill it.
        method: Name of the construction, `"mps_disentangling_circuit"`.
    """

    circuit: QuantumCircuit
    decomposition: MPSDecomposition
    target_state: np.ndarray
    prepared_state: np.ndarray | None
    input_norm: float
    fidelity_to_target: float | None
    preparation_l2_error: float | None
    num_layers: int
    max_bond_dim: int | None
    threshold: float
    circuit_fidelity_status: str = "not_evaluated"
    method: str = "mps_disentangling_circuit"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-like circuit state-preparation summary."""

        return {
            "method": self.method,
            "input_norm": self.input_norm,
            "num_qubits": self.decomposition.num_qubits,
            "dimension": self.decomposition.original_dimension,
            "bond_dimensions": list(self.decomposition.bond_dimensions),
            "max_bond_dim": self.max_bond_dim,
            "threshold": self.threshold,
            "num_layers": self.num_layers,
            "circuit_fidelity_status": self.circuit_fidelity_status,
            "fidelity_to_target": self.fidelity_to_target,
            "preparation_l2_error": self.preparation_l2_error,
            "compression_fidelity_to_target": None,
            "circuit_depth": self.circuit.depth(),
            "gate_counts": {name: int(count) for name, count in self.circuit.count_ops().items()},
            "optional_package_versions": package_versions(("scikit_tt",)),
            "decomposition": self.decomposition.to_dict(),
        }


def build_mps_circuit_state_preparation(
    vector: Any,
    *,
    max_bond_dim: int | None = None,
    threshold: float = 1.0e-14,
    num_layers: int = 2,
    register_name: str = "system",
    _selected_decomposition: MPSDecomposition | None = None,
    max_bytes: int | None = None,
    max_svd_work: int | None = None,
) -> MPSCircuitStatePreparation:
    """Build a layered matrix product state (MPS) circuit that approximately prepares a state vector from `|0...0>`.

    The vector is compressed by one sweep of the tensor-train singular value
    decomposition (TT-SVD), as in `decompose_state_to_mps`. Then
    `mps_to_circuit` builds the layered disentangling circuit (Ran (2020),
    Sec. III). The circuit is not simulated, so its fidelity is not
    evaluated.

    `max_svd_work`. The limit covers the TT-SVD sweep and the circuit
    selected by the largest bond dimensions that the sweep can keep. For n
    qubits, that circuit is:

    - a global phase for a scalar
    - one gate per qubit when every bond dimension is one
    - otherwise, the layered construction with at most
      `num_layers * (n - 1)` exact syntheses of two-qubit unitaries

    Args:
        vector (array_like): State amplitudes to prepare.
        max_bond_dim (int | None): Default `None` (no limit). TT-SVD maximum
            bond dimension.
        threshold (float): Default `1e-14`. Singular-value pruning threshold
            for the core decomposition.
        num_layers (int): Default `2`. Number of MPS disentangling layers.
        register_name (str): Default `"system"`. Name for the prepared
            quantum register.
        _selected_decomposition (MPSDecomposition | None): Default `None`.
            A decomposition already computed for the normalized `vector`,
            so that no TT-SVD runs again. The planning of LCHS (linear
            combination of Hamiltonian simulation) supplies it. A caller
            leaves it at its default.
        max_bytes (int | None): Default `None`, the physical memory of this computer.
            Limit on the known input and TT-SVD arrays. It does not measure
            process memory. The layered construction
            ([layered construction formula](../../ENGINEERING_CONSTANTS.md#layered-mps-construction-law))
            and the exact syntheses of the two-qubit unitaries are checked
            against it separately, before either starts.
        max_svd_work (int | None): Default `None`, no limit. Limit on the
            work of the whole construction, compared once before the first
            SVD. See `max_svd_work` above.

    Returns:
        preparation (MPSCircuitStatePreparation): The circuit with its
            compression data, and circuit fidelity fields that are not yet
            evaluated. The TT-SVD discarded weight describes core
            compression, not the finite-layer circuit error.

    Examples:
        The 3-qubit GHZ state has bond dimension 2, and the validated
        circuit prepares it with fidelity 1. The layered construction needs
        `scikit_tt`, which is installed separately from NWQLib's extras:

        >>> import numpy as np
        >>> from nwqlib.subroutines.state_preparation import (
        ...     build_mps_circuit_state_preparation,
        ...     validate_mps_circuit_state_preparation)
        >>> ghz = np.zeros(8)
        >>> ghz[[0, 7]] = 1
        >>> preparation = build_mps_circuit_state_preparation(ghz)
        >>> print(preparation.decomposition.bond_dimensions)
        (1, 2, 2, 1)
        >>> checked = validate_mps_circuit_state_preparation(preparation)
        >>> print(round(checked.fidelity_to_target, 10))
        1.0
    """

    if num_layers < 1:
        raise ValueError("num_layers must be a positive integer")
    max_svd_work = optional_limit(max_svd_work, "max_svd_work")
    if _selected_decomposition is None:
        target_state, input_norm = mps_module._input(vector, max_bytes)
        # One admission of the whole construction before the first SVD.
        mps_module.admit_mps_circuit(max(target_state.size - 1, 0).bit_length(), max_bond_dim=max_bond_dim,
                                     num_layers=num_layers, max_svd_work=max_svd_work)
        decomposition = mps_module._decompose_normalized_state(
            target_state, max_bond_dim=max_bond_dim, threshold=threshold,
            max_bytes=max_bytes, max_svd_work=None, input_norm=input_norm)
    else:
        # The caller (algorithms/lchs/native.py) passes the normalized target and the cores it
        # already computed, so the TT-SVD and the full-state reconstruction are not repeated.
        target_state, input_norm, decomposition = vector, 1.0, _selected_decomposition
        if not isinstance(target_state, np.ndarray) or target_state.ndim != 1:
            raise ValueError("selected MPS requires its actual normalized vector")
        if (decomposition.original_dimension != len(target_state) or decomposition.max_bond_dim != max_bond_dim
                or decomposition.threshold != threshold):
            raise ValueError("MPS construction differs from the selected core parameters")
        # An immutable target that these cores were computed from or checked against is not hashed again.
        mps_module._selected_target_id(target_state, decomposition)
    num_qubits = decomposition.num_qubits
    if num_qubits == 0:
        circuit = QuantumCircuit(name="mps_circuit_state_preparation")
        circuit.global_phase = float(np.angle(target_state[0]))
    elif max(decomposition.bond_dimensions) == 1:
        base_circuit = _product_state_circuit_from_cores(decomposition.cores)
        register = QuantumRegister(num_qubits, register_name)
        circuit = QuantumCircuit(register, name="mps_circuit_state_preparation")
        circuit.compose(base_circuit, qubits=list(register), inplace=True)
    else:
        # Each layer of mps_to_circuit synthesizes at most n - 1 two-qubit
        # unitaries with dense_unitary_circuit, one per site with a right
        # bond, and keeps their circuits.
        from nwqlib.subroutines._dense_synthesis import admit_dense_syntheses, dense_synthesis_size
        syntheses = num_layers * (num_qubits - 1)
        if _selected_decomposition is not None and max_svd_work is not None:
            # Reused cores: their syntheses and layered construction, at the
            # actual bonds, are the remaining work of this construction.
            work = (syntheses * dense_synthesis_size(2)[0]
                    + mps_module.layered_construction_size(decomposition.bond_dimensions, num_layers)[0])
            if exceeds(work, max_svd_work):
                raise ResourceLimitError(f"MPS circuit needs {work} work for its two-qubit syntheses and layered "
                                         f"construction, exceeding max_svd_work={max_svd_work}")
        # The work was admitted above, so these admissions check bytes.
        admit_dense_syntheses((2,) * syntheses, max_work=None, max_bytes=max_bytes,
                              operation="MPS two-qubit synthesis")
        mps_module.admit_layered_construction(decomposition.bond_dimensions, num_layers,
                                              max_svd_work=None, max_bytes=max_bytes)
        _, TT = _require_scikit_tt()
        scikit_mps = _scikit_tt_mps_from_cores(
            decomposition.cores,
            tt_class=TT,
        )
        base_circuit = mps_to_circuit(scikit_mps, num_layers=num_layers)
        register = QuantumRegister(num_qubits, register_name)
        circuit = QuantumCircuit(register, name="mps_circuit_state_preparation")
        circuit.compose(base_circuit, qubits=list(register), inplace=True)
    return MPSCircuitStatePreparation(
        circuit=circuit,
        decomposition=decomposition,
        target_state=target_state,
        prepared_state=None,
        input_norm=input_norm,
        fidelity_to_target=None,
        preparation_l2_error=None,
        num_layers=num_layers,
        max_bond_dim=max_bond_dim,
        threshold=threshold,
    )


def validate_mps_circuit_state_preparation(
    preparation: MPSCircuitStatePreparation,
) -> MPSCircuitStatePreparation:
    """Simulate a built matrix product state (MPS) circuit once and return a copy with its fidelity to the target.

    This function performs one statevector simulation, whose cost grows
    exponentially with the qubit count, for small-instance validation. It
    compares the circuit output with the stored normalized target and
    returns a copy of `preparation` with `prepared_state`,
    `fidelity_to_target`, the phase-sensitive `preparation_l2_error` and
    `circuit_fidelity_status="evaluated"`.

    Args:
        preparation (MPSCircuitStatePreparation): Output of
            `build_mps_circuit_state_preparation`.

    Returns:
        checked (MPSCircuitStatePreparation): The copy with the evaluated
            fields.
    """

    prepared_state = np.asarray(
        Statevector.from_instruction(preparation.circuit).data,
        dtype=complex,
    )
    fidelity = float(abs(np.vdot(preparation.target_state, prepared_state)) ** 2)
    preparation_l2_error = stable_vector_norm(
        prepared_state - preparation.target_state
    )
    return replace(
        preparation,
        prepared_state=prepared_state,
        fidelity_to_target=fidelity,
        preparation_l2_error=preparation_l2_error,
        circuit_fidelity_status="evaluated",
    )


__all__ = [
    "MPSCircuitStatePreparation",
    "build_mps_circuit_state_preparation",
    "mps_to_circuit",
    "validate_mps_circuit_state_preparation",
]
