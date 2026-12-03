"""Qiskit circuit builders for compact Pauli-evolution blocks.

A block with generator ``G = sum_j c_j P_j`` and ``time_step`` dt approximates
``exp(-i*dt*G)`` by Qiskit's PauliEvolutionGate with the chosen Lie-Trotter or
Suzuki synthesis, applied in term order. The result is exact when the terms
commute.

Two block kinds have exact special forms:

- A ``number_projector`` block applies
  ``exp(-i*angle*(prod_q n_q - I/2**s))`` on its support of s qubits, with
  ``n_q = (I - Z_q)/2``.
- A ``kinetic`` block made of an XX and a YY term with equal real
  coefficient c on the same pair applies ``exp(-i*dt*c*(XX + YY))`` as one
  XXPlusYYGate, which is exact because XX and YY commute.

The number-projector MCPhase count follows the Qiskit 2.6.0 gate
decomposition described in this module. The diagonal count is Theorem 7 of
Shende et al. (2006). Both are checked against transpiled circuits in
NWQLib's tests.

References:
    Equation, theorem, section and page numbers in this module refer to the version that
    each entry names first, unless the text names another version.

    Shende, V. V., Bullock, S. S., & Markov, I. L. (2006). Synthesis of quantum-logic
    circuits. IEEE Transactions on Computer-Aided Design of Integrated Circuits and
    Systems, 25, 1000–1010. arXiv:quant-ph/0406176v5 doi:10.1109/TCAD.2005.855930
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from qiskit import QuantumCircuit
from nwqlib.subroutines.hamiltonian_evolution.pauli_ir import (
    PauliEvolutionBlock,
    coerce_pauli_evolution_block,
    pauli_terms_to_dicts,
)
from nwqlib.subroutines.hamiltonian_evolution.pauli_labels import (
    parse_pauli_label,
    sparse_pauli_op_from_terms,
)

PauliEvolutionSynthesis = Literal["lie_trotter", "suzuki_trotter"]


def _dirty_mcx_cx(num_controls: int) -> int:
    """Return the exact CX count of the specified Qiskit 2.6.0 decomposition.

    With ``k = num_controls >= 1``, MCRZ uses
    ``synth_mcx_n_dirty_i15`` with ``relative_phase=False`` and
    ``action_only=False``. Its dedicated circuits for one, two and three
    controls have 1, 6 and 14 CX. For k >= 4 this construction has exactly
    ``8 k - 6`` CX and uses ``k - 2`` dirty ancillas. These are counts of
    the decomposition before circuit optimization.
    """

    if num_controls == 1:
        return 1
    if num_controls == 2:
        return 6
    if num_controls == 3:
        return 14
    return 8 * num_controls - 6


def _mcphase_cx(support_size: int) -> int:
    """Return the CX count of Qiskit's MCPhase gate on ``support_size`` qubits.

    Qiskit 2.6.0 defines an MCPhase with ``c = support_size - 1`` controls
    by ``synth_mcp_noaux_default``. A one-control MCPhase is a CPhase with
    two CX. For ``2 <= c <= 4``, ``synth_mcp_noaux_v24`` emits MCRZ gates
    with ``c, c - 1, ..., 1`` controls and one final phase gate. The
    one-control MCRZ is a CRZ with two CX. An MCRZ with ``k >= 2``
    controls uses ``_mcsu2_real_diagonal``, which applies two
    multi-controlled X gates on ``ceil(k/2)`` controls and two on
    ``floor(k/2)`` controls. From ``c = 5``, ``synth_mcp_noaux_sp22`` (da
    Silva and Park, Phys. Rev. A 106, 042602) applies ``2 c - 1``
    controlled phase gates and ``2 (c - 1)**2`` controlled RX gates of two
    CX each, ``4 c**2 - 4 c + 2`` CX. The QHD routing tests compare these
    counts with circuits transpiled by the installed Qiskit version.
    """

    controls = support_size - 1
    if controls >= 5:
        return 4 * controls * controls - 4 * controls + 2
    total = 0
    for num_controls in range(1, support_size):
        if num_controls == 1:
            total += 2
        else:
            total += 2 * _dirty_mcx_cx((num_controls + 1) // 2)
            total += 2 * _dirty_mcx_cx(num_controls // 2)
    return total


def structured_number_projector_provider(support_size: int) -> dict[str, Any]:
    """Choose the cheaper of two exact circuits for a number-projector phase on s qubits, and return its CX count.

    The diagonal provider is NWQLib's phase-diagonal synthesis with one
    nonzero phase, ``2**s - 2`` CX on s qubits by the Theorem 7 recursion of
    Shende, Bullock and Markov, quant-ph/0406176v5 (p. 10), whose
    multiplexed Rz with k select bits costs ``2**k`` CX by the count after
    their Theorem 8 (p. 11). The other provider is Qiskit's MCPhase, whose
    CX count follows the Qiskit 2.6.0 gate definition.
    The cheaper one is selected. For support size s = 1, 2 or 3, the
    counts tie and the tie selects MCPhase. The diagonal is cheaper for
    s = 4 to 6 (14 against 20 CX at s = 4), and MCPhase is cheaper from
    s = 7 (122 against 126 CX), because its count grows quadratically in s
    while the diagonal's grows as ``2**s``. QHD omits exact-zero projector
    blocks before routing and resource counting. The diagonal provider adds
    no gate when its angle is exactly zero.
    """

    if support_size <= 0:
        raise ValueError("number-projector support must be nonempty")
    diagonal_cx = 2**support_size - 2
    mcphase_cx = _mcphase_cx(support_size)
    if diagonal_cx < mcphase_cx:
        return {"provider": "diagonal_synthesis", "cx": diagonal_cx}
    return {"provider": "mcphase", "cx": mcphase_cx}


def wrapped_projector_phase(angle: float) -> float:
    """Return the absolute wrapped phase ``|numpy.angle(numpy.exp(-1j*angle))|`` of a projector's phase diagonal.

    `append_number_projector_phase` puts -angle in the last entry of a 2**s
    phase diagonal with zeros elsewhere, and
    ``_multiplexors.append_control_diagonal_phases`` wraps every entry with
    ``numpy.angle(numpy.exp(1j*phases))``. The wrap is elementwise, so a
    one-entry array applies the same NumPy operations to the same value. On
    CPython 3.12.14 and NumPy 2.5.2 (macOS arm64) it equalled the last entry
    of the 2**s array bit for bit for 300,000 angles at each of s = 4, 5 and
    6, the sizes that use the diagonal. QHD reads it to omit a block whose
    wrap is exactly zero, to require the scaled wrap to stay normal and to
    count the diagonal's rotation magnitudes, so a platform whose vectorized
    exp or angle rounded the array differently would change a rotation
    magnitude in its last bit and those two tests only at the end of the
    normal binary64 range.
    """
    import numpy as np

    return abs(float(np.angle(np.exp(1.0j * np.array([-float(angle)])))[0]))


def append_number_projector_phase(
    circuit: QuantumCircuit,
    support: Sequence[int],
    angle: float,
) -> None:
    """Append ``exp(-i angle (prod n_q - I/2**s))`` exactly.

    The explicit global phase ``angle / 2**s`` removes the identity component
    ``I/2**s`` of the projector's Pauli expansion. When the phase-diagonal
    synthesis is used, an exact-zero angle adds no gate.

    The circuit compiler of QHD (quantum Hamiltonian descent) records the
    omitted physical identity contribution separately. QHD omits zero-angle
    blocks before calling this function or counting their cost.

    Args:
        circuit (QuantumCircuit): Circuit to append to, in place.
        support (Sequence[int]): The `s` qubits `q` of the projector product
            ``prod_q n_q``, with ``n_q = (I - Z_q)/2``.
        angle (float): Phase angle in radians.

    Raises:
        ValueError: If `support` is empty.
    """

    qubits = tuple(int(qubit) for qubit in support)
    if not qubits:
        raise ValueError("number-projector support must be nonempty")
    circuit.global_phase += float(angle) / (2 ** len(qubits))
    provider = structured_number_projector_provider(len(qubits))["provider"]
    if provider == "diagonal_synthesis":
        phases = [0.0] * (2 ** len(qubits))
        phases[-1] = -float(angle)
        from nwqlib.subroutines._multiplexors import append_control_diagonal_phases

        append_control_diagonal_phases(
            circuit, [circuit.qubits[index] for index in qubits], phases
        )
    elif len(qubits) == 1:
        circuit.p(-float(angle), qubits[0])
    else:
        circuit.mcp(-float(angle), list(qubits[:-1]), qubits[-1])


def _matched_xx_yy(block: PauliEvolutionBlock) -> tuple[int, int, float] | None:
    """Return (q0, q1, c) when a kinetic block is exactly c*(XX + YY) on one pair.

    Only this exact form may use XXPlusYYGate. Coefficients must be equal
    after an imaginary residue of at most 1e-12 is discarded, the same
    acceptance rule as the Trotter bound path. Any other block returns None and
    uses the general PauliEvolutionGate.
    """
    if block.kind != "kinetic" or len(block.terms) != 2:
        return None
    parsed = [parse_pauli_label(term.pauli) for term in block.terms]
    if any(len(ops) != 2 for ops in parsed):
        return None
    qubits = tuple(sorted(parsed[0]))
    if tuple(sorted(parsed[1])) != qubits:
        return None
    if {tuple(parsed[0].values()), tuple(parsed[1].values())} != {("X", "X"), ("Y", "Y")}:
        return None
    coefficients = [complex(term.coefficient) for term in block.terms]
    # Absolute imaginary window in the coefficient's units, the same literal
    # as trotterization/error_budget.py. QHD kinetic coefficients are real, so
    # it matters only for caller-built blocks. Registered in
    # docs/ENGINEERING_CONSTANTS.md. Revisit for a relative window or another
    # precision.
    if any(abs(value.imag) > 1.0e-12 for value in coefficients):
        return None
    if coefficients[0].real != coefficients[1].real:
        return None
    return qubits[0], qubits[1], coefficients[0].real


def make_evolution_synthesis(
    method: PauliEvolutionSynthesis = "lie_trotter",
    options: Mapping[str, Any] | None = None,
) -> object:
    """Return a Qiskit synthesis object for ``PauliEvolutionGate``."""

    from qiskit.synthesis import LieTrotter, SuzukiTrotter

    synthesis_options = dict(options or {})
    if method == "lie_trotter":
        return LieTrotter(**synthesis_options)
    if method == "suzuki_trotter":
        return SuzukiTrotter(**synthesis_options)
    raise ValueError(f"unsupported evolution synthesis method: {method}")


def apply_pauli_rotation(
    circuit: QuantumCircuit,
    pauli_label: str,
    angle: float,
    *,
    control: int | None = None,
) -> None:
    """Append the Pauli rotation `exp(-i angle P / 2)` to a circuit, optionally controlled on a separate qubit.

    The general case maps each X to Z with H and each Y to Z with S^dagger
    then H, collects the parity of the support onto its last qubit with a CX
    ladder, applies RZ(angle), and undoes the ladder and the basis change.
    `RZ(angle) = exp(-i*angle*Z/2)` carries no extra global phase, so replacing
    it by CRZ gives exactly the controlled rotation.

    Args:
        circuit (QuantumCircuit): Circuit to append to, in place.
        pauli_label (str): Compact label of `P`, such as `"x0z2"`.
        angle (float): Rotation angle in radians.
        control (int | None): Default `None`. Index of a control qubit that
            is not in the support of `P`.

    Raises:
        ValueError: If the control qubit is in the support or outside the
            circuit.
    """

    ops = parse_pauli_label(pauli_label)
    qubits = sorted(ops)
    if control is not None and (control in ops or not 0 <= control < circuit.num_qubits):
        raise ValueError("Pauli rotation control must be a separate qubit in the circuit")

    if control is None and len(qubits) == 1:
        qubit = qubits[0]
        op = ops[qubit]
        if op == "X":
            circuit.rx(angle, qubit)
        elif op == "Y":
            circuit.ry(angle, qubit)
        elif op == "Z":
            circuit.rz(angle, qubit)
        return

    if control is None and len(qubits) == 2 and ops[qubits[0]] == ops[qubits[1]]:
        q0, q1 = qubits
        op = ops[q0]
        if op == "X":
            circuit.rxx(angle, q0, q1)
            return
        if op == "Y":
            circuit.ryy(angle, q0, q1)
            return
        if op == "Z":
            circuit.rzz(angle, q0, q1)
            return

    for qubit in qubits:
        op = ops[qubit]
        if op == "X":
            circuit.h(qubit)
        elif op == "Y":
            circuit.sdg(qubit)
            circuit.h(qubit)

    for parity_control, target in zip(qubits[:-1], qubits[1:]):
        circuit.cx(parity_control, target)
    if control is None:
        circuit.rz(angle, qubits[-1])
    else:
        # The basis/parity circuit cancels in the inactive control branch.
        circuit.crz(angle, control, qubits[-1])
    for parity_control, target in reversed(list(zip(qubits[:-1], qubits[1:]))):
        circuit.cx(parity_control, target)

    for qubit in reversed(qubits):
        op = ops[qubit]
        if op == "X":
            circuit.h(qubit)
        elif op == "Y":
            circuit.h(qubit)
            circuit.s(qubit)


def _hopping_parameter(time_step: float, coefficient: float) -> float:
    """Return the ``XXPlusYYGate`` parameter ``theta = 4 dt c`` of ``exp(-i dt c (XX + YY))``.

    Qiskit defines ``XXPlusYYGate(theta) = exp(-i theta (XX + YY)/4)``. The
    product ``2 dt c`` is formed first, in the evaluation order of the
    angle of a QHD hopping block (``algorithms/qhd/onehot_schedule.py``,
    ``hopping_layers``), and
    then doubled, which is exact unless it overflows. A finite theta is
    therefore twice that angle in every range. Forming ``4 dt`` first would
    overflow for a large dt even where theta is finite.

    Raises:
        ValueError: theta is not a finite binary64 number.
    """
    theta = (2.0 * time_step * coefficient) * 2.0
    if not math.isfinite(theta):
        raise ValueError(
            f"the XXPlusYYGate parameter 4*dt*c with dt = {time_step!r} and c = {coefficient!r} is not a finite "
            "binary64 number"
        )
    return theta


def append_pauli_evolution_block(
    circuit: QuantumCircuit,
    block: PauliEvolutionBlock | Mapping[str, Any],
    *,
    evolution_synthesis: PauliEvolutionSynthesis = "lie_trotter",
    evolution_synthesis_options: Mapping[str, Any] | None = None,
) -> None:
    """Append the circuit of one Pauli-evolution block to `circuit`, in place.

    The circuit depends on the block kind:

    - A `"number_projector"` block uses its exact phase circuit.
    - An exact `c (XX + YY)` `"kinetic"` block uses one `XXPlusYYGate`.
    - Any other block uses one Qiskit `PauliEvolutionGate` on all qubits of
      the circuit.

    Args:
        circuit (QuantumCircuit): Circuit to append to.
        block (PauliEvolutionBlock | Mapping): The block, or a mapping with
            the same fields.
        evolution_synthesis (str): Default `"lie_trotter"`. Product formula
            of the `PauliEvolutionGate`: `"lie_trotter"` (Qiskit
            `LieTrotter`) or `"suzuki_trotter"` (Qiskit `SuzukiTrotter`).
        evolution_synthesis_options (Mapping | None): Default `None`.
            Keyword arguments passed to that Qiskit synthesis class.

    Raises:
        ValueError: If a `"number_projector"` block lacks `support` or
            `angle`, or the synthesis name is not supported.
    """

    from qiskit.circuit.library import PauliEvolutionGate, XXPlusYYGate

    coerced = coerce_pauli_evolution_block(block)
    if coerced.kind == "number_projector":
        if coerced.support is None or coerced.angle is None:
            raise ValueError("number-projector blocks require support and angle")
        append_number_projector_phase(circuit, coerced.support, coerced.angle)
        return

    hopping = _matched_xx_yy(coerced)
    if hopping is not None:
        q0, q1, coefficient = hopping
        circuit.append(XXPlusYYGate(_hopping_parameter(coerced.time_step, coefficient)), [q0, q1])
        return

    operator = sparse_pauli_op_from_terms(
        pauli_terms_to_dicts(coerced.terms),
        num_qubits=circuit.num_qubits,
    )
    gate = PauliEvolutionGate(
        operator,
        time=coerced.time_step,
        synthesis=make_evolution_synthesis(evolution_synthesis, evolution_synthesis_options),
    )
    circuit.append(gate, circuit.qubits)


def build_pauli_evolution_circuit(
    blocks: Sequence[PauliEvolutionBlock | Mapping[str, Any]],
    *,
    num_qubits: int,
    evolution_synthesis: PauliEvolutionSynthesis = "lie_trotter",
    evolution_synthesis_options: Mapping[str, Any] | None = None,
) -> QuantumCircuit:
    """Build a Qiskit circuit that applies Pauli-evolution blocks in order.

    Args:
        blocks (Sequence[PauliEvolutionBlock | Mapping]): Blocks in the
            order they act.
        num_qubits (int): Number of circuit qubits.
        evolution_synthesis (str): Default `"lie_trotter"`. Product formula
            for blocks of the default kind, as for
            `append_pauli_evolution_block`.
        evolution_synthesis_options (Mapping | None): Default `None`.
            Keyword arguments of that Qiskit synthesis class.

    Returns:
        circuit (QuantumCircuit): The circuit on `num_qubits` qubits.

    Examples:
        `0.5 Z_0` and `0.3 X_1` commute, so one Lie-Trotter step of length
        0.7 equals `exp(-0.7i (0.5 Z_0 + 0.3 X_1))`:

        >>> import numpy as np
        >>> from scipy.linalg import expm
        >>> from qiskit.quantum_info import Operator
        >>> from nwqlib.subroutines.hamiltonian_evolution import (
        ...     PauliEvolutionBlock, PauliEvolutionTerm,
        ...     build_pauli_evolution_circuit, sparse_pauli_op_from_terms)
        >>> terms = (PauliEvolutionTerm(pauli="z0", coefficient=0.5),
        ...          PauliEvolutionTerm(pauli="x1", coefficient=0.3))
        >>> block = PauliEvolutionBlock(terms=terms, time_step=0.7)
        >>> circuit = build_pauli_evolution_circuit([block], num_qubits=2)
        >>> H = Operator(sparse_pauli_op_from_terms(
        ...     [{"pauli": "z0", "coefficient": 0.5},
        ...      {"pauli": "x1", "coefficient": 0.3}], 2)).data
        >>> print(np.allclose(Operator(circuit).data, expm(-0.7j * H)))
        True
    """

    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(num_qubits)
    for block in blocks:
        append_pauli_evolution_block(
            circuit,
            block,
            evolution_synthesis=evolution_synthesis,
            evolution_synthesis_options=evolution_synthesis_options,
        )
    return circuit


__all__ = [
    "PauliEvolutionSynthesis",
    "append_number_projector_phase",
    "append_pauli_evolution_block",
    "apply_pauli_rotation",
    "build_pauli_evolution_circuit",
    "make_evolution_synthesis",
    "structured_number_projector_provider",
]
