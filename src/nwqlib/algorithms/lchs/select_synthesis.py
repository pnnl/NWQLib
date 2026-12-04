"""Homogeneous LCHS product-formula SELECT plans and compilers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from nwqlib.core.records import FrozenArray

from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp

from nwqlib.subroutines._multiplexors import (
    AffineAngleTable,
    append_affine_rotation,
    append_control_diagonal_phases,
    append_uniformly_controlled_rz,
)


@dataclass(frozen=True, kw_only=True)
class LCHSProductFormulaSelectPlan:
    """SELECT tables in consecutive schedule blocks with repetition multiplicities.

    Attributes:
        pauli_labels: Ordered distinct nonidentity Pauli labels needed by the branch
            generators. Label characters follow Qiskit's high-to-low qubit convention.
        occurrence_schedule: Ordered Pauli occurrences within one product-formula step,
            including repeated labels in a symmetric second-order formula.
        occurrence_angle_tables: Read-only float64 ``FrozenArray`` of shape
            (B*W, padded_node_count): block-major rows, one per scheduled occurrence
            in each of the B compressed repetition blocks of W occurrences. Each row
            holds the rotation angles in radians of every address. Completed or
            inactive branches have zero angles. Code that uses the table reads its
            ``array``. The content hash of the planned data (selected_identity)
            covers the array as one byte block. Planning in this process hands
            the table over without a copy (``FrozenArray._from_owned_canonical_array``),
            8 bytes per angle where protected storage would hold 16 at the
            handoff. Its elements then stay in a NumPy array that is the
            ``.base`` of every view, ``setflags(write=True)`` on that array
            succeeds, and a later write changes the angles that lowering
            reads while a hash or content ID computed earlier stays. A table
            loaded from JSON is stored in an immutable ``bytes`` object.
        occurrence_block_repetitions: Number of consecutive formula steps sharing each
            block of angle tables. Circuit construction expands these counts. Planning
            keeps them compact.
        branch_step_counts: Per-address product-formula step counts, including zero
            for inactive or padding branches and the node-dependent counts of the
            budgeted backend.
        identity_phases: Per-address scalar phases in radians from the kept identity
            Hamiltonian term, -elapsed_time*identity_coefficient, and zero on padding.
        coefficient_phases: Per-address arguments of the complex LCU coefficients,
            carried in SELECT separately from identity evolution phases.
        physical_node_count: Number of branches mapped to mathematical nodes, excluding
            padding. Different source-time branches can map to the same k-node index.
        padded_node_count: Power-of-two address-table size, including identity padding.
        branch_to_node: Mathematical k-node index for each address, or None for identity
            padding. This mapping preserves branch order rather than sorting by k.
        pruning_decisions: Per-address Pauli labels omitted by coefficient pruning.
            Padding has an empty tuple.
        pruned_l1_mass: Per-address finite upper bound on the summed moduli of the
            omitted Pauli coefficients (error_budget.upper_dropped_mass), before
            multiplication by elapsed time. It is not a complete product-formula error bound.
        formula_order: Lie-Trotter order 1 or symmetric Suzuki order 2.
        repetitions: Largest ``branch_step_counts`` entry in the generated
            compact schedule. This value equals the sum of the
            ``occurrence_block_repetitions`` multiplicities and is zero when
            every ``branch_step_counts`` entry is zero.
        structure_certificate: Optional affine-address structural relation used to accept
            structured SELECT. None means no such relation is attached. It does not
            certify total dynamical accuracy.
        structured_generator_payload: Optional affine occurrence tables used to build
            the structured SELECT. None selects no structured payload.
    """

    pauli_labels: tuple[str, ...]
    occurrence_schedule: tuple[str, ...]
    occurrence_angle_tables: FrozenArray
    occurrence_block_repetitions: tuple[int, ...]
    branch_step_counts: tuple[int, ...]
    identity_phases: tuple[float, ...]
    coefficient_phases: tuple[float, ...]
    physical_node_count: int
    padded_node_count: int
    branch_to_node: tuple[int | None, ...]
    pruning_decisions: tuple[tuple[str, ...], ...]
    pruned_l1_mass: tuple[float, ...]
    formula_order: int
    repetitions: int
    structure_certificate: Mapping[str, Any] | None
    structured_generator_payload: Mapping[str, Any] | None



def _validate_affine_pauli_domain(terms: Sequence[tuple[str, complex]]) -> None:
    """Accept only real Pauli coefficients on equal-width labels for the affine construction."""
    terms = tuple(terms)
    if not terms:
        raise ValueError("affine_pauli requires at least one Pauli term")
    width: int | None = None
    for term in terms:
        if not isinstance(term, tuple) or len(term) != 2:
            raise ValueError("affine_pauli terms must be (label, coefficient) pairs")
        label, coefficient = term
        if not isinstance(label, str) or not label or set(label) - set("IXYZ"):
            raise ValueError("affine_pauli labels must be nonempty I/X/Y/Z strings")
        if width is None:
            width = len(label)
        elif len(label) != width:
            raise ValueError("affine_pauli labels must have equal width")
        value = complex(coefficient)
        if not np.isfinite(value.real) or not np.isfinite(value.imag):
            raise ValueError("affine_pauli coefficients must be finite")
        if value.imag != 0.0:
            raise ValueError("affine_pauli coefficients must be real")


def product_formula_occurrence_template(
    pauli_labels: Sequence[str],
    *,
    order: int,
) -> tuple[tuple[str, float], ...]:
    """Return the one-step occurrence schedule ``(label, multiplier)`` of the order-p product formula.

    The labels are applied in the given order, first entry first, with the
    Lie–Trotter or recursive Suzuki stage weights w of
    ``subroutines.trotterization._schedule`` (arXiv:1912.08854v3, Eq. (14)).
    The multiplier is 2*w, the RZ angle of a unit exponent, so occurrence
    (P, m) at step h and coefficient c has angle m*h*c, as Qiskit's
    ``LieTrotter`` and ``SuzukiTrotter`` form it. The caller checks the
    closed-form length ``_schedule.occurrence_count`` against its limits
    before calling this function, which materializes the schedule.
    """
    from nwqlib.subroutines.trotterization._schedule import occurrence_weights

    labels = tuple(pauli_labels)
    if not labels:
        return ()
    num_qubits = len(labels[0])
    if any(len(label) != num_qubits for label in labels):
        raise ValueError("all Pauli labels must have the same width")
    return tuple((labels[index], 2 * weight) for index, weight in occurrence_weights(len(labels), order))


def _product_formula_branch_word(
    plan: LCHSProductFormulaSelectPlan, branch: int
) -> tuple[tuple[str, float], ...]:
    """Return one step of a branch as ``(label, RZ angle)`` rotations, replayed from the stored word.

    Every repetition block that a branch reaches holds the same angles for
    it, so the first block's tables give its step. Occurrences with a zero
    angle (pruned or absent labels) are omitted, and adjacent occurrences of
    one label are merged by adding their angles. Rotations about one Pauli
    commute, so the merged word has the same exact-real product, and at
    orders 1 and 2 it is the Lie or Strang step of the branch's kept terms.
    Above order 2 it also merges the repeated label at each Strang-stage
    boundary, so it has fewer rotations than ``_schedule.occurrence_count``.
    The angles are the stored ones, never recovered coefficients
    resynthesized into a second word.
    """

    width = len(plan.occurrence_schedule)
    if plan.branch_step_counts[branch] == 0:
        return ()
    word: list[tuple[str, float]] = []
    for label, table in zip(
        plan.occurrence_schedule, plan.occurrence_angle_tables.array[:width], strict=True
    ):
        angle = float(table[branch])
        if angle == 0.0:
            continue
        if word and word[-1][0] == label:
            word[-1] = (label, word[-1][1] + angle)
            if word[-1][1] == 0.0:
                word.pop()
        else:
            word.append((label, angle))
    return tuple(word)


def _build_product_formula_branch(
    plan: LCHSProductFormulaSelectPlan,
    branch: int,
    *,
    num_system_qubits: int,
) -> QuantumCircuit:
    """Build the elementary branch: its step word (``_product_formula_branch_word``) repeated for its step count.

    Each rotation exp(-i*theta*P/2) is one single-term ``PauliEvolutionGate``
    at time theta/2, which Qiskit synthesizes as its product formulas
    synthesize one term. The gate of each rotation is built once and appended
    for every repetition.
    """

    word = _product_formula_branch_word(plan, branch)
    steps = plan.branch_step_counts[branch]
    circuit = QuantumCircuit(num_system_qubits)
    if not word or steps == 0:
        return circuit
    gates = [PauliEvolutionGate(SparsePauliOp(label), time=angle / 2) for label, angle in word]
    for _ in range(steps):
        for gate in gates:
            circuit.append(gate, circuit.qubits)
    return circuit


def _combined_branch_phases(plan: LCHSProductFormulaSelectPlan) -> tuple[float, ...]:
    """Return each address's coefficient phase plus its identity phase, joined in bounded form.

    The identity phase -t*c_I can be a huge finite angle. It is first
    reduced through its unit phase (``solution_error_budget.unit_angle``),
    so the bounded coefficient phase added to it keeps its value instead of
    vanishing in the rounding of a huge sum. An identity phase already in
    [-pi, pi] is used unchanged.
    """
    from .solution_error_budget import unit_angle

    return tuple(coefficient + unit_angle(identity)
                 for coefficient, identity in zip(plan.coefficient_phases, plan.identity_phases, strict=True))


def _product_formula_branch_phase_count(plan: LCHSProductFormulaSelectPlan) -> int:
    """Count physical phases after the circuit's ordered global-phase assignments.

    The branch builder assigns the reduced identity phase
    (``solution_error_budget.unit_angle``) before LCU adds the coefficient
    phase. Qiskit normalizes each assignment modulo 2*pi. Combining them first
    can erase a small coefficient added after an identity phase of a full turn.
    """
    from .solution_error_budget import unit_angle

    return sum(
        node is not None and (unit_angle(identity) % (2 * np.pi) + coefficient) % (2 * np.pi) != 0.0
        for node, coefficient, identity in zip(
            plan.branch_to_node, plan.coefficient_phases, plan.identity_phases, strict=True
        )
    )


def _branch_controlled_product_formula_resource_law(
    plan: LCHSProductFormulaSelectPlan,
) -> dict[str, Any]:
    """Upper bound on the CX of the branch-controlled product-formula SELECT, all repetitions included.

    native.construct_select builds each physical branch with
    ``_build_product_formula_branch`` and controls it on the c address bits
    with ``qiskit_compat.controlled``, so Qiskit's add_control
    unrolls the branch and controls each of its gates at once. Qiskit 2.6.0
    synthesizes an occurrence of a one-qubit Pauli label as one RZ, RX or RY.
    A longer label becomes an H pair for each X factor, an SX and SXdg pair
    for each Y factor, ``2*(support - 1)`` parity CX and one RZ. Each gate
    costs its price in ``compiled_selection._controlled_kind_cx``, where an
    SX or SXdg costs the phase price, and the branch's global phase costs
    Qiskit's MCPhase on c qubits (``_mcphase_cx``).
    Without address bits the single branch keeps only its parity CX. The
    value is recorded as an estimate, because another Qiskit version can
    synthesize or control these gates differently.
    """
    from nwqlib.subroutines.trotterization._schedule import stage_count
    from .compiled_selection import _controlled_kind_cx

    controls = plan.padded_node_count.bit_length() - 1
    cost = _controlled_kind_cx(controls)
    rotations = parity = basis = occurrences = rotation_cx = basis_cx = 0
    for branch, node in enumerate(plan.branch_to_node):
        if node is None:
            continue
        schedule = tuple(label for label, _ in _product_formula_branch_word(plan, branch))
        steps = plan.branch_step_counts[branch]
        occurrences += len(schedule) * steps
        for label in schedule:
            support = sum(pauli != "I" for pauli in label)
            rotations += steps
            if support == 1:
                rotation_cx += steps * (cost["rz"] if "Z" in label else cost["rotation"])
                continue
            rotation_cx += steps * cost["rz"]
            parity += 2 * (support - 1) * steps
            basis += 2 * (label.count("X") + label.count("Y")) * steps
            basis_cx += 2 * (label.count("X") * cost["h_or_x"] + label.count("Y") * cost["phase"]) * steps
    parity_cx = cost["cx"] * parity
    phase_cx = cost["global_phase"] * _product_formula_branch_phase_count(plan)
    total = rotation_cx + basis_cx + parity_cx + phase_cx
    return {
        "resolved_lcu_select_implementation": "branch_controlled",
        "select_formula_order": plan.formula_order,
        "select_formula_stages_per_step": stage_count(plan.formula_order),
        "select_formula_repetitions": plan.repetitions,
        "select_formula_occurrence_count": occurrences,
        "select_stored_occurrence_count": len(plan.occurrence_angle_tables),
        "select_occurrence_block_repetitions": list(plan.occurrence_block_repetitions),
        "select_branch_step_counts": list(plan.branch_step_counts),
        "select_branch_controlled_full_unitary_count": 0,
        "select_branch_controlled_gate_count": plan.physical_node_count,
        "select_branch_controlled_rotation_count": rotations,
        "select_parity_network_basis_cx_count": parity_cx,
        "select_control_diagonal_entry_count": plan.padded_node_count,
        "select_control_diagonal_basis_cx_count": phase_cx,
        "select_basis_cx_count": total,
        "select_serial_depth_model": total + basis + rotations,
        "resource_gate_model_scope": "Elementary branch-controlled Pauli gates with the selected per-branch repetitions. CX uses Qiskit 2.6.0's multi-controlled gate constructions without ancillas. The serial depth model adds one layer per basis-change and rotation gate to that CX count. Neither has a cross-gate cancellation model or a certified uncertainty interval.",
    }


def _pauli_support(label: str) -> tuple[tuple[int, str], ...]:
    """Return (qubit, factor) for each non-identity factor, little-endian qubit index.

    The label's last character is qubit 0, as in Qiskit.
    """
    num_qubits = len(label)
    return tuple(
        (num_qubits - 1 - position, pauli)
        for position, pauli in enumerate(label)
        if pauli != "I"
    )


def _enter_pauli_rotation_frame(
    circuit: QuantumCircuit,
    *,
    system_qubits: Sequence[Any],
    label: str,
) -> tuple[Any, ...]:
    """Apply one shared Pauli basis/parity network and return active qubits.

    H maps X to Z and Sdg followed by H maps Y to Z, so after the basis change
    the Pauli string is a product of Z on the active qubits. The CX ladder
    then accumulates their parity on the last active qubit, where
    exp(-i*theta/2*Z...Z) becomes a single RZ(theta). The caller applies that
    rotation and then _leave_pauli_rotation_frame.
    """

    support = _pauli_support(label)
    if not support:
        raise ValueError("product-formula occurrence labels must be non-identity")
    active = tuple(system_qubits[qubit] for qubit, _ in support)
    for qubit, (_, pauli) in zip(active, support, strict=True):
        if pauli == "X":
            circuit.h(qubit)
        elif pauli == "Y":
            circuit.sdg(qubit)
            circuit.h(qubit)
    for source, target in zip(active[:-1], active[1:]):
        circuit.cx(source, target)
    return active


def _leave_pauli_rotation_frame(
    circuit: QuantumCircuit,
    *,
    active: Sequence[Any],
    label: str,
) -> None:
    """Undo the shared Pauli parity network and basis change."""

    support = _pauli_support(label)
    for source, target in reversed(tuple(zip(active[:-1], active[1:]))):
        circuit.cx(source, target)
    for qubit, (_, pauli) in reversed(tuple(zip(active, support, strict=True))):
        if pauli == "X":
            circuit.h(qubit)
        elif pauli == "Y":
            circuit.h(qubit)
            circuit.s(qubit)


def _append_multiplexed_pauli_rotation(
    circuit: QuantumCircuit,
    *,
    system_qubits: Sequence[Any],
    control_qubits: Sequence[Any],
    label: str,
    angles: Sequence[float],
    gate=None,
):
    """Append basis, parity, one complete-table UCRZ, and their inverse.

    ``gate`` is the UCRZ already built for the same occurrence and angle
    table, which is appended again instead of being rebuilt. Returns the
    UCRZ gate.
    """

    active = _enter_pauli_rotation_frame(
        circuit,
        system_qubits=system_qubits,
        label=label,
    )
    if gate is None:
        gate = append_uniformly_controlled_rz(
            circuit,
            active[-1],
            control_qubits,
            angles,
        )
    else:
        circuit.append(gate, [active[-1], *control_qubits])
    _leave_pauli_rotation_frame(circuit, active=active, label=label)
    return gate


def _append_structured_pauli_rotation(
    circuit: QuantumCircuit,
    *,
    system_qubits: Sequence[Any],
    control_qubits: Sequence[Any],
    label: str,
    affine: AffineAngleTable,
) -> None:
    """Append basis/parity plus one certified affine Pauli rotation."""

    active = _enter_pauli_rotation_frame(
        circuit,
        system_qubits=system_qubits,
        label=label,
    )
    append_affine_rotation(
        circuit,
        active[-1],
        control_qubits,
        affine,
        axis="z",
    )
    _leave_pauli_rotation_frame(circuit, active=active, label=label)


def product_formula_select_size(
    plan: LCHSProductFormulaSelectPlan,
    *,
    implementation: Literal["multiplexor", "structured"],
) -> tuple[int, int]:
    """Return the instruction entries of the SELECT circuit and the bytes its construction holds, from the plan alone.

    The count follows the builders below from the repetition blocks and the
    occurrence labels, in time independent of the step counts. Each
    occurrence of a label with x X letters, y Y letters and s non-identity
    letters appends 2(x + 2y + s - 1) frame gates and its rotation: one
    UCRZ for the multiplexor, or at most one RZ and a controlled RZ per
    address bit for the structured table. The diagonal adds one gate.
    Bytes allow 256 per instruction entry, the allowance of the dense
    syntheses for a standard Qiskit gate held in a circuit, whose measured
    resident cost is 115 to 177 bytes (subroutines/_dense_synthesis.py),
    2**(a + 1) definition gates of 256 bytes for the diagonal and for each
    UCRZ built once per occurrence and repetition block, 1024 bytes for each
    controlled RZ, which keeps its own controlled gate and definition, and
    16384 for the circuit and register objects.

    Returns:
        The instruction entries and the bytes.
    """
    a = plan.padded_node_count.bit_length() - 1
    width = len(plan.occurrence_schedule)
    frame = sum(2 * (label.count("X") + 2 * label.count("Y") + len(label) - label.count("I") - 1)
                for label in plan.occurrence_schedule)
    repetitions = sum(plan.occurrence_block_repetitions)
    rotation = 1 if implementation == "multiplexor" else 1 + a
    instructions = 1 + repetitions * (frame + width * rotation)
    if implementation == "multiplexor":
        definitions = (1 + width * len(plan.occurrence_block_repetitions)) << (a + 1)
        controlled = 0
    else:
        definitions = 1 << (a + 1)
        controlled = repetitions * width * a
    return instructions, _select_circuit_bytes(instructions + definitions, controlled)


def _select_circuit_bytes(entries: int, controlled: int) -> int:
    """Return the coarse allowance of a circuit of ``entries`` gates, ``controlled`` of them keeping a controlled RZ.

    `product_formula_select_size` states what each coefficient allows for.
    """
    return 256 * entries + 1024 * controlled + 16384


def admit_product_formula_select(
    plan: LCHSProductFormulaSelectPlan,
    *,
    implementation: Literal["multiplexor", "structured"],
    max_bytes,
    copies: int = 0,
    extra_instructions: int = 0,
) -> None:
    """Check the bytes of a SELECT circuit before any repetition is appended (``product_formula_select_size``).

    ``copies`` counts further circuits that append every instruction of the
    SELECT again, such as the segments of a sampled pair, and
    ``extra_instructions`` the other instructions they append, each entry at
    256 bytes. ``max_bytes`` None is the physical memory.
    """
    from nwqlib.operators.access import _check_bytes
    instructions, size = product_formula_select_size(plan, implementation=implementation)
    _check_bytes(size + 256 * (copies * instructions + extra_instructions), max_bytes, "product-formula SELECT circuit")


def branch_controlled_select_size(plan: LCHSProductFormulaSelectPlan, *, slots: int) -> tuple[int, int]:
    """Return the instructions Qiskit emits and the bytes it holds when native.construct_select controls the branches.

    native.construct_select controls each of the first ``slots`` branches on
    the a >= 1 address bits with ``qiskit_compat.controlled``, where Qiskit's
    ``control`` unrolls the whole branch, every repetition included, and
    controls each gate (``_dense_synthesis.gatewise_control_size``). A
    repetition holds the occurrences of
    ``_branch_controlled_product_formula_resource_law``. Qiskit 2.6.0 unrolls
    an occurrence of a one-qubit label to one rotation and a longer label of
    support s to 2(s - 1) CX, one RZ, an H pair for each X and an SX and SXdg
    pair for each Y. It controls a CX in one instruction, an H in 7, an SX or
    SXdg in 3 and an RZ in ``CONTROLLED_RZ_INSTRUCTIONS``. An RX or RY on
    a < 4 controls is one controlled U or a Gray-code sequence of 2**(a+1) - 3
    instructions, and on more controls takes the RZ construction, with two
    more instructions for an RX (``QuantumCircuit.mcrx`` and ``mcry``). Each
    branch adds at most one gate and one instruction for its global phase. The input
    preparations of a source layout do not repeat and are not counted. Bytes
    are the kept bytes of every branch and the working bytes of the largest,
    with the allowances of ``gatewise_control_size``.

    Returns:
        The emitted instructions and the bytes.
    """
    from nwqlib.subroutines._dense_synthesis import CONTROLLED_RZ_INSTRUCTIONS, gatewise_control_size
    a = plan.padded_node_count.bit_length() - 1
    rz = CONTROLLED_RZ_INSTRUCTIONS[a - 1]
    gray = (1 << (a + 1)) - 3 if a > 1 else 1
    rotations = {"Z": rz, "X": gray if a < 4 else rz + 2, "Y": gray if a < 4 else rz}
    instructions = kept = working = 0
    for branch in range(slots):
        steps = plan.branch_step_counts[branch]
        step_gates = step_instructions = 0
        if plan.branch_to_node[branch] is not None and steps:
            for label, _ in _product_formula_branch_word(plan, branch):
                support = len(label) - label.count("I")
                if support == 1:
                    step_gates += 1
                    step_instructions += rotations[label.replace("I", "")]
                    continue
                x, y = label.count("X"), label.count("Y")
                step_gates += 2 * (support + x + y) - 1
                step_instructions += 2 * (support - 1) + rz + 14 * x + 6 * y
        gates, emitted = 1 + steps * step_gates, 1 + steps * step_instructions
        _, branch_working, branch_kept = gatewise_control_size(gates, emitted)
        instructions += emitted
        kept += branch_kept
        working = max(working, branch_working)
    return instructions, kept + working


def admit_branch_controlled_select(plan: LCHSProductFormulaSelectPlan, *, slots: int, max_bytes) -> None:
    """Check the bytes of a branch-controlled SELECT before its first branch is built (``branch_controlled_select_size``).

    ``max_bytes`` None is the physical memory.
    """
    from nwqlib.operators.access import _check_bytes
    _check_bytes(branch_controlled_select_size(plan, slots=slots)[1], max_bytes,
                 "branch-controlled product-formula SELECT")


def build_multiplexed_product_formula_select(
    plan: LCHSProductFormulaSelectPlan,
    *,
    num_system_qubits: int,
    max_bytes=None,
) -> QuantumCircuit:
    """Build the plan's branch-diagonal multiplexed SELECT circuit.

    One control-diagonal phase carries every branch's coefficient argument and
    identity-evolution phase. Each Pauli occurrence is then one basis change,
    one parity network, one uniformly controlled RZ over the full address
    table and their inverse, so all branches advance together through the
    shared Lie or Suzuki schedule. A branch with fewer steps gets zero angles
    after its last step. The circuit's bytes are checked against
    ``max_bytes`` (None: the physical memory) before the first gate
    (``admit_product_formula_select``).
    """

    admit_product_formula_select(plan, implementation="multiplexor", max_bytes=max_bytes)
    num_control_qubits = plan.padded_node_count.bit_length() - 1
    system = QuantumRegister(num_system_qubits, "system")
    control = (
        QuantumRegister(num_control_qubits, "lcu_control")
        if num_control_qubits
        else None
    )
    control_qubits = list(control) if control is not None else []
    select = (
        QuantumCircuit(control, system, name="lcu_select_multiplexor")
        if control is not None
        else QuantumCircuit(system, name="lcu_select_multiplexor")
    )
    append_control_diagonal_phases(select, control_qubits, _combined_branch_phases(plan))
    # Each repetition block has one angle table per occurrence, so its UCRZ
    # gates are built once and appended for every repetition of the block.
    width = len(plan.occurrence_schedule)
    for block, repetitions in enumerate(plan.occurrence_block_repetitions):
        tables = plan.occurrence_angle_tables.array[block * width : (block + 1) * width]
        gates = [None] * width
        for _ in range(repetitions):
            for index, (label, angles) in enumerate(zip(plan.occurrence_schedule, tables, strict=True)):
                gates[index] = _append_multiplexed_pauli_rotation(
                    select,
                    system_qubits=list(system),
                    control_qubits=control_qubits,
                    label=label,
                    angles=angles,
                    gate=gates[index],
                )
    return select


def build_structured_product_formula_select(
    plan: LCHSProductFormulaSelectPlan,
    *,
    num_system_qubits: int,
    max_bytes=None,
) -> QuantumCircuit:
    """Build the plan's certified affine-address structured SELECT.

    The circuit's bytes are checked against ``max_bytes`` (None: the
    physical memory) before the first gate (``admit_product_formula_select``).
    """

    certificate = plan.structure_certificate
    payload = plan.structured_generator_payload
    if not certificate or not certificate.get("eligible", False):
        raise ValueError("structured SELECT requires an eligible structure certificate")
    if not payload:
        raise ValueError("structured SELECT requires a structured generator payload")
    affine_tables = tuple(payload["occurrence_affine_tables"])
    if len(affine_tables) != len(plan.occurrence_angle_tables):
        raise ValueError("structured payload must cover every formula occurrence")
    admit_product_formula_select(plan, implementation="structured", max_bytes=max_bytes)

    num_control_qubits = plan.padded_node_count.bit_length() - 1
    system = QuantumRegister(num_system_qubits, "system")
    control = (
        QuantumRegister(num_control_qubits, "lcu_control")
        if num_control_qubits
        else None
    )
    control_qubits = list(control) if control is not None else []
    select = (
        QuantumCircuit(control, system, name="lcu_select_structured")
        if control is not None
        else QuantumCircuit(system, name="lcu_select_structured")
    )
    append_control_diagonal_phases(select, control_qubits, _combined_branch_phases(plan))
    width = len(plan.occurrence_schedule)
    for block, repetitions in enumerate(plan.occurrence_block_repetitions):
        tables = affine_tables[block * width : (block + 1) * width]
        for _ in range(repetitions):
            for label, affine in zip(plan.occurrence_schedule, tables, strict=True):
                _append_structured_pauli_rotation(
                    select,
                    system_qubits=list(system),
                    control_qubits=control_qubits,
                    label=label,
                    affine=affine,
                )
    return select


def build_product_formula_select(
    plan: LCHSProductFormulaSelectPlan,
    *,
    num_system_qubits: int,
    implementation: Literal["multiplexor", "structured"],
    max_bytes=None,
) -> QuantumCircuit:
    """Build one resolved scalable product-formula SELECT, checking its bytes against ``max_bytes`` first."""

    if implementation == "multiplexor":
        return build_multiplexed_product_formula_select(
            plan,
            num_system_qubits=num_system_qubits,
            max_bytes=max_bytes,
        )
    if implementation == "structured":
        return build_structured_product_formula_select(
            plan,
            num_system_qubits=num_system_qubits,
            max_bytes=max_bytes,
        )
    raise ValueError("implementation must be 'multiplexor' or 'structured'")


__all__ = [
    "LCHSProductFormulaSelectPlan",
    "admit_branch_controlled_select",
    "admit_product_formula_select",
    "branch_controlled_select_size",
    "build_product_formula_select",
    "build_multiplexed_product_formula_select",
    "build_structured_product_formula_select",
    "product_formula_occurrence_template",
    "product_formula_select_size",
]
