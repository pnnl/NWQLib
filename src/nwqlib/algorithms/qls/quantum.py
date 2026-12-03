"""QLS circuits built from the chosen state preparation, queries, projectors and readout.

The inverse route runs the real-part QSVT pass ([GSLW] arXiv:1806.01838v1,
Corollary 18) of the rescaled odd polynomial on the selected encoding of
``A/alpha``. A non-Hermitian ``A`` enters through the Hermitian dilation
``[[0, A], [A^dagger, 0]] / alpha`` with ``b`` in the upper half, and the
solution is read from the lower half. The shortcut routes apply the even
kernel-reflection polynomial to Dalzell's ``G_t = Q_b' A_t``
(arXiv:2406.12086v2, Eqs. (8)-(11)), directly or through its Hermitian
dilation. Their circuits follow the pattern of Dalzell App. A: ``A_t`` by
one controlled query plus an ``RY`` controlled on a bit condition, with amplitude
``1/t`` (App. A.2, Fig. 4), ``b'`` with one extra coordinate qubit
(App. A.3 and A.6), and ``Q_b'`` by unpreparing ``b'``, flagging the
all-zero state and preparing again (App. A.1 and A.4). Projector phases
use ``e^{i phi (2 Pi - 1)}`` of [MRTC] arXiv:2105.02859v5, Eq. (27).
Resource estimation, inspection and circuit construction all read the one
Program built here.
"""

from dataclasses import dataclass
from math import sqrt
import numpy as np
from nwqlib.algorithms.protocol import ApplicabilityError
from nwqlib.blocks.encoding import construct_block_encoding
from nwqlib.blocks.records import (
    BlockSemantics,
    Primitive,
    SelectedConstruction,
    SelectedDefinition,
    StructuredCall,
)
from nwqlib.blocks.selection import SelectedBlock, controlled_gate_positions, select_preparation, select_pauli_parity
from nwqlib.core.analysis import capture_analysis_origin
from nwqlib.core.planning import Plan, Experiment, ObservationPoint, ObservationSpec, ReadoutDetails
from nwqlib.core.records import Float64, InputRef, Source
from nwqlib.evidence import Evidence
from nwqlib.ir import (
    Allocate,
    Argument,
    Binding,
    BlockCall,
    BlockSignature,
    ClassicalValue,
    Constant,
    Definition,
    ExprRef,
    Expression,
    Measure,
    MeasurementBatch,
    MetadataRef,
    Parameter,
    PortMap,
    Program,
    QuantumPort,
    Register,
    Release,
    Sequence,
    Setting,
)
from nwqlib.operators.access import _check_bytes
from nwqlib.operators.inputs import _same_storage
from nwqlib.problems.inputs import PhysicalScale, compose_recovery
from nwqlib.problems.records import (
    Solution,
    StateVector,
    NormSquared,
    Samples,
    QuadraticForm,
    NormalizedExpectation,
)
from nwqlib.resources.records import ResourceLaw
from nwqlib.subroutines._mcx_counts import MCX_CX_BY_CONTROLS
from nwqlib._quantum_readout import (
    PROJECTED_KERNEL,
    PROJECTED_MASS_EXCLUSIONS,
    PROJECTED_MOMENTS,
    ReadoutSetting,
    pair_float,
    pair_ratio,
    physical_moment,
    projected_parameters,
    projected_populations,
    projected_statistics,
    qwc_groups,
    recover_scaled_pair,
    reduce_sample_arrays,
    validate_readout_layout,
    weighted_group_moments,
)
from .constants import QLS_PHASE_RELATIVE_TARGET_SHARE
from .primary_records import (
    METHOD,
    QLSAnalysis,
    QLSGroupMoments,
    QLSPhaseRecipe,
    QLSPhaseRecord,
    QLSProjectedMoments,
    QLSSamples,
    validate_selection,
)

# Kept bytes per Aer native position of a QLS circuit. The growth walk measured
# 1295-1394 B of RSS growth per position on the periodic stencil at q=8. A coarse
# estimate, not a bound on process memory. Registered in ENGINEERING_CONSTANTS.
_NATIVE_POSITION_BYTES = 1500

# Definition bytes charged for each phase index of the QLS phase pass, since
# each index can bind its own rotation angle, so each is a possible gate of its
# own. On A = diag(1, 1/k), b = (1, 1) with the dense-dilation encoding, the
# peak growth over Aer's preparation of the first circuit was 38,273,024 B at
# k = 100 (530 phase indices) and 364,101,632 B at k = 1000 (5,300), 68,308 B
# per added index, with Qiskit 2.6.2 and Aer 0.18.2. A coarse estimate
# calibrated on Aer for this route, not a bound on process memory, which the
# Run's memory check also applies to other backends.
_PHASE_ROTATION_BYTES = 72_000


def _leaf_memory(positions, table_bytes=0):
    """Return the ``SelectedBlock.bind`` estimates of a leaf with these positions and tables.

    One built definition is taken as the size of one occurrence.
    """
    kept = positions*_NATIVE_POSITION_BYTES + table_bytes
    return dict(native_bytes=kept, definition_bytes=kept)


def _open_x_positions(controls):
    """Return the positions of an X with these controls when all are open, an upper count, or None if not measured."""
    positions = controlled_gate_positions("x", controls)
    return None if positions is None else positions + 2*controls


def _band_query_positions(counts, n):
    """Return the Aer positions of one uncontrolled shift-LCU query on n system qubits, or None if not measured.

    ``counts`` is ``banded._band_gate_counts``, which holds a = the address
    width. Each class keeps its own position count: the QFT pair has n(n-1)
    cp, 2n h and 2 floor(n/2) swap, because Aer keeps a cp or swap as one
    position. Each of the n UCRZ tables has its 2**a rz and 2**a cx, an upper
    count because a multiplexor omits a zero Walsh angle. The address diagonal
    has its table and cx, and the PREP pair 2 (2**a - 1) ry and its cx. J and
    the half shift are one X each, and a sign is an X with a - 1 controls
    between two H, each counted with open controls.
    """
    a = counts["prep_register_qubits"]
    signs = len(counts["negative_self_inverse_labels"]) if a else 0
    xs = [_open_x_positions(controls) for controls in counts["pair_swap_controls"]]
    if counts["half_shift_label"] is not None:
        xs.append(_open_x_positions(a))
    if signs:
        xs.extend([_open_x_positions(a-1)]*signs)
    if None in xs:
        return None
    return (counts["qft_pairs"]*(n*(n-1) + 2*n + 2*(n//2))
            + counts["ucrz_multiplexor_gates"]*(counts["ucrz_table_entries_per_gate"] + counts["ucrz_basis_cx_per_gate"])
            + counts["control_diagonal_gates"]*counts["control_diagonal_table_entries"] + counts["control_diagonal_basis_cx"]
            + 2*((1 << a) - 1) + counts["prep_pair_cx"] + sum(xs) + 2*signs)


def _query_memory(base, controls, route):
    """Return the estimates of one query of A/alpha from its encoding's operation classes, or {} when there is no law.

    A CX count is not the unit: a cp or swap is one position on Aer, and a
    Pauli query can hold no CX and still keep its positions. ``plan.detail``
    survives a reload, so selection and loading form the same value.

    - Band: ``_band_query_positions``, uncontrolled.
    - Pauli, uncontrolled: the PREP pair of 2 (2**a - 1) ry and its cx, then one
      native multiplexer per system qubit with a gate, with a table of 2**r
      2x2 matrices on its r support bits, and the coefficient diagonal.
    - Dense: one unitary on m = n + 1 qubits, whose 16*4**m byte matrix each
      occurrence keeps, because lowering copies each operation. With k
      controls the gate is synthesized, and the positions are the bounds of
      the selected route (``_dense_synthesis.gatewise_control_counts``,
      ``controlled_synthesis_gate_census``), with two X per open control.

    A controlled band or Pauli query, a supplied encoding and a controlled RHS
    preparation have no measured law. Their calls are reported as not counted.
    """
    if not isinstance(base, BaseEncoding) or base.selected.record.implementation.name != "encoding.planned":
        return {}
    plan = base.selected._payload
    n, detail = plan.system_qubits, plan.detail
    if plan.implementation == "dense_dilation":
        if not controls:
            return _leaf_memory(1, 16*4**(n+1))
        from nwqlib.subroutines._dense_synthesis import (controlled_synthesis_gate_census, gatewise_control_counts,
                                                         select_dense_control_route)
        positions = (sum(controlled_synthesis_gate_census(n+1+controls).values())
                     if select_dense_control_route(route, controls) == "whole_matrix"
                     else gatewise_control_counts(n+1, controls)[1])
        return _leaf_memory(positions + 2*controls)
    if controls:
        return {}
    if plan.implementation == "banded":
        positions = _band_query_positions(detail["periodic_gate_counts"], n)
        return {} if positions is None else _leaf_memory(positions)
    if plan.implementation in ("pauli_lcu", "multiplexed_pauli"):
        padded = detail["padded_table_size"]
        supports = [r for r, active in zip(detail["effective_control_counts"], detail["nontrivial_tables"], strict=True)
                    if active]
        diagonal = padded - 1 if detail["coefficient_phase_diagonal"] else 0
        return _leaf_memory(2*(padded - 1) + detail["prep_pair_cx"] + len(supports) + diagonal
                            + detail["coefficient_diagonal_cx"], sum(64 << r for r in supports))
    return {}


@dataclass(frozen=True)
class BaseEncoding:
    """Chosen encoding of ``A/alpha``, bound to its exact inputs for circuit construction.

    ``validate`` rejects encoding data whose operator, dense source or SVD no
    longer belongs to the original input of the Plan, so a query circuit is
    never built from data other than those the Plan chose.
    """

    selected: SelectedBlock
    original: object
    encoded: object
    svd: object
    max_bytes: int | None
    max_work: int | None

    def validate(self):
        if self.selected.record.semantics.input != self.encoded.reference:
            raise ValueError("QLS encoding payload differs from its selected actual operator")
        if (
            self.selected.record.implementation.name == "encoding.planned"
            and self.selected._payload.implementation == "dense_dilation"
            and not _same_storage(self.selected._payload.source, self.encoded._data)
        ):
            raise ValueError("QLS dense completion differs from its exact selected input data")
        if self.svd is not None:
            self.svd.require_source(self.original)


def _native_encoding(base):
    """Build the circuit of the base encoding once per Run.

    A dense-dilation encoding planned with the original SVD reuses its
    factors. For a padded system the dummy coordinates get identity
    singular vectors and singular value ``alpha``, which is the exact SVD of the padded
    ``alpha * I`` block, so no padded decomposition is computed.
    """
    base.validate()
    if base.svd is None or base.selected.record.implementation.name == "encoding.native":
        return construct_block_encoding(base.selected, max_bytes=base.max_bytes, max_work=base.max_work)
    from nwqlib.subroutines.block_encoding.core import _dense_dilation_encoding, _admit_dense_input

    selected = base.selected._payload
    if selected.implementation != "dense_dilation":
        return construct_block_encoding(base.selected, max_bytes=base.max_bytes, max_work=base.max_work)
    d, padded = base.original.basis.dimension, base.encoded.basis.dimension
    _admit_dense_input(selected.source, max_bytes=base.max_bytes, max_work=base.max_work,
        construction=True, selected_svd=True)
    # The padded frames built below are two complex p x p identity-extended
    # frames (32 p^2 bytes) and the padded singular values (8 p bytes). The
    # source passed the power-of-two admission, so its dimension is p, and
    # the completion law admitted above (256 p^2 + 32 p bytes) already
    # covers these arrays.
    cache = base.svd
    if d == padded:
        frames = cache.left, cache.singular, cache.right_h
    else:
        left = np.eye(padded, dtype=complex)
        right = np.eye(padded, dtype=complex)
        singular = np.full(padded, selected.alpha)
        left[:d, :d], right[:d, :d], singular[:d] = cache.left, cache.right_h, cache.singular
        frames = left, singular, right
    return _dense_dilation_encoding(
        selected.source,
        requested_implementation=selected.requested_implementation,
        normalization=selected.alpha,
        planned_error_bound=selected.error_bound,
        selected_svd=frames,
    )


@dataclass(frozen=True)
class Query:
    """Data of one query operation of the QLS Program.

    Attributes:
        base: The chosen encoding of ``A/alpha`` or the chosen RHS
            preparation that the operation calls.
        control_count: Number of controls, each with its control value,
            added to that call. The control state and the adjoint flag are
            call arguments.
        route: Dense control route of those controls
            (``qiskit_compat.controlled``), the QLS Method's
            ``dense_control_route`` for a planned dense-dilation encoding and
            ``gatewise`` otherwise.
        max_bytes: The QLS Method's ``max_bytes``, against which the
            construction checks the controlled synthesis of a supplied
            circuit before it starts.
    """

    base: BaseEncoding | SelectedBlock
    control_count: int
    route: str
    max_bytes: int | None


def _query_circuit(block, arguments, method_context):
    """Build the circuit of the bound base encoding with its controls, control values and adjoint flag."""
    from qiskit import QuantumCircuit
    from nwqlib.subroutines.qiskit_compat import controlled, inverse_realized_gate

    payload = block._payload
    arguments = dict(arguments)
    if set(arguments) != {"adjoint", "control_state"}:
        raise ValueError("QLS query requires its actual adjoint/control-state arguments")
    if isinstance(payload.base, BaseEncoding):
        payload.base.validate()
        base_id = payload.base.selected.record.content_id
    else:
        base_id = payload.base.record.content_id
    if block.record.choice != base_id:
        raise ValueError("QLS native query differs from its exact base selection")
    selected = payload.base.selected if isinstance(payload.base, BaseEncoding) else payload.base
    expected_width = (
        sum(port.width for port in selected.record.signature.quantum) + payload.control_count
    )
    if (
        sum(port.width for port in block.record.signature.quantum) != expected_width
        or block.record.semantics.base_semantics != selected.record.semantics
    ):
        raise ValueError("QLS native query differs from its base semantic contract or ports")
    state, adjoint = arguments["control_state"], arguments["adjoint"]
    if (
        type(adjoint) is not int
        or adjoint not in (0, 1)
        or type(state) is not int
        or not 0 <= state < 1 << payload.control_count
    ):
        raise ValueError("QLS query has invalid valued controls or adjoint flag")
    # Cache the realized base gate once per run, then derive its inverse
    # without repeating base synthesis or discarding its controlled phase.
    context = method_context(dict)
    gates = context.setdefault("qls_base_gates", {})
    if base_id not in gates:
        if isinstance(payload.base, BaseEncoding):
            circuit = _native_encoding(payload.base).circuit
        else:
            circuit = payload.base._constructor(payload.base, {}, method_context)
        gates[base_id] = circuit.to_gate()
    gate = gates[base_id]
    if adjoint:
        native_ucg = payload.control_count == 0
        key = (base_id, "adjoint", native_ucg)
        if key not in gates:
            gates[key] = inverse_realized_gate(gate, native_ucg=native_ucg)
        gate = gates[key]
    if payload.control_count:
        if selected.record.implementation.name in ("encoding.native", "preparation.supplied"):
            from nwqlib.subroutines._dense_synthesis import admit_dense_syntheses
            from nwqlib.subroutines.qiskit_compat import dense_gatewise_charges
            # Planning counted only the definitions that the supplied circuit had
            # built (host_planning._admit_query_synthesis), so this gate's
            # syntheses are checked here before any of them starts.
            widths, counts, _ = dense_gatewise_charges(gate, payload.control_count)
            admit_dense_syntheses(widths, controls=(counts,), max_work=None, max_bytes=payload.max_bytes,
                                  operation="QLS controlled supplied query synthesis")
        gate = controlled(gate, payload.control_count, ctrl_state=state, route=payload.route)
    circuit = QuantumCircuit(gate.num_qubits)
    circuit.append(gate, range(gate.num_qubits))
    return circuit


def _gate_circuit(block, arguments, method_context):
    """Build one elementary gate as a circuit on its qubits, controls first.

    The block data ``block._payload`` is ``(kind, control_count, control_state)``. ``kind`` is
    ``x``, ``h``, ``z``, ``ry``, ``rz`` or ``global_phase``. Rotations and
    the global phase take their angle from the call's ``angle`` argument.
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import HGate, XGate, ZGate, RYGate, RZGate
    from nwqlib.subroutines.qiskit_compat import controlled

    kind, controls, values = block._payload
    arguments = dict(arguments)
    width = len(block.record.signature.quantum)
    circuit = QuantumCircuit(width)
    if kind == "global_phase":
        if set(arguments) != {"angle"}:
            raise ValueError("QLS global phase requires its selected angle")
        circuit.global_phase = arguments["angle"]
        return circuit
    if kind in {"ry", "rz"}:
        if set(arguments) != {"angle"}:
            raise ValueError("QLS controlled rotation requires its selected angle")
        gate = (RYGate if kind == "ry" else RZGate)(arguments["angle"])
    else:
        if arguments:
            raise ValueError("fixed QLS primitive has no scalar arguments")
        gate = {"x": XGate, "h": HGate, "z": ZGate}[kind]()
    if controls:
        gate = controlled(gate, controls, ctrl_state=values)
    circuit.append(gate, range(width))
    return circuit


def _primitive_cx_law(kind, control_count):
    """Return ``(cx, exact)`` for one elementary gate, or ``None`` when no CX formula applies.

    ``cx`` is the CX count of the gate and ``exact`` tells whether it is
    the gate's exact count or an estimate. An uncontrolled primitive is
    a one-qubit gate or a global phase and uses no CX. A singly controlled
    X is exactly one CX. A multi-controlled X with ``2 <= k <= 64`` controls
    takes the CX count of Qiskit 2.6.0's synthesis of that gate from
    ``MCX_CX_BY_CONTROLS``, recorded as an estimate because another
    Qiskit version can synthesize it differently. A larger k, and controlled
    H, Z, RY, RZ and global phase, have no CX formula here, so a CX total
    that includes one is reported as unknown.
    """
    if not control_count:
        return 0, True
    if kind != "x":
        return None
    if control_count == 1:
        return 1, True
    if control_count > len(MCX_CX_BY_CONTROLS):
        return None
    return MCX_CX_BY_CONTROLS[control_count - 1], False


def _leaf(
    name,
    *,
    basis,
    reference,
    width,
    kind,
    payload,
    constructor,
    parameters=(),
    decomposition=None,
    laws=(),
    cost_parameters=(),
    choice=None,
    base_semantics=None,
    construction_work=None,
    memory=(),
    calls=(),
):
    """Bind one QLS operation with its qubit order, phase convention and cost data with their scope.

    ``memory`` holds its ``SelectedBlock.bind`` estimates (``_leaf_memory``).
    ``calls`` makes a composite operation from ``(child block,
    StructuredCall)`` pairs, whose memory is that of the child calls.
    """
    source = Source(
        name="qls." + kind,
        version="2",
        domain="actual selected QLS native operation",
        reference="nwqlib.algorithms.qls.quantum; actual ports/arguments are in the shared Program",
    )
    signature = BlockSignature(
        name=name,
        target=source,
        quantum=tuple(QuantumPort(name=f"q{i}", width=1) for i in range(width)),
        parameters=parameters,
    )
    record = SelectedDefinition(
        signature=signature,
        implementation=source,
        semantics=BlockSemantics(
            kind="unknown" if base_semantics is None else "unitary_transform",
            input=reference,
            basis=basis,
            base_semantics=base_semantics,
            relation="actual selected " + kind,
            input_projector="selected valued controls in actual port order",
            output_projector="same control values; selected target action",
            success="unitary operation before solution readout",
            workspace=0,
            restoration="no unreported work qubits",
            epsilon=None,
            approximation_metric="native unitary action",
            approximation_evidence="native arithmetic error unknown",
            inverse_legal=False,
            control_legal=False,
            phase="global phase and its inverse sign stay in the controlled action",
        ),
        choice=name if choice is None else choice,
        decomposition=decomposition,
        cost_law=None,
        cost_parameters=cost_parameters,
        resource_laws=laws,
        cost_context="selected native operation; hardware routing and SDK workspace unknown",
        construction_work=max(1, width) * 16 if construction_work is None else construction_work,
        calls=tuple(call for _, call in calls),
    )
    return SelectedBlock.bind(record, payload=payload, constructor=constructor,
                              calls=tuple(block for block, _ in calls), **dict(memory))


def _query_leaf(base, *, kind, controls, basis, max_bytes, route="gatewise"):
    """Create a parameterized base query and reuse only the per-query resource evidence that applies to it.

    Only an uncontrolled query of the encoding of ``A/alpha`` carries a CX
    formula. It is the planned family's ``block_encoding_per_query_cx``, or
    the uncontrolled, non-adjoint CX formula recorded by a supplied encoding
    circuit, and the adjoint query has the same gate count. Controlled
    queries and RHS-preparation queries carry no CX formula, because NWQLib
    has no model of their controlled synthesis.
    """
    selected = base.selected if isinstance(base, BaseEncoding) else base
    width = sum(port.width for port in selected.record.signature.quantum) + controls
    name = f"{kind}_query_c{controls}"
    parameters = (
        Parameter(name="adjoint", domain="integer", lower=0, upper=1),
        Parameter(name="control_state", domain="integer", lower=0, upper=(1 << controls) - 1),
    )
    laws = ()
    if isinstance(base, BaseEncoding) and not controls:
        from nwqlib.backends.resources import block_encoding_per_query_cx

        plan = selected._payload
        child = next(
            (
                law
                for law in selected.record.resource_laws
                if law.metric == "cx"
                and law.basis == "cx"
                and not law.controlled
                and not law.adjoint
            ),
            None,
        )
        query = (
            block_encoding_per_query_cx(
                plan.detail, implementation=plan.implementation, system_qubits=plan.system_qubits
            )
            if selected.record.implementation.name == "encoding.planned"
            else None
            if child is None
            else child.value.value
        )
        if query is not None:
            laws = (
                ResourceLaw(
                    metric="cx",
                    basis="cx",
                    value=Float64(value=float(query)),
                    interpretation="estimate",
                    unbound_parameters=("adjoint", "control_state"),
                    evidence=Evidence(kind="numerical_estimate", source=METHOD)
                    if child is None
                    else child.evidence,
                    assumptions=(
                        "existing selected family per-query synthesis model; inverse has the same inventory",
                    )
                    + (() if child is None else child.assumptions),
                ),
            )
    return _leaf(
        name,
        basis=basis,
        reference=selected.record.semantics.input,
        width=width,
        kind=kind + "_query",
        payload=Query(base, controls, route, max_bytes),
        constructor=_query_circuit,
        parameters=parameters,
        laws=laws,
        choice=selected.record.content_id,
        base_semantics=selected.record.semantics,
        construction_work=selected.record.construction_work,
        memory=_query_memory(base, controls, route),
    )


# The phase synthesis that QLS uses, named in each recipe and phase record.
# Its version changes when the phases it returns for a target can change.
PHASE_SOLVER = Source(
    name="qsp.wx_phases",
    version="1",
    domain="real definite-parity Wx phases of a fixed target by inverse nonlinear Fourier transform with FFT doubling",
    reference="nwqlib.subroutines.qsp.phases.solve_wx_qsp_phases",
)
PHASE_CONVENTION = (
    "Wx phases phi_0..phi_d in reflection form (subroutines.qsp.phases.wx_phases_to_reflection): projector J_j "
    "applies RZ(2 phi_j') to the signal qubit, phi_j' = phi_j - pi/4 at both ends and phi_j - pi/2 inside, "
    "with global phase d pi/2"
)
# The prefix of a phase record identity, which a preparation record names as evidence.
_PHASE_IDENTITY = "qls-phases-"


def effective_degree(polynomial):
    """Return d, the index of the last exactly nonzero coefficient of the synthesis target ``P/s``, 0 for the zero polynomial.

    ``solve_wx_qsp_phases`` drops exactly zero trailing coefficients of the
    same binary64 quotients ``c_j / s`` (``phases._prepare_wx_problem``) and
    returns d + 1 phases, so the pass that planning counts has the d queries
    and d + 1 projector phases that synthesis gives. The polynomial's parity
    rule makes its coefficients of the other parity exactly zero, so d has the
    polynomial's parity.
    """
    coefficients, rescale = polynomial.coefficients, polynomial.rescale
    return next((index for index in range(len(coefficients) - 1, -1, -1) if coefficients[index] / rescale != 0), 0)


@dataclass(frozen=True)
class PhasePass:
    """Data of the composite QLS phase pass: its recipe and its child calls around the phase rotations.

    Attributes:
        recipe: The Plan's `QLSPhaseRecipe`.
        polynomial: The Plan's polynomial, whose coefficients divided by its
            rescale are the synthesis target.
        max_bytes: The QLS Method's ``max_bytes``, the memory limit of the
            synthesis.
        conditioning: ``(polynomial_kappa, sigma_min, sigma_max, dimension)``
            for the conditioning note of a refused synthesis.
        head: Calls before the first projector: the pair H, the global phase
            and, for odd degree, the pair Z.
        projector: Calls of one projector phase J_j, the rotation with
            arguments None, which ``_phase_pass_calls`` binds to its angle.
        forward: Calls of the forward query, before each odd-indexed J.
        backward: Calls of the adjoint query, before each even-indexed J.
        tail: The closing pair H.

    Each call is ``(index, arguments, qubits)`` as ``SelectedBlock.bind``
    describes for a composite constructor, and a part that never runs, the
    queries of degree zero, is empty.
    """

    recipe: object
    polynomial: object
    max_bytes: int | None
    conditioning: tuple
    head: tuple
    projector: tuple
    forward: tuple
    backward: tuple
    tail: tuple


def _phase_pass_calls(block, arguments, method_context):
    """Yield the child calls of the phase pass in circuit order, with the phases of this Run.

    The phases come from ``_phase_record``, which synthesizes them only when
    the Run holds none for this recipe. Projector J_j rotates by ``2 phi_j'``
    with ``phi_j'`` the reflection-form phase (``wx_phases_to_reflection``).
    The global phase in ``head`` is the conversion's ``d pi/2``, which
    planning fixed from the same degree.
    """
    from nwqlib.subroutines.qsp.phases import wx_phases_to_reflection

    if arguments:
        raise ValueError("the QLS phase pass takes no arguments")
    payload = block._payload
    phases, global_phase = wx_phases_to_reflection(_phase_record(payload, method_context).phases)
    if len(phases) != payload.recipe.degree + 1 or global_phase != payload.recipe.degree * np.pi / 2:
        raise ValueError("QLS phases differ in number from the pass that the Plan counted")
    yield from payload.head
    for index, phase in enumerate(phases):
        if index:
            yield from payload.forward if index % 2 else payload.backward
        for child, values, qubits in payload.projector:
            yield child, (("angle", 2 * float(phase)),) if values is None else values, qubits
    yield from payload.tail


def _phase_record(payload, method_context):
    """Return the Run's phase record of this pass's recipe, synthesizing it only when the Run has committed none.

    In a Run a new record commits with the preparation record of the circuit
    that first uses it, before any submission. The method context indexes
    the records under ``qls_phases``, keyed by the recipe's content hash, so
    every preparation of a Run, and a reopened Run, reuses one synthesis.
    When the index has no entry, the record the Run committed is read again
    (``_committed_phase_record``) before anything is synthesized. A
    standalone circuit construction keeps its record only until it returns.
    A failed synthesis raises and leaves no entry. The record's identity is
    reported as evidence of the construction, so each preparation record
    names the phases of its circuit.
    """
    context = method_context(dict)
    records = context.setdefault("qls_phases", {})
    recipe_id = payload.recipe.content_id
    record = records.get(recipe_id)
    if record is None:
        record = _committed_phase_record(payload.recipe, method_context) or _synthesize_phases(payload)
        records[recipe_id] = record
    method_context.report_evidence(record.identity)
    return record


def _committed_phase_record(recipe, method_context):
    """Return the record of ``recipe`` that the Run committed, or None when it may synthesize one.

    One Result combines only observations of circuits with the same phases
    (``_phase_evidence``), so once a committed preparation record names
    phases, every later circuit of the Run must use that record. It is read
    from the Method data that the Run last committed, which keeps its
    identity and makes no synthesis. When no committed preparation record
    names phases, nothing yet depends on them: a readable committed record of
    this recipe is reused, and otherwise the caller synthesizes. When the
    named record cannot be read again, because the Run has no folder, or its
    folder lacks the record or cannot be read, the preparation is refused
    before its circuit exists. The Run's earlier preparations, submissions
    and data are kept. A new synthesis would give different angles under a
    new identity, so the Run could not combine its observations.
    """
    saved, files, evidence = method_context.committed()
    named = {identity for identity in evidence if identity.startswith(_PHASE_IDENTITY)}
    record = cause = None
    if saved is not None:
        try:
            record = _saved_phase_records(saved["phases"], files).get(recipe.content_id)
        except (OSError, EOFError, ValueError) as error:
            cause = error
    if not named or (record is not None and named == {record.identity}):
        return record
    found = ("the Run has no folder that keeps it" if saved is None
             else "the Run's folder cannot be read" if cause is not None
             else "the Run's folder does not hold it" if record is None
             else f"the Run's folder holds the record {record.identity} instead")
    raise ValueError(
        f"this Run's preparation records name the QLS phase record {', '.join(sorted(named))}, and {found}. "
        "Its later circuits must use the same phases as those already prepared, so the Run synthesizes no "
        "others. Its earlier preparations, submissions and data are kept. Reopen the Run with nwqlib.load_run "
        "from a complete copy of its folder, or plan again and start a new Run.") from cause


def _saved_phase_records(entries, files):
    """Return ``{recipe content hash: QLSPhaseRecord}`` from the phase entries of ``QLS.save_run_context``.

    The phases are mapped read-only from their NPY file, which is registered
    with the folder when it is read. A file that is not a float64 vector
    raises ``ValueError``.
    """
    records = {}
    for item in entries:
        array = files.read_array(item["phases"])
        if array.dtype != np.float64 or array.ndim != 1:
            raise ValueError("saved QLS phases must be a float64 vector")
        records[item["recipe_id"]] = QLSPhaseRecord(
            identity=item["identity"], recipe_id=item["recipe_id"], phases=array, residual=item["residual"],
            fft_lengths=tuple(item["fft_lengths"]), residuals=tuple(item["residuals"]),
            solver=Source.model_validate(item["solver"]),
            environment=tuple(Source.model_validate(source) for source in item["environment"]))
    return records


def _synthesize_phases(payload):
    """Synthesize the Wx phases of the pass's recipe and return their `QLSPhaseRecord`.

    The canonical Wx synthesis implements ``Re U_00 = polynomial / rescale``
    within the recipe's target (`_phase_tolerance`), its arrays checked
    against the Method's ``max_bytes``. A refusal keeps the solver's error
    class, which separates a stop by the memory limit (a
    ``ResourceLimitError``) from one by its arithmetic rule, and its
    evidence, and adds the conditioning of the Plan and the remedy.
    """
    from importlib.metadata import version
    from uuid import uuid4
    from .host_planning import conditioning_note
    from nwqlib.subroutines.qsp.phases import _QSPPhaseConvergenceError, solve_wx_qsp_phases

    recipe, polynomial = payload.recipe, payload.polynomial
    try:
        phase = solve_wx_qsp_phases(
            tuple(c / polynomial.rescale for c in polynomial.coefficients),
            residual_tolerance=recipe.tolerance, max_bytes=payload.max_bytes)
    except _QSPPhaseConvergenceError as error:
        raise type(error)(
            f"QLS phase synthesis of degree {recipe.degree} did not meet its target: {error}. "
            "QLS(phase_tol=...) chooses another target, and its documentation gives the effect on the "
            f"error. {conditioning_note(*payload.conditioning)}", evidence=error.evidence) from error
    if phase.degree != recipe.degree:
        raise ValueError("QLS phase synthesis returned another degree than its recipe")
    phases = np.array(phase.phases, dtype=np.float64)
    phases.flags.writeable = False
    return QLSPhaseRecord(
        identity=_PHASE_IDENTITY + str(uuid4()), recipe_id=recipe.content_id, phases=phases,
        residual=phase.residual_sup_bound, fft_lengths=phase.evidence.fft_lengths,
        residuals=phase.evidence.residuals, solver=PHASE_SOLVER,
        environment=tuple(Source(name=name, version=version(name), domain="phase synthesis process software",
                                 reference="importlib.metadata.version") for name in ("numpy", "scipy")))


def _observable_terms(problem, output, *, max_bytes):
    """Return the observable of a scalar output as real Pauli terms ``((label, c), ...)``.

    Vector and sample outputs return ``()``. Finite Pauli input is used as
    given. A dense observable ``O`` is embedded as ``P O P`` in the padded
    coordinate register, where ``P`` projects onto the original
    coordinates, and decomposed by the Pauli block transform
    ``pauli_coefficients``, which omits only exact zeros. The readout
    evaluates these terms on the coordinate qubits. A Hermitian
    observable has real Pauli coefficients, so a nonzero imaginary part is
    rejected. Planning uses these rows only for the terms of the exact
    reduction and for the sampled groups. The reconstruction keeps the
    reference or table that ``_observable_fields`` returns.
    """
    if not isinstance(output, (QuadraticForm, NormalizedExpectation)):
        return ()
    operator = output.observable
    if "pauli_terms" in operator.manifest.access:
        rows = operator.pauli_terms().labels(max_bytes=max_bytes)
    else:
        from nwqlib.operators._pauli import pauli_coefficients

        if operator.reference.representation != "dense":
            raise ValueError("quantum QLS observable requires dense or finite Pauli access")
        d = problem.dimension
        padded = 1 << max(1, (d - 1).bit_length())
        # 64 p^2 bytes: the padded complex matrix, the two live levels of the
        # I/X/Y/Z block transform and its half-sum temporaries.
        _check_bytes(64 * padded * padded, max_bytes, "QLS P O P observable conversion")
        matrix = np.zeros((padded, padded), dtype=complex)
        matrix[:d, :d] = operator.dense_array()
        rows = pauli_coefficients(matrix)
    if any(c.imag != 0 for _, c in rows):
        raise ValueError("QLS observable Pauli coefficients must be real")
    return tuple((label, float(c.real)) for label, c in rows)


def _observable_fields(output, terms):
    """Return the reconstruction fields that let analysis rebuild the observable rows.

    A finite Pauli observable is kept by reference (``observable_input``).
    Its packed table stays with the observable input. A dense observable's
    ``pauli_coefficients`` table has distinct labels. Its identity
    coefficient is saved as ``observable_identity``, and its non-identity
    labels with nonzero coefficient, in table order, as
    ``observable_labels``, with their coefficients in a ``FrozenArray``.
    """
    if not isinstance(output, (QuadraticForm, NormalizedExpectation)):
        return {}
    if "pauli_terms" in output.observable.manifest.access:
        return dict(observable_input=output.observable.reference)
    identity = [c for label, c in terms if all(axis == "I" for axis in label)]
    if len(identity) > 1:
        raise ValueError("a dense observable's Pauli table has one identity row")
    kept = [(label, c) for label, c in terms if c != 0 and any(axis != "I" for axis in label)]
    return dict(
        observable_identity=identity[0] if identity else 0.0,
        observable_labels=tuple(label for label, _ in kept),
        observable_coefficients=np.array([c for _, c in kept], dtype=np.float64),
    )


def _canonical_terms(terms, width):
    """Return the observable rows in the form the reduction uses, with the summed identity first and then the nonzero non-identity rows in table order.

    Planning and the rebuild of the saved observable both use this one
    form, so the reduction parameters of a Plan and of its reloaded copy
    agree.
    """
    identity = sum(c for label, c in terms if all(axis == "I" for axis in label))
    head = [("I" * width, float(identity))] if identity != 0 else []
    return tuple(head + [(label, float(c)) for label, c in terms
                         if c != 0 and any(axis != "I" for axis in label)])


def _stored_terms(rec, output, *, max_bytes):
    """Return the canonical rows of the saved scalar observable, without a new decomposition.

    A Pauli observable is read from its referenced packed table (one
    ``labels()`` expansion) and a dense observable from its saved identity
    coefficient, labels and coefficients. NormSquared and non-scalar outputs
    have no rows.
    """
    if not isinstance(output, (QuadraticForm, NormalizedExpectation)):
        return ()
    width = len(rec.coordinates)
    if rec.observable_input is None:
        coefficients = () if rec.observable_coefficients is None else rec.observable_coefficients.array.tolist()
        return _canonical_terms(
            (("I" * width, rec.observable_identity), *zip(rec.observable_labels, coefficients, strict=True)), width)
    operator = output.observable
    if operator.reference != rec.observable_input:
        raise ValueError("QLS observable differs from its selected reference")
    rows = operator.pauli_terms().labels(max_bytes=max_bytes)
    if any(c.imag != 0 for _, c in rows):
        raise ValueError("QLS observable Pauli coefficients must be real")
    return _canonical_terms(tuple((label, c.real) for label, c in rows), width)


def _readout(method, output, terms, rec, *, shots):
    """Choose the QLS readout settings and count the qubit-wise commuting (QWC) grouping against ``max_work``.

    Returns ``(settings, groups, comparisons)``. A vector output reads its
    amplitudes and Samples one counts setting. With ``shots=None`` a scalar
    output has one exact ``projected_moments`` reduction. With shots,
    NormSquared measures its physical mass. A Pauli observable measures one
    counts setting per first-fit qubit-wise commuting group of its nonzero
    non-identity labels, whose label is the group's accumulated basis. A
    padded normalized output adds the computational-basis ``physical_mass``
    setting unless a group basis without X or Y already measures every
    coordinate in the computational basis, in which case that group
    supplies the physical-prefix mass. An observable without non-identity
    terms has one identity group for its selected shots. ``groups`` lists
    each group setting's member labels. The grouping comparisons are
    checked tile by tile against ``max_work``, which QLS applies to each
    planning phase, such as the polynomial fit and the encoding
    construction, separately. ``comparisons`` is the number of comparisons
    evaluated.
    """
    identity = "I" * len(rec.coordinates) or "I"
    projection = rec.original_dimension != 1 << len(rec.coordinates)
    if isinstance(output, (Solution, StateVector, Samples)):
        return (ReadoutSetting(name="setting_0", label=identity),), (), 0
    if shots is None:
        return (ReadoutSetting(name=PROJECTED_MOMENTS, label=identity),), (), 0
    if isinstance(output, NormSquared):
        return (ReadoutSetting(name="physical_mass", label=identity, physical_projection=projection),), (), 0
    groups, bases, comparisons = qwc_groups(
        terms, len(rec.coordinates), max_comparisons=method.max_work, max_bytes=method.max_bytes,
        limit_name="QLS.max_work")
    if not groups:
        groups, bases = ((),), (identity,)
    settings = tuple(ReadoutSetting(name=f"group_{index}", label=basis) for index, basis in enumerate(bases))
    if (isinstance(output, NormalizedExpectation) and projection
            and all(set(basis) & set("XY") for basis in bases)):
        settings += (ReadoutSetting(name="physical_mass", label=identity, physical_projection=True),)
    return settings, groups, comparisons


def _layout(rec, solver):
    """Return the circuit width, coordinate qubits and readout conditions.

    Wire order: 0 is the real-pass pair qubit, 1 the QSP signal qubit, then
    the encoding ancillas (and, for shortcuts, the ``A_t`` flag and the
    ``Q_b'`` flag), then the original coordinate qubits, then the dilation
    coordinate of a non-Hermitian inverse, the Dalzell augmented coordinate
    and the ``G_t`` dilation qubit when present. Algorithm success requires
    the pair, signal and every ancilla at zero, the augmented coordinate at
    zero (Dalzell arXiv:2406.12086v2, Algorithm 1 step 3), and the ``G_t``
    dilation qubit at one. The physical slice of a non-Hermitian inverse
    also requires its dilation coordinate at one, the lower half that holds
    the solution.
    """
    inverse = solver == "qsvt_inverse"
    native = (rec.padded_dimension - 1).bit_length()
    system = native + int(rec.embedding != "none")
    ancillas = rec.encoding_ancillas + (0 if inverse else 2)
    offset = ancillas + 2
    width = offset + system + (0 if inverse else 1 + int(solver == "shortcut_dilation"))
    success = tuple((bit, 0) for bit in range(offset))
    if not inverse:
        success += ((offset + system, 0),)
        if solver == "shortcut_dilation":
            success += ((width - 1, 1),)
    conditions = ((offset + system - 1, 1),) if rec.embedding != "none" else ()
    return dict(
        width=width,
        coordinates=tuple(range(offset, offset + native)),
        success=success,
        conditions=conditions,
    )


def _counts_bits(rec, setting):
    """Return the qubits measured into a setting's compact classical prefix.

    Success and condition bits come first in their declared order. A group
    then measures the coordinates in its basis support, in coordinate order.
    Samples, physical_mass and the first computational-basis group of padded
    input measure every coordinate. That group supplies the physical-prefix
    mass.
    First-fit QWC grouping has at most one group with an I/Z-only basis.
    The Program declares the largest such prefix once. Bits beyond this
    setting's prefix stay at their initial classical zero value.
    """
    selectors = tuple(bit for bit, _ in rec.success + rec.conditions)
    padded = rec.original_dimension != 1 << len(rec.coordinates)
    full = (setting.name in {"setting_0", "physical_mass"}
            or (padded and not set(setting.label) & set("XY")))
    coordinates = (rec.coordinates if full else tuple(
        bit for bit, axis in zip(rec.coordinates, reversed(setting.label), strict=True)
        if axis != "I"))
    return selectors + tuple(coordinates)


def _counts_width(rec):
    """Width of the shared classical layout, the largest measured prefix."""
    return max(len(_counts_bits(rec, setting)) for setting in rec.settings)


def _counts_program_bytes(rec):
    """Return the extra byte allowance of the Program for distinct measurement maps.

    A 1024-byte allowance per record covers each distinct Measure, each
    layout Sequence and each reference to a sub-operation. The existing Program
    allowance already covers its shared classical declarations and wires.
    This is a CPython record allowance, not a process RSS bound.
    """
    layouts = set(_counts_bits(rec, setting) for setting in rec.settings)
    pairs = set(pair for observed in layouts for pair in enumerate(observed))
    return 1024 * (len(pairs) + len(layouts) + sum(map(len, layouts)))


def _program(method, problem, output, shots, rec, base, preparation, terms=None):
    """Build the one QLS Program and return ``(construction, experiments, blocks)``.

    The body prepares the input (``b`` for the inverse, ``|e_n>`` and the
    dilation basis state for the shortcuts), applies the real-part QSVT
    pass with the chosen reflection-convention phases, and ends with the
    readout. Every sub-operation is a named call with explicit qubits and
    arguments, so resource summation, inspection, circuit construction and
    the comparison of saved archives all read the same Program. The wire map is in ``_layout``.
    The QSVT pass is one composite call (``qsvt_phase_pass``) whose record
    counts the calls of its child blocks for the recipe's degree, so the
    Program needs no phase. Its constructor (``_phase_pass_calls``) emits
    the calls in circuit order with the Run's phases.

    With ``shots=None``, a scalar observable is evaluated from one
    simulation of the circuit without measurement. The readout fixes the
    method's success and physical-condition bits and excludes dummy
    coordinates. A Pauli observable with L terms then needs O(LN) classical
    work on the N-coordinate encoded system. The normalized expectation
    divides the projected quadratic moment by the physical-slice mass. A
    physical quadratic form also applies the method's recovery scale.
    Exact readout has no finite-shot error, while circuit, observable-action
    and normalization rounding remain separate error contributions.
    Normalized outputs are unavailable at zero physical mass. That one
    experiment is the circuit without measurement or parity networks, with
    one ``projected_moments`` reduction at its end, whose parameters fix
    the success bits, condition bits, coordinate order, original dimension
    and observable rows (``terms``, or the saved observable when None).

    Sampled observable readout groups qubit-wise-commuting Pauli terms into
    shared local bases. ``shots`` is the number of shots per group. Terms in
    a group share outcomes, so uncertainty calculations use the weighted
    group outcome and its covariance. Grouping reduces the
    number of settings. Its variance at fixed total shots depends on the
    state, coefficients and allocation. A padded normalized output also
    measures its physical-coordinate mass in the computational basis. QLS
    checks each tile of QWC comparisons against ``max_work``, which limits
    each QLS planning phase separately, and separately checks the grouping
    arrays and the Program data. The shared circuit before measurement is
    stored once. Each group setting rotates X coordinates by H and Y
    coordinates by S† then H, with one single-qubit operation per coordinate
    and axis shared by all groups and no parity network, and measures its
    support and its selector bits into a compact prefix of one shared
    classical layout. Samples, physical_mass and the computational-basis
    group that supplies the physical-coordinate mass of a padded system
    measure all coordinates. Unmeasured trailing bits stay at their initial
    zero value.
    """
    from nwqlib.amplitudes import AmplitudeReadout
    from .method import _array_output

    definitions, expressions, blocks = {}, {}, {}
    basis, reference = base.encoded.basis, problem.A.reference
    a = rec.encoding_ancillas
    n = (rec.padded_dimension - 1).bit_length()
    offset = rec.coordinates[0]
    original_ancillas = tuple(range(2, 2 + a))
    original_system = rec.coordinates
    encoded_bits = original_ancillas + original_system
    pair, signal = 0, 1
    ancillas = tuple(range(2, offset))
    embedding = offset + n if rec.embedding != "none" else None
    system = original_system + (() if embedding is None else (embedding,))
    augment = offset + len(system) if method.solver != "qsvt_inverse" else None
    dilation = rec.width - 1 if method.solver == "shortcut_dilation" else None

    # The helpers below record Program nodes in first-definition order, which
    # fixes the Program's content identity. Reordering calls changes that
    # identity and makes archived Plans fail their load-time comparison.

    def define(name, node):
        """Record ``node`` under ``name``. A name can never denote two different nodes."""
        if name in definitions and definitions[name] != node:
            raise ValueError("QLS definition name reused for a different selected operation")
        definitions[name] = node
        return name

    def sequence(name, children):
        """Define a named ``Sequence`` of already defined children."""
        return define(name, Sequence(children=tuple(children)))

    def expression(name, value):
        """Define a named constant argument (int, or float stored as ``Float64``)."""
        node = Constant(value=value if type(value) is int else Float64(value=float(value)))
        if name in expressions and expressions[name] != node:
            raise ValueError("QLS parameter expression changed under a selected name")
        expressions[name] = node
        return ExprRef(expression=name)

    def call(name, block, bits, arguments=()):
        """Define a call of ``block`` on wires ``bits`` in its port order, controls first.

        Each scalar argument becomes the constant expression ``{name}_{key}``.
        """
        if len(bits) != len(block.record.signature.quantum):
            raise ValueError("QLS call ports differ from the actual selected register width")
        blocks[block.record.signature.name] = block
        return define(
            name,
            BlockCall(
                signature=block.record.signature.name,
                ports=tuple(
                    PortMap(port=port.name, wire=f"bit_{bit}")
                    for port, bit in zip(block.record.signature.quantum, bits, strict=True)
                ),
                arguments=tuple(
                    Argument(parameter=key, value=expression(name + "_" + key, value))
                    for key, value in arguments
                ),
            ),
        )

    gate_blocks = {}

    # The phase pass is one composite call whose child calls are not Program
    # nodes. The helpers below describe each child call as ``(block,
    # arguments, wires)``, with the wires of the whole circuit, which are
    # also the composite's qubit positions. ``gate`` and ``call`` make the
    # Program calls of the preparation and the readout.

    def gate_call(kind, target, *, controls=(), angle=None, definition_bytes=None):
        """Return the ``(block, arguments, wires)`` of an elementary gate ``kind`` on ``target`` with controls.

        ``controls`` is a tuple of ``(wire, value)`` pairs, and the control
        state packs value ``i`` into bit ``i``. One operation is created per
        ``(kind, control count, control state)``, so each distinct gate is
        selected once, and ``angle`` is bound per call. The operation
        carries the CX formula of ``_primitive_cx_law``. ``definition_bytes``,
        given by the operation's first caller, replaces the definition
        estimate of its measured positions.
        """
        values = sum(value << i for i, (_, value) in enumerate(controls))
        key = kind, len(controls), values
        if key not in gate_blocks:
            width = len(controls) + len(target)
            parameters = (Parameter(name="angle", domain="real"),) if angle is not None else ()
            decomposition = (
                (Primitive(gate=kind, qubits=(0,)),)
                if kind in {"x", "h", "z"} and not controls
                else None
            )
            costs = (
                Binding(parameter="control_count", value=len(controls)),
                Binding(parameter="control_state", value=values),
            )
            laws = ()
            # The CX law belongs to the leaf. The Program supplies how often
            # each leaf is called, including the two pair CNOTs of every
            # projector phase.
            cx_law = _primitive_cx_law(kind, len(controls))
            if cx_law is not None:
                cx, exact = cx_law
                laws = (
                    ResourceLaw(
                        metric="cx",
                        basis="cx",
                        value=cx,
                        interpretation="exact" if exact else "estimate",
                        bindings=costs,
                        unbound_parameters=tuple(parameter.name for parameter in parameters),
                        evidence=Evidence(
                            kind="proved_relation" if exact else "numerical_estimate", source=METHOD
                        ),
                        assumptions=()
                        if exact
                        else (
                            # Stored text, part of Plan content identity.
                            "Qiskit 2.6.0 multi-controlled X synthesis without ancillas, "
                            "lowered to cx,u at optimization level 0 before routing; "
                            "another Qiskit version can differ",
                        ),
                    ),
                )
            gate_blocks[key] = _leaf(
                f"{kind}_c{len(controls)}_v{values}",
                basis=basis,
                reference=reference,
                width=width,
                kind=kind,
                payload=key,
                constructor=_gate_circuit,
                parameters=parameters,
                decomposition=decomposition,
                cost_parameters=costs,
                laws=laws,
                # The measured positions of its controls, with two X around each open one.
                memory=(() if (positions := controlled_gate_positions(kind, len(controls))) is None
                        else dict(_leaf_memory(positions + 2*(len(controls) - values.bit_count())),
                                  **({} if definition_bytes is None else dict(definition_bytes=definition_bytes)))),
            )
        return (gate_blocks[key], () if angle is None else (("angle", float(angle)),),
                tuple(bit for bit, _ in controls) + tuple(target))

    def gate(name, kind, target, *, controls=(), angle=None):
        """Define a Program call of the elementary gate that ``gate_call`` describes."""
        block, arguments, bits = gate_call(kind, target, controls=controls, angle=angle)
        return call(name, block, bits, arguments)

    query_blocks = {}
    # The Method's dense control route applies to a planned dense-dilation
    # encoding. A supplied encoding, whose matrix is not known and which may
    # hold operations without one, and the RHS preparation are controlled
    # gate-wise.
    selected_base = base.selected if isinstance(base, BaseEncoding) else base
    implementation = selected_base.record.implementation
    route = (method.dense_control_route if implementation.domain == "dense_dilation"
             and implementation.name != "encoding.native" else "gatewise")

    def query(kind, bits, *, controls=(), adjoint=False):
        """Return the call of the encoding of ``A/alpha`` (``original_A``) or of the RHS preparation (``rhs``).

        One operation is created per ``(kind, control count)``. The control
        state and the adjoint flag are call arguments.
        """
        key = kind, len(controls)
        if key not in query_blocks:
            query_blocks[key] = _query_leaf(
                base if kind == "original_A" else preparation,
                kind=kind,
                controls=len(controls),
                basis=basis,
                max_bytes=method.max_bytes,
                route=route if kind == "original_A" else "gatewise",
            )
        values = sum(value << i for i, (_, value) in enumerate(controls))
        return (query_blocks[key], (("adjoint", int(adjoint)), ("control_state", values)),
                tuple(bit for bit, _ in controls) + tuple(bits))

    def original_query(*, controls=(), adjoint=False):
        """Query the encoding of ``A/alpha``, or of its Hermitian dilation.

        Without an embedding this is one ``original_A`` call. For the
        dilation of a non-Hermitian inverse, with ``U`` the chosen encoding
        of ``A/alpha``, the calls ``U^dagger`` controlled on the embedding
        qubit at 0, then ``U`` controlled on it at 1, then an X on it give
        ``W = |0><1| (x) U + |1><0| (x) U^dagger``. With the embedding qubit
        as the highest coordinate bit, the block of ``W`` is
        ``[[0, A], [A^dagger, 0]] / alpha``. ``W`` is Hermitian as a full
        unitary, so its adjoint is the same circuit, relative phase included,
        and ``adjoint`` is ignored.
        """
        if embedding is None:
            return [query("original_A", encoded_bits, controls=controls, adjoint=adjoint)]
        return [
            query("original_A", encoded_bits, controls=controls + ((embedding, 0),), adjoint=True),
            query("original_A", encoded_bits, controls=controls + ((embedding, 1),)),
            gate_call("x", (embedding,), controls=controls),
        ]

    def b_prime(*, controls=(), adjoint=False):
        """Prepare ``b' = (b + e_n)/sqrt(2)`` (Dalzell Eq. (9)), or unprepare it.

        H on the augmented coordinate, then ``U_b`` where that coordinate is
        zero. Dalzell arXiv:2406.12086v2, App. A.3 (Fig. 5), uses one extra
        ancilla to label the two branches and a multi-controlled Toffoli to
        uncompute it, because ``e_m`` lies in the same ``s``-qubit register
        as ``b``. Here the augmented coordinate is its own qubit (App. A.6)
        and itself labels the branches. ``e_n`` is the all-zero system state
        with that qubit at one, and ``U_b`` acts only where it is zero, so no
        ancilla is needed.
        """
        h = gate_call("h", (augment,), controls=controls)
        b = query("rhs", original_system, controls=controls + ((augment, 0),), adjoint=adjoint)
        return [b, h] if adjoint else [h, b]

    def complement(*, controls=()):
        """Block-encode ``Q_b' = I - |b'><b'|`` on the ``Q_b'`` flag (wire ``2 + a + 1``).

        The circuit is ``U_b'`` times an X on the flag, controlled on the
        all-zero state of the system and augmented coordinates, times
        ``U_b'^dagger`` (Dalzell arXiv:2406.12086v2, App. A.1, Fig. 3, with
        ``b`` replaced by ``b'`` as in App. A.4). It flips the flag exactly on
        ``|b'>``, so the flag-zero block is ``Q_b'``. The full unitary is
        Hermitian.
        """
        projector = 2 + a + 1
        return [
            *b_prime(controls=controls, adjoint=True),
            gate_call("x", (projector,), controls=controls + tuple((bit, 0) for bit in system + (augment,))),
            *b_prime(controls=controls),
        ]

    def augmented_query(*, controls=(), adjoint=False):
        """Block-encode ``A_t = A/alpha + (1/t)|e_n><e_n|`` (Dalzell Eq. (8)) with the ``A_t`` flag.

        Dalzell's ``A`` is already normalized, which here is ``A/alpha``.
        ``A/alpha`` acts where the augmented coordinate is zero. Where it is
        one, the flag (wire ``2 + a``) is set, and on ``|e_n>`` it is reset
        and rotated by ``RY(2 arccos(1/t))``, whose zero amplitude is
        ``cos(arccos(1/t)) = 1/t`` (Dalzell arXiv:2406.12086v2, App. A.2,
        Fig. 4). Other states of that half keep the flag at one, outside the
        block. In the square case ``e_m = e_n``, so Fig. 4's CNOT series is
        not needed. The adjoint reverses the parts and negates the angle.
        """
        aux = 2 + a
        predicate = tuple((bit, 0) for bit in system) + ((augment, 1),)
        angle = 2 * float(np.arccos(1 / rec.t)) * (-1 if adjoint else 1)
        parts = (
            original_query(controls=controls + ((augment, 0),), adjoint=adjoint),
            [gate_call("x", (aux,), controls=controls + ((augment, 1),))],
            [gate_call("x", (aux,), controls=controls + predicate)],
            [gate_call("ry", (aux,), controls=controls + predicate, angle=angle)],
        )
        return [step for part in (reversed(parts) if adjoint else parts) for step in part]

    def g_query(*, controls=(), adjoint=False):
        """Block-encode ``G_t = Q_b' A_t`` (Dalzell arXiv:2406.12086v2, Eq. (11), App. A.4, Fig. 6), or its adjoint.
        """
        action = augmented_query(controls=controls, adjoint=adjoint)
        projection = complement(controls=controls)
        return projection + action if adjoint else action + projection

    if method.solver == "qsvt_inverse":
        forward = original_query()
        backward = original_query(adjoint=True)
    elif method.solver == "shortcut_native_svp":
        forward = g_query()
        backward = g_query(adjoint=True)
    else:
        # Hermitian dilation of G_t, built like the dilation in original_query.
        # Its block is [[0, G_t], [G_t^dagger, 0]] with the dilation qubit
        # highest, and the body is Hermitian, so it is its own adjoint.
        forward = [
            *g_query(controls=((dilation, 0),), adjoint=True),
            *g_query(controls=((dilation, 1),)),
            gate_call("x", (dilation,)),
        ]
        backward = forward

    if method.solver == "qsvt_inverse":
        blocks[preparation.record.signature.name] = preparation
        prep = call("prepare_rhs", preparation, original_system)
    else:
        # Dalzell arXiv:2406.12086v2, Algorithm 1, step 1: prepare |e_n> by
        # setting the augmented coordinate. With the G_t dilation the start
        # vector lies in the dilation-one half, the lower block of
        # [[0, G_t], [G_t^dagger, 0]].
        children = [gate("prepare_augmented_basis", "x", (augment,))]
        if dilation is not None:
            children.append(gate("prepare_dilation_basis", "x", (dilation,)))
        prep = sequence("prepare_rhs", children)
    # Real-part QSVT pass ([GSLW] arXiv:1806.01838v1, Corollary 18): H on
    # the pair, the global phase d pi/2 of the Wx phases in reflection form,
    # a Z on the pair for odd d, then the projector phases J_0, ..., J_d with
    # the forward query before each odd-indexed J and the adjoint before each
    # even-indexed one, then H on the pair. Each J flips the signal on the
    # all-zero ancillas, conjugates it by the pair CNOT, which flips the
    # sign of the phase on the -Phi branch, rotates it by RZ(2 phi_j) and
    # undoes the conjugation and the flip. This is the circuit of
    # subroutines/qsp/evolution.py::build_real_chebyshev_encoding.
    #
    # The angles phi_j exist only after the first circuit preparation of a
    # Run synthesizes them (_phase_record), so the pass is one composite call
    # (_phase_pass_calls). Its record counts each child call: d + 1 J, with
    # their d + 1 RZ of distinct angles, ceil(d/2) forward and floor(d/2)
    # adjoint queries, the two pair H, the global phase and the odd Z.
    recipe = rec.phase_recipe
    d = recipe.degree
    head = [gate_call("h", (pair,)), gate_call("global_phase", (), angle=d * np.pi / 2)]
    if d % 2:
        head.append(gate_call("z", (pair,)))
    flip = gate_call("x", (signal,), controls=tuple((bit, 0) for bit in ancillas))
    conjugate = gate_call("x", (signal,), controls=((pair, 1),))
    rotation, _, rotation_wires = gate_call("rz", (signal,), angle=0.0, definition_bytes=_PHASE_ROTATION_BYTES)
    # The rotation's angle is the phase of its J, bound when the pass is built.
    projector = [flip, conjugate, (rotation, None, rotation_wires), conjugate, flip]
    tail = [gate_call("h", (pair,))]
    parts = ((head, 1), (projector, d + 1), (forward, (d + 1) // 2), (backward, d // 2), (tail, 1))
    children, indices, counts = [], {}, []
    for steps, multiplicity in parts:
        for block, arguments, _ in steps if multiplicity else ():
            key = block.record.signature.name, arguments
            if key not in indices:
                indices[key] = len(children)
                children.append((block, arguments))
                counts.append(0)
            counts[indices[key]] += multiplicity

    def template(steps, multiplicity):
        """Return the ``(index, arguments, qubits)`` calls of ``steps``, empty when they never run."""
        return tuple((indices[block.record.signature.name, arguments], arguments, wires)
                     for block, arguments, wires in steps) if multiplicity else ()

    phase_pass = _leaf(
        "qsvt_phase_pass",
        basis=basis,
        reference=reference,
        width=rec.width,
        kind="phase_pass",
        payload=PhasePass(
            recipe=recipe, polynomial=rec.polynomial, max_bytes=method.max_bytes,
            conditioning=(rec.polynomial_kappa, rec.sigma_min, rec.sigma_max, problem.dimension),
            **{name: template(steps, multiplicity) for name, (steps, multiplicity) in zip(
                ("head", "projector", "forward", "backward", "tail"), parts, strict=True)}),
        constructor=_phase_pass_calls,
        choice=recipe.content_id,
        # The pass builds no definition of its own. Each child declares its own
        # construction work, which estimates and circuit building count.
        construction_work=0,
        calls=tuple(
            (block, StructuredCall(definition=block.record, count=count, arguments=tuple(
                Binding(parameter=name, value=value if type(value) is int else Float64(value=value))
                for name, value in arguments or ())))
            for (block, arguments), count in zip(children, counts, strict=True)),
    )
    coherent = sequence("solution", (prep, call("qsvt_phase_pass", phase_pass, tuple(range(rec.width)))))
    # Allocation and release are shared. Each distinct measured prefix has
    # one measurement sequence, so each counts body has at most five children.
    allocate = sequence(
        "allocate", tuple(define(f"allocate_{i}", Allocate(wire=f"bit_{i}")) for i in range(rec.width)))
    vector = isinstance(output, (Solution, StateVector))
    classical = ()
    experiments = []
    if shots is None:
        # The coherent body ends the one amplitude or reduction acquisition.
        root = sequence("body_0", (allocate, coherent))
    else:
        release = sequence(
            "release", tuple(define(f"release_{i}", Release(wire=f"bit_{i}")) for i in range(rec.width)))
        classical = tuple(
            ClassicalValue(name=f"readout_{i}", dtype="bits", width=1)
            for i in range(_counts_width(rec))
        )
        measurements = {}
        batches = []
        for index, setting in enumerate(rec.settings):
            observed = _counts_bits(rec, setting)
            measure = measurements.get(observed)
            if measure is None:
                measure = sequence(f"measure_layout_{len(measurements)}", tuple(
                    define(f"measure_{i}_{bit}", Measure(wire=f"bit_{bit}", result=f"readout_{i}"))
                    for i, bit in enumerate(observed)
                ))
                measurements[observed] = measure
            rotations = []
            for bit, axis in enumerate(reversed(setting.label)):
                if axis in "XY":
                    name = f"rotate_{axis.lower()}_{bit}"
                    label = "".join(axis if j == bit else "I" for j in reversed(range(len(setting.label))))
                    block = blocks.get(name) or select_pauli_parity(name, label, basis=basis)
                    rotations.append(call(f"readout_{name}", block, rec.coordinates))
            basis_change = (sequence(f"basis_{index}", rotations),) if rotations else ()
            body = sequence(f"body_{index}", (allocate, coherent, *basis_change, measure, release))
            batch = define(
                f"batch_{index}",
                MeasurementBatch(
                    body=body,
                    settings=(
                        Setting(
                            label=setting.name,
                            metadata=MetadataRef(
                                format=METHOD,
                                data=InputRef(
                                    identity=problem.content_id, representation="scalar", source=METHOD
                                ),
                            ),
                        ),
                    ),
                    repetitions=shots,
                    observation_kind="counts",
                ),
            )
            batches.append(batch)
            experiments.append(
                Experiment(name=setting.name, batch=batch, setting_index=0, readout=ReadoutDetails())
            )
        root = batches[0] if len(batches) == 1 else sequence("settings", batches)
    registers = tuple(
        Register(
            name=f"bit_{i}", width=1, role="system" if i in rec.coordinates else "clean_ancilla"
        )
        for i in range(rec.width)
    )
    program = Program(
        root=root,
        definitions=tuple(Definition(id=name, node=node) for name, node in definitions.items()),
        expressions=tuple(Expression(id=name, value=value) for name, value in expressions.items()),
        registers=registers,
        classical=classical,
        signatures=tuple(block.record.signature for block in blocks.values()),
    )
    construction = SelectedConstruction(
        program=program, selections=tuple(block.record for block in blocks.values())
    )
    if vector:
        observation = ObservationSpec(
            kind="amplitudes",
            amplitudes=AmplitudeReadout(
                construction_id=construction.content_id,
                source=METHOD,
                width=rec.width,
                coordinates=rec.coordinates,
                success=rec.success,
                conditions=rec.conditions,
                output=_array_output(problem, output),
                recovery=rec.recovery,
                keep_masses=True,
            ),
        )
        experiments = [
            Experiment(
                name=rec.settings[0].name, setting=rec.settings[0].name, observation=observation
            )
        ]
    elif shots is None:
        moment = not isinstance(output, NormSquared)
        if terms is None:
            terms = _stored_terms(rec, output, max_bytes=method.max_bytes)
        point = ObservationPoint(
            id="end",
            kind="reduction",
            reducer=PROJECTED_MOMENTS,
            parameters=projected_parameters(
                coordinates=rec.coordinates,
                success=rec.success,
                conditions=rec.conditions,
                dimension=rec.original_dimension,
                terms=terms if moment else (),
                moment=moment,
            ),
        )
        experiments = [
            Experiment(
                name=PROJECTED_MOMENTS,
                setting=PROJECTED_MOMENTS,
                observation=ObservationSpec(kind="trajectory", positions=(point,)),
            )
        ]
    return construction, tuple(experiments), tuple(blocks.values())


def _phase_tolerance(method, polynomial_kappa, rescale):
    """Return the phase residual target of ``method`` for its chosen polynomial.

    An explicit ``phase_tol`` is used as given. A shortcut
    solver otherwise keeps the solver preset, because its ``epsilon_inv`` sets
    the kernel-reflection ``eta`` and the relation below does not apply to it.
    ``qsvt_inverse`` otherwise takes ``max(preset, c epsilon_inv/(k s))`` with
    ``c = QLS_PHASE_RELATIVE_TARGET_SHARE``, k = ``polynomial_kappa`` and s =
    ``rescale``.

    On ``[1/k, 1]``, ``1 <= ||y|| <= k`` for ``y = (A/alpha)^-1 b_hat``. The
    executed polynomial is ``P/s + r`` with ``|r| <= delta``, and recovery
    multiplies by ``k s``, so the relative inverse error is at most
    ``e + k s delta/||y||``, with e the polynomial's own relative residual.
    Where the second argument decides and the residual meets it, the phase
    term is at most ``c epsilon_inv``.

    ``epsilon_inv`` is the polynomial's target, not a total allowance, so no
    share of it is withdrawn from the polynomial and the degree stays. The
    maximum keeps a strict request from gaining a phase obligation stricter
    than the preset, which the Method does not promise and which can exceed
    the solver's numerical floor. Where the preset decides, the plan keeps
    the polynomial, target and control flow of that preset, and the bound
    above has no ``c epsilon_inv`` form. Substituting the numerical checks
    for e and delta gives nominal evidence, because neither has an arithmetic
    enclosure.
    """
    from nwqlib.subroutines.qsp.phases import QSP_SOLVER_RESIDUAL_TOLERANCE

    if method.phase_tol is not None:
        return method.phase_tol
    if method.solver != "qsvt_inverse":
        return QSP_SOLVER_RESIDUAL_TOLERANCE
    return max(QSP_SOLVER_RESIDUAL_TOLERANCE,
               QLS_PHASE_RELATIVE_TARGET_SHARE * method.epsilon_inv / (polynomial_kappa * rescale))


def plan_quantum(
    method, problem, *, output, shots, rng, reconstruction, encoding, encoded_operator, rhs, svd
):
    """Fix the phase recipe of the chosen polynomial and build the matching RHS preparation, query calls and readout.

    The recipe (`QLSPhaseRecipe`) fixes the synthesis target ``polynomial /
    rescale``, its residual target (`_phase_tolerance`) and the number of
    phases. The pass is one composite call whose record counts every child
    call, so resource estimates need no phase. The first circuit
    preparation of a Run synthesizes the phases (``_phase_record``), and
    explicit verification adds their residual to the polynomial allowance.
    Planning makes no synthesis.
    """
    from .method import _error_model

    rec = reconstruction
    rec = rec.revise(**_layout(rec, method.solver))
    # Choose output-specific readout acquisitions on the original physical
    # slice after fixing the algorithm and encoding ancilla layout. The one
    # labels() expansion of a Pauli observable names the reduction terms and
    # the grouping candidates.
    terms = _observable_terms(problem, output, max_bytes=method.max_bytes)
    rows = _canonical_terms(terms, len(rec.coordinates))
    settings, groups, comparisons = _readout(method, output, rows, rec, shots=shots)
    rec = rec.revise(
        settings=settings,
        groups=groups,
        grouping_comparisons=comparisons,
        **_observable_fields(output, terms),
    )
    if shots is not None and _counts_width(rec) > 64:
        raise ApplicabilityError(
            f"sampled QLS readout needs {_counts_width(rec)} classical bits, "
            "more than its 64-bit count decoder supports")
    preparation = select_preparation("rhs", rhs, per_bit=True)
    rec = rec.revise(phase_recipe=QLSPhaseRecipe(
        polynomial_id=rec.polynomial.content_id, degree=effective_degree(rec.polynomial),
        tolerance=_phase_tolerance(method, rec.polynomial_kappa, rec.polynomial.rescale),
        solver=PHASE_SOLVER, convention=PHASE_CONVENTION))
    # 1 KiB per circuit wire and observable term, plus 32 KiB, as an allowance
    # for the Program records that _program builds below, plus the stored
    # group bases and member labels. The phase pass is one call whose record
    # lists each distinct child once, so these records do not grow with the
    # polynomial degree.
    _check_bytes(
        1024 * (rec.width + len(terms) + 32)
        + (_counts_program_bytes(rec) if shots is not None else 0)
        + sum(len(setting.label) for setting in settings)
        + sum(len(label) for group in groups for label in group),
        method.max_bytes,
        "QLS selected body metadata",
    )
    base = BaseEncoding(encoding, problem.A, encoded_operator, svd, method.max_bytes, method.max_work)
    construction, experiments, blocks = _program(
        method, problem, output, shots, rec, base, preparation, terms=rows
    )
    plan = Plan(
        problem=problem,
        method=method,
        output=output,
        execution="quantum",
        shots=shots,
        randomness=rng.snapshot(),
        construction=construction,
        experiments=experiments,
        reconstruction=rec,
        error_model=_error_model(problem, output, "quantum", shots, construction),
        assumptions=(
            "original spectral estimates and native oracle relations are premises, not a total solution error certificate",
        ),
    )
    plan._bind(
        blocks=blocks,
        base=base,
        preparation=preparation,
        encoding=encoding,
        encoded_operator=encoded_operator,
        rhs=rhs,
        svd=svd,
    )
    validate_selection(plan)
    return plan


def _acquisitions(plan, data):
    """Match each planned experiment to its one completed measurement before reduction.

    Every observation chunk must match its Plan, Run, built circuit,
    setting, bindings and a completed trace event, so analysis never
    combines data from another plan or reuses one measurement for two
    settings. The single chunk of the exact reduction matches the readout
    declared in the record of the preparation that produced it, and its
    completed event names that one-point measurement. A counts chunk holds
    the shared layout whose width is the largest measured prefix.
    ``_selection`` checks the zero trailing bits of its setting and maps the
    physical selectors and parity support into that prefix.
    """
    from nwqlib.execution import ObservationView

    validate_selection(plan)
    receipts = {receipt.content_id: receipt for receipt in data.receipts}
    if data.trace.plan_id != plan.content_id or len(data.observations.chunks) != len(
        plan.experiments
    ):
        raise ValueError("QLS requires one actual completed acquisition per selected experiment")
    chunks = {chunk.experiment: chunk for chunk in data.observations.chunks}
    if set(chunks) != {experiment.name for experiment in plan.experiments}:
        raise ValueError("QLS acquisitions differ from the selected settings")
    completed = {}
    for event in data.trace.events:
        if event.status == "completed" and event.execution == "quantum_circuit":
            key = (event.attempt, event.prepared_id, event.observation_id)
            if key in completed:
                raise ValueError("QLS acquisition requires one unique completion event")
            completed[key] = event
    classical_width = _counts_width(plan.reconstruction)
    for experiment in plan.experiments:
        realization = plan.resolve(experiment.name)
        setting, observation = realization.resolved_observation(plan)
        chunk = chunks[experiment.name]
        data.trace.validate_observation(chunk)
        if observation.kind == "trajectory":
            receipt = receipts.get(chunk.prepared_id)
            same = (receipt is not None and receipt.observation == observation
                    and chunk.declares_readout_of(receipt))
            event = completed.get((chunk.attempt, chunk.prepared_id, ObservationView(chunks=(chunk,)).content_id))
        else:
            same = chunk.observation == observation and chunk.population == "unconditional"
            event = completed.get((chunk.attempt, chunk.prepared_id, chunk.content_id))
            if event is not None and event.shots != observation.shots:
                event = None
        if (
            not same
            or chunk.plan_id != plan.content_id
            or chunk.run_id != data.trace.run_id
            or chunk.realization_id != realization.content_id
            or chunk.bindings != realization.bindings
            or chunk.execution != "quantum_circuit"
            or chunk.setting != setting
        ):
            raise ValueError("QLS acquisition differs from its actual selected point")
        if event is None or event.returned_shots != chunk.returned_shots:
            raise ValueError("QLS acquisition differs from its completed population exposure")
        if observation.kind == "counts":
            validate_readout_layout(chunk, observed=tuple(range(classical_width)),
                                    classical=plan.construction.program.classical)
    return chunks


def projected_moments(data, chunk):
    """Return the saved statistics of the exact reduction, checked against the record of the preparation that produced them.

    The circuit width is that of the bound declaration (its coordinates and
    selector bits partition the circuit's qubits), so the amplitude counts
    come from the declaration and not from the saved data.

    The projected reduction routine bounds the masses it forms from saved
    amplitudes with its scaled two-pass error allowance. It uses only the
    record's label for amplitude-derived masses. Mass validation uses the
    resulting error bound of the saved state
    (``PreparedArtifact.saved_state_error``, including the classical phase
    product), or the propagated probability window of the producing record
    (``saved_state_probability_window``) when another assumption remains
    unavailable. The measurement and the reported result use this same pair.
    """
    import json

    receipt = {receipt.content_id: receipt for receipt in data.receipts}.get(chunk.prepared_id)
    if receipt is None or not chunk.declares_readout_of(receipt):
        raise ValueError("QLS exact reduction needs its producing preparation receipt")
    point = receipt.observation.point(chunk.point)
    if point.kind != "reduction" or point.reducer != PROJECTED_MOMENTS:
        raise ValueError("projected statistics require the projected_moments reducer")
    parameters = json.loads(point.parameters)
    width = len(parameters["coordinates"]) + len(parameters["success"]) + len(parameters["conditions"])
    stats = projected_statistics(
        chunk, parameters, width,
        delta=receipt.saved_state_error(PROJECTED_MASS_EXCLUSIONS)[0],
        window=receipt.saved_state_probability_window,
    )
    return QLSProjectedMoments(
        kernel=PROJECTED_KERNEL,
        **stats,
        populations=projected_populations(parameters, width),
        contribution_id=chunk.content_id,
    )


def _exact_outputs(reduction, recovery, output):
    """Form an exact scalar output from its saved reduction pairs.

    Returns ``(scalar_value, numerator, norm_squared, physical_scale,
    unavailable)``. With p the saved physical mass and q the saved moment,
    NormalizedExpectation gives q/p (``pair_ratio``), QuadraticForm
    Gamma² q and NormSquared Gamma² p (``recover_scaled_pair``), each with
    ``norm_squared`` Gamma² p. The physical scale is sqrt(p) composed with
    the recovery Gamma. For p = (m, e) the root is sqrt(m) * 2**(e/2) when
    e is even and sqrt(2m)/2 * 2**((e+1)/2) when e is odd, so Gamma² is
    never formed in binary64. With zero physical mass a normalized quantity
    is unavailable, and a physical quadratic form or norm is zero. Analysis
    calls this.
    """
    p, q = reduction.physical_mass, reduction.numerator
    scalar = numerator = scale = unavailable = None
    recovered = recover_scaled_pair(p, recovery)
    norm = None if recovered is None else pair_float(recovered)
    if recovery is not None:
        if p[0] != 0:
            m, e = p
            root = sqrt(m * 2) if e % 2 else sqrt(m)
            scale = compose_recovery(
                PhysicalScale(mantissa=root / 2 if e % 2 else root, exponent=(e + 1) // 2 if e % 2 else e // 2),
                recovery,
            )
        else:
            scale = PhysicalScale(mantissa=0.0, exponent=0)
    if isinstance(output, NormSquared):
        scalar = norm
        if scalar is None:
            unavailable = "physical norm squared is unavailable or unrepresentable"
    elif isinstance(output, NormalizedExpectation):
        if p[0] == 0:
            unavailable = "normalized quantity is undefined for zero physical mass"
        else:
            scalar = pair_ratio(q, p)
            unavailable = None if scalar is not None else "normalized expectation is not representable"
        numerator = scalar
    else:
        recovered = recover_scaled_pair(q, recovery)
        scalar = None if recovered is None else pair_float(recovered)
        unavailable = None if scalar is not None else "physical quadratic form is not representable"
        numerator = scalar
    return scalar, numerator, norm, scale, unavailable


def _selection(rec, chunk, setting, *, classical_width):
    """Decode a compact prefix using its physical-to-classical position map.

    Returns (bits, counts, success, selected, physical). bits are classical
    outcome indices. physical is None when padded coordinates were rotated
    or were not all measured. Unpadded physical selection equals selected.
    Unused trailing bits must be zero. The single-word limit applies to the
    shared classical width, not to physical qubit numbers. The caller
    supplies its known setting and the width computed once for all settings
    of the measurement.
    """
    if chunk.setting != setting.name:
        raise ValueError("QLS counts differ from their selected setting")
    observed = _counts_bits(rec, setting)
    positions = {bit: place for place, bit in enumerate(observed)}
    width = classical_width
    histogram = chunk.histogram()
    if histogram.entries and histogram.width != width:
        raise ValueError("QLS counts differ from their shared classical layout")
    if width > 64:
        raise ValueError("QLS sampled readout decodes at most 64 observed bits")
    bits = histogram.indices() if histogram.entries else np.zeros(0, dtype=np.uint64)
    if len(observed) < width and np.any(bits >> np.uint64(len(observed))):
        raise ValueError("QLS unmeasured classical suffix must be zero")
    counts = histogram.weights

    def matches(pairs):
        mask = np.uint64(sum(1 << positions[bit] for bit, _ in pairs))
        value = np.uint64(sum(v << positions[bit] for bit, v in pairs))
        return (bits & mask) == value

    success = matches(rec.success)
    selected = success & matches(rec.conditions)
    if rec.original_dimension == 1 << len(rec.coordinates):
        physical = selected
    elif set(setting.label) & set("XY") or any(bit not in positions for bit in rec.coordinates):
        physical = None
    else:
        index = np.zeros(bits.shape, dtype=np.uint64)
        for place, bit in enumerate(rec.coordinates):
            index |= ((bits >> np.uint64(positions[bit])) & np.uint64(1)) << np.uint64(place)
        physical = selected & (index < np.uint64(rec.original_dimension))
    return bits, counts, success, selected, physical


def _counts_statistics(plan, chunks, rows):
    """Reduce the counts of a sampled Plan into the statistics of its Result.

    Returns the ``QLSAnalysis`` fields of the mass measurement, the group
    moments of a Pauli observable and the sample arrays of a Samples
    output. The mass measurement is the computational-basis
    ``physical_mass`` setting when present, otherwise for padded input the first group whose basis
    has no X or Y, otherwise the first setting. The physical-slice mass is
    not formed from a rotated coordinate outcome of padded input. ``rows``
    are the canonical observable rows.

    One group count table supplies every term parity. The parity of label j
    is ``(-1)**popcount(outcome & support_j)`` after support_j is remapped
    from physical coordinates to this setting's measured-bit positions,
    and the success and condition flags are separate from the coordinate
    rotations. For unpadded normalized output, each group's Pauli means are
    formed over its positive number of selected shots, and the identity
    contribution is then exactly its coefficient. Otherwise every returned
    shot is kept with its selected indicator, the identity term ``c_I p_B``
    is assigned once to the first group, and a padded normalized output
    divides by the physical-prefix mass of the mass measurement.
    """
    from math import fsum
    from nwqlib.core.records import FrozenArray

    rec, output = plan.reconstruction, plan.output
    padded = rec.original_dimension != 1 << len(rec.coordinates)
    unrotated = [s for s in rec.settings if not set(s.label) & set("XY")]
    mass_setting = next((s for s in rec.settings if s.name == "physical_mass"),
                        unrotated[0] if padded and unrotated else rec.settings[0])
    mass_chunk = chunks[mass_setting.name]
    classical_width = _counts_width(rec)
    _, counts, success, _, physical = _selection(
        rec, mass_chunk, mass_setting, classical_width=classical_width)
    returned = mass_chunk.returned_shots
    algorithm_selected = sum(map(int, counts[success]))
    physical_selected = (
        None if physical is None else sum(map(int, counts[physical]))
    )
    fields = dict(
        submitted_shots=mass_chunk.observation.shots,
        returned_shots=returned,
        algorithm_selected_shots=algorithm_selected,
        physical_selected_shots=physical_selected,
        algorithm_success_mass=algorithm_selected / returned if returned else None,
        physical_slice_mass=physical_selected / returned if returned and physical_selected is not None else None,
        mass_contribution_id=mass_chunk.content_id,
    )
    if isinstance(output, Samples):
        indices, sample_counts, _, _ = reduce_sample_arrays(
            mass_chunk, observed=_counts_bits(rec, mass_setting), coordinates=rec.coordinates,
            success=rec.success, conditions=rec.conditions, dimension=rec.original_dimension)
        # Each array is copied into immutable storage and released before the
        # next, so the handoff holds at most 24 bytes per sampled index.
        indices = FrozenArray(indices)
        sample_counts = FrozenArray(sample_counts)
        fields["samples"] = QLSSamples(indices=indices, counts=sample_counts)
        del indices, sample_counts
        return fields
    if not isinstance(output, (QuadraticForm, NormalizedExpectation)):
        return fields
    conditional = isinstance(output, NormalizedExpectation) and not padded
    identity = fsum(c for label, c in rows if all(axis == "I" for axis in label))
    coefficients = {}
    for label, c in rows:
        if any(axis != "I" for axis in label):
            coefficients[label] = coefficients.get(label, 0.0) + c
    records = []
    for index, setting in enumerate(rec.settings):
        chunk = chunks[setting.name]
        bits, counts, _, selected, physical = _selection(
            rec, chunk, setting, classical_width=classical_width)
        returned = chunk.returned_shots
        if setting.name == "physical_mass":
            count = sum(map(int, counts[physical]))
            records.append(QLSGroupMoments(
                name=setting.name, basis=setting.label, population="physical_prefix",
                returned_shots=returned, selected_shots=count,
                mean=count / returned if returned else None, contribution_id=chunk.content_id))
            continue
        labels = rec.groups[index]
        positions = {bit: place for place, bit in enumerate(_counts_bits(rec, setting))}
        masks = [sum(1 << positions[rec.coordinates[bit]]
                     for bit, axis in enumerate(reversed(label)) if axis != "I")
                 for label in labels]
        weights = [coefficients[label] for label in labels]
        count = sum(map(int, counts[selected]))
        if not conditional and index == 0 and identity != 0:
            masks, weights = [*masks, 0], [*weights, identity]
        mean = second = variance = None
        if conditional and count:
            mean, second, variance = weighted_group_moments(bits[selected], counts[selected], 1.0, masks, weights)
        elif not conditional and returned:
            mean, second, variance = weighted_group_moments(bits, counts, selected.astype(float), masks, weights)
        records.append(QLSGroupMoments(
            name=setting.name, labels=labels, basis=setting.label,
            population="success_conditional" if conditional else "unconditional",
            returned_shots=returned, selected_shots=count, mean=mean, second_moment=second,
            variance=variance, contribution_id=chunk.content_id))
    fields["groups"] = tuple(records)
    return fields


def _sampled_outputs(plan, rows, physical, groups, physical_selected):
    """Form a sampled output from its counts statistics.

    Returns ``(scalar_value, numerator, norm_squared, unavailable)``.
    ``physical`` is the physical-slice mass of the mass measurement,
    ``groups`` the ``QLSGroupMoments`` of ``_counts_statistics`` and
    ``physical_selected`` its selected physical-prefix count. The norm
    squared is Gamma² times the physical mass (``physical_moment``). A
    success-conditional sum adds the identity coefficient to the group
    means. An unconditional sum is divided by the physical-prefix mass for
    NormalizedExpectation and recovered by Gamma² for QuadraticForm.
    Analysis calls this.
    """
    from math import fsum

    rec, output = plan.reconstruction, plan.output
    scalar = numerator = norm = unavailable = None
    if physical is not None:
        norm = physical_moment(physical, rec.recovery)
    if isinstance(output, Samples):
        if not physical_selected:
            unavailable = "conditional samples unavailable: no observed physical-selection shots"
    elif isinstance(output, NormSquared):
        scalar = norm
        if scalar is None:
            unavailable = "physical norm squared is unavailable or unrepresentable"
    else:
        parts = [item for item in groups if item.population != "physical_prefix"]
        identity = fsum(c for label, c in rows if all(axis == "I" for axis in label))
        if any(item.mean is None for item in parts):
            unavailable = "no observed physical-selection shots"
        elif parts[0].population == "success_conditional":
            scalar = fsum([*(item.mean for item in parts), identity])
        else:
            total = fsum(item.mean for item in parts)
            if isinstance(output, NormalizedExpectation):
                # The physical-prefix fraction of the mass acquisition.
                if not physical:
                    unavailable = "no observed physical-selection shots"
                else:
                    scalar = total / physical
            else:
                scalar = physical_moment(total, rec.recovery)
                if scalar is None:
                    unavailable = "physical quadratic form is not representable"
        numerator = scalar
    return scalar, numerator, norm, unavailable


def _published_frames(plan, scale):
    """Return a quantum result's ``(numerator_frame, physical_scale_unavailable)``.

    The numerator of NormalizedExpectation is in the unit frame and that of
    QuadraticForm in the physical frame. Other outputs have none. Counts
    yield an empirical success mass, not an exact numerical vector norm. A
    shortcut has no physical reconstruction scale in either case. Analysis
    calls this.
    """
    output, rec = plan.output, plan.reconstruction
    frame = ("unit" if isinstance(output, NormalizedExpectation)
             else "physical" if isinstance(output, QuadraticForm) else None)
    reason = (
        None
        if scale is not None
        else (
            "shortcut supplies no physical reconstruction scale"
            if rec.recovery is None
            else "counts provide an empirical mass rather than a numerical vector norm"
            if plan.shots is not None
            else "physical numerical vector norm is unavailable"
        )
    )
    return frame, reason


def _phase_evidence(plan, data, chunks):
    """Return ``(identity, residual)`` of the phase record whose angles the circuits of ``chunks`` hold.

    The preparation record of each chunk names the phase record its circuit
    used (``LogicalPreparationReceipt.evidence``). Observations of one Result
    must come from circuits with the same phases. The residual comes from
    that record in the Run's data (``QLS.snapshot_result_context``), and is
    None when the data no longer hold it: the observations stay usable,
    while the phase term of their verification becomes unknown. Nothing is
    synthesized here.
    """
    receipts = {receipt.content_id: receipt for receipt in data.receipts}
    identities = set()
    for chunk in chunks.values():
        receipt = receipts.get(chunk.prepared_id)
        if receipt is None or receipt.logical is None:
            raise ValueError("QLS observations need the preparation records of their circuits")
        identities.update(receipt.logical.evidence)
    if len(identities) != 1:
        raise ValueError(f"QLS observations come from circuits with {len(identities)} phase records; "
                         "one Result needs circuits built with the same phases")
    identity = identities.pop()
    context = data.method_context or {}
    record = context.get("qls_phases", {}).get(plan.reconstruction.phase_recipe.content_id)
    return identity, record.residual if record is not None and record.identity == identity else None


def _vector_publication(chunk):
    """Return a quantum Solution's or StateVector's ``(artifact, unavailable)``.

    The Result takes the first saved array of its observation chunk and no
    reason for unavailability. Without a saved array it takes the chunk's
    first reason for unavailability, if any. Analysis calls this.
    """
    if chunk.artifacts:
        return chunk.artifacts[0], None
    return None, chunk.unavailable[0].reason if chunk.unavailable else None


def analyze_quantum(plan, data):
    """Reduce the measured QLS data to the requested vector, physical scalar or conditional samples.

    Exact scalar QLS outputs use the success mass, physical-slice mass and
    projected observable moment of one simulation. Their comparison
    with per-setting readout accounts for both arithmetic routes and, for
    padded full-block numerators, the dummy-coordinate coupling. Binary
    recovery is applied after the scalar statistics are formed.

    Exact scalar readout evaluates the Pauli form of the observable on the
    success-and-physical slice v, returning ``p=v†v`` and
    ``q=v† O_tilde v``. Normalized output is q/p for positive p. A dense
    observable is zero extended before coefficient conversion. Its
    conversion error contributes separately to error against the original
    dense observable. Projected and full-block Pauli sums coincide for an
    exact zero-extension representation, while rounded coefficients can
    change the cancellation of dummy-coordinate contributions. Recovery and
    numerical reduction errors are handled separately and are not part of
    this statement. The saved
    pairs are recovered by their binary exponents (``pair_ratio``,
    ``recover_scaled_pair``) without forming Gamma² in binary64. With zero
    physical mass a normalized quantity is unavailable, and a physical
    quadratic form or norm is zero.

    Sampled Pauli outputs combine the group moments of
    ``_counts_statistics`` through ``_sampled_outputs``. Samples keep the
    selected original-coordinate indices and counts as arrays. The numerator
    frame and the scale unavailability reason come from
    ``_published_frames``.

    The analysis names the phase record whose angles the measured circuits
    held and takes its residual from the data (``_phase_evidence``), so
    verification uses the phases that produced these observations.
    """

    chunks = _acquisitions(plan, data)
    rec, output = plan.reconstruction, plan.output
    first = chunks[plan.experiments[0].name]
    scalar = norm = numerator = scale = artifact = algorithm = physical = reduction = None
    unavailable = None
    fields = {}
    mass_id = first.content_id
    # Vector readout already carries the acquired artifact and recovery scale.
    # Analysis resolves its identity without reconstructing a second vector.
    if isinstance(output, (Solution, StateVector)):
        artifact, unavailable = _vector_publication(first)
        scale = first.physical_scale
        norm = None if scale is None else scale.squared_as_float()
        values = {value.label: value.value for value in first.values}
        algorithm, physical = values["algorithm_success_mass"], values["physical_slice_mass"]
        if artifact is not None:
            data.artifact(artifact)
    elif plan.shots is None:
        if len(chunks) != 1 or first.point is None:
            raise ValueError("QLS exact scalar output needs its one selected reduction")
        reduction = projected_moments(data, first)
        algorithm, physical = pair_float(reduction.success_mass), pair_float(reduction.physical_mass)
        scalar, numerator, norm, scale, unavailable = _exact_outputs(reduction, rec.recovery, output)
    else:
        rows = _stored_terms(plan.reconstruction, plan.output, max_bytes=plan.method.max_bytes)
        fields = _counts_statistics(plan, chunks, rows)
        algorithm = fields.pop("algorithm_success_mass")
        physical = fields.pop("physical_slice_mass")
        mass_id = fields.pop("mass_contribution_id")
        scalar, numerator, norm, unavailable = _sampled_outputs(
            plan, rows, physical, fields.get("groups", ()), fields["physical_selected_shots"])
    frame, reason = _published_frames(plan, scale)
    phase_record, phase_error = _phase_evidence(plan, data, chunks)
    result = QLSAnalysis(
        plan_id=plan.content_id,
        construction_id=plan._construction_id,
        observation_id=data.observations.content_id,
        contribution_ids=tuple(c.content_id for c in data.observations.chunks),
        origin=capture_analysis_origin(
            analyzer=METHOD, method_id=plan.method.content_id, dependencies=("numpy",)
        ),
        scalar_value=scalar,
        unavailable=unavailable,
        norm_squared=norm,
        physical_scale=scale,
        physical_scale_unavailable=reason,
        numerator=numerator,
        numerator_frame=frame,
        algorithm_success_mass=algorithm,
        physical_slice_mass=physical,
        artifact=artifact,
        execution="quantum",
        reduction=reduction,
        mass_contribution_id=mass_id,
        phase_record=phase_record,
        phase_error=phase_error,
        **fields,
    )
    result.validate_plan(plan)
    return result
