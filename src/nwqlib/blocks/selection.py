"""Selection of circuit blocks without a quantum SDK.

Each selected block binds its circuit construction to the chosen input. The
built-in `select_*` functions bind input objects from ingestion, whose data are
immutable copies, or data derived from them. `SelectedBlock.bind` keeps a
custom payload as supplied, without copying it, so the author of a custom block
must keep that payload unchanged.

References:
    Equation, theorem, section and page numbers in this module refer to the version that
    each entry names first, unless the text names another version.

    An, D., Childs, A. M., & Lin, L. (2026). Quantum algorithm for linear non-unitary
    dynamics with near-optimal dependence on all parameters. Communications in
    Mathematical Physics, 407(1), 19. arXiv:2312.03916v2

    Bergholm, V., Vartiainen, J. J., Möttönen, M., & Salomaa, M. M. (2005). Quantum
    circuits with uniformly controlled one-qubit gates. Physical Review A, 71, 052330.
    arXiv:quant-ph/0410066v2

    Kirby, W., Motta, M., & Mezzacapo, A. (2023). Exact and efficient Lanczos method on
    a quantum computer. Quantum, 7, 1018. arXiv:2208.00567v4
    doi:10.22331/q-2023-05-23-1018

    Shende, V. V., & Markov, I. L. (2009). On the CNOT-cost of TOFFOLI gates. Quantum
    Information and Computation, 9, 461–486. arXiv:0803.2316v1

    Shende, V. V., Bullock, S. S., & Markov, I. L. (2006). Synthesis of quantum-logic
    circuits. IEEE Transactions on Computer-Aided Design of Integrated Circuits and
    Systems, 25, 1000–1010. arXiv:quant-ph/0406176v5 doi:10.1109/TCAD.2005.855930
"""

from dataclasses import dataclass, field
from math import fsum, isfinite
from uuid import uuid4

import numpy as np

from nwqlib.core.records import Basis, Source
from nwqlib.ir import Binding, BlockSignature, QuantumPort
from nwqlib._limits import ResourceLimitError, byte_allowance, exceeds, memory_limit
from nwqlib._validation import integer
from nwqlib._preparation_laws import direct_preparation_controlled_cx_bound
from nwqlib.operators.inputs import OperatorInput
from nwqlib.problems.inputs import StateInput, ingest_vector
from .records import BlockSemantics, Primitive, SelectedDefinition


# Bytes that one elementary gate leaves at one top-level position of a flattened
# Aer circuit. The Run's memory check (_prepared_execution._admit_circuit_memory)
# charges this for a Measure or Reset bit and for each gate of a stored gate list.
# The stable footprint growth of a Trotterized QPE circuit, whose positions are
# cx, crz and one-qubit gates, was 159 to 217 bytes per position on Qiskit 2.6.0
# and Aer 0.18.0 (q=10, max_time=2). It is a coarse estimate, not a byte bound, and
# other gate classes cost more: a route with its own measurement passes its own
# law to SelectedBlock.bind instead. Other backends have no calibration of their
# own and use the same count.
NATIVE_POSITION_BYTES = 200

# Top-level positions of one gate with 0, 1, 2 and 3 controls after Aer 0.18.0's
# translation of Qiskit 2.6.0's control of it (_lower_aer_circuit, statevector
# target), measured gate by gate. A global phase takes no position until a control
# turns it into a phase gate. The table belongs to Aer's native gate set, and another
# backend's positions were not measured.
_CONTROLLED_POSITIONS = {
    "x": (1, 1, 1, 1), "z": (1, 1, 1, 3), "h": (1, 7, 7, 7), "ry": (1, 1, 5, 13), "rz": (1, 1, 8, 36),
    "rx": (1, 1, 5, 13), "rzz": (1, 3, 10, 38), "global_phase": (0, 1, 1),
}


def _stated_circuit_bytes(record):
    """Return the memory estimate of a built-in block whose record states its circuit, for ``SelectedBlock.bind``, or None.

    A stored gate list takes one position per gate, a global phase taking none.
    A product state takes one RY and one RZ per qubit on Aer, measured at 1, 2, 4
    and 8 qubits through the public preparation.
    """
    if record.decomposition is not None:
        return NATIVE_POSITION_BYTES * sum(item.gate != "phase" for item in record.decomposition)
    spec = record.semantics.preparation
    if spec is not None and spec.implementation == "qiskit.product":
        return NATIVE_POSITION_BYTES * 2 * (spec.basis.dimension - 1).bit_length()
    return None


def controlled_gate_positions(gate, controls=0):
    """Return the Aer native positions of ``gate`` under ``controls`` closed controls, or None when not measured.

    A method's memory law multiplies these by its bytes per position. Control
    does not scale every gate alike, as the table above shows, so a count of
    the uncontrolled gate or of its CX gates does not give this number. Each
    open control adds two X positions around the gate, which the caller counts.
    """
    positions = _CONTROLLED_POSITIONS.get(gate, ())
    return positions[controls] if controls < len(positions) else None


def _source(name):
    """Versioned Source of a builtin block implementation or law.

    Every field, including the fixed domain text, is part of the content
    hash of each selection, and ``resources.fold`` applies a registered cost
    function only to a record whose sources equal these. Changing a field
    therefore gives new selections other content ids and leaves a record
    saved with the earlier values without its registered bound.
    """
    return Source(name=name, version="1", domain="logical blocks", reference="nwqlib.blocks versioned selected kernels")


def signed_pauli_cx_bound(index_qubits: int, system_qubits: int, *, controlled=False) -> int:
    """Return an upper bound on the CX gates of a signed Pauli SELECT, optionally with one control.

    With `a = index_qubits`, `L = 2**a` labels and `q = system_qubits`, the bound
    counts the CX positions of the signed Pauli SELECT construction of
    [`select_signed_pauli`][nwqlib.blocks.selection.select_signed_pauli]:

    - Each system qubit receives one uniformly controlled one-qubit gate (UCG)
      with a controls. Qiskit's exact `UCGate` construction
      (`up_to_diagonal=False`) uses L one-qubit core gates and `L-1` CX, followed
      by an exact completion diagonal on `a+1` qubits. This core is the
      decomposition of Bergholm et al. (2005), Sec. III, pp. 3-4, drawn in
      Fig. 6(a), p. 5, which implements a UCG with k controls by `2**k`
      one-qubit gates and `2**k - 1` CNOTs up to one diagonal `(k+1)`-qubit
      gate.
    - A diagonal on m qubits costs `2**m - 2` CX and `2**m - 1` Rz rotations.
      Shende et al. (2006), Theorem 7 (p. 10), splits a diagonal into a
      multiplexed Rz with `m-1` select bits and a diagonal on the remaining
      `m-1` qubits. Their Theorem 8 (p. 11) gives `2**k` CX for a multiplexed
      rotation with k select bits. Summing over `k = 1, ..., m-1` gives the
      count. The completion diagonal (`m = a+1`) therefore adds `2L-2` CX, so
      each UCG costs `3(L-1)` CX.
    - The coefficient sign diagonal on the index register (`m = a`) adds at most
      `L-2` CX and `L-1` rotations.

    In Qiskit 2.6.0, the lower bound of the declared dependency, a random
    UCGate with `a = 1, ..., 4` transpiles to exactly `3(L-1)` CX at
    optimization level 0, matching the per-UCG total in the list above.

    The uncontrolled total is `3q(L-1) + max(0, L-2)`.

    With one control, each CX becomes a Toffoli of 6 CX and one-qubit gates.
    Each of the `q(3L-1) + L-1` one-qubit operations becomes a controlled
    one-qubit gate of at most 2 CX, the two-CX circuit of Shende et al.
    (2006), Sec. 3.1, p. 9. A global phase becomes a one-qubit phase under
    control, which costs zero CX but is not zero work.

    The six-CX Toffoli is the textbook circuit reproduced by Shende and
    Markov (2009), Fig. 1, p. 3. Their Theorem 1 shows that no Toffoli circuit
    of CX and one-qubit gates uses fewer CX.

    Removing exact dependencies can lower these counts. The hardware cost is
    unknown.

    Args:
        index_qubits (int): Nonnegative width a of the label register.
        system_qubits (int): Nonnegative system width q.
        controlled (bool): Count one added coherent control.

    Returns:
        bound (int): The bound `3q(L-1) + max(0, L-2)`, or, with
            `controlled=True`, `6 (3q(L-1) + max(0, L-2)) + 2 (q(3L-1) + L-1)`.

    Raises:
        ValueError: If a width is negative or not an integer, or `controlled` is
            not a bool.
    """
    if any(type(value) is not int or value < 0 for value in (index_qubits, system_qubits)) or type(controlled) is not bool:
        raise ValueError("CX law requires nonnegative widths and a boolean control flag")
    size = 1 << index_qubits
    cx = system_qubits * 3 * (size - 1) + max(0, size - 2)
    return 6 * cx + 2 * (system_qubits * (3 * size - 1) + size - 1) if controlled else cx


def pauli_readout_cx_bound(index_qubits: int, system_qubits: int, *, controlled=False) -> int:
    """Return an upper bound on the CX gates of a Pauli label readout block, optionally with one control.

    The readout block of
    [`select_pauli_readout`][nwqlib.blocks.selection.select_pauli_readout] uses
    the same UCG core and completion diagonal per system qubit as
    [`signed_pauli_cx_bound`][nwqlib.blocks.selection.signed_pauli_cx_bound],
    without the coefficient sign diagonal. With `L = 2**a`, the bound is the
    value of `signed_pauli_cx_bound` minus `max(0, L-2)` without a control, or
    minus `6 max(0, L-2) + 2 (L-1)` with one control.

    Args:
        index_qubits (int): Nonnegative width a of the label register.
        system_qubits (int): Nonnegative system width q.
        controlled (bool): Count one added coherent control.

    Returns:
        bound (int): The CX bound.

    Raises:
        ValueError: If a width is negative or not an integer, or `controlled` is
            not a bool.
    """
    bound = signed_pauli_cx_bound(index_qubits, system_qubits, controlled=controlled)
    size = 1 << index_qubits
    sign_cx = max(0, size - 2)
    return bound - (6 * sign_cx + 2 * (size - 1) if controlled else sign_cx)


def _signature(name, implementation, widths):
    """Declare a joint-coupling signature with one port per nonzero ``(name, width)`` pair.

    A zero-width port is omitted, so a single-term SELECT has no index port.
    """
    ports = tuple(QuantumPort(name=key, width=value) for key, value in widths if value)
    return BlockSignature(name=name, target=_source(implementation), quantum=ports, coupling="joint")


def _no_arguments(arguments):
    if arguments:
        raise ValueError("static native implementation does not accept scalar arguments")


def direct_preparation(block):
    """Return ``(qubits, transformed)`` of the direct state preparation that a block declares, or None.

    A block declares the input state it prepares in ``semantics.preparation``,
    or in ``semantics.base_semantics`` for a control or adjoint of such a
    block, which is then ``transformed``. A ``qiskit.direct`` specification
    on ``q`` qubits means that the circuit holds one
    ``DirectPreparationGate``, whose tree a backend builds when it reads its
    definition (``direct.direct_tree_bytes``). That holds for the library's
    PREP leaf (through ``prepare_qiskit``), the ADAPT query reference and the
    LCHS vector PREP. A tree built inside another constructor without a
    declaration is bounded by that constructor's own size check. The LCU
    coefficient PREP is bounded by ``_admit_lcu``, the band-address PREP of
    the banded block encoding by ``block_encoding.core._banded_plan`` and
    the LCHS source-branch preparations by the size check of the dense LCHS
    input.
    """
    semantics = block.record.semantics
    for transformed, declared in ((False, semantics), (True, semantics.base_semantics)):
        spec = None if declared is None else declared.preparation
        if spec is not None and spec.implementation == "qiskit.direct":
            return spec.basis.dimension.bit_length() - 1, transformed
    return None


# Native constructors bound by SelectedBlock.bind. Lowering calls each one as
# constructor(block, arguments, context) after its admission checks, where
# context(factory) returns the method context. The returned circuit acts on
# the block's ports in signature order.


def _preparation_circuit(block, arguments, method_context):
    _no_arguments(arguments)
    from nwqlib.problems.inputs import prepare_qiskit
    return prepare_qiskit(block._payload).circuit


def _primitive_circuit(block, arguments, method_context):
    """Apply the saved gate decomposition gate by gate through the QuantumCircuit method of each name.

    The HZH occupation preparation, the Pauli parity network and the Pauli
    group readout basis bind this constructor. Their recipes use only h, z,
    sdg and cx primitives, each a QuantumCircuit method of the same name. A
    recipe with a phase or mc_z primitive, such as the zero reflection, has
    its own constructor.
    """
    _no_arguments(arguments)
    from qiskit import QuantumCircuit
    circuit = QuantumCircuit(sum(port.width for port in block.record.signature.quantum))
    for operation in block.record.decomposition:
        getattr(circuit, operation.gate)(*operation.qubits)
    return circuit


def _select_circuit(block, arguments, method_context):
    _no_arguments(arguments)
    from nwqlib.subroutines._semantic import signed_pauli_select
    operator, coefficients, _ = block._payload
    terms = operator.pauli_terms()
    return signed_pauli_select(terms.x, terms.z, coefficients, block.record.semantics.index_qubits,
                               operator.manifest.basis.dimension.bit_length() - 1)


def _reflection_circuit(block, arguments, method_context):
    _no_arguments(arguments)
    from nwqlib.subroutines._semantic import zero_reflection
    return zero_reflection(block._payload, positive_zero=True)


def _readout_circuit(block, arguments, method_context):
    _no_arguments(arguments)
    from nwqlib.subroutines._semantic import pauli_readout_basis
    operator, _, _ = block._payload
    terms = operator.pauli_terms()
    return pauli_readout_basis(terms.x, terms.z, block.record.semantics.index_qubits,
                               operator.manifest.basis.dimension.bit_length() - 1)


@dataclass(frozen=True, eq=False, init=False, slots=True)
class SelectedBlock:
    """A circuit block of a Program: its saved record and the trusted code that builds its circuit.

    The `select_*` functions and `transform_block` return it, and
    [`SelectedBlock.bind`][nwqlib.blocks.selection.SelectedBlock.bind] builds one
    for a new kind of block. Direct construction raises `TypeError`.

    A [Plan](../glossary.md#plan) binds the blocks its Program calls.
    [`lower_qiskit`][nwqlib.blocks.lowering.lower_qiskit] accepts a block only
    when its record is exactly the selected definition the Program names, so a
    record loaded from JSON or an equal-looking input cannot attach a different
    circuit.

    A controlled or adjoint block keeps its base block object instead of its own
    constructor, so the base's gates and global phase remain the single source of
    the transformed action.

    Attributes:
        record: The [`SelectedDefinition`][nwqlib.blocks.records.SelectedDefinition].
    """

    record: SelectedDefinition
    _payload: object = field(repr=False)
    _base: object = field(repr=False)
    _constructor: object = field(repr=False)
    _native_bytes: int | None = field(repr=False)
    _definition_bytes: int | None = field(repr=False)
    _calls: tuple = field(repr=False)

    def __init__(self, *args, **kwargs):
        raise TypeError("use selected block factories or SelectedBlock.bind")

    @classmethod
    def bind(cls, record, *, payload=None, base=None, constructor=None, native_bytes=None, definition_bytes=None,
             calls=()):
        """Bind trusted code to a selected definition and its inputs, for a new kind of block.

        Loading a `SelectedDefinition` from a file never recreates this
        binding, so code that restores a block passes the same memory
        estimates (`native_bytes`, `definition_bytes`) again.

        **Leaf blocks.** A leaf block gets a constructor that receives
        `(block, arguments, method_context)` and returns a Qiskit circuit,
        after the common checks of `lower_qiskit`. The constructor must
        implement the record's declared action and work rule, and must not keep
        `method_context` or the Run. `method_context(factory)` returns the
        context object of the Run, or of a standalone `lower_qiskit` call.
        `factory()` creates that object on first use. A controlled or adjoint
        block gets its base instead of a constructor.

        **Composite blocks.** A composite block, whose record lists the calls of
        its children in `record.calls`, gets its bound child blocks in `calls`,
        in the same order. Its constructor receives the same arguments and
        returns the calls of the children in circuit order instead of a
        circuit, as `(index, arguments, qubits)` tuples:

        - `index`: the position of the child in `calls`
        - `arguments`: its `(name, value)` arguments in signature order
        - `qubits`: the qubit positions of the composite that the ports of the
          child take, in order

        Circuit building builds each child with its own checks and rejects
        calls that differ from the record's fixed arguments or multiplicities.
        Within one Run, the constructor must return the same calls every time,
        because the memory check of a Run counts the child gates that its
        previous circuit built for the same composite as already held.

        **Memory estimates.** `native_bytes` and `definition_bytes` are rough
        estimates of how much memory the circuit keeps, not limits on it. A Run
        compares them with the Method's `max_bytes`, or the physical memory
        when that is `None`, before it builds a circuit. They stay outside the
        saved record, so they change neither the content hash nor a resource
        estimate.

        Calls and definitions without an estimate count nothing, and a
        rejection names how many were left out. One value stands for every
        argument value of the block, a mean over its calls when they differ.

        Without an explicit value:

        - An adjoint takes the values of its base.
        - A controlled block has none, because control changes the gate count
          by gate type.
        - A block with a stored gate list counts `NATIVE_POSITION_BYTES` for
          each gate that takes a position, a global phase taking none, as a
          product state preparation does for its two gates per qubit.

        Args:
            record (SelectedDefinition): The selected definition.
            payload (object | None): The checked input or construction
                data the constructor reads.
            base (SelectedBlock | None): The base block of a control
                or adjoint, whose content hash equals `record.base_selection_id`.
            constructor (Callable | None): The leaf constructor,
                required unless `record` names a blocker or a base.
            native_bytes (int | None): Nonnegative. Rough bytes that one call
                of the block leaves in the backend's flattened circuit: its
                top-level gates after the backend's translation, each at the
                bytes of its gate class, plus any table a gate carries. A
                `Repeat` around the call multiplies it. Default `None`, not
                estimated, apart from the rules above.
            definition_bytes (int | None): Nonnegative. Rough bytes of the gate
                definition that the block's constructor builds, which a Run
                keeps once per block, or once per argument values for a block
                with parameters, however often the circuit calls it. Default
                `None`, not estimated, apart from the rules above.
            calls (tuple[SelectedBlock, ...]): Default `()`. The bound
                children of a composite block, one per entry of
                `record.calls` and with that entry's definition as record.
                A composite's memory is that of its children's calls.

        Returns:
            block (SelectedBlock): The bound block.

        Raises:
            TypeError: If `record` is not a `SelectedDefinition` or `constructor` is
                not callable.
            ValueError: If the base and constructor do not match the record,
                the children do not match `record.calls`, or an estimate is
                negative or not an integer.
        """
        if type(record) is not SelectedDefinition:
            raise TypeError("native binding requires a SelectedDefinition")
        if constructor is not None and not callable(constructor):
            raise TypeError("native constructor must be callable")
        calls = tuple(calls)
        if (len(calls) != len(record.calls) or any(
                not isinstance(child, SelectedBlock) or child.record != call.definition
                for child, call in zip(calls, record.calls))):
            raise ValueError("a composite binding requires one bound child per call of its record, in order")
        if calls and (base is not None or native_bytes is not None or definition_bytes is not None):
            raise ValueError("a composite block has no base and no memory estimate of its own")
        if base is not None:
            if (not isinstance(base, SelectedBlock) or constructor is not None
                    or record.base_selection_id != base.record.content_id):
                raise ValueError("transformed binding requires its exact base and no leaf constructor")
        elif record.base_selection_id is not None:
            raise ValueError("transformed selection requires its exact live base")
        elif constructor is None and record.blocker is None:
            raise ValueError("selected leaf requires a bound native constructor")
        native_bytes = None if native_bytes is None else integer(native_bytes, "native_bytes", 0)
        definition_bytes = None if definition_bytes is None else integer(definition_bytes, "definition_bytes", 0)
        if base is not None:
            # inverse_realized_gate reverses the definition or swaps a UCG for its
            # adjoint table, which keeps the position count of the base.
            if record.adjoint and not record.controlled:
                native_bytes = base._native_bytes if native_bytes is None else native_bytes
                definition_bytes = base._definition_bytes if definition_bytes is None else definition_bytes
        else:
            stated = _stated_circuit_bytes(record)
            native_bytes = stated if native_bytes is None else native_bytes
            definition_bytes = stated if definition_bytes is None else definition_bytes
        instance = object.__new__(cls)
        object.__setattr__(instance, "record", record)
        object.__setattr__(instance, "_payload", payload)
        object.__setattr__(instance, "_base", base)
        object.__setattr__(instance, "_constructor", constructor)
        object.__setattr__(instance, "_native_bytes", native_bytes)
        object.__setattr__(instance, "_definition_bytes", definition_bytes)
        object.__setattr__(instance, "_calls", calls)
        return instance


def select_preparation(name: str, state: StateInput, *,
                       choice: str = "native", per_bit: bool = False) -> SelectedBlock:
    """Build the state preparation block of a state input, `U|0> = state`, with the cheapest exact recipe its form allows.

    Pass a [`StateInput`](inputs.md) from `state_input` or the `ingest_*`
    functions. The block declares only `U|0>`, the normalized state, with the
    physical global phase kept, including under control.

    The recipe depends on the form of the state:

    - An occupation, basis or uniform state gets an exact gate recipe, with
      the physical global phase as a phase gate.
    - A prefix-uniform, general or product state uses the direct preparation
      and its CX upper bound. A product state is counted as q one-qubit
      preparations, not one q-qubit vector.
    - A supplied Qiskit circuit becomes its own block with unknown synthesis
      cost and error, because its content cannot be recognized.

    `choice="hzh"` prepares each occupied site of an occupation input with
    H, Z, H instead of X. The two recipes are equal as full operators and are
    different choices, with different content hashes and gate counts.

    This function reads only the stored representation. It never normalizes,
    hashes the data again, synthesizes or simulates.

    Args:
        name (str): Signature name of the block.
        state (StateInput): The state input.
        choice (str): `"native"`, or `"hzh"` for an
            occupation input.
        per_bit (bool): With `True`, the block has one one-qubit
            port `system_<j>` per qubit, in the same order, for a caller that
            measures or connects single sites.

    Returns:
        block (SelectedBlock): The preparation block, with port `system` of q qubits, or
            the per-qubit ports.

    Raises:
        ValueError: If the state's preparation has no circuit constructor, the state was
            rebuilt by `StateInput.from_record` and holds no data, `choice` is unknown,
            or `"hzh"` is used for an input that is not an occupation.
        TypeError: If `per_bit` is not a bool.
    """
    spec = state.preparation
    if spec.blocker:
        raise ValueError(spec.blocker)
    if spec.implementation not in {"qiskit.direct", "qiskit.product", "qiskit.occupation", "qiskit.supplied"}:
        raise ValueError("this StateInput preparation has no native constructor and cost law at select_preparation")
    state._require_data()
    if choice not in ("native", "hzh"):
        raise ValueError("known preparation choices are native and hzh")
    if choice == "hzh" and spec.implementation != "qiskit.occupation":
        raise ValueError("hzh is defined only for admitted occupation preparation")
    q = (spec.basis.dimension - 1).bit_length()
    if type(per_bit) is not bool:
        raise TypeError("per_bit preparation ports require a boolean choice")
    primitives = None
    classification = "product"
    if spec.implementation == "qiskit.occupation":
        classification = "occupation"
        axes = ("h", "z", "h") if choice == "hzh" else ("x",)
        operations = []
        for j, bit in enumerate(state._physical):
            if bit:
                operations.extend(Primitive(gate=axis, qubits=(j,)) for axis in axes)
        primitives = tuple(operations)
    elif spec.implementation == "qiskit.direct":
        vector = state._direction
        # Counts and views only: at most one N-byte Boolean temporary is live.
        count = int(np.count_nonzero(vector))
        index = int(np.argmax(vector != 0))  # The first nonzero amplitude.
        first = vector[index]
        phase = float(np.angle(first))
        if count == 1:
            classification = "basis"
            primitives = tuple(Primitive(gate="x", qubits=(j,)) for j in range(q) if index & (1 << j))
        elif count == len(vector) == 1 << q and np.all(vector == first):
            classification = "uniform"
            primitives = tuple(Primitive(gate="h", qubits=(j,)) for j in range(q))
        # All count nonzero amplitudes lie in the first count slots and are equal.
        elif np.count_nonzero(vector[:count]) == count and np.all(vector[:count] == first):
            classification = "prefix_uniform"
        else:
            classification = "magnitude_phase"
        if primitives is not None and phase:
            primitives += (Primitive(gate="phase", angle=phase),)
    supplied = spec.implementation == "qiskit.supplied"
    implementation = "preparation.supplied" if supplied else "preparation.hzh" if choice == "hzh" else "preparation.native"
    work = max(spec.work, len(primitives) if primitives is not None else 0)
    semantics = BlockSemantics(
        kind="preparation", input=spec.input, basis=spec.basis,
        relation="U|0>=physical input / positive norm; selected extension fixes U inverse and controlled U",
        input_projector="all-zero state", output_projector="prepared normalized state",
        success="deterministic from all-zero input", workspace=0,
        restoration="no additional workspace; system is transformed", epsilon=None if supplied else 0.0,
        approximation_metric="phase-sensitive state L2 on zero input",
        approximation_evidence=("supplied unitary premise; numerical/synthesis error unknown" if supplied else spec.approximation),
        inverse_legal=True, control_legal=True,
        phase="physical global phase kept, including under coherent control", preparation=spec,
    )
    record = SelectedDefinition(
        signature=_signature(name, implementation,
            tuple((f"system_{bit}", 1) for bit in range(q)) if per_bit else (("system", q),)), semantics=semantics,
        implementation=_source(implementation), choice=f"native:supplied:{uuid4()}" if supplied else f"{choice}:{classification}",
        decomposition=primitives, cost_law=None if supplied else _source("direct_preparation_cx_bound" if primitives is None else "ordered_primitives"),
        cost_parameters=(tuple(Binding(parameter=key, value=value) for key, value in (
            ("num_qubits", q), ("multiplicity", 1), ("snapshot_items", spec.items),
            ("snapshot_logical_payload", spec.payload_bytes), ("snapshot_work", spec.work))) if supplied else
                         (Binding(parameter="num_qubits", value=1 if classification == "product" else q),
                         Binding(parameter="multiplicity", value=q if classification == "product" else 1))),
        cost_context=("coarse stored-data snapshot byte estimate only; native synthesis/control cost unknown" if supplied else
                      "exact ordered logical primitives; control acts on every operation including phase" if primitives is not None else
                      f"{classification}; {spec.work_law}; native CX slot bound is not an exact inventory; workspace/synthesis context required"),
        construction_work=work,
    )
    return SelectedBlock.bind(record, payload=state,
                              constructor=_primitive_circuit if choice == "hzh" else _preparation_circuit)


def _signed_pauli_requirements(m, q):
    """Index width and byte and work formulas of a signed Pauli SELECT with m terms on q qubits.

    Returns ``(a, padded, requirements)`` with ``a = ceil(log2 m)`` index
    qubits and ``padded = 2**a`` labels. The requirement terms are:

    - ``payload_bytes = 8*m*W + 40*padded`` with ``W = ceil(q/64)``. The
      constructors ``_select_circuit`` and ``_readout_circuit`` read the
      operator's packed X and Z masks in place and form no label strings.
      The readout holds one more mask, of the Y letters (``x & z``), 8*m*W
      bytes. The 40 bytes per address bound the larger of two peaks. The
      selection itself holds m binary64 coefficients and the float64
      amplitude array together with either at most two float64 temporaries
      of length m while forming ``sqrt(|c_j| / alpha)`` or the bytes copy
      made by ``tobytes``, 32 bytes per address since m <= padded. One
      system qubit's step of a constructor holds the coefficients and
      amplitudes, 16 bytes per address, beside the two 8-byte mask columns
      and the one-byte padded letter codes of ``local_pauli_codes`` and
      the projected codes, at most 19 more bytes per address. The projected
      matrices are gate parameters of the built circuit.
    - ``work = m*(q + 1) + (q + 1)*(a + 1)*padded``, the size formula
      reported as ``construction_work`` of the constructor, which circuit
      construction sums but does not check against a limit. Its unit is one read or
      write of a table entry. The first term reads the q mask bits of the m
      terms and their coefficients. The second term covers the q per-qubit UCG
      tables and the sign diagonal. Each is visited in one pass that builds
      the table padded to ``padded`` entries and in one pass per address
      bit. For a UCG table that pass is the dependency test of
      ``code_dependencies``, which compares the padded letter codes of the
      address pairs differing in that bit. For the diagonal it is one
      level of ``append_control_diagonal_phases``, which halves the table
      and lowers the differences as an RZ multiplexor whose Walsh butterfly
      makes one pass per remaining control. The projected copy, the
      ``UCGate`` padding and checks, the diagonal's phase wrapping and the
      butterflies add a bounded number of passes of at most ``padded``
      entries per table and per address bit, so the formula counts these
      visits up to a small constant factor, not exactly.
    - ``items = max(m, padded)``.

    These are logical size formulas, not measurements of allocated or
    resident memory.
    """
    a = (max(1, m) - 1).bit_length()
    padded = 1 << a
    return a, padded, dict(items=max(m, padded), payload_bytes=8 * m * ((q + 63) // 64) + padded * 40,
                           work=m * (q + 1) + (q + 1) * (a + 1) * padded)


def signed_pauli_coefficients(operator):
    """Return the read-only float64 coefficients c_j of a Hermitian Pauli operator, in term order.

    They are the real parts of the stored complex128 coefficients, copied
    bit for bit. Selection derives them here, and loading a saved SELECT or
    readout block derives them again from the restored operator with this
    same expression, so alpha, the coefficients and the PREP amplitudes are
    equal before saving and after loading.
    """
    coefficients = np.array(operator.pauli_terms().coefficients.real, dtype=np.float64)
    coefficients.flags.writeable = False
    return coefficients


def select_signed_pauli(name: str, operator: OperatorInput, *, max_bytes=None) -> SelectedBlock:
    """Build the signed Pauli SELECT block of a Hermitian Pauli operator, the core of its LCU block encoding.

    For `A = sum_j c_j P_j` with real `c_j`, define

        alpha = sum_j |c_j|
        |G> = PREP|0> = sum_j sqrt(|c_j| / alpha) |j>

    SELECT applies `sign(c_j) P_j` on label j. Then

        (<G| tensor I) SELECT (|G> tensor I) = A / alpha

    This is the LCU relation of An et al. (2026), Appendix A.3, Lemma 24,
    Eq. (178), with each coefficient's sign moved from the two preparation
    oracles into SELECT. Both oracles then coincide, so the unpreparation is
    the exact adjoint of PREP and a single real preparation serves both sides.

    Kirby et al. (2023), Eqs. (2)-(4), p. 3, use the same form, with
    nonnegative weights and each Pauli carrying its sign. Their weights have
    unit L1 norm, so here their `alpha_i` is `|c_j|/alpha`, their `P_i` is
    `sign(c_j) P_j` and their H is `A/alpha`. Every branch `sign(c_j) P_j` is
    Hermitian and unitary, so SELECT squares to the identity. That is their
    Eq. (5), p. 4, the assumption of the Chebyshev walk in their Lemma 1.

    **Qubit order.** The relation above is written with the label register
    first, as An et al. (2026) and Kirby et al. (2023) write it. The block
    places the label register on the low-order qubits, so a Qiskit dense
    matrix of it, whose qubit 0 is the least significant index, reads
    `(I tensor <G|) SELECT (I tensor |G>)`. The recorded relation string keeps
    the label-register-first order.

    Identity terms are included, and no centering or coefficient threshold is
    applied. Padding labels apply the identity and get PREP amplitude zero. One
    term gives `a = 0` and `P = 1`. The zero operator, and an empty or zero-alpha
    input, has no positive-alpha encoding and is rejected.

    The coefficients are the real parts of the stored complex128
    coefficients, copied bit for bit. Alpha is `fsum(abs(c))` over them, and
    each amplitude keeps the operand order `sqrt(abs(c_j)) / sqrt(alpha)`. A
    saved block derives them again from the restored operator in the same way,
    so alpha, the coefficients and the PREP amplitudes are equal before saving
    and after loading.

    This function does `O(M*q + 2**a)` work. `max_bytes` limits the bytes of
    the label strings with their 16-byte coefficients and of the arrays this
    function builds: `m*(q+16) + 32P` bytes, with `m = M` terms and
    `P = 2**a >= m`.

    Args:
        name (str): Signature name of the SELECT block in the Program.
        operator (OperatorInput): Hermitian Pauli operator A with M terms on q
            qubits, from [`ingest_pauli`](inputs.md).
        max_bytes (int | None): Default `None`, the physical memory of this
            computer. Nonnegative limit on the bytes above.

    Returns:
        block (SelectedBlock): The SELECT, with ports `index` (`a = ceil(log2 M)` qubits,
            omitted for M = 1) and `system` (q qubits). Its
            `record.semantics.alpha` is `sum_j |c_j|` in the units of A.

    Raises:
        ValueError: If the operator has no Hermitian Pauli terms, `max_bytes` is
            negative or too small, or alpha is zero or not finite.
    """
    if operator.structure != "hermitian" or "pauli_terms" not in operator.manifest.access:
        raise ValueError("signed Pauli selection requires admitted Hermitian Pauli access")
    m = operator.manifest.shape[0]
    q = operator.manifest.basis.dimension.bit_length() - 1
    a, padded, requirements = _signed_pauli_requirements(m, q)
    work = requirements["work"]
    if max_bytes is not None and (type(max_bytes) is not int or max_bytes < 0):
        raise ValueError("Pauli selection max_bytes must be a nonnegative integer or None")
    # The selection arrays stay within `32P` because the coefficients are frozen
    # before the amplitudes are built: coefficients use `8m`, amplitudes `8P`, and
    # at most two float64 temporaries `16m`, giving `24m + 8P <= 32P`. Coefficient
    # freezing peaks at `16m` before amplitudes exist, amplitude freezing at
    # `8m + 16P <= 24P`, and these phases are sequential.
    if exceeds(requirements["payload_bytes"], memory_limit(max_bytes)):
        raise ResourceLimitError(f"signed Pauli coefficient selection exceeds {byte_allowance(max_bytes)}: it needs "
                                 f"{requirements['payload_bytes']} bytes")
    # Frozen before the amplitudes exist. Alpha and the amplitudes read it in term order.
    coefficients = signed_pauli_coefficients(operator)
    try:
        alpha = fsum(np.abs(coefficients))
    except OverflowError as error:
        raise ValueError("Pauli alpha must be finite and positive") from error
    if not isfinite(alpha) or alpha <= 0:
        raise ValueError("zero Pauli operator has no positive-alpha signed encoding")
    amplitudes = np.zeros(padded, dtype=np.float64)
    amplitudes[:m] = np.sqrt(np.abs(coefficients)) / np.sqrt(alpha)
    # Read-only array, so lowering hashes and normalizes no input again.
    amplitudes = np.frombuffer(amplitudes.tobytes(), dtype=np.float64)
    semantics = BlockSemantics(
        kind="signed_pauli_select", input=operator.manifest.reference, basis=operator.manifest.basis,
        relation="SELECT=sum_j |j><j| tensor sign(c_j) P_j; <G|SELECT|G>=A/alpha",
        alpha=alpha, index_qubits=a, input_projector="|G>=sum_j sqrt(abs(c_j)/alpha)|j>; zero padding amplitudes",
        output_projector="same |G>; projected system action A/alpha",
        success="project index onto G; success probability ||A psi||^2/alpha^2",
        workspace=0, restoration="index label preserved; index may entangle with system; padding action is identity",
        epsilon=0.0, approximation_metric="projected block operator norm, ideal gates",
        approximation_evidence="no algorithmic approximation; floating synthesis roundoff not bounded",
        inverse_legal=True, control_legal=True, phase="negative coefficients use phase pi; global phase observable under control",
    )
    record = SelectedDefinition(
        signature=_signature(name, "pauli.signed_select", (("index", a), ("system", q))),
        semantics=semantics, implementation=_source("pauli.signed_select"), choice="signed_identity_padding",
        decomposition=None, cost_law=_source("signed_pauli_cx_bound"),
        cost_parameters=(Binding(parameter="index_qubits", value=a), Binding(parameter="system_qubits", value=q)),
        cost_context="one dependency-projected single-qubit UCG per system qubit plus coefficient sign diagonal; effective label controls determine CX bound; outer control includes all rotations and phases; hardware cost unknown",
        construction_work=work,
    )
    return SelectedBlock.bind(record, payload=(operator, coefficients, amplitudes), constructor=_select_circuit)


def select_pauli_preparation(name: str, select: SelectedBlock, *, max_bytes=None) -> SelectedBlock:
    """Build the coefficient preparation PREP of a signed Pauli SELECT, `PREP|0> = sum_j sqrt(|c_j| / alpha) |j>`.

    The amplitudes come from the SELECT block, so the PREP is tied to that
    SELECT and the pair encodes `A/alpha` as
    [`select_signed_pauli`][nwqlib.blocks.selection.select_signed_pauli] states.
    The PREP's input is the coefficient vector, while the SELECT keeps the
    physical operator A.

    Use the PREP, the SELECT and the adjoint of the PREP (from
    [`transform_block`][nwqlib.blocks.selection.transform_block]) in that
    order on the label register. A single-term SELECT has no label register and
    needs no PREP.

    Args:
        name (str): Signature name of the PREP block.
        select (SelectedBlock): The untransformed signed Pauli SELECT.
        max_bytes (int | None): Default `None`, the physical memory of this computer. Limit
            on the bytes of the amplitude vector input.

    Returns:
        block (SelectedBlock): The PREP block on the label register.

    Raises:
        ValueError: If `select` is not an untransformed signed Pauli SELECT, or
            it has a single term.
    """
    if select.record.implementation.name != "pauli.signed_select" or select._base is not None:
        raise ValueError("coefficient preparation requires an untransformed native signed SELECT")
    if select.record.semantics.index_qubits == 0:
        raise ValueError("single-term SELECT has no index register or PREP")
    state = ingest_vector(select._payload[2], max_bytes=max_bytes)
    prep = select_preparation(name, state)
    return SelectedBlock.bind(prep.record.revise(coefficient_selection_id=select.record.content_id),
                              payload=state, constructor=prep._constructor)


def select_pauli_readout(name: str, select: SelectedBlock) -> SelectedBlock:
    """Build the readout block of a signed Pauli SELECT, a label-controlled change to the basis of each Pauli term.

    Controlled on the label register, the block V applies H for X, `H S^dagger`
    for Y, and the identity for Z, I and padding labels on each system qubit.
    A computational measurement after V is read with the diagonal value D:

    - for a used label, the coefficient sign times the parity of the
      non-identity system qubits
    - for a padding label, zero

    Then `V^dagger D V = Pi_used SELECT Pi_used`, the SELECT restricted to the
    used labels, not the full identity-padded SELECT. No postselection is
    needed. The label register is kept and may remain entangled.

    The block reuses the SELECT's data and reads no input again. Its gate
    tables are built when the circuit is built. Its CX count is bounded by
    [`pauli_readout_cx_bound`][nwqlib.blocks.selection.pauli_readout_cx_bound].

    Args:
        name (str): Signature name of the readout block.
        select (SelectedBlock): The untransformed signed Pauli SELECT.

    Returns:
        block (SelectedBlock): The readout block, with the same ports as `select`.

    Raises:
        ValueError: If `select` is not an untransformed signed Pauli SELECT.
    """
    if select.record.implementation.name != "pauli.signed_select" or select._base is not None:
        raise ValueError("readout requires an untransformed native signed SELECT")
    record = select.record
    semantics = record.semantics.revise(
        kind="pauli_readout", relation="V: label-controlled H for X, H S^dagger for Y, identity for Z/I/padding; V^dagger D V = Pi_used SELECT Pi_used, not the full identity-padded SELECT",
        input_projector="Pi_used for equivalence with SELECT; readout remains defined with zero weight on its complement", output_projector="computational measurement after V; padding remains in the denominator with zero weight",
        success="no postselection; D=coefficient sign times non-I parity on physical labels, zero on padding",
        approximation_metric="readout observable operator norm, ideal gates",
        restoration="index labels preserved, may remain entangled; no additional workspace",
        phase="Y readout applies S^dagger before H; phases kept under control/inverse",
    )
    signature = _signature(name, "pauli.readout_basis", tuple((port.name, port.width) for port in record.signature.quantum))
    return SelectedBlock.bind(record.revise(
        signature=signature, semantics=semantics, implementation=_source("pauli.readout_basis"),
        choice="signed_label_readout", cost_law=_source("pauli_readout_cx_bound"),
        cost_context="dependency-projected single-qubit UCG per system qubit; no coefficient sign diagonal; classical signed parity and zero padding convention; native CX bound only, hardware cost unknown",
    ), payload=select._payload, constructor=_readout_circuit)


def select_zero_reflection(name: str, num_qubits: int) -> SelectedBlock:
    """Build the reflection `2|0><0| - I` on q qubits, the sign step of the Lanczos Chebyshev walk.

    Conjugated by the coefficient PREP G, this block is the reflection
    `R = (2|G><G| - I) (x) I` of Kirby et al. (2023), Lemma 1, Eq. (6), p. 4,
    with the label register written first as in
    [`select_signed_pauli`][nwqlib.blocks.selection.select_signed_pauli].

    With the self-inverse signed SELECT U of an operator A, Eq. (7) of Kirby
    et al. (2023) gives
    `(<G| (x) I)(R U)**k (|G> (x) I) = T_k(A/alpha)`. Their H has coefficients of
    unit L1 norm, which is `A/alpha` here. The Lanczos method reads expectations
    of these Chebyshev polynomials.

    The recipe applies X on every qubit, a multi-controlled Z, X again and a
    global phase pi, so `|0>` gets +1 and every other basis state -1. The sign
    convention matters under control, because control makes the global phase
    relative. The block uses no extra qubits. Zero width gives the identity.

    Args:
        name (str): Signature name of the block.
        num_qubits (int): Nonnegative width q.

    Returns:
        block (SelectedBlock): The block, with port `system` of q qubits.

    Raises:
        ValueError: If `num_qubits` is negative or not an integer.
    """
    if type(num_qubits) is not int or num_qubits < 0:
        raise ValueError("reflection width must be a nonnegative integer")
    # Multi-controlled Z synthesis has width-dependent cost, not one free gate.
    # This conservative construction envelope is registered in
    # ENGINEERING_CONSTANTS.md. Revisit it when the reflection constructor changes.
    work = (num_qubits + 1) * (1 << num_qubits)
    semantics = BlockSemantics(
        kind="zero_reflection", input=None,
        basis=Basis(identity="computational", dimension=1 << num_qubits, ordering="qubit 0 is rightmost tensor/bit position"),
        relation="2|0><0|-I", input_projector="all-zero projector", output_projector="same projector",
        success="deterministic unitary", workspace=0, restoration="no additional workspace", epsilon=0.0,
        approximation_metric="operator norm, ideal gates", approximation_evidence="exact reflection sign; synthesis roundoff unbounded",
        inverse_legal=True, control_legal=True, phase="positive on zero, negative on every nonzero basis state",
    )
    operations = ()
    if num_qubits:
        # The recipe stays O(q). Native multi-control synthesis carries its own cost.
        flips = tuple(Primitive(gate="x", qubits=(j,)) for j in range(num_qubits))
        middle = Primitive(gate="z" if num_qubits == 1 else "mc_z", qubits=tuple(range(num_qubits)))
        operations = flips + (middle,) + flips + (Primitive(gate="phase", angle=float(np.pi)),)
    record = SelectedDefinition(
        signature=_signature(name, "reflection.positive_zero", (("system", num_qubits),)),
        semantics=semantics, implementation=_source("reflection.positive_zero"), choice="positive_zero",
        decomposition=operations, cost_law=_source("ordered_primitives"),
        cost_parameters=(Binding(parameter="num_qubits", value=num_qubits),),
        cost_context="2*q X plus (q-1)-controlled Z and global pi; zero width is identity; controlled global pi is a phase gate; native synthesis and hardware costs separate",
        construction_work=work,
    )
    return SelectedBlock.bind(record, payload=num_qubits, constructor=_reflection_circuit)


def transform_block(name: str, block: SelectedBlock, *, control=False, adjoint=False) -> SelectedBlock:
    """Build the controlled version, the adjoint, or both, of a block, keeping its global phase.

    A block's declared action usually fixes only part of the operator, for a
    preparation only `U|0>`. Control and inversion act on the whole circuit
    of the block, including its global phase, which control makes observable.
    The new block therefore keeps the base block's declared action as its
    `base_semantics` and declares its own error unknown, because a state or
    projected-block error of the base does not bound the transformed operator.

    A transformed block cannot be transformed again, so every transform refers
    to one concrete base.

    Under a control, a direct preparation's CX count switches to its
    controlled form. The Pauli SELECT and readout counts read the `controlled`
    flag instead.

    Adding a control adds the construction work of the controlled base,
    counted by a fixed formula for each kind of base. A dense-dilation
    encoding adds the work of the exact synthesis of its unitary and of
    Qiskit's control of the synthesized gates. A supplied preparation or
    encoding adds the same for each dense unitary in its circuit.

    When the circuit of a supplied preparation or encoding holds a gate whose
    Qiskit definition is not yet built, such as a `StatePreparation`, this
    count is not possible without building it. The construction work is then
    `None`, and `cost_context` names the gate. In a Run,
    `ExecutionTrace.synthesis_work` also counts these syntheses once they are
    made.

    Args:
        name (str): Signature name of the new block.
        block (SelectedBlock): The untransformed base block.
        control (bool): Add one coherent control, as a first
            port `control` of one qubit.
        adjoint (bool): Take the adjoint.

    Returns:
        block (SelectedBlock): The transformed block.

    Raises:
        ValueError: If neither `control` nor `adjoint` is set, `block` is already
            transformed or has parameters, or its declared action does not
            allow the transformation.
    """
    if type(control) is not bool or type(adjoint) is not bool or not (control or adjoint):
        raise ValueError("select at least one boolean control/adjoint transformation")
    record = block.record
    if block._base is not None:
        raise ValueError("transform the original selection once; nested control is outside this subset")
    if record.signature.parameters:
        raise ValueError("parameterized control/adjoint requires its compact native selected implementation")
    if (control and not record.semantics.control_legal) or (adjoint and not record.semantics.inverse_legal):
        raise ValueError("selected semantic contract does not permit this transformation")
    widths = tuple((port.name, port.width) for port in record.signature.quantum)
    ports = (QuantumPort(name="control", width=1),) if control else ()
    ports += tuple(QuantumPort(name=port, width=width) for port, width in widths if width)
    signature = BlockSignature(name=name, target=record.signature.target, quantum=ports, coupling="joint")
    work = record.construction_work
    law = record.cost_law
    unresolved = ""
    if control and work is not None:
        if record.implementation.name == "reflection.positive_zero":
            dimension = record.semantics.basis.dimension
            if record.semantics.kind != "zero_reflection" or dimension.bit_count() != 1:
                raise ValueError("positive-zero reflection law requires a qubit zero-reflection basis")
            q = dimension.bit_length() - 1
            if all(type(width) is int for _, width in widths) and sum(width for _, width in widths) != q:
                raise ValueError("reflection port widths differ from its declared basis")
            # The control adds one qubit to the diagonal reflection, so the
            # registered law (q+1)*2**q of select_zero_reflection is evaluated
            # at width q+1 and added to the base's own construction work.
            work += (q + 2) * (1 << (q + 1))
        elif record.decomposition is not None:
            # Each stored primitive gets one controlled logical operation.
            # Controlled CX and S-dagger still need native synthesis laws.
            work += len(record.decomposition)
        elif record.implementation.name == "preparation.native":
            parameters = {binding.parameter: binding.value for binding in record.cost_parameters}
            work += parameters["multiplicity"] * direct_preparation_controlled_cx_bound(parameters["num_qubits"])
            law = _source("direct_preparation_controlled_cx_bound")
        elif record.implementation.name in ("pauli.signed_select", "pauli.readout_basis"):
            a, q = record.semantics.index_qubits, record.semantics.basis.dimension.bit_length() - 1
            bound = signed_pauli_cx_bound if record.implementation.name == "pauli.signed_select" else pauli_readout_cx_bound
            # The controlled CX bound plus one unit for the global phase, which
            # control turns into a one-qubit phase gate with zero CX.
            work += bound(a, q, controlled=True) + 1
        elif record.implementation.name in ("preparation.supplied", "encoding.native"):
            from nwqlib.subroutines._dense_synthesis import dense_synthesis_size, gatewise_control_size
            from nwqlib.subroutines.qiskit_compat import dense_gatewise_charges, unbuilt_definition
            # Lowering controls the supplied circuit once per Run through
            # qiskit_compat.controlled, which synthesizes each distinct dense
            # unitary in it exactly before Qiskit controls every occurrence of
            # the synthesized gates. Planning reads only built definitions, and
            # one that is not built leaves the work unknown, not its known part.
            circuit = (block._payload._native if record.implementation.name == "preparation.supplied"
                       else block._payload.circuit)
            widths, counts, unbuilt = dense_gatewise_charges(circuit, 1, built=True)
            if unbuilt is None:
                work += sum(dense_synthesis_size(width)[0] for width in widths)
                work += gatewise_control_size(*counts)[0] if counts[0] else 0
            else:
                work = None
                unresolved = f"; construction work unresolved: controlled synthesis of {unbuilt_definition(unbuilt)}"
        elif (record.implementation.name == "encoding.planned"
              and record.implementation.domain == "dense_dilation"):
            from nwqlib.subroutines._dense_synthesis import (dense_synthesis_size, gatewise_control_counts,
                                                             gatewise_control_size)
            # Lowering controls the base once per Run through
            # qiskit_compat.controlled, which synthesizes the dilation unitary
            # on the ancilla and system qubits exactly before Qiskit controls
            # each synthesized gate.
            qubits = record.semantics.index_qubits + record.semantics.basis.dimension.bit_length() - 1
            work += dense_synthesis_size(qubits)[0]
            work += gatewise_control_size(*gatewise_control_counts(qubits, 1))[0]
    action = "U^dagger" if adjoint else "U"
    if control:
        action = f"|0><0| tensor I + |1><1| tensor {action}"
    semantics = BlockSemantics(
        kind="unitary_transform", input=record.semantics.input, basis=record.semantics.basis,
        relation=f"{action}, where U is the exact selected extension identified by base_selection_id",
        index_qubits=record.semantics.index_qubits,
        input_projector="identity on the full selected register space",
        output_projector="identity on the full selected register space",
        success="deterministic unitary; no postselection; inverse acts on the selected extension",
        workspace=record.semantics.workspace,
        restoration="base workspace obligation kept; selected system/control registers undergo the effective action",
        epsilon=None, approximation_metric="operator norm for the effective transformed action",
        approximation_evidence="unknown: a base zero-input state or projected-block error does not bound the full transformed operator",
        inverse_legal=False, control_legal=False,
        phase="base global phase kept with its adjoint sign; coherent control makes that phase relative",
        base_semantics=record.semantics,
    )
    return SelectedBlock.bind(record.revise(
        signature=signature, controlled=control, adjoint=adjoint,
        semantics=semantics,
        base_selection_id=record.content_id,
        cost_context=record.cost_context + "; transformation: " + ("selected inverse" if adjoint else "selected forward extension") + (" with one coherent control (all phase operations included); controlled cost requires law context" if control else "") + unresolved,
        construction_work=work, cost_law=law,
    ), base=block)


def select_pauli_parity(name: str, label: str, *, basis: Basis) -> SelectedBlock:
    """Rotate every active site, then collect its Pauli parity on the last site.

    Labels are Qiskit/MSB-first, and local qubit coordinates are LSB-first. The
    caller measures the returned pivot and keeps flags outside these ports.
    """
    q = basis.dimension.bit_length() - 1
    if basis.dimension != 1 << q or len(label) != q or set(label) - set("IXYZ"):
        raise ValueError("Pauli parity requires an IXYZ label matching the system basis")
    active = tuple((bit, axis) for bit, axis in enumerate(reversed(label)) if axis != "I")
    size = sum(2 if axis == "Y" else int(axis == "X") for _, axis in active) + max(0, len(active)-1)
    recipe = []
    for bit, axis in active:
        if axis == "Y":
            recipe.append(Primitive(gate="sdg", qubits=(bit,)))
        if axis in ("X", "Y"):
            recipe.append(Primitive(gate="h", qubits=(bit,)))
    if active:
        recipe.extend(Primitive(gate="cx", qubits=(bit, active[-1][0])) for bit, _ in active[:-1])
    signature = _signature(name, "pauli.parity", tuple((f"system_{bit}", 1) for bit in range(q)))
    semantics = BlockSemantics(kind="pauli_readout", input=None, basis=basis,
        relation=f"computational pivot parity after full-site basis change for {label}",
        input_projector="identity", output_projector="identity", success="deterministic basis/parity change",
        workspace=0, restoration="system remains in the selected measurement frame", epsilon=0.,
        approximation_metric="ideal unitary action", approximation_evidence="exact primitive algebra; native roundoff unbounded",
        inverse_legal=True, control_legal=True, phase="full unitary phase preserved")
    return SelectedBlock.bind(SelectedDefinition(signature=signature, semantics=semantics,
        implementation=_source("pauli.parity"), choice=label, decomposition=tuple(recipe), cost_law=None,
        cost_context="ordered full-site basis changes and support-minus-one CX parity network",
        construction_work=size), constructor=_primitive_circuit)


def select_pauli_group_basis(name: str, label: str, *, basis: Basis) -> SelectedBlock:
    """Rotate each site of a qubit-wise commuting group basis to the computational basis.

    label is the group's accumulated basis, Qiskit/MSB-first with physical
    qubit zero at its right end. The block applies H on each X site and S†
    then H on each Y site, and acts as the identity on I and Z sites,
    through one whole-register port ``system`` of width q. It has no CX
    parity network. Measuring the whole register afterwards gives the joint
    outcome z, from which a caller decodes each member label j as
    ``(-1)**popcount(z & M_j)`` with M_j the label's support mask. Measuring
    sites outside the group's support leaves the required marginal
    distribution unchanged, because summing the outcomes on the additional
    sites gives the original projective measurement probabilities. It is
    identified by its own ``pauli.group_basis`` Source,
    distinct from ``pauli.parity``, whose relation promises a pivot parity
    rather than a local basis change. construction_work counts the
    primitives, x + 2y for x X sites and y Y sites.
    """
    q = basis.dimension.bit_length() - 1
    if basis.dimension != 1 << q or len(label) != q or not label or set(label) - set("IXYZ"):
        raise ValueError("a group basis must be a nonempty IXYZ label matching the system basis")
    recipe = []
    for bit, axis in enumerate(reversed(label)):
        if axis == "Y":
            recipe.append(Primitive(gate="sdg", qubits=(bit,)))
        if axis in ("X", "Y"):
            recipe.append(Primitive(gate="h", qubits=(bit,)))
    signature = _signature(name, "pauli.group_basis", (("system", q),))
    semantics = BlockSemantics(kind="pauli_readout", input=None, basis=basis,
        relation=f"local readout basis change for {label}: H on X sites, S† then H on Y sites, identity elsewhere",
        input_projector="identity", output_projector="identity", success="deterministic local basis change",
        workspace=0, restoration="system remains in the selected measurement frame", epsilon=0.,
        approximation_metric="ideal unitary action", approximation_evidence="exact primitive algebra; native roundoff unbounded",
        inverse_legal=True, control_legal=True, phase="full unitary phase preserved")
    return SelectedBlock.bind(SelectedDefinition(signature=signature, semantics=semantics,
        implementation=_source("pauli.group_basis"), choice=label, decomposition=tuple(recipe), cost_law=None,
        cost_context="ordered local basis changes on the X and Y sites of a group basis, no CX",
        construction_work=len(recipe)), constructor=_primitive_circuit)
