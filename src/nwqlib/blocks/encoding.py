"""Block encodings selected for a given operator input.

The Qiskit circuit of an encoding is constructed only when the Program's circuit is built.

References:
    Equation, theorem, section and page numbers in this module refer to the version that
    each entry names first, unless the text names another version.

    Gilyén, A., Su, Y., Low, G. H., & Wiebe, N. (2019). Quantum singular value
    transformation and beyond: exponential improvements for quantum matrix arithmetics.
    STOC 2019. arXiv:1806.01838v1
"""

from dataclasses import replace
from math import isfinite
from uuid import uuid4

from nwqlib.core.records import Float64, Source
from nwqlib.evidence import Evidence
from nwqlib.ir import Binding
from nwqlib.resources.records import ResourceLaw
from .records import BlockSemantics, SelectedDefinition
from .selection import SelectedBlock, _no_arguments, _signature


def _validate_encoding(operator, alpha, error, ancillas, system_qubits):
    """Reject an encoding whose widths, alpha or error bound cannot describe ``operator``.

    The system width must be log2 of the operator's power-of-two dimension,
    alpha must be finite and positive, and a supplied error bound finite and
    nonnegative. None keeps an unknown error.
    """
    dimension = operator.manifest.basis.dimension
    if (type(ancillas) is not int or ancillas < 0 or type(system_qubits) is not int or system_qubits < 0
            or dimension & (dimension-1) or dimension.bit_length()-1 != system_qubits):
        raise ValueError("selected encoding width must match its original operator basis")
    if not isfinite(alpha) or alpha <= 0 or error is not None and (not isfinite(error) or error < 0):
        raise ValueError("selected encoding alpha/error must be finite and in their stated domains")


def _encoding_record(name, *, operator, alpha, error, ancillas, system_qubits,
                     family, implementation, work, snapshot_bytes=None, census=(), query=None):
    """Build the SelectedDefinition of one block encoding of the original operator A.

    The promised relation is the (alpha, a, epsilon) block encoding of
    Gilyén, Su, Low and Wiebe, arXiv:1806.01838v1, Sec. 4.1, Definition 43
    (p. 41): ``||A - alpha (<0_a| tensor I) U (|0_a> tensor I)|| <= epsilon``.
    The formula writes the ancillas first, as the paper does. NWQLib's
    encodings place them on the low-order qubits, so in a Qiskit dense matrix,
    whose qubit 0 is the least significant index, the block is
    ``(I tensor <0_a|) U (I tensor |0_a>)``.
    An, Childs and Lin, arXiv:2312.03916v2, Appendix A.2, Definition 23
    (p. 36), is the exact case epsilon = 0 with alpha >= ||A||. Alpha and
    epsilon are in the units of the original A. A supplied Qiskit oracle
    circuit asserts this relation. Selection does not extract or verify its
    dense block.

    Args:
        name: Signature name of the block.
        operator: Checked operator input that the encoding represents.
        alpha: Positive normalization in the units of A.
        error: Operator-norm error bound epsilon in the units of A, or None when unknown.
        ancillas: Number a of encoding ancillas.
        system_qubits: System width, log2 of the operator dimension.
        family: Encoding family, such as ``dense_dilation``, ``banded`` or ``pauli_lcu``.
        implementation: ``encoding.native`` for a supplied circuit or ``encoding.planned`` for a deferred plan.
        work: Construction work units of the Qiskit definition.
        snapshot_bytes: Byte count of the copied data of a supplied circuit, or None.
        census: Named integer gate counts read by the family's CX formula.
        query: CX count per uncontrolled forward query from that formula, or None when no formula applies.

    Returns:
        The SelectedDefinition. A known ``query`` becomes one CX ResourceLaw
        whose evidence is a user assertion, because the encoding family and
        its gate counts are the caller's metadata, not a verified inventory.
    """
    source = Source(name=implementation, version="1", domain=family,
        reference="nwqlib.blocks.encoding; projected action bound to the original operator")
    semantics = BlockSemantics(kind="block_encoding", input=operator.reference,
        basis=operator.basis, relation="||A-alpha <0_a|U|0_a>|| <= epsilon",
        alpha=float(alpha), index_qubits=ancillas, input_projector="all encoding ancillas zero",
        output_projector="all encoding ancillas zero", success="projected original operator action",
        workspace=0, restoration="encoding ancillas participate in the unitary; projection selects the block",
        epsilon=None if error is None else float(error), approximation_metric="physical original-A operator norm ||A-alpha B||",
        approximation_evidence="error certificate unavailable" if error is None else
            "supplied native oracle assertion; no operator extraction" if snapshot_bytes is not None else
            "selected block-encoding constructor error in the original-A frame",
        inverse_legal=True, control_legal=True, phase="selected native global phase kept under control and inverse")
    # A planned encoding is built from the content-hashed operator by the
    # Method's deterministic selection, so the family label and the other fields
    # give identical inputs one content id in every process. A supplied circuit
    # has no content identity here and keeps a fresh label, as a supplied
    # preparation does, so an encoding with equal metadata cannot attach another
    # circuit to a selected Program.
    # shortcut: a supplied-encoding Plan gets a new id per selection; a canonical
    # digest of the snapshot circuit would make that id reproducible.
    choice = str(uuid4()) if implementation == "encoding.native" else family
    fields = dict(signature=_signature(name, implementation, (("ancillas",ancillas),("system",system_qubits))),
        semantics=semantics, implementation=source, choice=choice, decomposition=None, cost_law=None,
        cost_parameters=(Binding(parameter="system_qubits",value=system_qubits),
            Binding(parameter="encoding_ancillas",value=ancillas)),
        cost_context="selected native definition assembly; synthesis/control expansion and native object memory are separate",
        construction_work=work)
    if snapshot_bytes is not None:
        fields["cost_parameters"] += (Binding(parameter="snapshot_data_bytes",value=snapshot_bytes),)
    if query is not None:
        fields["cost_parameters"] += tuple(Binding(parameter=key,value=value) for key,value in census)
        law_source=Source(name="encoding.native.family_law",version="2" if family in ("dense_dilation","banded") else "1",domain=family,
            reference="caller-supplied family census; nwqlib.backends.resources.block_encoding_per_query_cx")
        fields["resource_laws"]=(ResourceLaw(metric="cx",basis="cx",
            value=Float64(value=query),interpretation="estimate",bindings=fields["cost_parameters"],
            evidence=Evidence(kind="user_assertion",source=law_source),
            assumptions=("per-query synthesis model of the caller-asserted family; native length not verified",
                "SBM arXiv:quant-ph/0406176v5 Table 1 QSD count, which the exact synthesis can exceed" if family=="dense_dilation" else "caller-supplied exact synthesis counts",
                "uncontrolled forward query only; controlled/adjoint synthesis remains unknown")),)
    return SelectedDefinition(**fields)


def _native_family_census(encoding):
    """Read only the named integer counts used by the family's resource formula.

    Returns ``(census, query)``: the ``(name, count)`` pairs read from the
    encoding metadata and the CX count per query from
    ``block_encoding_per_query_cx``. A family without a formula, missing
    counts or a formula value that overflows or is not finite give
    ``((), None)``. A count that is not an ordinary integer raises. The dense
    dilation reads no counts because its formula depends only on the system
    width. A banded encoding has six counts, including its QFT pairs and the
    CX of its paired-label gates, and a Pauli encoding four.
    """
    import numpy as np
    from nwqlib._validation import integer
    from nwqlib.backends.resources import block_encoding_per_query_cx

    family=encoding.implementation
    if family=="dense_dilation":
        keys=()
    elif family=="banded":
        keys=("qft_pairs","ucrz_multiplexor_gates","ucrz_basis_cx_per_gate","control_diagonal_basis_cx",
              "prep_pair_cx","paired_label_cx")
    elif family in ("pauli_lcu","multiplexed_pauli"):
        keys=("ucg_core_cx","ucg_completion_diagonal_cx","coefficient_diagonal_cx","prep_pair_cx")
    else:
        return (),None
    counts={}
    if keys:
        source=encoding.metadata
        if type(source) is not dict:
            return (),None
        if family=="banded":
            source=source.get("periodic_gate_counts",source)
        if type(source) is not dict or any(key not in source for key in keys):
            return (),None
        for key in keys:
            value=source[key]
            if not isinstance(value, (int, np.integer)):
                raise ValueError(f"{key} requires an ordinary integer scalar")
            counts[key]=integer(value,key,0)
    try:
        query=block_encoding_per_query_cx(counts,implementation=family,system_qubits=encoding.system_qubits)
    except OverflowError:
        return (),None
    if query is None or not isfinite(query):
        return (),None
    return tuple(counts.items()),query


def select_block_encoding(name, encoding, *, operator, max_bytes=None):
    """Wrap a block-encoding circuit you built as a block that a Program can call.

    Pass a `BlockEncoding`, for example from
    [`build_block_encoding`][nwqlib.subroutines.block_encoding.build_block_encoding],
    and the operator input A it encodes. The block declares the
    `(alpha, a, epsilon)` block encoding of Gilyén et al. (2019), Sec. 4.1,
    Definition 43 (p. 41), with alpha and epsilon in the units of A:

        ||A - alpha (<0_a| tensor I) U (|0_a> tensor I)|| <= epsilon

    The formula writes the ancillas first, as the paper does. NWQLib's
    encodings place them on the low-order qubits, so in a Qiskit dense matrix
    the block is `(I tensor <0_a|) U (I tensor |0_a>)`.

    The relation and the error are the caller's assertion. This function
    checks the widths, alpha and the domain of the error, and does not extract
    or verify the dense block. The circuit is copied once, so an encoding with
    equal shapes or metadata cannot attach another circuit to the block later.

    When the family and gate counts of the encoding are known (dense
    dilation, banded, Pauli LCU or multiplexed Pauli), the block carries an
    estimate of CX gates per query from them. The estimate is recorded as the
    caller's assertion, not as a verified gate count. Qiskit is imported only
    by this call.

    The block keeps only three structural properties from the metadata of the
    encoding, each True, False or None (unknown):

    - `"target_operator_is_hermitian"`: A is Hermitian.
    - `"encoded_operator_is_hermitian"`: the encoded block is Hermitian.
    - `"full_unitary_involution"`: the whole circuit unitary U satisfies
      `U = U^dagger`, so `U @ U = I`.

    The builders of `nwqlib.subroutines.block_encoding` derive them from the
    construction. For a circuit you supply, they are your assertion, as the
    relation is. QSP Hamiltonian evolution reads the first two, and a direct
    quantum walk on U needs the third.

    Args:
        name (str): Signature name of the block.
        encoding (BlockEncoding): The encoding circuit and its metadata.
        operator (OperatorInput): The operator input A.
        max_bytes (int | None): Default `None`, the physical memory of this computer. Limit on
            the coarse byte estimate of the copied circuit, which counts 256
            bytes per instruction and qubit of each copied circuit plus the
            parameter data of gates other than Qiskit's standard gates.

    Returns:
        block (SelectedBlock): The block, with ports `ancillas` (a qubits, omitted when
            a = 0) and `system`.

    Raises:
        TypeError: If `encoding` is not a `BlockEncoding`.
        ValueError: If any of these holds:

            - the circuit width is not ancillas plus system qubits
            - the system width is not log2 of A's power-of-two dimension
            - alpha is not finite and positive
            - a given error bound is not finite and nonnegative
            - a structural property is not True, False or None
            - the properties declare an involution whose encoded block is not
              Hermitian
    """
    from nwqlib.subroutines.block_encoding.core import STRUCTURE_FACT_KEYS, BlockEncoding
    from ._qiskit_intake import snapshot_circuit

    if type(encoding) is not BlockEncoding:
        raise TypeError("select_block_encoding requires a native BlockEncoding")
    if encoding.circuit.num_qubits != encoding.num_ancillas+encoding.system_qubits:
        raise ValueError("native encoding circuit differs from its declared widths")
    _validate_encoding(operator, encoding.alpha, encoding.error_bound, encoding.num_ancillas, encoding.system_qubits)
    facts = {key: encoding.metadata[key] for key in STRUCTURE_FACT_KEYS if key in encoding.metadata}
    if any(type(value) not in (bool, type(None)) for value in facts.values()):
        raise ValueError("encoding structural facts must be True, False or None")
    # A unitary involution is Hermitian, and so is every compression of it.
    if facts.get("full_unitary_involution") is True and facts.get("encoded_operator_is_hermitian") is False:
        raise ValueError("an involutory encoding unitary cannot have a non-Hermitian encoded block")
    census,query = _native_family_census(encoding)
    circuit,data_bytes = snapshot_circuit(encoding.circuit, max_bytes=max_bytes)
    record = _encoding_record(name, operator=operator, alpha=encoding.alpha, error=encoding.error_bound,
        ancillas=encoding.num_ancillas, system_qubits=encoding.system_qubits,
        family=encoding.implementation, implementation="encoding.native", work=len(circuit.data),
        snapshot_bytes=data_bytes,census=census,query=query)
    return SelectedBlock.bind(record, payload=replace(encoding, circuit=circuit, metadata=facts),
                              constructor=_encoding_circuit)


def construct_block_encoding(block, *, max_bytes=None, max_work=None):
    """Construct the exact selected encoding, only when its Qiskit circuit is built.

    The builder checks its known construction arrays before dense completion
    or multiplexor table allocation, against the physical memory by default
    and with no work limit unless one is given. This does not bound
    undocumented Qiskit workspace.
    """
    from nwqlib.subroutines.block_encoding.core import build_block_encoding_from_plan

    if block.record.implementation.name == "encoding.native":
        return block._payload
    if block.record.implementation.name == "encoding.planned":
        return build_block_encoding_from_plan(block._payload, max_bytes=max_bytes, max_work=max_work)
    raise ValueError("selected block is not a registered native/deferred encoding")


def _encoding_circuit(block, arguments, method_context):
    _no_arguments(arguments)
    return construct_block_encoding(block).circuit


def _select_planned_encoding(name, plan, *, operator, dense_svd_selected=False):
    """Bind the plan that the Method selected to a block.

    No Qiskit circuit is built.
    """
    _validate_encoding(operator, plan.alpha, plan.error_bound, plan.num_ancillas, plan.system_qubits)
    n, a = plan.system_qubits, plan.num_ancillas
    size = (2 << n)**2 if plan.implementation=="dense_dilation" else (1 << a)*max(1,n)
    # Dense completion counts 8D^3 for the SVD and D^3 for the complement,
    # D = 2**n. A method that already selected the SVD frames omits the first
    # term. ENGINEERING_CONSTANTS.md, "Dense block-encoding arrays and work".
    # Table families charge 32 work units for each of the 2**a*max(1,n)
    # (label, system qubit) table entries, times max(1,n) system qubits, that
    # is 32*2**a*max(1,n)**2, the same law the block-encoding builder checks
    # against max_work. The untuned coefficient 32 is registered in
    # ENGINEERING_CONSTANTS.md.
    work = (1 if dense_svd_selected else 9)*(1 << n)**3 if plan.implementation=="dense_dilation" else 32*size*max(1,n)
    record = _encoding_record(name, operator=operator, alpha=plan.alpha, error=plan.error_bound,
        ancillas=a, system_qubits=n, family=plan.implementation, implementation="encoding.planned",work=work)
    return SelectedBlock.bind(record, payload=plan, constructor=_encoding_circuit)
