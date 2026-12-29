"""Signed Chebyshev moments of the Plan's input operator from one shared Program.

Write H=center*I+alpha*K, where the spectrum of K lies in [-1,1], and recover
physical Ritz values as center+alpha*x (the shift and rescaling of Oumarou et
al., arXiv 2603.15552v1, Section 2, Eqs. (1) and (4)). The trial space
span{T_k(K)|psi>, k<m} equals the power Krylov space of H, and its Gram and
projected matrices need only the moments mu_k=<psi|T_k(K)|psi>, k<2m
(Kirby, Motta and Mezzacapo, arXiv 2208.00567v4, Section 3.1, Eqs. (13), (14)
and (20)). numerical.py assembles and solves them.

For Pauli input, center is the identity coefficient and alpha=sum_j abs(c_j)
over the nonidentity terms, so K=sum_j (c_j/alpha) P_j is a signed Pauli sum
with unit L1 norm, the encoding of Kirby et al., Section 2.1, Eqs. (2)-(4).
A moment of degree k is read on the walk state after floor(k/2) walk steps
RU, where U is the signed SELECT and R=G(2|0><0|-I)G^dagger reflects about
the coefficient state G|0> (Lemma 1, Eqs. (6)-(7), and Eq. (24)). Even
degrees measure R and odd degrees measure U (Eq. (26)). Exact probabilities
record every requested moment along one walk trajectory
(_trajectory_program). Sampled counts prepare each moment setting
independently.

The odd readout is NWQLib's coherent SELECT-basis readout. A label-controlled
basis change turns every P_i into a Z-type parity, so one sampled setting per
odd degree, or one trajectory point, measures the whole of U, and each shot
returns one signed outcome. Kirby's Section 3.1, step 3 instead measures one
term, or one group of compatible Pauli bases, per setting. Both estimate the
same <U>. The cost is the label-controlled basis change, whose table-size
limit is in ENGINEERING_CONSTANTS "Chebyshev Lanczos defaults".

References:
    Equation, theorem, section and page numbers in this module refer to the version that
    each entry names first, unless the text names another version.

    Kirby, W., Motta, M., & Mezzacapo, A. (2023). Exact and efficient Lanczos method on
    a quantum computer. Quantum, 7, 1018. arXiv:2208.00567v4
    doi:10.22331/q-2023-05-23-1018

    Oumarou, O., Ollitrault, P. J., Polla, S., & Gogolin, C. (2026). Optimizing and
    Comparing Quantum Resources of Statistical Phase Estimation and Krylov Subspace
    Diagonalization. arXiv:2603.15552v1
"""

from nwqlib._limits import ResourceLimitError, exceeds, memory_limit
from nwqlib._validation import MAX_COUNT, AnalysisReal

from math import fsum
from typing import Annotated, ClassVar, Literal
from pydantic import Field

from nwqlib.algorithms.protocol import Method, AlgorithmDescriptor, ApplicabilityError
from nwqlib.algorithms._eigen_inputs import (
    eigen_operator,
    eigen_state,
    state_direction,
    preparation_requirements,
    gershgorin_frame,
)
from nwqlib.algorithms._eigen_support import sampled_counts
from nwqlib.blocks import (
    SelectedConstruction,
    select_preparation,
    select_signed_pauli,
    select_pauli_preparation,
    select_pauli_readout,
    select_zero_reflection,
    transform_block,
)
from nwqlib.core.planning import (
    Experiment,
    ObservationPoint,
    ObservationSpec,
    Plan,
    ReadoutDetails,
    ReadoutView,
    readout_shape,
)
from nwqlib.core.analysis import capture_analysis_origin
from nwqlib.core.records import InputRef, Record, Source, PositiveInt, Real, _ConstructorDisplay
from nwqlib.ir import (
    Allocate,
    Binding,
    BlockCall,
    ClassicalValue,
    Definition,
    ExprRef,
    Expression,
    Measure,
    MeasurementBatch,
    MetadataRef,
    Parameter,
    ParameterRef,
    PortMap,
    Program,
    Register,
    Release,
    Repeat,
    Sequence,
    Setting,
)
from nwqlib.operators.access import _check_bytes
from nwqlib.operators.inputs import _pauli_identity_bytes, ingest_pauli_masks
from nwqlib.problems.records import StateData
from .records import LanczosReconstruction, LanczosResult, MomentSetting, MomentStatistics
from .readout import LanczosReadout

METHOD = Source(
    name="chebyshev_lanczos",
    version="6",
    domain="signed Chebyshev projected eigenvalue",
    reference="Kirby, Motta and Mezzacapo, Quantum 7, 1018 (2023), arXiv:2208.00567v4, Eqs. 24-27",
)
DESCRIPTOR = AlgorithmDescriptor(
    method=METHOD.name,
    version=METHOD.version,
    problem_families=("eigenproblem",),
    output_families=("eigenvalue",),
    access_families=("pauli", "dense", "csr", "csc"),
    references=(METHOD,),
    limitations=("projected Ritz estimate does not establish ground identification",),
)

class ChebyshevSubspace(Record):
    """Record whose content hash identifies one trial space span{T_k(K)|psi>, k<m}.

    The operator, reference state, dimension m, affine frame (center, alpha)
    and operator access identify the space and its Chebyshev coordinates. A
    Problem that names another subspace is rejected during planning rather
    than silently reinterpreted.
    """

    operator: InputRef
    reference: InputRef
    m: PositiveInt
    center: Real
    alpha: Real
    access: InputRef


class SensitivitySampling(_ConstructorDisplay, Record):
    """Two-stage shot allocation for `Lanczos`, weighted by each moment's effect on the energy.

    A pilot stage spends about `pilot_fraction` of the shots uniformly. One
    allocation decision then weights the main stage by each moment's
    absolute energy derivative times its estimated single-shot standard
    deviation. Oumarou et al. (2026), Section 3.3.2, p. 29 after Eq. (60),
    suggest measuring preliminary moments on hardware. Their simulation
    weights only by the absolute derivative at noiseless moments. NWQLib
    estimates the weights from pilot data and uses only main-stage moments
    for the final estimate.

    Build it with keyword arguments, for example
    `SensitivitySampling(total_shots=1400, pilot_fraction=0.2)`, and pass it
    as `Lanczos(sampling=...)`. Both arguments are required. It replaces
    `shots=`, which must then be omitted, and it conflicts with classical
    execution. Because the main stage allocates its shots from the pilot,
    `prepare(plan, settings="all")` is rejected, and `prepare(plan)` prepares
    the next [setting](../../glossary.md#setting).

    The weights `abs(g_k)*sqrt(v_k)`, the pilot floor and the fallback rules
    are NWQLib's choices, described in the
    [Lanczos guide](../../algorithms/lanczos_guide.md). Here g_k is the local
    energy derivative and v_k the per-shot variance of moment k. The
    allocation is an empirical rule, not a proven optimum.

    Attributes:
        total_shots: Required. Positive number of shots across both stages
            and all settings, at least four per setting.
        pilot_fraction: Required, strictly between 0 and 1. Requested pilot
            share of `total_shots`, adjusted so that each stage keeps two
            shots per setting.
    """

    total_shots: PositiveInt
    pilot_fraction: Annotated[Real, Field(gt=0, lt=1)]


def sensitivity_split(sampling, settings):
    """Return the ``(pilot, main)`` shots of ``SensitivitySampling`` for k settings.

    The pilot takes ``min(max(int(B*f), 2k), B - 2k)``, the binary64 product
    of B = ``total_shots`` and f = ``pilot_fraction`` truncated toward zero,
    raised or lowered so that each stage keeps two shots per setting, and the
    main stage takes the rest, so the two add up to B. FixedGCIM and QFD
    round the exact rational product instead (``gcim.pencil_sampling.pilot_split``),
    and the two rules can differ by one shot: B = 100, f = 0.3 and k = 3 give
    a pilot of 30 here and 29 there, because the binary64 product 0.3*100 is
    exactly 30.0 while the stored f is slightly below 0.3. With k = 0 nothing
    is measured and both are zero.

    One setting of a stage requests at most L = 2**63 - 1 shots, the count
    limit of a counts readout, so a stage of k settings can spend at most kL.
    A budget above 2kL is refused before the binary64 product, and a pilot
    or main stage above kL after the split. Both refusals come before any
    measurement. B itself may exceed L. Whether each main setting fits is
    known only from the main allocation (``workflow.execute_sensitivity``).

    Raises:
        ValueError: If k > 0 and B < 4k, or a stage needs more than kL
            shots, before any measurement.
    """
    if not settings:
        return 0, 0
    check_sensitivity_minimum(sampling, settings)
    limit = settings * MAX_COUNT
    if sampling.total_shots > 2 * limit:
        raise ValueError(f"SensitivitySampling.total_shots={sampling.total_shots} exceeds two stages of {settings} "
                         f"settings at {MAX_COUNT} shots each, the most one setting can request")
    pilot = min(max(int(sampling.total_shots * sampling.pilot_fraction), 2 * settings),
                sampling.total_shots - 2 * settings)
    for stage, shots in (("pilot", pilot), ("main", sampling.total_shots - pilot)):
        if shots > limit:
            raise ValueError(f"the {stage} stage of SensitivitySampling.total_shots={sampling.total_shots} needs "
                             f"{shots} shots for {settings} settings, more than {settings} times {MAX_COUNT}, the "
                             "most one setting can request. Lower total_shots or change pilot_fraction")
    return pilot, sampling.total_shots - pilot


def check_sensitivity_minimum(sampling, settings):
    """Refuse a ``SensitivitySampling`` budget below two pilot and two main shots for each of ``settings`` k > 0.

    ``Lanczos.plan`` calls it once the measured degrees are known and none
    that the pencil needs is missing, and ``sensitivity_split`` before it
    splits, so no Plan that the Run would refuse for this reason exists.

    Raises:
        ValueError: If ``total_shots`` is below 4k, naming 4k, k,
            ``total_shots`` and the remedy.
    """
    if sampling.total_shots < 4 * settings:
        raise ValueError(f"SensitivitySampling.total_shots must be at least 4k = {4 * settings} shots for k = "
                         f"{settings} measured moment settings, two pilot and two main shots each, but is "
                         f"{sampling.total_shots}. Raise total_shots to at least {4 * settings}")


def missing_degrees(known, measured, krylov_dimension):
    """The degrees of 0 to 2d - 1, for d = ``krylov_dimension``, that are neither in ``known`` nor in ``measured``.

    The two stages of ``SensitivitySampling`` form the Krylov pencil of
    dimension d from these moments, each known exactly or measured by one
    of the Plan's settings.
    """
    return tuple(degree for degree in range(2 * krylov_dimension) if degree not in known and degree not in measured)


def missing_sensitivity_moments(reconstruction):
    """The degrees that ``SensitivitySampling`` needs and the Plan neither knows nor measures (``missing_degrees``).

    ``Lanczos.plan``, ``Lanczos.measurements`` and the stages read this one
    rule, so a Plan that the Run would refuse is never counted as a complete
    run.
    """
    return missing_degrees(reconstruction.known_moments, set(reconstruction.moment_indices),
                           reconstruction.krylov_dimension)


def missing_moments_reason(missing):
    """The reason, in one sentence, that SensitivitySampling cannot run without the moment degrees ``missing``."""
    return (f"SensitivitySampling needs every Chebyshev moment up to degree 2d - 1, and the Plan neither knows nor "
            f"measures degrees {', '.join(map(str, missing))}. Plan with degrees=None, which measures them all")


# Fixed bookkeeping allowance of one simultaneous phase, and the fixed
# allowance per newly owned rank-one or rank-two ndarray, on the qualified
# native stack, that is, checked by measurement (centered_operator_bytes,
# ENGINEERING_CONSTANTS "Chebyshev Lanczos defaults" and its term "qualified").
H0 = 65536
ARRAY_FIXED_BYTES = 256


def centered_operator_bytes(table, readout):
    """Return (caller, ingestion) bytes of the SELECT/K helper beyond the supplied table and readout.

    With q qubits, W = ceil(q/64) words per mask and J = len(readout.rows)
    used rows, the four buffers that the caller allocates are the physical
    coefficients (8J), the x and z words of the used rows (8JW each) and the
    complex128 coefficient copy (16J), J*(16*W+24) data bytes, plus a
    256-byte fixed allowance each. The logical size bound of the ingestion
    beyond the caller's arrays is J*(4*(16*W+16)+S(q))+(q+8)//8 with
    S(q) = _pauli_identity_bytes(q). It covers the input copy, the later
    merged and output term arrays of _coalesced_input, and the share of the
    content-hash serialization. Integer products stay Python integers.
    """
    q = table.num_qubits
    W = table.x.shape[1]
    J = len(readout.rows)
    caller = J*(16*W+24) + 4*ARRAY_FIXED_BYTES
    ingestion = J*(4*(16*W+16)+_pauli_identity_bytes(q)) + (q+8)//8
    return caller, ingestion


def _centered_operator(table, readout, *, scaled, max_bytes):
    """Ingest the used nonidentity rows of a packed Pauli table in SELECT address order.

    The x/z words of the rows readout.rows are ingested unchanged, without
    label strings, with their physical coefficients c_j (scaled=False, the
    signed SELECT) or c_j/alpha (scaled=True, the classical K). Source term
    order is kept, no term is pruned and the identity is left out.

    This function checks the caller's copies of the used masks and
    coefficients, together with the size bound of the mask ingestion,
    against max_bytes before allocating them. With J used rows and W words
    per mask, the four arrays of the caller contain J*(16*W+24) data bytes
    and receive a 256-byte fixed allowance each. They remain in memory
    throughout ingestion, whose own byte count excludes the caller's arrays.
    A further 65,536-byte allowance covers the phase's other fixed
    bookkeeping. The supplied table and readout are outside this additional
    count. The allowances describe the qualified software stack, checked by
    measurement, and do not bound the resident memory of the process or
    every allocation inside a dependency.

    The one check B_centered = caller + ingestion + H0
    = J*(80*W+88+S(q)) + (q+8)//8 + 1024 + 65536 bytes runs before
    ``physical`` is allocated. The ingester then receives
    max_bytes - caller - H0 as its own limit, with max_bytes None read as
    the physical memory, which keeps its rule of
    counting only bytes beyond the caller's arrays without counting the
    copies twice. Separate checks of the copies and of ingestion against
    max_bytes would never establish their sum. The scaled branch keeps
    ``physical`` in memory although it is unused, so the four-buffer bound
    covers both branches.
    """
    caller, ingestion = centered_operator_bytes(table, readout)
    _check_bytes(caller+ingestion+H0, max_bytes, "Lanczos SELECT/K and mask ingestion")
    physical = table.coefficients.real[readout.rows]
    coefficients = readout.coefficients if scaled else physical
    limit = memory_limit(max_bytes)
    return ingest_pauli_masks(
        table.x[readout.rows],
        table.z[readout.rows],
        coefficients.astype(complex),
        num_qubits=table.num_qubits,
        max_bytes=None if limit is None else limit-caller-H0,
    )


def _plan_readout(operator, reconstruction, *, max_bytes):
    """Derive the readout table of a bound Pauli-input Plan from its operator.

    Returns None for matrix input. The operator must be the one the Plan
    names, and the frame and index width computed from its table must equal
    the recorded ones. Raises ValueError otherwise.
    """
    if reconstruction.enclosure_source != "pauli_l1":
        return None
    readout = LanczosReadout(operator.pauli_terms(), max_bytes=max_bytes)
    if operator.reference != reconstruction.operator or (
        readout.center, readout.alpha, readout.index_width
    ) != (reconstruction.center, reconstruction.alpha, reconstruction.num_index_qubits):
        raise ValueError("Lanczos Pauli table differs from the Plan's selected operator and frame")
    return readout


def _selected_blocks(reference, select_operator, *, a, degrees, trajectory, max_bytes):
    """Select reference PREP, signed SELECT U and, when needed, R and the odd readout.

    With more than one term, R=G(2|0><0|-I)G^dagger uses the coefficient PREP
    G, its inverse and the zero reflection (Kirby et al., arXiv:2208.00567v4,
    Eq. (6)). A single term has no index register, so R is the identity and
    the walk is U alone. An exact trajectory with odd degrees also selects
    the adjoint of the odd readout, which undoes it before the walk
    continues. It is the transform of the same readout block, so it reverses
    that block's operation sequence and takes the adjoint of each operation.
    """
    state = select_preparation("reference", reference)
    select = select_signed_pauli("select", select_operator, max_bytes=max_bytes)
    blocks = [state, select]
    if a:
        prep = select_pauli_preparation("coefficient_prep", select, max_bytes=max_bytes)
        blocks.extend(
            (
                prep,
                transform_block("coefficient_inverse", prep, adjoint=True),
                select_zero_reflection("positive_zero", a),
            )
        )
    if any(k % 2 for k in degrees):
        readout = select_pauli_readout("signed_readout", select)
        blocks.append(readout)
        if trajectory:
            blocks.append(transform_block("signed_readout_inverse", readout, adjoint=True))
    return tuple(blocks)


_READOUT_PADDING = "unused SELECT labels contribute zero; all returned observations kept"


def _moment_program(reference, select_operator, *, m, n, a, degrees, acquisition, shots, sampling, max_bytes):
    """Build the quantum Program that reads the requested moments.

    Record requested even and odd moments along the exact walk. After j
    applications of RU, the positive reflection gives mu_(2j) and the signed
    SELECT readout gives mu_(2j+1), by Kirby et al., arXiv:2208.00567v4,
    Eq. (26). The readout views leave the continuation state unchanged. The
    signed decoder assigns zero to unused SELECT addresses and does not
    renormalize probability mass. Sampled settings use independent
    preparations.

    Exact probabilities build one trajectory experiment
    (_trajectory_program). Counts build one MeasurementBatch per degree
    parity with one setting per degree k. Each setting prepares the
    reference on the system register and G|0> on the index register and
    applies floor(k/2) walk steps RU (Kirby et al., arXiv 2208.00567v4,
    Section 3.1, step 1, p. 6). An even k then applies PREP^dagger and reads
    the index register (step 2). An odd k applies NWQLib's coherent SELECT
    readout and reads the index and system registers, in place of Kirby's
    per-term step 3. With counts, each required moment setting needs a fresh
    state preparation, because the exact continuation does not furnish a way
    to measure both noncommuting observables nondestructively on one
    hardware sample.

    Args:
        reference: Reference StateInput, zero-padded to 2**n coordinates.
        select_operator: Pauli input of the used nonidentity terms in physical
            units, in SELECT address order.
        m: Trial dimension. Walk steps range over 0..m-1.
        n: System qubits.
        a: Index qubits, ceil(log2(number of terms)), zero for a single term.
        degrees: Nonempty sorted moment degrees to measure.
        acquisition: ``counts`` or ``probabilities``.
        shots: Shots per setting for scalar counts, or None under
            SensitivitySampling, whose controller binds each stage's shots, and
            for exact probabilities.
        sampling: SensitivitySampling, or None for scalar shots and exact
            probabilities.
        max_bytes: Byte limit passed to block selection.

    Returns:
        (program, blocks, settings, experiments): the Program, its blocks,
        one MomentSetting per degree, and one Experiment per degree
        for counts or the one trajectory Experiment for exact probabilities.
    """
    if acquisition == "probabilities":
        return _trajectory_program(reference, select_operator, n=n, a=a, degrees=degrees, max_bytes=max_bytes)
    settings, experiments, definitions, registers, classical = [], [], [], [], []
    parameters, expressions = [], []

    def define(name, node):
        definitions.append(Definition(id=name, node=node))
        return name

    def call(name, block, ports):
        return define(
            name,
            BlockCall(
                signature=block.record.signature.name,
                ports=tuple(PortMap(port=port, wire=wire) for port, wire in ports),
            ),
        )

    # Check each readout layout before any block is selected. The Run's
    # max_data_bytes bounds the returned entries when a setting is prepared.
    for odd in {k % 2 for k in degrees}:
        readout_shape(
            kind=acquisition,
            details=ReadoutDetails(padding="unused SELECT labels have weight zero; no postselection"),
            width=a + n,
            classical_width=a + n if odd else a,
            repetitions=shots,
        )
    blocks = _selected_blocks(reference, select_operator, a=a, degrees=degrees, trajectory=False,
                              max_bytes=max_bytes)
    state, select = blocks[:2]
    if a:
        registers.append(Register(name="index", width=a))
    registers.append(Register(name="system", width=n))
    initial = [define("allocate_" + r.name, Allocate(wire=r.name)) for r in registers]
    initial.append(call("reference", state, (("system", "system"),)))
    ports = (("index", "index"), ("system", "system")) if a else (("system", "system"),)
    select_call = call("select", select, ports)
    if a:
        coefficient_prep, inverse, reflection = blocks[2:5]
        p = call("coefficient_prep", coefficient_prep, (("system", "index"),))
        inv = call("coefficient_inverse", inverse, (("system", "index"),))
        refl = call("positive_zero", reflection, (("system", "index"),))
        initial.append(p)
        # In circuit order SELECT, PREP^dagger, zero reflection, PREP:
        # the operator RU with R=G(2|0><0|-I)G^dagger.
        walk_children = (select_call, inv, refl, p)
    else:
        walk_children = (select_call,)
    define("initial", Sequence(children=tuple(initial)))
    define("walk", Sequence(children=walk_children))
    parameters.append(Parameter(name="walks", domain="integer", lower=0, upper=m - 1))
    expressions.append(Expression(id="walk_count", value=ParameterRef(parameter="walks")))
    define(
        "walk_power",
        Repeat(body="walk", count=ExprRef(expression="walk_count")),
    )
    # Stage labels distinguish sampled pilot/main data.
    parameters.append(Parameter(name="stage", domain="integer", lower=0, upper=1))
    parameters.append(
        Parameter(
            name="shots",
            domain="integer",
            lower=1,
            upper=sampling.total_shots if sampling else shots,
        )
    )
    expressions.append(
        Expression(id="shot_count", value=ParameterRef(parameter="shots"))
    )
    repetitions = ExprRef(expression="shot_count")
    if any(k % 2 for k in degrees):
        readout = blocks[-1]
        read = call("signed_readout", readout, ports)
    roots = []
    releases = tuple(define("release_" + r.name, Release(wire=r.name)) for r in registers)
    for wire, width in (("index", a), ("system", n)):
        if width:
            classical.append(
                ClassicalValue(name=wire + "_bits", dtype="bits", width=width)
            )
            define("measure_" + wire, Measure(wire=wire, result=wire + "_bits"))
    for odd in (1, 0):
        selected_degrees = tuple(k for k in degrees if k % 2 == odd)
        if not selected_degrees:
            continue
        tag = "odd" if odd else "even"
        # For even k, PREP^dagger followed by the all-zero index test
        # reads R (Kirby et al., arXiv:2208.00567v4, Section 3.1, step 2).
        tail = (read,) if odd else (inv,)
        children = ["initial", "walk_power", *tail]
        qubits = tuple(range(a + n if odd else a))
        for wire in (["index"] if a else []) + (["system"] if odd else []):
            children.append("measure_" + wire)
        define(tag + "_body", Sequence(children=(*children, *releases)))
        batch_settings = []
        for index, degree in enumerate(selected_degrees):
            name = f"moment_{degree}"
            setting = MomentSetting(
                degree=degree,
                experiment=name,
                walk_steps=degree // 2,
                readout="select" if odd else "reflection",
                qubits=qubits,
                histogram_width=a + n,
            )
            settings.append(setting)
            metadata = MetadataRef(
                format=METHOD,
                data=InputRef(
                    identity=setting.content_id,
                    representation="signed moment readout",
                    source=METHOD,
                ),
            )
            batch_settings.append(
                Setting(
                    label=name,
                    bindings=(Binding(parameter="walks", value=degree // 2),),
                    metadata=metadata,
                )
            )
            experiments.append(
                Experiment(
                    name=name,
                    batch=tag,
                    setting_index=index,
                    readout=ReadoutDetails(padding=_READOUT_PADDING),
                )
            )
        roots.append(
            define(
                tag,
                MeasurementBatch(
                    body=tag + "_body",
                    settings=tuple(batch_settings),
                    observation_kind=acquisition,
                    repetitions=repetitions,
                ),
            )
        )
    define("root", Sequence(children=tuple(roots)))
    # Scalar shots bind stage 0 and the per-setting count once.
    # SensitivitySampling leaves both open for its controller.
    bindings = [] if sampling else [
        Binding(parameter="stage", value=0),
        Binding(parameter="shots", value=shots),
    ]
    program = Program(
        root="root",
        definitions=tuple(definitions),
        registers=tuple(registers),
        classical=tuple(classical),
        parameters=tuple(parameters),
        expressions=tuple(expressions),
        bindings=tuple(bindings),
        signatures=tuple(b.record.signature for b in blocks),
    )
    return program, blocks, settings, experiments


def _trajectory_program(reference, select_operator, *, n, a, degrees, max_bytes):
    """Build the one exact trajectory that reads every requested moment along one walk.

    The body is the initial preparation, the reference on the system
    register and G|0> on the index register, followed by
    max floor(k/2) walk steps RU, so a degree subset stops at its
    largest requested floor(k/2). A single exact trajectory needs one initial
    preparation and m-1 walks to obtain mu_0,...,mu_(2m-1), where the
    independent circuits of the sampled route use
    sum_(k=1)^(2m-1) floor(k/2) = m(m-1) walks (7 and 56 at m=8). The ratio
    m is a walk-count ratio, not a measured wall-time speedup.

    After j walks the schedule declares one point per requested degree,
    the even view for 2j and the odd view for 2j+1, each a probability
    marginal read through a reversible readout view. With
    |psi_j> = W^j |G>|phi>, W = RU, R W R = W^dagger and R psi_0 = psi_0
    give <psi_j|R|psi_j> = mu_(2j) and <psi_j|U|psi_j> = mu_(2j+1)
    (Kirby, Motta and Mezzacapo, arXiv:2208.00567v4, Eq. (26), printed
    page 6, following Eqs. (23)-(25)).

    Even view: apply PREP^dagger (``coefficient_inverse``) to the a index
    qubits, save their probabilities, then apply the same PREP
    (``coefficient_prep``) before continuing. The decoder gives
    2*p_zero - p_total, which measures R because PREP|0> = |G>. Odd view:
    apply the label-controlled basis change B = sum_l |l><l| (x) B_l
    (``signed_readout``), save the index and system probabilities, then
    apply B^dagger (``signed_readout_inverse``). The observed operator is
    U_read = sum_(l<L) |l><l| (x) sign(c_l) P_l, which equals U on the ideal
    active subspace. A padded address returns zero, and its raw mass is
    kept rather than converted to the whole unitary SELECT expectation.

    Views at one boundary each start from the restored continuation state,
    and the final observation needs no inverse when nothing follows it. The
    odd view's inverse is the adjoint of the forward table, target by target
    (``qiskit_compat.inverse_realized_gate``), represented as the
    multiplexer of the adjoint matrices, or as the adjoint matrix unitary
    for a target without controls. A backend that decomposes these instructions further needs a
    separate error analysis. For the represented pair write
    E = B_inv B - I and eps_B >= ||E||_2, the operator norm on all a+n
    wires including padded addresses. With x the
    state before the tail, e_f the error made while applying B and e_b the
    error while applying B_inv, the restored computed state satisfies
    x_after = B_inv(B x + e_f) + e_b = (I + E) x + B_inv e_f + e_b and
    ||x_after - x||_2 <= eps_B ||x||_2 + ||B_inv||_2 ||e_f||_2 + ||e_b||_2.
    The inverse norm factor is necessary when the binary64 inverse matrices
    are not exactly unitary, and saving the marginal contributes no term.
    For the adjoint table built this way, the remaining represented residual
    is the Gram defect of the binary64 table. With h = fl(1/fl(sqrt(2))) and
    s = 2 h^2, the two-step computation of ``_semantic.pauli_readout_basis``,
    the binary64 matrices H and H S^dagger have Gram matrix s I and the identity
    has Gram matrix I, so an address whose label has p_c X/Y factors has
    B_c^dagger B_c = s^(p_c) I and
    ||B^dagger B - I||_2 = max_c |s^(p_c) - 1| = 1 - s^(p_max), since s < 1,
    with ||B|| <= 1 and p_c = 0 on padding. These terms bound the
    represented matrices, not Aer's state-vector execution.

    Relative to the same walk with the readout excursions removed,
    with intervening ideal steps of norm at most one and a reference state
    of norm at most one, the construction-only difference b obeys
    b_(i+1) <= (1 + eps_i) b_i + eps_i, b_0 = 0, so
    b_k <= prod_(i in O(k)) (1 + eps_i) - 1, where O(k) is the set of odd
    views whose inverses execute before the save for moment k. The
    recurrence follows from (I + E_i)(psi + v) - psi = v + E_i psi + E_i v.
    Other nonidentity readout pairs, including any nonzero represented
    even-pair residual, enter the same product. For the full degree
    schedule |O(k)| = floor(k/2), and a subset schedule counts the views
    that precede the save. The diagonal signed score D_k of either
    view has ||D_k|| <= 1, so for a unit-norm or contractive reference state
    psi and state error v the saved moment changes by at most
    2 ||v||_2 + ||v||_2^2, and the construction-only contribution of the
    preceding odd views is at most 2 b_k + b_k^2 when the current tail is
    contractive. ``readout.reduce_moments`` states how these terms enter
    the comparison with separately prepared moments.

    When both execute, a tail with d native operations and an inverse with
    the same count add 2d operations to the native operation count G of the
    preparation record (``PreparedArtifact.probability_window``), and
    ``d_forward + d_inverse`` when their respective native operation counts
    ``d_forward`` and ``d_inverse`` differ.

    Each point's position is the number of bound logical operations before
    it, one operation per bound call (the circuit-construction convention of
    PreparedArtifact.body_length). The body has no measurement register,
    and the trajectory declares zero shots. Planning checks the layout of the whole
    declared schedule with readout_shape before the blocks are chosen, and
    each point's marginal is one exact probability marginal. The Run's
    max_data_bytes bounds the marginals when the trajectory is prepared, and
    the simulator's memory allowance bounds the simulated state. An
    over-budget schedule is rejected, never replaced by fewer points or
    another route. A backend without trajectory
    views rejects the Plan before work.

    Returns:
        (program, blocks, settings, experiments), with one MomentSetting per
        degree naming its point and the one direct trajectory Experiment.
    """
    walks = max(k // 2 for k in degrees)
    requested = set(degrees)
    width = a + n
    even_wires, odd_wires = tuple(range(a)), tuple(range(width))
    # Bound calls of the initial preparation and of one walk step, in circuit
    # order. The walk applies SELECT, PREP^dagger, the zero reflection and PREP:
    # the operator RU with R=G(2|0><0|-I)G^dagger.
    initial_calls = ("reference", "coefficient_prep") if a else ("reference",)
    walk_calls = ("select", "coefficient_inverse", "positive_zero", "coefficient_prep") if a else ("select",)
    even_view = ReadoutView(tail="coefficient_inverse", inverse="coefficient_prep", wires=even_wires) if a else None
    odd_view = ReadoutView(tail="signed_readout", inverse="signed_readout_inverse", wires=odd_wires)
    points = []
    for j in range(walks + 1):
        position = len(initial_calls) + j * len(walk_calls)
        if 2 * j in requested:
            points.append(ObservationPoint(id=f"moment_{2 * j}", position=position, kind="probabilities",
                                           qubits=even_wires, view=even_view))
        if 2 * j + 1 in requested:
            points.append(ObservationPoint(id=f"moment_{2 * j + 1}", position=position, kind="probabilities",
                                           qubits=odd_wires, view=odd_view))
    observation = ObservationSpec(kind="trajectory", positions=tuple(points), padding=_READOUT_PADDING)
    # Check the whole schedule before any block is selected.
    readout_shape(kind="trajectory", details=observation, width=width, classical_width=0, repetitions=1)
    blocks = _selected_blocks(reference, select_operator, a=a, degrees=degrees, trajectory=True,
                              max_bytes=max_bytes)
    selected = {block.record.signature.name: block for block in blocks}
    definitions, registers = [], []

    def define(name, node):
        definitions.append(Definition(id=name, node=node))
        return name

    if a:
        registers.append(Register(name="index", width=a))
    registers.append(Register(name="system", width=n))
    allocations = tuple(define("allocate_" + r.name, Allocate(wire=r.name)) for r in registers)
    ports = {"reference": (("system", "system"),)}
    for name in ("select", "signed_readout", "signed_readout_inverse"):
        ports[name] = (("index", "index"), ("system", "system")) if a else (("system", "system"),)
    for name in ("coefficient_prep", "coefficient_inverse", "positive_zero"):
        ports[name] = (("system", "index"),)
    for name, block in selected.items():
        define(name, BlockCall(signature=block.record.signature.name,
                               ports=tuple(PortMap(port=port, wire=wire) for port, wire in ports[name])))
    define("initial", Sequence(children=(*allocations, *initial_calls)))
    define("walk", Sequence(children=walk_calls))
    define("walk_power", Repeat(body="walk", count=walks))
    releases = tuple(define("release_" + r.name, Release(wire=r.name)) for r in registers)
    define("root", Sequence(children=("initial", "walk_power", *releases)))
    program = Program(
        root="root",
        definitions=tuple(definitions),
        registers=tuple(registers),
        classical=(),
        parameters=(),
        expressions=(),
        bindings=(),
        signatures=tuple(b.record.signature for b in blocks),
    )
    settings = [
        MomentSetting(
            degree=k,
            experiment="trajectory",
            point=f"moment_{k}",
            walk_steps=k // 2,
            readout="select" if k % 2 else "reflection",
            qubits=odd_wires if k % 2 else even_wires,
            histogram_width=len(odd_wires if k % 2 else even_wires),
        )
        for k in degrees
    ]
    experiment = Experiment(name="trajectory", setting="trajectory", observation=observation)
    return program, blocks, settings, [experiment]


class Lanczos(Method):
    """Chebyshev Lanczos method for the smallest eigenvalue of an `Eigenproblem`.

    The result is a
    [`LanczosResult`][nwqlib.algorithms.lanczos.records.LanczosResult] whose
    `eigenvalue` is the lowest Ritz value of the target in the trial space
    `span{T_k(K)|psi>, k<m}` (Kirby et al. (2023), Section 3.1). Here
    `|psi>` is the initial state, and `K = (A - center*I) / alpha` is `A`
    shifted and scaled so that its spectrum lies in [-1, 1]
    (Oumarou et al. (2026), Section 2, Eqs. (1) and (4)). A projected Ritz
    value does not identify the ground state.

    Build it with keyword arguments and pass it as `method=`, for example
    `solve(Eigenproblem(A=matrix), method=Lanczos(krylov_dimension=4))`.
    Every argument is optional.

    Quantum execution obtains the moments through the qubitized walk, and
    classical execution evaluates the same moments with the three-term
    recurrence. Both feed one projected solve.

    The options `overlap_cutoff`, `cutoff_policy`, `noise_multiplier` and
    `overlap_fail_prob` can be changed after the run with
    `result.analyze(...)`, which reuses the same moments. The
    [Lanczos guide](../../algorithms/lanczos_guide.md) describes the construction,
    the cutoff analysis and sensitivity sampling.

    Attributes:
        initial_state: Default `None`. Reference state `|psi>`. `None` draws
            a random reference state from the method random-number stream of
            the [Plan](../../glossary.md#plan), so the same seed reproduces
            it. The drawn state is a random product state when the dimension
            is a power of two and a random complex Gaussian vector otherwise.
            A [Problem](../../glossary.md#problem) with an explicit `sector`
            requires a supplied state.
        krylov_dimension: Default `None`, which selects `min(8, d)` for
            problem dimension d. Trial dimension m, a positive integer that
            must not exceed d.
        degrees: Default `None`, which requests every degree 1 to 2m-1.
            Distinct positive moment degrees below 2m.
        overlap_cutoff: Default `None`. Positive cutoff on the Gram (overlap)
            eigenvalues, a finite Python or NumPy real number, and a
            boolean is refused. `None` uses `cutoff_policy`, or the
            numerical floor `1e-12` for exact moments.
        cutoff_policy: Default `"empirical"`, which selects empirical noise
            filtering. `"confidence"` selects explicit confidence
            regularization. Neither establishes the accuracy of the Ritz
            energy.
        noise_multiplier: Default `1.0`. Positive scale of the
            empirical Gram RMS noise, a tunable exploratory threshold, a
            Python or NumPy real number, and a boolean is refused.
        overlap_fail_prob: Default `0.05`, strictly between 0 and
            1. Tail probability of the reported Gram sampling bound under
            independent bounded shots, a Python or NumPy real number, and
            a boolean is refused.
        sampling: Default `None`. A two-stage
            [`SensitivitySampling`][nwqlib.algorithms.lanczos.method.SensitivitySampling]
            shot allocation. It conflicts with `shots=` and with classical
            execution.
        max_bytes: Default `None`, the physical memory of this computer.
            Limit on the bytes, known in advance, of the input, the moments
            and the projected numerical workspace.
        max_products: Default `None`, no limit. Optional limit on
            the counted scalar work of the classical preparation of the
            reference state and of the Chebyshev recurrence, including the
            operator actions and the vector operations.
        input_conversion: Default `"auto"`, which keeps Pauli access and,
            for quantum execution, converts explicit dense matrices of
            original dimension at most 16 to Pauli access. Classical
            execution keeps the supplied matrix representation.
            `"dense_pauli"` permits explicit dense-to-Pauli conversion, which
            quantum execution needs for sparse input and for dense input of
            dimension above 16.

    Examples:
        `H = ZZ + 0.5*(XI + IX)` on two qubits has lowest eigenvalue
        `-sqrt(2) = -1.4142135623...`, which a three-dimensional trial
        space built from `|00>` recovers on Aer with exact readout, in which
        the simulator computes probabilities without shot sampling, subject
        to numerical rounding:

        >>> from qiskit.quantum_info import SparsePauliOp
        >>> from nwqlib import Eigenproblem, solve
        >>> from nwqlib.algorithms import Lanczos
        >>> H = SparsePauliOp.from_list([("ZZ", 1), ("XI", 0.5), ("IX", 0.5)])
        >>> method = Lanczos(initial_state=[1, 0, 0, 0], krylov_dimension=3)
        >>> result = solve(Eigenproblem(A=H), method=method, seed=7)
        >>> print(round(result.eigenvalue, 10))
        -1.4142135624
    """

    schema_version: Literal[4] = 4
    initial_state: StateData | None = None
    krylov_dimension: PositiveInt | None = None
    degrees: tuple[PositiveInt, ...] | None = None
    overlap_cutoff: Annotated[AnalysisReal, Field(gt=0)] | None = None
    cutoff_policy: Literal["empirical", "confidence"] = "empirical"
    noise_multiplier: Annotated[AnalysisReal, Field(gt=0)] = 1.0
    overlap_fail_prob: Annotated[AnalysisReal, Field(gt=0, lt=1)] = 0.05
    sampling: SensitivitySampling | None = None
    max_bytes: PositiveInt | None = None
    max_products: PositiveInt | None = None
    input_conversion: Literal["auto", "dense_pauli"] = "auto"
    result_type: ClassVar[type] = LanczosResult
    _independent_points: ClassVar[bool] = True
    _additional_counts: ClassVar[bool] = True

    descriptor: ClassVar[AlgorithmDescriptor] = DESCRIPTOR

    def plan(self, problem, *, output, execution, shots, rng):
        """Choose the Chebyshev frame, the moments to obtain and the circuits that read them.

        The Plan fixes the frame `H = center*I + alpha*K` once, with the
        source of its spectral enclosure. Pauli input uses the L1 norm of the
        non-identity coefficients (`"pauli_l1"`), which gives K the unit L1
        norm of the encoding of Kirby et al., arXiv:2208.00567v4,
        Section 2.1, after the identity term is removed. For Pauli input,
        Lanczos uses the checked packed Pauli table to define its centered
        operator and SELECT address order. The reconstruction record keeps
        the scalar frame and the table's content hash. Readout signs, support
        masks and normalized coefficients come from that same table, so the
        classical action and the quantum decoder use one term order. Dense,
        CSR and CSC input on the classical path uses Gershgorin row
        intervals, or the equal column intervals of Hermitian CSC storage
        (`"gershgorin"`). The frame determines every moment, so later
        analysis never changes it. Moments known algebraically are recorded
        instead of measured.

        The requested even and odd moments are read along one walk. After j
        applications of `RU`, the positive reflection gives `mu_(2j)` and
        the signed SELECT readout gives `mu_(2j+1)` (Kirby et al.,
        arXiv:2208.00567v4, Eq. (26)). The readout views leave the state that
        the walk continues from unchanged. The signed decoder assigns zero to
        unused SELECT addresses and does not renormalize probability mass.
        Sampled settings use independent preparations.

        With exact probabilities the Plan declares one trajectory, whose
        points read each requested degree through a reversible view. A
        backend without exact trajectory views rejects it before any work,
        with no fallback to independent per-degree simulations. With counts,
        one measurement batch per degree parity holds one setting per degree.
        A setting prepares the reference and the coefficient state, applies
        `floor(k/2)` walk steps, then applies `PREP^dagger` and reads the
        index register (even k), or applies the coherent SELECT readout and
        reads the index and system registers (odd k). Classical execution
        uses one classical recurrence routine instead.

        `shots` is the count per setting, or None for exact probabilities,
        and must be None with `SensitivitySampling` or classical execution.
        `rng` draws the default reference when `initial_state` is None. The
        returned Plan carries the reconstruction and the eigenvalue error
        model.

        Raises:
            ValueError: If `degrees` are not distinct members of 1 to `2m - 1`,
                if `shots` is given with `SensitivitySampling` or classical
                execution, if `SensitivitySampling` is combined with classical
                execution, or if `SensitivitySampling.total_shots`
                is below 4k for the k measured moment settings when no needed
                moment is missing. Also if the arrays of the projected
                analysis, which also hold a sensitivity pilot's solve and
                derivative, would exceed `max_bytes`. These analyses run
                after the moments are measured, so planning rejects them
                before any moment is measured.
            ApplicabilityError: If `krylov_dimension` exceeds the problem
                dimension, or the Problem requests a different trial subspace.
        """
        m = self.krylov_dimension or min(8, problem.dimension)
        if m > problem.dimension:
            raise ApplicabilityError("krylov_dimension exceeds the original problem dimension")
        if self.degrees is not None and (
            len(set(self.degrees)) != len(self.degrees) or any(k >= 2 * m for k in self.degrees)
        ):
            raise ValueError("degrees must be distinct members of 1..2m-1")
        if self.sampling is not None and execution != "quantum":
            raise ValueError(
                f"SensitivitySampling measures quantum counts, so it conflicts with execution={execution!r}. "
                "For the classical recurrence, plan with method.revise(sampling=None) and without shots"
            )
        if self.sampling is not None and shots is not None:
            raise ValueError(
                "SensitivitySampling sets its shots from total_shots, so it conflicts with shots. Plan without shots"
            )
        if execution == "classical" and shots is not None:
            raise ValueError("classical Chebyshev moments do not use shots")
        from .numerical import admit_projected_analysis

        # The projected analysis runs after every moment is acquired, but its
        # envelope depends only on m, so it is admitted before any acquisition.
        admit_projected_analysis(m, max_bytes=self.max_bytes)
        operator = eigen_operator(
            problem,
            output,
            max_bytes=self.max_bytes,
            as_pauli=execution == "quantum",
            input_conversion=self.input_conversion,
        )
        reference = eigen_state(
            self.initial_state,
            problem,
            rng=rng,
            max_bytes=self.max_bytes,
            pad=execution == "quantum",
        )
        # Under SensitivitySampling Plan.shots stays None: the controller in
        # workflow.py binds each stage's shots, and sampled_counts(plan)
        # tells the counts route from exact probabilities.
        acquisition = "counts" if shots is not None or self.sampling else "probabilities"
        # System qubits n=ceil(log2 D) of the operator dimension D, at least one.
        n = max(1, (operator.basis.dimension - 1).bit_length())
        pauli = "pauli_terms" in operator.manifest.access
        table = operator.pauli_terms() if pauli else None
        # For Pauli input the census of the packed table fixes the frame and
        # the SELECT address order (readout.packed_lanczos_census).
        readout = LanczosReadout(table, max_bytes=self.max_bytes) if pauli else None
        if pauli:
            center, alpha = readout.center, readout.alpha
            low, high, enclosure = center - alpha, center + alpha, "pauli_l1"
        else:
            low, high, center, alpha = gershgorin_frame(operator, max_bytes=self.max_bytes)
            enclosure = "gershgorin"
        terms = len(readout.signs) if pauli else 0
        subspace_record = ChebyshevSubspace(
            operator=problem.A.reference,
            reference=reference.reference,
            m=m,
            center=center,
            alpha=alpha,
            access=operator.reference,
        )
        subspace = InputRef(
            identity=subspace_record.content_id, representation="Chebyshev subspace", source=METHOD
        )
        if problem.subspace is not None and problem.subspace != subspace:
            raise ApplicabilityError(
                "requested subspace differs from the selected Chebyshev trial subspace"
            )

        # mu_0=<psi|psi>=1 for the normalized reference.
        known = [(0, 1.0)]
        # Index qubits a=ceil(log2 L) address the L SELECT labels. One term needs none.
        a = readout.index_width if pauli else 0
        degrees = tuple(range(1, 2 * m)) if self.degrees is None else tuple(sorted(self.degrees))
        if alpha == 0:
            # T_k(0)=cos(k*pi/2) exactly. No SELECT is built, so nothing is divided by alpha=0.
            known = [(k, (1.0, 0.0, -1.0, 0.0)[k % 4]) for k in range(2 * m)]
            degrees = ()
        elif terms == 1:
            # K=+/-P satisfies K^2=I, so every even moment is one and only
            # the odd moments <K> need acquisition.
            known.extend((k, 1.0) for k in range(2, 2 * m, 2))
            degrees = tuple(k for k in degrees if k % 2)
        # A budget below 4k for k measured degrees is refused here, before any
        # circuit is built. A Plan that leaves a needed moment unmeasured keeps
        # that reason in its counts instead, and one that measures nothing
        # requests no shots.
        if self.sampling is not None and degrees and not missing_degrees(dict(known), set(degrees), m):
            check_sensitivity_minimum(self.sampling, len(degrees))
        if degrees and execution == "quantum":
            program, blocks, settings, experiments = _moment_program(
                reference,
                _centered_operator(table, readout, scaled=False, max_bytes=self.max_bytes),
                m=m,
                n=n,
                a=a,
                degrees=degrees,
                acquisition=acquisition,
                shots=shots,
                sampling=self.sampling,
                max_bytes=self.max_bytes,
            )
        else:
            # Nothing is read on a quantum register when execution is classical
            # or every requested moment is known (a scalar operator, or only
            # even degrees of a single Pauli term). The classical host
            # construction replaces this empty Program below when degrees remain.
            blocks, experiments, settings = (), [], []
            if execution == "classical":
                settings = [
                    MomentSetting(
                        degree=k,
                        experiment=f"moment_{k}",
                        walk_steps=k // 2,
                        readout="classical",
                        qubits=(),
                        histogram_width=0,
                    )
                    for k in degrees
                ]
            program = Program(
                root="root",
                definitions=(Definition(id="root", node=Sequence()),),
                registers=(),
                classical=(),
                parameters=(),
                expressions=(),
                bindings=(),
                signatures=(),
            )
        construction = SelectedConstruction(
            program=program, selections=tuple(b.record for b in blocks)
        )
        reconstruction = LanczosReconstruction(
            center=center,
            alpha=alpha,
            krylov_dimension=m,
            num_system_qubits=n,
            num_index_qubits=a,
            known=tuple(known),
            settings=tuple(sorted(settings, key=lambda s: s.degree)),
            subspace=subspace,
            physical_scale=reference.preparation.physical_scale,
            operator=operator.reference,
            spectral_lower=low,
            spectral_upper=high,
            enclosure_source=enclosure,
        )
        plan_fields = dict(
            problem=problem,
            method=self,
            output=output,
            execution=execution,
            shots=shots,
            randomness=rng.snapshot(),
            reconstruction=reconstruction,
            assumptions=(
                "raw Chebyshev Gram; its diagonal need not equal one",
                "projected estimate does not establish smallest full-space eigenvalue",
            ),
        )
        if execution == "classical" and degrees:
            from nwqlib.algorithms._eigen_support import host_construction

            # The reference and the recurrence are known now, so their bytes
            # and products are checked once here, before the Run starts.
            required_bytes, required_work = self._classical_requirements(operator, reference, reconstruction)
            _check_bytes(required_bytes, self.max_bytes, "classical Chebyshev preparation and recurrence")
            if exceeds(required_work, self.max_products):
                raise ResourceLimitError(
                    f"classical Chebyshev preparation and recurrence require {required_work} classical "
                    f"products, above max_products={self.max_products}. Raise "
                    f"max_products to at least {required_work} or set it to None.")
            labels = tuple(f"moment_{degree}" for degree in reconstruction.moment_indices)
            construction, experiments = host_construction(
                METHOD,
                (operator.reference, reference.reference),
                labels,
                work=required_work,
                description="selected classical Chebyshev recurrence, not an independent reference",
            )
        if execution == "quantum" and acquisition == "counts":
            # One sampled experiment per degree, in degree order.
            experiments = sorted(experiments, key=lambda e: int(e.name.split("_")[-1]))
        plan = Plan(**plan_fields, construction=construction, experiments=tuple(experiments))
        from nwqlib.algorithms._eigen_support import eigen_error_model

        plan = plan.revise(error_model=eigen_error_model(plan, METHOD))
        if execution == "classical" and degrees:
            blocks = self._host_blocks(plan, operator, reference, readout)
        return plan._bind(blocks=blocks, operator=operator, reference=reference, readout=readout)

    def _host_blocks(self, plan, operator, reference, readout):
        """Bind the classical recurrence routine to the Plan's frame.

        Pauli input is rescaled term by term to K=(H-center*I)/alpha, so the
        routine runs with center 0 and alpha 1. K is ingested from the x/z
        words of the Plan's readout table and its scaled coefficients, in
        SELECT address order, without label strings. Matrix input keeps its
        original storage and chebyshev_moments applies the affine map.
        Planning checked the bytes and products of the reference and the
        recurrence (``_classical_requirements``).
        """
        from nwqlib.blocks.kernels import BoundKernel, KernelOutput
        from nwqlib.execution import ScalarValue
        from .numerical import chebyshev_moments

        rec = plan.reconstruction
        centered = (
            _centered_operator(operator.pauli_terms(), readout, scaled=True, max_bytes=self.max_bytes)
            if rec.enclosure_source == "pauli_l1"
            else operator
        )
        (kernel,) = plan.construction.kernels

        def invoke():
            """Run the recurrence once and return the computed moments as scalars.

            The Run calls this once, for the one classical evaluation, and it
            returns one ScalarValue ``moment_k`` with frame ``unit`` for each
            requested degree not known algebraically, together with the
            reference's physical scale.
            """
            moments = chebyshev_moments(
                centered,
                state_direction(reference, max_bytes=self.max_bytes),
                m=rec.krylov_dimension,
                center=rec.center if rec.enclosure_source != "pauli_l1" else 0.0,
                alpha=rec.alpha if rec.enclosure_source != "pauli_l1" else 1.0,
                max_bytes=self.max_bytes,
                max_products=self.max_products,
            )
            return KernelOutput(
                plan_id=plan.content_id,
                selected_kernel_id=kernel.content_id,
                scalars=tuple(
                    ScalarValue(
                        label=f"moment_{degree}", value=float(moments[degree]), frame="unit"
                    )
                    for degree in rec.moment_indices
                ),
                physical_scale=reference.preparation.physical_scale,
            )

        return (BoundKernel._bind(plan, kernel, invoke),)

    def _classical_requirements(self, operator, reference, rec):
        """Return (bytes, work) of reference preparation plus the recurrence.

        bytes adds recurrence_requirements to the preparation arrays of
        preparation_requirements. work adds the recurrence count to the known
        preparation products. A custom circuit's unknown preparation work is
        left out, so this total covers known work only.
        """
        from .numerical import recurrence_requirements

        required_bytes, work = recurrence_requirements(
            operator, rec.krylov_dimension, affine=rec.enclosure_source != "pauli_l1"
        )
        prep_bytes, prep_work = preparation_requirements(reference)
        return required_bytes + prep_bytes, work + (prep_work if prep_work is not None else 0)

    def prepare_all_refusal(self):
        """SensitivitySampling rejects ``settings="all"``, because the main stage allocates its shots from the pilot."""
        if self.sampling:
            from nwqlib.algorithms._eigen_support import STAGE_SETTING_ESTIMATE

            return (
                "Lanczos with SensitivitySampling cannot prepare every setting in advance, because "
                "the main stage allocates the shots of each setting from the pilot-stage observations. "
                "prepare(plan) with the default settings='first' prepares the setting the "
                "controller submits next, and " + STAGE_SETTING_ESTIMATE
            )
        return super().prepare_all_refusal()

    def before_submit(self, plan, prepared, *, run):
        """Refuse a counts circuit whose fixed sampling stream the Run already uses, before the Run records its submission.

        ``statistics`` pools the shots of a degree as independent draws, and
        the confidence cutoff and the sensitivity allocation use their number.
        A fixed-seed sampler restarts at the same draws. Reuse can change the
        pilot allocation and understate the main variance even when two
        settings return different histograms.
        """
        run.admit_count_preparations(prepared, likelihood=False)

    def query_catalog_reason(self):
        """Under SensitivitySampling, why the Plan's experiments are templates of the pilot and main points, else None.

        The controller of ``workflow.py`` measures every point as
        ``Plan.resolve`` of one experiment with ``stage`` and ``shots``
        bound, and the point's construction keeps the experiment's batch,
        counts readout and repetitions expression ``shot_count``. Each
        experiment is measured twice, so the Program's counts are not the
        totals of a Run.
        """
        if self.sampling is None:
            return None
        from nwqlib.algorithms._eigen_support import STAGE_SETTING_ESTIMATE

        return ("SensitivitySampling measures every moment setting in a pilot stage and again in a main stage whose "
                "shots the allocation chooses from the pilot moments, so the counts of the Plan's construction are "
                "not the totals of a Run. SensitivitySampling.total_shots is the shot budget of both stages, and "
                + STAGE_SETTING_ESTIMATE)

    def measurements(self, plan):
        """Under SensitivitySampling, a pilot and a main stage over the k settings that spend ``total_shots`` exactly, else the default.

        The stages measure each of the Plan's k experiments once, with the
        pilot budget of ``sensitivity_split``
        (``_eigen_support.two_stage_measurements``). A Plan that leaves a
        needed moment unmeasured (``missing_sensitivity_moments``) cannot run,
        so its counts are unavailable with that reason, even when k = 0, and
        it is not ranked as a run of zero shots.
        """
        if self.sampling is None:
            return super().measurements(plan)
        from nwqlib.algorithms._eigen_support import two_stage_measurements

        if missing := missing_sensitivity_moments(plan.reconstruction):
            from nwqlib.resources.records import PlanMeasurements, measurement_count

            reason = missing_moments_reason(missing)
            return PlanMeasurements(
                requested_shots=measurement_count("shots", None, reason=reason),
                visits=measurement_count("settings", None, reason=reason),
                shots_per_point=measurement_count("shots", None, per_visit=True, reason=reason))
        k = len(plan.experiments)
        return two_stage_measurements(k, lambda: sensitivity_split(self.sampling, k))

    def prepare(self, plan, *, run, settings="first"):
        """Prepare the next pilot or main setting under SensitivitySampling, else the static path.

        Under SensitivitySampling, ``settings`` is always ``"first"``, because
        ``prepare_all_refusal`` rejects ``"all"`` before a Run exists, so
        ``prepare_sensitivity`` does not take it.
        """
        if self.sampling:
            from .workflow import prepare_sensitivity

            return prepare_sensitivity(plan, run=run)
        return super().prepare(plan, run=run, settings=settings)

    def execute(self, plan, *, run):
        """Run the two-stage iteration of workflow.py under SensitivitySampling, else the static path."""
        if self.sampling:
            from .workflow import execute_sensitivity

            return execute_sensitivity(plan, run=run, execute=Lanczos.execute)
        return super().execute(plan, run=run)

    def recover_analysis(self, plan, *, run):
        """Clear an interrupted sensitivity allocation or final analysis for an explicit retry."""
        from .workflow import recover_sensitivity_analysis

        return recover_sensitivity_analysis(plan, run=run)

    def statistics(self, plan, data, *, stage=None):
        """Aggregate the obtained moment data, optionally restricted to one sampling stage.

        Count chunks of one degree are pooled with weights equal to their
        returned shots. Exact-probability point chunks and classical chunks
        count once each. An exact moment is associated with its setting by
        the chunk's experiment and trajectory point ID, never by the chunk's
        order, so a missing point leaves only its own degree without data and
        the result partial. Analysis, re-analysis and loading read the
        supplied chunks and never obtain new data. stage selects the pilot (0) or
        main (1) SensitivitySampling stage.
        A quantum chunk's histogram is decoded by readout.decode_histogram
        with the bound Plan's LanczosReadout, which caches the result by chunk
        and setting, so a pilot, an analysis and a re-analysis of the same
        chunk decode it once.
        The return value is (statistics by degree, contributing chunk ids,
        their construction ids).
        """
        from nwqlib.algorithms._eigen_support import matched_chunks

        grouped, ids, construction_ids = {}, [], []
        # Sampled settings name no point, so their key ends in None.
        settings = {(s.experiment, s.point): s for s in plan.reconstruction.settings}
        readout = plan._native.get("readout")
        for chunk, construction in matched_chunks(plan, data):
            if (
                stage is not None
                and dict((b.parameter, b.value) for b in chunk.bindings).get("stage") != stage
            ):
                continue
            if chunk.execution == "host_kernel":
                for item in chunk.values:
                    degree = int(item.label.split("_")[-1])
                    if degree not in plan.reconstruction.moment_indices or item.value is None:
                        raise ValueError("classical moment differs from the selected degree")
                    grouped.setdefault(degree, []).append(
                        MomentStatistics(
                            mean=item.value, second_moment=item.value * item.value, shots=None
                        )
                    )
            else:
                setting = settings[chunk.experiment, chunk.point]
                counts = chunk.observation.kind == "counts"
                if not chunk.histogram().entries or counts and not chunk.returned_shots:
                    continue
                if readout is None:
                    raise ValueError("Lanczos quantum analysis needs the bound Plan's Pauli readout table")
                grouped.setdefault(setting.degree, []).append(
                    readout.chunk_moments(setting, chunk, counts=counts)
                )
            ids.append(chunk.content_id)
            construction_ids.append(construction.content_id)
        result = {}
        for degree, rows in grouped.items():
            sampled = rows[0].shots is not None
            population = sum(s.shots for s in rows) if sampled else len(rows)
            result[degree] = MomentStatistics(
                mean=fsum(s.mean * (s.shots if sampled else 1) for s in rows) / population,
                second_moment=fsum(s.second_moment * (s.shots if sampled else 1) for s in rows)
                / population,
                shots=population if sampled else None,
            )
        return result, tuple(ids), tuple(construction_ids)

    def analyze(self, plan, data, *, settings):
        """Solve the Chebyshev projected problem from obtained moments and the chosen overlap cutoff.

        settings may override overlap_cutoff, cutoff_policy,
        noise_multiplier and overlap_fail_prob for this
        analysis only, and any other name is refused. Under SensitivitySampling only main-stage (stage 1)
        moments enter the estimate, and the Result carries the shot
        allocation that the Run saved (workflow.frozen_allocation), read as
        decided. Returns a LanczosResult attached to the Plan and data.
        """
        from .numerical import reconstruct

        from nwqlib._validation import finite_real, overlap_cutoff, reanalysis_settings
        from nwqlib.evidence.error_model import exact_readout_sampling

        reanalysis_settings(settings, ("overlap_cutoff", "cutoff_policy", "noise_multiplier", "overlap_fail_prob"),
                            "Lanczos")
        cutoff = settings.get("overlap_cutoff", self.overlap_cutoff)
        # None leaves the cutoff to cutoff_policy.
        cutoff = None if cutoff is None else overlap_cutoff(cutoff)
        policy = settings.get("cutoff_policy", self.cutoff_policy)
        multiplier = finite_real(settings.get("noise_multiplier", self.noise_multiplier),
                                 "noise_multiplier")
        delta = finite_real(settings.get("overlap_fail_prob", self.overlap_fail_prob),
                            "overlap_fail_prob")
        if (not isinstance(policy, str) or policy not in {"empirical", "confidence"}
                or multiplier <= 0 or not 0 < delta < 1):
            raise ValueError("invalid Lanczos overlap cutoff policy, multiplier or failure probability")
        # Conditional on the pilot, the main allocations are fixed. Fresh,
        # independent main observations then have fixed-population moments.
        # Pooling pilot data with the sample counts it selected would need a
        # different statistical analysis. This does not remove Ritz-value bias.
        statistics, ids, selected_ids = self.statistics(
            plan, data, stage=1 if self.sampling else None
        )
        allocation = None
        if self.sampling:
            from .workflow import frozen_allocation

            allocation = frozen_allocation(plan, data)
        solved = reconstruct(
            plan.reconstruction,
            statistics,
            cutoff=cutoff,
            sampled=sampled_counts(plan),
            max_bytes=self.max_bytes,
            overlap_fail_prob=delta,
            cutoff_policy=policy,
            noise_multiplier=multiplier,
        )
        return LanczosResult(
            plan_id=plan.content_id,
            construction_id=plan.construction.content_id,
            observation_id=data.observations.content_id,
            contribution_ids=ids,
            origin=capture_analysis_origin(
                analyzer=METHOD, method_id=self.content_id, dependencies=("numpy", "scipy")
            ),
            physical_scale=plan.reconstruction.physical_scale,
            subspace=plan.reconstruction.subspace,
            selected_construction_ids=selected_ids,
            statistics=tuple(sorted(statistics.items())),
            analysis_cutoff=cutoff,
            analysis_cutoff_policy=policy,
            analysis_noise_multiplier=multiplier,
            analysis_failure_probability=delta,
            facts=exact_readout_sampling(plan, data.observations, available=solved["eigenvalue"] is not None,
                                         random_draws=False),
            shot_allocation=allocation,
            **solved,
        )._attach(plan, data)

    def save_archive(self, plan, files):
        from .archive import save

        return save(plan, files)

    def verify(self, plan, result, *, checks):
        """Run one explicit check.

        EnergyShiftOptions compares two saved results, and
        ProjectedVerificationOptions read the saved projected diagnostics.
        Any other options type raises TypeError in verify_projected.
        """
        from nwqlib.evidence.energy_shift import EnergyShiftOptions, verify_energy_shift
        from nwqlib.evidence.verification import verify_projected

        if type(checks) is EnergyShiftOptions:
            return verify_energy_shift(result, options=checks)
        return verify_projected(result, options=checks)

    @classmethod
    def load_archive(cls, data, files):
        from .archive import load

        return load(cls, data, files)
