"""Explicit comparison of a QPE Result with the dense spectrum, run only on request.

``result.verify(checks=QPEVerification(...))`` diagonalizes the dense target
once (or reuses the Run's eigensystem), groups numerically close eigenvalues
into clusters, and computes the prepared weight of each cluster with a QR
projector. It then compares the estimate with the cluster the estimator
targets, the lowest cluster for SPE and the cluster of largest prepared
weight otherwise. The comparison is nominal. It neither proves degeneracy
nor identifies the ground state, and it never runs automatically.
"""

from math import fsum, isfinite, pi
import numpy as np
from nwqlib._limits import exceeds, memory_limit
from nwqlib._linalg_laws import qr_work
from nwqlib.core.records import Float64, Unit
from nwqlib.evidence import Evidence, Fact
from nwqlib.evidence.error_model import CheckDomain, CheckSpec, ErrorFrame, FramedFact
from nwqlib.evidence.verification import witness_check_facts
from nwqlib.execution import KernelApplication, VerificationReceipt, verification_invocation
from nwqlib.ir import Binding
from nwqlib.problems import Eigenphase
from nwqlib.problems.records import UNSPECIFIED_UNIT
from .records import QPEVerification
from . import numerical

# Default clustering window of QPEVerification: relative to the spectral span
# for a Hamiltonian, in radians for a unitary (_group_tolerance).
GROUP_WINDOW = 1e-8


def _groups(values, *, tau, atol):
    """Group numerically degenerate eigenvalues into clusters of indices.

    Hamiltonian eigenvalues are sorted, and a cluster collects values within
    ``atol`` of its first member. Unitary eigenvalues are compared by the
    principal difference of their angles, so a cluster that straddles the
    branch cut at +-pi stays one cluster.
    """
    if tau is not None:
        groups, current, reference = [], [], None
        for index in np.argsort(np.asarray(values, dtype=float)):
            value = float(values[index])
            if reference is None or abs(value - reference) <= atol:
                current.append(int(index))
                if reference is None:
                    reference = value
            else:
                groups.append(current)
                current, reference = [int(index)], value
        if current:
            groups.append(current)
        return groups
    # In ascending phase order the unassigned values within atol of a
    # cluster's first member are a run that follows it and, across the
    # branch cut, a run at the end, so two pointers find each cluster.
    phases = np.angle(values)
    ordered = sorted(range(len(phases)), key=lambda index: float(phases[index]))

    def near(position, first):
        return abs(numerical.angle_principal(float(phases[ordered[position]] - phases[first]))) <= atol

    groups, start, end = [], 0, len(ordered)
    while start < end:
        first, stop = ordered[start], start + 1
        while stop < end and near(stop, first):
            stop += 1
        tail = end
        while tail > stop and near(tail - 1, first):
            tail -= 1
        groups.append(ordered[start:stop] + ordered[tail:end])
        start, end = stop, tail
    return groups


def _group_tolerance(values, *, tau, atol):
    """Return the clustering tolerance of ``_groups`` and the estimate of whether rounding resolves it.

    Without an explicit ``atol`` a Hamiltonian uses ``a = GROUP_WINDOW*span``
    with ``span = E_max - E_min``, and a unitary ``a = GROUP_WINDOW`` radians.
    For ``E' = lambda E + c`` with ``lambda > 0``, ``span' = lambda span``, so
    the clusters of exactly represented eigenvalues follow the scale of H and
    do not depend on the offset c. A floor at ``u max|E|`` would break that
    offset invariance, and no floor is applied.

    The second value is ``a > D*u*max|E|`` for the D eigenvalues and
    ``u = 2**-53``, the comparison stated at ``QPEVerification.group_atol``.
    ``D*u*max|E|`` is a heuristic rounding scale, which does depend on the
    offset because adding one does lose represented digits. The clusters do
    not use it. A single-valued spectrum has no gap to split, so it counts
    as resolved.
    """
    span = None if tau is None else float(np.max(values) - np.min(values))
    if atol is None:
        atol = GROUP_WINDOW if tau is None else GROUP_WINDOW * span
    return atol, span == 0 or atol > len(values) * 2.0**-53 * float(np.max(np.abs(values)))


def _admit(choice, step, work, data_bytes):
    """Raise before one step of the reference computation whose work or bytes exceed the QPEVerification limits.

    The message names the step and only the exceeded limits, with the value
    each needs. Without max_bytes the byte limit is the physical memory.
    """
    memory = memory_limit(choice.max_bytes)
    needs, remedies = [], []
    if exceeds(work, choice.max_work):
        needs.append(f"{work} work units")
        remedies.append(f"Raise QPEVerification.max_work to at least {work}.")
    if exceeds(data_bytes, memory):
        if choice.max_bytes is None:
            needs.append(f"{data_bytes} bytes, above the physical memory {memory} of this computer")
        else:
            needs.append(f"{data_bytes} bytes")
            remedies.append(f"Raise QPEVerification.max_bytes to at least {data_bytes}.")
    if needs:
        raise ValueError(f"The {step} of QPE verification needs " + " and ".join(needs) + ". "
                         + "".join(remedy + " " for remedy in remedies)
                         + "These limits belong to QPEVerification, not the QPE Method.")


def _projector_weight(vectors, indices, reference, occupation, scale):
    """Return (raw, weight, tolerance) for the prepared weight of one eigenvalue cluster.

    ``raw`` = ||Q^dagger psi||**2, where Q is the orthonormal basis that QR
    gives for the cluster's eigenvector columns. A raw value within
    ``tolerance`` outside [0, 1] is clipped to ``weight`` in [0, 1], and a
    value beyond it raises ValueError. The tolerance is
    n*eps/(1 - n*eps)*max(1, |psi|**2) with n = 16*D*k for D rows and k
    cluster vectors and eps = 2**-52. Because eps is twice the unit roundoff
    u = 2**-53, the first factor is Higham's gamma_(2n) = 2n*u/(1 - 2n*u)
    (Accuracy and Stability of Numerical Algorithms, 2nd ed., SIAM 2002,
    doi:10.1137/1.9780898718027, Lemma 3.1),
    with an untuned factor 16 in n. ``scale`` is |psi|**2, computed once
    per verification.
    """
    basis, _ = np.linalg.qr(vectors[:, indices])
    projections = (
        basis[occupation, :].conj() if occupation is not None else basis.conj().T @ reference
    )
    raw = float(np.sum(np.abs(projections) ** 2))
    # The D-term inner products, the squared magnitudes, the k-term sum and
    # the orthogonality of Q all add roundoff. The factor 16 is an untuned
    # allowance for them, registered in docs/ENGINEERING_CONSTANTS.md (QPE
    # projector roundoff window). This window admits a probability endpoint
    # and is not an eigensystem-accuracy theorem.
    n = 16 * vectors.shape[0] * max(1, len(indices))
    n_eps = n * np.finfo(float).eps
    if n_eps >= 1:
        raise ValueError("projector roundoff envelope is not informative")
    tolerance = n_eps / (1 - n_eps) * max(1.0, scale)
    if not isfinite(raw) or raw < -tolerance or raw > 1 + tolerance:
        raise ValueError("nominal projector overlap is outside its probability domain")
    value = 0.0 if raw < 0 else 1.0 if raw > 1 else raw
    return raw, value, tolerance


def _resolution(result):
    """Grid spacing of the analysis grid the Result used, in the units of the requested output.

    SPE scans a span of pi, while QCELS and RFE cover 2*pi. RWPE reports
    its Gaussian phase width. Phase output divides by 2*pi and energy output
    by tau. This resolution is not a total error bound.
    """
    plan = result.plan
    options = plan.method
    if options.estimator == "rwpe":
        scale = 2*pi if isinstance(plan.output, Eigenphase) else plan.reconstruction.tau
        return result.gaussian.standard_deviation/scale
    size = (options.num_frequencies if options.estimator == "rfe" else
            next((item.value for item in result.analysis_settings if item.parameter == "grid_size"),
                 options.grid_size))
    if options.estimator == "qcels" and result.fit is not None:
        size = result.fit.effective_grid
    span = pi if options.estimator == "spe" else 2 * pi
    scale = 2 * pi if isinstance(plan.output, Eigenphase) else plan.reconstruction.tau
    return span / (scale * size)


def verify(plan, result, *, checks):
    """Run one QPEVerification and return ``(receipt, facts)``.

    The Result must belong to ``plan`` and hold an estimate. ``facts`` holds
    the ``component_error`` and ``overlap_deficit`` facts that the
    verification record ``receipt`` supports, in the order of
    ``checks.verification_checks(result)``, ready for
    ``Certificate.with_verification`` with the same options. The record
    keeps every fact that ``_verify`` lists.
    """
    if type(checks) is not QPEVerification:
        raise TypeError("checks requires one explicit QPEVerification")
    result.validate_plan(plan)
    if result.estimator_value is None:
        raise ValueError("verification requires an existing QPE estimate")
    return _verify(plan, result, checks)


# Facts in the Plan's output unit. The other QPE verification facts are
# dimensionless.
_OUTPUT_UNIT_FACTS = frozenset({"component_error", "reference_value", "method_resolution", "component_threshold"})


def _frame(plan, name):
    """Return the ErrorFrame of one verification fact, conditioned on the compared cluster."""
    output_frame = plan.output.frame(plan.problem)
    unit = output_frame.unit if name in _OUTPUT_UNIT_FACTS else Unit(symbol="1", dimension="dimensionless")
    if name == "group_tolerance":
        # The clusters compare eigenvalues of H or eigenphase angles, whatever the output unit.
        unit = (Unit(symbol="rad", dimension="angle") if plan.reconstruction.tau is None
                else plan.problem.unit or UNSPECIFIED_UNIT)
    return ErrorFrame(
        quantity=name,
        metric="nominal_" + name,
        unit=unit,
        scope=output_frame.scope,
        conditioning=("lowest spectral cluster under explicit numerical grouping" if plan.method.estimator == "spe"
                      else "largest prepared overlap under explicit numerical clustering; not ground identity"),
    )


def verification_checks(options, result):
    """Return the two CheckSpecs of one QPEVerification.

    ``component_error`` compares the estimate's distance to the compared
    cluster, in the output unit, with ``tolerance``. ``overlap_deficit`` is
    ``max(0, minimum_overlap - weight)`` for the cluster's prepared weight,
    so its threshold 0 passes exactly when the weight reaches the minimum
    overlap.
    """
    plan = result.plan
    result.validate_plan(plan)
    fields = dict(claim_id=plan.output.content_id, source=options.source, options_id=options.content_id,
        prerequisites=(), experiments=0, access=("existing QPE estimate and dense original target",),
        classical_work="one dense eigendecomposition, unless reused, and one QR projector per cluster",
        reference_work=options.source.reference,
        data_description="component error, overlap deficit and their companion facts")
    return (
        CheckSpec(name="component_error", frame=_frame(plan, "component_error"), threshold=options.tolerance,
                  domain=CheckDomain(lower=0.), **fields),
        CheckSpec(name="overlap_deficit", frame=_frame(plan, "overlap_deficit"), threshold=0.,
                  domain=CheckDomain(lower=0., upper=1.), **fields),
    )


def _verify(plan, result, choice):
    """Return a VerificationReceipt comparing the estimate with one cluster of the dense spectrum.

    The reported facts are the component error (circular distance in turns
    for phase output, absolute energy difference otherwise), the overlap
    deficit max(0, threshold - weight), the cluster's reference value, raw
    and clipped weight with its roundoff window, the cluster size and
    count, the method resolution (_resolution), the two pass flags, and the
    clustering tolerance with its rounding estimate (_group_tolerance). Only
    dense input is compared. A supplied-circuit preparation is simulated
    only with ``materialize_preparation=True``.
    """
    from .method import (
        _new_context,
        _check_context,
        _eigensystem,
        _reference_data,
        _scalar_reference_available,
    )

    checks = choice.verification_checks(result)
    data = plan._native["input"]
    if data.target.reference.representation != "dense":
        raise ValueError("nominal QPE verification has no hidden Pauli densification")
    existing = getattr(result.data, "method_context", None)
    context = _new_context() if existing is None else dict(existing)
    kind = plan.reconstruction.target_kind
    # The Plan's selected spectral target: V = polar(A) for unitary input
    # (method._Input.spectral), never the original near-unitary A.
    spectral = data.spectral
    _check_context(context, spectral.reference, kind, data.reference.preparation)
    reused = context["eigensystem"] is not None
    reference_reused = context["reference"] is not None
    if choice.reuse_only and not (reused and reference_reused):
        raise ValueError("reuse_only needs existing matching eigensystem and preparation data")
    state = data.reference
    supplied = state.preparation.implementation == "qiskit.supplied"
    if supplied and not reference_reused and not choice.materialize_preparation:
        raise ValueError("supplied preparation needs explicit materialize_preparation")
    if (
        not supplied
        and not _scalar_reference_available(state)
        and state.preparation.implementation
        not in {"qiskit.direct", "qiskit.occupation", "qiskit.product"}
    ):
        raise ValueError("QPE reference direction is unavailable")
    # Each step is checked before it runs. Its bytes are those it holds
    # beside the stored arrays, and the steps run one after another, so
    # their bytes are not added. A matching stored eigensystem or reference
    # is reused without a charge. An eigendecomposition is charged
    # numerical.nominal_eigensystem_work on the original block and 80*D**2 bytes, as in
    # method._host_construction, and a generated reference direction 16*D
    # bytes. A supplied preparation is checked by prepare_qiskit.
    dimension = data.target.basis.dimension
    spectrum_work = 0 if reused else numerical.nominal_eigensystem_work(plan.problem.dimension, kind=kind)
    spectrum_bytes = (0 if reused else 80 * dimension**2) + (
        16 * dimension if not (reference_reused or supplied) else 0)
    _admit(choice, "eigendecomposition and reference direction", spectrum_work, spectrum_bytes)
    (values, vectors), _ = _eigensystem(
        spectral.reference, spectral.dense_array(), kind=kind, context=context, dimension=plan.problem.dimension
    )
    if not reference_reused:
        if supplied:
            from nwqlib.problems.inputs import prepare_qiskit
            from qiskit.quantum_info import Statevector

            circuit = prepare_qiskit(state, max_bytes=choice.max_bytes).circuit
            reference, occupation = Statevector.from_instruction(circuit).data, None
        else:
            reference, occupation = _reference_data(state)
        context.update(preparation=state.preparation, reference=(reference, occupation))
    reference, occupation = context["reference"]
    # _eigensystem keeps the original modes first, even if a physical
    # eigenvalue coincides with the padding. Its prepared weight may be zero.
    values = values[:plan.problem.dimension]
    # The CDF threshold targets the lowest spectral component. A dominant
    # component reference would assess a different quantity in a mixed state.
    group_atol, resolved = _group_tolerance(values, tau=data.tau, atol=choice.group_atol)
    groups = _groups(values, tau=data.tau, atol=group_atol)
    # One QR of the D x g eigenvector columns of each cluster (qr_work) and
    # the projection of the reference on its basis, 16*D*g. One cluster at a
    # time holds its columns, Q and Q's conjugate, 48*D*g bytes.
    cluster_work = sum(qr_work(dimension, len(group)) + 16 * dimension * len(group) for group in groups)
    cluster_bytes = max(48 * dimension * len(group) for group in groups)
    _admit(choice, "cluster QR", cluster_work, cluster_bytes)
    scale = 1.0 if occupation is not None else fsum(float(abs(value) ** 2) for value in reference)
    candidates = []
    for group in groups:
        raw, weight, window = _projector_weight(vectors, group, reference, occupation, scale)
        estimate = (
            float(np.mean(values[group]))
            if data.tau is not None
            else numerical.angle_principal(
                float(np.angle(np.mean(values[group] / np.abs(values[group]))))
            )
        )
        candidates.append((weight, raw, window, estimate, len(group)))
    lowest = plan.method.estimator == "spe"
    weight, raw, window, value, cluster_size = (
        min(candidates, key=lambda item: item[3]) if lowest
        else max(candidates, key=lambda item: item[0]))
    threshold = choice.minimum_overlap
    if threshold is None:
        threshold = plan.method.overlap_lower_bound if lowest else .9
    phase = isinstance(plan.output, Eigenphase)

    def output_value(value):
        if not phase:
            return value
        angle = value if data.tau is None else -data.tau * value
        return (angle / (2 * pi)) % 1.0

    # Use the projector windows as a numerical resolution estimate, not
    # an eigenvector error bound. A cluster can be largest if its upper
    # endpoint reaches the largest lower endpoint of any cluster.
    ambiguity = None
    overlap_uncertain = False
    if not lowest:
        lower = max(w - r for w, _, r, _, _ in candidates)
        possible = [output_value(x) for w, _, r, x, _ in candidates if w + r >= lower]
        if len(possible) > 1:
            locations = ", ".join(map(str, possible[:8]))
            if len(possible) > 8:
                locations += f" (showing 8 of {len(possible)})"
            ambiguity = ("No unique largest prepared overlap within projector roundoff. "
                         f"Possible reference values in the output unit are {locations}.")
            upper = max(w + r for w, _, r, _, _ in candidates)
            overlap_uncertain = max(0., lower) < threshold <= upper
    if ambiguity:
        reference_value = error = cluster_size = None
    else:
        reference_value = output_value(value)
        if phase:
            difference = abs(result.phase - reference_value)
            error = min(difference, 1 - difference)
        else:
            error = abs(result.eigenvalue - reference_value)
    deficit = None if overlap_uncertain else max(0.0, threshold - weight)
    items = dict(
        component_error=error,
        overlap_deficit=deficit,
        reference_value=reference_value,
        raw_overlap=raw,
        valid_overlap=weight,
        overlap_adjustment=weight - raw,
        roundoff_window=window,
        cluster_dimension=cluster_size,
        cluster_count=len(groups),
        method_resolution=_resolution(result),
        component_threshold=choice.tolerance,
        component_within_tolerance=None if error is None else float(error <= choice.tolerance),
        overlap_threshold=threshold,
        overlap_sufficient=None if deficit is None else float(deficit == 0),
        group_tolerance=group_atol,
        estimated_resolved=float(resolved),
    )
    # The clusters are reported as formed. The qualification stays on the fact that a reader compares.
    unresolved = () if resolved else (
        "the clustering tolerance is at or below the heuristic rounding scale D*2**-53*max|E| of the eigenvalues, "
        "so rounding may have split a degenerate eigenspace; pass QPEVerification(group_atol=...) to choose an "
        "absolute tolerance",)
    facts = []
    for name, value in items.items():
        frame = _frame(plan, name)
        fields = dict(quantity=name, unit=frame.unit, scope=frame.scope)
        if value is None:
            reason = ("The minimum overlap lies within the numerical resolution of the maximum weight."
                      if name in ("overlap_deficit", "overlap_sufficient") else ambiguity)
            fields.update(availability="unknown", reason=reason)
        else:
            fields.update(availability="concrete", value=Float64(value=float(value)),
                          evidence=Evidence(kind="numerical_estimate", source=choice.source),
                          assumptions=unresolved if name == "estimated_resolved" else ())
        facts.append(FramedFact(frame=frame, bindings=(), fact=Fact(**fields)))
    arguments = dict(
        eigensystems=int(not reused),
        spectral_reuses=int(reused),
        reference_reuses=int(reference_reused),
        reference_setups=int(not reference_reused),
        qr_clusters=len(groups),
        preparation_materializations=int(supplied and not reference_reused),
        dimension=dimension,
        known_work=spectrum_work + cluster_work,
        known_bytes=spectrum_bytes + cluster_bytes,
    )
    application = KernelApplication(
        name="nominal_cluster",
        implementation=choice.source,
        arguments=tuple(Binding(parameter=name, value=value) for name, value in arguments.items()),
        facts=tuple(facts),
    )
    receipt = VerificationReceipt(
        invocation_id=verification_invocation(),
        plan_id=plan.content_id,
        result_id=result.content_id,
        construction_id=result.construction_id,
        artifact_ids=(),
        reference=choice.source,
        options_id=choice.content_id,
        applications=(application,),
    )
    return receipt, witness_check_facts(receipt, result, checks)
