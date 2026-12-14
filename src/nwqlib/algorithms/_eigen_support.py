"""Helpers shared by the eigenvalue methods and ExpectationMethod.

They build the classical construction and the error model of an eigenvalue Plan,
check observed chunks against Plan points and finish two-stage analyses.
"""

from nwqlib.blocks import SelectedConstruction
from nwqlib.blocks.records import SelectedKernel
from nwqlib.core.planning import Experiment, ObservationSpec, Realization
from nwqlib.ir import ClassicalStage, Definition, Program
from nwqlib.evidence.error_model import ErrorModel, ErrorTerm, FramedFact
from nwqlib.evidence.records import Fact

# How to count one setting of a pilot and a main stage without preparing it,
# which ends the reasons that FixedGCIM and QFD under PencilSampling and
# Lanczos under SensitivitySampling give for their unavailable Program counts.
# Each setting binds the Program parameters stage and shots.
STAGE_SETTING_ESTIMATE = (
    "nwqlib.resources.estimate(plan.resolve(name, bindings=(Binding(parameter='stage', value=stage), "
    "Binding(parameter='shots', value=shots))).selected_construction(plan)) counts the setting name at a "
    "stage (0 pilot, 1 main) and a number of shots without preparing it, with Binding from nwqlib.ir")


def sampled_counts(plan):
    """Return whether a Lanczos, FixedGCIM or QFD Plan measures counts rather than exact statistics.

    Scalar ``shots`` or the Method's two-stage ``sampling`` select counts on
    quantum execution. Under ``sampling`` ``Plan.shots`` is None, as for exact
    readout, because the stages bind each setting's shots, so ``Plan.shots``
    alone cannot tell the two routes apart.
    """
    return plan.execution == "quantum" and (plan.shots is not None or plan.method.sampling is not None)


def two_stage_measurements(settings, split):
    """Return the `PlanMeasurements` of a pilot stage and a main stage that each measure every setting once.

    FixedGCIM and QFD under ``PencilSampling`` and Lanczos under
    ``SensitivitySampling`` measure their m settings once in a pilot stage
    with a uniform split of the pilot budget B_p, then once more in a main
    stage whose counts the pilot observations decide and whose total is
    B - B_p. Both stages give each setting at least two shots. A complete run
    therefore makes 2m visits and requests exactly B shots. With m = 0
    nothing is measured, and every count is zero.

    The main stage spends B - B_p exactly with at least two shots per
    setting, so its shots per visit are fixed in two cases: one setting
    receives all of B - B_p, and B - B_p = 2m gives every setting exactly 2.
    When m does not divide B - B_p, no allocation gives every setting the
    same shots, so they vary. Otherwise the pilot observations decide them.

    The shots per visit of the whole run are a single number only when every
    one of the 2m visits requests the same shots. A pilot split that is not
    uniform, or stage totals B_p and B - B_p that differ, rules this out
    whatever the main stage allocates, since m equal main visits sum to
    m times the pilot visits' shots only when the totals are equal. With a
    uniform pilot and equal totals the run has one number when the main
    stage is fixed as above, and is unknown otherwise.

    Args:
        settings: m, the number of settings that each stage measures.
        split: A function of no argument returning ``(B_p, B - B_p)`` by the
            family's own pilot rule. A ``ValueError`` from it, for a budget
            below four shots per setting, leaves every count unavailable
            with its message, because the run refuses before any
            measurement.
    """
    from nwqlib.resources.records import MeasurementStage, PlanMeasurements, measurement_count

    if not settings:
        return PlanMeasurements(requested_shots=measurement_count("shots", 0),
                                visits=measurement_count("settings", 0),
                                shots_per_point=measurement_count("shots", None, per_visit=True, varies=True,
                                                                  reason="the Plan requests no measurement visit"))
    try:
        pilot, main = split()
    except ValueError as error:
        return PlanMeasurements(requested_shots=measurement_count("shots", None, reason=str(error)),
                                visits=measurement_count("settings", None, reason=str(error)),
                                shots_per_point=measurement_count("shots", None, per_visit=True, reason=str(error)))
    low, high = divmod(pilot, settings)
    each = {"pilot": None if high else low, "main": main if settings == 1 else 2 if main == 2 * settings else None}
    varies = {"pilot": high != 0, "main": main % settings != 0}
    # The whole run reuses the pilot reason verbatim, so PlanMeasurements._lines
    # prints it once, on the pilot stage line.
    reasons = {"pilot": f"the pilot stage gives {high} of the {settings} settings {low + 1} shots and the others "
                        f"{low}",
               "main": (f"{main} shots cannot be split equally over {settings} settings" if varies["main"] else
                        "the pilot observations decide each setting's main-stage shots, at least 2")}
    per_visit = {name: measurement_count("shots", value, stage=name, per_visit=True) if value is not None
                 else measurement_count("shots", None, stage=name, per_visit=True, varies=varies[name],
                                        reason=reasons[name]) for name, value in each.items()}
    if high or pilot != main:
        overall = measurement_count("shots", None, per_visit=True, varies=True, reason=(
            reasons["pilot"] if high else
            f"the pilot stage requests {pilot} shots and the main stage {main}, in {settings} "
            f"{'visit' if settings == 1 else 'visits'} each"))
    elif each["main"] is None:
        overall = measurement_count("shots", None, per_visit=True, reason=(
            f"the pilot observations decide whether each main-stage setting also gets {low} shots"))
    else:
        overall = measurement_count("shots", each["main"], per_visit=True)
    return PlanMeasurements(
        requested_shots=measurement_count("shots", pilot + main),
        visits=measurement_count("settings", 2 * settings),
        shots_per_point=overall,
        stages=tuple(MeasurementStage(name=name, shots=measurement_count("shots", total, stage=name),
                                      visits=measurement_count("settings", settings, stage=name),
                                      shots_per_point=per_visit[name])
                     for name, total in (("pilot", pilot), ("main", main))))


def finish_two_stage_analysis(plan, run, state, execute):
    """Analyze the main measurements once and let the selected execute method supply the final Result.

    A direct call of the built-in method can publish its answer immediately.
    In an override, super().execute returns an intermediate answer. Its
    analysis succeeded, so clear the interruption marker before giving
    control back to the override. Run.resume publishes the override's answer.
    """
    if run.result is not None:
        return run.result
    if state["analysis_started"]:
        raise RuntimeError("the final analysis was interrupted. Call run.resume(reanalyze=True) to retry it")
    state["analysis_started"] = True
    state["analysis_attempts"] += 1
    run.checkpoint(state, changed=("analysis_started", "analysis_attempts"))
    from nwqlib._limits import ResourceLimitError
    from nwqlib.algorithms.authoring import _ResultFieldError

    try:
        result = plan.method.analyze(plan, run.data, settings={})
        if type(plan.method).execute is execute:
            return run._publish_result(result)
    except (ResourceLimitError, _ResultFieldError):
        # These refusals precede the write. A write of uncertain outcome
        # or an interruption still requires an explicit retry.
        state["analysis_started"] = False
        run.checkpoint(state, changed=("analysis_started",))
        raise
    state["analysis_started"] = False
    run.checkpoint(state, changed=("analysis_started",))
    return result


def host_construction(source, inputs, labels, *, work, description, frames=None, resource_laws=(), workspace=(),
                      dependencies=("numpy",)):
    """Declare one classical routine and the one Experiment that runs it.

    Classical execution of Lanczos, FixedGCIM and Expectation has no quantum
    Program. Its Plan instead holds a one-node Program whose ClassicalStage
    names a SelectedKernel, the classical routine. The Method binds the
    routine's Python function after planning.

    Args:
        source: Source record of the Method that provides the routine.
        inputs: InputRefs the routine reads. Repeated content hashes are kept once.
        labels: Names of the scalars the routine returns, in order.
        work: Declared work of one call, stored as the routine's invocation_work.
        description: Short statement of what the routine computes, stored in the observation's ``padding`` field.
        frames: Scalar frame per label, ``unit`` for every label when None.
        resource_laws: The routine's ``classical_work`` laws (`ResourceLaw`),
            which name the work that ``work`` counts. Default none.
        workspace: The routine's memory declarations (`Workspace`). Default none.
        dependencies: Packages whose versions each preparation records.

    Returns:
        (construction, experiments): the SelectedConstruction and a
        one-element tuple with the ``acquisition`` Experiment that observes
        the classical scalars ``host_scalars`` under labels.
    """
    kernel = SelectedKernel(
        name="acquisition",
        implementation=source,
        inputs=tuple(dict((item.identity, item) for item in inputs).values()),
        scalars=labels,
        scalar_frames=("unit",) * len(labels) if frames is None else frames,
        resource_laws=resource_laws,
        workspace=workspace,
        construction_work=0,
        invocation_work=work,
        dependencies=dependencies,
    )
    fields = dict(
        root="acquisition",
        definitions=(
            Definition(
                id="acquisition",
                node=ClassicalStage(implementation=source, boundary="host", kernel="acquisition"),
            ),
        ),
    )
    construction = SelectedConstruction(program=Program(**fields), selections=(), kernels=(kernel,))
    return construction, (
        Experiment(
            name="acquisition",
            setting="acquisition",
            observation=ObservationSpec(kind="host_scalars", labels=labels, padding=description),
        ),
    )


def eigen_error_model(plan, source):
    """Declare unresolved error sources for the requested eigenvalue of the original input, in its error frame."""
    frame = plan.output.frame(plan.problem)
    names = (
        "native_preparation",
        "native_simulation",
        "sampling",
        "projected_solve",
        "ground_identification",
        "physical_model",
    )
    return ErrorModel(
        output_id=plan.output.content_id,
        subject_id=plan.problem.content_id,
        construction_id=plan.construction.content_id,
        frame=frame,
        required_sources=names,
        terms=tuple(
            ErrorTerm(
                name=name,
                stage="analysis",
                source=source,
                formula="absolute error in the requested original-input eigenvalue frame",
                coverage=name,
                fact=FramedFact(
                    frame=frame,
                    bindings=(),
                    fact=Fact(
                        quantity=name,
                        unit=frame.unit,
                        scope=frame.scope,
                        availability="unknown",
                        reason=f"no established {name} bound",
                    ),
                ),
            )
            for name in names
        ),
        source=source,
    )


def matched_chunks(plan, data):
    """Yield ``(chunk, construction)`` for each observed chunk after checking that it matches its Plan point and declared readout.

    Each chunk's point is resolved once, through the Plan's construction
    cache. The Experiment and SelectedConstruction it returns give the
    realization, the setting label and the declared readout, so the point is
    not resolved a second time. A single-endpoint chunk must carry exactly
    the declared readout. A trajectory point chunk carries the one-point
    readout of its point and the content hash of the whole declaration. It
    must name a declared point, carry exactly that point's one-point readout
    and name the declaration's content hash. Points of one trajectory can
    share a one-point readout, so the chunk's boundary must also equal the
    boundary its preparation record resolved for that point. The trace join checks
    its point chunk key.
    """
    if data.trace.plan_id != plan.content_id:
        raise ValueError("analysis trace belongs to another selected Plan")
    seen, receipts = set(), None
    for chunk in data.observations.chunks:
        if chunk.content_id in seen:
            raise ValueError("an acquisition cannot contribute twice")
        seen.add(chunk.content_id)
        data.trace.validate_observation(chunk)
        if chunk.plan_id != plan.content_id or chunk.run_id != data.trace.run_id:
            raise ValueError("analysis contribution belongs to another Plan/run")
        selected, construction = plan._selected_construction(chunk.experiment, chunk.bindings)
        point = Realization(plan_id=plan.content_id, experiment=chunk.experiment,
                           bindings=construction.program.bindings)
        label, observation = _declared_readout(selected, construction)
        if chunk.point is not None:
            if observation.kind != "trajectory" or chunk.trajectory_id != observation.content_id:
                raise ValueError("analysis point contribution differs from its selected trajectory")
            if receipts is None:
                receipts = {receipt.content_id: receipt for receipt in data.receipts}
            receipt = receipts.get(chunk.prepared_id)
            if (receipt is None or receipt.observation.content_id != chunk.trajectory_id
                    or receipt.boundaries[observation.point_index(chunk.point)] != chunk.boundary):
                raise ValueError("analysis point contribution differs from its receipt's point boundary")
            observation = observation.point_observation(chunk.point)
        if (
            point.content_id != chunk.realization_id
            or point.bindings != chunk.bindings
            or label != chunk.setting
            or observation != chunk.observation
            or chunk.population != "unconditional"
        ):
            raise ValueError("analysis contribution differs from its actual selected point/readout")
        yield chunk, construction


def _declared_readout(selected, construction):
    """Return (setting label, declared readout) of a selected Experiment and its construction.

    This is ``Realization.resolved_observation`` for a caller that already
    holds the point's Experiment and SelectedConstruction: a direct
    experiment keeps its declaration, and a batch experiment resolves its
    batch against the checked form of the construction's Program, binding an
    amplitude declaration to that construction's content hash.
    """
    from nwqlib.ir.validation import _Admission

    if selected.batch is None:
        return selected.setting, selected.observation
    admission = _Admission(construction.program)
    admission.admitted().require_ready()
    construction_id = (construction.content_id
                       if (admission.nodes[selected.batch].observation_kind == "probabilities"
                           and selected.readout.amplitudes is not None) else None)
    return selected._resolved_observation(admission, construction_id=construction_id)
