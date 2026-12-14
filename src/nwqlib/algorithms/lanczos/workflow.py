"""Two-stage sensitivity allocation over the common Run and its original measurements.

Oumarou et al., arXiv 2603.15552v1, Section 3.3.2, p. 29, allocate shots by
moment sensitivity and suggest spending part of the budget on a pilot
estimate in a hardware experiment. This module implements that suggestion
in NWQLib's own design, which consists of a uniform pilot stage, one
allocation decision from the pilot moments (numerical._sensitivity_weights)
and a main stage whose moments alone enter the final analysis. The pilot
chose the main sample sizes, so each main-stage sample has a fixed size
conditional on the pilot, and fresh independent main shots support the
usual moment variance.
Pooling the pilot with the main stage would need a treatment of those
data-dependent sizes.

Each stage measures its settings through the Run's shared stage execution
(``_prepared_execution.measure_stage``), whose rows keep each point, seed,
preparation and attempt, so a restart finds them instead of drawing,
preparing or submitting a point again. The checkpoint records the stage,
the allocation, the allocation in progress and the start of the final
analysis, each before its side effect, and reuses the allocation already
decided. The Run publishes the Result of the final analysis. An
interrupted allocation or final analysis is repeated only after
run.resume(reanalyze=True). Physical observations are never resubmitted.
"""

import json

import numpy as np
from nwqlib.ir import Binding
from nwqlib._prepared_execution import measure_stage, prepare_stage
from nwqlib.algorithms._eigen_support import finish_two_stage_analysis
from .method import missing_moments_reason, missing_sensitivity_moments, sensitivity_split
from .numerical import _allocate, _sensitivity_weights, main_allocation


KIND = "lanczos.sensitivity/7"
# The refusal of iteration state that another format or another Plan wrote.
MISMATCH = (f"the saved Lanczos sensitivity state is not {KIND} of this Plan. Open a Run, or a Result saved "
            "from it, with the NWQLib release that wrote it")
# The names of the two stages of the Run's shared stage rows (measure_stage).
STAGES = ("lanczos_sensitivity:pilot", "lanczos_sensitivity:main")


def _state(plan, run):
    """Return the checkpoint dict of the two-stage iteration state, creating it on the first call.

    Saving the state adds no work. The stage rows check the 2k
    preparations, 2k circuits and whole shot budget of k settings against
    the Run's limits before their first new work (``measure_stage``), so a
    Run cancelled before then ends as a cancelled Run, with nothing
    measured. The pilot shots are split uniformly. The fields are the stage
    (0 pilot, 1 main, 2 done), the pilot and main allocations, the allocation
    evidence, the allocation in progress, the start of the final analysis
    and the attempt count. The progress within a stage is in the Run's stage
    rows (``measure_stage``).
    """
    if run.plan is not plan or plan.method.sampling is None:
        raise ValueError("sensitivity requires the same selected Plan and Run")
    state = run.checkpoint_state
    if state is not None:
        if state.get("kind") != KIND or state.get("plan_id") != plan.content_id:
            raise ValueError(MISMATCH)
        return state
    k = len(plan.experiments)
    if missing := missing_sensitivity_moments(plan.reconstruction):
        raise ValueError(missing_moments_reason(missing))
    # The pilot shots: the requested fraction, raised or lowered so that each
    # stage keeps at least two shots per setting.
    total, _ = sensitivity_split(plan.method.sampling, k)
    state = dict(
        kind=KIND,
        plan_id=plan.content_id,
        stage=0,
        pilot_allocations=list(map(int, _allocate(total, np.ones(k)))) if k else [],
        main_allocations=None,
        allocation_evidence=None,
        allocation_in_progress=False,
        analysis_started=False,
        analysis_attempts=0,
    )
    run.checkpoint(state)
    return state


def _stage(plan, state):
    """The stage name, requested shots of each setting, point resolver and complete request of the current stage for ``measure_stage``."""
    stage = state["stage"]
    allocations = state["pilot_allocations"] if stage == 0 else state["main_allocations"]

    def resolve(index):
        return plan.resolve(plan.experiments[index].name, bindings=(
            Binding(parameter="stage", value=stage), Binding(parameter="shots", value=allocations[index])))

    return dict(stage=STAGES[stage], shots=allocations, resolve=resolve,
                request=plan.measurements._run_request())


def prepare_sensitivity(plan, *, run):
    """Prepare the first setting of the current stage that has no preparation, if any stage remains."""
    state = _state(plan, run)
    if plan.experiments and state["stage"] < 2:
        prepare_stage(run, **_stage(plan, state))


def recover_sensitivity_analysis(plan, *, run):
    """Clear an interrupted allocation or final-analysis marker on explicit request.

    The Run calls it only while it has no published Result, so a saved start
    of the final analysis means that the analysis was interrupted. It
    requires the checkpoint of this iteration and complete moment data for
    the interrupted stage, which is all that the analysis reads. The marker
    is set only once the stage's own measurements have returned, so the
    state of other attempts of the Run, such as a separately submitted
    measurement whose outcome is uncertain, does not affect it. The retry is
    checkpointed before the marker is cleared, so the history keeps every
    analysis attempt. Nothing is measured or resubmitted.
    """
    state = run.checkpoint_state
    if (
        run.plan is not plan
        or plan.method.sampling is None
        or not isinstance(state, dict)
        or state.get("kind") != KIND
        or state.get("plan_id") != plan.content_id
        or not (state.get("allocation_in_progress") or state.get("analysis_started"))
    ):
        raise ValueError("reanalyze requires this sensitivity controller's interrupted analysis")
    stage = 0 if state["allocation_in_progress"] else 1
    statistics, _, _ = plan.method.statistics(plan, run.data, stage=stage)
    if set(statistics) != set(plan.reconstruction.moment_indices):
        raise ValueError("interrupted analysis lacks its complete original moment population")
    retry = dict(
        stage=stage,
        previous_attempts=state["analysis_attempts"],
        sequence=run.checkpoint_sequence + 1,
    )
    state["analysis_retries"] = [*state.get("analysis_retries", ()), retry]
    run.checkpoint(state)  # Save explicit retry intent while the interrupted marker is still set.
    state.update(allocation_in_progress=False, analysis_started=False)
    run.checkpoint(state)


def _stage_attempts(plan, run, stage):
    """Return the allocated attempts of ``stage``, in setting order.

    A direct measurement can have the same degree, stage and shot count as
    the allocated one. Only the attempt in the stage row identifies it.
    """
    items = run._state["workflow_items"]
    return [items[f"{STAGES[stage]}:{i}"].attempt for i in range(len(plan.reconstruction.settings))]


def execute_sensitivity(plan, *, run, execute):
    """Measure the pilot moments, fix the remaining allocation and analyze the completed main stage.

    Each stage submits one setting at a time in experiment order. After the
    last pilot setting, _sensitivity_weights and main_allocation fix the
    main allocations of the remaining shots once. After the last main
    setting, the selected Method's analyze runs on the main-stage data.
    Every decision is checkpointed before its side effect, the start of the
    final analysis included. The Run publishes the answer of the selected
    Method, which can override the built-in execute to revise it. Returns None
    while a preparation or submission is pending, after an attempt that did
    not complete, or after a cancellation request. An interrupted allocation
    or analysis raises RuntimeError until run.resume(reanalyze=True).
    """
    state = _state(plan, run)
    k = len(plan.experiments)
    while state["stage"] < 2:
        if run.cancel_requested is not None or not measure_stage(run, **_stage(plan, state)):
            return None
        if state["stage"] == 0:
            if state["allocation_in_progress"]:
                raise RuntimeError(
                    "sensitivity allocation was interrupted; explicit reanalysis is required"
                )
            state["allocation_in_progress"] = True
            state["analysis_attempts"] += 1
            run.checkpoint(state)
            if k:
                # Lanczos.plan admitted the bytes of the projected
                # analysis, which also hold the pilot's solve and
                # derivative (numerical.admit_projected_analysis).
                statistics, _, _ = plan.method.statistics(plan, run.data, stage=0)
                rows = tuple(statistics[i] for i in plan.reconstruction.moment_indices)
                weights, evidence = _sensitivity_weights(
                    plan.reconstruction,
                    rows,
                    plan.method,
                )
                # Spend only the remaining budget after the pilot, with the pilot-derived
                # floor preventing a selected main-stage setting from becoming too small.
                remaining = plan.method.sampling.total_shots - sum(state["pilot_allocations"])
                if any(row.shots is None for row in rows):
                    raise ValueError("pilot floor requires actual returned shot populations")
                allocation, floor, binding = main_allocation(
                    remaining, weights, np.array([row.shots for row in rows], dtype=int))
                evidence.update(pilot_floor=floor.tolist(), pilot_floor_binding_count=binding)
                state.update(main_allocations=allocation.tolist(), allocation_evidence=evidence)
            else:
                state.update(
                    main_allocations=[],
                    allocation_evidence={"policy": "scalar operator; no acquisitions", "fallback_reason": None,
                                         "pilot_floor": [], "pilot_floor_binding_count": 0},
                )
            state["allocation_evidence"]["pilot_returned"] = [
                run.completed_observation(attempt).returned_shots for attempt in _stage_attempts(plan, run, 0)]
            state.update(stage=1, allocation_in_progress=False)
        else:
            state.update(stage=2, main_attempts=_stage_attempts(plan, run, 1))
        run.checkpoint(state)
    return finish_two_stage_analysis(plan, run, state, execute)


def frozen_allocation(plan, data):
    """Return the ``SensitivityAllocation`` that the Run decided after its pilot, or None.

    Analysis, reanalysis at another cutoff and loading read the decision
    saved in the iteration state of ``data`` as it was made, so the pilot is
    not read or solved again and no shot is chosen again. Each stage reports
    the returns of its allocated attempts once its measurements are
    complete. An analysis given further main-stage measurements reports
    them as ``additional`` rows (``_main_counts``). None when ``data``
    carries no iteration state, as when counts are analyzed directly, or
    before the decision.

    Raises:
        ValueError: If the saved iteration state belongs to another format
            or Plan or the selected data omit an allocated main measurement.
    """
    if data.controller is None:
        return None
    state = json.loads(data.controller)["state"]
    if state.get("kind") != KIND or state.get("plan_id") != plan.content_id:
        raise ValueError(MISMATCH)
    if state["main_allocations"] is None:
        return None
    from .records import SensitivityAllocation

    evidence, degrees = state["allocation_evidence"], plan.reconstruction.moment_indices
    returned, additional = _main_counts(plan, data, state.get("main_attempts"))
    return SensitivityAllocation(
        degrees=degrees, pilot_requested=tuple(state["pilot_allocations"]),
        pilot_returned=tuple(evidence["pilot_returned"]), main_requested=tuple(state["main_allocations"]),
        main_returned=returned, additional=additional,
        floors=tuple(evidence["pilot_floor"]), binding=evidence["pilot_floor_binding_count"],
        weights=tuple(evidence.get("setting_weights", ())), fallback_reason=evidence["fallback_reason"])


def _main_counts(plan, data, attempts):
    """Separate the allocated main measurements from further tables of each degree.

    A saved allocation describes the attempts that the Run scheduled.
    Their tables must be present even if a separate measurement has the
    same setting and shot count. Each other main table adds its requested
    and returned shots to its degree without changing that allocation.
    """
    if attempts is None:
        return None, ()
    settings = plan.reconstruction.settings
    scheduled = {setting.experiment: attempt for setting, attempt in zip(settings, attempts, strict=True)}
    returned, extra = {}, {}
    for chunk in data.observations.chunks:
        if scheduled[chunk.experiment] == chunk.attempt:
            returned[chunk.experiment] = chunk.returned_shots
        elif any(b.parameter == "stage" and b.value == 1 for b in chunk.bindings):
            asked, got = extra.get(chunk.experiment, (0, 0))
            extra[chunk.experiment] = asked + chunk.observation.shots, got + chunk.returned_shots
    if len(returned) != len(settings):
        raise ValueError("Lanczos main-stage data lack an allocated measurement. "
                         "Include each scheduled main table or analyze separate data without the Run's allocation")
    return (tuple(returned[s.experiment] for s in settings),
            tuple(("main", s.degree, *extra[s.experiment]) for s in settings if s.experiment in extra))
