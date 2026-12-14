"""The pilot and main stages of ``PencilSampling`` on the common Run, for a fixed grouped GCiM pencil.

FixedGCIM and QFD measure every setting of the complete pencil in a pilot
stage with uniform shots, decide the main-stage shots of every setting once
from the pilot pencil (``pilot_decision``, with the arithmetic of
``pencil_sampling``), and measure every setting again in a fresh main stage
whose counts alone form the final H and S. Each stage point is the Plan
experiment of its setting with the Program parameters ``stage`` (0 pilot,
1 main) and ``shots`` bound through ``Plan.resolve``, so it keeps the batch,
counts readout and repetitions expression the Plan declares
(``fixed_basis._sampled_construction``). Lanczos's SensitivitySampling runs
a loop of the same kind in ``lanczos.workflow``, with its own split,
allocation rules and checkpoint.

Each stage measures its settings through the Run's shared stage execution
(``_prepared_execution.measure_stage``), whose rows keep each point, seed,
preparation and attempt. The checkpoint records the frozen
``ShotAllocation`` with the move to the main stage before the first main
preparation. A reopened Run therefore finds the original attempt or
preparation, never measures a pilot setting again and never chooses other
main shots. Before
the first pilot preparation, the Run's limits must allow 2m preparations, 2m
circuits and the whole budget for m settings. The start of the final
analysis is checkpointed before it runs, and the Run publishes its Result.
An interrupted allocation or final analysis is repeated only after
``run.resume(reanalyze=True)``, and nothing is measured or submitted again
for it.

``advance_stages`` drives the stages on a caller's state dictionary through
three functions: ``resolve(stage, index, shots)`` returns the point of one
setting, ``decide()`` the ``ShotAllocation`` from the collected pilot data,
and ``save(*fields)`` checkpoints the state, naming the fields that
changed. ``workflow`` names the rows of its stages, such as
``"pencil_sampling"``. ``prepare_stages``, ``execute_stages`` and ``recover_stages`` are
the FixedGCIM and QFD hooks, whose iteration state is the whole checkpoint.
"""

import json
from math import isfinite

from nwqlib._prepared_execution import measure_stage, prepare_stage
from nwqlib._validation import MAX_COUNT
from nwqlib.algorithms._eigen_support import STAGE_SETTING_ESTIMATE, finish_two_stage_analysis, matched_chunks
from nwqlib.core.records import Rational
from nwqlib.ir import Binding
from .fixed_basis import (
    ShotAllocation,
    admit_grouped_work,
    pooled_statistics,
    processed_pauli_enclosure,
    read_groups,
    solve_pencil,
)
from .pencil import assemble_pair_pencil
from .pencil_sampling import (
    floored_allocation,
    influence_variances,
    local_variance,
    pilot_fallback_reason,
    pilot_split,
    sensitivity_weights,
    uniform_allocation,
)

KIND = "gcim.pencil_sampling/3"
WORKFLOW = "pencil_sampling"
# How to estimate one prepared query: the sentence that ends the catalog reasons
# and prepare refusals of ADAPT, whose queries take parameter values from earlier
# outcomes.
ONE_QUERY_ESTIMATE = ("nwqlib.resources.estimate(record.realization.selected_construction(plan)) "
                      "estimates one prepared query from its preparation record in run.data.receipts")
CATALOG_REASON = (
    "PencilSampling measures every setting in a pilot stage and again in a main stage whose shots the allocation "
    "chooses from the pilot observations, so the counts of the Plan's construction are not the totals of a Run. "
    "PencilSampling.total_shots is the shot budget of both stages, and " + STAGE_SETTING_ESTIMATE)


def prepare_all_refusal(owner):
    """Return why a PencilSampling Plan of ``owner`` cannot prepare every setting in advance."""
    return (f"{owner} with PencilSampling cannot prepare every setting in advance, because the main stage takes "
            "the shots of each setting from the pilot-stage observations. prepare(plan) with the default "
            "settings='first' prepares the setting that the stages submit next, and " + STAGE_SETTING_ESTIMATE)


def stage_chunks(chunks, stage):
    """Return the count chunks whose point binds ``stage`` (0 pilot, 1 main), in their order."""
    return tuple(chunk for chunk in chunks
                 if any(item.parameter == "stage" and item.value == stage for item in chunk.bindings))


def new_state(sampling, active):
    """Return the stage fields of a new pilot and main iteration over ``active`` settings.

    The pilot counts are the uniform split of the pilot budget of
    ``pilot_split``, which refuses a budget below four shots per setting.
    With no active setting the identity shortcut measures nothing: both
    stages are complete and the decision is the not-applicable
    ``ShotAllocation`` at once.
    """
    pilot, _ = pilot_split(sampling.total_shots, sampling.pilot_fraction, active)
    state = dict(stage=0, pilot_counts=list(uniform_allocation(pilot, active)), decision=None,
                 allocation_in_progress=False, analysis_started=False, analysis_attempts=0)
    if not active:
        decision = ShotAllocation(
            sampling=sampling, pilot_shots=0, main_shots=0, effective_fraction="not_applicable", pilot_counts=(),
            main_counts=(), variances=(), fallback_reason=None, local_variance=None, gap=None, pilot=None)
        state.update(stage=2, decision=decision.model_dump(mode="json", exclude_computed_fields=True))
    return state


def pilot_decision(sampling, settings, moments, *, basis_size, identity_shift, enclosure, cutoff):
    """Return the ``ShotAllocation`` that the pilot moments of the m settings decide.

    ``settings`` are the ``(name, i, j, quadrature, group)`` of the complete
    pencil in their order and ``moments`` the pilot-stage ``GroupMoment``
    records. The moments are pooled per setting and the pilot pencil is
    assembled by the shared ``pooled_statistics`` and
    ``assemble_pair_pencil``, and it is solved as the final pencil is, by
    ``solve_pencil`` with the sampled overlap policy, ``identity_shift`` and
    the operator ``enclosure`` diagnostic, at ``cutoff``. Without a solver
    failure, ``sensitivity_weights`` of its lowest coefficients and
    ``influence_variances`` with its lowest offset-free value e0 give v.
    ``pilot_fallback_reason`` reads the offset-free values, so the exact-tie
    test compares e0 and e1 and never the physical values. With a reason
    the main counts are the uniform split of ``B_main``, otherwise
    ``floored_allocation`` of v. ``gap`` is the rounded ``e1 - e0`` and
    ``local_variance`` the model's prediction for the main counts. A v_s
    that is not finite is recorded as None. No tolerance, floor or clipping
    enters.

    Raises:
        ValueError: If a pilot setting has no count data. A missing pilot
            measurement is an acquisition failure, never a reason for the
            uniform main stage. Also if the main counts give one setting
            more than 2**63 - 1 shots, before any main-stage work.
    """
    pools = {}
    _, missing, pairs, _ = pooled_statistics(settings, moments, identity_shift, pools=pools)
    if missing:
        raise ValueError(f"the PencilSampling pilot stage has no count data for {', '.join(missing)}")
    pilot = solve_pencil(*assemble_pair_pencil(basis_size, pairs), cutoff=cutoff, sampled=True, enclosure=enclosure,
                         identity_shift=identity_shift)
    centered = pilot.offset_free_eigenvalues
    variances = () if pilot.failure_reason is not None else influence_variances(
        settings, pools, sensitivity_weights(settings, pilot.coefficients), centered[0])
    reason = pilot_fallback_reason(pilot.failure_reason, centered, pilot.coefficients, variances)
    pilot_shots, main_shots = pilot_split(sampling.total_shots, sampling.pilot_fraction, len(settings))
    counts = uniform_allocation(main_shots, len(settings)) if reason else floored_allocation(main_shots, variances)
    # pilot_split keeps each stage within m settings of L = 2**63 - 1 shots,
    # but the allocation can still give one setting more than L.
    if max(counts) > MAX_COUNT:
        raise ValueError(f"the main-stage allocation gives one setting {max(counts)} shots, more than {MAX_COUNT}, the "
                         "most one setting can request. Nothing of the main stage was prepared or sent, and the "
                         "pilot's results stay saved. A new Plan with a lower total_shots measures both stages again")
    return ShotAllocation(
        sampling=sampling, pilot_shots=pilot_shots, main_shots=main_shots,
        effective_fraction=Rational(numerator=pilot_shots, denominator=sampling.total_shots),
        pilot_counts=uniform_allocation(pilot_shots, len(settings)), main_counts=counts,
        variances=tuple(v if v is None or isfinite(v) else None for v in variances),
        fallback_reason=reason, local_variance=local_variance(variances, counts) if variances else None,
        gap=centered[1] - centered[0] if len(centered) == 2 else None, pilot=pilot)


def scheduled_observations(run, workflow, stage, count):
    """Return ``{realization id: chunk}`` of the measurements that the rows of one stage scheduled, in setting order.

    ``stage`` is 0 for the pilot and 1 for the main stage of ``workflow``,
    whose ``count`` rows ``measure_stage`` created. Each row's own attempt
    supplies its chunk (``Run.completed_observation``), so a direct
    measurement of the same point, which has an attempt of its own, never
    stands in for it, in whatever order the two were collected. A row
    without a completed attempt is left out.
    """
    items, observations = run._state["workflow_items"], {}
    for index in range(count):
        item = items.get(f"{workflow}:{('pilot', 'main')[stage]}:{index}")
        if item is None or item.attempt is None:
            continue
        try:
            chunk = run.completed_observation(item.attempt)
        except ValueError:
            continue
        observations[chunk.realization_id] = chunk
    return observations


def stage_rows(state, workflow, resolve):
    """The ``measure_stage`` arguments of the current stage: its row name, requested shots of each setting and point resolver."""
    stage = state["stage"]
    counts = state["pilot_counts"] if stage == 0 else state["decision"]["main_counts"]
    return dict(stage=f"{workflow}:{('pilot', 'main')[stage]}", shots=counts,
                resolve=lambda index: resolve(stage, index, counts[index]))


def advance_stages(run, state, *, save, resolve, decide, workflow, request, rec, basis_size=None):
    """Measure the remaining settings of both stages, with the main shots decided once in between.

    ``state`` holds the fields of ``new_state``. Each stage measures its
    settings with ``measure_stage``, in setting order, one per job unless a
    ``with_batching`` limit groups a stage's settings of equal shots.
    ``request`` is the ``Run.check_capacity`` request of a complete run of
    both stages, which ``measure_stage`` checks less the work already
    reserved before it adds any. After
    the last pilot setting, ``decide()`` returns the ``ShotAllocation``,
    which is checkpointed with the move to the main stage before any main
    preparation. Returns True once both stages are complete, and False
    while a preparation or submission is pending, after an attempt that did
    not complete, or after a cancellation request.

    Raises:
        RuntimeError: If an earlier allocation was interrupted, until
            ``run.resume(reanalyze=True)`` clears its marker.
    """
    from nwqlib._limits import ResourceLimitError

    while state["stage"] < 2:
        rows = stage_rows(state, workflow, resolve)
        if run.cancel_requested is not None or not measure_stage(
                run, request=request, **rows, before_work=lambda: admit_grouped_work(
                    run, rec, stage=rows["stage"], basis_size=basis_size)):
            return False
        # Include the last job before marking either analysis as started.
        # A budget refusal leaves the measurements ready for inspection.
        admit_grouped_work(run, rec, stage=rows["stage"], basis_size=basis_size, minimum=False)
        if state["stage"] == 0:
            if state["allocation_in_progress"]:
                raise RuntimeError("the PencilSampling allocation was interrupted; explicit reanalysis is "
                                   "required")
            state["allocation_in_progress"] = True
            state["analysis_attempts"] += 1
            save("allocation_in_progress", "analysis_attempts")
            try:
                state["decision"] = decide().model_dump(mode="json", exclude_computed_fields=True)
            except ResourceLimitError:
                state["allocation_in_progress"] = False
                save("allocation_in_progress")
                raise
            state.update(stage=1, allocation_in_progress=False)
            save("decision", "stage", "allocation_in_progress")
        else:
            state.update(stage=2)
            save("stage")
    return True


def _state(plan, run):
    """Return the iteration state of a FixedGCIM or QFD PencilSampling Run, creating it on the first call.

    Saving the state adds no work. The stage rows check the 2m visits and B
    shots of a complete run against the Run's limits before their first new
    work (``measure_stage``), so a Run cancelled before then ends as a
    cancelled Run, with nothing measured.
    """
    if run.plan is not plan or plan.method.sampling is None:
        raise ValueError("PencilSampling requires the same Plan and Run")
    state = run.checkpoint_state
    if state is not None:
        if state.get("kind") != KIND or state.get("plan_id") != plan.content_id:
            raise ValueError("the PencilSampling checkpoint belongs to another iteration or Plan")
        return state
    fields = new_state(plan.method.sampling, len(plan.experiments))
    state = dict(kind=KIND, plan_id=plan.content_id, **fields)
    run.checkpoint(state)
    return state


def _drivers(plan, run, state, rec, label):
    """Return the ``save``, ``resolve`` and ``decide`` functions of a FixedGCIM or QFD iteration."""
    def save(*fields):
        return run.checkpoint(state, changed=fields)

    def resolve(stage, index, shots):
        return plan.resolve(plan.experiments[index].name, bindings=(
            Binding(parameter="stage", value=stage), Binding(parameter="shots", value=shots)))

    def decide():
        # read_groups checks the pilot pass against the Method's limits from its own chunks.
        settings = rec.settings()
        moments = read_groups(
            stage_chunks((chunk for chunk, _ in matched_chunks(plan, run.data)), 0), settings,
            members=[group.indices for group in rec.groups], rows=rec.nonidentity_terms,
            num_qubits=rec.num_qubits, basis_size=rec.basis_size, method=plan.method, label=label)
        return pilot_decision(plan.method.sampling, settings, moments, basis_size=rec.basis_size,
                              identity_shift=rec.identity_shift, enclosure=processed_pauli_enclosure(rec),
                              cutoff=plan.method.overlap_cutoff)

    return save, resolve, decide


def prepare_stages(plan, *, run, rec, label):
    """Prepare the setting that the stages submit next, if one remains before the allocation or the end."""
    state = _state(plan, run)
    if state["stage"] < 2:
        _, resolve, _ = _drivers(plan, run, state, rec, label)
        prepare_stage(run, request=plan.measurements._run_request(), **stage_rows(state, WORKFLOW, resolve))


def execute_stages(plan, *, run, rec, label, execute):
    """Measure both stages of a FixedGCIM or QFD Plan and analyze the main stage once they are complete.

    ``rec`` is the Plan's ``FixedGCIMReconstruction`` and ``label`` starts
    the messages of the pilot pass. The final analysis is the Method's
    ``analyze`` on the Run's data, which reads the main-stage chunks and the
    frozen decision. The Run publishes the answer of the selected Method,
    which can override the built-in ``execute`` to revise it. Returns the
    Result, or None while work is pending.

    Raises:
        RuntimeError: If the allocation or the final analysis was
            interrupted, until ``run.resume(reanalyze=True)``.
    """
    state = _state(plan, run)
    save, resolve, decide = _drivers(plan, run, state, rec, label)
    if not advance_stages(run, state, save=save, resolve=resolve, decide=decide, workflow=WORKFLOW, rec=rec,
                          request=plan.measurements._run_request()):
        return None
    return finish_two_stage_analysis(plan, run, state, execute)


def recover_stages(plan, *, run):
    """Clear an interrupted allocation or final-analysis marker on explicit request.

    The Run calls it only while it has no published Result, so a saved start
    of the final analysis means that the analysis was interrupted. It
    requires this Plan's iteration state and a count table of every setting
    in the interrupted stage, which is all that the analysis reads. The
    marker is set only once the stage's own measurements have returned, so
    the state of other attempts of the Run, such as a separately submitted
    measurement whose outcome is uncertain, does not affect it. The retry is
    checkpointed before the marker is cleared, so the state keeps every
    analysis attempt. Nothing is measured or submitted again.
    """
    state = run.checkpoint_state
    if (run.plan is not plan or plan.method.sampling is None or not isinstance(state, dict)
            or state.get("kind") != KIND or state.get("plan_id") != plan.content_id
            or not (state.get("allocation_in_progress") or state.get("analysis_started"))):
        raise ValueError("reanalyze requires an interrupted analysis of this PencilSampling iteration")
    stage = 0 if state["allocation_in_progress"] else 1
    if {chunk.experiment for chunk in stage_chunks(run.observations.chunks, stage)} != {
            experiment.name for experiment in plan.experiments}:
        raise ValueError("the interrupted analysis lacks a count table of a setting of its stage")
    retry = dict(stage=stage, previous_attempts=state["analysis_attempts"], sequence=run.checkpoint_sequence + 1)
    state["analysis_retries"] = [*state.get("analysis_retries", ()), retry]
    run.checkpoint(state, changed=("analysis_retries",))  # Save the retry while the marker is still set.
    state.update(allocation_in_progress=False, analysis_started=False)
    run.checkpoint(state, changed=("allocation_in_progress", "analysis_started"))


def frozen_allocation(plan, data):
    """Return the ``ShotAllocation`` saved in the Run's iteration state of ``data``, or None before the decision.

    Analysis, reanalysis at another cutoff and loading read it as it was
    decided, so the pilot is never solved again and no shot is chosen again.

    Raises:
        ValueError: If the saved iteration state belongs to another
            iteration or Plan.
    """
    if data.controller is None:
        return None
    state = json.loads(data.controller)["state"]
    if state.get("kind") != KIND or state.get("plan_id") != plan.content_id:
        raise ValueError("PencilSampling analysis requires the iteration state of its own Plan")
    return None if state.get("decision") is None else ShotAllocation.model_validate(state["decision"])
