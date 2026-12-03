"""Check a new Method on one author-supplied test case (`check_method`).

The check covers planning, the case's expected relation, the rejection of a
wrong Result by `validate_plan` and a saved-result round trip.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from nwqlib.algorithms.protocol import Method
from nwqlib.algorithms.registry import direct_method
from nwqlib.core.analysis import Result
from nwqlib.core.planning import Plan
from nwqlib.core.records import Record
from nwqlib.scientist import plan


@dataclass(frozen=True)
class MethodCase:
    """One small test case for a new Method: a problem, how to run it, an independent check of the answer and a deliberately wrong answer.

    Build it with keyword arguments, usually in a `case()` function next to the
    [Method](../glossary.md#method), and pass it to
    [`check_method`][nwqlib.algorithms.authoring.check_method] or run
    `python -m nwqlib check-method my_methods:case`. `method`, `problem`,
    `evaluate`, `accepts` and `invalid_result` are required. The reference
    Hadamard Method, `tests/_hadamard_method.py`, defines such a `case()`.

    `accepts` holds the independent expected relation. The checker computes no
    reference answer of its own. `evaluate` decides whether the case prepares
    and submits circuits or analyzes data supplied with it.

    The Method's archive hooks (`save_archive` and `load_archive`) are trusted
    code and run under the ordinary archive byte limits.

    Args:
        method: The configured Method under test.
        problem: The problem of this case.
        evaluate: Called with the [Plan](../glossary.md#plan), returns that
            Plan's attached [Result](../glossary.md#result), for example by
            `prepare`, `submit` and `run.wait()`.
        accepts: Called with the Result, returns `True` when the independent
            expected relation holds, for example `abs(result.value - 1.0) < 1e-12`.
        invalid_result: Called with the Result, returns a Result of the same class
            and Plan with a scientific field changed so that it is valid as a
            record but wrong for this Plan, for example
            `result.revise(value=-1.0)`.
        output: Requested output, or `None` for the problem's default.
        execution: `"quantum"` or `"classical"`.
        shots: Requested shots, or `None` for exact readout or the Method's
            default.
        seed: Seed of the Plan's random streams, or `None` for fresh entropy.
    """

    method: Method
    problem: Record
    evaluate: Callable[[Plan], Result]
    accepts: Callable[[Result], bool]
    invalid_result: Callable[[Result], Result]
    output: Record | None = None
    execution: str = "quantum"
    shots: int | None = None
    seed: int | None = None


def _saved_content(result):
    """Return the saved content of a Result in a form that can be compared.

    Saved arrays are compared by their manifests, because the array objects
    returned by reopening differ between loads, so the check reads no full array. Whether the values
    are right is decided by the case's `accepts` relation.
    """
    data = result.data
    return (result.model_dump(mode="json"), result.plan.to_record(),
            data.observations, data.trace, data.receipts,
            tuple(handle.manifest for handle in data.artifacts),
            data.controller, data.forecast, data.allocation)


def check_method(case: MethodCase) -> dict:
    """Check a new Method against its test case: the expected answer, the Plan checks and a saved-result round trip.

    The check plans the case through the public `plan` function and evaluates
    the [Plan](../glossary.md#plan) with the case's callback. It then requires
    the following:

    - The case's independent expected relation accepts the
      [Result](../glossary.md#result).
    - The `error_model` of the [Method](../glossary.md#method) equals the
      Plan's.
    - The Method's `result_type` names the Result class.
    - The wrong Result from `invalid_result` is a valid record that the
      Method's `validate_plan` rejects.
    - The original Result saves, reloads unchanged and still passes the
      relation.

    The wrong-answer step shows that the Method's own Plan and Result check
    catches a scientifically wrong answer under the same Plan, which a
    record's own field checks cannot do.

    `"CONFORMANT"` means this one case passed. It does not certify other
    inputs, physical accuracy, backend support or cost. Nothing beyond the
    case's callback is computed, neither a reference solve nor extra circuits.

    The example at the top of [Extending NWQLib](extending.md) runs it on the
    reference Hadamard Method.

    Args:
        case (MethodCase): The test case.

    Returns:
        report (dict): A dict with `status` (`"CONFORMANT"`), `method` (the descriptor's method
            name), `plan_id`, `result_id`, `scope` and `qualification`.

    Raises:
        TypeError: If the case, the Method or its Result class does not meet the
            Method protocol.
        ValueError: If the expected relation, the wrong-answer check or the saved
            round trip fails.
    """
    from nwqlib.saved_evidence import load_result

    if not isinstance(case, MethodCase):
        raise TypeError("author factory must return an actual MethodCase")
    method = direct_method(case.method)
    selected = plan(
        case.problem,
        method=method,
        output=case.output,
        execution=case.execution,
        shots=case.shots,
        seed=case.seed,
    )
    result = case.evaluate(selected)
    if not isinstance(result, Result) or result.plan is not selected:
        raise ValueError("author case must return the actual selected Plan's attached Result")
    if case.accepts(result) is not True:
        raise ValueError("author's independent expected relation failed")
    if method.error_model(selected) != selected.error_model:
        raise ValueError("Method error model differs from its selected Plan")
    if getattr(method, "result_type", None) is not type(result):
        raise TypeError("Method.result_type must name its actual concrete Result")
    original = result.content_id, selected.content_id, method.content_id
    invalid = case.invalid_result(result)
    if (
        type(invalid) is not type(result)
        or invalid.plan_id != result.plan_id
        or invalid.content_id == result.content_id
    ):
        raise ValueError(
            "falsifier must alter a scientific field in the same concrete Plan/result pair"
        )
    # The wrong Result must pass the record's own field checks, so that only
    # validate_plan can reject it.
    type(invalid).model_validate(invalid.model_dump(mode="json"))
    try:
        invalid.validate_plan(selected)
    except (ValueError, TypeError):
        pass
    else:
        raise ValueError("invalid scientific pair was accepted by validate_plan")
    with TemporaryDirectory(prefix="nwqlib-method-check-") as temporary:
        path = result.save(Path(temporary) / "result")
        loaded = load_result(path, method=type(method))
        if _saved_content(loaded) != _saved_content(result) or case.accepts(loaded) is not True:
            raise ValueError(
                "saved Result lost its original scientific selection or expected relation"
            )
    if (result.content_id, selected.content_id, method.content_id) != original or case.accepts(
        result
    ) is not True:
        raise ValueError("wrong-pair check changed the original legal result")
    return {
        "status": "CONFORMANT",
        "method": method.descriptor.method,
        "plan_id": selected.content_id,
        "result_id": result.content_id,
        "scope": "one explicit author evaluation, independent oracle and same-Plan scientific-pair falsifier",
        "qualification": "not a general scientific or backend qualification",
    }
