"""Tools for authors of a new Method: a standard archive (`FixedCircuitArchive`) and a check on one test case (`check_method`).

The check covers planning, the case's expected relation, the rejection of a
wrong Result by `validate_plan` and a saved-result round trip.
"""

from collections.abc import Callable
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import ClassVar

from pydantic import BaseModel

from nwqlib.algorithms.protocol import Method
from nwqlib.algorithms.registry import direct_method
from nwqlib.core.analysis import Result
from nwqlib.core.planning import Plan
from nwqlib.core.records import Record
from nwqlib.scientist import plan


FIXED_CIRCUIT_FORMAT = "nwqlib.fixed_circuit/1"


class FixedCircuitArchive:
    """Saving and reopening for a Method whose Plan its record, its own Records and built-in blocks describe.

    Put it before `Method` in the bases of the Method class and name the
    Result class in `result_type`, for example
    `class GHZMethod(FixedCircuitArchive, Method)`. It provides the
    `save_archive` and `load_archive` hooks that a Run with a folder,
    `result.save`, `run.save`, `load_result`, `load_run` and `check-method`
    call, so the Method needs no saving code of its own. Loading rebuilds the
    Plan from the saved data and never plans again.

    A Plan is saved this way when each of its parts can be rebuilt:

    - Its Problem and output are either built-in kinds, which keep their
      operator and state inputs in files of their own, or the Method's own
      Records, named in `problem_type` and `output_type` and rebuilt from
      their saved fields. The built-in Problems are `Eigenproblem`,
      `ActiveSpaceProblem`, `LinearDynamics`, `LinearSystem`, `Expectation`,
      `SpectralEstimation` and `Optimization`. An `Optimization` also keeps
      its SymPy objective and variables in a file of their own, which
      loading reads with a reader that builds SymPy expressions only, so the
      Method's analysis can evaluate the objective of a reopened Plan.
    - Its reconstruction is `None` or the Method's own Record, named in
      `reconstruction_type`.
    - Its blocks are ones that `nwqlib.blocks.write_blocks` saves, made by
      block functions such as `select_preparation`, and bound one per
      selected definition of the construction, in the same order. A block
      encoding from `select_block_encoding` is not among them.

    Declare `result_type` and the types above as class attributes with `ClassVar`, so
    they do not become fields of the Method. A Record named there, and the
    Method itself, are saved as their fields, so each is checked, with its
    nested Pydantic models, dataclasses, tuples, lists and dicts, for an operator or state input
    (`OperatorInput`, `StateInput`), whose saved fields keep only its
    description. A Method field that holds such an input, such as a
    `StateData` initial state, is refused for that reason. Saving also
    rebuilds each of them from its saved fields, as loading does, and
    refuses the Plan when one comes back with another content hash, which
    would keep loading from finding the saved Plan. That happens when a field
    declared with `Any` or `object` holds a Record, such as a `Source`,
    which comes back as a plain dict. Declaring the Record type, as in
    `dict[str, Source]`, keeps it.

    For a Result, the same field checks apply when a Run with a directory
    publishes it, or when you save the Result or its Run. Keep numerical
    values in typed fields such as a tuple of amplitudes. A `StateData`
    field alone would save only the description of the state.

    Before any file is written, saving raises `TypeError` for a Plan outside
    this scope, naming the part that cannot be saved. That includes inputs
    bound with `Plan._bind(**native)`. A Method outside the scope writes its
    own `save_archive` and `load_archive`, saving such inputs with
    `files.write_operator` or `files.write_state`, as
    [Add a Method](../algorithm_protocol.md#supported-protected-extension-hooks)
    describes.

    Loading builds the declared classes from the saved fields and imports no
    class named in the saved data, so the Method class is passed explicitly,
    as in `load_result(path, method=GHZMethod)`. The saved data name each
    class by module and qualified name, so another process reopens the Run
    or Result when it imports the Method and its Records from the same
    module.

    Attributes:
        problem_type: The Method's own Problem class, or `None` for a
            built-in Problem.
        output_type: The Method's own output class, or `None` for a built-in
            output.
        reconstruction_type: The class of the Plan's `reconstruction`, or
            `None` when the Method's Plans have none.
    """

    problem_type: ClassVar[type | None] = None
    output_type: ClassVar[type | None] = None
    reconstruction_type: ClassVar[type | None] = None

    def save_archive(self, plan, files):
        """Check that every part of `plan` can be rebuilt, then save it with `files` and return its description.

        Args:
            plan (Plan): A Plan of this Method.
            files (ArchiveFiles): The archive object of the hook.

        Returns:
            saved (dict): The description that `load_archive` reads.

        Raises:
            TypeError: If a part of the Plan cannot be rebuilt from the
                standard archive. Nothing is written then.
        """
        from nwqlib._choice_archive import built_in_outputs, built_in_problems
        from nwqlib.blocks._archive import unsupported_block, write_blocks

        declared = _declared_types(type(self))
        _check_part("Problem", plan.problem, declared["problem_type"], built_in_problems(), "problem_type")
        _check_part("output", plan.output, declared["output_type"], built_in_outputs(), "output_type")
        _check_part("reconstruction", plan.reconstruction, declared["reconstruction_type"], (type(None),),
                    "reconstruction_type")
        # The Method itself is saved as its fields too.
        _refuse_inputs("Method", self)
        if plan._native:
            raise TypeError(f"the Plan holds the live inputs {sorted(plan._native)}, which the standard archive "
                            "cannot restore. Write save_archive and load_archive for this Method")
        if tuple(block.record for block in plan.blocks) != plan.construction.selections:
            raise TypeError("the standard archive restores one bound block per selected definition of the Plan's "
                            "construction, in the same order. Write save_archive and load_archive for this Method")
        name = unsupported_block(plan.blocks)
        if name is not None:
            raise TypeError(f"block {name!r} was not made by an NWQLib block function, so the standard archive cannot "
                            "restore it. Write save_archive and load_archive for this Method")
        fields = plan.to_record()
        current = dict(Method=self, Problem=plan.problem, output=plan.output, reconstruction=plan.reconstruction)
        for role, rebuilt in _own_parts(type(self), fields).items():
            # Loading finds the saved Plan by its content hash, which covers
            # the content hash of each of these parts.
            if rebuilt.content_id != current[role].content_id:
                raise TypeError(
                    f"the {role} {type(rebuilt).__qualname__} changes when it is rebuilt from its saved fields, so "
                    "the saved Plan could not be reopened. A field declared with Any or object rebuilds a Record "
                    "it holds, such as a Source, as a plain dict. Declare the Record type, as in "
                    "dict[str, Source], or write save_archive and load_archive for this Method")
        return dict(
            format=FIXED_CIRCUIT_FORMAT, plan=fields,
            problem=None if declared["problem_type"] else files.write_problem(plan.problem),
            symbolic=_write_symbolic(plan.problem, files),
            output=None if declared["output_type"] else files.write_output(plan.output),
            blocks=write_blocks(plan.blocks, files))

    @classmethod
    def load_archive(cls, saved, files):
        """Rebuild the Plan that `save_archive` saved, with its blocks bound, without planning again.

        Args:
            saved (dict): The description that `save_archive` returned.
            files (ArchiveFiles): The archive object of the hook.

        Returns:
            plan (Plan): The Plan, with its restored blocks bound.

        Raises:
            ValueError: If the saved format or a saved class name differs from
                this Method's declarations.
        """
        from nwqlib._choice_archive import unsupported_archive_format
        from nwqlib.blocks._archive import read_blocks

        if saved.get("format") != FIXED_CIRCUIT_FORMAT:
            raise unsupported_archive_format("fixed-circuit Method archive", saved.get("format"),
                                             FIXED_CIRCUIT_FORMAT)
        fields = saved["plan"]
        parts = _own_parts(cls, fields)
        problem = parts["Problem"] if "Problem" in parts else files.read_problem(saved["problem"])
        if saved["symbolic"] is not None:
            problem = _read_symbolic(problem, saved["symbolic"], files)
        plan = files.read_plan(
            fields,
            problem=problem,
            method=parts["Method"],
            output=parts["output"] if "output" in parts else files.read_output(saved["output"]),
            reconstruction=parts.get("reconstruction"))
        return plan._bind(blocks=read_blocks(saved["blocks"], plan.construction.selections, files))


def _declared_types(cls):
    """The ``problem_type``, ``output_type`` and ``reconstruction_type`` of a `FixedCircuitArchive` Method class.

    The Result class is needed when the Run reopens its completed measurement.
    A name declared as a Record field would join the Method's configuration
    and its content hash, so it is refused, as is a value that is not a class.
    """
    result_type = getattr(cls, "result_type", None)
    if not isinstance(result_type, type) or not issubclass(result_type, Result):
        raise TypeError("declare result_type: ClassVar[type[Result]] on the Method with the Result class "
                        "that analyze returns, so the saved Run can reopen it")
    names = ("problem_type", "output_type", "reconstruction_type")
    if any(name in getattr(cls, "model_fields", {}) for name in names):
        raise TypeError("declare problem_type, output_type and reconstruction_type with ClassVar[type], so that "
                        "they do not become fields of the Method")
    declared = {name: getattr(cls, name) for name in names}
    for name, value in declared.items():
        if value is not None and not isinstance(value, type):
            raise TypeError(f"{name} must be a class or None")
    return declared


def _check_part(role, value, declared, built_in, attribute):
    """Refuse a Problem, output or reconstruction that the standard archive cannot rebuild.

    Without a declaration the part must be one of the ``built_in`` classes,
    which the archive's own readers rebuild. With one it must be exactly that
    class and hold no operator or state input (``_refuse_inputs``).
    """
    if declared is None:
        if type(value) not in built_in:
            raise TypeError(f"the {role} {type(value).__qualname__} is not a built-in kind. Name it in "
                            f"{attribute}: ClassVar[type] on the Method, or write save_archive and load_archive")
        return
    if type(value) is not declared:
        raise TypeError(f"the {role} is a {type(value).__qualname__}, while the Method's {attribute} is "
                        f"{declared.__qualname__}")
    _refuse_inputs(role, value)


class _ResultFieldError(TypeError):
    """A Result cannot be reconstructed from its fields. No publication was attempted."""


def _refuse_inputs(role, value):
    """Reject operator and state inputs nested in fields and containers before saving.

    The standard archive saves ``value`` as its fields, and the saved
    description of such an input restores no numbers. Arrays and scalars
    hold none, so they are not read.
    """
    from nwqlib.operators.inputs import OperatorInput
    from nwqlib.problems.inputs import StateInput

    pending = [(role, value)]
    while pending:
        path, item = pending.pop()
        if isinstance(item, (OperatorInput, StateInput)):
            if role == "Result":
                raise _ResultFieldError(f"{path} would save only the description of the input. "
                                        "Store the numerical values in typed Result fields instead.")
            raise TypeError(f"{path} is an operator or state input, which the saved fields of the "
                            f"{role} cannot restore. Write save_archive and load_archive for this Method, saving it "
                            "with files.write_operator or files.write_state")
        if isinstance(item, BaseModel):
            pending.extend((f"{path}.{name}", getattr(item, name)) for name in type(item).model_fields)
        elif is_dataclass(item) and not isinstance(item, type):
            pending.extend((f"{path}.{field.name}", getattr(item, field.name)) for field in fields(item))
        elif isinstance(item, (tuple, list)):
            pending.extend((f"{path}[{index}]", entry) for index, entry in enumerate(item))
        elif isinstance(item, dict):
            pending.extend((f"{path}[{key!r}]", entry) for key, entry in item.items())


def checked_result_fields(result, *, exclude_computed_fields):
    """Check the fields that a standard Result archive or Run journal will read back."""
    from nwqlib._choice_archive import builtin_method_name

    method = type(result.plan.method)
    cls = getattr(method, "result_type", None)
    if type(result) is not cls:
        raise _ResultFieldError("Method.result_type must name the concrete Result class")
    if builtin_method_name(f"{method.__module__}.{method.__qualname__}"):
        return result if exclude_computed_fields else result.model_dump(mode="json")
    _refuse_inputs("Result", result)
    try:
        fields = result.model_dump(mode="json", exclude_computed_fields=exclude_computed_fields)
        rebuilt = cls.model_validate(fields)
    except (ValueError, TypeError) as error:
        raise _ResultFieldError(f"Cannot save and reconstruct {cls.__qualname__} fields: {error}") from error
    if rebuilt.content_id != result.content_id:
        changed = [name for name in cls.model_fields if type(getattr(result, name)) is not type(getattr(rebuilt, name))]
        raise _ResultFieldError(f"Result fields {changed or cls.__qualname__} change when reopened. "
                                "Declare nested record types explicitly, such as Source or dict[str, Source], "
                                "instead of Any or object.")
    return fields


def _own_parts(cls, fields):
    """Rebuild the Method and its declared Problem, output and reconstruction from the saved Plan fields.

    ``load_archive`` builds the Plan from them, and ``save_archive`` compares
    them with the Plan's parts before it writes anything. A built-in Problem
    or output, which its own files restore, is absent from the returned dict.
    """
    declared = _declared_types(cls)
    parts = dict(Method=cls.model_validate(fields["method"]["fields"]))
    if declared["problem_type"] is not None:
        parts["Problem"] = _saved_record("Problem", fields["problem"], declared["problem_type"])
    if declared["output_type"] is not None:
        parts["output"] = _saved_record("output", fields["output"], declared["output_type"])
    if declared["reconstruction_type"] is not None:
        parts["reconstruction"] = declared["reconstruction_type"].model_validate(fields["reconstruction"])
    return parts


def _saved_record(role, saved, declared):
    """Rebuild a Problem or output of the Method's own class from its saved type name and fields."""
    name = f"{declared.__module__}.{declared.__qualname__}"
    if saved.get("type") != name:
        raise ValueError(f"the saved {role} is a {saved.get('type')}, while the Method declares {name}. Import the "
                         "Method and its Records from the module that saved them")
    return declared.model_validate(saved["fields"])


def _write_symbolic(problem, files):
    """Pickle the SymPy objective and variables of an `Optimization` and return the file's name, or None for another Problem.

    The Problem's saved fields keep only a text description of each
    expression, which nothing evaluates, so an objective that the Method's
    analysis evaluates is saved as the SymPy objects too, as QHD saves it.
    """
    import pickle

    from nwqlib.problems.records import Optimization

    if type(problem) is not Optimization:
        return None
    with files.writer("objective.pickle") as stream:
        pickle.dump((problem.objective, problem.variables), stream, protocol=5)
    return "objective.pickle"


def _read_symbolic(stored, name, files):
    """Return the `Optimization` ``stored``, read from its saved fields, with the SymPy objects of ``name``.

    The pickle is read with QHD's reader, which resolves SymPy expression
    classes only and evaluates no text, and each expression must have the
    ``srepr`` of its saved description (``qhd._durable.live_problem``).
    """
    from nwqlib.algorithms.qhd._durable import live_problem
    from nwqlib.algorithms.qhd.archive import _SymbolicReader

    with files.read_path(name).open("rb") as stream:
        return live_problem(stored, _SymbolicReader(stream).load())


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
            data.controller)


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
