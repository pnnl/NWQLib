"""The user workflow: plan, estimate, compare, prepare, submit, solve and reopen saved Runs and Results."""

from dataclasses import dataclass

from nwqlib._limits import ResourceLimitError
from nwqlib.algorithms.protocol import ApplicabilityError, Method
from nwqlib.core.planning import Plan, RandomStreams, planning_call


@dataclass(frozen=True)
class ComparisonRow:
    """One Method of a comparison, with its Plan and resource estimate.

    [`compare`][nwqlib.scientist.compare] builds the rows, and
    `Comparison.select(index)` returns one. Pass a row to
    [`solve`][nwqlib.scientist.solve] or [`prepare`][nwqlib.scientist.prepare]
    to run its Plan.

    A row has no Plan in two cases:

    - A Method that cannot handle the Problem gives a row with a `reason`
      and no Plan. Running that row raises `ApplicabilityError`.
    - A Method whose planning needs more memory or work than a limit allows
      gives a row with a `reason`, no Plan and `resource_limited=True`.
      Running that row raises `ResourceLimitError`, a `ValueError`.

    Reading a row builds no circuit. The fields below are read-only.

    Attributes:
        method: The configured Method. The row's Plan was made by this Method.
        plan: The Method's Plan, or `None` when the Method cannot handle the
            Problem or its planning exceeded a limit.
        reason: Why the row has no Plan, or `None` for a row with a Plan. For
            a limit, it states what the planning step needs.
        estimate: The `WorkloadEstimate` for this Plan, or `None` for a row without a Plan.
        resource_limited: `True` when planning stopped at a memory or work
            limit, so this Method may plan the Problem under a higher limit.
            It is `False`, the default, for a row with a Plan and for a Method
            that cannot handle the Problem.
    """

    method: Method
    plan: Plan | None
    reason: str | None = None
    estimate: object = None
    resource_limited: bool = False

    def __post_init__(self):
        """Check the Method, Plan and estimate or the reason why planning stopped."""
        from nwqlib.resources import WorkloadEstimate

        if not isinstance(self.method, Method):
            raise TypeError("comparison row requires its configured Method")
        if self.plan is None:
            if (
                not isinstance(self.reason, str)
                or not self.reason.strip()
                or self.estimate is not None
            ):
                raise ValueError("blocked row requires its reason and no fabricated estimate")
        elif (
            not isinstance(self.plan, Plan)
            or self.plan.method.content_id != self.method.content_id
            or self.reason is not None
            or self.resource_limited
        ):
            raise ValueError("comparison row must preserve its selected Method/Plan association")
        if isinstance(self.estimate, WorkloadEstimate):
            if self.estimate.construction_id != self.plan._construction_id:
                raise ValueError("comparison resources differ from the selected construction")
            # A Program estimate may serve every Plan of its construction, but
            # measurements kept with it belong to one Plan.
            if self.estimate.plan_id is not None and (
                self.estimate.plan_id != self.plan.content_id
                or self.estimate.measurements != self.plan.measurements
            ):
                raise ValueError("comparison resources keep the measurements of another Plan")
        elif self.estimate is not None:
            raise TypeError("comparison estimate requires actual selected resource evidence")

    def __str__(self):
        """Show why the Plan cannot run, or its execution mode and measurement counts."""
        name = type(self.method).__name__
        if self.plan is not None:
            if self.plan.requirements:
                return f"{name}: " + " ".join(self.plan.requirements)
            counts = "classical" if self.plan.execution == "classical" else self.plan.measurements._head()
            return " ".join((f"{name}: planned ({counts})", *self.plan._method_summary_lines()))
        return f"{name}: {'resource limited' if self.resource_limited else 'not planned'}: {self.reason}"

    def __repr__(self):
        return str(self)

    def _repr_pretty_(self, printer, cycle):
        printer.text(f"{type(self).__name__}(...)" if cycle else str(self))


@dataclass(frozen=True)
class Comparison:
    """The Plans and resource estimates of several Methods for one Problem.

    [`compare`][nwqlib.scientist.compare] returns it, with one row per Method
    in the order the Methods were given. `select(index)` returns a row to pass
    to [`solve`][nwqlib.scientist.solve] or
    [`prepare`][nwqlib.scientist.prepare]. The fields below are read-only.

    Attributes:
        problem: The Problem shared by every row.
        rows: The [`ComparisonRow`][nwqlib.scientist.ComparisonRow] records,
            in the order the Methods were given. Selecting a row returns it
            unchanged, with its Plan and resource estimate.
    """

    problem: object
    rows: tuple[ComparisonRow, ...]

    def __post_init__(self):
        """Require one shared Problem, so rows compare methods on the same scientific target."""
        from nwqlib.problems.records import ProblemRecord

        if (
            not isinstance(self.problem, ProblemRecord)
            or type(self.rows) is not tuple
            or not self.rows
        ):
            raise TypeError("comparison requires one original Problem and finite immutable rows")
        if any(
            not isinstance(row, ComparisonRow)
            or row.plan is not None
            and row.plan.problem.content_id != self.problem.content_id
            for row in self.rows
        ):
            raise ValueError("comparison rows must address the same original scientific Problem")

    def __str__(self):
        """Summarize the comparison: the Problem type, then one line per row in `rows` order.

        Each line starts with the row index that `select` takes. The fields
        hold the Problem and every row in full.
        """
        lines = [f"Comparison for {type(self.problem).__name__}:"]
        # Compare scalar choices only. Expanding states, operators and
        # circuit lists can be more work than inspecting the Plan.
        from nwqlib.core.records import _NOT_DISPLAYED

        variants = {}
        for row in self.rows:
            cls = type(row.method)
            fields = variants.setdefault(cls, {})
            for key in cls.model_fields:
                if key in _NOT_DISPLAYED:
                    continue
                value = getattr(row.method, key)
                values = fields.setdefault(key, set())
                if value is None or type(value) in (bool, int, float, str):
                    values.add(repr(value))
                else:
                    values.add(None)
        for index, row in enumerate(self.rows):
            fields = variants[type(row.method)]
            choices = ", ".join(f"{key}={getattr(row.method, key)!r}" for key, values in fields.items()
                                if None not in values and len(values) > 1)
            lines.append(f"  [{index}] {row}" + (f" ({choices})" if choices else ""))
        return "\n".join(lines)

    def __repr__(self):
        return str(self)

    def _repr_pretty_(self, printer, cycle):
        printer.text(f"{type(self).__name__}(...)" if cycle else str(self))

    def select(self, index):
        """Return the row at `index`, unchanged.

        Any row can be selected, including one without a Plan. Running a row
        without a Plan raises `ApplicabilityError` with the row's `reason`, or
        `ResourceLimitError` when the row has `resource_limited=True`.

        Args:
            index (int): Row position, from 0 to `len(rows) - 1`.

        Returns:
            row (ComparisonRow): The row at that position.

        Raises:
            IndexError: If `index` is not an integer in that range.
        """
        from nwqlib._validation import integer

        try:
            index = integer(index, "index", 0)
        except ValueError as error:
            raise IndexError("comparison selection requires a nonnegative row index") from error
        if index >= len(self.rows):
            raise IndexError("comparison selection requires an original nonnegative row index")
        return self.rows[index]


def _check_shots(shots):
    """Require a positive count, or None, which leaves the readout to the Method."""
    from nwqlib._validation import integer

    return None if shots is None else integer(shots, "shots", 1)


def _declared_methods(problem):
    """Name the built-in Methods that declare the type of ``problem``, as ``methods(problem)`` lists them.

    For a ``ConstrainedOptimization``, which no Method declares, the text
    names the solver entry instead.
    """
    from nwqlib.problems.records import _CONSTRAINED_ENTRY, ConstrainedOptimization

    name = type(problem).__name__
    names = [entry.factory.partition(":")[2] for entry in methods(problem)]
    if names:
        return f"built-in Methods that declare {name}: {', '.join(names)}"
    text = f"no built-in Method declares {name}"
    if isinstance(problem, ConstrainedOptimization):
        text += "; " + _CONSTRAINED_ENTRY
    return text


def plan(
    problem, *, method=None, output=None, accuracy=None, execution="quantum", shots=None, seed=None
):
    """Plan how a Method computes the requested output of a Problem, without running it.

    The Method chooses its construction, circuits and readout once, and the
    returned [`Plan`][nwqlib.core.planning.Plan] fixes the Problem, Method,
    output, readout and the state of the random streams after the Method's
    planning draws. [`solve`][nwqlib.scientist.solve],
    [`prepare`][nwqlib.scientist.prepare] and
    [`submit`][nwqlib.scientist.submit] run this Plan and never plan again, so
    a different choice needs a new Plan. Planning computes what the Method
    needs to build its circuits and takes no measurement.
    [`estimate`][nwqlib.scientist.estimate] reads the Plan's resource counts.

    Args:
        problem (ProblemRecord): A Problem such as `Eigenproblem`.
        method (Method): Configured Method such as `Lanczos()`. Required.
        output (OutputRecord | None): Requested output, such as `Eigenvalue()`.
            When it is omitted, the Problem's default output is used.
        accuracy (Accuracy | None): Optional accuracy request. A Method that
            defines `sampling_shots` uses it to choose the shots, and the Plan
            records the request in `selection_accuracy`. Any other Method
            raises `ApplicabilityError`. It does not assert the accuracy
            achieved.
        execution (str): `"quantum"` (the default) or `"classical"`, which
            evaluates the Method's numerical model on this computer.
        shots (int | None): Positive shot count, or `None` (the default) to
            leave the readout to the Method. Many Methods then use exact
            readout without shot sampling, subject to numerical rounding.
            Others choose shots, for example `Lanczos(sampling=...)`.
            Guided QSCI requires at least four shots in total across its
            circuits. `QSCI.from_preparations` requires a positive count
            per supplied preparation. See [Exact and sampled
            execution](../scientist.md#exact-and-sampled-execution).
        seed (int | None): Nonnegative seed of the random streams. When it is
            omitted, NumPy draws fresh entropy, and the Plan records that
            entropy in `randomness`.

    Returns:
        plan (Plan): The Plan. Its `content_id` identifies it, and every
            Result computed from it names it in `plan_id`.

    Raises:
        TypeError: If `method` is omitted or is not a Method. Without
            `method`, the message names the built-in Methods that declare the
            Problem's type, as `methods(problem)` lists them.
        ValueError: If `execution` is neither `"quantum"` nor `"classical"`,
            if a supplied `shots` count is below 1, if `seed` is
            negative or not an integer, or if `output` has a unit whose
            symbol differs from the one the Problem or the output kind
            defines.
        ApplicabilityError: If the Method cannot compute this output of this
            Problem, or if `accuracy` is given to a Method without
            `sampling_shots`. When the Method does not declare the Problem's
            type, the message also names the built-in Methods that do,
            unless it already names one of them.

    Examples:
        The eigenvalues of `[[2, 1], [1, 2]]` are 1 and 3:

        >>> from nwqlib import Eigenproblem, plan, solve
        >>> from nwqlib.algorithms import Lanczos
        >>> problem = Eigenproblem(A=[[2.0, 1.0], [1.0, 2.0]])
        >>> method = Lanczos(initial_state=[1, 0], krylov_dimension=2)
        >>> selected = plan(problem, method=method, seed=7)
        >>> print(type(selected.output).__name__, selected.execution, selected.shots)
        Eigenvalue quantum None
        >>> print(round(solve(selected).eigenvalue, 10))
        1.0
    """
    if method is None:
        raise TypeError("plan requires method=; " + _declared_methods(problem))
    if not isinstance(method, Method):
        raise TypeError("method must be an immutable configured Method")
    if execution not in {"quantum", "classical"}:
        raise ValueError("execution must be 'quantum' or 'classical'")
    shots = _check_shots(shots)
    if output is None:
        output = problem.default_output()
    try:
        return _plan_with_streams(
            problem, method, output, execution, shots, RandomStreams(seed), accuracy=accuracy
        )
    except ApplicabilityError as error:
        # A Method that does not declare the Problem's type names what it
        # needs. The Methods that declare it are added unless the message
        # already names one, as a more specific remedy does.
        names = [entry.factory.partition(":")[2] for entry in methods(problem)]
        if (getattr(problem, "kind", None) not in method.descriptor.problem_families and names
                and error.args and isinstance(error.args[0], str)
                and not any(name in error.args[0] for name in names)):
            error.args = (f"{error.args[0]}; {_declared_methods(problem)}", *error.args[1:])
        raise


def _plan_with_streams(problem, method, output, execution, shots, streams, *, accuracy=None):
    """Call ``Method.plan`` and check that the Plan keeps what the caller supplied.

    With ``accuracy``, the Method's ``sampling_shots`` first chooses the
    shots, and a Method without it raises ``ApplicabilityError``. The Plan
    must hold the same Problem, Method and output objects, the state of the
    random streams after the planning draws and the accuracy criterion that
    chose its shots. A Plan that substituted any of them would attach later data
    to a question the caller did not ask. Both calls run inside one
    `core.planning.planning_call`, so the Method can compute a choice
    they share once (`planning_memo`).
    """
    with planning_call():
        if accuracy is not None:
            connector = getattr(method, "sampling_shots", None)
            if not callable(connector):
                raise ApplicabilityError(
                    f"{type(method).__name__} has no selected accuracy connector; "
                    "use its explicit scientific controls. Method authors can supply "
                    "sampling_shots(self, problem, *, output, accuracy, execution, shots); "
                    "see docs/algorithm_protocol.md"
                )
            shots = _check_shots(connector(
                problem, output=output, accuracy=accuracy, execution=execution, shots=shots
            ))
        # An output unit that conflicts with the Problem's unit would relabel an
        # unconverted value. Reject it before the Method selects anything. The
        # check belongs to the library's OutputRecord kinds. An output record that
        # a Method defines under the algorithm protocol states its own frame.
        from nwqlib.problems.records import OutputRecord
        if isinstance(output, OutputRecord):
            output.frame(problem)
        selected = method.plan(
            problem,
            output=output,
            execution=execution,
            shots=shots,
            rng=streams,
            **({"accuracy": accuracy} if accuracy is not None else {}),
        )
    if not isinstance(selected, Plan):
        raise TypeError("Method.plan must return its selected Plan")
    if (
        selected.problem is not problem
        or selected.method is not method
        or selected.output is not output
    ):
        raise ValueError(
            "Method.plan must preserve the original Problem, configured Method and selected output"
        )
    if selected.randomness != streams.snapshot():
        raise ValueError("Plan randomness must snapshot the actual streams after planning draws")
    if selected.selection_accuracy != accuracy:
        raise ValueError("Plan must preserve the criterion that actually selected its acquisition")
    return selected


def prepare(plan, *, backend=None, limits=None, progress=None, directory=None, settings="first"):
    """Build the circuits of a Plan for a backend, without submitting them.

    `prepare` creates a new [`Run`][nwqlib._prepared_execution.Run] for the
    Plan and builds its first circuit, or every circuit with `settings="all"`.
    Pass the result to [`submit`][nwqlib.scientist.submit] to run it, or
    inspect the circuits first with `Prepared.circuits` and
    `Prepared.inspect_resources`.

    The returned Prepared holds the open Run, which the caller closes, for
    example with `with prepared.run as run:`. If preparation fails, the Run
    is closed and the error names its saved folder, if any.

    When the Plan's experiments are fixed in advance, rather than chosen from
    earlier outcomes, every circuit, shot and preparation of the whole Plan
    is checked against the Run's limits before anything is built.

    `settings`. With `"first"`, the setting that the Method submits first is
    the first experiment when the experiments are fixed. `"all"` prepares
    every setting of fixed experiments in Plan order, with one setting for
    each point of an experiment's range axes, so that `Prepared.circuits`,
    `Prepared.setting_names`, inspection and compilation by index cover the
    whole Plan.

    With `settings="all"`, each setting is prepared and counted once, a Run
    with a folder saves it, and `submit` uses these preparations. The limit
    check for fixed experiments already covers them, so `"all"` adds nothing
    to the limits and prepares nothing that a completed `submit` would not.

    `settings="all"` needs local Aer, local NWQ-Sim or classical execution
    on this computer. For another backend, `prepare` raises `ValueError`
    before a Run exists, because its preparation can be a remote compilation
    that the provider charges for. This restriction lasts until the cost
    disclosure and the handling of pending remote preparations are decided
    ([Preparing every setting on remote
    backends](../ROADMAP.md#preparing-every-setting-on-remote-backends)).

    A Method whose later settings or shot counts depend on earlier
    outcomes rejects `settings="all"` with a `ValueError` before a Run
    exists. This applies to RWPE, ADAPT, Lanczos with `SensitivitySampling`
    and `FixedGCIM` or QFD with `PencilSampling`. Use the default
    `settings="first"` to prepare the next setting.

    Args:
        plan (Plan | ComparisonRow): A Plan or a row from `compare`.
        backend (object | None): Backend to run on. When it is omitted,
            local Aer runs quantum execution, and this computer runs
            classical execution.
        limits (ExecutionLimits | None): Limits on the Run's total
            preparations, circuits, shots and stored data. When it is
            omitted, the defaults of
            [`ExecutionLimits`][nwqlib.execution.ExecutionLimits] apply.
        progress (object | None): Progress callback, called as
            `callback(stage, done, total)`. `False` disables progress
            reports, and `None` permits the default notebook display.
        directory (str | os.PathLike | None): New folder in which the Run
            saves its state as it runs, so that
            [`load_run`][nwqlib.scientist.load_run] can reopen it.
        settings (str): Which settings to prepare now, `"first"` (the
            default) or `"all"`. A [setting](../glossary.md#setting) is one
            Plan experiment with the parameter values it is prepared with.
            `"first"` prepares the setting that the Method submits first, and
            `submit` prepares each later one when it reaches it. `"all"`
            prepares every setting of fixed experiments now. See `settings`
            above.

    Returns:
        prepared (Prepared): The prepared circuits and their open Run
            (`prepared.run`). Nothing has been submitted.

    Raises:
        TypeError: If `plan` is neither a Plan nor a row of a comparison.
        ValueError: If `settings` is neither `"first"` nor `"all"`, or if
            `"all"` is requested on another backend or for a Method that
            rejects it.
        ApplicabilityError: If `plan` is a row without a Plan whose Method
            cannot handle the Problem, or the Plan lists unmet requirements.
        ResourceLimitError: If `plan` is a row with `resource_limited=True`.
            It is a `ValueError` and carries the row's `reason`.

    Examples:
        See [`submit`][nwqlib.scientist.submit].
    """
    if settings not in ("first", "all"):
        raise ValueError("settings must be 'first' or 'all'")
    if settings == "all" and backend is not None:
        from nwqlib._prepared_execution import LOCAL_SIMULATORS

        kind = getattr(backend, "kind", type(backend).__name__)
        if kind not in LOCAL_SIMULATORS:
            raise ValueError(
                "prepare(..., settings='all') needs local Aer, local NWQ-Sim or classical host "
                f"execution in this version, and backend {kind!r} is none of them. On other "
                "backends a preparation can be a remote compilation with a provider charge. The "
                "selected construction is the same on every backend, so for counts or exact "
                "readout, prepare(plan, settings='all') with the default Aer backend shows every "
                "circuit that fits the local simulator memory for inspection or "
                "compilation. Only the backend's own compilation differs"
            )
    if isinstance(plan, ComparisonRow):
        # ComparisonRow construction already bound its Method, Plan and estimate.
        row = plan
        if row.plan is None:
            raise (ResourceLimitError if row.resource_limited else ApplicabilityError)(row.reason)
        plan = row.plan
    from nwqlib._prepared_execution import Prepared, Run

    if not isinstance(plan, Plan):
        raise TypeError("prepare requires an already selected Plan")
    # A refusal of "all" comes before the Run, so it leaves no Run folder.
    refusal = plan.method.prepare_all_refusal() if settings == "all" else None
    if refusal is not None:
        raise ValueError(refusal)
    run = Run(plan, backend=backend, limits=limits, progress=progress, directory=directory)
    try:
        run.progress("input", 1, 1)
        plan.method.prepare(plan, run=run, settings=settings)
    except BaseException as error:
        if run.directory is not None:
            error.add_note(f"Original preparation data is saved at {run.directory}")
        run.close()
        raise
    return Prepared(run)


def submit(prepared):
    """Start running prepared circuits and return their Run.

    `submit` starts the Run of `prepared` and returns it when the run is
    complete or the Method has to wait for results from the backend.
    `run.result` holds the Result once the run is complete, and
    [`Run.wait`][nwqlib._prepared_execution.Run.wait] waits for it.

    Enter `with prepared.run as run:` before submitting, so that the Run is
    closed. The caller keeps the Run through `prepared.run`, also when
    `submit` raises.

    A `Prepared` starts its Run once. A second call raises `RuntimeError`
    before any work, also when the first call raised, and leaves the Run as
    it was. `prepared.run.wait()` or `prepared.run.resume()` continues the
    Run while it is open, and [`load_run`][nwqlib.scientist.load_run]
    reopens a Run with a folder after it is closed. To run the Plan again,
    call `prepare` for a new Run. Its seed draws start where the first
    Run's started, so a sampler that takes the seed, such as Aer's, can
    repeat the first Run's random draws.

    Args:
        prepared (Prepared): The return value of
            [`prepare`][nwqlib.scientist.prepare].

    Returns:
        run (Run): The started Run.

    Raises:
        TypeError: If `prepared` is not the return value of `prepare`.
        RuntimeError: If `submit` was already called with `prepared`.
            Nothing is prepared, submitted or counted.
        ValueError: If a circuit that `Run.release_native` released would
            exceed the Method's memory limit when read back. Nothing is
            counted against any limit.
        RunFailed: If the run fails or an attempt's outcome cannot be
            recovered.

    Examples:
        The state `|0>` gives `<Z> = 1` in every shot:

        >>> from nwqlib import Expectation, plan, prepare, submit
        >>> from nwqlib.algorithms import ExpectationMethod
        >>> problem = Expectation(state=[1.0, 0.0],
        ...                       observable=[[1.0, 0.0], [0.0, -1.0]])
        >>> selected = plan(problem, method=ExpectationMethod(), shots=64,
        ...                 seed=7)
        >>> prepared = prepare(selected)
        >>> print(prepared.setting_names)
        ('group_0',)
        >>> with prepared.run:
        ...     result = submit(prepared).wait()
        >>> print(result.value)
        1.0
    """
    from nwqlib._prepared_execution import Prepared

    if not isinstance(prepared, Prepared):
        raise TypeError("submit requires the opaque object returned by prepare")
    run = prepared.run
    # A second submit of the same Prepared must neither repeat paid work nor
    # return a Run that a caller would analyze as a second, independent execution.
    if run._state["started"]:
        reopen = ("" if run.directory is None
                  else f", and nwqlib.load_run reopens its folder {run.directory} after it is closed")
        raise RuntimeError(
            "submit(prepared) starts the Run of a Prepared once, and this Run has started, so nothing was "
            f"submitted. prepared.run.wait() or prepared.run.resume() continues it while it is open{reopen}. "
            "A new Run from nwqlib.prepare(plan) starts its seed draws where this Run started, so a sampler that "
            "takes the seed, such as Aer's, can repeat this Run's random draws")
    # A backend can accept work before the first pass raises. Mark the
    # Run started now so recovery uses its attempts, even on that path.
    run._state["started"] = True
    return run.resume()


def solve(
    problem_or_plan,
    *,
    method=None,
    output=None,
    accuracy=None,
    backend=None,
    execution=None,
    shots=None,
    seed=None,
    limits=None,
    progress=None,
):
    """Solve a Problem with a Method and return its Result.

    Given a Problem, `solve` first plans the computation. Each call starts
    a new Run, even for an existing Plan. It applies `limits`, runs the
    circuits or classical model, waits for the Result and closes the Run.
    It does not run a reference check of the answer.

    Use `prepare(plan, directory=..., limits=...)` and `submit` to choose
    the Run folder or inspect circuits before measurement. To continue
    existing work, reopen that folder with `load_run`.

    If preparing or running fails, the Run is closed and the error names its
    saved folder, if any. [`load_run`][nwqlib.scientist.load_run] reopens
    that folder. For example, it lets you analyze the counts of IBM jobs that
    ran before a circuit was rejected for exceeding a native-depth limit.

    Args:
        problem_or_plan (object): A Problem such as `Eigenproblem`, a `Plan`
            from `plan`, or a `ComparisonRow` from `compare`. A Plan or row
            already fixes the method, output and measurement settings, so
            `method`, `output`, `accuracy`, `execution`, `shots` and `seed`
            must then be omitted.
        method (Method | None): Configured Method such as `Lanczos()`,
            required with a Problem.
        output (OutputRecord | None): Output requested from a Problem, such as
            `Eigenvalue()`. When it is omitted, the Problem's default output
            is used.
        accuracy (Accuracy | None): Optional accuracy request. A Method that
            defines `sampling_shots` uses it to choose the shots, and any
            other Method raises `ApplicabilityError`. It does not assert the
            accuracy achieved.
        backend (object | None): Backend to run on. When it is omitted, the
            local default for the execution mode is used.
        execution (str | None): `"quantum"` (the default for a Problem) or
            `"classical"`, which evaluates that Method's numerical model.
        shots (int | None): With a Problem, a positive shot count or
            `None` (the default) for the Method's choice of readout. Many
            Methods then use exact readout without shot sampling, subject
            to numerical rounding. Others choose shots, for example
            `Lanczos(sampling=...)`. Guided QSCI requires at least four shots
            in total across its circuits. `QSCI.from_preparations` requires
            a positive count per supplied preparation. See [Exact and
            sampled execution](../scientist.md#exact-and-sampled-execution).
        seed (int | None): Nonnegative seed of the random streams that
            planning and measurement of a Problem use. A seed does not
            establish statistical independence.
        limits (ExecutionLimits | None): Optional
            [`ExecutionLimits`][nwqlib.execution.ExecutionLimits] for the
            Run's preparation and execution.
        progress (object | None): Optional progress callback, called as
            `callback(stage, done, total)`. `False` disables progress
            reports, and `None` permits the default notebook display.

    Returns:
        result (nwqlib.core.analysis.Result): The Method's Result, with its
            Plan and run data attached. For example, a
            [`LanczosResult`][nwqlib.algorithms.lanczos.records.LanczosResult]
            holds the answer in `eigenvalue`.

    Raises:
        TypeError: If a Problem is given without `method`. The message names
            the built-in Methods that declare the Problem's type, as
            `methods(problem)` lists them. For a `ConstrainedOptimization`,
            which no Method declares, it names
            `nwqlib.algorithms.qhd.solve_augmented_lagrangian` instead.
        ValueError: If a Plan or row is given with `method`, `output`,
            `accuracy`, `execution`, `shots` or `seed`. Pass them to a new
            `plan(...)` instead. With a Problem, it is also raised for the
            invalid values that `plan` lists.
        ApplicabilityError: As for `plan`, if the Method cannot compute this
            output of this Problem or `accuracy` is given to a Method without
            `sampling_shots`. As for `prepare`, if a row without a Plan is
            given or the Plan lists unmet requirements.
        ResourceLimitError: As for `prepare`, if a row with
            `resource_limited=True` is given. Planning a Problem that exceeds
            a limit raises it too. It is a `ValueError`.
        RunFailed: As for `Run.wait`, if the run fails or the outcome of an
            attempt cannot be recovered.

    Examples:
        The smallest eigenvalue of `[[1.5, -1], [-1, 0.5]]` is
        `(2 - sqrt(5)) / 2 = -0.1180339887...`. Lanczos with a full
        two-dimensional trial space recovers it from exact probabilities:

        >>> from nwqlib import Eigenproblem, solve
        >>> from nwqlib.algorithms import Lanczos
        >>> problem = Eigenproblem(A=[[1.5, -1], [-1, 0.5]])
        >>> method = Lanczos(initial_state=[1, 0], krylov_dimension=2)
        >>> result = solve(problem, method=method, seed=7)
        >>> print(round(result.eigenvalue, 10))
        -0.1180339887
    """
    if isinstance(problem_or_plan, (Plan, ComparisonRow)):
        overrides = [name for name, value in (
            ("method", method), ("output", output), ("accuracy", accuracy),
            ("execution", execution), ("shots", shots), ("seed", seed),
        ) if value is not None]
        if overrides:
            raise ValueError(
                f"a selected Plan cannot be overridden with {', '.join(overrides)}; "
                f"supply {', '.join(overrides)} to a new plan(...) to change science or acquisition"
            )
        selected = problem_or_plan
    else:
        if method is None:
            raise TypeError("solve requires method= when given a raw Problem; " + _declared_methods(problem_or_plan))
        selected = plan(
            problem_or_plan,
            method=method,
            output=output,
            accuracy=accuracy,
            execution="quantum" if execution is None else execution,
            shots=shots,
            seed=seed,
        )
    prepared = prepare(selected, backend=backend, limits=limits, progress=progress)
    with prepared.run as run:
        try:
            return submit(prepared).wait()
        except BaseException as error:
            # The caller never receives this Run, so the error names the
            # folder that keeps its saved data.
            if run.directory is not None:
                error.add_note(f"Original execution data is saved at {run.directory}")
            raise


def estimate(plan, *, context=None):
    """Count the resources of a Plan without compiling or executing its circuits.

    The `WorkloadEstimate` gives qubit, gate and memory counts from the
    Plan's construction. A count without a formula is unavailable.
    For a dense complex128 simulation, read the [memory lower bound](../resources.md#state-vector-memory)
    with `workload.quantity("statevector_bytes", location="logical_device")`.

    `workload.measurements` gives the requested shots, measurement visits
    and shots per visit of one complete run, as [`plan.measurements`](../resources.md#requested-shots-of-a-plan)
    gives them. These counts appear first when you print the estimate. They
    can differ from the counts of the construction, for example when a
    Method measures each setting in a pilot and a main stage.

    See [Estimate resources](../resources.md) for the units and conditions of each count.

    When the Method returns a reason from
    [`Method.query_catalog_reason`][nwqlib.algorithms.protocol.Method.query_catalog_reason],
    as ADAPT does, the Plan's experiments are templates of queries whose
    parameter values its iteration chooses from earlier outcomes. The
    estimate then reports a count as zero only when no query can contribute
    to it, and it reports the widths and byte peaks of the templates.

    For such a Plan, the estimate leaves the other counts unavailable with
    that reason. The exceptions are
    `root_setting_declarations` and `root_repetitions`, the setting
    declarations and body repetitions of a `MeasurementBatch` at the root of
    the [Program](../glossary.md#program), which keep their values.

    Args:
        plan (Plan): The Plan to estimate.
        context (ResourceContext | None): Counting options, such as the gate
            basis (`ResourceContext(basis="cx")`) and the schedule of
            independent executions. When it is omitted, `ResourceContext()`
            applies.
    Returns:
        estimate (WorkloadEstimate): Read one count with `estimate.quantity(metric)`.

    Raises:
        TypeError: If `plan` is not a Plan.

    Examples:
        The Plan requests 64 shots of a one-qubit circuit:

        >>> from nwqlib import Expectation, estimate, plan
        >>> from nwqlib.algorithms import ExpectationMethod
        >>> problem = Expectation(state=[1.0, 0.0],
        ...                       observable=[[1.0, 0.0], [0.0, -1.0]])
        >>> selected = plan(problem, method=ExpectationMethod(), shots=64,
        ...                 seed=7)
        >>> workload = estimate(selected)
        >>> print(workload.quantity("shots").fact.value.numerator)
        64
        >>> width = workload.quantity("logical_width",
        ...                           location="logical_device")
        >>> print(width.fact.value.numerator)
        1
    """
    if not isinstance(plan, Plan):
        raise TypeError("estimate requires a selected Plan")
    from nwqlib.resources import estimate as fold

    return fold(plan.construction, context=context, catalog=plan.method.query_catalog_reason())._for_plan(plan)


def compare(
    problem,
    *,
    methods,
    output=None,
    accuracy=None,
    execution="quantum",
    shots=None,
    seed=None,
    context=None,
):
    """Plan one Problem with several Methods and estimate the resources of each Plan.

    `compare` returns a [`Comparison`][nwqlib.scientist.Comparison] with one
    row per Method, in the order given. Each row holds the Method's Plan and
    its resource estimate, as [`estimate`][nwqlib.scientist.estimate] gives
    it. The comparison takes no measurements and computes no reference
    value. Pass a row to [`solve`][nwqlib.scientist.solve] or
    [`prepare`][nwqlib.scientist.prepare] to run it.

    A row has no Plan in two cases:

    - A Method that cannot handle the Problem gives a row with a `reason`
      and no Plan instead of an error.
    - A Method whose planning stops at a memory or work limit, default or
      explicit, gives a row with the rejection in `reason`, no Plan and
      `resource_limited=True`.

    A limit therefore decides whether that row has a Plan, and never which
    Methods are compared or what the other rows hold. Such a row does not
    show that more capacity would plan it. It also does not show that every
    remaining assumption of the Method holds.

    An invalid input or option raises from `compare`. A numerical or
    accuracy failure in planning also raises from `compare`. Such a failure
    is neither a limit nor an assumption that does not hold.

    Each Method plans with its own child of one
    `numpy.random.SeedSequence(seed)`, so no Method's planning draws shift
    another's. With an integer `seed`, every row is reproducible. A child
    belongs to a position in `methods`. A row without a Plan therefore
    leaves the Plans of the other rows unchanged, and reordering the Methods
    can change a Method's Plan.

    The [Plan, compare and solve](../scientist.md) guide shows a comparison.

    Args:
        problem (ProblemRecord): The Problem every Method plans.
        methods (list | tuple): Configured Methods, at least one.
        output (OutputRecord | None): Requested output. When it is omitted,
            the Problem's default output is used.
        accuracy (Accuracy | None): Optional accuracy request, as for
            [`plan`][nwqlib.scientist.plan]. A Method without
            `sampling_shots` then gives a row with a reason.
        execution (str): `"quantum"` (the default) or `"classical"`.
        shots (int | None): Positive count passed to each Method, or
            `None` (the default) for each Method's choice of readout.
            A common count can give different totals. For example,
            `shots=8` requests eight shots in total for guided QSCI and
            eight per preparation for `QSCI.from_preparations`.
            See [Exact and sampled execution](../scientist.md#exact-and-sampled-execution).
        seed (int | None): Nonnegative seed shared by the rows, as described
            above. When it is omitted, NumPy draws fresh entropy.
        context (ResourceContext | None): Counting options for the resource
            estimates. When it is omitted, `ResourceContext()` applies.

    Returns:
        comparison (Comparison): One row per Method, in the order given.

    Raises:
        TypeError: If `methods` is not a nonempty list or tuple.
        ValueError: If `shots` or `seed` is invalid.

    Examples:
        For `Z + I`, Lanczos from the state `|+>` with one Krylov vector
        projects onto that state, whose energy is 1. FixedGCIM with the
        trial states `|+>` and `|+i>` spans the whole space, whose
        eigenvalues are 0 and 2:

        >>> from nwqlib import Eigenproblem, compare, solve
        >>> from nwqlib.algorithms import FixedGCIM, Lanczos
        >>> problem = Eigenproblem(A=[[2.0, 0.0], [0.0, 0.0]])
        >>> plus, plus_i = [1.0, 1.0], [1.0, 1j]
        >>> comparison = compare(problem, methods=(
        ...     Lanczos(initial_state=plus, krylov_dimension=1),
        ...     FixedGCIM(basis=(plus, plus_i)),
        ... ), seed=7)
        >>> for row in comparison.rows:
        ...     print(row.method.descriptor.method, row.reason)
        chebyshev_lanczos None
        fixed_gcim None
        >>> for index in range(2):
        ...     result = solve(comparison.select(index))
        ...     print(round(result.eigenvalue, 10))
        1.0
        0.0
    """
    if not isinstance(methods, (tuple, list)) or not methods:
        raise TypeError("methods must be a nonempty finite list or tuple")
    import numpy as np

    shots = _check_shots(shots)
    if seed is not None:
        from nwqlib._validation import integer
        seed = integer(seed, "seed", 0)
    children = np.random.SeedSequence(seed).spawn(len(methods))
    rows = []
    for method, child in zip(methods, children, strict=True):
        try:
            selected = _plan_with_streams(
                problem,
                method,
                output or problem.default_output(),
                execution,
                shots,
                RandomStreams.from_sequence(child),
                accuracy=accuracy,
            )
        except ApplicabilityError as error:
            rows.append(ComparisonRow(method, None, str(error)))
        except ResourceLimitError as error:
            rows.append(ComparisonRow(method, None, str(error), resource_limited=True))
        else:
            rows.append(ComparisonRow(method, selected, estimate=estimate(selected, context=context)))
    return Comparison(problem, tuple(rows))


def load_result(path, *, method=None):
    """Reopen a Result saved with `Result.save`, with its Plan and run data.

    The loaded Result has the same fields as the saved one, and
    `Result.analyze` can recompute it from the saved data with other
    [settings](../saved_evidence.md#settings-that-analyze-accepts)
    without new measurements. To change only a tolerance, use
    `result.assess(...)`. To continue pending jobs, open the Run folder
    with `load_run`. Loading a Result does no planning or execution and
    computes no reference.

    Loading checks the saved records, the content hash of the Plan and the
    header of every saved array. It reads the array values only when they
    are used, as read-only memory maps. Keep the folder available while
    using the Result. The [Save, load and reanalyze
    results](../saved_evidence.md) guide describes the saved folder.

    Args:
        path (str | os.PathLike): Folder written by `Result.save`.
        method (type | Method | None): The Method class, or an instance of
            it, for a Method that is not built into NWQLib. Built-in Methods
            are found from the saved record.

    Returns:
        result (Result): The saved Result, of the Method's own Result type,
            with its Plan and run data attached.

    Raises:
        ValueError: If the saved records fail their checks, or a Method
            outside NWQLib is saved and `method` is not given or differs
            from it.

    Examples:
        >>> import os, tempfile
        >>> from nwqlib import Expectation, load_result, solve
        >>> from nwqlib.algorithms import ExpectationMethod
        >>> problem = Expectation(state=[1.0, 0.0],
        ...                       observable=[[1.0, 0.0], [0.0, -1.0]])
        >>> result = solve(problem, method=ExpectationMethod(), seed=7)
        >>> path = result.save(os.path.join(tempfile.mkdtemp(), "result"))
        >>> print(load_result(path).value)
        1.0
    """
    from nwqlib.saved_evidence import load_result as load

    return load(path, method=method)


def load_run(path, *, backend=None, method=None, progress=None):
    """Reopen a saved Run to inspect it or continue it.

    `load_run` opens the folder of a Run, either the `directory` given to
    `prepare` or a copy written by `Run.save`. It returns the open Run with
    its Plan, limits, counted work, random state and the job locators of its
    pending jobs. Loading plans nothing, contacts no backend and runs
    nothing.

    To retrieve existing jobs without advancing the Method, use
    `refresh_submissions(run=run)` from `nwqlib.execution`. To continue
    the Method, use `run.resume()` or `run.wait()`. Both can submit the
    remaining settings. For a completed Run, `run.wait()` returns the
    original Result. The Run holds an exclusive lock until you close it. The [Continue an interrupted
    run](../run_archives.md) guide describes saving and reopening.

    Args:
        path (str | os.PathLike): A Run folder. A folder written by
            `Result.save` is not a Run folder. Keep it available and writable
            while the Run is open, because the Run records its progress
            there.
        backend (object | None): Backend with the configuration that the Run
            was saved with. When it is omitted or `None`, a classical Run
            reopens without a backend, and a quantum Run reopens on the
            default `AerBackend()`, as in
            [`prepare`][nwqlib.scientist.prepare]. A Run saved with any other
            backend needs that backend. Reopening never submits a replacement
            for an attempt whose outcome is unknown.
        method (type | Method | None): The Method class, or an instance of
            it, for a Method that is not built into NWQLib. Built-in Methods
            are found from the saved record.
        progress (object | None): Progress callback of the reopened Run,
            `False` to disable it, or `None` for the notebook display, as for
            [`prepare`][nwqlib.scientist.prepare].

    Returns:
        run (Run): The open Run. Close it when done, for example with
            `with load_run(path) as run:`.

    Raises:
        ValueError: If the saved records fail their checks, if `backend`
            differs from the saved configuration (the message names the saved
            configuration), or if a Method outside NWQLib is saved and
            `method` is not given or differs from it.
        BlockingIOError: If another open Run holds the folder. Close that
            Run, for example `prepared.run`, first.

    Examples:
        >>> import os, tempfile
        >>> from nwqlib import Expectation, load_run, plan, prepare, submit
        >>> from nwqlib.algorithms import ExpectationMethod
        >>> problem = Expectation(state=[1.0, 0.0],
        ...                       observable=[[1.0, 0.0], [0.0, -1.0]])
        >>> selected = plan(problem, method=ExpectationMethod(), shots=64,
        ...                 seed=7)
        >>> folder = os.path.join(tempfile.mkdtemp(), "run")
        >>> prepared = prepare(selected, directory=folder)
        >>> with prepared.run:
        ...     result = submit(prepared).wait()
        >>> with load_run(folder) as run:
        ...     print(run.wait().value)
        1.0
    """
    from nwqlib._run_archive import load

    return load(path, backend=backend, method=method, progress=progress)


def methods(problem=None):
    """List the built-in Methods, or those that declare a Problem's type.

    Each entry is a registration record. Its `source.name` and
    `source.version` name the Method, and its `factory` ends with the Method's
    class name. A registration declares what the Method is for. It does not
    establish that the Method or a backend has been validated for a problem.
    Nothing is run, and no Method is constructed. The command-line
    `algorithms`, `card` and `options` commands print the same information and
    each Method's settings ([Use the command line](../cli.md)).

    Args:
        problem (ProblemRecord | None): A Problem such as `LinearSystem(...)`.
            When it is given, only the Methods whose
            `descriptor.problem_families` lists the Problem's `kind` are
            returned, which can be none. No Method
            declares `ConstrainedOptimization`, so it gives none, and
            `nwqlib.algorithms.qhd.solve_augmented_lagrangian` solves it.
            Default `None` lists every built-in Method.

    Returns:
        registrations (tuple[Registration, ...]): One record per listed
            built-in Method, in name and version order.

    Examples:
        >>> from nwqlib import LinearSystem, methods
        >>> print([entry.source.name for entry in methods()])
        ['adapt_gcim', 'chebyshev_lanczos', 'finite_pauli_expectation', 'fixed_gcim', 'lchs', 'qcels', 'qfd', 'qhd', 'qls', 'qsci', 'rfe', 'rwpe', 'spe']
        >>> problem = LinearSystem(A=[[2.0, 1.0], [1.0, 3.0]], b=[1.0, 0.0])
        >>> print([entry.factory for entry in methods(problem)])
        ['nwqlib.algorithms.qls.method:QLS']
    """
    from nwqlib.algorithms.registry import builtin_registrations

    registrations = builtin_registrations()
    if problem is None:
        return registrations
    # A Problem type that a Method author defines need not have a kind; no
    # built-in Method declares it.
    kind = getattr(problem, "kind", None)
    return tuple(entry for entry in registrations if kind in entry.descriptor.problem_families)
