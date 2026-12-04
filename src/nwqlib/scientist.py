"""The user workflow: plan, estimate, compare, prepare, submit, solve and reopen saved Runs and Results."""

from dataclasses import dataclass

from nwqlib._limits import ResourceLimitError
from nwqlib.algorithms.protocol import ApplicabilityError, Method
from nwqlib.core.planning import Plan, RandomStreams, planning_call


@dataclass(frozen=True)
class ComparisonRow:
    """One Method of a comparison, with its Plan and resource estimate.

    [`compare`][nwqlib.scientist.compare] and [`scan`][nwqlib.search.scan]
    build the rows, and `Comparison.select(index)` returns one. Pass a row to
    [`solve`][nwqlib.scientist.solve] or [`prepare`][nwqlib.scientist.prepare]
    to run its Plan, together with its device forecast and Allocation when it
    has them.

    A row has no Plan in two cases:

    - A Method that cannot handle the Problem gives a row with a `reason`
      and no Plan. Running that row raises `ApplicabilityError`.
    - A Method whose planning needs more memory or work than a limit allows
      gives a row with a `reason`, no Plan and `resource_limited=True`.
      Running that row raises `ResourceLimitError`, a `ValueError`.

    Reading a row evaluates no model and builds no circuit. The fields below
    are read-only.

    Attributes:
        method: The configured Method. The row's Plan was made by this Method.
        plan: The Method's Plan, or `None` when the Method cannot handle the
            Problem or its planning exceeded a limit.
        reason: Why the row has no Plan, or `None` for a row with a Plan. For
            a limit, it states what the planning step needs.
        estimate: The resource estimate of this Plan, or `None` for a row
            without a Plan. Its type depends on the device arguments given:

            - a `WorkloadEstimate` when neither a device profile nor an
              Allocation was given
            - a `PlanEstimate` when a device profile or Allocation was given,
              with device predictions when a profile was given
        allocation: The Allocation given to `compare` or `scan`, kept with
            the forecast, or `None`.
        facts: Error evidence (`FramedFact` records) supplied for this row.
            Each keeps the quantity, unit and scope it was stated for and its
            parameter values, and is not applied to another row.
        reference: The supplied target reference (`TargetReference`), or
            `None`. No reference value is computed.
        prior_work: Records (`Fact`) of work done earlier, as supplied in
            `Candidate.prior_work` to `scan`, or `()` for a row from
            `compare`. They are kept apart from the work of a later run.
        resource_limited: `True` when planning stopped at a memory or work
            limit, so this Method may plan the Problem under a higher limit.
            It is `False`, the default, for a row with a Plan and for a Method
            that cannot handle the Problem.
    """

    method: Method
    plan: Plan | None
    reason: str | None = None
    estimate: object = None
    allocation: object = None
    facts: tuple = ()
    reference: object = None
    prior_work: tuple = ()
    resource_limited: bool = False

    def __post_init__(self):
        """Check that the row holds its Method's own Plan, estimate, Allocation and
        evidence, or the reason why it has no Plan.
        """
        from nwqlib.backends.assessment import PlanEstimate
        from nwqlib.backends.profiles import Allocation
        from nwqlib.evidence import Fact
        from nwqlib.evidence.error_model import FramedFact, TargetReference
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
        if self.allocation is not None and not isinstance(self.allocation, Allocation):
            raise TypeError("comparison row requires a supplied Allocation")
        if isinstance(self.estimate, PlanEstimate):
            if (
                self.estimate.plan_id != self.plan.content_id
                or self.estimate.allocation != self.allocation
                or self.estimate.resources.construction_id != self.plan._construction_id
            ):
                raise ValueError("comparison forecast differs from its Plan or Allocation")
        elif isinstance(self.estimate, WorkloadEstimate):
            if self.estimate.construction_id != self.plan._construction_id:
                raise ValueError("comparison resources differ from the selected construction")
        elif self.estimate is not None:
            raise TypeError("comparison estimate requires actual selected resource evidence")
        if type(self.facts) is not tuple or any(not isinstance(f, FramedFact) for f in self.facts):
            raise TypeError("comparison facts must be immutable framed evidence")
        if self.reference is not None and not isinstance(self.reference, TargetReference):
            raise TypeError("comparison reference must be a framed TargetReference")
        if type(self.prior_work) is not tuple or any(
            not isinstance(f, Fact) for f in self.prior_work
        ):
            raise TypeError("comparison prior work must preserve immutable supplied occurrences")

    def __str__(self):
        """Summarize the row in one line: the Method type, then `planned`, or why it has no Plan.

        A row whose planning stopped at a memory or work limit says
        `resource limited` before its reason. The fields hold the Plan,
        estimate and evidence in full.
        """
        name = type(self.method).__name__
        if self.plan is not None:
            return f"{name}: planned"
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
    [`prepare`][nwqlib.scientist.prepare]. A Comparison ranks nothing and
    names no best Method. [`scan`][nwqlib.search.scan] ranks rows by stated
    objectives. The fields below are read-only.

    Attributes:
        problem: The Problem shared by every row.
        rows: The [`ComparisonRow`][nwqlib.scientist.ComparisonRow] records,
            in the order the Methods were given. Selecting a row returns it
            unchanged, with its Plan, estimate and evidence, and does not
            rank, plan or run anything.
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
        lines.extend(f"  [{index}] {row}" for index, row in enumerate(self.rows))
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
    """Require a positive count for a sampled readout."""
    if shots is not None and shots < 1:
        raise ValueError(f"shots must be a positive int or None for exact readout, got {shots!r}")


def plan(
    problem, *, method, output=None, accuracy=None, execution="quantum", shots=None, seed=None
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
        shots (int | None): Positive number of shots for sampled readout, or
            `None` (the default) for exact readout, that is, without shot
            sampling, subject to numerical rounding. Automatic QSCI requires
            at least four shots in total across its guided circuits.
            `QSCI.from_preparations` requires a positive count per supplied preparation.
        seed (int | None): Nonnegative seed of the random streams. When it is
            omitted, NumPy draws fresh entropy, and the Plan records that
            entropy in `randomness`.

    Returns:
        plan (Plan): The Plan. Its `content_id` identifies it, and every
            Result computed from it names it in `plan_id`.

    Raises:
        TypeError: If `method` is not a Method.
        ValueError: If `execution` is neither `"quantum"` nor `"classical"`,
            if a supplied `shots` count is below 1, if `seed` is
            negative or not an integer, or if `output` has a unit whose
            symbol differs from the one the Problem or the output kind
            defines.
        ApplicabilityError: If the Method cannot compute this output of this
            Problem, or if `accuracy` is given to a Method without
            `sampling_shots`.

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
    if not isinstance(method, Method):
        raise TypeError("method must be an immutable configured Method")
    if execution not in {"quantum", "classical"}:
        raise ValueError("execution must be 'quantum' or 'classical'")
    _check_shots(shots)
    if output is None:
        output = problem.default_output()
    return _plan_with_streams(
        problem, method, output, execution, shots, RandomStreams(seed), accuracy=accuracy
    )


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
            shots = connector(
                problem, output=output, accuracy=accuracy, execution=execution, shots=shots
            )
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

    A Method whose later settings depend on earlier outcomes (RWPE, Lanczos
    with `SensitivitySampling`, ADAPT) rejects `settings="all"` with a
    `ValueError` before a Run exists, and its message says what it can
    prepare instead.

    Args:
        plan (Plan | ComparisonRow): A Plan, or a row from `compare` or
            `scan`. A row's device forecast and Allocation stay with the Run
            and its Result.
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
    from nwqlib.backends.assessment import PlanEstimate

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
    forecast = allocation = None
    if isinstance(plan, ComparisonRow):
        # ComparisonRow construction already bound its Method, Plan and estimate.
        row = plan
        if row.plan is None:
            raise (ResourceLimitError if row.resource_limited else ApplicabilityError)(row.reason)
        plan, allocation = row.plan, row.allocation
        forecast = row.estimate if isinstance(row.estimate, PlanEstimate) else None
    return _prepare_plan(
        plan,
        backend=backend,
        limits=limits,
        progress=progress,
        directory=directory,
        forecast=forecast,
        allocation=allocation,
        settings=settings,
    )


def _prepare_plan(
    plan, *, backend, limits, progress, directory=None, forecast=None, allocation=None,
    settings="first",
):
    """Create a Run for ``plan``, let its Method prepare the requested settings, and return ``Prepared``.

    ``prepare`` and a repeated ``submit`` both use it.

    A repeated ``submit`` prepares the first setting of its new Run, and
    ``execute`` prepares the rest as it reaches them.
    """
    from nwqlib._prepared_execution import Prepared, Run

    if not isinstance(plan, Plan):
        raise TypeError("prepare requires an already selected Plan")
    if plan.requirements:
        raise ApplicabilityError("; ".join(plan.requirements))
    # A refusal of "all" comes before the Run, so it leaves no Run folder.
    refusal = plan.method.prepare_all_refusal() if settings == "all" else None
    if refusal is not None:
        raise ValueError(refusal)
    run = Run(
        plan,
        backend=backend,
        limits=limits,
        progress=progress,
        directory=directory,
        forecast=forecast,
        allocation=allocation,
    )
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

    The first call starts the Run of `prepared` and returns it when the run
    is complete or the Method has to wait for results from the backend.
    `run.result` holds the Result once the run is complete, and
    [`Run.wait`][nwqlib._prepared_execution.Run.wait] waits for it.

    Enter `with prepared.run as run:` before submitting, so that the Run is
    closed. The caller keeps the Run through `prepared.run`, also when
    `submit` raises.

    A second call on the same `prepared` starts a new Run with the same
    backend, the current limits and the Plan's original random state,
    because the work counted against a started Run cannot be reset. The new
    Run draws the same seeds, so its new `run_id` does not establish that
    its samples are independent of the first Run's.

    Args:
        prepared (Prepared): The return value of
            [`prepare`][nwqlib.scientist.prepare].

    Returns:
        run (Run): The started Run.

    Raises:
        TypeError: If `prepared` is not the return value of `prepare`.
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
    internal_owner = run._state["started"]
    if internal_owner:
        prepared = _prepare_plan(
            run.plan,
            backend=run.backend,
            limits=run.limits,
            progress=run._state["progress"],
            forecast=run.forecast,
            allocation=run.allocation,
        )
        run = prepared.run
    run._state["started"] = True
    try:
        return run.resume()
    except BaseException as error:
        # A repeated submit created a new owner that the caller never received.
        # The original Prepared.run remains the caller's. Do not close or cancel it.
        if internal_owner:
            if run.directory is not None:
                error.add_note(f"Original execution data is saved at {run.directory}")
            run.close()
        raise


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

    `solve` plans the computation (when given a Problem), prepares and runs
    the circuits or the classical model, waits for completion and returns
    the Method's Result. It does not run a reference check of the answer.
    Use `plan`, `prepare` and `submit` to control each step, or to save a
    run and continue it after an interruption.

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
        shots (int | None): Positive number of shots for sampled readout, or
            `None` for exact readout, in which a simulator computes
            probabilities, Pauli expectation values or amplitudes without
            shot sampling. Numerical rounding remains. A Method setting can
            choose the measurement instead, for example
            `Lanczos(sampling=...)`. Automatic QSCI requires at least four
            shots in total across its guided circuits. `QSCI.from_preparations`
            requires a positive count per supplied preparation.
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
            from nwqlib.problems.records import _CONSTRAINED_ENTRY, ConstrainedOptimization

            name = type(problem_or_plan).__name__
            names = [entry.factory.partition(":")[2] for entry in methods(problem_or_plan)]
            if names:
                candidates = f"built-in Methods that declare {name}: {', '.join(names)}"
            else:
                candidates = f"no built-in Method declares {name}"
                if isinstance(problem_or_plan, ConstrainedOptimization):
                    candidates += "; " + _CONSTRAINED_ENTRY
            raise TypeError("solve requires method= when given a raw Problem; " + candidates)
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


def estimate(plan, *, context=None, profile=None, allocation=None, assessed_at=None,
             facts=(), reference=None):
    """Estimate the resources of a Plan, and optionally its run time on a device, without running it.

    What `estimate` computes depends on the device arguments:

    - Without a device profile or Allocation, `estimate` adds up the
      counting formulas of the Plan's construction (qubits, operations,
      shots and the other metrics) and returns a `WorkloadEstimate`. A
      metric without a formula is reported as unavailable, never as zero.
    - With a profile, it also evaluates the profile's device models at each
      planned execution whose parameters are already fixed, and returns a
      `PlanEstimate`.
    - With an Allocation and no profile, the `PlanEstimate` keeps the
      Allocation and makes no device prediction.

    Nothing is executed or compiled. The [Estimate resources](../resources.md)
    and [Check device fit and run time](../profiles.md) guides explain how to
    read both.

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
        profile (DeviceProfile | None): Device models to evaluate. It needs
            an `allocation`.
        allocation (Allocation | None): The devices granted to the run. When
            it is given without a profile, it is kept with the estimate, and
            no device prediction is made.
        assessed_at (datetime | None): Time-zone-aware time at which the
            device models are evaluated. When it is omitted, the current time
            is used. It needs a profile or Allocation.
        facts (tuple[FramedFact, ...]): Error evidence to assess with the
            forecast. It needs a profile, an error model in the Plan and an
            accuracy request in the Plan (`plan(..., accuracy=...)`).
        reference (TargetReference | None): Target reference to assess with
            the forecast, with the same requirements as `facts`.

    Returns:
        estimate (WorkloadEstimate | PlanEstimate): `WorkloadEstimate`
            without a profile or Allocation, `PlanEstimate` with one. Read a
            count of a `WorkloadEstimate` with `estimate.quantity(metric)`.

    Raises:
        TypeError: If `plan` is not a Plan or `facts` is not a tuple.
        ValueError: If `assessed_at`, `facts` or `reference` is given without
            a profile or Allocation, if `facts` or `reference` is given
            without the profile, error model and accuracy request it needs,
            if a profile is given without an Allocation, or if `assessed_at`
            has no time zone.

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
    if type(facts) is not tuple:
        raise TypeError("forecast facts must be an immutable tuple")
    if profile is None and allocation is None:
        if facts or reference is not None or assessed_at is not None:
            raise ValueError("assessment time/evidence require a profile or allocation; logical folding has no assessment")
        from nwqlib.resources import estimate as fold

        return fold(plan.construction, context=context, catalog=plan.method.query_catalog_reason())
    from nwqlib.backends.assessment import estimate_plan

    return estimate_plan(plan, context=context, profile=profile, allocation=allocation,
                         assessed_at=assessed_at, facts=facts, reference=reference)


def compare(
    problem,
    *,
    methods,
    output=None,
    accuracy=None,
    execution="quantum",
    shots=None,
    seed=None,
    profile=None,
    allocation=None,
    context=None,
    assessed_at=None,
    facts=(),
    reference=None,
):
    """Plan one Problem with several Methods and estimate the resources of each Plan.

    `compare` returns a [`Comparison`][nwqlib.scientist.Comparison] with one
    row per Method, in the order given. Each row holds the Method's Plan and
    its resource estimate, as [`estimate`][nwqlib.scientist.estimate] gives
    it. Nothing is measured, no reference value is computed and the rows are
    not ranked. Pass a row to [`solve`][nwqlib.scientist.solve] or
    [`prepare`][nwqlib.scientist.prepare] to run it, or rank the rows with
    [`scan`][nwqlib.search.scan].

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
        shots (int | None): Positive number of shots for sampled readout, or
            `None` (the default) for exact readout, that is, without shot
            sampling, subject to numerical rounding.
        seed (int | None): Nonnegative seed shared by the rows, as described
            above. When it is omitted, NumPy draws fresh entropy.
        profile (DeviceProfile | None): Device models to evaluate for every
            row, as for `estimate`. It needs an `allocation`.
        allocation (Allocation | None): The devices granted to a run, kept
            with every row.
        context (ResourceContext | None): Counting options for the resource
            estimates. When it is omitted, `ResourceContext()` applies.
        assessed_at (datetime | None): Time-zone-aware time of the device
            forecasts. When it is omitted, the current time is read once and
            used for every row. It needs a profile or Allocation.
        facts (tuple[FramedFact, ...]): Error evidence assessed with the
            forecast of every row and kept with it. It needs a profile and
            `accuracy`, and each Plan needs an error model.
        reference (TargetReference | None): Target reference, with the same
            use and requirements as `facts`.

    Returns:
        comparison (Comparison): One row per Method, in the order given.

    Raises:
        TypeError: If `methods` is not a nonempty list or tuple, or `facts`
            is not a tuple.
        ValueError: If `facts`, `reference` or `assessed_at` is given without
            what it needs, if a profile is given without an Allocation, or if
            `shots` or `seed` is invalid.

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
    if type(facts) is not tuple:
        raise TypeError("forecast facts must be an immutable tuple")
    if profile is None and (facts or reference is not None):
        raise ValueError("supplied accuracy evidence requires a profile assessment")
    if profile is None and allocation is None and assessed_at is not None:
        raise ValueError("assessment time requires a profile or allocation")
    if profile is not None or allocation is not None:
        from nwqlib.backends.profiles import Allocation, DeviceProfile

        if profile is not None and (
            not isinstance(profile, DeviceProfile) or not isinstance(allocation, Allocation)
        ):
            raise ValueError(
                "device predictions require a supplied DeviceProfile and explicit Allocation"
            )
        if allocation is not None and not isinstance(allocation, Allocation):
            raise TypeError("allocation must be a supplied Allocation")
        from nwqlib.backends.assessment import _assessment_time

        at = _assessment_time(assessed_at)
    import numpy as np

    _check_shots(shots)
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
            rows.append(ComparisonRow(method, None, str(error), allocation=allocation))
        except ResourceLimitError as error:
            rows.append(ComparisonRow(method, None, str(error), allocation=allocation, resource_limited=True))
        else:
            rows.append(ComparisonRow(method, selected, allocation=allocation,
                                      facts=facts, reference=reference))
    if profile is not None or allocation is not None:
        from dataclasses import replace
        from nwqlib.backends.assessment import _profile_points, estimate_plan

        # Each row's points are enumerated once and passed to estimate_plan.
        evaluated = [None if profile is None or row.plan is None
                     else _profile_points(row.plan) for row in rows]
        rows = [
            row
            if row.plan is None
            else replace(
                row,
                estimate=estimate_plan(
                    row.plan,
                    context=context,
                    profile=profile,
                    allocation=allocation,
                    assessed_at=at,
                    accuracy=accuracy,
                    facts=row.facts,
                    reference=row.reference,
                    profile_points=pair,
                ),
            )
            for row, pair in zip(rows, evaluated, strict=True)
        ]
    else:
        from dataclasses import replace

        rows = [
            row if row.plan is None else replace(row, estimate=estimate(row.plan, context=context))
            for row in rows
        ]
    return Comparison(problem, tuple(rows))


def load_result(path, *, method=None):
    """Reopen a Result saved with `Result.save`, with its Plan and run data.

    The loaded Result has the same fields as the saved one, and
    `Result.analyze` can recompute it from the saved data with other
    settings, without new measurements. Loading plans nothing, runs nothing
    and computes no reference.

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

    `run.resume()` or `run.wait()` then continues the same work, and a
    completed Run returns its saved Result. The Run takes an exclusive lock
    on the folder until it is closed. The [Continue an interrupted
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
        ['adapt_gcim', 'chebyshev_lanczos', 'finite_pauli_expectation', 'fixed_gcim', 'lchs', 'qcels', 'qfd', 'qhd', 'qls', 'rfe', 'rwpe', 'spe']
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
