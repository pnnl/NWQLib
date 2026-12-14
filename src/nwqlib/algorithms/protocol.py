"""The Method base class and its descriptor."""

from dataclasses import dataclass
from typing import ClassVar

from nwqlib._limits import ResourceLimitError  # noqa: F401 - public as nwqlib.algorithms.ResourceLimitError
from nwqlib.core.records import Record, Source, Text, _ConstructorDisplay


@dataclass(frozen=True)
class RowTemplate:
    """Points of a static Plan whose circuits differ only in rotation angles (`Method.row_templates`).

    A static [Plan](../glossary.md#plan) is one whose settings are all fixed
    before running. A point is an experiment, or one point of the range axes
    ([`RangeAxis`][nwqlib.ir.records.RangeAxis]) of an experiment with axes
    (`nwqlib.core.planning.StaticPoint`).

    The points of one template must also share one readout, their
    `ObservationSpec` with its shots included, because they run circuits
    compiled with the readout of the template's first prepared point.

    Attributes:
        key: Identifier of the shared gate sequence and readout, equal for
            the same sequence and readout each time the Method is asked about
            the same Plan. Points with different readouts need different
            keys.
        block_id: Content hash of the block, chosen at planning, whose gate
            the template replaces in each point's circuit.
        circuit: That block's circuit with one Qiskit parameter per
            continuous angle, on the block's ports in signature order.
        parameters: The circuit's parameters, in the order of each row's
            values.
        rows: ``(point key, values)`` per point, with the `StaticPoint.key`
            the Method received. Binding the values to `parameters` gives the
            point's own block circuit.
    """

    key: str
    block_id: str
    circuit: object
    parameters: tuple
    rows: tuple

    # A class attribute, not a field: an ordinary template has no stated size.
    _retained_bytes = None


class _DeferredRowTemplate(RowTemplate):
    """A `RowTemplate` that builds its circuit when ``circuit`` is read, and states the size to compare first.

    `Method.row_templates` receives no Run and returns before the Run can compare
    anything, so a Method that built every template there would allocate them all
    before any comparison with what the Run holds. A deferred template carries
    ``retained_bytes`` instead, a declared allowance for one built template, not a
    measurement. ``prepare_template_rows`` compares it, reads ``circuit`` once for
    each new template and releases the result after compiling. The ``circuit``
    property does not cache, so that a template no longer in use keeps no circuit,
    and each read builds again.

    ``dataclasses.replace(template, circuit=...)`` gives an ordinary template with
    that circuit, because a circuit given to the constructor is used as it is and
    the stated size belongs only to a build. Replacing any other field reads
    ``circuit``, so it builds. ``repr``, equality and hashing build nothing.
    """

    def __init__(self, *, key, block_id, parameters, rows, circuit=None, build=None, retained_bytes=None):
        for name, value in (("key", key), ("block_id", block_id), ("parameters", parameters), ("rows", rows),
                            ("_given", circuit), ("_build", build), ("_retained_bytes", retained_bytes)):
            object.__setattr__(self, name, value)

    @property
    def circuit(self):
        return self._build() if self._given is None else self._given

    def __repr__(self):
        return f"_DeferredRowTemplate(key={self.key!r}, rows={len(self.rows)}, retained_bytes={self._retained_bytes})"

    def __eq__(self, other):
        return self is other

    __hash__ = object.__hash__


class AlgorithmDescriptor(Record):
    """What a Method declares about itself: name, version, the problems and outputs it handles, its coverage, limitations and references.

    Build it with keyword arguments, for example
    `AlgorithmDescriptor(method="hadamard_expectation", version="1", problem_families=("expectation",))`,
    and set it as the class attribute `descriptor` of a
    [`Method`][nwqlib.algorithms.protocol.Method] subclass. `method` and `version`
    are required.

    The descriptor states scope and references. The Method's `plan` decides
    whether the Method applies to a given problem. A descriptor neither proves
    that the Method applies nor establishes that a backend supports the
    Method.

    Attributes:
        method: Required. Registered method name, such as `"lchs"`.
        version: Required. Method version. The pair (`method`, `version`)
            identifies the implementation.
        problem_families: Default `()`. Problem kinds the Method declares, such as
            `"linear_dynamics"`.
        output_families: Default `()`. Output kinds it declares, such as
            `"solution"`.
        access_families: Default `()`. Input representations it declares, such as
            `"dense"`.
        resource_coverage: Default `()`. What its resource estimates cover.
        evidence_coverage: Default `()`. What its error evidence covers.
        limitations: Default `()`. Known limitations stated to users.
        references: Default `()`. Sources of the implemented method, such as its
            paper.
        maintenance: Default `"experimental research method"`. Maintainer or
            status label.
    """

    method: Text
    version: Text
    problem_families: tuple[Text, ...] = ()
    output_families: tuple[Text, ...] = ()
    access_families: tuple[Text, ...] = ()
    resource_coverage: tuple[Text, ...] = ()
    evidence_coverage: tuple[Text, ...] = ()
    limitations: tuple[Text, ...] = ()
    references: tuple[Source, ...] = ()
    maintenance: Text = "experimental research method"

    @property
    def source(self):
        """The Source that names this method and version.

        Registrations and saved results use this
        [Source](../glossary.md#source) to identify the implementation.
        """
        return Source(name=self.method, version=self.version,
                      domain="selected scientific method", reference=self.method)


class Method(_ConstructorDisplay, Record):
    """Base class of every method: an immutable configuration that plans, runs and analyzes one kind of problem.

    Subclass it to add a method. Declare the class attribute
    `descriptor: ClassVar[AlgorithmDescriptor]` and the method's configuration
    fields, and implement `plan` and `analyze`. Users pass an instance as
    `method=` to `solve`, `plan` or `compare`.
    [Add a Method](../algorithm_protocol.md) states every requirement,
    including the protected hooks of Plan and Result, and
    [Run your own circuit](../own_circuit.md) shows the smallest Method.

    A Method is kept separate from the [Problem](../glossary.md#problem) it
    solves, so one problem can be approached with different initial states,
    trial spaces, degrees or estimators and compared on equal terms. A Method
    is an immutable Record, so its content hash enters every
    [Plan](../glossary.md#plan) it makes, and changing a field gives a
    different Plan.

    Running, preparation, submission, saving and reports call the hooks below
    and never branch on the method's family, so a new Method needs no change
    elsewhere in NWQLib.

    A Method and its option records print in constructor syntax, with the
    options that differ from their defaults, such as
    `LCHS(ham_evo=Trotter(steps=4))`. An input such as an initial state
    appears as a summary in angle brackets, which must be replaced with the
    actual input before using the display as a constructor call. The display
    leaves out revision ancestry, so copying its configuration need not
    preserve the record's content id. `model_dump()` returns every field in
    full.

    Hooks a Method implements or may override:

    - `plan`: choose and bind the Plan. Required.
    - `analyze`: turn existing run data into the [Result](../glossary.md#result).
      Required.
    - `prepare` and `execute`: defaults for a fixed set of circuits. A Method
      that chooses later circuits from earlier results overrides them.
    - `prepare_all_refusal`: why `settings="all"` cannot be served, asked before
      a [Run](../glossary.md#run) exists.
    - `has_row_templates` and `row_templates`: groups of points of a static
      Plan whose circuits differ only in rotation angles, built once per
      group. A static Plan is one whose settings are all fixed before
      running.
    - `query_catalog_reason`: why the Plan's experiments are templates of
      queries whose parameter values the iteration chooses. The resource
      estimate of a whole Plan asks for it.
    - `measurements`: the shots and measurement visits of one complete run
      of a Plan, read by `Plan.measurements`.
    - `error_model`: the known and unavailable error sources of a Plan.
    - `verify` and `recover_analysis`: explicit extra operations, unavailable by
      default.
    - `reduction_allowance(self, plan, point, *, observation, width, run) -> int | None`,
      optional, for a Method whose reductions of data while it is collected
      count against an explicit work limit of its own. See
      `reduction_allowance` below.
    - `before_submit`: check data collection before its submission is recorded.
    - `validate_point`, `specialize_experiment` and `selected_kernels`: check and
      derive one resolved point without planning again.

    `reduction_allowance`. It receives the Plan, the point's `Realization`,
    its resolved trajectory `ObservationSpec`, the Program's logical width
    and the Run. It may check the reduction's workspace, raising `ValueError`
    if the point exceeds the limit. It returns the remaining nonnegative work
    allowance in the registered reducers'
    [work units](../glossary.md#work-units), or None when the Method
    sets no work limit. It reads the work already used without changing it.
    The base Method supplies no implementation, and without it the
    reductions have no work limit.

    Attributes:
        descriptor: Class attribute that every subclass sets: the
            [`AlgorithmDescriptor`][nwqlib.algorithms.protocol.AlgorithmDescriptor].
    """

    descriptor: ClassVar[AlgorithmDescriptor]
    # Internal: True when `analyze` can combine a further counts table of a
    # measured point with that point's own table, weighting each by the shots
    # it returned. In a Plan with pilot and main stages this holds for a
    # main-stage point only. Only such a Method accepts an additional
    # measurement for an explicit analysis beside its original Result.
    _additional_counts: ClassVar[bool] = False
    # Internal: True when the points of a static Plan are independent
    # measurements whose shots may share an IBM job in any grouping. Under a
    # with_batching limit, equal-shot counts of one window then form one job
    # (`_submit_window`). Otherwise only rows of one template share a job.
    _independent_points: ClassVar[bool] = False

    @classmethod
    def options(cls, name=None):
        """Print the constructor options, required inputs and defaults for this Method.

        Use `ADAPT.options()` to see the top-level arguments before constructing
        an ADAPT instance. Use `ADAPT.options("sampling")` to see the arguments
        of `PencilSampling` as well.

        Args:
            name (str | None): One constructor argument to expand, or `None`
                for the overview.

        Raises:
            ValueError: If the named argument does not exist.
        """
        from nwqlib.cli import _options_table

        print(_options_table(cls, option=name, expand=name is not None))

    def plan(self, problem, *, output, execution, shots, rng, accuracy=None):
        """Choose the circuits and readout for a problem and return the bound Plan.

        `nwqlib.plan` calls it. The [Plan](../glossary.md#plan) must keep the
        original problem, this Method, the output, the execution mode, the
        requested accuracy and the state of each named random stream after the
        planning draws. `nwqlib.plan` rejects a Plan that replaced the problem,
        Method or output object, or whose random state or accuracy differs.

        Raise
        [`ApplicabilityError`][nwqlib.algorithms.protocol.ApplicabilityError] when this
        Method cannot solve the problem or output. `accuracy` is a requested
        criterion, and the Plan must not record it as an achieved error bound.

        Args:
            problem (Record): The problem.
            output (Record): The requested output.
            execution (str): The requested execution, such as `"quantum"` or
                `"classical"`.
            shots (int | None): Requested shots. `None` selects exact readout
                or the Method's default. Exact readout provides probabilities,
                Pauli expectation values, amplitudes or classically computed
                scalars without shot sampling. Numerical errors can remain.
            rng (RandomStreams): The Plan's named random streams. Draw from them, so
                that one seed reproduces the same choice.
            accuracy (Accuracy | None): Requested accuracy criterion. It is passed
                only when the caller gives one.

        Returns:
            plan (Plan): The bound Plan.
        """
        raise NotImplementedError("a Method must select its scientific experiment")

    def prepare(self, plan, *, run, settings="first"):
        """Prepare circuits of the Plan in the Run without submitting them.

        The default prepares the first setting, or every setting for
        `settings="all"`. A Method that chooses its next circuit from earlier results
        overrides it to prepare that circuit. NWQLib passes `settings` on every call,
        and passes `"all"` only after `prepare_all_refusal` returned `None`.

        Args:
            plan (Plan): The Plan.
            run (Run): The Run that holds the prepared circuits.
            settings (str): `"first"` or `"all"`.
        """
        from nwqlib._prepared_execution import prepare_static
        return prepare_static(plan, run=run, settings=settings)

    def prepare_all_refusal(self):
        """Return why `prepare(plan, settings="all")` cannot serve this Method, or None when it can.

        `nwqlib.prepare` asks before it creates a [Run](../glossary.md#run), so
        a refusal leaves no Run folder. A Method whose later settings depend on
        earlier outcomes overrides it to return its reason and what can be
        prepared instead. Otherwise the inherited preparation would prepare
        every [setting](../glossary.md#setting) of the Plan, including ones the
        Method never submits, and count them against the Run's limits. The
        default returns `None`.

        Returns:
            reason (str | None): The reason, or `None`.
        """
        return None

    def has_row_templates(self, plan):
        """Return whether `row_templates` can group points of `plan`.

        A [Run](../glossary.md#run) on a backend that binds parameterized
        circuits asks this before it collects the remaining points of a
        static [Plan](../glossary.md#plan), one whose settings are all fixed
        before running, for `row_templates`. When it returns False, the Run
        generates, prepares and runs the points one at a time, so a Plan with
        many points of its range axes starts without listing them all first.

        The default returns whether the Method's class overrides
        `row_templates`. A Method overrides this hook to return False for its
        Plans whose points are never grouped.

        Args:
            plan (Plan): The Plan.

        Returns:
            groups (bool): Whether `row_templates` can return groups for `plan`.
        """
        return type(self).row_templates is not Method.row_templates

    def row_templates(self, plan, points):
        """Group static points whose circuits differ only in rotation angles, or return None.

        A Method overrides it when its points share gates, and its groups
        must cover `points`, each by its key. Each group's circuit is
        compiled once, and each point keeps its own values,
        [preparation record](../glossary.md#preparation-record) and attempt,
        on which its shots are counted. The default returns None, and each
        point is prepared as its own bound circuit and run as its own
        attempt.

        A point is an experiment of the [Plan](../glossary.md#plan), or one
        point of the range axes of an experiment whose batch has axes. The
        [Run](../glossary.md#run) asks only on a backend that binds
        parameterized circuits (`supports_template_pubs`: IBM Runtime and
        Aer), when `has_row_templates` returns True, before it prepares the
        `points` of a static Plan, one whose settings are all fixed before
        running.

        The points of a group must share one readout (`ObservationSpec`,
        shots included), because they run circuits compiled with the readout
        of the group's first prepared point. Put points with different
        readouts in groups with different keys.

        Both backends group counts readouts only. On both backends a group
        without parameters is prepared point by point. The backends differ
        as follows:

        - IBM Runtime sends every grouped point that has not run yet in one
          Sampler job, which uses one shot count, so on IBM Runtime all
          groups of a Plan need the same shots. A job size from
          `IBMRuntimeBackend.with_batching`, or IBM's output-bit limit for
          one job, splits them into several jobs in their order. A Method whose points use
          different shot counts keeps the default on IBM Runtime.
        - Aer asks only about the points with counts readouts and runs each
          grouped point as its own attempt with its own seed, so the groups'
          shots can differ. Aer prepares a point with any other readout on
          its own. It also prepares on their own the points of a group whose
          parameterized operations are not all Qiskit standard gates, such as
          a `HamiltonianGate` whose time is a parameter, because translating
          such an operation can need its value.

        Preparation raises `ValueError`, before it prepares any point of
        the group, when a point's readout differs from the group's,
        including a group that an earlier preparation in the same Run
        compiled. When the groups of one IBM Runtime job have different
        shots, the Run raises `ValueError` after preparing their points and
        before sending the job.

        Args:
            plan (Plan): The Plan.
            points (tuple[StaticPoint, ...]): The points to prepare
                (`nwqlib.core.planning.StaticPoint`), each with its key, its
                Experiment and the bindings of its range axes.

        Returns:
            templates (tuple[RowTemplate, ...] | None): The groups, or `None`.
        """
        return None

    def query_catalog_reason(self):
        """Return why the experiments of this Method's Plans are templates of queries rather than the workload of a Run, or None.

        A Method overrides it when one experiment of its
        [Plan](../glossary.md#plan) can serve any number of queries whose
        parameter values its iteration chooses from earlier outcomes, so that
        the counts of the Plan's construction are not the totals of a
        [Run](../glossary.md#run). The reason says why and how to estimate one
        query. The default returns `None`, and the resource estimate of a Plan
        adds up its construction as the workload of a Run.

        By returning a reason, the Method asserts that every query it runs is
        a point of one experiment of the Plan, bound by `Plan.resolve`, and
        that the construction of that point keeps the experiment's
        measurement batch, observation kind and repetitions.

        The resource estimate of a whole Plan then passes the reason to
        [`nwqlib.resources.estimate`][nwqlib.resources.fold.estimate] as
        `catalog`. Both `nwqlib.estimate(plan)` and `compare` use this estimate, which

        - reports a count as zero only when no query can contribute to it
        - leaves the other counts unavailable with the reason, except
          `root_setting_declarations` and `root_repetitions`, the setting
          declarations and body repetitions of a `MeasurementBatch` at the
          root of the Program, which keep their values
        - labels each width and byte peak as a footprint of the templates

        The default `measurements` leaves the totals unavailable with
        the reason, so such a Method overrides `measurements` with the
        counts that its iteration fixes, such as a shot budget.

        Returns:
            reason (str | None): The reason, or `None`.
        """
        return None

    def measurements(self, plan):
        """Return the shots and measurement visits that one complete run of `plan` requests.

        [`Plan.measurements`][nwqlib.core.planning.Plan.measurements] calls it once per
        Plan and keeps the answer. Both `print(plan)` and `nwqlib.estimate(plan)`
        show these counts. The hook must read only the Plan and its
        records, and never plan, prepare, compile, run or draw random
        numbers.

        The default suits a Method whose every experiment point runs once,
        as the default `execute` runs them. Each point of each quantum
        experiment is one visit, and the requested shots add up the shots
        that the readout of each point fixes: the repetitions of a counts
        measurement batch, the shots of a direct counts readout and zero for
        exact readout. A count that the Plan does not fix is unavailable
        with the reason, as when `query_catalog_reason` returns one, when a
        provider-managed estimator chooses its shots, when a batch's shots
        depend on the point, or when the Method overrides
        `specialize_experiment` and the Plan has a direct experiment.

        A Method that chooses its measurements while it runs overrides it to
        state what is known, for example a budget that a pilot and a main
        stage always spend in full. Build the counts with
        `nwqlib.resources.records.measurement_count`, which labels a count
        exact, conditional with its premises, or unavailable with its
        reason, and names what it covers: the whole run, a stage
        (`stage=`) or each visit (`per_visit=True`). Return a
        [`PlanMeasurements`][nwqlib.resources.records.PlanMeasurements].

        Args:
            plan (Plan): The Plan.

        Returns:
            measurements (PlanMeasurements): The counts of one complete run.
        """
        from nwqlib.core.planning import _point_measurements

        return _point_measurements(plan)

    def execute(self, plan, *, run):
        """Advance the Run's work and return the Result when it is complete, or None while it is pending.

        The default runs the Plan's experiments in order, one attempt each, never
        submits an existing attempt again, and analyzes once every experiment has
        its data. A Method that chooses later circuits from earlier results
        overrides it.

        Args:
            plan (Plan): The Plan.
            run (Run): The Run.

        Returns:
            result (Result | None): The Result, or `None` while work is pending.
        """
        from nwqlib._prepared_execution import execute_static
        return execute_static(plan, run=run)

    def analyze(self, plan, data, *, settings):
        """Turn the collected data of a Plan into its Result, with explicit settings and without collecting new data.

        `Result.analyze` and the end of a Run call it. Return an instance of the
        Method's Result class computed from this Plan and the exact data used.
        The caller attaches it with `Result._attach`, which runs the supported
        Plan and data checks, including `validate_plan`, so `analyze` need not
        call `validate_plan` itself. A Result that `analyze` has already
        attached to the same Plan and data is accepted as well.

        Args:
            plan (Plan): The Plan.
            data (RunData): The collected data.
            settings (dict): Analysis settings.

        Returns:
            result (Result): The Result for `plan` and `data`, attached or not
                yet attached.
        """
        raise NotImplementedError("a Method must interpret its acquired observations")

    def recover_analysis(self, plan, *, run):
        """Finish an analysis that a saved Run interrupted, without submitting earlier work again.

        Only a Method that saves an interrupted analysis overrides it. The default
        raises.

        Args:
            plan (Plan): The Plan.
            run (Run): The reopened Run.

        Raises:
            ValueError: Always, in the default.
        """
        raise ValueError("this Method has no interrupted controller analysis to recover")

    def before_submit(self, plan, prepared, *, run):
        """Check the prepared circuits or classical routines of one submission before the Run records it, and raise to reject it.

        The Run calls it with the tuple of `PreparedHandle` objects that the
        submission sends, before it records the submission, so a rejected
        submission leaves no attempt behind. The default accepts every
        submission. A [classical routine](../glossary.md#host-kernel) is called
        a host kernel in the code.

        Args:
            plan (Plan): The Plan.
            prepared (tuple[PreparedHandle, ...]): The prepared work of the
                submission.
            run (Run): The Run that submits them.
        """

    def error_model(self, plan):
        """Return the known and unavailable error sources of a Plan, each with the quantity and unit it refers to.

        The default returns the error model recorded in the Plan (`plan.error_model`).

        Args:
            plan (Plan): The Plan.

        Returns:
            model (ErrorModel | None): The error model, or `None`.
        """
        return plan.error_model

    def validate_point(self, plan, experiment, values):
        """Check the parameter values of one experiment point against the Method's own rules, and raise to reject the point.

        It runs when `Plan.resolve` or a preparation resolves a point, after
        each value has passed the checks of its Program parameter and, in a
        measurement batch, of its range axis. The default accepts every
        point.

        Args:
            plan (Plan): The Plan.
            experiment (Experiment): The experiment of the point.
            values (Mapping[str, object]): Read-only mapping from each bound
                Program parameter name to its value.
        """

    def specialize_experiment(self, plan, experiment, values):
        """Return the experiment of one point with its readout fitted to the point's parameter values.

        It is called after `validate_point`, with the same values. A Method
        whose readout depends on those values, such as the labels a point
        measures, returns a revised `Experiment` with the same name, setting,
        batch and setting index. The default returns the experiment
        unchanged.

        Args:
            plan (Plan): The Plan.
            experiment (Experiment): The planned experiment of the point.
            values (Mapping[str, object]): Read-only mapping from each bound
                Program parameter name to its value.

        Returns:
            experiment (Experiment): The experiment to run at this point.
        """
        return experiment

    def selected_kernels(self, plan, experiment, program):
        """Return the declarations of the classical routines that one point runs on this computer.

        It is called when the construction of a point is built. A Method may
        revise a declaration of the Plan's `construction.kernels` for the
        point, for example its scalar labels and its work per invocation,
        but each returned declaration must be a revision of the Plan's
        declaration of the same name, with the same implementation, inputs
        and dependencies, so that a point cannot substitute another
        routine or another input. The default returns the Plan's
        declarations unchanged.

        Args:
            plan (Plan): The Plan.
            experiment (Experiment): The experiment of the point.
            program (Program): The point's Program, with every parameter
                bound.

        Returns:
            kernels (tuple[SelectedKernel, ...]): The declarations of the
                point.
        """
        return plan.construction.kernels

    def verify(self, plan, result, *, checks):
        """Run checks the caller selected explicitly on a Result, at their own cost.

        `Result.verify(checks=...)` calls it. Override it only for checks the Method
        supports. The default raises `ValueError`.

        Args:
            plan (Plan): The Plan.
            result (Result): The Result to check.
            checks (object): The selected checks, as `Result.verify` received them.

        Raises:
            ValueError: Always, in the default.
        """
        raise ValueError("this method has no selected verification operation")

    def __dir__(self):
        # Tab completion on a Method lists its configuration fields, the
        # Record operations and the methods its own class adds. The protocol
        # methods declared above (_PROTOCOL_NAMES), overrides included, stay
        # on the class, in help() and in the extension guide.
        return [name for name in super().__dir__()
                if name not in _PROTOCOL_NAMES or name in type(self).model_fields]


# Public methods that the Method base class declares, left out of dir() of an instance.
_PROTOCOL_NAMES = frozenset(name for name, value in vars(Method).items()
                            if not name.startswith("_") and callable(value))


class ApplicabilityError(ValueError):
    """Raised when a configured Method cannot solve the given problem or output.

    A Method's `plan` raises it, for example for an unsupported problem type,
    input representation or output. It is a `ValueError`. When a memory or
    work limit stops the planning, the error is `ResourceLimitError` instead.
    """
