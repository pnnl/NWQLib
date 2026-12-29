"""Records of resource counts and of the cost declarations of circuit blocks.

They hold no quantum SDK object and no executable formula.

References:
    Equation, theorem, section and page numbers in this module refer to the version that
    each entry names first, unless the text names another version.

    Ross, N. J., & Selinger, P. (2016). Optimal ancilla-free Clifford+T approximation of
    z-rotations. Quantum Information and Computation, 16(11–12), 901–953.
    arXiv:1403.2975v3
"""

from collections import Counter
import math
from typing import Literal

from pydantic import StrictBool, model_validator

from nwqlib.core.records import (ContentID, Float64, Rational, Record, Scope, Source, Text, Unit,
                                 storable_integer)
from nwqlib.evidence import Evidence, Fact
from nwqlib.ir.expressions import (
    AdmissionLimits,
    Binary,
    Binding,
    Constant,
    Expression,
    NonnegativeInt,
    Parameter,
    ParameterRef,
    number,
    topological,
)

Metric = Literal[
    "operations",
    "single_qubit",
    "two_qubit",
    "controlled",
    "global_phases",
    "clifford",
    "t",
    "toffoli",
    "ccz",
    "arbitrary_rotations",
    "cx",
    "logical_depth",
    "t_depth",
    "non_clifford_depth",
    "calls",
    "measurements",
    "resets",
    "settings",
    "shots",
    "exact_evaluations",
    "unique_settings",
    "root_setting_declarations",
    "root_repetitions",
    "adaptive_rounds",
    "expected_operations",
    "classical_work",
    "construction_work",
    "preparation_components",
    "logical_width",
    "statevector_bytes",
    "system",
    "clean_ancilla",
    "dirty_ancilla",
    "classical_registers",
    "classical_bits",
    "memory",
    "known_memory",
    "input_bytes",
    "analysis_bytes",
    "io_bytes",
    "materialization_bytes",
    "stored_bytes",
]
# GATES are the gate-count and depth metrics that a recipe or a per-call law
# supplies. COUNTS adds the other count metrics, and the fold carries every
# COUNTS metric through each step of the Program traversal.
GATES = ("operations", "single_qubit", "two_qubit", "controlled", "global_phases", "clifford",
         "t", "toffoli", "ccz", "arbitrary_rotations", "cx", "logical_depth", "t_depth", "non_clifford_depth")
COUNTS = GATES + ("calls", "measurements", "resets", "settings", "shots", "exact_evaluations", "adaptive_rounds",
                  "classical_work", "preparation_components")
DEPTHS = frozenset(("logical_depth", "t_depth", "non_clifford_depth"))
# exact: an exact count, and upper_bound: a ceiling, each only as strong as the
# evidence kind recorded with it (an asserted exact law stays an assertion).
# estimate: derived from observed, empirically predicted or numerically
# estimated evidence, or from a declared size (Workspace), which no allocation
# has confirmed. conditional: holds only under a stated premise, such as
# a serial schedule. unavailable: no applicable law, which is never read as zero.
Interpretation = Literal["exact", "lower_bound", "upper_bound", "estimate", "conditional", "unavailable"]
# Alternative cost questions about one construction. Quantities in different
# bases are never converted into or added to each other.
MetricBasis = Literal["selected_logical", "cx", "clifford_t", "toffoli"]
# The stored conventional angles that name a one-qubit phase or single-axis
# rotation (docs/development/resource_estimates.md, "Resource estimate bookkeeping"). A phase or
# Z rotation whose angle equals one of CLIFFORD_ANGLES is the identity, S, Z or
# S-inverse up to global phase, and one whose angle equals one of T_ANGLES is
# T or T-inverse. A rotation about another Pauli axis is a Clifford conjugate
# of the Z rotation by the same angle, so for it an angle in CLIFFORD_ANGLES
# names a Clifford gate and one in T_ANGLES names one T gate up to Clifford
# gates. The comparison is exact on the binary64 value, with no reduction
# modulo 2 pi and no tolerance, so a nearby arbitrary angle is never renamed.
# Every other nonzero angle is an arbitrary rotation. The resource fold's
# primitive recipes (fold._Fold.primitive, phases only) and the QHD rotation
# laws (algorithms.qhd.resources.rotation_population for Rz, Ry and phases,
# and _binary_population for Rz and phases) classify with these sets.
CLIFFORD_ANGLES = frozenset((0.0, math.pi / 2, -math.pi / 2, math.pi, -math.pi,
                             3 * math.pi / 2, -3 * math.pi / 2, 2 * math.pi, -2 * math.pi))
T_ANGLES = frozenset((math.pi / 4, -math.pi / 4))
# The synthesis that ResourceContext.synthesis selects for the resource fold's
# T estimate of an arbitrary single-qubit phase in the clifford_t basis
# (fold._Fold.primitive). Ross and Selinger, arXiv:1403.2975v3, give the
# typical T count of an ancilla-free single-qubit Z rotation to operator error
# eps as 3 log2(1/eps) + O(log log(1/eps)). The fold counts the leading term,
# rounded up, so the count is an estimate and not an upper bound.
TYPICAL_ROTATION_SYNTHESIS = Source(
    name="ross_selinger.typical_leading_term", version="1",
    domain="ancilla-free single-qubit Z rotation to operator error eps (ResourceContext.precision)",
    reference="Ross and Selinger arXiv:1403.2975v3: typical T count 3 log2(1/eps) + O(log log(1/eps)), "
              "counted as ceil(3 log2(1/eps)) per rotation, an estimate, not an upper bound",
)


class ResourceContext(Record):
    """Settings that fix how a resource estimate counts: gate basis, rotation precision, synthesis, resident data and schedule.

    Build it with keyword arguments, for example `ResourceContext(basis="cx")`,
    and pass it as `context=` to [`nwqlib.estimate`][nwqlib.scientist.estimate]
    or [`estimate`][nwqlib.resources.fold.estimate]. Every argument is
    optional. `ResourceContext()` counts in the `"selected_logical"` basis.

    `synthesis`. With `basis="clifford_t"`, `TYPICAL_ROTATION_SYNTHESIS`
    gives each arbitrary single-qubit phase of a block's gate list, such as
    the global phase of a controlled block, `ceil(3*log2(1/precision))` T
    gates. This T count is the leading term of the typical count of
    Ross and Selinger (2016) for an ancilla-free Z rotation to operator
    error `precision`. It is an `estimate`, not an upper bound, and the block's
    other gate counts are unavailable ([Estimate fault-tolerant
    resources](../fault-tolerant-resources.md#project-a-resource-estimate-without-compiling)).

    Attributes:
        basis: Default `"selected_logical"`, which counts the planned
            construction's own operations. Basis in which gate metrics are
            counted: `"selected_logical"`, `"cx"`, `"clifford_t"` or
            `"toffoli"`. Counts in different bases answer different
            questions and are never converted into or added to each other.
        precision: Default `None`. Positive rotation synthesis precision, in
            the sense that `synthesis` defines, as a `Float64`. An arbitrary
            rotation gets a T count only when the precision and the synthesis
            are known. A block's `ResourceLaw` applies only when its
            `precision` equals this value.
        synthesis: Default `None`. Source naming the synthesis method. A
            block's [`ResourceLaw`][nwqlib.resources.records.ResourceLaw]
            applies only under the same choice. See `synthesis` above.
        resident: Default `()`. [`Workspace`][nwqlib.resources.records.Workspace]
            entries that stay in memory for the whole workload and are added
            to every memory peak.
        batch_schedule: Default `"unspecified"`. `"serial"` declares that
            the circuit executions of each measurement batch run one after
            another, so a batch memory
            peak holds without condition. With `"unspecified"` such a peak is
            labeled `conditional`. The required schedule stays recorded for
            the execution to follow.

    Raises:
        ValueError: If `precision` is not positive.
    """

    basis: MetricBasis = "selected_logical"
    precision: Float64 | None = None
    synthesis: Source | None = None
    resident: tuple["Workspace", ...] = ()
    batch_schedule: Literal["unspecified", "serial"] = "unspecified"

    @model_validator(mode="after")
    def _precision(self):
        if self.precision is not None and self.precision.value <= 0:
            raise ValueError("rotation precision must be positive")
        return self


class ResourceLaw(Record):
    """The cost of one call of a circuit block in one metric, as the block declares it.

    A circuit block of a [Plan](../glossary.md#plan) can declare cost rules
    for its metrics. Build it with keyword arguments when you write a block
    (see [Compose blocks](../blocks.md)). `metric`, `basis`, `value`,
    `interpretation` and `evidence` are required.

    The estimate uses a rule only for a call that matches all of these:

    - the control and adjoint flags
    - the cost parameters and call arguments
    - the basis, precision and synthesis

    The value is a number per call, not a formula, so the estimate can check
    it against the block's known gate decomposition and keep its source
    without running caller code. Rules in different bases are alternatives,
    not additions.

    Attributes:
        metric: Required. The count metric the rule supplies.
        basis: Required. Basis the value is counted in.
        value: Required. Nonnegative per-call value, an integer when
            `interpretation` is `"exact"`.
        interpretation: Required. `"exact"`, `"upper_bound"` or
            `"estimate"`.
        evidence: Required. Where the value comes from. Observed,
            empirically predicted or numerically estimated evidence makes
            every quantity derived from it an estimate.
        bindings: Default `()`. Cost parameters and call arguments that must
            match exactly for the rule to apply.
        unbound_parameters: Default `()`. Formal parameters whose whole
            accepted range the rule covers instead of one value. Empty means
            exact matching only.
        controlled: Default `False`. Whether the rule is for the controlled
            block.
        adjoint: Default `False`. Whether the rule is for the adjoint block.
        precision: Default `None`. Rotation precision the rule assumes.
        synthesis: Default `None`. Synthesis method the rule assumes.
        assumptions: Default `()`. Conditions carried into every quantity
            derived from the rule.

    Raises:
        ValueError: If the value is negative, an exact value is not an
            integer, a binding is repeated, or a parameter is both bound and
            listed in `unbound_parameters`.
    """

    metric: Metric
    basis: MetricBasis
    value: NonnegativeInt | Float64
    interpretation: Literal["exact", "upper_bound", "estimate"]
    evidence: Evidence
    bindings: tuple[Binding, ...] = ()
    unbound_parameters: tuple[Text, ...] = ()
    controlled: StrictBool = False
    adjoint: StrictBool = False
    precision: Float64 | None = None
    synthesis: Source | None = None
    assumptions: tuple[Text, ...] = ()

    @model_validator(mode="after")
    def _value(self):
        if isinstance(self.value, Float64) and self.value.value < 0:
            raise ValueError("resource laws must be nonnegative")
        if self.interpretation == "exact" and isinstance(self.value, Float64):
            raise ValueError("exact resource inventory requires an integer")
        if len({item.parameter for item in self.bindings}) != len(self.bindings):
            raise ValueError("duplicate resource law binding")
        covered = set(self.unbound_parameters)
        if len(covered) != len(self.unbound_parameters) or covered & {
            item.parameter for item in self.bindings
        }:
            raise ValueError("resource law parameter coverage must be distinct from fixed bindings")
        return self


class Workspace(Record):
    """Bytes needed at the same time at one location, as declared by a block or the caller.

    A block's workspace lasts for each call. Entries in
    `ResourceContext.resident` last for the whole workload. Sizes are
    declarations, not observed allocations. Quantum widths are counted
    separately. Build it with keyword arguments. All four fields are
    required.

    Attributes:
        location: Where the bytes live, for example `"host"`.
        purpose: `"input"`, `"preparation"`, `"analysis"`, `"io"`,
            `"materialization"`, `"stored"` or `"workspace"`.
        bytes: Nonnegative byte count, or `None` when unknown. An unknown
            size makes the memory peak at that location unavailable, never
            zero.
        source: Source of the declaration.
    """

    location: Text
    purpose: Literal[
        "input", "preparation", "analysis", "io", "materialization", "stored", "workspace"
    ]
    bytes: NonnegativeInt | None
    source: Source


ResourceContext.model_rebuild()


class ResourceQuantity(Record):
    """One count or peak of a resource estimate, with its value, label and sources.

    [`WorkloadEstimate.quantity`][nwqlib.resources.records.WorkloadEstimate.quantity]
    returns it. The value is `fact.value`, an exact `Rational` (read
    `numerator` and `denominator`) or a `Float64`, in the unit `fact.unit`:
    `count`, or `byte` for byte metrics. A symbolic value is
    `fact.symbol`. An unavailable one has `fact.reason` and no value.
    `interpretation` says how to read the value (see [Read a
    quantity](resources.md#read-a-quantity)).

    `print(quantity)` shows the value, the label (`interpretation`), what is
    counted (`population`) and the conditions (`fact.assumptions`), and
    IPython displays the same text. The fields below are read-only.

    Attributes:
        metric: Name of the quantity, such as `cx`, `shots` or
            `logical_width`.
        fact: The value, or the reason it is unavailable, with its unit,
            scope, conditions (`fact.assumptions`) and the weakest evidence
            kind among the sources that determined it.
        population: What is counted, for example `"dynamic workload"` for a
            total over the circuits and stages the Program declares or
            `"simultaneous live footprint"` for a peak. The metrics
            `adaptive_rounds` and `classical_work` name the declared Program
            nodes they count. A Method's iteration code and analysis outside
            the Program are not counted.
        lifecycle: Workflow stage of the quantity: `"planned"`,
            `"prepared"`, `"submitted"` or `"observed"`. A planning estimate
            gives only `"planned"`.
        basis: Gate basis of the estimate.
        interpretation: `"exact"`, `"lower_bound"`, `"upper_bound"`, `"estimate"`,
            `"conditional"` or `"unavailable"`.
        location: Location of a width or byte peak, `None` for a total.
        sources: Content hashes of all evidence attached to the value,
            including evidence used only to check a block's gate
            decomposition against a declared rule.
        derivation_sources: Content hashes of the evidence that determined the
            value, a subset of `sources`.
        required_schedule: `"serial_acquisitions"` when this peak holds only
            if the circuit executions of each measurement batch run one after
            another, otherwise `None`. Follow it before comparing the peak
            with a device capacity.
        schema_version: Format version of the record, 2.

    Raises:
        ValueError: When a record is loaded whose label disagrees with its
            availability, whose value is negative, not real or, when exact,
            not an integer (`expected_operations` may be fractional), whose
            unit does not match the metric, or whose derivation sources are
            not among its sources.
    """

    schema_version: Literal[2] = 2
    metric: Metric
    fact: Fact
    population: Text
    lifecycle: Literal["planned", "prepared", "submitted", "observed"] = "planned"
    basis: Text
    interpretation: Interpretation
    location: Text | None = None
    sources: tuple[ContentID, ...] = ()
    derivation_sources: tuple[ContentID, ...] = ()
    required_schedule: Literal["serial_acquisitions"] | None = None

    def __str__(self):
        """Show this quantity and its scope without evaluating a cost rule."""
        return self._display(self.fact.reason)

    def _repr_pretty_(self, printer, cycle):
        printer.text(f"{type(self).__name__}(...)" if cycle else str(self))

    def _display(self, reason, note=None):
        """Format the quantity with the given explanation for an unavailable value, or with the number ``note`` of a reason printed elsewhere."""
        fact = self.fact
        if isinstance(fact.value, Rational):
            value = str(fact.value.numerator)
            if fact.value.denominator != 1:
                value += f"/{fact.value.denominator}"
        elif isinstance(fact.value, Float64):
            value = format(fact.value.value, ".8g")
        elif fact.symbol is not None:
            value = f"symbolic ({fact.symbol.name})"
        else:
            value = f"{fact.availability}: {reason}" if note is None else f"{fact.availability} (reason {note})"
        location = "" if self.location is None else f" at {self.location}"
        lines = [
            f"{self.metric}{location}: {value} {fact.unit.symbol} [{self.interpretation}]",
            f"  basis={self.basis}; lifecycle={self.lifecycle}; population={self.population}",
        ]
        if self.required_schedule:
            lines.append(f"  required schedule: {self.required_schedule}")
        if fact.assumptions:
            lines.append("  conditions: " + "; ".join(fact.assumptions))
        return "\n".join(lines)

    @model_validator(mode="after")
    def _availability(self):
        """Keep the quantity's value, unit and evidence consistent with its meaning.

        The interpretation is ``unavailable`` exactly when the Fact is
        unknown or not applicable. A concrete value must be a real Rational
        or Float64 and nonnegative, and an exact value must be an integer
        cardinality, except ``expected_operations``, which may be fractional.
        Byte metrics use the byte unit and all others the count unit. The
        Fact names this metric, and every derivation source is also listed in
        ``sources``.
        """
        unavailable = self.fact.availability in {"unknown", "not_applicable"}
        if unavailable != (self.interpretation == "unavailable"):
            raise ValueError("resource interpretation must agree with fact availability")
        if self.fact.availability == "concrete":
            value = self.fact.value
            if not isinstance(value, (Rational, Float64)):
                raise ValueError("resource quantities must be real scalars")
            if (value.numerator if isinstance(value, Rational) else value.value) < 0:
                raise ValueError("resource quantities must be nonnegative")
            integral = (
                value.denominator == 1 if isinstance(value, Rational) else value.value.is_integer()
            )
            if (
                self.interpretation == "exact"
                and self.metric != "expected_operations"
                and not integral
            ):
                raise ValueError("exact resource cardinalities must be integral")
        byte_metric = self.metric.endswith("bytes") or self.metric in {"memory", "known_memory"}
        if (self.fact.unit.symbol, self.fact.unit.dimension) != (
            ("byte", "bytes") if byte_metric else ("count", "count")
        ):
            raise ValueError("resource metric/unit mismatch")
        if self.fact.quantity != self.metric:
            raise ValueError("Fact quantity must match resource metric")
        if not set(self.derivation_sources) <= set(self.sources):
            raise ValueError("derivation sources must be included in the kept source references")
        return self


# The declaration behind every count of `PlanMeasurements`: the selected Plan's
# experiments and the measurement rules of its Method (`Method.measurements`).
MEASUREMENT_SOURCE = Source(name="plan_measurements", version="1", domain="selected Plan measurements",
                           reference="nwqlib.algorithms.protocol.Method.measurements")
# The run that every count of PlanMeasurements describes, as a whole, in one
# named stage or per measurement visit (`_population`).
COMPLETE_RUN = "one complete run of the selected Plan; excludes retries, cancellation and extra manual measurements"
# The kinds of readout of `PlanMeasurements.readouts`, in their order, with the words
# that `print` shows for them.
READOUT_NAMES = {"exact": "exact simulator", "sampled": "sampled", "provider": "provider estimate"}


def _population(stage=None, per_visit=False):
    """Name what a measurement count covers: the complete run or one stage of it, in total or per visit."""
    run = COMPLETE_RUN if stage is None else f"the {stage} stage of {COMPLETE_RUN}"
    return f"each measurement visit of {run}" if per_visit else run


def measurement_count(metric, value, *, stage=None, per_visit=False, reason=None, assumptions=(), varies=False):
    """Return one count of a Plan's measurements as a `ResourceQuantity`.

    A measurement visit measures one point or setting of an experiment once,
    with all of its shots. Each shot repeats the circuit, and several visits
    can share one provider job. The count's `population`, which is also its
    `fact.scope.domain`, names what it covers: one complete run of the
    selected Plan, the named stage of that run, or each visit of either. A
    count read on its own therefore says whether it is a total, a stage
    budget or the shots of one visit.

    Args:
        metric (str): `"shots"` for shots or `"settings"` for measurement
            visits.
        value (int | None): The count, a nonnegative integer, or `None` when
            the Plan does not fix it.
        stage (str | None): The name of the stage that the count covers,
            the `name` of its `MeasurementStage`, or `None`, the default,
            for the whole run.
        per_visit (bool): `True` for the shots of each visit, which needs
            metric `"shots"`. The default `False` gives a total.
        reason (str | None): Required when `value` is `None`: why the count
            is not fixed.
        assumptions (tuple[str, ...]): Premises the count needs. A count with
            premises is labeled `conditional`, one without them `exact`.
        varies (bool): For `value=None`, `True` when a single value does not
            apply, because the visits request different shots or because
            there is no visit. The count is then `not_applicable` rather
            than `unknown`.

    Returns:
        quantity (ResourceQuantity): The count in the `"selected_logical"`
            basis, `planned`, with `MEASUREMENT_SOURCE` as its evidence.

    Raises:
        ValueError: If `value` is `None` without a reason, is negative, or
            `per_visit` is set for metric `"settings"`.
    """
    if per_visit and metric != "shots":
        raise ValueError("only shots are counted per measurement visit")
    population = _population(stage, per_visit)
    args = dict(quantity=metric, unit=Unit(symbol="count", dimension="count"), scope=Scope(domain=population),
                assumptions=tuple(assumptions))
    if value is None:
        if not reason:
            raise ValueError("a measurement count without a value needs its reason")
        fact = Fact(**args, availability="not_applicable" if varies else "unknown", reason=reason)
        interpretation = "unavailable"
    else:
        fact = Fact(**args, availability="concrete", value=Rational(numerator=value, denominator=1),
                    evidence=Evidence(kind="proved_relation", source=MEASUREMENT_SOURCE))
        interpretation = "conditional" if assumptions else "exact"
    return ResourceQuantity(metric=metric, fact=fact, population=population, basis="selected_logical",
                            interpretation=interpretation)


def _count_text(quantity, visits=None):
    """Show a measurement count as its integer, `varies`, `not applicable` or `unknown`, with `(conditional)` after a conditional value.

    A count that has no single value reads `not applicable` when ``visits``,
    the visits it belongs to, is an exact zero, and `varies` otherwise.
    """
    fact = quantity.fact
    if fact.availability == "concrete":
        return str(fact.value.numerator) + (" (conditional)" if quantity.interpretation == "conditional" else "")
    if fact.availability == "not_applicable":
        none = visits is not None and visits.fact.availability == "concrete" and visits.fact.value.numerator == 0
        return "not applicable" if none else "varies"
    return "unknown"


def _notes(labelled, *, stated=()):
    """Return one ``"<counts>: <note>"`` text per distinct reason or premise of the ``(label, quantity)`` counts, naming the counts it explains.

    A reason in ``stated``, which another line already shows, is left out.
    """
    notes = {}
    for label, quantity in labelled:
        fact = quantity.fact
        if fact.reason is not None and fact.reason in stated:
            continue
        for note in (fact.reason,) if fact.reason else tuple(f"holds if {item}" for item in fact.assumptions):
            notes.setdefault(note, []).append(label)
    return [(labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]) + ": " + note
            for note, labels in notes.items()]


def _check_count(quantity, metric, name, stage=None, per_visit=False):
    if quantity.metric != metric or quantity.location is not None:
        raise ValueError(f"{name} must be a total of metric {metric!r}")
    if quantity.population != _population(stage, per_visit):
        raise ValueError(f"{name} must count {_population(stage, per_visit)!r}; build it with "
                         f"measurement_count({metric!r}, ..."
                         + (f", stage={stage!r}" if stage is not None else "")
                         + (", per_visit=True" if per_visit else "") + ")")


class MeasurementStage(Record):
    """One stage of a Plan's measurements whose shots are allocated separately, with its budget and visits.

    [`PlanMeasurements.stages`][nwqlib.resources.records.PlanMeasurements]
    holds these records, for example the pilot and main stages of a
    two-stage shot allocation. Each count names this stage in its
    `population`, so it reads correctly on its own. The fields below are
    read-only.

    Attributes:
        name: Name of the stage, such as `"pilot"` or `"main"`.
        shots: Shot budget of the stage, metric `"shots"`. The stage
            requests exactly this many shots when it is `exact`, and only
            under the premises in `shots.fact.assumptions` when it is
            `conditional`.
        visits: Measurement visits of the stage, metric `"settings"`. A
            visit measures one point or setting once, with all its shots.
        shots_per_point: The shots of every visit of the stage when they
            are all equal, metric `"shots"`. Otherwise it is unavailable
            with the reason, for example the observations of an earlier
            stage that decide them, or not applicable when the visits
            request different shots or there is no visit.

    Raises:
        ValueError: If a count has another metric, a location, or a
            `population` other than the one that
            [`measurement_count`][nwqlib.resources.records.measurement_count]
            gives with `stage=name`.
    """

    name: Text
    shots: ResourceQuantity
    visits: ResourceQuantity
    shots_per_point: ResourceQuantity

    @model_validator(mode="after")
    def _metrics(self):
        _check_count(self.shots, "shots", "a stage's shots", self.name)
        _check_count(self.visits, "settings", "a stage's visits", self.name)
        _check_count(self.shots_per_point, "shots", "a stage's shots_per_point", self.name, per_visit=True)
        return self

    def __str__(self):
        """Show the stage's shots, visits and shots per point, then the reason or premise of each count that is not a fixed integer."""
        one = self.visits.fact.availability == "concrete" and self.visits.fact.value.numerator == 1
        counts = (("shots", self.shots), ("visit" if one else "visits", self.visits),
                  ("shots per point", self.shots_per_point))
        shown = (f"{_count_text(q, self.visits if q is self.shots_per_point else None).removesuffix(' (conditional)')}"
                 f" {label}" + (" (conditional)" if q.interpretation == "conditional" else "") for label, q in counts)
        return f"{self.name.capitalize()} stage: " + ", ".join(shown) + "".join(f"; {note}" for note in _notes(counts))

    def __repr__(self):
        return str(self)

    def _repr_pretty_(self, printer, cycle):
        printer.text(f"{type(self).__name__}(...)" if cycle else str(self))


class PlanMeasurements(Record):
    """The measurements that one complete run of a Plan requests: total shots, measurement visits and shots per visit.

    [`Plan.measurements`][nwqlib.core.planning.Plan.measurements] returns it, and
    [`nwqlib.estimate(plan)`][nwqlib.scientist.estimate] keeps it with the
    resource estimate. The counts come from the Plan's experiments and its
    Method's measurement rules, without preparing, compiling or running
    anything. They cover one complete run of the selected Plan. A Run can
    request more, for example a resubmission or a measurement added by hand,
    and less when it is cancelled. The Run records what it actually
    requested and received.

    Each count is a [`ResourceQuantity`][nwqlib.resources.records.ResourceQuantity]
    whose `interpretation` says how to read it:

    - `exact`: the complete run requests exactly this count. A zero is a
      true zero, as for exact readout, which requests no shots.
    - `conditional`: the count holds under the premises in
      `fact.assumptions`.
    - `unavailable`: the Plan does not fix the count, and `fact.reason`
      says why, for example because the number of iterations depends on
      the observations. It is never zero.

    A measurement visit measures one point or setting of an experiment once,
    with all of its shots. Each shot repeats the circuit, so the shots and
    the visits are different counts, and several visits can share one
    provider job. Each count names in its `population` what it covers: the
    complete run, or each visit of it for `shots_per_point`.

    `print(measurements)` shows every count and stage, and IPython displays
    the same text. When some visits are exact readouts, it starts with
    `readout=exact simulator`, because their zero shots are still a
    measurement.

    Attributes:
        requested_shots: Total shots of one complete run, metric `"shots"`.
            A budget counts once, in full, only when the Method always
            spends it. Shots that a provider chooses itself, as for a
            provider-managed estimator, are unavailable.
        visits: Measurement visits of one complete run, metric
            `"settings"`. Each point of each experiment counts once per
            visit. An exact trajectory with several readout points is one
            visit. Classical computations are not visits.
        shots_per_point: The shots of every visit when they are all equal,
            metric `"shots"`. When the observations of an earlier stage
            decide whether they are equal, it is unavailable with the
            reason. When the visits are known to request different shots,
            or there is no visit, it is not applicable.
        stages: Default `()`. The stages of a Method that allocates shots
            in stages, in order, for example a pilot stage and a main stage
            whose shots the pilot observations decide.
        readouts: Default `()`. The kinds of readout of the visits, in the
            order `"exact"`, `"sampled"`, `"provider"`. `"exact"` is a
            readout that a simulator computes without shot sampling
            (probabilities, Pauli expectations, amplitudes or a trajectory),
            `"sampled"` is counts and `"provider"` a provider's estimate.
            [`Plan.measurements`][nwqlib.core.planning.Plan.measurements]
            sets it from the readout that each experiment of the Plan
            declares, without resolving any point. It is empty for classical
            execution, when there is no visit, and when a declaration leaves
            a visit's readout open, as when the Method sets the readout of
            each point.

    Raises:
        ValueError: If a count has another metric, a location or another
            `population` than
            [`measurement_count`][nwqlib.resources.records.measurement_count]
            gives it, or two stages share a name.
    """

    requested_shots: ResourceQuantity
    visits: ResourceQuantity
    shots_per_point: ResourceQuantity
    stages: tuple[MeasurementStage, ...] = ()
    readouts: tuple[Literal["exact", "sampled", "provider"], ...] = ()

    @model_validator(mode="after")
    def _metrics(self):
        _check_count(self.requested_shots, "shots", "requested_shots")
        _check_count(self.visits, "settings", "visits")
        _check_count(self.shots_per_point, "shots", "shots_per_point", per_visit=True)
        if len({stage.name for stage in self.stages}) != len(self.stages):
            raise ValueError("measurement stages need distinct names")
        return self

    def _run_request(self):
        """Return the ``Run.check_capacity`` request of a controller that prepares and submits one circuit per visit.

        Each visit is one circuit preparation and one circuit in the Run's
        circuit count, and the shots are the requested shots. Both counts must be exact.

        Raises:
            ValueError: With the reason, when either count is not exact.
        """
        for quantity in (self.visits, self.requested_shots):
            if quantity.interpretation != "exact":
                raise ValueError(quantity.fact.reason or f"the Plan's {quantity.metric} count is only "
                                 f"{quantity.interpretation}")
        visits = self.visits.fact.value.numerator
        return dict(preparations=visits, circuits=visits, shots=self.requested_shots.fact.value.numerator)

    def _readout(self):
        """Return `readout=exact simulator`, with the other kinds of readout after it, when some visits are exact readouts, else ''.

        The summaries show it beside the counts, so that the zero shots of an
        exact readout do not read as no measurement.
        """
        return ("readout=" + " and ".join(READOUT_NAMES[kind] for kind in self.readouts)
                if "exact" in self.readouts else "")

    def _head(self):
        """Return the counts as `requested_shots=..., visits=..., shots_per_point=...` for a one-line summary, after `_readout` when it applies."""
        readout = self._readout()
        return (f"{readout + ', ' if readout else ''}requested_shots={_count_text(self.requested_shots)}, "
                f"visits={_count_text(self.visits)}, shots_per_point={_count_text(self.shots_per_point, self.visits)}")

    def _lines(self):
        """Return one line per stage, then one line per distinct reason or premise of the counts that no stage line already states."""
        stated = {fact.reason for stage in self.stages
                  for fact in (stage.shots.fact, stage.visits.fact, stage.shots_per_point.fact)}
        notes = _notes((("requested shots", self.requested_shots), ("visits", self.visits),
                        ("shots per point", self.shots_per_point)), stated=stated)
        return [str(stage) for stage in self.stages] + [note[0].upper() + note[1:] for note in notes]

    def __str__(self):
        return "\n".join(("Measurements of one complete run: " + self._head(), *self._lines()))

    def __repr__(self):
        return str(self)

    def _repr_pretty_(self, printer, cycle):
        printer.text(f"{type(self).__name__}(...)" if cycle else str(self))


class WorkloadEstimate(Record):
    """Resource estimate of a planned computation: one quantity per metric and location.

    Both [`nwqlib.estimate(plan)`][nwqlib.scientist.estimate] and
    [`estimate`][nwqlib.resources.fold.estimate] return this record.
    The estimate is of the logical circuit description, before compilation,
    routing or error correction.

    Read one metric with `quantity(metric)`, or a width or byte peak with
    `quantity(metric, location=...)`. `quantities` lists every count of the
    circuit description, and `print(workload)` shows them after the Plan's
    `measurements` when the estimate keeps them. At a location with
    `logical_width`, `statevector_bytes` gives a lower bound for one dense
    complex128 state vector, excluding simulator workspace. See
    [State-vector memory](../resources.md#state-vector-memory).

    A metric whose value cannot be determined is present and labeled
    `unavailable`, never zero. An example is a gate count that no exact gate
    list, registered CX bound or cost rule gives.

    `exact_evaluations` counts grouped exact-statistic requests, not returned
    labels, bins or simulator trajectories. A circuit with no terminal
    measurement batch declares no measurements, so zero `shots` and
    `settings` there do not mean that running it is free. The fields below
    are read-only.

    The quantities count the planned circuit description (the Program), as
    their population says. `nwqlib.estimate(plan)` also keeps the Plan's
    `measurements`, the shots and measurement visits of one complete run of
    that Plan, and `print` shows them first. The two can differ. An
    experiment read outside a measurement batch is in the Plan's
    measurements but not in the Program's `shots`, and a Method that
    measures its settings in a pilot and a main stage visits each setting
    twice. Read the requested shots of a Plan from `measurements`.
    `nwqlib.resources.estimate(construction)` estimates a construction
    alone, and its `plan_id` and `measurements` are `None`.

    Attributes:
        plan_id: Default `None`. Content hash of the Plan whose
            `measurements` are kept, set exactly when `measurements` is.
        measurements: Default `None`. The Plan's
            [`PlanMeasurements`][nwqlib.resources.records.PlanMeasurements].
        construction_id: Content hash of the planned circuit description
            that was estimated.
        context: The [`ResourceContext`][nwqlib.resources.records.ResourceContext]
            that fixed basis, precision, synthesis and schedule.
        quantities: One [`ResourceQuantity`][nwqlib.resources.records.ResourceQuantity]
            per (metric, location), including unavailable ones.
        expressions: Symbolic cost expressions that symbolic quantities
            name. Repeats and shared parts are not expanded.
        parameters: Circuit parameters that the symbolic cost expressions
            in `expressions` may use.
        sources: The original evidence records of the cost rules. The
            arithmetic of the estimate does not make them verified.
        defined_selections: Content hashes of the circuit blocks and classical
            routines the run may reach, not a record of built circuits.
        work_units: Bookkeeping work of the estimate, not run time.
        evaluated_contexts: Distinct node and call contexts evaluated, at
            most `work_units`, since each costs at least one work unit.
        limits: The AdmissionLimits of the planned circuit description.
        assumptions: Conditions of the whole estimate, such as
            `"serial schedule of the Program order; no physical QEC/routing/factory projection"`.
        schema_version: Format version of the record, 3.

    Examples:
        A two-dimensional Lanczos Plan, estimated in the CX basis, has an
        exact width of two qubits and an upper bound of three CX gates. No
        exact gate list, registered CX bound or cost rule gives its total
        operation count:

        >>> import nwqlib
        >>> from nwqlib import Eigenproblem
        >>> from nwqlib.algorithms import Lanczos
        >>> from nwqlib.resources import ResourceContext
        >>> problem = Eigenproblem(A=[[1.5, -1], [-1, 0.5]])
        >>> method = Lanczos(initial_state=[1, 0], krylov_dimension=2)
        >>> selected = nwqlib.plan(problem, method=method, seed=7)
        >>> context = ResourceContext(basis="cx")
        >>> workload = nwqlib.estimate(selected, context=context)
        >>> cx = workload.quantity("cx")
        >>> cx.interpretation, cx.fact.value.numerator
        ('upper_bound', 3)
        >>> width = workload.quantity("logical_width", location="logical_device")
        >>> width.interpretation, width.fact.value.numerator
        ('exact', 2)
        >>> workload.quantity("operations").interpretation
        'unavailable'
    """

    schema_version: Literal[3] = 3
    plan_id: ContentID | None = None
    measurements: PlanMeasurements | None = None
    construction_id: ContentID
    context: ResourceContext
    quantities: tuple[ResourceQuantity, ...]
    expressions: tuple[Expression, ...] = ()
    parameters: tuple[Parameter, ...] = ()
    sources: tuple[Evidence, ...] = ()
    defined_selections: tuple[ContentID, ...] = ()
    work_units: NonnegativeInt
    evaluated_contexts: NonnegativeInt
    limits: AdmissionLimits
    assumptions: tuple[Text, ...] = ()

    @model_validator(mode="after")
    def _references(self):
        """Check a loaded estimate's bookkeeping and that every reference resolves inside it.

        evaluated_contexts may not exceed work_units. The expression table
        must be an acyclic graph within the Program's depth limit
        (``AdmissionLimits.max_depth``), with declared parameters and integer
        constants that a saved record can hold. Each (metric, location) pair
        appears once, every source content hash names an Evidence record in
        ``sources`` and every symbolic value names an expression in
        ``expressions``.
        """
        if (self.plan_id is None) != (self.measurements is None):
            raise ValueError("a Plan's measurements and its plan_id are kept together")
        if self.evaluated_contexts > self.work_units:
            raise ValueError("evaluated_contexts exceeds work_units, but each evaluated context costs at least one work unit")
        table = {item.id: item.value for item in self.expressions}
        params = {item.name for item in self.parameters}
        sources = {item.content_id for item in self.sources}
        if len(table) != len(self.expressions) or len(params) != len(self.parameters):
            raise ValueError("duplicate resource expression/parameter")
        topological(
            table,
            lambda node: (node.left, node.right) if isinstance(node, Binary) else (),
            self.limits,
        )
        for node in table.values():
            if isinstance(node, ParameterRef) and node.parameter not in params:
                raise ValueError("undeclared resource parameter")
            if isinstance(node, Constant):
                value = number(node.value)
                if type(value) is int and not storable_integer(value):
                    raise ValueError("resource constant exceeds the integers a saved record can hold, "
                                     "above -10**4299 and below 10**4300")
        identities = set()
        for quantity in self.quantities:
            key = (quantity.metric, quantity.location)
            if key in identities:
                raise ValueError("duplicate resource metric/location")
            identities.add(key)
            if not set(quantity.sources) <= sources:
                raise ValueError("unresolved resource evidence reference")
            if quantity.fact.symbol is not None and quantity.fact.symbol.name not in table:
                raise ValueError("unresolved resource expression reference")
        return self

    def quantity(self, metric: str, *, location: str | None = None) -> ResourceQuantity:
        """Return the quantity of one metric at one location, without recomputing anything.

        Args:
            metric (str): Metric name, such as `"cx"` or `"logical_width"`.
            location (str | None): Location of a width or byte peak, for
                example `"logical_device"` or `"host"`. `None`, the default,
                selects a total.

        Returns:
            quantity (ResourceQuantity): The quantity held in the estimate.

        Raises:
            ValueError: If no quantity has this metric and location. The
                message lists up to eight locations of the metric.
        """
        matches = [
            item for item in self.quantities if item.metric == metric and item.location == location
        ]
        if len(matches) != 1:
            nearby = []
            for item in self.quantities:
                if item.metric == metric:
                    nearby.append(repr(item.location)[:80])
                    if len(nearby) == 8:
                        break
            raise ValueError(f"no resource quantity for metric={metric!r}, location={location!r}; "
                             f"available locations for this metric (up to 8): {', '.join(nearby) or 'none'}; "
                             "inspect .quantities for declared metric/location pairs")
        return matches[0]

    def _for_plan(self, plan):
        """Return this Program estimate with the Plan's content hash and `Plan.measurements` kept beside it.

        The Program quantities are unchanged, so one Program estimate serves
        every Plan of the same construction, each with its own measurements.
        """
        if self.construction_id != plan.construction.content_id:
            raise ValueError("a Plan's measurements belong to the estimate of its own construction")
        fields = {name: getattr(self, name) for name in type(self).model_fields if name != "parent_id"}
        return type(self).model_validate(dict(fields, plan_id=plan.content_id, measurements=plan.measurements))

    def __str__(self):
        """Display the Plan's measurements, when kept, then the Program totals, including unavailable costs and conditions.

        Unavailable quantities whose entries differ only in the metric name
        share one entry that lists each of those metrics, so a block without a
        gate-count rule is named once rather than once per gate metric. Every
        quantity keeps its own reason in `fact.reason`. When many blocks
        lack the same gate-count rule, the summary gives their number and
        three example names. A reason that several entries or the conditions
        share is printed once at the end, as `Reason 1: ...`, and each of
        them shows `unknown (reason 1)` or `reason 1` in its place.
        `quantities` holds every quantity in full, and `model_dump()`
        returns every field.
        """
        lines = [] if self.measurements is None else [str(self.measurements)]
        lines.append(f"Program resources ({self.context.basis}):" if self.measurements is not None
                     else f"Selected resources ({self.context.basis}):")
        entries, groups = [], {}
        common = ": no selected law/decomposition"
        for quantity in self.quantities:
            if quantity.interpretation != "unavailable":
                entries.append((None, quantity, None, None))
                continue
            metric = quantity.metric
            rule = f": no selected {metric} law/decomposition"
            reason = quantity.fact.reason
            blocks = reason.split("; ")
            if len(blocks) > 8 and all(block.endswith(rule) for block in blocks):
                examples = ", ".join(block.removesuffix(rule) for block in blocks[:3])
                reason = f"{len(blocks)} blocks (including {examples}){rule}"
            # Distinct sets of blocks can have the same three examples.
            key = (quantity._display(reason).removeprefix(metric).replace(rule, common),
                   quantity.fact.reason.replace(rule, common))
            if key in groups:
                groups[key].append(metric)
            else:
                groups[key] = [metric]
                entries.append((key, quantity, reason, rule))
        # The reason each entry shows: its own, or the common one for an entry of several metrics.
        shown = [None if key is None else reason if len(groups[key]) == 1 else reason.replace(rule, common)
                 for key, _, reason, rule in entries]
        uses = Counter(item for item in shown if item is not None)
        uses.update(set(self.assumptions))
        notes = {}
        for item in (*(item for item in shown if item is not None), *self.assumptions):
            if uses[item] > 1:
                notes.setdefault(item, len(notes) + 1)
        for (key, quantity, _, _), reason in zip(entries, shown, strict=True):
            if key is None:
                lines.append(str(quantity))
                continue
            text = quantity._display(reason, note=notes.get(reason))
            metrics = groups[key]
            lines.append(", ".join(metrics) + text.removeprefix(quantity.metric) if len(metrics) > 1 else text)
        if self.assumptions:
            lines.append("Conditions: " + "; ".join(f"reason {notes[item]}" if item in notes else item
                                                    for item in self.assumptions))
        lines.extend(f"Reason {number}: {reason}" for reason, number in notes.items())
        return "\n".join(lines)

    def __repr__(self):
        return str(self)

    def _repr_pretty_(self, printer, cycle):
        printer.text(f"{type(self).__name__}(...)" if cycle else str(self))
