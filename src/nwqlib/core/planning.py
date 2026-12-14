"""Plans, their experiments and readout declarations, the registry of saved-state reducers, and the random streams a Plan records.

Each Method defines its own concrete Problem, Method and output record types.
Loading a saved record never imports a class named by a Source. Callers
deserialize with the same module-level concrete class that constructed the
Plan.
"""

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from bisect import bisect_right
from itertools import accumulate
from math import prod
from types import MappingProxyType
import json
from typing import Annotated, Any, Literal, NamedTuple

from pydantic import (Field, InstanceOf, PrivateAttr, SerializeAsAny, field_serializer,
                      field_validator, model_validator)

from nwqlib._validation import MAX_COUNT, integer
from nwqlib.amplitudes import AmplitudeReadout
from nwqlib.blocks.records import SelectedConstruction, SelectedKernel
from nwqlib.core.records import StrictInteger, ContentID, Real, Record, Text
from nwqlib.evidence.error_model import ErrorModel, FramedFact
from nwqlib.ir import Binding, MeasurementBatch
from nwqlib.ir.expressions import number
from nwqlib.ir.validation import _Admission
from nwqlib.operators.access import Count
from nwqlib.problems.records import Accuracy


class ObservableEstimateSpec(Record):
    """The finite real Pauli sum whose expectation a provider estimates, in its original physical units.

    An `ObservationSpec` of kind `"estimated_observable"` carries it as
    `estimate`. The provider's answer is an `EstimateValue`, and its
    `estimate_id` is this record's content hash. `labels` and `coefficients`
    give the weighted operator, including identity terms.
    `precision` is a requested standard-error target in the same coefficient
    units, not a bound on physical error or provider cost.

    Attributes:
        observable_id: Content hash that identifies the original physical
            observable.
        labels: Distinct Pauli labels of equal width over I, X, Y and Z,
            including identity contributions.
        coefficients: Finite real weights in the original observable units,
            in the order of `labels`.
        precision: Requested provider standard-error target in the units of
            `coefficients`, not total physical error.
    """

    observable_id: ContentID
    labels: tuple[Text, ...]
    coefficients: tuple[Real, ...]
    precision: Annotated[Real, Field(gt=0)]

    @model_validator(mode="after")
    def _observable(self):
        if (not self.labels or len(self.labels) != len(self.coefficients)
                or len(set(self.labels)) != len(self.labels)
                or len({len(label) for label in self.labels}) != 1
                or any(set(label) - set("IXYZ") for label in self.labels)):
            raise ValueError("estimated observable requires matching distinct finite real Pauli terms")
        return self


@dataclass(frozen=True)
class ReducerOutput:
    """One output component of a registered reduction applied to a saved simulator state during data collection.

    ``shape`` is the component's array shape, whose product is its number of
    logical output values.
    """

    dtype: Literal["float64", "int64", "complex128"]
    shape: tuple[int, ...]

    def __post_init__(self):
        if (self.dtype not in ("float64", "int64", "complex128") or type(self.shape) is not tuple
                or any(type(size) is not int or size < 0 for size in self.shape)):
            raise ValueError("reducer output needs a float64, int64 or complex128 dtype and a nonnegative integer "
                             "shape")

    @property
    def items(self):
        """Number of logical output values, the product of ``shape``."""
        return prod(self.shape)


@dataclass(frozen=True)
class Reducer:
    """A registered reduction, which turns a saved simulator state into output values at a trajectory point.

    An `ObservationPoint` of kind `"reduction"` names it by `reducer`.
    ``registered_reducer(name)`` returns this entry. The registry supplies
    the validated output shapes and dtypes, the execution and, optionally,
    the work and workspace of one reduction. A reducer name without a
    registered shape fails when the point's output shape is resolved,
    before any backend work.

    A user reducer is added to ``READOUT_REDUCERS`` directly, under a name
    that no built-in reducer uses. A built-in reducer registers itself in
    ``READOUT_REDUCERS`` when its module is imported. That module is listed
    in ``BUILTIN_REDUCER_MODULES``, so that ``registered_reducer`` resolves
    its name in a process that has not imported it.

    The functions a reducer registers are:

    - ``shape(parameters)``: the output components, each with its dtype and
      shape. Before data collection, the Run sets aside an upper bound on the
      JSON bytes needed to store each component.
    - ``work(parameters, width)``, optional: the classical work of one
      reduction of a saved state of ``width`` qubits, as a nonnegative
      integer in the unit that the calling Method's work allowance counts.
      ``admit_reductions`` calls it only when the calling Method gives a
      finite work allowance. It then rejects a schedule whose summed
      registered work exceeds the allowance, before the circuits run, and
      a reducer that registers no work. The allowance is specific to the
      calling Method.
    - ``workspace(parameters, width)``, optional: the bytes of the main
      arrays that one reduction of a saved state of ``width`` qubits
      allocates besides that state. Before the backend circuit is prepared,
      the shared trajectory check counts the largest of these workspaces,
      together with the saves the simulator keeps, against the Run's
      ``simulator_memory_mb``.
    - ``execute(state, parameters, bindings)``: the reduction itself. It
      receives the read-only complex128 simulator state saved at its point
      (qubit zero least significant), the validated read-only parameter
      mapping and the experiment's immutable argument bindings. It returns
      one array per registered component with that component's dtype and
      shape (``execute_reduction`` checks them). The saved outputs are
      stored with these bindings in the `ObservationChunk` of their point.

    A reducer registered with ``receives_context=True`` is also called with
    the keyword ``context``, a read-only ``ReductionContext`` of the
    preparation record that produced the state. The reducer can then check
    that record's probability window, exclusions and qualified state error
    while the data are collected, before its outputs are saved.

    For a reducer registered ``phase_invariant``, the context's
    ``state_error`` is the modulo-phase budget. For any other reducer it is
    unavailable, and the context gives the reason. For both,
    ``modulo_phase_state_error`` carries the modulo-phase budget (see
    [`ReductionContext`][nwqlib.core.planning.ReductionContext]).

    `phase_invariant`. It is set at registration and read from the registry
    (``registered_reducer(name).phase_invariant``). It declares whether an
    intermediate reduction point of this reducer may be evaluated without a
    record of the saved state's global phase at that point, and whether its
    context carries the modulo-phase budget as its ``state_error`` (see
    ``ReductionContext``).

    Attributes:
        shape: Function of the validated parameter mapping that returns the
            output components as a nonempty tuple of ``ReducerOutput``. It
            describes the saved output only. The reduction's workspace is
            registered by ``workspace``.
        work: Registered work function, or None when the reducer registers
            no work.
        workspace: Registered workspace function, or None when the reducer
            registers no workspace.
        execute: Registered execution function, or None when no execution is
            registered. A reducer is executable when its execution function
            is registered.
        phase_invariant: True when the reducer's outputs are unchanged when
            the saved state is multiplied by one common global phase, and
            False otherwise, the default. See `phase_invariant` above.
        receives_context: True when ``execute`` takes the keyword
            ``context``. With False, the default, ``execute`` is called with
            the three positional arguments only.
        state_error_resolutions: Labels in the preparation record's
            ``probability_window_exclusions`` whose effects are bounded by
            this reducer's own output arithmetic. When the execution
            interface builds the ``ReductionContext``, it passes them to the
            ``saved_state_error`` method of the preparation record that
            produced the state. The default resolves no labels.
    """

    shape: Callable[[Mapping[str, Any]], tuple[ReducerOutput, ...]]
    work: Callable[[Mapping[str, Any], int], int] | None = None
    workspace: Callable[[Mapping[str, Any], int], int] | None = None
    execute: Callable[..., tuple] | None = None
    phase_invariant: bool = False
    receives_context: bool = False
    state_error_resolutions: tuple[str, ...] = ()

    def __post_init__(self):
        if type(self.phase_invariant) is not bool or type(self.receives_context) is not bool:
            raise ValueError("a reducer declares phase_invariant and receives_context as booleans")
        if (type(self.state_error_resolutions) is not tuple
                or any(type(label) is not str or not label
                       for label in self.state_error_resolutions)):
            raise ValueError("state-error resolutions must be a tuple of nonempty labels")
        if any(function is not None and not callable(function)
               for function in (self.work, self.workspace, self.execute)):
            raise ValueError("a reducer registers callable work, workspace and execution functions or None")

    @property
    def executable(self):
        """Whether the execution function is registered."""
        return self.execute is not None


@dataclass(frozen=True)
class ReductionContext:
    """What a reduction of a saved state knows about the preparation that produced the state.

    A reducer registered with `receives_context=True` receives it as the
    keyword `context` when it runs. Its fields are read-only values of the
    preparation record ([`PreparedArtifact`][nwqlib.execution.PreparedArtifact])
    that produced the saved state.

    For outputs declared invariant under a common global phase, a saved-state
    reduction receives the backend's state-error estimate modulo that phase
    when its assumptions are satisfied. This estimate includes the finite
    multiplication and modulus error of the classical phase correction.

    For phase-sensitive outputs, ``state_error`` is unavailable and
    ``state_error_reason`` explains why. The separately supplied
    ``modulo_phase_state_error`` can still be used for projected masses,
    which are phase invariant even when other diagnostics of the same
    reducer depend on phase.

    If the backend estimate is unavailable, the projected mass checks
    instead use ``probability_window``, already propagated through the
    classical phase correction, and keep the original
    ``probability_window_exclusions`` visible. This window is the acceptance
    tolerance for those mass checks and does not replace the missing
    state-error estimate.

    The preparation record's state error (`PreparedArtifact.state_error`)
    bounds the computed state only up to one common global phase. It does
    not bound these quantities:

    - the exact prefix phase
    - the summation that accumulates the prefix phase
    - the subtraction that forms the correction angle
    - an amplitude defined with its phase

    Adding a classical term to the state error gives no finite estimate for
    such a quantity.

    A saved state used by both a phase-sensitive and a phase-invariant
    reducer is corrected once. Both reducers see the same array and the same
    classical error bound of the preparation record
    (`PreparedArtifact.statevector_roundoff`). The phase-invariant reducer
    therefore includes the error of the phase product, even though its own
    registration did not request the phase correction.

    `state_error`. It is also `None` when an assumption of the backend
    estimate remains unavailable. A reducer uses its probability window when
    this value is unavailable, and the original exclusions stay available in
    `probability_window_exclusions`.

    `modulo_phase_state_error`. A phase-sensitive reducer may use it only
    for outputs shown separately to be phase invariant, as the projected
    mass checks do.

    Attributes:
        prepared_id: Content hash of the preparation record that produced
            the saved state.
        probability_window: The preparation record's
            `saved_state_probability_window`, its probability window
            propagated through the classical correction of the saved state, or
            `None` when that correction was not assessed. A `None` value gives
            no finite budget for a mass check. The window does not bound a
            classical contraction of the saved state, which has its own
            accumulated error.
        probability_window_exclusions: The preparation record's
            `probability_window_exclusions`, the operations, readout path,
            simulator version or non-default compiler optimization level
            whose effect the window does not bound. It is empty when the
            whole execution lies inside the window, and `None` when not
            assessed.
        state_error: The state error bound that matches the reducer's
            declared phase behavior. Its value depends on that declaration:

            - For a reducer registered `phase_invariant`, it is
              `modulo_phase_state_error`.
            - For any other reducer, it is `None`, since a bound defined
              with the phase is unavailable.

            See `state_error` above.
        state_error_reason: Why `state_error` is `None`. For a reducer that
            is not registered phase invariant, it is the reason a bound
            defined with the phase is unavailable. Otherwise it is the
            preparation record's backend or classical reason. It is `None`
            when `state_error` is available.
        modulo_phase_state_error: The preparation record's
            `saved_state_error` after resolving the labels that the reducer
            declares, a distance modulo one common global phase that includes
            the error of the classical phase product, or `None` when an
            assumption of the backend estimate or the classical assessment is
            unavailable. See `modulo_phase_state_error` above.
    """

    prepared_id: str
    probability_window: float | None
    probability_window_exclusions: tuple[str, ...] | None
    state_error: float | None = None
    state_error_reason: str | None = None
    modulo_phase_state_error: float | None = None


READOUT_REDUCERS: dict[str, Reducer] = {}
"""The registered reductions of saved states, by name.

A reduction built into NWQLib registers itself here when its module is
imported. Add your own reducer directly, under a name that no built-in reducer
uses, because importing a module of `BUILTIN_REDUCER_MODULES`, which any
lookup of an unknown name does, replaces a user reducer registered under a
built-in name.
Look a name up with
[`registered_reducer`][nwqlib.core.planning.registered_reducer], which also
finds built-in reducers whose module the process has not imported yet. [Add a
Method](../algorithm_protocol.md) describes reducer registration.
"""

BUILTIN_REDUCER_MODULES: tuple[str, ...] = (
    "nwqlib._quantum_readout",
    "nwqlib.algorithms.gcim.pair_reducer",
)
"""The modules of the reductions built into NWQLib.

[`registered_reducer`][nwqlib.core.planning.registered_reducer] imports them
on a lookup miss, so that a reducer named in a saved record is found in a
process that has not imported its module.
"""
# A later built-in reducer adds its module here. A listed module imports with
# the base dependencies alone, since any failed import would replace every
# unknown-name refusal with that ImportError, and it looks up no reducer while
# it is being imported, since that lookup would see the module partially
# initialized.


def registered_reducer(name):
    """Return the reducer registered under `name`, or `None` when there is none.

    When `name` is not registered, each module of `BUILTIN_REDUCER_MODULES`
    is imported and `READOUT_REDUCERS` is read again. An already imported
    module is not imported again. A module registers its reducers once, at
    import.

    Args:
        name (str): The reducer's registered name.

    Returns:
        reducer (Reducer | None): The registered reducer, with its shape,
            work and execution functions.
    """
    reducer = READOUT_REDUCERS.get(name)
    if reducer is None:
        from importlib import import_module

        for module in BUILTIN_REDUCER_MODULES:
            import_module(module)
        reducer = READOUT_REDUCERS.get(name)
    return reducer


def reducer_outputs(name, parameters):
    """Resolve a registered reducer's output components from its validated parameters.

    An unknown reducer, a shape function that fails, or a result that is not
    a nonempty tuple of ``ReducerOutput`` is rejected before any backend
    work, so an unresolved output shape is never counted as zero.
    """
    reducer = registered_reducer(name)
    if reducer is None:
        raise ValueError(
            f"reduction {name!r} has no registered output shape in this process; unknown reducers are "
            "refused before native work. An extension Method registers its reducers when its module is "
            "imported, so load a saved Result that uses one with load_result(path, method=...)")
    try:
        outputs = reducer.shape(MappingProxyType(json.loads(parameters)))
    except Exception as error:
        raise ValueError(f"reduction {name!r} could not resolve its output shape: {error}") from error
    if type(outputs) is not tuple or not outputs or any(type(item) is not ReducerOutput for item in outputs):
        raise ValueError(f"reduction {name!r} must resolve a nonempty tuple of ReducerOutput")
    return outputs


def admit_reductions(observation, *, width, allowance):
    """Check a trajectory's reductions before the circuits run and return their registered classical work.

    Each reduction point needs a registered reducer whose output shape
    resolves for its parameters and that has an execution function.
    ``allowance`` is the calling Method's remaining work allowance, taken
    from the Method's own work record, or None for no limit. With a finite
    allowance, the work of the schedule is the sum of ``work(parameters,
    width)`` over its reduction points, checked against it point by point,
    and a reducer that registers no work is rejected. With None no work is
    computed and 0 is returned. Nothing here runs a reduction.
    """
    total = 0
    for point in observation.positions:
        if point.kind != "reduction":
            continue
        # Resolving the shape refuses an unknown reducer or a failing shape
        # function before the registry lookup below can return None.
        reducer_outputs(point.reducer, point.parameters)
        reducer = registered_reducer(point.reducer)
        if not reducer.executable:
            raise ValueError(f"reduction {point.reducer!r} has no registered execution")
        if allowance is None:
            continue
        if reducer.work is None:
            raise ValueError(f"reduction {point.reducer!r} at point {point.id!r} registers no work, so the calling "
                             f"Method's work allowance {allowance} cannot be checked. Refused before acquisition")
        work = reducer.work(MappingProxyType(json.loads(point.parameters)), width)
        if type(work) is not int or work < 0:
            raise ValueError(f"reduction {point.reducer!r} must register a nonnegative integer work")
        total += work
        if total > allowance:
            raise ValueError(f"reductions through point {point.id!r} register {total} work units, more than the "
                             f"remaining allowance {allowance} of the calling Method; refused before acquisition")
    return total


def execute_reduction(point, state, *, bindings, context=None):
    """Run the registered reduction of ``point`` once on the state saved at that point.

    ``context`` is the ``ReductionContext`` of the preparation record that
    produced the state. A reducer registered with ``receives_context``
    receives it as the keyword ``context``, and the call raises an error
    without one. Any other reducer is called with the state, parameters and
    bindings only.

    The state can be shared with other points at the same boundary, so the
    reducer receives a view whose own array and every array it is based on
    are read-only, and no copy of the state is made. The reducer therefore
    cannot write the state through that view or re-enable writing on it. A
    registered reducer must not change the writability of the arrays its
    view is based on. The returned arrays must match the registered
    components' dtypes and shapes. Each is returned read-only.
    """
    import numpy as np

    outputs = reducer_outputs(point.reducer, point.parameters)
    owner = base = np.asarray(state)
    while isinstance(base, np.ndarray):
        base.flags.writeable = False
        base = base.base
    reducer = registered_reducer(point.reducer)
    extra = {}
    if reducer.receives_context:
        if not isinstance(context, ReductionContext):
            raise ValueError(f"reduction {point.reducer!r} needs the ReductionContext of its producing receipt")
        extra["context"] = context
    result = reducer.execute(owner.view(), MappingProxyType(json.loads(point.parameters)), bindings, **extra)
    if type(result) is not tuple or len(result) != len(outputs):
        raise ValueError(f"reduction {point.reducer!r} returned another number of components than it registered")
    arrays = []
    for array, output in zip(result, outputs, strict=True):
        array = np.array(array, copy=True)
        if array.dtype != np.dtype(output.dtype) or array.shape != output.shape:
            raise ValueError(f"reduction {point.reducer!r} returned a component differing from its registered "
                             "dtype and shape")
        array.flags.writeable = False
        arrays.append(array)
    return tuple(arrays)


class ReadoutView(Record):
    """Optional reference to the coherent readout tail that the Plan chose, and to its wire mapping.

    Its inverse restores, in exact arithmetic, the state from which the
    evolution continues. The preparation record counts every executed
    forward and inverse operation.

    Attributes:
        tail: Definition ID of the coherent readout tail.
        inverse: Definition ID of the exact inverse of that tail, which
            reverses the tail's operation sequence and takes the adjoint of
            each operation.
        wires: Bound logical wires of the tail, in the tail's own port order.
    """

    tail: Text
    inverse: Text
    wires: tuple[Count, ...]

    @model_validator(mode="after")
    def _mapping(self):
        if not self.wires or len(set(self.wires)) != len(self.wires):
            raise ValueError("a readout view needs its inverse and a nonempty distinct wire mapping")
        return self


class ObservationPoint(Record):
    """One readout point of an exact trajectory: where the state is read and what is returned.

    The `positions` of an `ObservationSpec` of kind `"trajectory"` hold the
    points in order. A point reads the state of the coherent circuit body at
    one boundary, optionally through a readout view (a basis change applied
    for the readout and then undone). The readout kind of a point, with the
    fields it uses, is one of these:

    - ``pauli_expectation``, with ``labels``
    - ``probabilities``, with ``qubits``
    - ``amplitudes``, with its ``AmplitudeReadout`` output declaration. The
      kind name alone does not determine its dimension, frame, masses or
      output bytes.
    - ``reduction``, with a registered ``reducer`` name and its
      ``parameters``

    Attributes:
        id: Point ID, unique within its trajectory.
        position: Default `None`, which means the end of the body. Number of
            bound logical operations before the readout point. Zero reads
            the initial state, and the body length reads the final state. The
            end is resolved before the circuit is prepared. Building the
            circuit keeps this boundary when it expands operations, and
            inserts readout views there on backends that run them.
        kind: `"pauli_expectation"`, `"probabilities"`, `"amplitudes"` or
            `"reduction"`.
        labels: Ordered Pauli labels for this point, with one character per
            logical qubit and qubit zero rightmost. Labels are distinct within
            a point. The same label at another point denotes another returned
            value.
        qubits: Ordered logical qubits of this point's probability marginal,
            least significant first in each returned outcome. A reversible
            view acts before the marginal is saved and is undone before the
            evolution continues.
        amplitudes: The `AmplitudeReadout` declaration of an amplitude point.
        reducer: Registered reducer name of a reduction point (`Reducer`).
        parameters: Reducer parameters as a JSON object in canonical text,
            with sorted keys and no spaces. A mapping is accepted and
            converted. Other kinds keep ``{}``.
        view: Default `None`. The point's `ReadoutView`: the circuit
            definitions of its basis change and of the exact inverse, and the
            logical wires they act on. Its inverse restores, in exact
            arithmetic, the state from which the evolution continues. The
            preparation record counts every executed forward and inverse
            operation.
    """

    id: Text
    position: Count | None = None
    kind: Literal["pauli_expectation", "probabilities", "amplitudes", "reduction"]
    labels: tuple[Text, ...] = ()
    qubits: tuple[Count, ...] = ()
    amplitudes: AmplitudeReadout | None = None
    reducer: Text | None = None
    parameters: str = "{}"
    view: ReadoutView | None = None

    @field_validator("parameters", mode="before")
    @classmethod
    def _parameters(cls, value):
        """Accept a JSON object and write it as canonical sorted-key compact text, so that its content hash is deterministic."""
        if isinstance(value, Mapping):
            value = dict(value)
        else:
            value = json.loads(value)
        if type(value) is not dict:
            raise ValueError("reducer parameters must be a JSON object")
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)

    @model_validator(mode="after")
    def _point(self):
        """Accept only the detail fields that the point's readout kind uses.

        Pauli labels are nonempty, distinct and use IXYZ. A probability
        marginal names at least one wire (``q_k >= 1``), each once. An
        amplitude point carries its declaration, and a reduction names its
        reducer.
        """
        reduction = self.reducer is not None or self.parameters != "{}"
        if self.kind == "pauli_expectation":
            if (not self.labels or len(set(self.labels)) != len(self.labels) or self.qubits
                    or self.amplitudes is not None or reduction):
                raise ValueError("a Pauli point requires distinct labels and no marginal, amplitude or reducer")
            if any(set(label) - set("IXYZ") for label in self.labels):
                raise ValueError("Pauli labels use IXYZ")
        elif self.kind == "probabilities":
            if (not self.qubits or len(set(self.qubits)) != len(self.qubits) or self.labels
                    or self.amplitudes is not None or reduction):
                raise ValueError("a probability point requires distinct marginal qubits (q_k >= 1) "
                                 "and no labels, amplitude or reducer")
        elif self.kind == "amplitudes":
            if self.amplitudes is None or self.labels or self.qubits or reduction:
                raise ValueError("an amplitude point requires its declaration and no labels, marginal or reducer")
        elif self.reducer is None or self.labels or self.qubits or self.amplitudes is not None:
            raise ValueError("a reduction point requires a reducer name and no labels, marginal or amplitude")
        return self


def point_items(point, *, width=None, max_items=None, max_items_source=None):
    """Return the number of logical items ``L_k`` one trajectory point produces.

    The bytes set aside for the JSON of Pauli values, the probability-array
    bytes set aside at eight bytes per outcome and the amplitude capacity
    check at 16 bytes per complex128 value all use this item count per point.
    By NWQLib's counting rule, for one declared trajectory,
    ``N_items = sum_k L_k``. A Pauli point contributes its number of distinct
    requested labels. A probability marginal on ``q_k`` chosen wires
    contributes ``2**q_k`` logical outcomes regardless of how many entries
    its sparse form eventually stores. An amplitude point contributes the
    dimension of its output declaration. A reduction contributes the output
    cardinality computed by its registered shape function from the validated
    parameters. Two distinct views at one boundary contribute both payloads.
    Positions are neither repetitions nor shots.

    For a marginal on ``q_k`` chosen wires and nonnegative remaining item
    capacity ``M_items``, the point is rejected when
    ``q_k >= max(1, M_items.bit_length())`` before forming ``1 << q_k``.
    The nonempty-marginal domain requires ``q_k >= 1``.

    Args:
        point: The ObservationPoint.
        width: Total logical quantum width, or None when unresolved. A
            resolved width checks full-width labels, marginal and view wires
            and the amplitude declaration.
        max_items: Remaining item capacity, or None for no capacity check.
        max_items_source: Optional clause naming where ``max_items`` comes from.
    """
    source = "" if max_items_source is None else f", {max_items_source}"
    if width is not None:
        if any(len(label) != width for label in point.labels):
            raise ValueError("Pauli labels must match the entire logical circuit width")
        if any(qubit >= width for qubit in point.qubits):
            raise ValueError("probability qubits must belong to the circuit")
        if point.view is not None and any(wire >= width for wire in point.view.wires):
            raise ValueError("readout view wires must belong to the circuit")
    if point.kind == "pauli_expectation":
        items = len(point.labels)
    elif point.kind == "probabilities":
        # 2**bit_length(m) > m, so q >= max(1, bit_length(m)) implies 2**q > m.
        if max_items is not None and len(point.qubits) >= max(1, max_items.bit_length()):
            raise ValueError(f"trajectory point {point.id!r}: a probability marginal on {len(point.qubits)} qubits "
                             f"has 2**{len(point.qubits)} entries, more than max_items={max_items}{source}")
        items = 1 << len(point.qubits)
    elif point.kind == "amplitudes":
        if width is not None and point.amplitudes.width != width:
            raise ValueError("amplitude declaration must match the unmeasured logical layout")
        items = point.amplitudes.output.basis.dimension
    else:
        items = sum(output.items for output in reducer_outputs(point.reducer, point.parameters))
    if max_items is not None and items > max_items:
        raise ValueError(f"trajectory point {point.id!r} can have {items} items, more than max_items={max_items}{source}")
    return items


class ReadoutDetails(Record):
    """The readout fields that a Method declares besides the readout kind and shots.

    An experiment of a `MeasurementBatch` of the
    [Program](../glossary.md#program) holds it as `readout`, because the
    batch fixes the readout kind and the number of repetitions. `ObservationSpec`, the
    readout of a direct experiment, adds `kind` and `shots` to these fields.

    The fields ``position``, ``labels`` and ``qubits`` describe a readout at
    one endpoint, the one-point case of a trajectory. Only the
    ``trajectory`` kind sets ``positions``, and it leaves the one-endpoint
    fields empty, so a Plan never declares two competing schedules.

    `population`. An exact readout is computed without shot sampling,
    subject to numerical rounding. The value `"native_conditioned"` marks a
    preceding measurement or reset that can condition the simulator state
    from which the readout is computed. It is accepted only for Pauli
    expectation and probability readouts. Every other readout kind,
    including sampled counts, uses `"unconditional"`.

    Attributes:
        amplitudes: Default `None`. The amplitude output of an amplitude
            readout (`AmplitudeReadout`).
        estimate: Default `None`. The weighted Pauli sum whose expectation a
            provider estimates (`ObservableEstimateSpec`).
        position: Default `None`, which means the end of the body. Number of
            bound logical operations before the readout point. Zero reads
            the initial state, and the body length reads the final state. The
            end is resolved before the circuit is prepared. Building the
            circuit keeps this boundary when it expands operations, and
            inserts readout views there on backends that run them.
        labels: Default `()`. Pauli or `host_scalars` labels, in the order of
            the returned values.
        qubits: Default `()`. Measured or marginal qubit positions, least
            significant first.
        population: Default `"unconditional"`. The declared conditioning
            of an exact readout, `"unconditional"` or `"native_conditioned"`.
            See `population` above.
        padding: Default
            `"no padding; all returned bit patterns belong to the declared registers"`.
            Text that describes any padding and which returned coordinates
            belong to the system.
        positions: Default `()`. The points (`ObservationPoint`) of a
            trajectory, in order. Each point names a boundary in the planned
            coherent body, its readout kind and its ordered labels or
            marginal qubits, and may name a readout view. The points share
            one preparation and measurement, and their order and payload
            sizes are part of the Plan.
    """

    amplitudes: AmplitudeReadout | None = None
    estimate: ObservableEstimateSpec | None = None
    position: Count | None = None
    labels: tuple[Text, ...] = ()
    qubits: tuple[Count, ...] = ()
    population: Literal["unconditional", "native_conditioned"] = "unconditional"
    padding: Text = "no padding; all returned bit patterns belong to the declared registers"
    positions: tuple[ObservationPoint, ...] = ()
    __slots__ = ("_point_index",)

    @model_validator(mode="after")
    def _schedule(self):
        """Accept one ordered schedule of points, with unique point IDs and nondecreasing boundaries.

        The end-position shorthand (None) resolves to the body length, the
        largest boundary, so a point with an explicit boundary cannot follow it.
        """
        if not self.positions:
            return self
        if len({point.id for point in self.positions}) != len(self.positions):
            raise ValueError("trajectory point IDs must be unique")
        previous = 0
        for point in self.positions:
            if point.position is not None and (previous is None or point.position < previous):
                raise ValueError("trajectory boundaries must be nondecreasing; an explicit boundary cannot "
                                 "follow the end shorthand")
            previous = point.position
        if (self.position is not None or self.labels or self.qubits or self.amplitudes is not None
                or self.estimate is not None):
            raise ValueError("a trajectory schedule and a one-endpoint readout declaration cannot both be populated")
        return self

    def boundaries(self, body_length):
        """Resolve every point's boundary against the body length.

        Requires ``0 <= position <= body_length`` for each point and resolves
        the end-position shorthand to ``body_length``. Resolution happens
        before the circuit is built.
        """
        if type(body_length) is not int or body_length < 0:
            raise ValueError("body length must be a nonnegative integer")
        resolved = tuple(body_length if point.position is None else point.position for point in self.positions)
        if any(boundary > body_length for boundary in resolved):
            raise ValueError(f"a trajectory point lies beyond the selected body of {body_length} operations")
        return resolved

    def point(self, point_id):
        """Return the declared point with this ID."""
        return self.positions[self.point_index(point_id)]

    def point_index(self, point_id):
        """Return the schedule position of the point with this ID.

        The ID-to-position map is built on the first call, in one pass, and
        kept in an attribute that equality, the content hash and
        serialization do not see, so matching the `ObservationChunk` records
        of K points to one declaration takes O(K) lookups.
        """
        try:
            index = object.__getattribute__(self, "_point_index")
        except AttributeError:
            index = {point.id: position for position, point in enumerate(self.positions)}
            object.__setattr__(self, "_point_index", index)
        try:
            return index[point_id]
        except (KeyError, TypeError):
            raise ValueError(f"trajectory declares no point {point_id!r}") from None


class ObservationSpec(ReadoutDetails):
    """The readout of one experiment: what is measured and with how many shots.

    The planning step of a [Method](../glossary.md#method) builds it with
    keyword arguments, for example
    `ObservationSpec(kind="counts", shots=1000)`, as [Run your own
    circuit](../own_circuit.md) shows. `kind` is required. The other fields
    below have defaults. Bit and qubit positions count from the least
    significant. Each kind accepts only the fields it uses:

    - `counts`: `1 <= shots <= 2**63 - 1` (the int64 count range), no
      labels, qubits or position, and the unconditional population. The
      Program's classical bits fix the measured bits.
    - `probabilities`: distinct qubits for the marginal, with no labels,
      shots or position.
    - `pauli_expectation`: distinct Pauli labels over I, X, Y and Z and an
      optional position, with no qubits or shots.
    - `host_scalars`: distinct labels naming the statistics, with no qubits,
      shots or position, and the unconditional population.
    - `amplitudes`: an `amplitudes` declaration, with no labels, qubits,
      shots or position, on the unconditional final state.
    - `estimated_observable`: an `estimate`, with no amplitudes, labels,
      qubits, shots or position, on the unconditional final state.
    - `trajectory`: at least one point in `positions`, zero shots and the
      unconditional population, with the single-readout fields empty. A
      trajectory request with no points is algebraic work without a
      measurement, so it declares no experiment.

    Only a trajectory has `positions`. Pauli expectations are read before
    the logical instruction at `position`, and a `position` of `None` means
    the end. Counts use the Program's measurements in the computational
    basis. Probability marginals are read after the final measurements are
    removed. No full state is saved.

    An exact `trajectory` declares readouts that do not disturb one coherent
    evolution, at several points of it. Its shot count is zero. Each result
    is kept with its point ID and its label or outcome. The saved values are
    reductions of the simulator state at those points. The readouts of a
    trajectory are deterministic. Because its shot count is zero, a
    trajectory does not allow measurement-conditioned, reset, postselected,
    noisy or outcome-dependent evolution.

    Sampled readouts describe the Program's measurements and use their
    declared positive shot counts. `host_scalars`, amplitude, sampled and
    provider-estimate readouts keep their own meanings.

    Readout requests are combined only when they have the same body,
    position, readout view (a basis change applied for the readout and then
    undone), readout kind and population. Two requests share one saved value
    only when they also name the same label, outcome or amplitude
    declaration, or the same reducer with the same parameters.

    A union of distinct requested labels still holds one item per distinct
    label. When a value is shared, every association of a point with its
    result is kept. The limit check counts the items of every declared
    point, `N_items = sum_k L_k` with `L_k` the number of items of point k.

    `population`. An exact readout is computed without shot sampling,
    subject to numerical rounding. The value `"native_conditioned"` marks a
    preceding measurement or reset that can condition the simulator state
    from which the readout is computed. It is accepted only for Pauli
    expectation and probability readouts. Every other readout kind,
    including sampled counts, uses `"unconditional"`.

    Attributes:
        kind: Required. `"pauli_expectation"`, `"counts"`,
            `"probabilities"`, `"host_scalars"`, `"amplitudes"`,
            `"estimated_observable"` or `"trajectory"`.
        shots: Default `0`. Positive number of shots for `counts`, and zero
            for the readouts without a prescribed number of shots, including
            a trajectory.
        amplitudes: Default `None`. The amplitude output of the
            `amplitudes` kind (`AmplitudeReadout`).
        estimate: Default `None`. The weighted Pauli sum whose expectation a
            provider estimates, for the `estimated_observable` kind
            (`ObservableEstimateSpec`).
        position: Default `None`, which means the end of the body. Number of
            bound logical operations before the readout point. Zero reads
            the initial state, and the body length reads the final state. The
            end is resolved before the circuit is prepared. Building the
            circuit keeps this boundary when it expands operations, and
            inserts readout views there on backends that run them.
        labels: Default `()`. Pauli or `host_scalars` labels, in the order of
            the returned values.
        qubits: Default `()`. Measured or marginal qubit positions, least
            significant first.
        population: Default `"unconditional"`. The declared conditioning
            of an exact readout, `"unconditional"` or `"native_conditioned"`.
            See `population` above.
        padding: Default
            `"no padding; all returned bit patterns belong to the declared registers"`.
            Text that describes any padding and which returned coordinates
            belong to the system.
        positions: Default `()`. The points of a trajectory, in order. Each
            point names a boundary in the planned coherent body, its readout
            kind and its ordered labels or marginal qubits, and may name a
            readout view. The points share one preparation and measurement,
            and their order and payload sizes are part of the Plan.

    Raises:
        ValueError: If a field is given that the kind does not use, a field
            the kind needs is missing, trajectory point IDs repeat, or the
            point boundaries decrease.
    """

    kind: Literal["pauli_expectation", "counts", "probabilities", "host_scalars", "amplitudes", "estimated_observable",
                  "trajectory"]
    shots: Count = 0

    @model_validator(mode="after")
    def _readout(self):
        """Accept only the detail fields that each readout kind uses.

        The class docstring lists the fields of each kind. The count range
        ``1 <= shots <= 2**63 - 1`` is ``_validation.MAX_COUNT``.
        """
        if self.kind == "trajectory":
            if not self.positions:
                raise ValueError("a trajectory needs at least one observation point; an empty request is "
                                 "algebraic work with no acquisition")
            if self.shots:
                raise ValueError("a trajectory has zero raw shots")
            if self.population != "unconditional":
                raise ValueError("a trajectory requires deterministic coherent evolution "
                                 "without preceding measurements or resets")
            return self
        if self.positions:
            raise ValueError("observation points belong only to trajectory readout")
        if self.kind == "estimated_observable":
            if (self.estimate is None or self.amplitudes is not None or self.labels or self.qubits or self.shots
                    or self.position is not None or self.population != "unconditional"):
                raise ValueError("estimated observable requires its weighted operator/precision and unconditional final state")
            return self
        if self.estimate is not None:
            raise ValueError("weighted estimate declaration belongs only to estimated-observable readout")
        if self.kind == "amplitudes":
            if self.amplitudes is None or self.labels or self.qubits or self.shots or self.position is not None or self.population != "unconditional":
                raise ValueError("amplitudes require their explicit declaration and unconditional trajectory")
            return self
        if self.amplitudes is not None:
            raise ValueError("amplitude declaration belongs only to amplitude readout")
        if self.kind == "host_scalars":
            if (not self.labels or len(set(self.labels)) != len(self.labels) or self.qubits
                    or self.shots or self.position is not None or self.population != "unconditional"):
                raise ValueError("host scalars require distinct physical statistics, without quantum readout")
        elif self.kind == "pauli_expectation":
            if not self.labels or len(set(self.labels)) != len(self.labels) or self.qubits or self.shots:
                raise ValueError("Pauli readout requires distinct labels and no shots/qubit marginal")
            if any(set(label) - set("IXYZ") for label in self.labels):
                raise ValueError("Pauli labels use IXYZ")
        elif self.labels or self.position is not None:
            raise ValueError("instruction position and labels belong to Pauli readout")
        elif self.kind == "counts":
            if not 1 <= self.shots <= MAX_COUNT or self.qubits or self.population != "unconditional":
                raise ValueError(
                    f"counts require 1 <= shots <= {MAX_COUNT}, "
                    "the unconditional population, and the Program's classical layout"
                )
        elif not self.qubits or len(set(self.qubits)) != len(self.qubits) or self.shots:
            raise ValueError("probabilities require distinct qubits and no shots")
        return self

    def point_observation(self, point_id):
        """Return the single-point readout of the trajectory point `point_id`.

        Pauli, probability and amplitude points map to the readout kinds of
        the same name, so their saved values keep those kinds' records and
        checks. A reduction point's readout is the single-point trajectory of
        that point, and its saved values are `ReducedValues` records.

        Args:
            point_id (str): ID of a point in `positions`.

        Returns:
            readout (ObservationSpec): The point's readout.

        Raises:
            ValueError: If the trajectory has no such point.
        """
        return ObservationSpec(**self.point_readout_fields(self.point(point_id)))

    def point_observations(self):
        """Return the single-point readout of every point, by point ID, in one pass over the points.

        Returns:
            readouts (dict[str, ObservationSpec]): Each point's readout, as
                `point_observation` gives it.
        """
        return {point.id: ObservationSpec(**self.point_readout_fields(point)) for point in self.positions}

    @classmethod
    def point_readout_fields(cls, point):
        """Return the fields of one point's single-point readout, without building an ObservationSpec.

        `point_observation` builds its readout from these fields, so a byte
        bound of the stored readout can be computed from the same fields
        without building it. It takes the point object itself, so no ID
        lookup is needed.

        Pauli, probability and amplitude points take their kind, labels,
        qubits, amplitude declaration and the unconditional population. A
        Pauli point also takes its position. Their point ID, readout view and
        non-Pauli position stay associated only through the preparation
        record, the point ID, the boundary and the content hash of the
        trajectory.

        A reduction point's readout is the single-point trajectory of that
        entire point, so it copies the point's ID, declared position,
        reducer, parameters and readout view.

        Every other field keeps its default.

        Args:
            point (ObservationPoint): A point of a trajectory.

        Returns:
            fields (dict): Keyword arguments of `ObservationSpec`.
        """
        fields = {name: field.default for name, field in cls.model_fields.items() if name != "kind"}
        if point.kind == "reduction":
            fields.update(kind="trajectory", positions=(point,), population="unconditional")
            return fields
        fields.update(kind=point.kind, labels=point.labels, qubits=point.qubits,
                      amplitudes=point.amplitudes, population="unconditional",
                      position=point.position if point.kind == "pauli_expectation" else None)
        return fields

    def unsupported_schedule(self):
        """Describe this readout's multi-point schedule, readout views and reductions, or return `None`.

        Backends name this description when they reject a schedule they do
        not run. For a single-point readout it returns `None`.

        Returns:
            description (str | None): The description.
        """
        if self.kind != "trajectory":
            return None
        features = [f"a {len(self.positions)}-point trajectory schedule"]
        views = sum(point.view is not None for point in self.positions)
        if views:
            features.append(f"{views} readout view(s)")
        reducers = sorted({point.reducer for point in self.positions if point.kind == "reduction"})
        if reducers:
            features.append("reduction(s) " + ", ".join(map(repr, reducers)))
        return ", ".join(features)

    def reject_unsupported_schedule(self, backend):
        """Raise if `backend` cannot run this multi-point schedule, before any circuit is built or submitted.

        A backend calls it to keep its supported single-point readouts and
        reject the multi-point schedules, readout views and reductions that
        it does not run, before building or submitting a circuit. The error
        names the backend and the feature.

        Args:
            backend (str): Name of the backend, used in the error message.

        Raises:
            ValueError: If this readout is a trajectory.
        """
        feature = self.unsupported_schedule()
        if feature is not None:
            raise ValueError(f"{backend} does not execute {feature}; it executes the existing single-endpoint "
                             "readout kinds only")


def readout_shape(*, kind, details, width, classical_width, repetitions=None, max_items=None,
                  max_items_source=None):
    """Return the number of sufficient-statistic entries a readout produces (a bound for counts), or None.

    The entries are one value per estimated observable, per amplitude of
    the declared output, per host scalar label or per Pauli label, ``2**k``
    probabilities for a k-qubit marginal, and for counts the bound
    ``min(repetitions, 2**classical_width)`` on the number of distinct
    bitstrings. A trajectory produces ``N_items = sum_k L_k`` over its points
    (``point_items``), checked against the remaining capacity point by point.
    The same call checks that the detail fields agree with the layout.

    width is the total width of the circuit's quantum registers, and counts
    use the circuit's classical bit layout. This neither chooses nor prepares
    a Program, and it requires neither the positive repetitions that
    execution needs nor an instruction position.

    Args:
        kind: Readout kind, or None for a node without readout.
        details: ReadoutDetails or ObservationSpec of the readout.
        width: Total quantum width, or None when unresolved.
        classical_width: Total classical bit width, or None when unresolved.
        repetitions: Shots for counts, or None when unresolved.
        max_items: Optional limit on the entries, checked without forming ``2**k`` or ``2**classical_width``.
        max_items_source: Optional clause that the error message appends to name where
            ``max_items`` comes from, such as a Run's ``max_data_bytes``.

    Returns:
        The entry count, or None when counts lack a resolved classical width
        or repetition count, or when ``kind`` is None.
    """
    for size in (width, classical_width, repetitions, max_items):
        if size is not None and (type(size) is not int or size < 0):
            raise ValueError("width, classical_width, repetitions and max_items "
                             "must be nonnegative integers or None")
    if kind != "trajectory" and details.positions:
        raise ValueError("observation points belong only to trajectory readout")
    if (kind == "estimated_observable") != (details.estimate is not None):
        raise ValueError("estimated readout kind and weighted declaration must agree")
    if kind in {"counts", "probabilities"} and details.position is not None:
        raise ValueError("instruction position belongs only to Pauli readout")
    if kind == "trajectory":
        if not details.positions or details.position is not None or details.labels or details.qubits or details.amplitudes is not None:
            raise ValueError("a trajectory declares its nonempty point schedule and no competing one-endpoint readout")
        if classical_width or details.population != "unconditional":
            raise ValueError("a trajectory observes deterministic coherent evolution without measurement registers")
        items, remaining = 0, max_items
        for point in details.positions:
            count = point_items(point, width=width, max_items=remaining, max_items_source=max_items_source)
            items += count
            if remaining is not None:
                remaining -= count
        return items
    if kind == "estimated_observable":
        if (classical_width or details.labels or details.qubits or details.amplitudes is not None
                or details.position is not None or details.population != "unconditional"
                or width is not None and any(len(label) != width for label in details.estimate.labels)):
            raise ValueError("estimated Pauli sum must match the unmeasured logical circuit width")
        items = 1
    elif kind == "amplitudes":
        declaration = details.amplitudes
        if declaration is None or width != declaration.width or classical_width:
            raise ValueError("amplitude declaration must match the unmeasured logical layout")
        items = declaration.output.basis.dimension
    elif kind == "host_scalars":
        if width or classical_width or details.qubits or details.position is not None or details.population != "unconditional":
            raise ValueError("host readout has no quantum/classical register population")
        items = len(details.labels)
    elif kind == "pauli_expectation":
        if (not details.labels or len(set(details.labels)) != len(details.labels)
                or any(set(label) - set("IXYZ") for label in details.labels) or details.qubits):
            raise ValueError("Pauli readout requires distinct IXYZ labels without a qubit marginal")
        if width is not None and any(len(label) != width for label in details.labels):
            raise ValueError("Pauli labels must match the entire logical circuit width")
        items = len(details.labels)
    elif kind == "probabilities":
        if not details.qubits or len(set(details.qubits)) != len(details.qubits) or details.labels:
            raise ValueError("probabilities require distinct circuit qubits without Pauli labels")
        if width is not None and max(details.qubits) >= width:
            raise ValueError("probability qubits must belong to the circuit")
        # 2**bit_length(m) > m, so k >= max(1, bit_length(m)) implies 2**k > m.
        # This rejects before forming 2**k for a wide marginal.
        if max_items is not None and len(details.qubits) >= max(1, max_items.bit_length()):
            source = "" if max_items_source is None else f", {max_items_source}"
            raise ValueError(f"a probability marginal on {len(details.qubits)} qubits has 2**{len(details.qubits)} "
                             f"entries, more than max_items={max_items}{source}")
        items = 1 << len(details.qubits)
    elif kind == "counts":
        if details.labels or details.qubits or details.population != "unconditional":
            raise ValueError("counts require the actual unconditional classical layout")
        if classical_width == 0:
            raise ValueError("counts require explicit Program measurement registers")
        if classical_width is None or repetitions is None:
            return None
        # At most min(shots, 2**classical_width) distinct bitstrings. When
        # classical_width >= bit_length(shots), 2**classical_width > shots, so
        # the minimum is shots and the power is never formed.
        items = repetitions if classical_width >= repetitions.bit_length() else min(repetitions, 1 << classical_width)
    elif kind is None:
        return None
    else:
        raise ValueError("unsupported readout kind")
    if max_items is not None and items > max_items:
        source = "" if max_items_source is None else f", {max_items_source}"
        raise ValueError(f"the {kind} readout can have {items} sufficient-statistic entries, more than "
                         f"max_items={max_items}{source}")
    return items


class Experiment(Record):
    """One measurement of a Plan: a direct readout, or one setting of a measurement batch of the Program.

    The planning step of a [Method](../glossary.md#method) builds the
    experiments of its [Plan](../glossary.md#plan) with keyword arguments,
    as [Run your own circuit](../own_circuit.md) shows. `name` is required.

    For example, a direct readout is declared by
    `Experiment(name="ghz", setting="computational", observation=ObservationSpec(kind="counts", shots=shots))`.

    An experiment of a measurement batch of the
    [Program](../glossary.md#program) gives `batch`, `setting_index` and
    `readout` in place of `setting` and `observation`. The batch fixes the
    readout kind, the setting and the number of repetitions.

    Attributes:
        name: Required. Name of the experiment, unique in the Plan.
        setting: Default `None`. Readout setting label of a direct
            experiment. A batch experiment takes it from the batch.
        observation: Default `None`. The readout
            ([`ObservationSpec`][nwqlib.core.planning.ObservationSpec]) of a
            direct experiment.
        readout: Default `None`. The Method's readout details of a batch
            experiment (`ReadoutDetails`).
        batch: Default `None`. Definition id of the Program's
            `MeasurementBatch`, or `None` for a direct experiment.
        setting_index: Default `None`. Index of the setting in the batch
            that `batch` names.

    Raises:
        ValueError: If a direct experiment lacks `setting` or `observation`
            or has `readout`, if a batch experiment has `setting` or
            `observation` or lacks `readout`, or if only one of `batch` and
            `setting_index` is given.
    """

    name: Text
    setting: Text | None = None
    observation: ObservationSpec | None = None
    readout: ReadoutDetails | None = None
    batch: Text | None = None
    setting_index: Count | None = None

    @model_validator(mode="after")
    def _selector(self):
        if (self.batch is None) != (self.setting_index is None):
            raise ValueError("batch selection needs both batch and setting_index")
        if self.batch is None:
            if self.setting is None or self.observation is None or self.readout is not None:
                raise ValueError("non-batch experiment requires setting and observation only")
        elif self.setting is not None or self.observation is not None or self.readout is None:
            raise ValueError("batch experiment requires readout details; IR owns setting/kind/shots")
        return self

    def _resolved_observation(self, admission, *, construction_id: ContentID | None = None) -> tuple[str, ObservationSpec]:
        """Return this experiment's setting label and `ObservationSpec`, taking a batch experiment's kind and repetitions from the checked Program.

        ``construction_id`` is required for a probability batch carrying an
        amplitude declaration, whose declaration is bound to that
        construction. Preparation, analysis and restoration supply the
        content hash of the same construction. Direct readouts keep their
        declaration.
        """
        if self.batch is None:
            return self.setting, self.observation
        batch = admission.nodes[self.batch]
        if batch.observation_kind is None or batch.repetitions is None:
            raise ValueError("batch observation kind and repetitions must be known before prepare")
        count = admission.integer(batch.repetitions,
                                  admission.expressions(admission.binding_map(admission.p.bindings)),
                                  "acquisition repetitions")
        if count is None or count < 1 or (batch.observation_kind != "counts" and count != 1):
            raise ValueError("prepare requires positive counts repetitions or exactly one observable evaluation")
        details = self.readout.model_dump(exclude_computed_fields=True, exclude={"parent_id", "schema_version"})
        kind = batch.observation_kind
        if kind == "probabilities" and self.readout.amplitudes is not None:
            if construction_id is None:
                raise ValueError("amplitude batch readout requires the selected construction identity")
            kind = "amplitudes"
            details["amplitudes"] = self.readout.amplitudes.revise(construction_id=construction_id)
        return batch.settings[0].label, ObservationSpec(
            kind=kind, shots=count if kind == "counts" else 0, **details)


class StaticPoint(NamedTuple):
    """One point of a Plan whose experiments are fixed in advance: an experiment, with one value of each range axis of its batch when it has axes.

    A [Run](../glossary.md#run) of such a Plan prepares and submits each
    point once. It takes the experiments in Plan order, and the points of an
    experiment's range axes in increasing axis order with the last axis
    fastest. `Method.row_templates` receives the points it groups.

    Attributes:
        key: The point's name in the Run (`point_key`): the experiment name,
            followed by its axis values for an experiment with range axes, as
            in ``"pairs[row=3]"``. A backslash or ``[`` in the experiment name
            is preceded by a backslash, so no two points of a Plan share a key.
        experiment: The Plan's `Experiment`.
        bindings: One `Binding` per range axis, in axis order, or () for an
            experiment without axes. `Plan.resolve` adds the Plan's and the
            setting's bindings.
    """

    key: str
    experiment: Experiment
    bindings: tuple


def point_key(name, pairs):
    """Return the `StaticPoint.key` of experiment ``name`` at the axis values ``pairs``, ``(parameter, value)`` in axis order.

    The name's backslashes and opening brackets are escaped with a backslash,
    so the first unescaped ``[`` starts the axis values. Distinct experiment
    names then give distinct prefixes, and an experiment's axes fix the
    parameters that follow, so distinct points of a Plan have distinct keys.
    """
    name = name.replace("\\", "\\\\").replace("[", "\\[")
    return f"{name}[{','.join(f'{parameter}={value}' for parameter, value in pairs)}]" if pairs else name


def _grid(grids, start=0):
    """Yield one value of each grid per tuple, the last grid fastest, reading each grid only as far as the tuples need.

    An odometer over one iterator per grid, without recursion, so the
    number of grids is not limited by the interpreter's recursion depth. A
    grid that runs out restarts from its first value and advances the grid
    before it. A positive ``start`` skips the first ``start`` tuples without
    producing them: its mixed-radix digits, last grid fastest, give each
    grid's first position, which needs grids that support ``len`` and
    slicing, such as ``range``.
    """
    if start:
        offsets = []
        for grid in reversed(grids):
            start, digit = divmod(start, len(grid))
            offsets.append(digit)
        firsts = [grid[digit:] for grid, digit in zip(grids, reversed(offsets))]
    else:
        firsts = grids
    end = object()
    iterators = [iter(grid) for grid in firsts]
    values = [next(iterator, end) for iterator in iterators]
    if any(value is end for value in values):
        return
    yield tuple(values)
    index = len(grids) - 1
    while index >= 0:
        value = next(iterators[index], end)
        if value is end:
            iterators[index] = iter(grids[index])
            values[index] = next(iterators[index])
            index -= 1
        else:
            values[index] = value
            yield tuple(values)
            index = len(grids) - 1


class RandomState(Record):
    """The root entropy and the exact PCG64 states of the random streams, as text, without a NumPy generator.

    Attributes:
        entropy: Root nonnegative seed entropy used by NumPy SeedSequence.
        spawn_key: Child-stream path under the original root seed.
        method_state: Serialized PCG64 state of the stream for the Method's random choices.
        backend_state: Serialized independent PCG64 stream used to generate backend seeds.
    """

    entropy: int | tuple[int, ...]
    spawn_key: tuple[int, ...] = ()
    method_state: Text
    backend_state: Text

    @model_validator(mode="after")
    def _states(self):
        entropy = (self.entropy,) if type(self.entropy) is int else self.entropy
        if not entropy or any(type(value) is not int or value < 0 for value in entropy):
            raise ValueError("random entropy must contain nonnegative integers")
        for text in (self.method_state, self.backend_state):
            value = json.loads(text)
            if value.get("bit_generator") != "PCG64":
                raise ValueError("random streams require PCG64 states")
        return self


_PLANNING_MEMO = ContextVar("nwqlib_planning_memo", default=None)


@contextmanager
def planning_call():
    """Open the memo of `planning_memo` for one planning call, `scientist._plan_with_streams`."""
    token = _PLANNING_MEMO.set({})
    try:
        yield
    finally:
        _PLANNING_MEMO.reset(token)


def planning_memo(name, objects, compute):
    """Return ``compute()``, computed once for ``name`` and ``objects`` within one planning call.

    For an accuracy request, a Method's ``sampling_shots`` and ``plan``
    make the same deterministic choice from the same objects, and the
    framework calls both inside one `planning_call`, so the second reads
    the first's result. The memo keys ``objects`` by identity and holds them
    with the result, and it ends with the call, so no result passes between
    Plans. Outside a planning call, ``compute()`` runs every time. A failed
    ``compute()`` stores nothing.
    """
    memo = _PLANNING_MEMO.get()
    if memo is None:
        return compute()
    key = (name, *map(id, objects))
    if key not in memo:
        memo[key] = objects, compute()
    return memo[key][1]


class RandomStreams:
    """The two random streams of a Plan, one for the Method's choices and one for backend execution seeds, from one recorded seed.

    `Method.plan` receives it as `rng`. A [Method](../glossary.md#method)
    draws its random choices from `rng.method`.

    The root SeedSequence spawns two independent PCG64 streams. The method
    stream supplies the Method's random choices (for example a default random
    initial state). The backend stream only generates execution seeds. Keeping
    them apart means that the number of backend seeds drawn never shifts the
    method's draws, so one seed reproduces the same choices however often
    the Plan is executed.

    ``snapshot`` records the exact generator states in the Plan, and
    ``restore`` resumes them without replaying earlier draws.

    Args:
        seed (int | None): Nonnegative integer root seed of
            `numpy.random.SeedSequence`, or `None` for fresh entropy.

    Attributes:
        method: The `numpy.random.Generator` of the Method's draws.
        backend: The `numpy.random.Generator` of the execution seeds.

    Raises:
        ValueError: If `seed` is neither `None` nor a nonnegative integer.
    """

    def __init__(self, seed=None):
        if seed is not None:
            seed = integer(seed, "seed", 0)
        import numpy as np
        self._initialize(np.random.SeedSequence(seed))

    def _initialize(self, sequence):
        import numpy as np
        self.entropy, self.spawn_key = sequence.entropy, tuple(sequence.spawn_key)
        method, backend = sequence.spawn(2)
        self.method = np.random.Generator(np.random.PCG64(method))
        self.backend = np.random.Generator(np.random.PCG64(backend))

    @classmethod
    def from_sequence(cls, sequence):
        result = object.__new__(cls)
        result._initialize(sequence)
        return result

    @classmethod
    def restore(cls, snapshot):
        """Resume both streams at the saved PCG64 states, without replaying earlier draws."""
        if type(snapshot) is not RandomState:
            raise TypeError("restore requires an admitted RandomState")
        import numpy as np
        result = object.__new__(cls)
        result.entropy, result.spawn_key = snapshot.entropy, snapshot.spawn_key
        for name, text in (("method", snapshot.method_state), ("backend", snapshot.backend_state)):
            # The seed 0 only creates the object. The saved state replaces it.
            generator = np.random.Generator(np.random.PCG64(0))
            generator.bit_generator.state = json.loads(text)
            setattr(result, name, generator)
        return result

    def snapshot(self):
        return RandomState(entropy=self.entropy, spawn_key=self.spawn_key,
            method_state=json.dumps(self.method.bit_generator.state, sort_keys=True, separators=(",", ":")),
            backend_state=json.dumps(self.backend.bit_generator.state, sort_keys=True, separators=(",", ":")))

    def next_seed(self):
        """Draw one backend seed in [0, MAX_RUNTIME_SEED], the uint32 domain of RuntimeOptions."""
        return int(self.backend.integers(0, 2**32, dtype="uint32"))


class Plan(Record):
    """The computation a Method planned for one Problem: its construction, experiments and error model.

    A Plan is the choice a [Method](../glossary.md#method) made once for one
    [Problem](../glossary.md#problem), output, execution mode, shot request
    and seed. Preparation, execution, analysis, saving and loading use this
    Plan and never run the Method's planning again. Any change to a
    scientific choice, including the shots or a circuit parameter value that
    conflicts with the planned one, needs a new Plan with a new content
    hash.

    [`plan`][nwqlib.scientist.plan] returns it, and `result.plan` holds the
    Plan that a Result came from. Pass it to
    [`solve`][nwqlib.scientist.solve] or
    [`prepare`][nwqlib.scientist.prepare] to run it, or to
    [`estimate`][nwqlib.scientist.estimate] to count its resources.
    `print(plan)` shows its Method, Problem, output, execution mode and
    number of experiments. For quantum execution its first line also gives
    the requested shots, measurement visits and shots per visit of one
    complete run (`measurements`), led by `readout=exact simulator` when
    some visits are exact readouts, and the next lines give the
    stages of a Method that allocates shots in stages, the reason for each
    count that is not a fixed integer, and any line that the Method's
    `reconstruction` record adds, such as what the LCHS construction chosen
    under fixed shots gives up in precision.

    The rule that a changed choice needs a new Plan lets a
    [Result](../glossary.md#result), its observations and a resource
    estimate name the Plan they belong to by `plan_id`. If planning could be
    repeated silently, data could end up attached to a construction it was
    not measured from.

    The limits of a [Run](../glossary.md#run), the settings of a later
    analysis and a later accuracy criterion are not Plan fields, so they do
    not change its content hash. A Plan holds its input data and the circuit
    blocks that the Method attached to it. Its JSON description cannot
    rebuild them.

    A row of a comparison or search holds at most one Plan. Selecting a row
    returns the row with the same Plan object ([Solve the compared
    rows](../scientist.md#execute-the-selected-row)).

    A Method author's planning step builds a Plan with keyword arguments, as
    [Run your own circuit](../own_circuit.md) shows. The fields below are
    read-only.

    Attributes:
        problem (ProblemRecord): Required. The Problem, with its inputs.
        method (Method): Required. The configured Method that planned this
            computation.
        output (OutputRecord): Required. The requested output.
        execution: Required. `"quantum"` or `"classical"`.
        shots: The `shots` input in the Method's convention, not the shots
            of a run. For example, `QSCI.from_preparations` records shots
            per preparation, sampled LCHS branch pairs record the total
            across rows, SPE and RFE the base count that each drawn power
            multiplies, and ADAPT the shots of each query that grows its
            basis. For quantum execution, `None` can mean exact readout, a
            provider estimate, counts that the measurement batches set, as
            in guided QSCI, or a two-stage allocation, as with
            `SensitivitySampling` for Lanczos or `PencilSampling` for
            `FixedGCIM` or QFD, whose pilot data decide each setting's
            shots. Exact readout is subject to numerical rounding. Read the
            shots that a run requests from `measurements`, and whether its
            visits are exact readouts from `measurements.readouts`.
        selection_accuracy: Default `None`. The accuracy request that chose
            the shots. It is a request, not an achieved error bound.
        randomness: Required. Root seed and the states of the named random
            streams after planning.
        construction: Required. The planned circuit, described as a
            `Program` of named steps, with the definitions of its circuit
            blocks and of the classical computations that the Method runs on
            this computer (`SelectedConstruction`).
        experiments: Default `()`. The `Experiment` records in order, with
            unique names and the readout of each. See
            [`Experiment`](extending.md#nwqlib.core.planning.Experiment).
        reconstruction: Default `None`. Data the Method needs to interpret
            the observations.
        error_model: Default `None`, which means no error model. The known
            and unavailable error sources of the output (`ErrorModel`).
        facts: Default `()`. Error evidence (`FramedFact` records)
            established during planning, with its conditions.
        assumptions: Default `()`. Mathematical or experimental assumptions,
            kept without checking them.
        requirements: Default `()`. Unmet operational or scientific
            requirements that the Method reports. A Plan with unmet
            requirements can be inspected but cannot start a Run.
        content_id: The Plan's content hash, read-only. It covers the fields
            above, with the concrete types of the Problem, Method and output,
            and not the bound circuit blocks.

    Raises:
        TypeError: If `method` is not a configured Method.
        ValueError: If experiment names repeat or `shots` is 0.
    """

    # Plan caches. The Plan keeps one recent resolution and one recent selected
    # construction. Each slot recognizes its requested bindings and the
    # selected Program's canonical bindings. A miss replaces that slot, and a
    # later request for an evicted point repeats its normal resolution and
    # admission. Both slots share existing Plan declarations and may share the
    # same selected Program. The two-slot cap bounds memo cardinality. Storage
    # per slot depends on the selected graph, bindings and readout
    # declarations.

    schema_version: Literal[7] = 7
    problem: SerializeAsAny[InstanceOf[Record]]
    method: SerializeAsAny[InstanceOf[Record]]
    output: SerializeAsAny[InstanceOf[Record]]
    execution: Literal["quantum", "classical"]
    shots: Count | None = None
    selection_accuracy: Accuracy | None = None
    randomness: RandomState
    construction: SelectedConstruction
    experiments: tuple[Experiment, ...] = ()
    reconstruction: Any = None
    error_model: ErrorModel | None = None
    facts: tuple[FramedFact, ...] = ()
    assumptions: tuple[Text, ...] = ()
    requirements: tuple[Text, ...] = ()
    _cache: dict = PrivateAttr(default_factory=dict)
    _blocks: tuple = PrivateAttr(default=())
    _native: dict = PrivateAttr(default_factory=dict)
    _bound: bool = PrivateAttr(default=False)

    @model_validator(mode="after")
    def _selection(self):
        if len({item.name for item in self.experiments}) != len(self.experiments):
            raise ValueError("experiment names must be unique within the Plan")
        if self.shots == 0:
            raise ValueError(f"shots must be a positive int or None, got {self.shots!r}")
        if not all(callable(getattr(self.method, name, None)) for name in ("plan", "execute", "analyze", "error_model")):
            raise TypeError("Plan requires its configured scientific Method")
        return self

    @field_serializer("problem", "method", "output")
    def _describe(self, value, info):
        # Inside the Plan's content hash computation, the record's reference.
        return value._identity_reference(info) or dict(
            type=f"{type(value).__module__}.{type(value).__qualname__}",
            fields=value.model_dump(mode="json", exclude_computed_fields=True))

    def to_record(self):
        """Return the JSON form of the Plan's fields.

        It runs no circuit and serializes none of the blocks or inputs bound
        to the Plan with `_bind`.
        """
        return self.model_dump(mode="json", exclude_computed_fields=True)

    def __str__(self):
        """Summarize the Plan from its selected records, without preparing or running it.

        The first line names the Method, Problem and output types, the
        execution mode and the number of experiments. For quantum execution
        it also gives the requested shots, the measurement visits and the
        shots per visit (`shots_per_point`) of one complete run
        (`measurements`), each an integer, `varies`, `not applicable` or
        `unknown`, after `readout=exact simulator` when some visits are
        exact readouts, whose zero shots are still a measurement. The next
        lines give each stage of
        a Method that allocates shots in stages, and the reason for each
        count that is not a single integer. A Method may add lines that
        qualify the Plan, such as a premise the user asserted.
        `model_dump()` or `to_record()` returns every field in full.
        """
        measured = self.measurements if self.execution == "quantum" else None
        counts = "" if measured is None else measured._head() + ", "
        head = (f"Plan(method={type(self.method).__name__}, problem={type(self.problem).__name__}, "
                f"output={type(self.output).__name__}, execution={self.execution}, {counts}"
                f"experiments={len(self.experiments)})")
        return "\n".join((head, *(() if measured is None else measured._lines()),
                          *getattr(self.reconstruction, "_plan_summary_lines", tuple)(),
                          *self._method_summary_lines()))

    def _method_summary_lines(self):
        summary = getattr(self.method, "_plan_summary_lines", None)
        return () if summary is None else summary(self)

    def __repr__(self):
        return str(self)

    def _repr_pretty_(self, printer, cycle):
        printer.text(f"{type(self).__name__}(...)" if cycle else str(self))

    @property
    def blocks(self):
        """The in-memory circuit blocks that the Method bound to this Plan with `_bind`.

        A Method's `save_archive` hook saves them, as [Run your own
        circuit](../own_circuit.md) shows.
        """
        return self._blocks

    def _bind(self, *, blocks=(), **native):
        """Bind the planned circuit blocks and named live inputs to this Plan once, and return the Plan.

        Live inputs are in-memory objects that are not part of the Plan's
        saved record. This is a supported hook for Method authors ([Add a
        Method](../algorithm_protocol.md#supported-protected-extension-hooks)).
        It compiles nothing, measures nothing and does not rebuild the
        inputs. A Method's `load_archive` hook restores the same blocks with
        it instead of planning again.

        Args:
            blocks (tuple): The live circuit blocks of the construction.
            **native (object): Named live inputs that the Method keeps with the Plan.

        Returns:
            plan (Plan): This Plan.

        Raises:
            ValueError: If live data is already bound to this Plan.
        """
        if self._bound:
            raise ValueError("a Plan's live data is already bound")
        self._blocks = tuple(blocks)
        self._native = dict(native)
        self._bound = True
        return self

    def __eq__(self, other):
        """Compare the concrete type and the content hash, ignoring the blocks and inputs bound with `_bind`."""
        return type(self) is type(other) and self.content_id == other.content_id

    @property
    def _experiment_map(self):
        if "experiments" not in self._cache:
            self._cache["experiments"] = MappingProxyType({item.name: item for item in self.experiments})
        return self._cache["experiments"]

    def _axes(self, experiment):
        """Return the range axes of the experiment's batch, in axis order, or () for an experiment without axes.

        The Program's check refuses a binding of an axis parameter, so every
        value of each axis grid is a point.
        """
        node = None if experiment.batch is None else self._program_nodes.get(experiment.batch)
        return getattr(node, "axes", ())

    def _point_count(self, experiments=None):
        """Return the number of points (`_static_points`) of the Plan's experiments, or of ``experiments``, from the axis bounds alone."""
        return sum(prod((axis.stop - axis.start - 1) // axis.step + 1 for axis in self._axes(experiment))
                   for experiment in (self.experiments if experiments is None else experiments))

    def _point_shots(self, experiment):
        """Return the shots that each point of a batch experiment requests when the Program fixes them for every point, or None.

        A batch experiment takes its kind and repetitions from the batch
        (`Experiment._resolved_observation`), so a counts batch whose
        repetitions are an integer, or an expression that the Program's and
        the setting's bindings already decide, requests that many shots at
        every point, and any other kind requests none. Repetitions that
        depend on an axis value, or that the Program leaves open, give None,
        and so does a direct experiment, whose readout the Method can still
        specialize for its bindings (`Method.specialize_experiment`). Their
        shots are known only once the point is resolved.
        """
        if experiment.batch is None:
            return None
        batch = self._program_nodes[experiment.batch]
        if batch.observation_kind is None or batch.repetitions is None:
            return None
        if batch.observation_kind != "counts":
            return 0
        if isinstance(batch.repetitions, int):
            return batch.repetitions
        admission = self._program_admission
        context = admission.binding_map(admission.p.bindings)
        context.update(admission.binding_map(batch.settings[experiment.setting_index].bindings))
        return admission.expressions(context)[batch.repetitions.expression]

    @property
    def measurements(self):
        """The shots and measurement visits that one complete run of this Plan requests (`PlanMeasurements`).

        The Method's measurement rules give them (`Method.measurements`)
        from the Plan's experiments, without preparing, compiling or running
        anything. Read `requested_shots`, `visits` and `shots_per_point`, and
        `stages` for a Method that allocates shots in stages. Each count is
        `exact`, `conditional` or unavailable with its reason, never a
        guess. A visit measures one point or setting once, with all its
        shots. `print(plan)` shows the same counts on its first line for
        quantum execution. `nwqlib.estimate(plan)` also shows them first.

        The Plan adds `readouts`, the kinds of readout of the visits, from
        the readout that each of its experiments declares, so a Plan whose
        visits are exact readouts shows `readout=exact simulator` beside
        its zero requested shots. A Plan without a visit has none.

        Raises:
            TypeError: If the Method's `measurements` hook returns another
                type.
        """
        if "measurements" not in self._cache:
            from nwqlib.resources.records import PlanMeasurements

            measurements = self.method.measurements(self)
            if not isinstance(measurements, PlanMeasurements):
                raise TypeError(f"{type(self.method).__name__}.measurements must return PlanMeasurements")
            visits = measurements.visits.fact
            no_visit = visits.availability == "concrete" and visits.value.numerator == 0
            readouts = () if self.execution != "quantum" or no_visit else _declared_readouts(self)
            if readouts != measurements.readouts:
                fields = {name: getattr(measurements, name) for name in type(measurements).model_fields}
                measurements = type(measurements).model_validate(dict(fields, readouts=readouts))
            self._cache["measurements"] = measurements
        return self._cache["measurements"]

    @property
    def _point_ends(self):
        """The number of points (`_point_count`) up to and including each experiment, computed once per Plan."""
        if "point_ends" not in self._cache:
            self._cache["point_ends"] = tuple(accumulate(self._point_count((experiment,))
                                                         for experiment in self.experiments))
        return self._cache["point_ends"]

    def _static_points(self, experiments=None, start=0):
        """Yield each point of the Plan's experiments, or of ``experiments`` of the Plan, as a `StaticPoint`, in order.

        An experiment without range axes is one point, named by the
        experiment. The points of a batch experiment with range axes follow
        the Cartesian product of its axis grids, each in increasing order and
        the last axis fastest. Only the yielded point is built, and each axis
        is read only as far as the yielded points need, so the first point of
        an axis of 10**12 values reads one value of it. ``start`` begins at
        that position of the sequence. The points before it are skipped by
        their counts alone (`_point_count`), without being built. For the
        whole Plan, the experiment that holds position ``start`` is found by
        binary search in the cumulative point counts (`_point_ends`), so the
        experiments before it are not read again.
        """
        chosen = self.experiments if experiments is None else experiments
        if start and experiments is None:
            ends = self._point_ends
            first = bisect_right(ends, start)
            start -= ends[first - 1] if first else 0
            chosen = (self.experiments[index] for index in range(first, len(self.experiments)))
        for experiment in chosen:
            axes = self._axes(experiment)
            if start:
                count = self._point_count((experiment,))
                if start >= count:
                    start -= count
                    continue
            grids, offset, start = tuple(range(axis.start, axis.stop, axis.step) for axis in axes), start, 0
            for values in _grid(grids, offset):
                pairs = tuple(zip((axis.parameter for axis in axes), values))
                yield StaticPoint(point_key(experiment.name, pairs), experiment,
                                  tuple(Binding(parameter=name, value=value) for name, value in pairs))

    def _static_point(self, name, values):
        """Return the `StaticPoint` of experiment ``name`` at the axis values in the mapping ``values``, or None if the Plan has no such point.

        ``values`` may hold other parameters too, such as the bindings of a
        data collection. None is returned for an unknown experiment and for
        an axis value that is missing or off its grid.
        """
        experiment = self._experiment_map.get(name)
        if experiment is None:
            return None
        axes = self._axes(experiment)
        pairs = tuple((axis.parameter, values.get(axis.parameter)) for axis in axes)
        if any(type(value) is not int or not axis.start <= value < axis.stop or (value - axis.start) % axis.step
               for axis, (_, value) in zip(axes, pairs)):
            return None
        return StaticPoint(point_key(name, pairs), experiment,
                           tuple(Binding(parameter=parameter, value=value) for parameter, value in pairs))

    @property
    def _parameter_map(self):
        if "parameters" not in self._cache:
            self._cache["parameters"] = MappingProxyType({item.name: item for item in self.construction.program.parameters})
        return self._cache["parameters"]

    @property
    def _binding_map(self):
        if "bindings" not in self._cache:
            self._cache["bindings"] = MappingProxyType({item.parameter: item.value for item in self.construction.program.bindings})
        return self._cache["bindings"]

    @property
    def _program_nodes(self):
        return self._program_admission.nodes

    @property
    def _program_admission(self):
        if "program_admission" not in self._cache:
            admission = _Admission(self.construction.program)
            admission.setup()
            self._cache["program_admission"] = admission
            self._cache["has_batches"] = admission.contains_batch[admission.p.root]
        return self._cache["program_admission"]

    @property
    def _construction_id(self):
        if "construction_id" not in self._cache:
            self._cache["construction_id"] = self.construction.content_id
        return self._cache["construction_id"]

    def resolve(self, experiment: str, *, bindings: tuple[Binding, ...] = ()) -> "Realization":
        """Bind the open Program parameters of one experiment, without changing the Plan.

        Only values that pass the Program's checks are bound. The result
        depends on the Plan and the bindings alone. Nothing is prepared.

        Args:
            experiment (str): Name of one of this Plan's experiments.
            bindings (tuple[Binding, ...]): Values for Program parameters
                that the Plan and the experiment's setting leave unbound, such
                as a point of a range axis. A value that differs from an
                existing binding is rejected.

        Returns:
            realization (Realization): The Plan's content hash, the
                experiment name and every parameter value, in parameter-name
                order.
        """
        # The most recent point is cached: a repeated request reuses its
        # resolution while it occupies the recent-resolution slot and the
        # bindings match its stored or canonical bindings in order. An evicted
        # point is resolved and admitted again. The cache affects reuse only.
        # The immutable Plan and the effective bindings determine the result.
        _, program = self._resolve_selection(experiment, bindings)
        return Realization(plan_id=self.content_id, experiment=experiment, bindings=program.bindings)

    def _point_realization(self, experiment, bindings):
        """Return the Realization that `resolve` gives one point, from its checked values only.

        The values pass the same domain, conflict, axis and `validate_point`
        checks (`_effective_point`), and the point's Program, which `resolve`
        builds and checks, carries exactly these merged bindings in name
        order. The Program is not built, so an analysis that matches many
        points' data to the Plan pays for each point's values, not for its
        Program.
        """
        _, values = self._effective_point(experiment, tuple(bindings))
        return Realization(plan_id=self.content_id, experiment=experiment,
                           bindings=tuple(Binding(parameter=key, value=values[key]) for key in sorted(values)))

    def _effective_point(self, experiment, bindings):
        """Return the experiment and the merged parameter values of one point.

        The values merge, in order, the Plan's Program bindings, the selected
        setting's bindings and the explicit ``bindings``. Each value is
        checked against its declared domain. A name bound twice must have
        equal values, so a point can add choices but never override one.
        Overriding needs a new Plan. Every range axis must then have an
        on-grid value, and the Method's ``validate_point`` checks its own
        relations. No record is constructed here.
        """
        selected = self._experiment_map.get(experiment)
        if selected is None:
            raise ValueError("experiment is not admitted by this Plan")
        if len({item.parameter for item in bindings}) != len(bindings):
            raise ValueError("duplicate realization binding")
        nodes = self._program_nodes
        batch = None
        setting_bindings = ()
        if selected.batch is not None:
            batch = nodes.get(selected.batch)
            if not isinstance(batch, MeasurementBatch):
                raise ValueError("experiment must select a declared MeasurementBatch")
            if selected.setting_index >= len(batch.settings):
                raise ValueError("setting_index must select a kept setting")
            setting_bindings = batch.settings[selected.setting_index].bindings
        elif self._cache["has_batches"]:
            raise ValueError("MeasurementBatch requires an explicit batch selector")
        values = dict(self._binding_map)
        for item in (*setting_bindings, *bindings):
            parameter = self._parameter_map.get(item.parameter)
            if parameter is None:
                raise ValueError("realization binds an undeclared Program parameter")
            parameter.admit(item.value)
            if item.parameter in values and number(values[item.parameter]) != number(item.value):
                raise ValueError("conflicting Plan/Setting/explicit bindings require a new Plan revision")
            values.setdefault(item.parameter, item.value)
        if batch is not None:
            for axis in batch.axes:
                value = values.get(axis.parameter)
                if (type(value) is not int or not axis.start <= value < axis.stop
                        or (value - axis.start) % axis.step):
                    raise ValueError("provide a selected value inside each range axis")
        self.method.validate_point(self, selected, MappingProxyType(values))
        return selected, values

    def _resolve_selection(self, experiment, bindings):
        """Reuse the most recent resolution, matched by its requested or canonical bindings.

        This Plan caches one resolution. When a request does not match it,
        the cached entry is released before the requested point is resolved.
        The cached entry holds its Experiment and Program, with the records
        they share.
        """
        raw = tuple(bindings)
        cached = self._cache.get("resolution_memo")
        if cached is not None:
            if experiment == cached[0] and (
                raw == cached[1] or raw == cached[2][1].bindings
            ):
                return cached[2]
        self._cache.pop("resolution_memo", None)
        del cached
        resolved = self._resolve_selection_once(experiment, raw)
        self._cache["resolution_memo"] = (resolved[0].name, raw, resolved)
        return resolved

    def _resolve_selection_once(self, experiment, bindings):
        """Merge and check the point's bindings, let the Method specialize the experiment, and build the point's Program.

        The specialized experiment must keep its name, setting, batch and
        setting index.
        """
        selected, values = self._effective_point(experiment, bindings)
        specialized = self.method.specialize_experiment(self, selected, MappingProxyType(values))
        if (type(specialized) is not Experiment or any(
                getattr(specialized, field) != getattr(selected, field)
                for field in ("name", "setting", "batch", "setting_index"))):
            raise ValueError("point readout must keep its declared experiment selector")
        selected = specialized
        return selected, self._selected_program(selected, values)

    def _selected_program(self, selected, values):
        """Construct and validate the Program of the point after its bindings are checked."""
        program = self.construction.program
        batch = self._program_nodes[selected.batch] if selected.batch is not None else None
        if batch is not None:
            from nwqlib.ir.selection import select_experiment
            if "program_id" not in self._cache:
                self._cache["program_id"] = program.content_id
            return select_experiment(self._program_admission, selected.batch, selected.setting_index,
                {axis.parameter: values[axis.parameter] for axis in batch.axes},
                bindings=tuple(Binding(parameter=k, value=values[k]) for k in sorted(values)),
                parent_id=self._cache["program_id"])
        elif values != dict(self._binding_map):
            program = program.bind(**values)
        ordered = tuple(sorted(program.bindings, key=lambda item: item.parameter))
        if ordered != program.bindings:
            program = program.revise(bindings=ordered)
        return program

    def _selected_construction(self, experiment, bindings):
        """Reuse the most recent construction, matched by its requested or canonical bindings.

        The cached construction can share its Program with the cached
        resolution when both describe that point. When a request does not
        match it, the cached entry is released before the new construction is
        derived, and the new construction is checked as usual.
        """
        raw = tuple(bindings)
        cached = self._cache.get("construction_memo")
        if cached is not None:
            if experiment == cached[0] and (
                raw == cached[1] or raw == cached[2][1].program.bindings
            ):
                return cached[2]
        self._cache.pop("construction_memo", None)
        del cached
        resolved = self._selected_construction_once(experiment, raw)
        self._cache["construction_memo"] = (resolved[0].name, raw, resolved)
        return resolved

    def _selected_construction_once(self, experiment, bindings):
        """Derive the construction of one checked point without choosing it again.

        The definitions and encodings that the Plan chose are reused, filtered
        to the point's Program. A Method may change the declaration of a
        classical routine at a point only as a revision of the
        Plan's declaration with the same name, implementation, inputs and
        dependencies, so the point cannot substitute another routine or
        input. When nothing changes, the Plan's
        own construction object is returned.
        """
        selected, program = self._resolve_selection(experiment, bindings)
        kernels = self.method.selected_kernels(self, selected, program)
        if type(kernels) is not tuple:
            raise TypeError("selected host declarations require an immutable tuple")
        if kernels != self.construction.kernels:
            if "kernels" not in self._cache:
                self._cache["kernels"] = {item.name: item for item in self.construction.kernels}
            for kernel in kernels:
                template = self._cache["kernels"].get(kernel.name) if type(kernel) is SelectedKernel else None
                if template is None or (kernel != template and (
                        kernel.parent_id != template.content_id or any(
                            getattr(kernel, field) != getattr(template, field)
                            for field in ("name", "implementation", "inputs", "dependencies")))):
                    raise ValueError("point host declaration differs from its exact selected template/input")
        if program is self.construction.program and kernels == self.construction.kernels:
            return selected, self.construction
        if "selections" not in self._cache:
            self._cache["selections"] = {item.signature.name: item for item in self.construction.selections}
            encodings = {}
            for encoding in self.construction.encodings:
                encodings.setdefault(encoding.root, []).append(encoding)
            self._cache["encodings"] = encodings
        construction = SelectedConstruction(parent_id=self._construction_id, program=program,
            selections=tuple(self._cache["selections"][signature.name] for signature in program.signatures),
            kernels=kernels,
            encodings=tuple(encoding for definition in program.definitions
                            for encoding in self._cache["encodings"].get(definition.id, ())))
        return selected, construction


def _point_measurements(plan):
    """Count the measurements of a Plan whose every experiment point runs once, from the Plan's declarations alone.

    This is the default of ``Method.measurements``. Each point of a quantum
    experiment is one visit: one point for a direct experiment and
    ``Plan._point_count`` for a batch. An experiment of the classical
    routines (``host_scalars``) is no visit. Each visit requests the shots of
    its readout, the batch repetitions that ``Plan._point_shots`` fixes for
    every point of a counts batch, the declared shots of a direct counts
    readout and zero for exact readout, so the total is the sum over the
    experiments of points times shots. It is the count that static execution
    requests and ``_prepared_execution._admit_static_workload`` admits.

    Nothing is resolved per point. A count stays unavailable with the reason
    when the declarations do not fix it:

    - unmet requirements prevent a complete run
    - the Method returns a ``query_catalog_reason``, because its iteration
      binds the experiments as query templates any number of times
    - the Program has an ``AdaptiveLoop``, whose rounds a run decides
    - a provider-managed estimator (``estimated_observable``) chooses its
      shots
    - a batch's repetitions depend on the point, or its body holds another
      measurement batch
    - a direct experiment of a Method that overrides
      ``Method.specialize_experiment``, which may change that readout at
      each point
    """
    from nwqlib.algorithms.protocol import Method
    from nwqlib.ir import AdaptiveLoop
    from nwqlib.resources.records import PlanMeasurements, measurement_count

    reason = " ".join(plan.requirements) or plan.method.query_catalog_reason()
    if reason is None and any(isinstance(item.node, AdaptiveLoop) for item in plan.construction.program.definitions):
        reason = "an AdaptiveLoop of the Program repeats measurements as often as a run decides"
    if reason is not None:
        return PlanMeasurements(requested_shots=measurement_count("shots", None, reason=reason),
                                visits=measurement_count("settings", None, reason=reason),
                                shots_per_point=measurement_count("shots", None, per_visit=True, reason=reason))
    specialized = type(plan.method).specialize_experiment is not Method.specialize_experiment
    admission = plan._program_admission if any(item.batch is not None for item in plan.experiments) else None
    visits = total = 0
    shots, unknown = set(), []
    for experiment in plan.experiments:
        if experiment.batch is None:
            kind, points, point_shots = experiment.observation.kind, 1, experiment.observation.shots
            if kind == "host_scalars":
                continue
            if specialized:
                unknown.append(f"{experiment.name}: the Method sets the readout of each point")
        else:
            batch = admission.nodes[experiment.batch]
            kind, points, point_shots = batch.observation_kind, plan._point_count((experiment,)), None
            if admission.contains_batch[batch.body]:
                unknown.append(f"{experiment.name}: its batch holds another measurement batch")
            elif points:
                point_shots = plan._point_shots(experiment)
                if point_shots is None and kind != "estimated_observable":
                    unknown.append(f"{experiment.name}: " + (
                        "its batch declares no readout kind or repetitions" if kind is None or batch.repetitions is None
                        else "its shots depend on the point"))
        visits += points
        if kind == "estimated_observable":
            unknown.append(f"{experiment.name}: a provider-managed estimator chooses its own shots")
        elif point_shots is not None and points:
            total += points * point_shots
            shots.add(point_shots)
    reason = "; ".join(unknown) or None
    if unknown:
        per_point = measurement_count("shots", None, per_visit=True, reason=reason)
    elif len(shots) == 1:
        per_point = measurement_count("shots", shots.pop(), per_visit=True)
    else:
        per_point = measurement_count("shots", None, per_visit=True, varies=True, reason=(
            f"the visits request from {min(shots)} to {max(shots)} shots" if shots
            else "the Plan requests no measurement visit"))
    return PlanMeasurements(requested_shots=measurement_count("shots", None if unknown else total, reason=reason),
                            visits=measurement_count("settings", visits), shots_per_point=per_point)


# Readout kinds that a simulator computes without shot sampling (`ObservationSpec`).
EXACT_READOUTS = frozenset({"pauli_expectation", "probabilities", "amplitudes", "trajectory"})


def _declared_readouts(plan):
    """Return the kinds of readout that the Plan's quantum experiments declare, as `PlanMeasurements.readouts`.

    A direct experiment declares its readout kind in its readout and a batch
    experiment in its batch (``observation_kind``), which a point's
    specialization keeps. ``EXACT_READOUTS`` are ``"exact"``, counts are
    ``"sampled"`` and ``estimated_observable`` is ``"provider"``. A
    classical routine (``host_scalars``) and a batch whose range axes have
    no point are no visit. The result is ``()`` when a declaration leaves a
    readout open: a batch without a readout kind, as an outer batch, and a
    direct experiment of a Method that overrides
    ``Method.specialize_experiment``, which may change that readout at each
    point. Only the declarations are read, so no point is resolved and the
    Program is not admitted.
    """
    from nwqlib.algorithms.protocol import Method
    from nwqlib.resources.records import READOUT_NAMES

    specialized = type(plan.method).specialize_experiment is not Method.specialize_experiment
    nodes, kinds = None, set()
    for experiment in plan.experiments:
        if experiment.batch is None:
            kind = experiment.observation.kind
            if kind == "host_scalars":
                continue
            if specialized:
                return ()
        else:
            if nodes is None:
                nodes = {item.id: item.node for item in plan.construction.program.definitions}
            batch = nodes.get(experiment.batch)
            if not all(len(range(axis.start, axis.stop, axis.step)) for axis in getattr(batch, "axes", ())):
                continue
            kind = getattr(batch, "observation_kind", None)
            if kind is None:
                return ()
        kinds.add("exact" if kind in EXACT_READOUTS else "provider" if kind == "estimated_observable"
                  else "sampled")
    return tuple(name for name in READOUT_NAMES if name in kinds)


class Realization(Record):
    """One experiment of a Plan with every parameter value bound, referring to the Plan by its content hash.

    `Plan.resolve` returns it. `PreparedArtifact.realization` records the one
    a preparation used. It refers to the [Plan](../glossary.md#plan) by
    `plan_id` and does not contain it, so a Plan with N experiments is stored
    once, not once in each of its N `Realization` records.

    Loading a Realization alone does not check it against its Plan.
    `validate_plan(plan)` checks that `plan` is the referenced Plan and that
    the bindings are the ones `Plan.resolve` returns. It then returns the
    experiment.

    Attributes:
        plan_id: Content hash of the Plan.
        experiment: Name of one of the Plan's experiments.
        bindings: Default `()`. Every Program parameter value of the
            experiment, in parameter-name order.
    """

    plan_id: ContentID
    experiment: Text
    bindings: tuple[Binding, ...] = ()

    @model_validator(mode="after")
    def _choices(self):
        if len({item.parameter for item in self.bindings}) != len(self.bindings):
            raise ValueError("duplicate realization binding")
        return self

    def _selected_program(self, plan: Plan):
        """Validate this Realization against the Plan once and return its experiment and Program."""
        if self.plan_id != plan.content_id:
            raise ValueError("realization requires its exact immutable Plan")
        selected, program = plan._resolve_selection(self.experiment, self.bindings)
        if self.bindings != program.bindings:
            raise ValueError("Realization must store canonical effective bindings; use Plan.resolve")
        return selected, program

    def validate_plan(self, plan: Plan) -> Experiment:
        """Check this Realization against `plan` and return its experiment, without traversing the experiment table."""
        return self._selected_program(plan)[0]

    def _selected_construction(self, plan: Plan):
        if self.plan_id != plan.content_id:
            raise ValueError("realization requires its exact immutable Plan")
        selected, construction = plan._selected_construction(self.experiment, self.bindings)
        if self.bindings != construction.program.bindings:
            raise ValueError("Realization must store canonical effective bindings; use Plan.resolve")
        return selected, construction

    def selected_construction(self, plan: Plan) -> SelectedConstruction:
        """Return the construction of this point, derived with the same merge rule for its bindings."""
        return self._selected_construction(plan)[1]

    def resolved_observation(self, plan: Plan) -> tuple[str, ObservationSpec]:
        """Return the setting label and readout of this point, before any bytes are set aside for its data.

        The point is resolved through the Plan's cache and its Program's
        stored readiness, so repeated calls for the point in the cached
        resolution (and, for a batch amplitude readout, in the cached
        construction) repeat neither the Method's checks of the point nor
        the Program checks. A point that is not in the cache is resolved and
        checked again. A caller that already holds the point's Experiment
        and SelectedConstruction calls ``Experiment._resolved_observation``
        with an ``_Admission`` of that construction's Program
        (``_Admission.admitted``) and its content hash.
        """
        selected, program = self._selected_program(plan)
        if selected.batch is None:
            return selected.setting, selected.observation
        admission = _Admission(program)
        admission.admitted().require_ready()
        construction_id = (self.selected_construction(plan).content_id
                           if (admission.nodes[selected.batch].observation_kind == "probabilities"
                               and selected.readout.amplitudes is not None) else None)
        return selected._resolved_observation(admission, construction_id=construction_id)


# Backend seeds are drawn as uint32 (RandomStreams.next_seed) and
# RuntimeOptions admits exactly that domain, with no offset or wraparound.
# Registered in ENGINEERING_CONSTANTS.md. Revisit with a changed backend seed
# domain.
MAX_RUNTIME_SEED = 2**32 - 1


class RuntimeOptions(Record):
    """The uint32 backend seed that one preparation used, saved with it."""

    seed: Annotated[StrictInteger, Field(ge=0, le=MAX_RUNTIME_SEED)]
