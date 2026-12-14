"""Execution records that need no quantum SDK, and the entry points that prepare and run a Plan."""

from collections.abc import Mapping
from enum import Enum
from hashlib import sha256
from math import inf
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Literal
from uuid import uuid4

import numpy as np
from pydantic import AwareDatetime, Field, PrivateAttr, StrictBool, model_validator

from nwqlib._limits import physical_memory_bytes
from nwqlib._validation import (
    AER_STATEVECTOR_ROUNDOFF_PER_OPERATION,
    MAX_COUNT,
    NWQSIM_CPU_SV_ROUNDOFF_PER_OPERATION,
    add_up as _add_up,
    exact_probability_window,
    native_state_error,
    validate_normalized_mass,
)
from nwqlib._phase_product import corrected_mass_window, corrected_state_error
from nwqlib.core.planning import MAX_RUNTIME_SEED, ObservationSpec, Realization, RuntimeOptions, reducer_outputs
from nwqlib.core.records import StrictInteger, ContentID, Nonnegative, PositiveInt, Real, Record, Source, Text
from nwqlib.artifacts import ArtifactManifest, ReadoutArray, UnavailableOutput, probability_readout
from nwqlib.evidence.error_model import FramedFact
from nwqlib.ir import Binding
from nwqlib.operators.access import Count
from nwqlib.problems.inputs import PhysicalScale

if TYPE_CHECKING:
    from nwqlib._prepared_execution import PreparedHandle, Run, prepare_experiment, submit_experiment, submit_detached, refresh_submissions
    from nwqlib._remote_preparation import refresh_preparation


__all__ = ["ExecutionMode"]


class ExecutionMode(str, Enum):
    """Supported execution modes for algorithm runs.

    The execution mode is part of the public result metadata so reports can
    distinguish exact simulation, measured execution, provider estimates and
    non-circuit theory paths.
    """

    STATEVECTOR = "statevector"
    SHOTS = "shots"
    ESTIMATED = "estimated"
    THEORY = "theory"


class RegisterMap(Record):
    """Declared register name and its bit positions in the corresponding layout, least significant first.

    Attributes:
        name: Register name in the associated logical or backend layout.
        bits: Ordered global bit positions belonging to that register.
    """

    name: Text
    bits: tuple[Count, ...]


class LogicalPreparationReceipt(Record):
    """Counts from building the logical circuit of the parent record's construction, saved so the build is not repeated.

    These are the counts that lowering (building the Qiskit circuit) already
    measured, kept so that inspection and reopening never lower again.
    dynamic_visits counts the visits of checked dynamic IR nodes, not native
    gates. reserved_work is the value of the size formula for the dynamic
    nodes and definitions, plus the instructions appended while the circuit
    was built by copying gate definitions that already existed. At present
    these are the definitions of the multi-controlled RY gates that the
    adjoints of ADAPT's `"vacuum_restore"` pair construction copy. Each
    preparation counts the copies its own construction made. Preparations
    that are pending together, before any of their records is saved, each
    build such an adjoint and count it, and `max_total_circuits` bounds how
    many the Run prepares. Once a record that counts an adjoint is saved,
    later preparations in the same open Run reuse it without counting it
    again, and a reopened Run counts it when it builds it again. The copies
    of a failed or cancelled preparation, like the rest of its
    construction work, enter no record. reserved_work is None when a
    definition that the circuit reaches has unknown construction work, such
    as the controlled query of a supplied gate whose definition was not
    built at planning. No Run limit applies to reserved_work, and it is not
    measured CPU time or memory. defined_selections are the native definition templates actually
    built, including cached bases, and are not counts of specializations or
    operations. The exact call arguments remain in the Realization that
    planning chose. evidence names the Method data that the construction
    used and that the Method keeps in its context, such as the identity of
    the QLS phase record whose angles the circuit holds, so analysis can
    tell which data produced an observation. It is empty when the
    construction used none.
    """

    dynamic_visits: Count
    reserved_work: Count | None
    defined_selections: tuple[ContentID, ...]
    evidence: tuple[Text, ...] = ()


class CountsSampling(Record):
    """How the backend actually samples counts, separate from an assumed statistical model.

    With fixed_seed, the backend resets its sampling stream to seed on every
    call. With fresh, every call draws new samples, and the job coordinates
    identify the data without establishing that the samples are independent
    and identically distributed or stationary. unknown supplies neither
    assumption. On hardware, RuntimeOptions.seed can affect the compilation
    alone.
    """

    kind: Literal["fixed_seed", "fresh", "unknown"]
    seed: Annotated[Count, Field(le=MAX_RUNTIME_SEED)] | None = None

    @model_validator(mode="after")
    def _seed_role(self):
        if (self.kind == "fixed_seed") != (self.seed is not None):
            raise ValueError("only fixed-seed sampling has an effective sampling seed")
        return self


class NativeDepth(Record):
    """The native two-qubit depth of one prepared circuit on its backend target, or the reason it is unavailable.

    `nwqlib.backends.inspection.inspect_native_depth` computes it from a
    prepared circuit and the instruction support of the backend's target, and
    the preparation record of that circuit keeps the backend's result
    (`PreparedArtifact.native_depth`). A recorded depth is qualified only when
    the backend also establishes that the provider executes the submitted
    circuit without changing it. A provider change can keep the circuit's
    unitary and still change its depth: gate folding turns one CX, of
    two-qubit depth 1, into three consecutive CX gates on the same qubits,
    whose product is the same CX but whose depth is 3, and twirling and
    dynamical decoupling change gates. IBM Runtime qualifies the depth of counts
    (SamplerV2) only when dynamical decoupling, gate twirling and measurement
    twirling are off, and never that of a provider estimate (EstimatorV2),
    whose observable is measured with circuits that the provider builds. A
    qualified depth describes only that one prepared circuit, not other
    settings of the same Plan, and only the operations inside it. The
    experiments of one compiled template, or of one circuit folded from it,
    run the same gates on the same qubits with their own parameter values,
    so their depth is that of the circuit bound to its first row. The
    provider's qubit initialization before each shot and the delay between
    shots are outside the circuit. The depth leaves them out and says nothing
    about their duration or cost.

    The native two-qubit depth is the largest sum of weights along a
    dependency path of the circuit: weight 1 for each native two-qubit gate
    and 0 for every other operation. Every operation, barriers and
    measurements included, orders the qubits and classical bits it touches,
    so a later gate cannot run in parallel with an earlier one across a
    barrier or a shared classical bit. The depth counts gates. It gives no
    duration, waiting time or decoherence.

    Attributes:
        qualified: Whether the depth values below describe the circuit that
            executes. They do only when every operation of the circuit is a
            gate of the target on one or two qubits that the target supports
            on those physical qubits, a single-qubit measurement, a reset, a
            delay with a numeric duration or a barrier, and the circuit has no
            unbound parameters, control flow, classical stores or classical
            variables. In a preparation record, the backend must also have
            established that the provider executes the circuit unchanged.
        reason: Why the depth is not qualified, or `None` when it is.
        native_two_qubit_depth: The native two-qubit depth, `0` for a
            circuit without two-qubit gates. `None` when not qualified. A
            requested depth limit compares this value.
        total_native_depth: The depth with weight 1 for every native one- or
            two-qubit gate, measurement, reset and delay, and weight 0 for a
            barrier, whose ordering of its qubits is kept. It is reported
            only, and no limit uses it. `None` when not qualified.
        native_two_qubit_gates: The number of native two-qubit gates. It can
            exceed `native_two_qubit_depth`, because gates on disjoint qubits
            can run in parallel. `None` when not qualified.
        width: The number of qubits of the circuit that executes
            (`num_qubits`), idle qubit positions of the device included and
            classical bits excluded. It is not the logical system width plus
            ancillas. It is recorded also when the depth is not qualified, and
            it is reported only.
    """

    qualified: StrictBool
    reason: Text | None = None
    native_two_qubit_depth: Count | None = None
    total_native_depth: Count | None = None
    native_two_qubit_gates: Count | None = None
    width: Count

    @model_validator(mode="after")
    def _qualified_values(self):
        """Keep a reason and the depth values exclusive, so an unqualified record carries no depth."""
        values = (self.native_two_qubit_depth, self.total_native_depth, self.native_two_qubit_gates)
        if (self.reason is None) != self.qualified or any((value is None) == self.qualified for value in values):
            raise ValueError("a qualified native depth has its three values and no reason, "
                             "and an unqualified one has a reason and no values")
        return self


# Derived per-instruction roundoff constant of each exact statevector target,
# keyed by PreparedArtifact.target.name (_validation.py derives both).
_ROUNDOFF_PER_OPERATION = {
    "aer_statevector": AER_STATEVECTOR_ROUNDOFF_PER_OPERATION,
    "nwqsim_cpu_sv": NWQSIM_CPU_SV_ROUNDOFF_PER_OPERATION,
}


class TemplateBinding(Record):
    """The parameter values that bind a compiled template circuit to one point of a Plan whose experiments are fixed in advance.

    A point is an experiment, or one combination of values of an
    experiment's range axes. A backend that binds parameterized circuits
    (IBM Runtime and Aer) compiles one template for each group of points of
    such a Plan whose circuits differ only in rotation angles
    (`Method.row_templates`). Each point keeps its own preparation record
    with this binding, and the records of one template share its `snapshot`
    and saved circuit (`payload`).

    IBM fractional gates run RZZ(θ) only for 0 ≤ θ ≤ π/2. When the compiled
    template keeps RZZ angles that are parameters, each point runs a
    circuit made from the compiled one in which every such angle is folded
    into that range, without compiling again
    ([`IBMRuntimeBackend`][nwqlib.backends.ibm_runtime.IBMRuntimeBackend],
    `use_fractional_gates`). The points that need the same correction
    gates (`correction`) share one such circuit, its `snapshot` and its
    saved copy (`payload`). The compiled template is saved once (`base`).

    `correction`. It holds one digit `2c + b` for each distinct
    parameterized RZZ angle. For this point's angle θ = kπ + r with
    -π/2 ≤ r ≤ π/2, b is 1 when r < 0 (an X gate before and after RZZ(|r|))
    and c is k mod 2 (an RZ(π) gate on each of the two qubits).

    Attributes:
        key: The Method's identifier of the template's gate sequence and
            readout (`RowTemplate.key`).
        parameters: Names of the parameters of the circuit that this
            point runs, in the order of `values` and of the columns of
            the provider's binding array. With a `correction`, they are the
            compiled template's parameters that the folded circuit still
            uses, one angle for each distinct parameterized RZZ angle and one
            global-phase parameter.
        values: This point's value of each parameter. With a
            `correction`, the angles are the folded RZZ angles and the
            global-phase parameter is a multiple of π/2.
        compiled: Whether this record's preparation compiled the template.
            The other records of the template use that compiled circuit,
            bound directly or through a circuit folded from it, without
            compiling or building it again, so their
            `construction_work_reserved` is zero.
        correction: Default `None`. For a compiled template with
            parameterized RZZ angles, one digit `2c + b` for each distinct
            such angle, in the order of its first gate in the compiled
            template. It is `None` when the compiled template has no
            parameterized RZZ angle, and then the point binds the compiled
            template itself. See `correction` above.
        base: Default `None`. Where the compiled template is saved, from
            which a later preparation builds the circuit of a correction not
            yet used, for records with a `correction` in a Run saved to a
            folder. Otherwise `None`.
    """

    key: Text
    parameters: tuple[Text, ...]
    values: tuple[Real, ...]
    compiled: StrictBool
    correction: Text | None = None
    base: "PayloadRef | None" = None

    @model_validator(mode="after")
    def _columns(self):
        """One value per distinct parameter name, and a saved compiled template only for a folded circuit."""
        if len(set(self.parameters)) != len(self.parameters) or len(self.values) != len(self.parameters):
            raise ValueError("a template binding has one value for each distinct parameter")
        if self.base is not None and self.correction is None:
            raise ValueError("only a folded template binding names its saved compiled template")
        return self


class PreparedArtifact(Record):
    """The preparation record of one circuit or classical computation: what was built, for which target, and its roundoff bounds.

    `run.data.receipts` and `result.data.receipts` hold one per preparation.
    The record describes the prepared circuit and holds no executable bytes.
    Reading this record loads no circuit data. The fields below are
    read-only.

    `snapshot` names a circuit built in this process and is not a verified
    hash of a file. `target` and `compiler` are recorded when the circuit is
    prepared. The concrete parameter values (`realization`) are kept through
    failed attempts and the reopening of a saved Run. Recovering them
    therefore needs no completed observation and no guess of a default
    point.

    `native_operations`. For a coherent statevector readout on Aer,
    including a trajectory, the count is the number of backend evolution
    operations that execute. This includes every executed operation of a
    readout view (a basis change applied before a point's readout) and of
    its inverse.

    The count includes no save instruction, because a save evaluates or
    copies the current state and adds no state error to the continuing
    state. It is not multiplied by the number of saved labels or points, and
    one whole-trajectory count gives a conservative window for every point.

    On Aer, for a body with control flow and for sampled counts, it counts
    every instruction of the prepared backend circuit. Other adapters state
    their own count.

    `population`. The values mean:

    - For an exact readout, `"unconditional"` means that no measurement or
      reset precedes it.
    - `"native_conditioned"`, possible only for Pauli expectation and
      probability readouts, marks a preceding measurement or reset that can
      condition the simulator state from which the readout is computed.
    - `"unknown"` means that the conditioning could not be established, for
      example after unresolved control flow.

    Every other readout kind, including sampled counts, and every classical
    routine use `"unconditional"`.

    `statevector_roundoff`. For a state ``z`` before correction and its
    saved value ``z_saved``, the pair ``(t, e)`` bounds their 2-norm
    distance modulo one global phase by ``t * ||z||_2 + e``. Thus ``t`` is
    relative to the input norm, and ``e`` is an absolute 2-norm allowance.
    The bound is included in the error of every user of this execution's
    saved statevectors (``saved_state_error`` and
    ``saved_state_probability_window``).

    ``(0.0, 0.0)`` denotes an assessed zero-error operation, including no
    product or multiplication by the represented factor ``(1.0, ±0.0)`` under
    the classical arithmetic model.

    `initial_state_error`. Aer sets the state vector ``v`` directly as its
    initial state on a noiseless statevector target when a direct state
    preparation is the circuit's first instruction and is executed, that is,
    the readout observes the state after it. The value bounds both the
    2-norm distance from ``v`` to the unit state ``v/||v||_2`` and the
    deviation of its total probability from one.

    ``probability_window`` and ``state_error`` add ``initial_state_error``
    to their bounds for the other operations. The value is computed from
    ``v`` with exact rational arithmetic and rounded upward
    ([Engineering constants](../ENGINEERING_CONSTANTS.md#probability-windows-of-exact-execution)).

    `native_depth`. IBM Runtime records it for its compiled circuit, and the
    depth is [qualified](../ibm.md#native-two-qubit-depth) only for counts
    that keep the provider's dynamical decoupling and twirling off
    (`IBMRuntimeBackend.options_json`). The other backends record `None`.
    With a requested native-depth limit, a circuit is rejected before
    submission when its depth is not qualified, or when a package version in
    `environment` differs from the installed one
    (`nwqlib.backends.inspection.check_native_depth_cap`).

    `template`. With a template, `snapshot`, `payload`, `native_operations`,
    `native_depth` and `environment` describe the circuit that this
    experiment runs. That circuit is the compiled template, or with
    `template.correction` the circuit folded from it for that correction.
    The target, compiler, native layouts and options are those of the
    compilation, and `runtime` is the seed that compiled the template.

    Attributes:
        schema_version: Fixed `10`. Version of the saved record format.
        execution: `"quantum_circuit"` or `"host_kernel"`, the kind of
            preparation.
        plan_id: Content hash of the Plan.
        realization_id: Content hash of `realization`.
        realization: The experiment and its concrete parameter values, kept
            even before any result exists.
        construction_id: Content hash of the construction used for this
            preparation.
        snapshot: Name of the circuit built in this process, not a hash of
            its bytes.
        target: The backend target (`Source`) when the circuit was prepared.
        compiler: The compiler or preparation code (`Source`).
        runtime: The runtime seed and backend preparation options in effect.
        observation: The readout
            ([`ObservationSpec`][nwqlib.core.planning.ObservationSpec]).
        quantum_layout: Layout of the logical quantum registers.
        classical_layout: Layout of the logical classical registers.
        native_basis: Gate names after preparation. Most backends record the
            gates of their target. IonQ records the gates that this circuit
            uses, so two circuits of one IonQ configuration can differ here.
        environment: Versions of the packages used by the preparation
            (`Source` records).
        preparation_time: Time of the preparation.
        construction_work_reserved: Circuit construction work counted before
            execution, in work units: `logical.reserved_work` of the record
            that built the circuit, including the definitions that its own
            construction copied (`LogicalPreparationReceipt`), and zero for a
            record that binds an already compiled template. It is `None` when
            that work is unknown.
        logical: Record of how the logical circuit was built, or None for a
            classical preparation.
        native_operations: Prepared operation count, or None when unavailable.
            See `native_operations` above.
        host_preparation_work_reserved: Setup work of the classical
            computation counted for this preparation.
        selected_kernel_id: Content hash of the classical computation's
            declaration, or None for a circuit.
        transformation: Description of how the planned circuit was turned
            into the backend's circuit.
        population: The recorded conditioning of an exact readout, in which
            the simulator computes probabilities, Pauli expectation values or
            amplitudes without shot sampling, subject to numerical rounding.
            The value is `"unconditional"`, `"native_conditioned"` or
            `"unknown"`. See `population` above.
        payload: Where the backend's circuit bytes are saved, or None. It
            holds no bytes itself.
        native_quantum_layout: Layout of the compiled quantum registers.
        native_classical_layout: Layout of the compiled classical registers.
        logical_to_native: The compiled wire of each logical wire, in order.
        backend_configuration_id: Content hash of the backend configuration,
            or None for classical execution.
        counts_sampling: How the counts are sampled (`CountsSampling`), or
            None for other readouts.
        provider_options_json: The provider settings in effect, saved without
            credentials. For IBM Runtime it is the request of
            `IBMRuntimeBackend.options_json` with the defaults that preparation
            writes in, and every job of the preparation is sent with these
            settings, also after the Run is reopened.
        probability_window_exclusions: Labels of the backend operations,
            readout path, simulator version or non-default compiler
            optimization level whose effect the derivation of
            ``probability_window`` does not bound. An empty tuple means that
            the derivation covers the whole execution. None means the
            preparing backend did not assess these labels.
        body_length: Number of bound logical operations of the planned
            body, the largest trajectory boundary, recorded for a trajectory,
            and None otherwise.
        boundaries: Resolved boundary of each trajectory point in declaration
            order, with the end-position shorthand resolved before backend
            preparation, and empty for other readouts.
        statevector_roundoff: The bound ``(t, e)`` on the error of the
            classical phase correction of this execution's saved
            statevectors, the componentwise maxima over the record's saved
            states. It is ``None`` when the classical correction was not
            assessed. See `statevector_roundoff` above.
        initial_state_error: Upper bound on ``| ||v||_2**2 - 1 |`` for the
            state vector ``v`` that the simulator set directly as its initial
            state, in place of building the circuit of a direct state
            preparation, or `None` when no state was set directly. See
            `initial_state_error` above.
        native_depth: The native two-qubit depth of the prepared circuit on
            the backend's target (`NativeDepth`), computed once at preparation
            and kept unchanged after the Run is reopened. It is `None` when
            the backend did not compute it. See `native_depth` above.
        template: The values that bind this point (an experiment, or one
            combination of its range-axis values) to a compiled template
            circuit shared with other points
            ([`TemplateBinding`][nwqlib.execution.TemplateBinding]), or `None`
            for a circuit prepared for this point alone. See `template` above.
    """

    schema_version: Literal[10] = 10
    execution: Literal["quantum_circuit", "host_kernel"] = "quantum_circuit"
    plan_id: ContentID
    realization_id: ContentID
    realization: Realization
    construction_id: ContentID
    snapshot: Text
    target: Source
    compiler: Source
    runtime: RuntimeOptions
    observation: ObservationSpec
    quantum_layout: tuple[RegisterMap, ...]
    classical_layout: tuple[RegisterMap, ...]
    native_basis: tuple[Text, ...]
    environment: tuple[Source, ...]
    preparation_time: Text
    construction_work_reserved: Count | None
    logical: LogicalPreparationReceipt | None
    native_operations: Count | None
    host_preparation_work_reserved: Count = 0
    selected_kernel_id: ContentID | None = None
    transformation: Text
    population: Literal["unconditional", "native_conditioned", "unknown"]
    payload: "PayloadRef | None" = None
    native_quantum_layout: tuple[RegisterMap, ...] = ()
    native_classical_layout: tuple[RegisterMap, ...] = ()
    logical_to_native: tuple[Count, ...] = ()
    backend_configuration_id: ContentID | None = None
    counts_sampling: CountsSampling | None = None
    provider_options_json: Text | None = None
    probability_window_exclusions: tuple[Text, ...] | None = None
    body_length: Count | None = None
    boundaries: tuple[Count, ...] = ()
    statevector_roundoff: tuple[Nonnegative, Nonnegative] | None = None
    initial_state_error: Nonnegative | None = None
    native_depth: NativeDepth | None = None
    template: TemplateBinding | None = None

    @property
    def probability_window(self) -> float:
        """The allowed absolute difference between one and the sum of the probabilities in one complete distribution from this execution's exact readout.

        The window is

            max(1e-12, (c*G + 2**(n+1) + 10)*u)

        plus ``initial_state_error`` when the initial state was set directly.
        Here G is the number of backend operations, n the circuit width, c the
        executing simulator's per-instruction constant and ``u = 2**-53``.
        [Engineering constants](../ENGINEERING_CONSTANTS.md) derives the
        formula.

        A target without a derived constant of its own uses Aer's, the larger
        one. Classical preparations and unknown counts keep the fixed floor
        ``1e-12``.
        """
        per_operation = _ROUNDOFF_PER_OPERATION.get(self.target.name, AER_STATEVECTOR_ROUNDOFF_PER_OPERATION)
        return _add_up(exact_probability_window(self.native_operations, len(self.logical_to_native),
                                                per_operation=per_operation), self.initial_state_error)

    def state_error(self, resolved=()):
        """Return ``(delta, None)`` for this execution's final-state budget, or ``(None, reason)``.

        delta is the [state budget](../glossary.md#state-budget) of the final
        state. It is ``native_state_error`` of the backend operation count
        with the target's derived per-instruction constant, a first-order
        bound on

            ||psi_hat - exp(i phi) psi||_2

        against the unitary backend circuit, plus ``initial_state_error`` when
        the initial state was set directly. Here ``psi_hat`` is the computed
        state, ``psi`` is the ideal unit state of that circuit and ``phi`` is
        one common global phase.

        delta describes distance modulo one common global phase. It does not
        bound the exact prefix phase, the summation that accumulates the
        prefix phase of a saved state, the subtraction forming its correction
        angle, or a phase-defined amplitude. The users of a saved statevector
        use ``saved_state_error``.

        delta exists only when the derivation covers the whole execution, that
        is, when all of these hold:

        - the preparation is a circuit on a target with a derived constant
        - the operation count is known
        - ``probability_window_exclusions`` are assessed and all in
          ``resolved``, the labels whose effect the caller's own readout
          bounds

        Unlike ``probability_window``, an unknown count or target gets no
        default constant and no floor. The budget enters the bound on
        differences of point probabilities, which QHD uses for the tie window
        of its most probable point.

        The Aer constant that ``probability_window`` takes for an unknown
        target has no derivation for that target. When the count is unknown,
        the ``1e-12`` floor of ``probability_window`` sets the allowed absolute
        difference between one and the sum of the probabilities in one
        exact-readout distribution. That floor is a validation convention, not
        a derived state-error bound, so neither fallback supplies delta.
        """
        per_operation = _ROUNDOFF_PER_OPERATION.get(self.target.name)
        if self.execution != "quantum_circuit" or per_operation is None:
            return None, f"no derived per-instruction roundoff for target {self.target.name}"
        if self.native_operations is None:
            return None, "unknown native operation count"
        if self.probability_window_exclusions is None:
            return None, "roundoff exclusions were not assessed"
        unresolved = sorted(set(self.probability_window_exclusions) - set(resolved))
        if unresolved:
            return None, "outside the roundoff derivation: " + ", ".join(unresolved)
        return _add_up(native_state_error(self.native_operations, per_operation), self.initial_state_error), None

    def saved_state_error(self, resolved=()):
        """Return ``(delta_saved, reason)``: ``state_error(resolved)`` after the classical correction of a saved state.

        With ``(t, e)`` the record's ``statevector_roundoff``,

            delta_saved = delta + t (1 + delta) + e

        Like ``state_error``, it is a distance modulo one common global phase,
        conditional on the backend's first-order model.

        It returns the unavailable reason of ``state_error`` unchanged when
        delta is unavailable. It returns an unavailable reason for the missing
        assumption when the classical correction was not assessed.

        Code that reads a saved statevector uses it. Probability and Pauli
        readouts that the backend saves directly keep ``state_error``, since
        their buffers undergo no classical correction.
        """
        if self.statevector_roundoff is None:
            return None, "saved-state host correction was not assessed"
        delta, reason = self.state_error(resolved)
        return corrected_state_error(delta, self.statevector_roundoff), reason

    @property
    def saved_state_probability_window(self):
        """``probability_window`` propagated through the classical correction of a saved state, or None.

        With ``omega`` equal to this record's ``probability_window`` and
        ``(t, e)`` its ``statevector_roundoff``, the window is

            omega_saved = omega + (2t + t**2)(1 + omega) + 2(1 + t)(1 + omega) e + e**2

        An unassessed correction gives None, not the uncorrected window, so
        the check of a total probability gets no finite allowance.
        """
        if self.statevector_roundoff is None:
            return None
        return corrected_mass_window(self.probability_window, self.statevector_roundoff)

    @model_validator(mode="after")
    def _execution_kind(self):
        """Keep the records of classical routines and of circuits disjoint, so neither can carry the other's facts.

        The record of a classical routine names its kernel and carries no lowering,
        layout, native basis, payload, backend or population other than
        unconditional. The record of a circuit carries its record of logical
        lowering (``LogicalPreparationReceipt``) and no host fields. A counts
        record must state how its counts are sampled.
        """
        if (self.observation.kind == "counts") != (self.counts_sampling is not None):
            raise ValueError("counts preparations require their actual sampling semantics")
        if self.realization.plan_id != self.plan_id or self.realization.content_id != self.realization_id:
            raise ValueError("prepared receipt must keep its exact Plan and Realization")
        if self.execution == "host_kernel":
            if (self.selected_kernel_id is None or self.logical is not None or self.native_operations is not None
                    or self.quantum_layout or self.classical_layout or self.native_basis
                    or self.construction_work_reserved != 0 or self.observation.kind != "host_scalars"
                    or self.population != "unconditional" or self.payload is not None
                    or self.native_quantum_layout or self.native_classical_layout or self.logical_to_native
                    or self.backend_configuration_id is not None or self.provider_options_json is not None
                    or self.probability_window_exclusions is not None or self.native_depth is not None
                    or self.template is not None):
                raise ValueError("host preparation cannot fabricate quantum lowering or population")
        elif (self.logical is None or self.selected_kernel_id is not None
              or self.host_preparation_work_reserved or self.observation.kind == "host_scalars"):
            raise ValueError("quantum preparation requires its native logical receipt")
        if self.observation.kind == "trajectory":
            if self.body_length is None or self.boundaries != self.observation.boundaries(self.body_length):
                raise ValueError("a trajectory receipt records its body length and every resolved point boundary")
        elif self.body_length is not None or self.boundaries:
            raise ValueError("only a trajectory receipt records point boundaries")
        return self


class PayloadRef(Record):
    """Key, format and byte count of a locally saved payload, without a check of its content.

    key locates one saved input or an output file already identified by its
    content hash. Loading these metadata does not load a provider SDK.
    """

    format: Text
    key: Text
    bytes: Count


class PauliValue(Record):
    """One exact Pauli expectation. Its unit bound depends on the executed circuit's
    roundoff and is checked against the preparation record by
    ObservationChunk.validate_unit_bound."""

    kind: Literal["pauli"] = "pauli"
    label: Text
    value: Real


class CountBin(Record):
    """One raw outcome count. In bits, classical bit 0 is the rightmost character."""

    kind: Literal["count"] = "count"
    bits: Text
    count: Count


class EstimateValue(Record):
    """The expectation value a provider estimated for one weighted Pauli observable, with the provider's reported uncertainty.

    It answers an `ObservableEstimateSpec`, and `ExpectationAnalysis.estimates`
    holds the estimates of an Expectation run. The `standard_error` is the
    uncertainty value that the provider reported. NWQLib does not verify its
    statistical interpretation. NWQLib's error budget excludes provider
    processing and hardware error, so the standard error is not total
    physical error or a certified bound. Settings that the provider applied
    without reporting them, extra shots and billing remain unknown.

    Attributes:
        kind: Fixed `"estimate"`.
        estimate_id: Content hash of the `ObservableEstimateSpec`, which fixes
            the original coefficients and the requested precision.
        value: Finite estimate, of either sign, in the original units of the
            observable's coefficients.
        standard_error: Nonnegative uncertainty that the provider reported
            for the estimate, or `None` when `uncertainty_unavailable` gives
            the reason.
        uncertainty_unavailable: Reason the standard error is unavailable, or
            `None`.
        uncertainty_source: `Source` naming where the uncertainty comes from,
            the versions of the software that computed it and what NWQLib
            states about it.
        requested_options_json: JSON text of the options passed to the
            provider's estimator.
        provider_metadata_json: JSON text of the settings and usage that the
            provider returned for the job and its input, with the raw
            uncertainty values it reported.
    """

    kind: Literal["estimate"] = "estimate"
    estimate_id: ContentID
    value: Real
    standard_error: Nonnegative | None
    uncertainty_unavailable: Text | None
    uncertainty_source: Source
    requested_options_json: Text
    provider_metadata_json: Text

    @model_validator(mode="after")
    def _uncertainty(self):
        if (self.standard_error is None) != (self.uncertainty_unavailable is not None):
            raise ValueError("provider estimate requires reported standard error or its explicit unavailable reason")
        return self


class ProbabilityArrays(Record):
    """The saved form of one probability marginal, with its array manifests and scalar summaries.

    Probability readouts save their numerical values in binary arrays. The
    observation chunk contains the array manifests, the outcome layout and
    scalar summaries of the probabilities. Dense probabilities use outcome positions as
    indices: ``probabilities`` has shape ``(D,)``, ``D = 2**width``, and every
    outcome exists by position, including exact zeros. Sparse probabilities
    use sorted unique integer indices: ``indices`` has shape ``(s,)`` for a
    width of at most 64, or ``(s, W)`` packed words with ``W =
    ceil(width/64)``, word zero least significant, and ``probabilities`` holds
    the ``s`` strictly positive values. The first selected probability qubit is
    least significant in the outcome index. The arrays are saved with the
    chunk (``artifacts.ReadoutArray``). The summaries are computed once, when
    the arrays are saved, from the bytes that are hashed
    (``artifacts.probability_readout``), which also checks the values, so
    loading checks this layout and the manifests' associations and rereads no
    value. The saved-entry count D of a dense marginal and its nonzero count
    s are different quantities. The unit check compares ``mass`` with one
    plus the preparation record's window (``ObservationChunk.validate_unit_bound``).

    Attributes:
        encoding: dense or sparse.
        width: Number of observed qubits.
        entries: Stored entries: ``2**width`` dense, ``s`` sparse.
        nonzero: Number of nonzero stored values.
        mass: ``math.fsum`` of the stored values.
        maximum: Largest stored value, zero when nothing is stored.
        probabilities: Manifest of the float64 values.
        indices: Manifest of the uint64 indices of a sparse marginal, else None.
    """

    kind: Literal["probability_arrays"] = "probability_arrays"
    encoding: Literal["dense", "sparse"]
    width: PositiveInt
    entries: Count
    nonzero: Count
    mass: Nonnegative
    maximum: Nonnegative
    probabilities: ArtifactManifest
    indices: ArtifactManifest | None = None

    @model_validator(mode="after")
    def _layout(self):
        """Require the manifests' components and shapes that the encoding, width and entry counts imply."""
        words = -(-self.width // 64)
        values = self.probabilities.output
        indices = None if self.indices is None else self.indices.output
        dense = self.encoding == "dense"
        if (type(values) is not ReadoutArray or values.component != "probabilities"
                or values.shape != (self.entries,) or self.nonzero > self.entries
                or (dense and (indices is not None or self.entries != 1 << self.width))
                or (not dense and (type(indices) is not ReadoutArray or indices.component != "indices"
                                   or indices.shape != ((self.entries,) if words == 1 else (self.entries, words))
                                   or self.nonzero != self.entries))):
            raise ValueError("probability arrays differ from their encoding, width and entry counts")
        return self


class ScalarValue(Record):
    """A scalar statistic with its frame and availability.

    The classical-routine or amplitude declaration of the Plan and its Method
    fix the statistic's mathematical domain. The encoded_branch frame may denote a
    normalized quantum mass or an unnormalized classical branch norm,
    according to that declaration.
    """

    kind: Literal["scalar"] = "scalar"
    label: Text
    value: Real | None
    frame: Literal["physical", "unit", "encoded_branch"] = "physical"
    unavailable: Text | None = None

    @model_validator(mode="after")
    def _availability(self):
        if (self.value is None) != (self.unavailable is not None):
            raise ValueError("unrepresentable scalar requires an explicit unavailable reason")
        return self


class KernelApplication(Record):
    """One classical numerical call, with its arguments and the raw values it produced.

    A [`VerificationReceipt`][nwqlib.execution.VerificationReceipt] lists
    the calls of one verification in `applications`, and an observation
    computed by a classical routine lists its calls the same way. The
    fields below are read-only.

    Attributes:
        name: Name of the call, distinct within its record, for example
            `reference_error` for the `expm` reference of an LCHS check.
        implementation: The [`Source`][nwqlib.core.records.Source] that
            names the routine, its version, domain and literature reference.
            It describes the routine and cannot load it.
        arguments: The parameters that the Method set for the call, as
            [`Binding`][nwqlib.ir.expressions.Binding] records with distinct
            names, including schedule counts. The LCHS reference records the
            attempted and completed numerical calls here, for example
            `expm_attempts` and `expm_completed`.
        facts: The raw values of the call, each a
            [`FramedFact`][nwqlib.evidence.FramedFact] with its error frame.
            A value the call could not compute keeps the evidence that says
            why.
    """

    name: Text
    implementation: Source
    arguments: tuple[Binding, ...]
    facts: tuple[FramedFact, ...] = ()

    @model_validator(mode="after")
    def _arguments(self):
        if len({item.parameter for item in self.arguments}) != len(self.arguments):
            raise ValueError("application argument names must be distinct")
        return self


def verification_invocation():
    """Identify one explicitly performed verification. Loading never calls this."""
    return str(uuid4())


class VerificationReceipt(Record):
    """The record of one verification: what was checked, the reference, and each numerical call with its raw values.

    `result.verify(checks=...)` returns it as the first element of
    `(receipt, facts)`, and so do `verify_projected`, `verify_energy_shift`
    and `verify_number_sector`. The raw values sit in the `facts` of each
    entry of `applications`. Each returned fact with a value cites this
    verification record through its `fact.evidence.artifact`, which equals
    `receipt.content_id`.

    Loading a saved verification record makes no new `verify` call and
    repeats no computation. A missing verification record does not show
    whether a reference ran. Two verification records do not show that their
    calls were statistically independent. The fields below are read-only.

    Attributes:
        schema_version: Format version of the record, 2.
        plan_id: Content hash of the Plan of the checked Result.
        invocation_id: Identifier of the `verify` call that produced the
            record, which tells two calls with equal inputs apart. It is
            `None` for a record built by hand or of unknown origin.
        result_id: Content hash of the checked Result.
        construction_id: Content hash of the construction of the Plan of the
            checked Result.
        artifact_ids: Content hashes of the saved arrays that the check
            read, distinct. Empty when it read none.
        reference: The [`Source`][nwqlib.core.records.Source] of the
            reference computation or check.
        options_id: Content hash of the options record passed to `verify`.
        applications: The numerical calls, each a
            [`KernelApplication`][nwqlib.execution.KernelApplication] with a
            distinct name.

    Examples:
        Compare an LCHS solution with the matrix exponential, then read the
        raw discrepancy and the call counts from the verification record:

        >>> import numpy as np
        >>> from nwqlib import LinearDynamics, solve
        >>> from nwqlib.algorithms import LCHS
        >>> from nwqlib.algorithms.lchs import LCHSVerification
        >>> A = np.array([[0.4, 0.15], [0.05, 0.25]])
        >>> problem = LinearDynamics(A=A, initial_state=[1.0, 0.0], time=0.1)
        >>> result = solve(problem, method=LCHS())
        >>> checks = LCHSVerification(reference="expm", metric="absolute_l2",
        ...                           threshold=0.01)
        >>> receipt, facts = result.verify(checks=checks)
        >>> call = receipt.applications[0]
        >>> for fact in call.facts:
        ...     print(fact.fact.quantity, fact.fact.value.value)
        reference_error 0.0008214720329520691
        reference_error.reference_norm 0.9608378411789008
        >>> counts = {item.parameter: item.value for item in call.arguments}
        >>> print(counts["expm_completed"], counts["matvec_completed"])
        1 1
        >>> print(facts[0].fact.evidence.artifact == receipt.content_id)
        True
    """

    schema_version: Literal[2] = 2
    plan_id: ContentID
    invocation_id: Text | None = None
    result_id: ContentID
    construction_id: ContentID
    artifact_ids: tuple[ContentID, ...]
    reference: Source
    options_id: ContentID
    applications: tuple[KernelApplication, ...]

    @model_validator(mode="after")
    def _lineage(self):
        """Require distinct targets and application names, and application facts with declared or no evidence.

        A fact whose evidence is this record can exist only after the record
        does, so a fact of an application inside it may carry declared
        evidence or none.
        """
        if len(set(self.artifact_ids)) != len(self.artifact_ids):
            raise ValueError("verification target artifacts must be distinct")
        if len({item.name for item in self.applications}) != len(self.applications):
            raise ValueError("verification application names must be distinct")
        if any(fact.fact.evidence is not None and fact.fact.evidence.status != "declared"
               for application in self.applications for fact in application.facts):
            raise ValueError("raw verification facts must precede their witnessed receipt")
        return self


class ReducedValues(Record):
    """The saved values of one output component of a reduction point, flattened in C order.

    The `values` of a reduction point's `ObservationChunk` hold one record
    per output component that its `Reducer` registers, in component order.
    A float64 component stores ``real``, a complex128 component ``real`` and
    ``imaginary``, and an int64 component ``integers``. The component's
    dtype and shape are those its reducer registers
    (``core.planning.reducer_outputs``), which the `ObservationChunk` checks.

    Attributes:
        kind: Fixed `"reduced"`.
        component: Index of the output component.
        real: Default `()`. Values of a float64 component, or the real parts
            of a complex128 component.
        imaginary: Default `()`. Imaginary parts of a complex128 component.
        integers: Default `()`. Values of an int64 component.
    """

    kind: Literal["reduced"] = "reduced"
    component: Count
    real: tuple[Real, ...] = ()
    imaginary: tuple[Real, ...] = ()
    integers: tuple[StrictInteger, ...] = ()


Statistic = Annotated[PauliValue | CountBin | ProbabilityArrays | ScalarValue | EstimateValue | ReducedValues,
                      Field(discriminator="kind")]

# MAX_COUNT (imported from _validation, which defines the count domain) is the
# largest count and requested shot number an ObservationChunk admits, the
# int64 maximum: ObservationChunk.histogram returns counts as int64 weights.


def _probability_mapping(outcomes, width):
    """The ``(values, indices)`` arrays of a mapping from bit-string key to probability.

    Keys have ``width`` characters of 0 and 1, the rightmost character bit 0
    (the first observed qubit). Values are floats or integers, stored as
    float64. Indices are 1-D uint64 for a width of at most 64, else
    ``(entries, W)`` packed words, word 0 least significant.
    ``artifacts.probability_readout`` checks the values, sorts the indices and
    chooses the stored encoding.
    """
    keys, weights = list(outcomes), list(outcomes.values())
    if any(type(key) is not str or len(key) != width or set(key) - set("01") for key in keys):
        raise ValueError("histogram keys must match the declared little-endian readout width")
    if any(type(weight) is bool or not isinstance(weight, (int, float)) for weight in weights):
        raise ValueError("probabilities are real numbers")
    words = max(1, -(-width // 64))
    if words == 1:
        indices = np.array([int(key, 2) for key in keys], dtype=np.uint64)
    else:
        mask = (1 << 64) - 1
        indices = np.array([[(int(key, 2) >> (64 * word)) & mask for word in range(words)] for key in keys],
                           dtype=np.uint64).reshape(-1, words)
    return np.array(weights, dtype=np.float64), indices


class Histogram:
    """Outcome indices and weights of one probabilities or counts chunk.

    ``ObservationChunk.histogram()`` returns it. Code that reads
    observations can rely on the layout below. All arrays are read-only.

    - ``width``: the readout width w, the number of observed qubits
      (probabilities) or of classical bits over the whole classical layout
      (counts).
    - ``entries``: the number of stored entries, counting any stored zero
      weight, so it is not the number of nonzero weights.
    - ``weights``: a 1-D array with one weight per entry, float64 for
      probabilities and int64 for counts.
    - ``indices()``: for w <= 64, a 1-D uint64 array with one outcome index
      per entry. Bit 0 of an index is the first observed qubit
      (probabilities) or classical bit 0 (counts), which is the rightmost
      character of the chunk's bit-string key. For w > 64 it raises
      ValueError naming the width.
    - ``packed_indices()``: for every w, a 2-D uint64 array of shape
      ``(entries, words)`` with ``words = max(1, ceil(w/64))``. Word 0 holds
      the least significant 64 bits and the padding bits above w are zero.
    - ``index_list()``: the outcome indices as Python integers, for every w.

    Entries keep the order in which the chunk stores them, and nothing is
    sorted. A probability chunk stores one of two marginals
    (``ProbabilityArrays``), so its entries are in increasing index order:

    - a dense marginal by outcome position, every outcome including exact
      zeros, whose indices are formed when they are first requested
    - a sparse marginal with strictly increasing indices of its nonzero
      values

    For a histogram obtained from a validated count chunk, every weight and
    the exact total are in ``[0, 2**63 - 1]``, and the total equals
    ``returned_shots`` and does not exceed the requested shots. Because the
    weights are nonnegative, an int64 sum of this single chunk's weights
    cannot overflow. Totals combined across measurements require an
    overflow-safe accumulation.

    An empty chunk gives ``indices()`` of shape ``(0,)`` and
    ``packed_indices()`` of shape ``(0, words)``.

    Code that builds a Histogram directly must supply inputs that already
    follow this layout. The constructor converts the integers to packed words
    and checks neither the integers against the width nor the weights' dtype,
    shape, values or length. The order, range and total statements above come
    from the validation of an ``ObservationChunk``, so they hold for the
    Histogram that ``ObservationChunk.histogram()`` returns and not
    automatically for one built directly.

    Args:
        width (int): The readout width w of the layout above.
        integers (Sequence[int]): The full outcome integers, one per entry in
            stored order, not split into 64-bit words.
        weights (numpy.ndarray): A 1-D NumPy array with one weight per
            entry, float64 for probabilities and int64 for counts. Its length
            sets ``entries``.
            A weights array that is a view of another array is copied. An
            array that owns its data is kept without a copy and made
            read-only, so the caller can no longer write to it.
    """

    __slots__ = ("width", "_entries", "_weights", "_packed", "_source")

    def __init__(self, width, integers, weights):
        words = max(1, -(-width // 64))
        if words == 1:
            packed = np.array(integers, dtype=np.uint64).reshape(-1, 1)
        else:
            mask = (1 << 64) - 1
            packed = np.array([[(value >> (64 * word)) & mask for word in range(words)] for value in integers],
                              dtype=np.uint64).reshape(-1, words)
        # Views of read-only owners cannot be made writeable again, and the
        # object refuses assignment, so a Histogram that a chunk keeps and
        # hands to every reader stays unchanged. The reshape above returns a
        # view, so its owner is marked too.
        if weights.base is not None:
            weights = weights.copy()
        for array in (packed.base, packed, weights):
            if array is not None:
                array.flags.writeable = False
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "_entries", len(weights))
        object.__setattr__(self, "_weights", weights.view())
        object.__setattr__(self, "_packed", packed.view())
        object.__setattr__(self, "_source", None)

    @classmethod
    def _from_arrays(cls, width, indices, weights):
        """The Histogram of stored readout arrays, as views without a copy.

        ``indices`` is None for a dense marginal, a 1-D uint64 array, or the
        ``(entries, words)`` packed words. The arrays are marked read-only
        before their views are taken, so the views cannot be made writeable.
        """
        histogram = object.__new__(cls)
        object.__setattr__(histogram, "width", width)
        object.__setattr__(histogram, "_entries", len(weights))
        object.__setattr__(histogram, "_source", None)
        histogram._wrap(indices, weights)
        return histogram

    @classmethod
    def _from_source(cls, width, entries, source):
        """A Histogram whose arrays ``source()`` returns, as ``(indices, weights)``, on first access.

        ``width`` and ``entries`` come from the chunk's summaries, so reading
        them reads no payload and forms no index.
        """
        histogram = object.__new__(cls)
        object.__setattr__(histogram, "width", width)
        object.__setattr__(histogram, "_entries", entries)
        object.__setattr__(histogram, "_weights", None)
        object.__setattr__(histogram, "_packed", None)
        object.__setattr__(histogram, "_source", source)
        return histogram

    def _wrap(self, indices, weights):
        for array in (indices, weights):
            if array is not None and array.flags.writeable:
                array.flags.writeable = False
        packed = None if indices is None else indices.reshape(-1, 1) if indices.ndim == 1 else indices.view()
        object.__setattr__(self, "_weights", weights.view())
        object.__setattr__(self, "_packed", packed)

    def _load(self):
        """Read the arrays of a Histogram built from a payload source, once."""
        if self._source is not None:
            self._wrap(*self._source())
            object.__setattr__(self, "_source", None)

    def __setattr__(self, name, value):
        raise AttributeError("a Histogram is read-only")

    @property
    def entries(self):
        return self._entries

    @property
    def weights(self):
        self._load()
        return self._weights

    def indices(self):
        """Return the 1-D uint64 outcome indices, for a width of at most 64."""
        if self.width > 64:
            raise ValueError(f"readout width {self.width} exceeds one 64-bit index; use packed_indices()")
        return self.packed_indices()[:, 0]

    def packed_indices(self):
        """Return the ``(entries, words)`` uint64 outcome indices, word 0 least significant."""
        self._load()
        if self._packed is None:
            # A dense marginal stores outcome j at position j.
            packed = np.arange(self._entries, dtype=np.uint64).reshape(-1, 1)
            packed.base.flags.writeable = False
            object.__setattr__(self, "_packed", packed.view())
        return self._packed

    def index_list(self):
        """Return the outcome indices as Python integers, for every width."""
        self._load()
        if self._packed is None:
            return list(range(self._entries))
        if self._packed.shape[1] == 1:
            return self._packed[:, 0].tolist()
        return [sum(word << (64 * position) for position, word in enumerate(row)) for row in self._packed.tolist()]


class ObservationChunk(Record):
    """One recorded batch of outputs, or the outputs of one trajectory point, as saved with a Run or Result.

    `data.observations.chunks` holds them, and a Method's `analyze` reads
    them, as [Run your own circuit](../own_circuit.md) shows. The outputs
    can be sampled counts, an exact readout (probabilities, Pauli
    expectation values or amplitudes that a simulator computes without shot
    sampling, subject to numerical rounding), a provider's estimate of an
    expectation value, or the results of a classical routine.

    A chunk keeps their sufficient statistics, never one record per shot.
    Chunks of different attempts stay distinct even when their values are
    equal. Their identifiers record where the data came from and are not
    evidence that random measurements are independent.

    Read probabilities and counts with `histogram()`, whose layout
    [`Histogram`][nwqlib.execution.Histogram] states, and build such a chunk
    with `from_histogram`.

    Counts are stored as JSON `CountBin` records. Every count, the exact
    total and the requested shots are at most `2**63 - 1`, the int64 maximum
    of the count weights that `histogram()` returns. A chunk outside that
    range is rejected.

    A probability marginal stores its values in binary arrays. The chunk
    holds one `ProbabilityArrays` record with the array manifests and the
    summary values computed when the arrays were saved. The arrays live in
    the array store of the Run or Result that holds the chunk.

    A chunk from a Run, from `load_run` or `load_result`, or a revision or
    copy of such a chunk reads them from that store. A chunk rebuilt from
    JSON in any other way cannot read its arrays, and its `histogram()`
    raises an error that names the loader to use.

    **Trajectories.** A trajectory stores one chunk per observation point.
    The chunk names its `point` and resolved `boundary`, so a saved value
    maps to its body, point and preparation record after reloading. The
    chunk's `observation` is `ObservationSpec.point_observation` of the
    point, and `trajectory_id` is the content hash of the full declaration.
    Joining the chunk to its preparation record, in `validate_unit_bound`
    and when the Run records the chunk, checks both `observation` and
    `trajectory_id`.

    Point chunks share the completion, preparation, shots and backend work
    of the execution that produced them. The chunks of one execution share
    its run, attempt and job, and differ in `chunk`. A missing point makes
    the quantity that depends on it incomplete. It never causes the shared
    prefix to be run again in analysis or loading.

    A trajectory stores one full declaration in its preparation record and
    one row per point, with only that point's readout declaration and the
    content hash of the shared declaration on the row. Storage and
    validation are linear in the total size of the declarations and
    payloads, with no per-point copy or rescan of the full schedule.

    `population`. The values mean:

    - For an exact readout, `"unconditional"` means that no measurement or
      reset precedes it.
    - `"native_conditioned"`, possible only for Pauli expectation and
      probability readouts, marks a preceding measurement or reset that can
      condition the simulator state from which the readout is computed.
    - `"unknown"` means that the conditioning could not be established, for
      example after unresolved control flow.

    Every other readout kind, including sampled counts, and the results of
    every classical routine use `"unconditional"`.

    `physical_scale`. Its meaning for each Method:

    - For LCHS and the QLS ``qsvt_inverse`` solver, it is the norm of the
      output vector, and analysis multiplies the unit solution direction by
      it.
    - For Expectation, Lanczos and QPE, it is the norm of the supplied input
      state. Expectation's physical quadratic form uses it, and the
      eigenvalue Methods record it with the input, since an energy does not
      depend on the state's norm.
    - QHD, FixedGCIM and ADAPT classical chunks carry None, because their
      scalars need no recovery.
    - A QLS shortcut chunk carries None, because the shortcut recovers no
      physical norm.
    - Quantum circuit chunks other than amplitude readout carry None.

    Attributes:
        schema_version: Fixed `3`. Version of the saved record format.
        run_id: Identifier of the Run that produced the data.
        execution: `"quantum_circuit"` or `"host_kernel"`, the kind of
            computation that produced the data.
        plan_id: Content hash of the Plan.
        realization_id: Content hash of the experiment's concrete parameter
            values.
        prepared_id: Content hash of the preparation record of the circuit
            or classical computation that was run.
        experiment: Name of the experiment in the Plan.
        setting: The readout or batch setting.
        bindings: The experiment's parameter values, in order.
        quantum_layout: Order of the quantum registers, which fixes how
            outcome coordinates are read.
        classical_layout: Order of the classical registers, which fixes how
            count labels are read.
        attempt: Identifier of the attempt that was set aside for the
            execution that produced the data.
        job: Identifier of the job that produced the data, not of a later
            reduction.
        chunk: Position of this part within the job that produced the data.
        observation: The readout against which the returned statistics are
            checked. For a trajectory point, it is that point's single-point
            readout.
        population: The recorded conditioning of an exact readout,
            `"unconditional"`, `"native_conditioned"` or `"unknown"`. See
            `population` above.
        returned_shots: Total of the returned counts, or None when no shot
            total is available.
        trajectories: Number of trajectories, or None when unavailable or
            not applicable.
        values: Sufficient statistics, each kept with its original label and
            its physical normalization. Probabilities have one
            ``ProbabilityArrays`` record, and counts one ``CountBin`` per
            stored outcome. Read both with ``histogram()``.
        source: The backend or classical code that produced the data
            (`Source`).
        selected_kernel_id: Content hash of the classical computation's
            declaration, or None for a circuit.
        physical_scale: Positive factor that restores physical magnitude to
            this chunk's unit-normalized data, or None. Its meaning belongs to
            the Method. See `physical_scale` above.
        physical_scale_unavailable: Why ``physical_scale`` is None, because the
            scale is unavailable or no recovery applies. Classical and
            amplitude chunks set exactly one of the two fields.
        artifacts: Manifests of the arrays saved from these outputs.
        applications: Records of the classical operator applications.
        unavailable: Named outputs that could not be produced.
        point: ID of the trajectory point whose values this chunk holds, or
            None for a readout without a point schedule.
        boundary: Resolved boundary of the trajectory point in the planned
            body, or None.
        trajectory_id: Content hash of the trajectory declaration that the
            point belongs to, held by the preparation record, or None.
    """

    schema_version: Literal[3] = 3
    run_id: Text
    execution: Literal["quantum_circuit", "host_kernel"] = "quantum_circuit"
    plan_id: ContentID
    realization_id: ContentID
    prepared_id: ContentID
    experiment: Text
    setting: Text
    bindings: tuple[Binding, ...]
    quantum_layout: tuple[RegisterMap, ...]
    classical_layout: tuple[RegisterMap, ...]
    attempt: Text
    job: Text
    chunk: Text
    observation: ObservationSpec
    population: Literal["unconditional", "native_conditioned", "unknown"]
    returned_shots: Count | None
    trajectories: Count | None
    values: tuple[Statistic, ...]
    source: Source
    selected_kernel_id: ContentID | None = None
    physical_scale: PhysicalScale | None = None
    physical_scale_unavailable: Text | None = None
    artifacts: tuple[ArtifactManifest, ...] = ()
    applications: tuple[KernelApplication, ...] = ()
    unavailable: tuple[UnavailableOutput, ...] = ()
    point: Text | None = None
    boundary: Count | None = None
    trajectory_id: ContentID | None = None
    __slots__ = ("_histogram", "_store", "__weakref__")

    def _carry_payload(self, other):
        """Give ``other`` this chunk's payload source and Histogram when it holds the same values."""
        if other is self or other.values != self.values:
            return other
        for name in ("_histogram", "_store"):
            try:
                value = object.__getattribute__(self, name)
            except AttributeError:
                continue
            object.__setattr__(other, name, value)
        return other

    def revise(self, **changes):
        """Validate a new revision. One with the same values keeps this chunk's payload source."""
        return self._carry_payload(super().revise(**changes))

    def model_copy(self, *, update=None, deep=False):
        """Copy or revise. A copy with the same values keeps this chunk's payload source."""
        return self._carry_payload(super().model_copy(update=update, deep=deep))

    def __copy__(self):
        return self._carry_payload(super().__copy__())

    def __deepcopy__(self, memo=None):
        # The store is shared, not copied: an artifact store refuses copying.
        return self._carry_payload(super().__deepcopy__(memo))

    def __getstate__(self):
        """Pickle a probability chunk with its stored arrays, which an unpickled chunk reads from memory."""
        state = super().__getstate__()
        payload = self._payload()
        if payload:
            state = dict(state, nwqlib_probability_arrays=tuple(array for _, array in payload))
        return state

    def __setstate__(self, state):
        arrays = state.get("nwqlib_probability_arrays")
        super().__setstate__({key: value for key, value in state.items() if key != "nwqlib_probability_arrays"})
        if arrays is not None:
            indices, values = (None, *arrays) if len(arrays) == 1 else arrays
            object.__setattr__(self, "_histogram", Histogram._from_arrays(self.values[0].width, indices, values))

    def _manifests(self):
        """The manifests of every array this chunk names: its ``artifacts`` and its probability arrays."""
        if self.observation.kind != "probabilities":
            return self.artifacts
        arrays = self.values[0]
        return self.artifacts + tuple(item for item in (arrays.indices, arrays.probabilities) if item is not None)

    def _holds_payload(self):
        """Whether this probability chunk holds its arrays in memory or a store to read them from."""
        return self.observation.kind == "probabilities" and any(
            hasattr(self, name) for name in ("_histogram", "_store"))

    def _payload(self):
        """The ``(manifest, array)`` pairs of this probability chunk's arrays, empty when it holds none.

        The arrays are the stored ones, read from memory or once through the
        chunk's store. A saved Result writes them beside its other arrays.
        """
        if not self._holds_payload():
            return ()
        arrays, histogram = self.values[0], self.histogram()
        pairs = ((arrays.probabilities, histogram.weights),)
        if arrays.indices is not None:
            packed = histogram.packed_indices()
            pairs = ((arrays.indices, packed[:, 0] if len(arrays.indices.output.shape) == 1 else packed),) + pairs
        return pairs

    def _attach_store(self, store):
        """Record ``store`` as the payload source of a probability chunk rebuilt from stored JSON.

        Run reopening and Result loading call this for each chunk they
        rebuild. The arrays are read only when ``histogram()`` is first called.
        """
        if self.observation.kind == "probabilities":
            object.__setattr__(self, "_store", store)
        return self

    @classmethod
    def _from_probability_arrays(cls, values, indices=None, *, store=None, **fields):
        """Build a probability chunk from its arrays, saving them in ``store`` when given.

        The arrays are checked and their saved encoding chosen by
        ``artifacts.probability_readout``, which also computes the summaries
        from the bytes that are hashed. The caller hands the arrays over, so a
        saved array is kept without a copy when it owns its data
        (``ArtifactStore._publish`` with ``private=True``). Without a store the
        manifests carry the digest of the same canonical bytes and the chunk
        keeps the arrays in memory. Either way the chunk keeps its Histogram,
        so reading it right after saving reads no store.
        """
        from nwqlib.artifacts import ArtifactManifest as Manifest
        observation = fields["observation"]
        if not isinstance(observation, ObservationSpec):
            observation = fields["observation"] = ObservationSpec.model_validate(observation)
        width = len(observation.qubits)
        indices, values, summary = probability_readout(values, indices, width=width)
        provenance = dict(plan_id=fields.get("plan_id"), realization_id=fields.get("realization_id"),
                          construction_id=fields.get("prepared_id"), producer_id=observation.content_id,
                          acquisition=tuple(fields.get(name) for name in ("run_id", "attempt", "job", "chunk")),
                          source=fields.get("source"))
        manifests, arrays = {}, {}
        for component, array in (("indices", indices), ("probabilities", values)):
            if array is None:
                continue
            output = ReadoutArray(component=component, dtype="uint64" if component == "indices" else "float64",
                                  shape=array.shape)
            if store is not None:
                handle = store._publish(array, output=output, provenance=provenance, private=True, finite=True)
                manifests[component], arrays[component] = handle.manifest, handle._array
            else:
                array.flags.writeable = False
                digest = "sha256:" + sha256(memoryview(array).cast("B")).hexdigest()
                manifests[component] = Manifest(output=output, digest=digest, data_bytes=output.data_bytes,
                                                encoding=output.encoding, **provenance)
                arrays[component] = array
        del indices, values
        record = ProbabilityArrays(width=width, probabilities=manifests["probabilities"],
                                   indices=manifests.get("indices"), **summary)
        chunk = cls(values=(record,), **fields)
        object.__setattr__(chunk, "_histogram", Histogram._from_arrays(width, arrays.get("indices"),
                                                                       arrays["probabilities"]))
        if store is not None:
            object.__setattr__(chunk, "_store", store)
        return chunk

    @classmethod
    def from_histogram(cls, outcomes, /, **fields):
        """Build a probabilities or counts chunk from its outcomes.

        The chunk is validated as a chunk built in any other way, including
        the count range ``0`` to ``2**63 - 1``. A probability chunk keeps its
        arrays in memory, with manifests that carry the content hash of their
        bytes. Its stored encoding, dense or sparse, and its sorted order are
        those of every saved probability readout.

        `outcomes`. Mapping keys are spelled as the chunk stores them
        (rightmost character bit 0, no register separators). A pair
        ``(indices, weights)`` follows the layout of ``Histogram``: 1-D
        indices for a width of at most 64 or ``(entries, words)`` packed
        indices for every width, and integer counts or float64
        probabilities. Empty arrays of shape ``(0,)`` or ``(0, words)``
        describe an empty chunk whatever their dtype.

        Args:
            outcomes (Mapping | tuple): Either a mapping from bit-string key
                to weight or a pair ``(indices, weights)`` in the layout of
                ``Histogram``. See `outcomes` above.
            **fields (object): The other ObservationChunk fields except
                ``values``. ``observation`` selects counts or probabilities.
                The width is the number of its qubits (probabilities) or of
                the bits of ``classical_layout`` (counts).

        Raises:
            TypeError: When ``values`` is also supplied.
            ValueError: For another readout kind, indices outside the width or
                in another layout, weights of another type or length, or any
                check of the chunk itself.
        """
        if "values" in fields:
            raise TypeError("from_histogram builds values from its outcomes")
        observation = fields.get("observation")
        if not isinstance(observation, ObservationSpec):
            observation = fields["observation"] = ObservationSpec.model_validate(observation)
        counts = observation.kind == "counts"
        if not counts and observation.kind != "probabilities":
            raise ValueError("from_histogram builds probabilities or counts chunks")
        layout = tuple(item if isinstance(item, RegisterMap) else RegisterMap.model_validate(item)
                       for item in fields.get("classical_layout", ()))
        fields["classical_layout"] = layout
        width = sum(len(item.bits) for item in layout) if counts else len(observation.qubits)
        words = max(1, -(-width // 64))
        if isinstance(outcomes, Mapping):
            if counts:
                return cls(values=tuple(CountBin(bits=key, count=weight) for key, weight in outcomes.items()),
                           **fields)
            return cls._from_probability_arrays(*_probability_mapping(outcomes, width), **fields)
        indices, weights = (np.asarray(item) for item in outcomes)
        if indices.size == 0 and weights.shape == (0,) and indices.shape in ((0,), (0, words)):
            # An empty array has no values whose type could matter, for example np.asarray([]).
            indices, weights = np.zeros((0, words), dtype=np.uint64), np.zeros(0, dtype=np.int64 if counts else np.float64)
            if words == 1:
                indices = indices[:, 0]
        if (indices.dtype.kind not in "iu" or indices.ndim not in (1, 2) or (indices.ndim == 1 and width > 64)
                or (indices.ndim == 2 and indices.shape[1] != words) or (indices < 0).any()):
            raise ValueError(f"indices of a width-{width} readout must be 1-D (width at most 64) "
                             f"or (entries, {words}) packed nonnegative integers")
        if weights.ndim != 1 or len(weights) != len(indices) or (
                weights.dtype.kind not in "iu" if counts else weights.dtype != np.float64):
            raise ValueError("weights must be one integer count or float64 probability per index")
        if not counts:
            # probability_readout checks the width, order and duplicates.
            return cls._from_probability_arrays(np.array(weights, dtype=np.float64),
                                                np.array(indices[:, 0] if indices.ndim == 2 and words == 1 else indices,
                                                         dtype=np.uint64), **fields)
        integers = (indices.tolist() if indices.ndim == 1 else
                    [sum(int(word) << (64 * position) for position, word in enumerate(row)) for row in indices.tolist()])
        if any(value >> width for value in integers):
            raise ValueError(f"an outcome index exceeds the readout width {width}")
        return cls(values=tuple(CountBin(bits=format(index, f"0{width}b") if width else "", count=weight)
                                for index, weight in zip(integers, weights.tolist(), strict=True)), **fields)

    def histogram(self):
        """Return the outcomes of this probabilities or counts chunk in the ``Histogram`` layout.

        The chunk builds its Histogram on the first call and returns the same
        read-only object afterwards. The cached Histogram is not a field, so
        equality, content hashing and serialization never see it.

        A probability chunk rebuilt from stored JSON returns a Histogram whose
        ``width`` and ``entries`` come from its summaries. Its arrays are read
        through the array store of its Run or Result on the first access to
        the weights or indices, once per payload for the store's lifetime,
        with no recheck of the values or summaries.

        Raises:
            ValueError: For any other readout kind, or for a probability chunk
                that has neither its arrays nor a store to read them from.
        """
        try:
            return object.__getattribute__(self, "_histogram")
        except AttributeError:
            pass
        observation = self.observation
        counts = observation.kind == "counts"
        if not counts and observation.kind != "probabilities":
            raise ValueError(f"a {observation.kind} observation has no histogram")
        if counts:
            weights = np.array([item.count for item in self.values], dtype=np.int64)
            histogram = Histogram(self._readout_width(), [int(item.bits, 2) if item.bits else 0
                                                          for item in self.values], weights)
        else:
            try:
                store = object.__getattribute__(self, "_store")
            except AttributeError:
                raise ValueError("this probability chunk was rebuilt without its payload source; read it from the "
                                 "Run or Result that holds it, reopened with nwqlib.load_run or "
                                 "nwqlib.load_result") from None
            arrays = self.values[0]
            # The width and entry count come from the summaries. The arrays
            # are read on the first access to weights or indices.
            histogram = Histogram._from_source(arrays.width, arrays.entries, lambda: (
                None if arrays.indices is None else store.get(arrays.indices).array,
                store.get(arrays.probabilities).array))
        object.__setattr__(self, "_histogram", histogram)
        return histogram

    def _readout_width(self):
        """Classical width of counts, or the number of observed qubits of probabilities."""
        observation = self.observation
        if observation.kind == "counts":
            return sum(len(item.bits) for item in self.classical_layout)
        return len(observation.qubits)

    @property
    def acquisition_key(self):
        """``(run_id, attempt, job, chunk)``, which identifies the outputs that one chunk records.

        A Run stores, deduplicates and joins observations under this key. Two
        chunks with equal values but different keys remain distinct records.
        The point chunks of one trajectory come from one execution, share its
        run, attempt and job, and differ only in ``chunk``.
        """
        return self.run_id, self.attempt, self.job, self.chunk

    @model_validator(mode="after")
    def _statistics(self):
        """Check the readout values, populations and array provenance for the declared execution
        kind.
        """
        # A reduction point's one-point readout is the singleton trajectory of
        # that entire point (ObservationSpec.point_readout_fields). A chunk
        # can carry no other trajectory declaration. The canonical
        # comparison walks one constant-field wrapper and its own point, not
        # the parent schedule. A point declared with position None is
        # resolved against the receipt (validate_unit_bound).
        has_point = self.point is not None
        if (has_point != (self.boundary is not None)
                or has_point != (self.trajectory_id is not None)):
            raise ValueError("a point chunk requires its point, boundary, and trajectory identity together")

        observation = self.observation
        reduction_point = None
        if observation.kind == "trajectory":
            if not has_point or len(observation.positions) != 1:
                raise ValueError("a chunk can carry only its singleton reduction declaration")
            candidate = observation.positions[0]
            if candidate.kind != "reduction" or candidate.id != self.point:
                raise ValueError("a trajectory wrapper must declare this chunk's reduction point")
            expected_fields = ObservationSpec.point_readout_fields(candidate)
            if any(getattr(observation, name) != value for name, value in expected_fields.items()):
                raise ValueError("a reduction chunk requires the canonical one-point declaration")
            reduction_point = candidate
        reduction = reduction_point is not None

        if has_point and observation.kind in {"counts", "host_scalars", "estimated_observable"}:
            raise ValueError("this readout kind is not a trajectory point")
        if has_point and (self.execution != "quantum_circuit"
                          or self.population != "unconditional"
                          or observation.population != "unconditional"
                          or observation.shots != 0
                          or self.returned_shots is not None or self.trajectories != 1):
            raise ValueError("a trajectory point describes one unconditional exact acquisition")

        declared_position = reduction_point.position if reduction else observation.position
        if has_point and declared_position is not None and declared_position != self.boundary:
            raise ValueError("chunk boundary differs from its declared trajectory point")
        if self.execution == "host_kernel":
            if (observation.kind != "host_scalars" or self.selected_kernel_id is None
                    or (self.physical_scale is None) != (self.physical_scale_unavailable is not None)
                    or self.returned_shots is not None or self.trajectories is not None
                    or self.quantum_layout or self.classical_layout or self.population != "unconditional"):
                raise ValueError("host observation cannot fabricate quantum populations")
            if (any(type(item) is not ScalarValue for item in self.values)
                    or tuple(item.label for item in self.values) != observation.labels):
                raise ValueError("host statistics must match the exact selected ordered names")
            if len({a.output.name for a in self.artifacts + self.unavailable}) != len(self.artifacts) + len(self.unavailable):
                raise ValueError("duplicate produced/unavailable host output name")
            if any(a.acquisition != self.acquisition_key or a.plan_id != self.plan_id
                   or a.realization_id != self.realization_id or a.producer_id != self.selected_kernel_id
                   for a in self.artifacts):
                raise ValueError("artifact provenance differs from this exact acquisition")
            return self
        if observation.kind == "host_scalars" or self.selected_kernel_id is not None or self.applications:
            raise ValueError("quantum observation cannot carry host execution evidence")
        # A reduction point holds one ReducedValues record per registered
        # output component, of that component's dtype and size, from one
        # unconditional numerical trajectory.
        if reduction:
            outputs = reducer_outputs(reduction_point.reducer, reduction_point.parameters)
            if (self.returned_shots is not None or self.trajectories != 1 or self.population != "unconditional"
                    or self.physical_scale is not None or self.physical_scale_unavailable is not None
                    or self.artifacts or self.unavailable or len(self.values) != len(outputs)):
                raise ValueError("a reduction point holds its registered output components from one trajectory")
            for index, (item, output) in enumerate(zip(self.values, outputs, strict=True)):
                sizes = {"float64": (output.items, 0, 0), "complex128": (output.items, output.items, 0),
                         "int64": (0, 0, output.items)}[output.dtype]
                if (type(item) is not ReducedValues or item.component != index
                        or (len(item.real), len(item.imaginary), len(item.integers)) != sizes):
                    raise ValueError("reduced values differ from their registered output component")
            return self
        # Amplitude readout describes one numerical trajectory with an explicit
        # physical scale and output artifact, not a measured-shot population.
        if observation.kind == "amplitudes":
            declaration = observation.amplitudes
            from nwqlib.amplitudes import validate_amplitude_masses
            validate_amplitude_masses(declaration,self.values)
            if (self.physical_scale is None) != (self.physical_scale_unavailable is not None):
                raise ValueError("amplitude physical scale needs exactly one value or unavailable reason")
            if self.returned_shots is not None or self.trajectories != 1 or self.population != "unconditional":
                raise ValueError("amplitudes describe one unconditional numerical trajectory")
            if len(self.artifacts) + len(self.unavailable) != 1:
                raise ValueError("amplitude acquisition produces exactly its selected vector or explicit absence")
            if any(a.output != declaration.output for a in self.artifacts + self.unavailable):
                raise ValueError("amplitude output differs from its exact declaration")
            if any(a.acquisition != self.acquisition_key or a.plan_id != self.plan_id
                   or a.realization_id != self.realization_id or a.producer_id != declaration.content_id
                   or a.construction_id != declaration.construction_id or a.source != declaration.source for a in self.artifacts):
                raise ValueError("amplitude artifact provenance differs from its exact acquisition")
            if sorted(bit for reg in self.quantum_layout for bit in reg.bits) != list(range(declaration.width)):
                raise ValueError("amplitude logical layout differs from the selected width")
            return self
        if self.physical_scale is not None or self.physical_scale_unavailable is not None or self.artifacts or self.unavailable:
            raise ValueError("quantum scalar observations cannot carry amplitude artifacts")
        # A provider-managed estimate supplies its own uncertainty information.
        # It cannot fabricate an exact trajectory or a raw-shot count.
        if observation.kind == "estimated_observable":
            if (self.returned_shots is not None or self.trajectories is not None or self.population != "unconditional"
                    or len(self.values) != 1 or type(self.values[0]) is not EstimateValue
                    or self.values[0].estimate_id != observation.estimate.content_id):
                raise ValueError("provider estimate must bind its weighted observable without exact trajectories or raw counts")
            return self
        if observation.kind == "probabilities":
            # Publication checked the values and computed the summaries from
            # the bytes that were hashed (artifacts.probability_readout).
            # Loading checks the declared layout and the associations of the
            # manifests with this acquisition, without rereading the values.
            if self.returned_shots is not None or self.trajectories != 1:
                raise ValueError("exact simulator observation describes one trajectory, not measured shots")
            if len(self.values) != 1 or type(self.values[0]) is not ProbabilityArrays:
                raise ValueError("a probability readout stores one ProbabilityArrays record")
            arrays = self.values[0]
            if arrays.width != len(observation.qubits):
                raise ValueError("probability arrays differ from the declared readout width")
            producer = observation.content_id
            for manifest in (arrays.probabilities, arrays.indices):
                if manifest is not None and (
                        manifest.acquisition != self.acquisition_key or manifest.plan_id != self.plan_id
                        or manifest.realization_id != self.realization_id
                        or manifest.construction_id != self.prepared_id or manifest.producer_id != producer
                        or manifest.source != self.source):
                    raise ValueError("probability array provenance differs from this exact acquisition")
            return self
        # Direct scalar/count readouts must preserve the declared statistic type,
        # unique outcome keys and actual returned population.
        expected = {"counts": CountBin, "pauli_expectation": PauliValue}[observation.kind]
        if any(type(item) is not expected for item in self.values):
            raise ValueError("statistic kind differs from the requested observation")
        keys = [item.label if isinstance(item, PauliValue) else item.bits for item in self.values]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate statistic keys within one chunk")
        # The count domain: every count and the exact total are in
        # [0, MAX_COUNT], the total equals returned_shots and does not exceed
        # the requested shots, 1 <= shots <= MAX_COUNT. The total is formed
        # with Python integers, so it cannot wrap.
        if observation.kind == "counts":
            if not 1 <= observation.shots <= MAX_COUNT:
                raise ValueError(f"requested shots must be in [1, {MAX_COUNT}]")
            if any(item.count > MAX_COUNT for item in self.values):
                raise ValueError(f"a count exceeds the int64 readout limit {MAX_COUNT}")
            total = sum(item.count for item in self.values)  # Python integers
            if (self.returned_shots is None or self.returned_shots != total
                    or not 0 <= total <= observation.shots or self.trajectories is not None):
                raise ValueError(
                    "counts require the exact returned total within requested shots "
                    "and no exact-trajectory population"
                )
        elif self.returned_shots is not None or self.trajectories != 1:
            raise ValueError("exact simulator observation describes one trajectory, not measured shots")
        if observation.kind == "pauli_expectation" and not set(keys) <= set(observation.labels):
            raise ValueError("returned Pauli labels differ from requested labels")
        if observation.kind == "counts":
            width = self._readout_width()
            if any(len(key) != width or set(key) - set("01") for key in keys):
                raise ValueError("histogram keys must match the declared little-endian readout width")
        return self

    def declares_readout_of(self, receipt):
        """Return whether this chunk holds the readout that its preparation record declares.

        A point chunk holds the single-point readout of its point in the
        preparation record's trajectory, whose content hash is its
        ``trajectory_id``. Any other chunk holds the record's readout itself.
        The record's point lookup is indexed, so K point chunks join in O(K)
        lookups.

        Args:
            receipt (PreparedArtifact): The preparation record.

        Returns:
            declared (bool): Whether the readouts match.
        """
        if self.point is None:
            return self.trajectory_id is None and receipt.observation == self.observation
        declaration = receipt.observation
        try:
            point = declaration.point(self.point)
        except ValueError:
            return False
        return (declaration.content_id == self.trajectory_id
                and ObservationSpec(**declaration.point_readout_fields(point)) == self.observation)

    def validate_unit_bound(self, receipt):
        """Check that exact probabilities, Pauli expectations and branch masses exceed one only within the roundoff window of the executed circuit.

        The window follows the backend operation count of the preparation
        record, so this check joins the chunk to its own preparation record.
        Alone, the chunk accepts nonnegative probabilities and masses and
        finite expectations. Counts and classical scalars have no roundoff
        endpoint here. [Engineering constants](../ENGINEERING_CONSTANTS.md)
        defines the window in its ``exact_probability_window`` paragraph.

        The window is derived from the preparation record, so this method is
        called in each place where a new chunk meets its record:

        - the decoding of backend output
        - the validation of a standalone Result before it is saved

        Code that creates chunks outside these two places must call this
        method. Reopening a Run or loading a Result reads chunks that passed
        one of these checks and does not call it again. A Method's Result
        validation may add its own checks, as QLS does for its masses
        (`_quantum_readout.validate_saved_masses`).

        A trajectory point chunk also joins its record's trajectory
        declaration: the same ``trajectory_id``, the declared point's
        single-point readout and its resolved boundary. A reduction point has
        no endpoint here, because classical contractions of saved states have
        their own accumulated error, which the record's probability and Pauli
        readout term does not bound.

        Amplitude-derived masses use the record's
        ``saved_state_probability_window``, which includes the classical
        correction of the saved state. They are checked for nonnegativity
        only when that correction was not assessed.

        Args:
            receipt (PreparedArtifact): The chunk's preparation record.

        Raises:
            ValueError: If the record is not this chunk's, a point chunk does
                not match its declared point or boundary, or a value exceeds
                its endpoint by more than the window.
        """
        if receipt.content_id != self.prepared_id:
            raise ValueError("an observation's unit bound requires its own preparation receipt")
        if self.point is not None:
            if not self.declares_readout_of(receipt):
                raise ValueError("a point chunk requires its receipt's trajectory declaration and declared point")
            if receipt.boundaries[receipt.observation.point_index(self.point)] != self.boundary:
                raise ValueError("chunk boundary differs from its receipt's resolved point boundary")
        # The window is derived from the preparation record rather than stored
        # on the chunk. A stored copy would change the record format and add
        # derived data that every reader would have to check against its
        # record.
        bound = 1 + receipt.probability_window
        kind = self.observation.kind
        # The saved total is the correctly rounded math.fsum of the published
        # values, which depends only on those values. The window holds for any
        # summation tree (artifacts.probability_readout).
        if kind == "probabilities" and self.values[0].mass > bound:
            raise ValueError("probability marginal exceeds unit population beyond the roundoff window "
                             "of its executed circuit")
        if kind == "pauli_expectation" and any(abs(item.value) > bound for item in self.values):
            raise ValueError("exact Pauli expectation exceeds unit magnitude beyond the roundoff window "
                             "of its executed circuit")
        if kind == "amplitudes":
            # Amplitude masses are formed from the host-corrected saved state.
            # An unassessed correction (None) gives no finite upper bound.
            window = receipt.saved_state_probability_window
            for item in self.values:
                validate_normalized_mass(item.value, window)


class ObservationView(Record):
    """A bounded collection of chunks. Identical retrieved chunks merge only when they share an acquisition key."""

    schema_version: Literal[2] = 2
    chunks: tuple[ObservationChunk, ...] = ()

    @model_validator(mode="after")
    def _deduplicate(self):
        """Keep one copy of a chunk fetched twice, and reject different data under one key.

        Equal values under different acquisition keys remain separate chunks,
        including point chunks from one trajectory.
        """
        unique = {}
        for item in self.chunks:
            prior = unique.get(item.acquisition_key)
            if prior is not None and prior != item:
                raise ValueError("conflicting payload under the same immutable acquisition identity")
            unique[item.acquisition_key] = item
        object.__setattr__(self, "chunks", tuple(unique.values()))
        return self


class TimingObservation(Record):
    """Elapsed wall time of a synchronous backend call or classical computation.

    A failed call can have a duration even when it returned no result.

    Attributes:
        scope: `"native_call_wall"` for the interval around the call.
        seconds: Nonnegative elapsed time in seconds.
        source: Source of the measurement.
    """

    scope: Literal["native_call_wall"]
    seconds: Nonnegative
    source: Source


class ExecutionLimits(Record):
    """Limits on what one Run may prepare, execute and store.

    Build it with keyword arguments and pass it as `limits=` to
    [`solve`][nwqlib.scientist.solve] or `prepare`, for example
    `ExecutionLimits(max_total_shots=10_000_000)`. Every argument is
    optional, and every limit is inclusive. The `max_total_*` limits and
    `max_data_bytes` count totals over the whole Run. Planning does not use
    these limits. A Method checks its own planning limits, such as
    `Lanczos.max_bytes`. Increase a limit of an existing Run with
    `Run.extend_limits`.

    `simulator_memory_mb`. It is an upper limit that the memory needs of a
    simulation are checked against, not memory set aside in advance, and it
    does not bound the memory of the Python process. When the physical
    memory cannot be read, NWQLib makes no check of its own and Aer applies
    its own default.

    `max_data_bytes`. Before a circuit or classical computation runs, the
    Run sets aside room for its declared results. Preparation records,
    arrays, checkpoints, caches and results are counted when they are saved.
    Records about work that has already started, such as its status, timing,
    provider messages, failure text and the descriptive data saved with its
    results, are always saved and counted at their actual size.

    The saved total can therefore exceed `max_data_bytes`, by an amount that
    depends on those records. The Run then starts no new work, saves no new
    results and cannot be saved to a new folder until
    `run.extend_limits(max_data_bytes=...)` increases the limit above the
    saved total. A Run whose saved total exceeds the limit can still be
    reopened and read. The limit does not bound the memory of the Python
    process.

    Attributes:
        simulator_memory_mb: Default `None`, the physical memory of the
            computer that runs the simulation. Memory allowance of the local
            simulator for the quantum state and its known working arrays. Aer
            receives it as `max_memory_mb`. See `simulator_memory_mb` above.
        max_total_circuits: Default `None`, no limit on a local simulator and
            `512` on any other backend. Largest number of circuit
            preparations and, as a separate limit, largest number of circuit
            execution attempts.
        max_total_shots: Default `None`, no limit on a local simulator and
            `1_000_000` on any other backend. Largest total of shots reserved
            for circuit executions, including attempts whose outcome is
            uncertain. A Run on a backend other than Aer or the local NWQ-Sim
            backend sets `max_total_circuits` and `max_total_shots` to these
            defaults when the given limits leave them `None`.
            `run.extend_limits(max_total_shots=None)` removes the shot budget.
        max_data_bytes: Default `None`, no limit. Size of recorded data and
            numerical arrays beyond which the Run starts no new work. It
            counts what the Run stores, in its folder when it has one, not the
            memory of the computer. See `max_data_bytes` above.
    """

    schema_version: Literal[6] = 6
    # Every limit defaults to None. A Run on a backend that may charge fills
    # in the circuit and shot budgets of PAID_BUDGETS (with_paid_budgets).
    # max_data_bytes bounds stored data, not memory, so the physical memory is
    # no measure of it. The memory of the computer is the natural limit of a
    # local simulation, so simulator_memory_mb defaults to it
    # (simulator_memory), and the width of a simulated circuit has no limit
    # of its own. Aer receives the resolved memory as max_memory_mb, its cap
    # on quantum-state storage. Aer
    # documents max_memory_mb as the largest quantum-state storage it accepts,
    # raising an error when a state needs more, and 0 as the system memory, so
    # the value allocates nothing itself.
    simulator_memory_mb: PositiveInt | None = None
    max_total_circuits: PositiveInt | None = None
    max_total_shots: PositiveInt | None = None
    max_data_bytes: PositiveInt | None = None

    def simulator_memory(self):
        """Return the simulator memory allowance in MiB: `simulator_memory_mb`, else the physical memory, else None."""
        if self.simulator_memory_mb is not None:
            return self.simulator_memory_mb
        memory = physical_memory_bytes()
        return None if memory is None else memory >> 20


# Backend kinds that simulate on this machine: local Aer and a locally launched
# NWQ-Sim runner. They and host execution are also the backends on which
# prepare(plan, settings="all") prepares every setting, because their
# preparation is local lowering with no remote compilation or provider charge,
# and the backends on which a Run sets no circuit or shot budget of its own
# (with_paid_budgets).
LOCAL_SIMULATORS = frozenset({"qiskit_aer", "nwqsim"})
# The circuit and shot budgets of a Run on a backend other than a local
# simulator, whose provider may charge for both. They are untuned starting
# budgets, registered in docs/ENGINEERING_CONSTANTS.md ("Explicit workflow and
# reference controls"), that a caller raises or removes explicitly.
PAID_BUDGETS = MappingProxyType({"max_total_circuits": 512, "max_total_shots": 1_000_000})


def with_paid_budgets(limits, backend):
    """Return ``limits`` with the unset PAID_BUDGETS filled in, unless ``backend`` is None or a local simulator.

    Every backend whose ``kind`` is not in LOCAL_SIMULATORS, a backend
    without a kind included, may charge for its circuits and shots. A value
    the caller set is kept.
    """
    if backend is None or getattr(backend, "kind", None) in LOCAL_SIMULATORS:
        return limits
    unset = {name: value for name, value in PAID_BUDGETS.items() if getattr(limits, name) is None}
    return limits.revise(**unset) if unset else limits


def _unbounded(value):
    """Read an optional limit for comparison: None, no limit, is larger than every number."""
    return inf if value is None else value


class LimitAmendment(Record):
    """One increase of a Run's limits, with the Run's counts just before it.

    `Run.extend_limits` records one in `run.limit_amendments` for each call
    that increases a limit, and no other code makes one. That call increases
    at least one limit and lowers none. It rejects an increase whose
    `max_data_bytes` is below the data bytes the Run has counted.

    The Run checks new work against its limits before it starts, so the
    counts of circuits and shots recorded here lie within the old limits.
    The data bytes lie within the new `max_data_bytes` and can exceed the
    old one, because records of work that had already started can be saved
    beyond that limit. The fields below are read-only.

    Attributes:
        sequence: Position in the Run's history of increases, from 1.
        recorded_at: Time-zone-aware wall-clock time of the increase. It is
            a timestamp, not a measure of elapsed time.
        old: The complete
            [`ExecutionLimits`][nwqlib.execution.ExecutionLimits] before the
            increase.
        new: The complete `ExecutionLimits` after the increase.
        circuit_preparations: Circuit preparations so far, including failed
            and unused ones.
        circuit_attempts: Circuit execution attempts so far, including
            reserved and uncertain ones.
        raw_shots: Shots requested explicitly so far. Unknown sampling inside
            an estimate that a provider manages is not included.
        stored_data_bytes: Bytes of the Run's saved data, without
            `pending_output_bytes`. Both byte counts describe the data the
            Run accounts for, never physical memory.
        pending_output_bytes: Bytes set aside for outputs not yet received.
    """

    schema_version: Literal[3] = 3
    sequence: PositiveInt
    recorded_at: AwareDatetime
    old: ExecutionLimits
    new: ExecutionLimits
    circuit_preparations: Count
    circuit_attempts: Count
    raw_shots: Count
    stored_data_bytes: Count
    pending_output_bytes: Count


class ContainerChange(Record):
    """One change of the IBM Batch or Session that a Run's later jobs join, with the Run's counts just before it.

    `Run.change_container` records one in `run.container_changes` for each
    call that names another container, and no other code makes one. The
    Run's backend configuration keeps its original `container_id`. A job
    joins the container in effect when it is sent, so the first `jobs`
    entries of the trace's `submissions` went to `old_container_id` or to
    an earlier container, and the later ones to `container_id` until the
    next change. The fields below are read-only.

    Attributes:
        sequence: Position in the Run's history of changes, from 1.
        recorded_at: Time-zone-aware wall-clock time of the change. It is a
            timestamp, not a measure of elapsed time.
        old_container_id: ID of the Batch or Session in effect before the
            change.
        container_id: ID of the Batch or Session that later jobs join.
        jobs: Circuit submissions recorded before the change, including
            uncertain ones.
        circuit_attempts: Circuit execution attempts so far, including
            reserved and uncertain ones.
        raw_shots: Shots requested explicitly so far.
    """

    schema_version: Literal[1] = 1
    sequence: PositiveInt
    recorded_at: AwareDatetime
    old_container_id: Text
    container_id: Text
    jobs: Count
    circuit_attempts: Count
    raw_shots: Count


class ConsumptionEvent(Record):
    """One acquisition attempt of a Run and the work counted for it, recorded apart from its scientific result.

    An acquisition is one execution of a prepared circuit with its specified
    readout and shot count, or one invocation of a classical routine,
    together with the collection of the resulting data. status is reserved
    before the call and then becomes completed (with its observation),
    uncertain or failed. A circuit execution that started and then failed
    keeps all its reserved shots as uncertain work in the exposure, because
    the provider may have executed or billed them. An ordinary ``Exception``
    raised by a synchronous classical routine, or by the checks of its
    output, makes the attempt failed once that outcome is saved in the run
    log (``run.sqlite``, the SQLite file in which a Run records each step),
    with its invocation and work still counted. An interruption such as
    ``KeyboardInterrupt`` leaves the attempt uncertain even though its
    exception is recorded, and so does a process stop before the outcome is
    saved. After a failure, a
    synchronous adapter cannot determine what the provider actually billed.
    evaluations counts the requested readouts other than counts, not
    simulator trajectories, and a trajectory schedule of K points is one
    evaluation. The observation_id of a completed trajectory attempt is the
    content hash of the ObservationView of its point chunks in schedule
    order, which binds the complete collection. provider_managed_sampling
    marks an unknown sampling cost behind a provider estimate. In that case
    shots counts zero explicitly prescribed raw shots, without claiming zero
    physical sampling or a bound on the provider's spending.
    timing measures its named scope,
    separately from the started and finished timestamps and from the
    scientific output.
    """

    schema_version: Literal[3] = 3
    attempt: Text
    execution: Literal["quantum_circuit", "host_kernel"] = "quantum_circuit"
    prepared_id: ContentID
    status: Literal["reserved", "completed", "uncertain", "failed"]
    submission: Text | None = None
    evaluations: Count
    shots: Count
    started: Text
    finished: Text | None = None
    returned_shots: Count | None = None
    failure: Text | None = None
    observation_id: ContentID | None = None
    host_invocations: Count = 0
    host_work: Count = 0
    data_bytes_reserved: Count = 0
    timing: TimingObservation | None = None
    checkpoint_sequence: PositiveInt | None = None
    artifacts_reserved: Count = 0
    provider_managed_sampling: StrictBool = False

    @model_validator(mode="after")
    def _receipt(self):
        """Tie each status to the evidence it needs and keep host and quantum attempts apart.

        Only a completed event names an observation. Only a finished host
        exception can be failed, since a quantum call that raised may still have
        run. A host attempt is one invocation with no submission, shots or
        evaluations, and a quantum attempt has a submission and no host work.
        """
        if (self.status == "completed") != (self.observation_id is not None):
            raise ValueError("only completed events require an immutable observation receipt identity")
        if self.status == "failed" and (self.execution != "host_kernel" or self.finished is None
                                        or self.failure is None):
            raise ValueError("failed events require a finished host exception; quantum exposure stays uncertain")
        if self.execution == "host_kernel":
            if (self.submission is not None or self.evaluations or self.shots or self.provider_managed_sampling
                    or self.returned_shots is not None or self.host_invocations != 1):
                raise ValueError("one host attempt is one invocation and no quantum event")
        elif self.submission is None or self.host_invocations or self.host_work:
            raise ValueError("quantum acquisitions require a submission and cannot reserve host work")
        return self


class JobLocator(Record):
    """The identifier of a provider or scheduler job, with its account context and no credentials."""

    provider: Text
    job_id: Text
    account: Text | None = None
    instance: Text | None = None
    project: Text | None = None
    region: Text | None = None
    cluster: Text | None = None
    process_id: PositiveInt | None = None
    host: Text | None = None


class PendingPreparation(Record):
    """A remote preparation in progress, with its original local data and the state of its upload and compilation.

    It holds no shots. The SDK's circuit data is in local_data, so revisions
    of this record never hash or parse it. An upload or compile identifier is
    saved as soon as it is known, before further work.
    """

    preparation_id: Text
    workflow_item: Text | None = None
    run_id: Text
    realization: Realization
    runtime: RuntimeOptions
    snapshot: Text
    construction_id: ContentID
    bindings: tuple[Binding, ...]
    observation: ObservationSpec
    items: Count
    setting: Text
    logical: LogicalPreparationReceipt
    quantum_layout: tuple[RegisterMap, ...]
    classical_layout: tuple[RegisterMap, ...]
    local_data: PayloadRef
    status: Literal["local", "upload_intent", "upload_uncertain", "uploaded", "compile_intent",
                    "compile_uncertain", "compile_pending", "completed", "failed", "cancelled"] = "local"
    upload_id: Text | None = None
    input_ref_json: Text | None = None
    locator: JobLocator | None = None
    prepared_id: ContentID | None = None
    failure: Text | None = None
    provider_status: Text | None = None
    cancel_requested: Text | None = None


def point_chunk_key(result_key, point):
    """The ``chunk`` key of one trajectory point's chunk, ``"<result_key>/<point>"``.

    The point chunks of one acquisition share its run, attempt and job and
    differ in this key.
    """
    return f"{result_key}/{point}"


class SubmissionItem(Record):
    """The exact position of one acquisition among the results of its submission.

    item is the position of the submitted circuit in its submission.
    result_key is the decoder's stable chunk key, not a flattened histogram,
    and locates the item's results: for IBM Runtime the position of its
    Qiskit primitive unified bloc (PUB), or ``"p:j"`` for row j of a
    parameterized template PUB p, which holds several items. The optional
    child job and provider result identifiers belong to the association with
    the provider's results.
    """

    schema_version: Literal[2] = 2
    attempt: Text
    prepared_id: ContentID
    item: Count
    result_key: Text = "0"
    child_job: Text | None = None
    provider_result_id: Text | None = None

    def validate_observation(self, chunk, *, run_id, locator):
        """Check that ``chunk`` came from this item: same run, attempt, preparation, job and result key.

        The job is the item's child job when the provider reported one, and the
        submission's job otherwise. A trajectory point chunk's key is
        ``point_chunk_key(result_key, point)``.
        """
        key = self.result_key if chunk.point is None else point_chunk_key(self.result_key, chunk.point)
        if (chunk.run_id != run_id or self.attempt != chunk.attempt or self.prepared_id != chunk.prepared_id
                or locator is None or chunk.job != (self.child_job or locator.job_id)
                or chunk.chunk != key):
            raise ValueError("quantum observation differs from its actual job/item association")


class SubmissionRecord(Record):
    """One request to a backend that passed the checks before running, separate from its acquisition items.

    The submission intent, the record written before the backend is
    contacted, counts one possible job even if its acknowledgement is lost.
    Neither the provider's billing nor the number of local backend
    invocations is inferred from the number of requests.

    A detached or reconciled submission moves from intent to acknowledged (its
    locator is known) and then to completed, failed or cancelled as the provider
    reports. A synchronous submission goes from intent straight to completed,
    with its locator. An intent found on reopening, a call that raised, or a
    provider that reports an uncertain state makes it uncertain.
    A terminal submission sets results_consumed when its remaining observations
    are saved or its unsaved output can no longer be retrieved. This flag
    stops further retrieval and releases the bytes reserved for pending
    output. A failed submission with consumed results can still have
    uncertain attempts whose work stays counted in the exposure.
    `terminal_without_result` marks an uncertain submission whose job the
    provider or the local system has confirmed as ended with no result so far.
    `Run.wait` then stops with `RunFailed` instead of polling, while `Run.resume`
    can still collect a result that arrives later.
    `cancel_requested` holds the reason of `Run.cancel` once a cancellation
    request for this job goes out, and returns to None when the request fails,
    so a later refresh sends it again. `refresh_failure` holds the text of the
    last failed refresh of this job, a failed read or a failed cancellation
    request. The next successful read clears it, so it stays on a completed
    submission when the request failed in the same refresh whose read found the
    job finished.
    """

    schema_version: Literal[3] = 3
    submission_id: Text
    run_id: Text
    backend: Source
    items: tuple[SubmissionItem, ...]
    status: Literal["intent", "acknowledged", "completed", "failed", "cancelled", "uncertain"]
    started: Text
    locator: JobLocator | None = None
    finished: Text | None = None
    provider_status: Text | None = None
    failure: Text | None = None
    cancel_requested: Text | None = None
    refresh_failure: Text | None = None
    native_invocations: Count | None = None
    native_simulations: Count | None = None
    timing: TimingObservation | None = None
    results_consumed: StrictBool = False
    terminal_without_result: StrictBool = False

    @model_validator(mode="after")
    def _association(self):
        """Require distinct item coordinates, a locator where the status requires one and none for an intent.

        Attempts, item indices and result keys must each be distinct, so one
        returned result maps to one attempt. An intent has no locator yet, and an
        acknowledged, completed or cancelled submission has one. A failed or
        uncertain submission may lack one, because its acknowledgement may never
        have arrived. Only a terminal submission can have its results consumed.
        """
        if not self.items:
            raise ValueError("a submission requires its acquisition items")
        if len({item.attempt for item in self.items}) != len(self.items):
            raise ValueError("one submission cannot repeat an acquisition attempt")
        if len({item.item for item in self.items}) != len(self.items) or len({item.result_key for item in self.items}) != len(self.items):
            raise ValueError("submission items require distinct provider/result coordinates")
        if self.status in {"acknowledged", "completed", "cancelled"} and self.locator is None:
            raise ValueError("acknowledged submission requires its actual job locator")
        if self.status == "intent" and self.locator is not None:
            raise ValueError("an unacknowledged intent cannot contain a known job locator")
        if self.results_consumed and self.status not in {"completed", "failed", "cancelled"}:
            raise ValueError("only terminal provider results can be fully consumed")
        if self.terminal_without_result and self.status != "uncertain":
            raise ValueError("only an uncertain submission can be terminal without a result")
        return self


class ExecutionTrace(Record):
    """The attempts of a Run and the work counted against its limits.

    `run.trace` and `result.data.trace` return it. It includes failed and
    [uncertain](../glossary.md#uncertain) attempts and unused preparations,
    so a Result built from it accounts for all the work of the Run, not only
    the measurements it uses.

    `local_prepared_ids` names the successful preparations made in this Run,
    in the order they were saved. A Run submits only its own preparations.

    `limits` and `limit_amendments` are the limits and their history when
    the trace was taken, `container_changes` the changes of the IBM Batch
    or Session, and `cancel_requested` and `termination_reason` the
    cancellation and early end recorded by then. Increasing the Run's
    limits, changing its container or cancelling it later therefore does
    not change an earlier Result, also when the Result is reopened from the
    Run. The fields below are read-only.

    `synthesis_work`. Each distinct matrix counts once while the Run object
    is open, and again when a reopened Run synthesizes it again. A
    preparation that failed or was interrupted before its built circuit was
    saved counts none. For a controlled transformed block, the syntheses are
    also part of `construction_work_reserved` when that is known, so the
    two fields overlap and are not added.

    Attributes:
        run_id: Identifier of the Run.
        plan_id: Content hash of the Run's Plan.
        preparations: Number of preparation attempts in this Run, including
            failed and interrupted ones. It includes the setups of the
            classical computations that the Method runs on this computer,
            counted in `host_preparations`.
        construction_work_reserved: Circuit construction work counted in this
            Run, in work units, the sum of `construction_work_reserved` over
            its saved preparation records. It is `None` once one of them is
            `None`.
        events: Every attempt (`ConsumptionEvent` records), in order,
            including failed and uncertain ones.
        submissions: The circuit submissions (`SubmissionRecord` records),
            with the attempts of each.
        host_preparations: Number of setup attempts of the classical
            computations that the Method runs on this computer.
        host_preparation_work_reserved: Work of the setups of classical
            computations counted in this Run.
        host_invocations: Number of classical computations started,
            including interrupted ones.
        host_work_reserved: Work of classical computations, counted before
            each starts.
        data_bytes_reserved: Bytes set aside for outputs, summed over the
            attempts.
        data_bytes: Bytes of the Run's saved data when the trace was taken.
            Records of work that had already started can make it exceed
            `limits.max_data_bytes`.
        synthesis_work: Work of the exact syntheses of dense unitaries that
            the Run's saved preparations made, in the work units of the dense
            synthesis size rule, not measured operations or time. See
            `synthesis_work` above.
        local_prepared_ids: Content hashes of the successful preparations
            made in this Run.
        cancel_requested: The reason given to `Run.cancel`, or `None`. A
            request does not prove that the provider cancelled the job.
        termination_reason: Why the Method ended the run early, or `None`.
        limits: The [`ExecutionLimits`][nwqlib.execution.ExecutionLimits]
            when the trace was taken, or `None` for a trace recorded without
            them.
        limit_amendments: Every increase of the limits so far
            ([`LimitAmendment`][nwqlib.execution.LimitAmendment] records), in
            order.
        container_changes: Every change of the IBM Batch or Session so far
            ([`ContainerChange`][nwqlib.execution.ContainerChange] records),
            in order. Empty when the container never changed.
    """

    schema_version: Literal[5] = 5
    run_id: Text
    plan_id: ContentID
    preparations: Count
    construction_work_reserved: Count | None
    events: tuple[ConsumptionEvent, ...]
    submissions: tuple[SubmissionRecord, ...] = ()
    host_preparations: Count = 0
    host_preparation_work_reserved: Count = 0
    host_invocations: Count = 0
    host_work_reserved: Count = 0
    data_bytes_reserved: Count = 0
    data_bytes: Count = 0
    synthesis_work: Count = 0
    local_prepared_ids: tuple[ContentID, ...] = ()
    cancel_requested: Text | None = None
    termination_reason: Text | None = None
    limits: ExecutionLimits | None = None
    limit_amendments: tuple[LimitAmendment, ...] = ()
    container_changes: tuple[ContainerChange, ...] = ()
    _acquisitions: dict = PrivateAttr(default_factory=dict)

    @property
    def jobs(self) -> int:
        """Number of circuit submissions, including those whose acknowledgement from the backend has not arrived."""
        return len(self.submissions)

    def validate_observation(self, chunk):
        """Check one observation of a circuit against its job and submission item, in constant time."""
        if chunk.execution == "host_kernel":
            return
        submission, item = self._acquisition(chunk.attempt)
        item.validate_observation(chunk, run_id=self.run_id, locator=submission.locator)

    def _acquisition(self, attempt):
        member = self._acquisitions.get(attempt)
        if member is None:
            raise ValueError("quantum observation lacks its actual submission item")
        return member

    @model_validator(mode="after")
    def _host_reservations(self):
        """Check the submissions and host reservations against the recorded attempts.

        The limit amendments are the Run's own records, written by
        ``Run.extend_limits``, so their history is not checked again here.
        """
        self._acquisitions = {}
        if len({s.submission_id for s in self.submissions}) != len(self.submissions):
            raise ValueError("trace submission identities must be distinct")
        for submission in self.submissions:
            if submission.run_id != self.run_id:
                raise ValueError("trace submission belongs to another run")
            for item in submission.items:
                if item.attempt in self._acquisitions:
                    raise ValueError("acquisition appears in more than one submission")
                self._acquisitions[item.attempt] = submission, item
        attempts = set()
        for event in self.events:
            if event.attempt in attempts:
                raise ValueError("trace acquisition attempts must be distinct")
            attempts.add(event.attempt)
            if event.execution == "quantum_circuit":
                member = self._acquisitions.get(event.attempt)
                if (member is None or member[0].submission_id != event.submission
                        or member[1].prepared_id != event.prepared_id):
                    raise ValueError("quantum acquisition differs from its submission item")
        if set(self._acquisitions) != {e.attempt for e in self.events if e.execution == "quantum_circuit"}:
            raise ValueError("submission item inventory differs from actual quantum acquisitions")
        if (len(set(self.local_prepared_ids)) != len(self.local_prepared_ids)
                or len(self.local_prepared_ids) > self.preparations
                or self.host_preparations > self.preparations
                or self.host_invocations != sum(event.host_invocations for event in self.events)
                or self.host_work_reserved != sum(event.host_work for event in self.events)
                or self.data_bytes_reserved != sum(event.data_bytes_reserved for event in self.events)
):
            raise ValueError("trace preparation/host reservations disagree with actual attempted events")
        return self


class RunFailed(RuntimeError):
    """Raised when a run fails, or when the outcome of an attempt cannot be recovered.

    `submit`, `Run.resume` and `Run.wait` raise it. `stage` and `status`
    describe the outcome.

    A recovery error (`stage="recovery"`) reports an attempt whose outcome
    is unavailable, with status `"uncertain"`, even when its submission has
    ended because its output cannot be retrieved. Status `"uncertain"` does
    not claim that the execution failed (see
    [uncertain](../glossary.md#uncertain) in the glossary).

    `locator` and `directory` locate the original job and the saved Run, and
    `failure` is the recorded failure text. `trace` and `exposure` capture
    the attempts and counted work without another backend call. `attempt`
    names the original attempt of a recovery error, whose record and counted
    work are in `trace` and `exposure`.

    The attempt stays counted. When `can_refresh` is true the original
    request can be checked again. Its outcome remains unknown.

    Attributes:
        stage: `"prepare"`, `"execute"` or `"recovery"`.
        status: The observed outcome, such as `"failed"`, `"cancelled"` or
            `"uncertain"`.
        locator: The `JobLocator` of the original provider job or remote
            preparation, with its `job_id`, or `None` when none was
            acknowledged.
        failure: The recorded failure text, or `None`.
        directory: The Run's folder, or `None` for a Run without one.
        trace: The [`ExecutionTrace`][nwqlib.execution.ExecutionTrace] at the
            time of the error.
        exposure: Read-only copy of `Run.exposure` at the time of the error,
            the counted work by outcome.
        attempt: The attempt's identifier for a recovery error, otherwise
            `None`.
        can_refresh: Whether the Run can look for the original outcome again.
            This does not guarantee that the result will become available.
    """

    def __init__(self, *, stage, status, locator, failure, directory, trace, exposure, attempt=None, can_refresh=False):
        # Keep the recovery coordinates and build one message naming each of
        # them. ``exposure`` is copied into read-only mappings, so a caller
        # cannot edit the snapshot it inspects. A recovery error adds the
        # remedy (class docstring), because resubmitting in place is never
        # offered.
        from types import MappingProxyType

        self.stage, self.status = stage, status
        self.locator, self.failure = locator, failure
        self.attempt = attempt
        self.can_refresh = can_refresh
        self.directory, self.trace = directory, trace
        self.exposure = MappingProxyType({
            name: MappingProxyType(dict(values)) for name, values in exposure.items()
        })
        job = "" if locator is None else f"; original job {locator.job_id}"
        cause = "" if failure is None else f": {failure}"
        recovery = "" if directory is None else f"; original run is saved at {directory}"
        unavailable = (
            f". No result yet for original attempt {attempt}. Check the same submission again with "
            "refresh_submissions(run=run). Nothing is resubmitted."
            if stage == "recovery" and can_refresh else
            f"; cannot recover the outcome of original attempt {attempt}. "
            "Inspect the saved evidence or cancel this Run. "
            "To execute the Plan again, start a new Run. "
            "The original attempt remains uncertain and its execution exposure stays charged. "
            "Nothing is resubmitted in this Run."
            if stage == "recovery" else ""
        )
        super().__init__(f"run {stage} {status}{cause}{job}{recovery}{unavailable}")


__all__ += [
    "RegisterMap", "LogicalPreparationReceipt", "NativeDepth", "TemplateBinding", "PreparedArtifact", "PauliValue", "CountBin", "ProbabilityArrays",
    "PayloadRef", "CountsSampling", "EstimateValue", "ReducedValues",
    "Histogram", "ObservationChunk", "ObservationView", "ConsumptionEvent", "ExecutionTrace", "TimingObservation", "ExecutionLimits", "LimitAmendment",
    "ContainerChange", "JobLocator", "SubmissionItem", "SubmissionRecord", "RunFailed",
    "ScalarValue", "KernelApplication", "VerificationReceipt",
    "Run", "PreparedHandle", "PendingPreparation", "prepare_experiment", "refresh_preparation",
    "submit_experiment", "submit_detached", "refresh_submissions",
]


def __getattr__(name):
    """Resolve the lifecycle names on first access.

    ``_prepared_execution`` and ``_remote_preparation`` import this module, so
    importing them here at module level would be circular.
    """
    if name == "refresh_preparation":
        from nwqlib._remote_preparation import refresh_preparation
        return refresh_preparation
    if name in {"Run", "PreparedHandle", "prepare_experiment", "submit_experiment", "submit_detached", "refresh_submissions"}:
        from importlib import import_module
        return getattr(import_module("nwqlib._prepared_execution"), name)
    raise AttributeError(name)
