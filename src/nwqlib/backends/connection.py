"""Backend configurations, the description of a prepared circuit and the rules of backend adapters.

Constructing a configuration, or converting it to and from JSON, imports no
circuit or provider SDK. The adapter methods that use an SDK are called only by
the shared execution code, ``nwqlib._prepared_execution``, after its checks
against the run's limits (docs/development/execution.md).

An adapter is an immutable configuration Record with one of two call shapes.
A synchronous adapter (Aer) implements ``target_for``, ``prepare``, ``submit``
and ``restore_native_data``, and ``submit`` returns the SDK's result. Aer
also defines ``execution_options``: ``submit`` runs a circuit with the
simulator memory of the Run that submits it, and the shared execution code
checks a circuit prepared under another memory before its attempt.
``restore_native_data`` rebuilds the SDK object from a saved circuit when a
prepared circuit of a reopened Run, or one released by
``Run.release_native``, is used again. A detached adapter, whose jobs continue
after Python exits
(NWQ-Sim, Slurm, IBM Runtime, IonQ and Nexus), sets ``supports_synchronous``
false and implements ``target_for``, ``prepare`` (Nexus uses staged remote
preparation instead), ``restore_native``, ``admit_batch``, ``launch`` and
``refresh``, with optional ``reconcile``, ``can_reconcile`` and ``cancel``. Every adapter keeps
these relations, which the shared execution code relies on:

- ``target_for`` and ``admit_batch`` reject an unsupported readout, shot count
  or batch before preparation, upload or submission, so a request that cannot
  run spends no provider work. For a counts, Pauli expectation or probability
  readout, ``target_for`` decides from the readout kind and shots and the
  adapter's own configuration, and treats a probability readout and its
  amplitude form alike, because ``prepare_static`` checks one point for a
  batch that fixes these for all its points.
- An adapter with limits that depend on the Run defines the optional
  ``admit_preparation(observation, classical_widths=..., run=...)`` and
  ``admit_submission(natives, run=...)``. The shared execution code calls the
  first before the preparation charge and its random draw, and the second after
  ``admit_batch``, before the submission intent. Each makes every
  ``run.check_data`` that it can decide from the readout, the saved request bytes
  and its own configuration. Nothing is then counted, reserved or left uncertain,
  and ``Run.extend_limits`` leads past the refusal. A provider that was never
  contacted cannot have received the request, so a refusal known at that point
  must not wait for ``launch``, whose errors make the submission uncertain.
  A size known only from native translation stays in ``prepare``, after its charge.
  An adapter whose limit on one counts request depends on the circuit's
  qubits, as IonQ's response limit and IBM's explicit ``initial_layout`` do,
  defines the optional ``admit_counts_request(width=..., shots=...)``, which
  the shared execution code calls for a counts readout with the qubits of the
  point's registers, also before the charge.
- An adapter whose shots of one counts request must lie in a range that its
  configuration fixes, such as a provider's per-program limit, IBM's
  twirling split or IonQ's response limit on the circuits' known width, may
  define ``counts_shot_range(run)``, which returns the
  inclusive ``(lo, hi)`` or None, or raises ``ValueError`` when the
  configuration admits no counts request, as IBM twirling without an integer
  split does. A static Plan checks this range while
  checking the target of each readout before preparation. Each setting of a pilot or main stage is
  one request, and the shared stage execution checks a stage against the
  range before it creates the stage's settings (``_prepared_execution._admit_stage_requests``).
  ``target_for``, ``admit_preparation`` or ``prepare`` still checks each request.
- The shared execution code saves the submission intent and the circuits and
  shots set aside for it (its exposure) before calling ``launch``. ``launch``
  sends one create request, labels it with a name, tag or spool path derived
  from the submission UUID and returns the provider's job locator. The adapter
  never retries a create request, because a request whose acknowledgement was
  lost may already have been accepted. The IBM SDK may still retry certain
  server errors under IBM's safe-retry rules (docs/ibm.md).
- ``reconcile`` runs only for an intent without a locator. It searches by that
  label and returns None when nothing matches. Absence does not prove
  rejection, so the intent stays uncertain with its exposure counted against
  the limits, and no replacement job is launched. Several matches raise for
  IBM and Nexus and return None for Slurm. IonQ has no ``reconcile`` method,
  since no exact lookup is qualified for its API. Its lost acknowledgement
  therefore raises RunFailed with the outcome still uncertain.
  An optional ``can_reconcile`` hook may use existing submission metadata to
  determine whether automatic waiting can detect progress. A refusal raises
  with status uncertain and leaves later explicit retrieval possible. The hook
  must not submit or run a scientific computation. Without the hook, a
  ``reconcile`` that returns None leaves no job to wait on, so ``Run.wait``
  without a timeout raises that error after the search, and ``Run.resume``
  and a ``wait`` with a timeout search again (``Run._raise_unlocated``).
- ``refresh`` reads the original job and never submits. When a later item
  fails, it returns the items already decoded together with that exception in
  ``BackendRefresh.error``, so the shared execution code saves them before
  raising.
- ``cancel`` sends one request for the original job. Only a later provider
  status confirms cancellation, and the circuits and shots set aside stay
  counted. An exception from it does not stop ``refresh`` of the same job,
  because a provider may refuse to cancel a job that already ended. The shared
  execution code raises it after saving what the refresh found.
- An adapter with staged remote preparation (Nexus) defines
  ``cancel_preparation(locator, run=...)``, which sends one request for the
  original compile job under the same relations: only a later
  ``refresh_compile`` status confirms it, and an exception from it does not stop
  that read of the job.
- Each adapter translates measurement maps and bit order in one decoder
  (``_decode`` for IBM, IonQ and Nexus, ``_submit_aer_execution`` for Aer and
  ``NWQSimBackend._result`` with the runner for NWQ-Sim and Slurm).
  Count keys are bit strings over
  the global classical bits with bit 0 rightmost. Probability keys follow the
  requested qubit tuple with its first qubit rightmost. An adapter may instead
  return probabilities as a dense float64 array of length
  ``2**len(qubits)`` or an ``(indices, values)`` pair, and counts as an
  ``(indices, counts)`` pair. The index, uint64 or, for probabilities of more
  than 64 qubits, packed words, has the first requested qubit, or classical
  bit 0, as its least significant bit. Pauli labels use Qiskit order, with
  qubit 0 rightmost.
- Provider responses, result files and saved payloads that NWQLib reads or
  parses are checked by ``run.check_data`` before the read or parse. Decode
  arrays whose size follows from the requested shots are checked when the
  experiment is prepared, before it is submitted. Provider metadata that
  only a paid job's result gives is saved at its actual size and counted
  when the outcome is saved. Transfers inside a provider SDK are outside
  these checks.
- An adapter that returns ``estimated_observable`` defines
  ``estimate_bytes(record, max_bytes=...)``, the JSON bound of the saved
  estimate without its provider metadata, which the Run reserves before
  submission.
- ``qualification_notice`` states the scope of the evidence once per Run. A simulator
  check covers only the configuration tested.

An adapter that binds parameterized circuits sets ``supports_template_pubs``,
and ``template_readouts`` when it binds only some readout kinds (Aer binds
counts). The Run then asks the Method for experiments
that share one circuit up to rotation angles (``Method.row_templates``),
among those whose readout the adapter binds. An adapter whose translation
can need concrete angles defines ``translates_template(circuit)``, and the
Run prepares the experiments of a template it refuses, or of a template
without parameters, one by one. The Run
passes ``prepare`` that circuit with its angles as parameters once per
template, and reports the compiled parameter order in
``NativePreparation.parameters``. Before binding, the Run passes every
experiment's values to ``fold_template(native, rows)``. It returns None
when the compiled template runs as compiled, and otherwise each
experiment's correction class and values by name. The Run then binds the
experiments of each class to one circuit that ``template_class`` builds
from the compiled template without compiling again, and a later preparation
gets the compiled template back from its saved bytes with
``restore_template``. ``bind_template(native, values, runtime=...)`` returns
the native object of one experiment from the native object of the template
circuit it runs, the compiled template or its class circuit, with ``values``
in that circuit's parameter order, and the preparation-record fields that
the experiment does not share with the template. IBM shares them all, since
its runtime seed only compiles. Aer runs each experiment with the seed of
its own ``runtime``, so its record keeps that runtime and its counts
sampling. A detached adapter sends the bound experiments of a Run as one job,
and a synchronous one (Aer) runs each as its own attempt. ``restore_native``
rebuilds a bound experiment from a preparation record whose ``template``
holds the values. ``result_keys(natives)``
gives each item's result key, saved with the submission before ``launch``,
so the position of each experiment in the provider's batch is recorded
before the job exists. Each experiment keeps its own preparation record,
attempt and shots.
"""

from dataclasses import dataclass, replace
from functools import cache
from importlib.metadata import version
import platform
from typing import ClassVar, Literal
from uuid import uuid4

from pydantic import PrivateAttr

from nwqlib.core.records import Record, Source, Text
from nwqlib.execution import CountsSampling, NativeDepth, RegisterMap, SubmissionItem


# Preparations in one process use the same installed SDK versions.
version = cache(version)


@dataclass(frozen=True)
class NativePreparation:
    """The SDK object that a backend's ``prepare`` returns, with the facts its preparation record keeps.

    ``_finish_native_preparation`` copies these fields into the
    ``PreparedArtifact`` preparation record and saves ``payload`` beside it, so
    the record describes the object that will execute.

    Attributes:
        native: The prepared input in the backend SDK's own form, not an executable rebuilt from metadata.
        target: Source identifying the chosen device or simulator target.
        compiler: Source identifying the preparation or compiler operation that was performed.
        native_basis: Gate names after preparation, those of the target or, as IonQ records, those this circuit uses.
        environment: Versions recorded from the preparation process.
        quantum_layout: Ordered quantum registers of the prepared circuit and their global bit indices.
        classical_layout: Ordered classical registers of the prepared circuit and their global bit indices.
        logical_to_native: Map from the logical wires to the wire positions of the prepared circuit.
        operations: Operation count of the prepared circuit. None if unavailable.
        population: Whether a measurement or reset before the readout conditions the read state:
            "unconditional", "native_conditioned" or an explicit "unknown".
        transformation: Description of how the chosen circuit became this prepared input.
        payload: Optional bytes of the prepared input, saved for later restoration. None if not supplied.
        payload_format: Identifier of the payload's byte format. None without a payload format.
        counts_sampling: Fresh/fixed-seed/unknown sampling-source description for counts. None for other readouts.
        provider_options_json: Optional serialized effective provider settings, excluding credentials.
        probability_window_exclusions: Labels of the prepared operations, readout path,
            simulator version or non-default compiler optimization level that the
            roundoff derivation of exact probabilities does not cover, an empty
            tuple when it covers everything, or None when not assessed.
        statevector_roundoff: The ``(t, e)`` error bound of the classical phase
            correction of the saved statevectors, the componentwise maxima
            over the save keys (``PreparedArtifact.statevector_roundoff``).
            The pair ``(t, e)`` bounds the output phase product on saved
            statevectors. ``(0.0, 0.0)`` denotes an assessed zero-error
            operation, including no product or multiplication by the
            represented factor ``(1.0, ±0.0)`` under the arithmetic model of
            the classical computation. ``None`` means the classical correction
            was not assessed.
        initial_state_error: The bound ``initial_state_defect`` of the state
            vector that the simulator sets directly as its initial state in
            place of a direct preparation circuit, or None when it sets none
            (``PreparedArtifact.initial_state_error``).
        native_depth: The native two-qubit depth of ``native`` on the
            backend's target (``NativeDepth``), or None when the backend does
            not compute it. It is qualified only when the backend also
            establishes that the provider executes ``native`` unchanged.
        parameters: Names of the parameters that ``native`` keeps, in the
            order of the provider's binding columns, for a template, and empty
            for a bound circuit. When the adapter folds the template for each
            experiment (``fold_template``), the folded circuits that run have
            their own parameters, recorded in each experiment's
            ``TemplateBinding``.
    """

    native: object
    target: Source
    compiler: Source
    native_basis: tuple
    environment: tuple
    quantum_layout: tuple
    classical_layout: tuple
    logical_to_native: tuple
    operations: int | None
    population: str
    transformation: str
    payload: bytes | None = None
    payload_format: str | None = None
    counts_sampling: CountsSampling | None = None
    provider_options_json: str | None = None
    probability_window_exclusions: tuple[str, ...] | None = None
    statevector_roundoff: tuple[float, float] | None = None
    initial_state_error: float | None = None
    native_depth: NativeDepth | None = None
    parameters: tuple[str, ...] = ()


@dataclass(frozen=True)
class BackendRefresh:
    """What one ``refresh`` call learned about an original job.

    ``refresh_submissions`` saves ``status`` and ``associations`` first and
    then saves ``results``. When ``error`` is set, the results decoded before
    it are still saved, and the error is raised afterwards.

    Attributes:
        status: Common submission state reported by this refresh: "acknowledged"
            (still pending), "completed", "failed", "cancelled" or "uncertain"
            (the outcome cannot be established and nothing is resubmitted).
        results: Original item keys paired with available backend results. Already saved items are not new measurements.
        provider_status: Raw provider state label, or None if unavailable.
        failure: Provider failure explanation without changing prior observations. None when absent.
        native_simulations: Number of simulations that the backend reports, or None when unavailable.
        associations: Newly learned references to child jobs or results, tied to original submission items.
        error: Original retrieval or decoding exception, raised after the available state is saved. None on a successful refresh.
        terminal_without_result: With status "uncertain", the provider or the local system has confirmed
            that the job ended and no result is available now. ``Run.wait`` then stops with ``RunFailed``
            instead of polling. A later refresh can still collect a result that arrives. It stays False
            where a result can legitimately appear later, such as a Slurm job that reports COMPLETED
            before its file is visible on a shared file system.
    """

    status: str
    results: tuple = ()
    provider_status: str | None = None
    failure: str | None = None
    native_simulations: int | None = None
    associations: tuple[SubmissionItem, ...] = ()
    error: Exception | None = None
    terminal_without_result: bool = False


def environment(packages):
    """Record installed package and Python versions of the process that prepared a circuit.

    Preparation records carry these Sources so a result can be traced to the SDK
    versions that produced its prepared input, not to whatever is installed when it
    is reopened. The package Sources (``reference="importlib.metadata"``) also
    decide whether a requested native-depth limit can use the saved depth for a
    new submission (``inspection.check_native_depth_cap``). The Python Source
    is provenance only.
    """
    return tuple(Source(name=name, version=version(name), domain="actual preparation process package",
                        reference="importlib.metadata") for name in packages) + (
        Source(name="python", version=platform.python_version(), domain="actual preparation process",
               reference="platform.python_version"),)


def _run_state_threads(run):
    """The positive state-update thread cap of an open Run's Aer statevector simulations.

    The value (``qiskit_aer._aer_state_threads``) is resolved once while the
    Run is open and kept in its in-memory state, not in the saved
    backend context, so the memory check of saved buffers and every
    preparation of that open Run use the same cap, which
    ``_prepare_aer_execution`` passes to Aer as ``max_parallel_threads``. A
    reopened Run resolves it on its own host. A restored prepared circuit
    keeps the cap recorded in its preparation metadata.
    """
    from nwqlib.backends import qiskit_aer as aer
    return run._state.setdefault("aer_state_threads", aer._aer_state_threads())


def executed_stop(length, *, position=None, last=None):
    """Return how many of a circuit's ``length`` top-level instructions a local simulator translates and runs.

    Aer's statevector target and the local NWQ-Sim runner run only the
    instructions before the resolved ``position`` of an exact Pauli readout,
    or before the ``last`` resolved boundary of a trajectory, and every
    instruction for any other readout. A later instruction, and the tree of a
    direct preparation in it, is never built. Both adapters truncate there,
    and the Run's check of direct preparation trees counts the same prefix.
    """
    return position if position is not None else last if last is not None else length


def coherent_body_issue(circuit, stop=None):
    """The first operation of a parameter-bound circuit body that a pure-state trajectory cannot evaluate, or None.

    Only the executed prefix, the first ``stop`` instructions (all when
    None), is inspected: nothing after the last observation is executed, so
    an operation there cannot change an earlier statistic.

    A trajectory evaluates the declared points of one deterministic, noiseless
    coherent evolution, so the circuit body and its readout views must not
    introduce measurement-conditioned evolution, resets, postselection or
    non-unitary channels. A Qiskit ``Gate`` denotes a unitary operation and is
    accepted.
    A barrier or delay does not act on the state. A measurement, a reset or a
    control-flow operation is refused wherever it occurs, including inside the
    definition of a composite instruction, so a composite (``Initialize``
    among them, whose definition resets) cannot hide one. Any other
    instruction is accepted only through its definition, each shared
    definition being inspected once. An opaque instruction without one has no
    established pure-state semantics and is refused. No operator is built and
    nothing is simulated.
    """
    from qiskit.circuit import Barrier, ControlFlowOp, Delay, Gate, Measure, Reset
    seen = set()

    def issue(body, outer, stop=None):
        for item in body.data[:stop]:
            operation = item.operation
            if isinstance(operation, (Gate, Barrier, Delay)):
                continue
            label = repr(operation.name) if outer is None else f"{outer!r} contains {operation.name!r}, which"
            if isinstance(operation, (Measure, Reset, ControlFlowOp)):
                return f"operation {label} measures, resets or branches"
            definition = operation.definition
            if definition is None:
                return f"operation {label} is an opaque instruction without a definition"
            if id(definition) not in seen:
                seen.add(id(definition))
                found = issue(definition, outer or operation.name)
                if found is not None:
                    return found
        return None

    return issue(circuit, None, stop)


def circuit_layout(circuit, registers):
    """Map each named register to its circuit-global bit indices, least significant first."""
    return tuple(RegisterMap(name=reg.name, bits=tuple(circuit.find_bit(bit).index for bit in reg)) for reg in registers)


class AerBackend(Record):
    """Local Qiskit Aer simulator, the default backend of `prepare` and `solve`.

    Build it with `AerBackend()` for noiseless simulation, or with
    `AerBackend.from_noise_model(model)` for a Qiskit Aer noise model, and pass
    it as `backend=` to [`solve`][nwqlib.scientist.solve] or
    [`prepare`][nwqlib.scientist.prepare]. It needs the `aer` extra
    (`pip install "nwqlib[aer]"`) and no credentials.

    A noise model acts on sampled counts only. An exact expectation,
    probability or amplitude would describe neither the noiseless circuit nor
    the noisy samples, so NWQLib rejects those readouts on a noisy backend
    before any circuit is built.

    The backend holds the caller's `NoiseModel` object without copying or
    serializing it, so keep that model unchanged while this backend or its
    prepared circuits are in use.

    `Run.save` saves the model as the SDK's dictionary with NumPy array files.
    `load_run` attaches the rebuilt model to the reopened Run's own copy of
    this configuration (`run.backend`) and leaves the backend passed to
    `load_run` unchanged. `revise` keeps the attached model while
    `noise_model_id` is unchanged. The [Aer guide](../aer.md) covers readouts,
    noise and circuit inspection.

    Attributes:
        kind: Fixed `"qiskit_aer"`, the backend type.
        noise_model_id: Default `None`, no noise model. The method
            `from_noise_model` sets it to a fresh UUID that identifies the
            model object this backend holds, not the model's contents. A
            configuration rebuilt from JSON with this field set holds no model
            and raises when used.
    """

    kind: Literal["qiskit_aer"] = "qiskit_aer"
    noise_model_id: Text | None = None
    _noise_model: object = PrivateAttr(default=None)
    # Experiments that share one circuit up to its angles (Method.row_templates)
    # are lowered and translated once per template and run one by one, each
    # with its own seed (bind_template). Only counts are bound: their
    # preparation record depends on no angle, while the probability-window
    # exclusions and phase factors of an exact readout read concrete angles.
    supports_template_pubs: ClassVar[bool] = True
    template_readouts: ClassVar[frozenset] = frozenset({"counts"})

    @classmethod
    def from_noise_model(cls, model):
        """Return an Aer backend that applies a Qiskit Aer noise model to sampled counts.

        The model is held without copying, and `qiskit_aer` is imported only by
        this call.

        Args:
            model (qiskit_aer.noise.NoiseModel): The noise model to apply.

        Returns:
            backend (AerBackend): A new backend whose `noise_model_id` is a fresh UUID.

        Raises:
            TypeError: If `model` is not a Qiskit Aer `NoiseModel`.
        """
        from qiskit_aer.noise import NoiseModel
        if not isinstance(model, NoiseModel):
            raise TypeError("from_noise_model requires a Qiskit Aer NoiseModel")
        backend = cls(noise_model_id=str(uuid4()))
        backend._noise_model = model
        return backend

    def _bound_noise_model(self):
        """The attached NoiseModel, or None for a noiseless backend.

        A configuration that has a ``noise_model_id`` but holds no model, for
        example one rebuilt from JSON, raises instead of running noiselessly.
        """
        if self.noise_model_id is not None and self._noise_model is None:
            raise ValueError("Aer noise model is unbound; load_run restores its saved SDK input, "
                             "or use from_noise_model to start a new explicit binding")
        return self._noise_model

    def revise(self, **changes):
        """Revise the configuration, keeping the attached model while ``noise_model_id`` is unchanged.

        ``Record.revise`` and ``Record.model_copy`` rebuild the record from its
        fields, which drops private attributes such as the attached model.
        """
        revised = super().revise(**changes)
        if revised.noise_model_id == self.noise_model_id:
            revised._noise_model = self._noise_model
        return revised

    def model_copy(self, *, update=None, deep=False):
        """Copy the configuration, keeping the attached model as ``revise`` does."""
        copied = super().model_copy(update=update, deep=deep)
        if copied.noise_model_id == self.noise_model_id:
            copied._noise_model = self._noise_model
        return copied

    def target_for(self, observation):
        """Select the counts or statevector target, rejecting a noisy exact readout first.

        Noise acts on sampled counts. An exact expectation, probability or
        amplitude with an attached noise model would describe neither the ideal
        nor the noisy measurement statistics, so it is rejected before the
        circuit is built.
        """
        from nwqlib.backends.targets import AER_COUNTS_TARGET, AER_STATEVECTOR_TARGET
        if self.noise_model_id is not None and observation.kind != "counts":
            raise ValueError("explicit Aer noise supports counts; exact readouts require a noiseless backend")
        self._bound_noise_model()
        return AER_COUNTS_TARGET if observation.kind == "counts" else AER_STATEVECTOR_TARGET

    def prepare(self, circuit, *, observation, runtime, position, source_definitions, run, snapshot, views=None):
        """Build the Aer circuit of one logical circuit and describe the prepared input.

        ``views`` maps the tail and inverse definition of each trajectory
        readout view to its logical circuit on the registers of the circuit
        body. Each is checked like the body and inserted at its view's
        position.

        Translated gate definitions are cached per Run and target, keyed by the
        source gate object, so repeated preparations of one construction
        translate each definition once. ``keep_sources`` drops cache entries
        whose source gates are no longer in the current construction, which
        bounds the cache during parameter scans. On a noise target without the
        unitary instruction, translation takes the exact syntheses of dense
        unitaries from the Run's synthesis cache
        (``Run._exact_dense_unitaries``), so a definition that is translated
        again after ``keep_sources`` dropped it needs no new synthesis. The
        noise model is attached once per Run context. Counts record a
        fixed-seed sampling source because the Plan's runtime seed selects
        Aer's random stream. Amplitude readout requires the unconditional
        pre-final-measurement state, since a measurement-conditioned
        trajectory is not the requested state.
        """
        from nwqlib.backends import qiskit_aer as aer
        target = self.target_for(observation)
        # A trajectory's position is the tuple of its resolved point
        # boundaries (ReadoutDetails.boundaries), resolved before this call.
        trajectory, phase_keys = None, frozenset()
        if observation.kind == "trajectory":
            if (type(position) is not tuple
                    or position != observation.boundaries(len(circuit.data))):
                raise ValueError("a trajectory is prepared with the resolved boundaries of its bound body")
            # Only the executed prefix, through the last point, is checked.
            self._refuse_inadmissible_trajectory(circuit, stop=position[-1])
            for tail in (views or {}).values():
                self._refuse_inadmissible_trajectory(tail)
            trajectory = aer._trajectory_saves(observation, position)
            # A saved state that serves an amplitude point, or a reduction
            # whose reducer is not registered phase invariant, gets the phase
            # of its own prefix. One serving only phase-invariant reductions
            # may be read with the executed circuit's phase.
            from nwqlib.core.planning import registered_reducer
            phase_keys = frozenset(
                keys for point, (_, kind, keys) in zip(observation.positions, trajectory[1], strict=True)
                if kind == "amplitudes" or (kind == "reduction"
                                            and not registered_reducer(point.reducer).phase_invariant))
        # Aer reads max_memory_mb=0 as the system memory.
        memory_mb = run.limits.simulator_memory() or 0
        context = run._state["backend_context"]
        preparations = context.setdefault("aer_preparations", {})
        if target.name not in preparations:
            preparations[target.name] = aer._AerPreparation()
            from nwqlib._run_archive import _CacheEntries
            preparations[target.name]._blocks = _CacheEntries(prefix=("aer", target.name),
                changes=run._state["cache_changes"])
        # Release the cached definitions, in every target's cache, whose source
        # gates are not in the current selection (``_AerPreparation.keep_sources``).
        sources = tuple(source_definitions)
        for owner in preparations.values():
            owner.keep_sources(iter(sources))
        noise = None
        if self.noise_model_id is not None:
            noise = context.setdefault("noise_model", self._bound_noise_model())
        options = {} if noise is None else {"noise_model": noise}
        # A direct preparation that opens the circuit is set as the whole
        # initial state when the readout allows it and its memory fits, the
        # decision that the Run's check before the charge also takes
        # (qiskit_aer._direct_initial_state_bytes). The executed prefix
        # contains it when the last trajectory boundary or the readout
        # position is at least one. Otherwise its circuit is built as before.
        initial = None
        if aer._direct_initial_state_bytes(
                observation, noiseless=noise is None,
                observes=(max(position) if trajectory is not None else position) >= 1,
                width=circuit.num_qubits, memory_mb=memory_mb, state_threads=_run_state_threads(run)) is not None:
            initial = aer._initial_state(circuit)
        native = aer._prepare_aer_execution(target, circuit, shots=observation.shots or None, seed=runtime.seed,
            pauli_expectation_readout=((position, observation.labels) if observation.kind == "pauli_expectation" else None),
            probability_qubits=observation.qubits if observation.kind == "probabilities" else None,
            trajectory=trajectory, phase_keys=phase_keys, views=views, preparation=preparations[target.name],
            simulator_memory_mb=memory_mb, state_threads=_run_state_threads(run),
            exact_synthesis=run._exact_dense_unitaries, initial_state=initial, **options)
        if trajectory is not None and native.simulator.options.method != "statevector":
            # Pure-state execution is established by the effective method,
            # not by the absence of a noise-model option.
            raise ValueError(f"an Aer trajectory requires deterministic noiseless pure-state execution; "
                             f"the selected simulator method is {native.simulator.options.method!r}")
        native.metadata["simulator_memory_mb"] = memory_mb
        native.metadata["simulator_method"] = native.simulator.options.method
        native.metadata["simulator_zero_threshold"] = native.simulator.options.zero_threshold
        # A template (Method.row_templates) keeps its angles as parameters,
        # which each experiment binds at submission (bind_template).
        parameters = tuple(parameter.name for parameter in native.circuit.parameters)
        if parameters:
            native = replace(native, parameters=parameters)
        population = ("unconditional" if observation.kind == "counts" else native.metadata["readout_population"])
        if observation.kind == "amplitudes":
            if native.metadata.get("statevector_semantics") != "pre_final_measurement":
                raise ValueError("amplitudes require an unconditional pre-final-measurement trajectory")
            population = "unconditional"
        elif trajectory is not None and any(point.kind == "amplitudes" for point in observation.positions):
            if native.metadata.get("statevector_semantics") != "pre_final_measurement":
                raise ValueError("amplitude points require an unconditional pre-final-measurement trajectory")
        return NativePreparation(native=native,
            target=Source(name=target.name, version=self.native_target_version(),
                domain=target.description + ("; explicit noise model" if noise is not None else ""),
                reference="nwqlib.backends.qiskit_aer actual target"),
            compiler=Source(name="Aer native decomposition"
                    + ("" if "unitary" in native.simulator.target.operation_names
                       else " with exact dense-unitary synthesis")
                    + (" and noise-target basis translation" if
                    native.metadata.get("execution_preprocessing", {}).get("native_basis_translation") else ""), version=version("qiskit"),
                domain="selected logical instruction positions; no inventory transpilation",
                reference="nwqlib.backends.qiskit_aer._prepare_aer_execution"),
            native_basis=tuple(sorted(native.simulator.target.operation_names)),
            environment=environment(("nwqlib", "numpy", "qiskit", "qiskit-aer")),
            quantum_layout=circuit_layout(native.circuit, native.circuit.qregs),
            classical_layout=circuit_layout(native.circuit, native.circuit.cregs),
            logical_to_native=tuple(range(circuit.num_qubits)), population=population,
            # G, the operation count of the exact-probability window
            # (``_validation.exact_probability_window``), counts the native
            # evolution operations of a coherent statevector readout and no save
            # instruction (qiskit_aer._aer_operation_counts).
            # A body with control flow has no fixed native count and keeps its
            # instruction inventory. Shot sampling keeps its own count.
            operations=(aer._aer_operation_counts(native.circuit)[0] if observation.kind != "counts"
                        and not native.circuit.has_control_flow_op() else len(native.circuit.data)),
            counts_sampling=CountsSampling(kind="fixed_seed", seed=runtime.seed) if observation.kind == "counts" else None,
            probability_window_exclusions=native.metadata.get("probability_window_exclusions"),
            # The envelope of the stored phase factors, (0, 0) when no saved
            # state is multiplied, including every non-trajectory readout.
            statevector_roundoff=aer._statevector_roundoff(native),
            initial_state_error=native.metadata.get("initial_state_error"),
            parameters=parameters,
            transformation="fresh logical container with run-owned definitions; shared Aer lowering/readout; "
                "owned in-process snapshot; selected simulator memory limit, no process RSS claim"
                + ("; initial direct preparation set as the state vector"
                   if native.metadata.get("initial_state_error") is not None else "")
                + (f"; parameterized template bound per experiment ({len(parameters)} parameters)"
                   if parameters else ""))

    def translates_template(self, circuit):
        """Whether Aer translates the template ``circuit`` (``Method.row_templates``) with its angles left as parameters.

        A parameter of a Qiskit standard gate stays a parameter through
        translation (``qiskit_aer._standard_gate_parameters``). Any other
        operation that carries a parameter, such as a ``HamiltonianGate``
        whose time is a parameter, can need its value to be translated, so
        the Run prepares the experiments of that template one by one.
        """
        from nwqlib.backends.qiskit_aer import _standard_gate_parameters
        return _standard_gate_parameters(circuit)

    def fold_template(self, native, rows):
        """Return None: an Aer template runs as translated, with each experiment's values bound to it."""
        return None

    def bind_template(self, native, values, *, runtime):
        """Return one experiment's native object for the translated template ``native`` and its own record fields.

        The experiment shares the template's circuit object and binds
        ``values``, in the order of ``native.parameters``, at submission
        (``qiskit_aer._submit_aer_execution``). It runs with the seed of its
        own ``runtime``, so its preparation record keeps that runtime and the
        counts sampling of that seed. Its other record fields are the
        template's, because a counts preparation depends on no angle.
        """
        if not native.parameters or len(values) != len(native.parameters):
            raise ValueError("an Aer template binding needs one value for each template parameter")
        bound = replace(native, metadata={**native.metadata, "seed_simulator": runtime.seed}, values=tuple(values))
        return bound, dict(runtime=runtime, counts_sampling=CountsSampling(kind="fixed_seed", seed=runtime.seed))

    def admit_simulation_memory(self, observation, *, width, memory_mb, run, state_threads=None):
        """Check the memory of a statevector simulation of ``width`` qubits and its saved results against ``memory_mb``.

        This is the Aer check before the Aer circuit is built
        (``qiskit_aer._admit_aer_saved_buffers``): the live state, the saved
        state of an amplitude readout or the vector of a probability
        readout, and for a trajectory its saved results and marginal
        workspace. A counts readout runs on the counts target, whose
        simulation method Aer chooses, so it is not checked here and Aer's
        own ``max_memory_mb`` bounds it. The trajectory memory check
        uses the same positive thread cap passed to Aer's
        ``max_parallel_threads`` (``_run_state_threads``). The cap is part of the
        effective preparation configuration and is reapplied on restoration,
        so a circuit already prepared is checked with the cap it recorded,
        passed as ``state_threads``.
        Saved marginal workspace is counted for at most that many
        state-update threads under the CPU double-statevector execution
        configuration. Returns the bytes of the kept saves (saved states,
        probabilities and expectations), which stay held while the host
        reduces the saved states after the simulation, or 0 for counts.
        """
        if observation.kind == "counts":
            return 0
        from nwqlib.backends import qiskit_aer as aer
        return aer._admit_aer_saved_buffers(observation, width=width, memory_mb=memory_mb,
                                            state_threads=state_threads or _run_state_threads(run))

    def native_target_version(self):
        """Version of the executing package, ``qiskit-aer``, recorded in the target and chunk sources of each preparation record."""
        return version("qiskit-aer")

    def native_job_id_length(self):
        """Encoded length of Aer's job identifier, 36 characters.

        qiskit-aer 0.18.0 generates it with ``str(uuid.uuid4())`` in its own
        ``AerBackend.run``.
        """
        return 36

    def _refuse_inadmissible_trajectory(self, circuit, stop=None):
        """Refuse a trajectory that is not one noiseless coherent evolution, before the circuit is built.

        This is the trajectory admissibility check of the Aer adapter
        (``coherent_body_issue``). A trajectory has zero raw shots, which does
        not allow measurement-conditioned, reset, postselected,
        noisy-trajectory or outcome-dependent evolution. A bound noise model is
        refused earlier, by ``target_for``, for every readout other than
        counts, and ``prepare`` checks the effective simulator method after
        the circuit is built. ``stop`` is the last point's boundary, so only the executed
        prefix of the body is checked.
        """
        issue = coherent_body_issue(circuit, stop)
        if issue is not None:
            raise ValueError(f"an Aer trajectory requires a coherent body; {issue}")

    def submit(self, native, *, submission_id, run):
        """Execute the prepared Aer circuit synchronously with the simulator memory of ``run`` (``execution_options``), and return its raw output."""
        from nwqlib.backends.qiskit_aer import _submit_aer_execution
        options = self.execution_options(native, run=run)
        if options:
            return _submit_aer_execution(native, run_options=options)
        return _submit_aer_execution(native)

    def execution_options(self, native, *, run):
        """Return ``{"max_memory_mb": m}`` when the simulator memory m of ``run`` differs from the one ``native`` was prepared with, else ``{}``.

        A circuit runs with the Run's current simulator memory, passed to Aer
        as ``max_memory_mb``, 0 for Aer's own default when the computer
        reports no physical memory. The preparation metadata records the
        memory that the circuit's simulator was built with. A circuit prepared
        before the Run's limit changed, or before the Run was reopened on a
        computer with another physical memory, keeps that simulator, and its
        job takes the current memory instead, with its other options as
        prepared. Before its attempt,
        ``_prepared_execution._admit_execution_memory`` checks such a circuit
        against this memory.
        """
        memory_mb = run.limits.simulator_memory() or 0
        return {} if native.metadata["simulator_memory_mb"] == memory_mb else {"max_memory_mb": memory_mb}

    def restore_native_data(self, record, circuit, metadata, *, run, initial_state=None):
        """Restore the already built Aer circuit and the effective simulator options.

        ``initial_state`` reads the saved source vector of a preparation set
        directly as the initial state when called
        (``_PreparedAerExecution.initial_state``), or is None. A record bound
        to a template (``record.template``) gets the saved template circuit,
        which the template's experiments share, with its own values.
        """
        from qiskit_aer import AerSimulator
        from nwqlib.backends.qiskit_aer import _PreparedAerExecution, _restore_aer_readout, _trajectory_saves
        from nwqlib.backends.targets import AER_STATEVECTOR_TARGET
        observation = record.observation
        trajectory = observation.kind == "trajectory"
        _restore_aer_readout(circuit, observation, record.boundaries if trajectory else ())
        target = self.target_for(observation)
        options = dict(method=metadata["simulator_method"], seed_simulator=record.runtime.seed,
                       max_memory_mb=metadata["simulator_memory_mb"],
                       zero_threshold=metadata["simulator_zero_threshold"])
        if target.name == AER_STATEVECTOR_TARGET.name:
            # The thread cap that the saved-buffer admission used.
            options["max_parallel_threads"] = metadata["simulator_max_parallel_threads"]
        if self.noise_model_id is not None:
            options["noise_model"] = self._bound_noise_model()
        return _PreparedAerExecution(AerSimulator(**options), circuit, target,
            observation.shots or None,
            (observation.position, observation.labels) if observation.kind == "pauli_expectation" else None,
            observation.qubits if observation.kind == "probabilities" else None, metadata,
            _trajectory_saves(observation, record.boundaries) if trajectory else None, initial_state,
            **({} if record.template is None else dict(parameters=record.template.parameters,
                                                       values=record.template.values)))
