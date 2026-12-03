"""Build of the NWQ-Sim runner, and the adapter for local NWQ-Sim jobs that continue after Python exits.

NWQLib runs NWQ-Sim through its own small runner (``_native/nwqsim_runner.cpp``)
compiled for one public backend/method pair. Python translates each circuit to
Qiskit-convention U and CX gates, writes one JSON request into a spool
directory named by the submission UUID, and launches the runner as a separate
process that continues after Python exits. The runner writes one terminal result file, beside binary files for
amplitudes, probability marginals and saved trajectory states, and a CPU/SV
trajectory request is evolved once and observed at every point. After a crash it leaves
a ``.claim`` directory, which marks an attempt whose outcome must be checked
before anyone reruns it. ``reconcile`` uses the same spool path to match a lost
launch acknowledgement with its result without starting a second process.
docs/nwqsim.md records the qualified NWQ-Sim revision, the reason revision
``b35763d`` is rejected, and the byte formulas used by ``_buffer_bytes``.
"""

from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass
from importlib.metadata import version
import cmath
import json
from math import isfinite
import os
import platform
import shutil
import subprocess
from tempfile import TemporaryDirectory
from typing import Annotated, ClassVar, Literal
from uuid import UUID

from pydantic import Field, model_validator

from nwqlib._limits import least
from nwqlib.backends.capabilities import BackendCapability, BackendTarget
from nwqlib.core.records import PositiveInt, Record, Source, Text
from nwqlib.execution import CountsSampling
from nwqlib.operators.access import Count

# The runner protocol: request, result, failure packet and --describe. The
# runner checks the same string, and no reader accepts another format.
NWQSIM_FORMAT = "nwqlib.nwqsim/3"

# CPU/SV executes trajectories: several positions, readout views, and every
# registered reduction on its saved state (``_trajectory_request``).
NWQSIM_CPU_TARGET = BackendTarget(name="nwqsim_cpu_sv", provider="nwqsim",
    description="NWQ-Sim CPU statevector execution with native sampling or exact readout",
    capabilities=(BackendCapability.STATEVECTOR, BackendCapability.COUNTS, BackendCapability.EXPECTATION),
    native_basis_gates=("u", "cx"),
    readouts=("counts", "pauli_expectation", "probabilities", "amplitudes", "trajectory"),
    readout_features=("multi_position", "views"), reducers="registered",
    artifacts=(NWQSIM_FORMAT,))


def _target(backend, method):
    """Return the declared target. Only CPU/SV reads the amplitudes in host memory, so only it has exact readouts."""
    if backend == "CPU" and method == "SV":
        return NWQSIM_CPU_TARGET
    return BackendTarget(name=f"nwqsim_{backend.lower()}_{method.lower()}", provider="nwqsim",
        description=f"NWQ-Sim {backend}/{method} native counts; platform qualification is separate",
        capabilities=(BackendCapability.COUNTS,), native_basis_gates=("u", "cx"),
        readouts=("counts",), artifacts=(NWQSIM_FORMAT,))


def _route(backend, method, ranks):
    """Reject backend, method and rank combinations that NWQ-Sim's public state-creation function cannot run as configured.

    Both distributed statevector implementations partition the computational basis
    equally over a power-of-two number of ranks.
    """
    if backend not in {"CPU", "MPI", "NVGPU", "NVGPU_MPI", "AMDGPU"} or method not in {"SV", "DM"}:
        raise ValueError("unsupported NWQ-Sim backend/method")
    if backend in {"MPI", "NVGPU_MPI"}:
        if method != "SV":
            if backend == "MPI":
                raise ValueError("NWQ-Sim MPI supports SV only; its factory silently substitutes SV for DM")
            raise ValueError("NWQ-Sim NVGPU_MPI supports counts with SV only")
        if ranks & (ranks - 1):
            raise ValueError("NWQ-Sim MPI requires a power-of-two rank count")
    elif ranks != 1:
        raise ValueError("multiple cooperating ranks require MPI or NVGPU_MPI")


def _buffer_bytes(backend, method, ranks, width, observation):
    """Bytes of the resident state, work and sample arrays of known size per process, excluding SDK workspace.

    Returns (state bytes, readout bytes). The formulas follow the inspected
    NWQ-Sim constructor and sampler allocations listed in docs/nwqsim.md and
    ENGINEERING_CONSTANTS.md, "NWQ-Sim runner guards". A density
    matrix stores 4**q entries. The runner applies the same formulas again
    before allocating state.

    With ``dim`` stored entries (2**q for SV, 4**q for DM) the terms are
    as follows. Array names are those of the inspected NWQ-Sim sources.

    - CPU/SV ``24*dim + 8``: ``sv_real``, ``sv_imag`` and ``m_real``, three
      float64 arrays of ``dim`` entries, with one extra entry in ``m_real``.
    - CPU/DM ``16*dim + 8*(2**q + 1)``: the float64 density arrays ``dm_real``
      and ``dm_imag`` plus ``m_real`` with 2**q + 1 entries over the diagonal.
    - CPU readout: ``16`` bytes per marginal entry (the runner's compensated
      sum) for probabilities, otherwise ``8`` bytes per shot (the sampled
      outcomes, which the runner projects, sorts and counts in place). A
      trajectory holds one marginal's sums at a time, so it counts its
      largest marginal. Its saved states and marginals are written to files
      one point at a time, which the output limit covers.
      The marginal leaves the runner as a dense float64 side file of
      ``8 * 2**k`` bytes, which the output limit covers (``_result``).
    - MPI/SV ``32*dim // ranks`` per process: four local float64 arrays, and
      ``24*shots`` for three full-shot arrays (global and local outcomes and
      the random draws).
    - GPU SV/DM ``48*dim + 16``: two host and four device float64 arrays, two
      of them with one extra entry, and ``32*shots`` for four full-shot arrays
      (outcomes and random draws, on host and device).
    """
    shots = observation.shots
    dim = 1 << (width if method == "SV" else 2 * width)
    if backend == "CPU":
        state = 24 * dim + 8 if method == "SV" else 16 * dim + 8 * ((1 << width) + 1)
        if observation.kind == "trajectory":
            # The runner holds one marginal's compensated sums at a time.
            return state, max((16 << len(point.qubits) for point in observation.positions
                               if point.kind == "probabilities"), default=0)
        readout = 16 * (1 << len(observation.qubits)) if observation.kind == "probabilities" else 8 * shots
        return state, readout
    if backend == "MPI":
        return 32 * dim // ranks, 24 * shots
    if backend == "NVGPU_MPI":
        # Per rank: two pinned host and four symmetric device arrays each contain
        # dim/ranks doubles. The host and device each hold a draw and outcome per shot.
        return 48 * (dim // ranks), 32 * shots
    # Two pinned host arrays and four device arrays (two have one extra slot).
    return 48 * dim + 16, 32 * shots


def _output_bytes(observation, *, width, classical_width=0, measured=0):
    """Return a lower bound on the bytes of the runner's result file for one readout.

    Before it allocates the state, the runner refuses a result whose JSON
    header, side files and JSON values exceed ``max_output_bytes``
    (``nwqsim_runner.cpp``). The side files and values alone, at the
    runner's 36 bytes per value plus the width of its key, are known before
    any job is queued or launched. Counts have ``min(shots, 2**measured)``
    values for ``measured`` distinct measured qubits, keyed by
    ``classical_width`` bits. A Pauli readout has one value per label,
    keyed by ``width`` letters. A probability marginal on k qubits leaves a
    float64 side file of ``8 * 2**k`` bytes, and an amplitude readout or a
    trajectory point that saves its state a complex128 side file of at
    least ``16 * 2**width`` bytes. A trajectory adds these over its points.
    The header is not counted, so this is a necessary condition only.
    """
    def values(count, key_width):
        return count * (key_width + 36)

    kind = observation.kind
    if kind == "counts":
        return values(min(observation.shots, 1 << measured), classical_width)
    if kind == "pauli_expectation":
        return values(len(observation.labels), width)
    if kind == "probabilities":
        return 8 << len(observation.qubits)
    if kind == "amplitudes":
        return 16 << width
    return sum(values(len(point.labels), width) if point.kind == "pauli_expectation"
               else 8 << len(point.qubits) if point.kind == "probabilities" else 16 << width
               for point in observation.positions)


# The exact-probability roundoff constant NWQSIM_CPU_SV_ROUNDOFF_PER_OPERATION
# (_validation.py) was derived by reading these files at this revision: the
# binary64 value type (ValType = double, declared in both config.hpp and
# nwq_util.hpp), the fusion switch (ENABLE_FUSION in config.hpp), the U and CX
# gate records the circuit builds (circuit.hpp), the gate-matrix storage
# (private/sim_gate.hpp), the fusion pass, the U/CX gate matrices and the
# CPU/SV kernels. A runner is inside that derivation when its NWQ-Sim revision
# is or descends from the base, so it carries the base's CPU memory-counter and
# U-phase corrections, and when these files are byte-identical to the base. The
# second condition matters because a later upstream commit can change any of
# these premises while still descending, and the revision string alone would
# not show the user that change. build_runner decides both from the git
# checkout and compiles the outcome into the runner. Preparation reads it from
# --describe (_roundoff_exclusions).
_ROUNDOFF_BASE_REVISION = "efd02262ff9c5def4f2eac1df6416c1ee2023d5b"
_ROUNDOFF_SOURCES = (
    "include/config.hpp",
    "include/nwq_util.hpp",
    "include/circuit.hpp",
    "include/private/sim_gate.hpp",
    "include/circuit_pass/fusion.hpp",
    "include/private/gate_factory/sv_gate.hpp",
    "include/svsim/sv_cpu.hpp",
)


def _roundoff_exclusions(build):
    """Preparation-record exclusions for a runner's ``--describe`` output, from the rule above.

    ``roundoff_base_revision`` names the base when the runner's revision
    descends from it and is null otherwise. ``roundoff_sources_identical``
    says whether ``_ROUNDOFF_SOURCES`` match the base. A description without
    these fields, or checked against another base, is outside the derivation.
    """
    if build.get("roundoff_base_revision") != _ROUNDOFF_BASE_REVISION:
        return {"unchecked NWQ-Sim revision"}
    if build.get("roundoff_sources_identical") is not True:
        return {"changed NWQ-Sim roundoff sources"}
    return set()


def _describe(executable, backend, method):
    """Check the runner's ``--describe`` output against the configured target before use.

    The description must name the configured backend/method pair, its
    readouts, MPI support for the MPI route and enabled GPU error checking for
    GPU routes. Revision ``b35763d`` is rejected because its CPU constructors
    increment an uninitialized memory counter and its U factory can overflow
    the sum of finite phases (docs/nwqsim.md). Passing this check does not
    qualify another revision.
    """
    try:
        described = subprocess.run([executable, "--describe"], check=True, capture_output=True, text=True)
    except FileNotFoundError as error:
        raise FileNotFoundError("NWQ-Sim runner is missing; build it with python -m nwqlib.backends.nwqsim") from error
    build = json.loads(described.stdout)
    readouts = ["pauli" if kind == "pauli_expectation" else kind for kind in _target(backend, method).readouts]
    if build.get("format") != NWQSIM_FORMAT:
        raise ValueError(
            f"selected runner reports protocol format {build.get('format')!r}; NWQLib requires {NWQSIM_FORMAT!r}. "
            f"Rebuild it with python -m nwqlib.backends.nwqsim SOURCE OUTPUT --backend {backend} --method {method} "
            "(SOURCE: a clean NWQ-Sim source checkout; OUTPUT: a new executable path)"
        )
    if (build.get("backends") != [backend]
            or build.get("methods") != [method] or not isinstance(build.get("readouts"), list)
            or sorted(build["readouts"]) != sorted(readouts)
            or build.get("distributed") is not (backend in {"MPI", "NVGPU_MPI"})
            or (backend in {"NVGPU", "AMDGPU", "NVGPU_MPI"} and build.get("gpu_error_check") is not True)
            or (backend == "NVGPU_MPI" and build.get("cuda_mpi_source") != _CUDA_MPI_BASE_REVISION)):
        raise ValueError("selected runner does not describe the configured native target/readouts")
    if build.get("nwqsim_revision") == "b35763d846e6512ed817d3f88ac8ce79a7e82a7e":
        raise ValueError("NWQ-Sim revision b35763d has undefined behavior in CPU constructors and finite U phase overflow; use qualified corrected source")
    return build


def _phase_factor(phase):
    """Return the binary64 factor ``exp(i*phase)`` by which the runner multiplies its output.

    The request carries this represented factor, and its error bound
    (``_phase_envelope``) uses only the factor's own value, so it holds
    whatever libm rounded the cosine and sine.
    """
    return cmath.rect(1.0, phase)


def _phase_envelope(factor, width):
    """Return the ``(t, e)`` error bound of multiplying the output by the phase factor.

    It is ``(0.0, 0.0)`` when no factor is applied or the factor is exactly one.
    """
    from nwqlib._phase_product import phase_product_envelope
    if factor is None or factor == complex(1.0, 0.0):
        return (0.0, 0.0)
    return phase_product_envelope(factor, 1 << width)


@dataclass(frozen=True)
class _PreparedNWQSim:
    """One runner request. payload is the exact JSON the runner reads, and input_id ties its result to it."""

    circuit: object
    payload: bytes
    input_id: str
    metadata: dict


class NWQSimExecutionError(RuntimeError):
    """A final failure reported by the runner, carrying the evolution count it reported, if valid.

    The count is kept so that a failed attempt still records the evolutions it
    actually performed. An invalid count becomes None rather than a guess.
    """

    def __init__(self, message, *, native_simulations=None):
        super().__init__(message)
        self.native_simulations = native_simulations if type(native_simulations) is int and native_simulations >= 0 else None


class NWQSimBackend(Record):
    """NWQ-Sim simulator run locally in a process that outlives Python, with statevector or density-matrix simulation.

    Build it with keyword arguments and pass it as `backend=` to
    [`prepare`][nwqlib.scientist.prepare], for example
    `NWQSimBackend(executable=..., spool=..., max_input_bytes=..., max_output_bytes=..., max_buffer_bytes=...)`.
    `executable`, `spool` and the three byte limits are required. The executable
    is a runner built for one backend and method pair with
    `python -m nwqlib.backends.nwqsim` (see the [NWQ-Sim guide](../nwqsim.md)).
    Construction launches and inspects nothing.

    Preparation translates each circuit to Qiskit's U and CX gates.

    The runner keeps running after the Python process exits, so the computer
    that runs it must stay on until the job finishes. The guide records the
    NWQ-Sim revision that NWQLib was tested against and the byte formulas
    behind `max_buffer_bytes`.

    `optimization_level`. A level other than 0 adds the [roundoff
    exclusion](../glossary.md#roundoff-exclusion) `"optimization_level"`,
    a label for a condition that the roundoff derivation of exact readouts
    does not cover, to the [preparation
    record](../glossary.md#preparation-record) that NWQLib saves for each
    prepared circuit. Exact readouts are computed without shot sampling,
    subject to numerical rounding.

    At such a level,
    [`PreparedArtifact.state_error()`][nwqlib.execution.PreparedArtifact.state_error]
    gives no [state budget](../glossary.md#state-budget), the
    first-order bound on the 2-norm distance, up to a global phase, of the
    simulated state from the exact state. The operation count describes the
    compiled circuit.

    The probability window is the roundoff window of exact execution. For
    circuits that the roundoff derivation covers, it is a first-order bound
    on how far binary64 roundoff can move the total probability from one. At
    a level other than 0 it remains a readout-check convention for that
    execution.

    At levels 2 and 3:

    - An exact readout or trajectory is rejected when transpilation relabels
      wires by removing permutations, because the runner reads the output in
      logical wire order.
    - A measured circuit can still supply computational-basis probabilities
      when transpilation reports no layout.

    Amplitude readouts require level 0 or 1, or a circuit without
    measurements, because removing terminal diagonal gates can change
    relative phases.

    Attributes:
        kind: Fixed `"nwqsim"`, the backend type.
        backend: Default `"CPU"`. Choose `"CPU"`, `"MPI"`, `"NVGPU"`,
            `"NVGPU_MPI"` or `"AMDGPU"`. Distributed NVIDIA execution needs
            the corrected CUDA/MPI statevector runner and one visible GPU per rank.
        method: Default `"SV"`. `"SV"` (statevector) or `"DM"` (density matrix).
            Both distributed backends require `"SV"`.
        ranks: Default `1`. Positive number of cooperating MPI processes. Only
            `"MPI"` and `"NVGPU_MPI"` accept more than one, and require a power of two.
        mpi_launcher: Default `"mpirun"`. Installed launcher for local MPI runs.
        executable: Required. Absolute path of the built runner.
        spool: Required. Absolute path of the directory for request and result
            files. It identifies the job after Python exits, so it cannot be
            relative.
        max_input_bytes: Required. Positive limit in bytes on each request file.
        max_output_bytes: Required. Positive limit in bytes on each result file
            that NWQLib reads.
        max_buffer_bytes: Required. Positive limit in bytes on the state, work
            and sample arrays of known size in each process, including host and device
            storage on a GPU. It excludes fused gates, SDK workspace and
            whole-process memory.
        optimization_level: Default `0`. Qiskit transpiler level, 0 to 3, of the
            translation to U and CX gates. Levels 2 and 3 resynthesize
            two-qubit blocks with Qiskit's own synthesis. See
            `optimization_level` above.

    Raises:
        ValueError: If the backend, method and rank combination is not supported,
            or if `executable` or `spool` is not an absolute path.
    """

    kind: Literal["nwqsim"] = "nwqsim"
    supports_synchronous: ClassVar[bool] = False
    backend: Literal["CPU", "MPI", "NVGPU", "AMDGPU", "NVGPU_MPI"] = "CPU"
    method: Literal["SV", "DM"] = "SV"
    ranks: PositiveInt = 1
    mpi_launcher: Text = "mpirun"
    executable: Text
    spool: Text
    max_input_bytes: PositiveInt
    max_output_bytes: PositiveInt
    max_buffer_bytes: PositiveInt
    optimization_level: Annotated[Count, Field(le=3)] = 0

    @model_validator(mode="after")
    def _paths(self):
        """Reject an unsupported backend/method pair, and relative runner or spool paths.

        The spool path identifies the job after the Python process
        exits, so it must not depend on the working directory.
        """
        _route(self.backend, self.method, self.ranks)
        if not Path(self.executable).is_absolute() or not Path(self.spool).is_absolute():
            raise ValueError("NWQ-Sim runner and spool require explicit absolute paths")
        return self

    def target_for(self, observation):
        """The declared target of the configured backend/method pair.

        A trajectory whose points this backend/method pair cannot serve is
        refused here, before the preparation is counted against the run's
        limits. Such points are an amplitude point at any boundary, and a
        reduction declared at an explicit position before the last point's
        explicit position whose reducer is not registered phase invariant. Both
        follow from Qiskit reporting no phase per segment, except that an
        amplitude point at the last boundary, which has its phase factor, is
        refused only because this adapter does not serve it.
        ``_trajectory_request`` repeats the reduction check on the resolved
        boundaries, which also covers the end shorthand.
        """
        target = _target(self.backend, self.method)
        if observation is not None and observation.kind == "trajectory" and "trajectory" in target.readouts:
            name = f"NWQ-Sim {self.backend}/{self.method}"
            last = observation.positions[-1].position
            for point in observation.positions:
                if point.kind == "amplitudes":
                    raise ValueError(f"{name} does not publish the amplitude point {point.id!r} of a detached "
                                     "trajectory; use AerBackend, or observe the state in a separate single-endpoint "
                                     "amplitudes experiment")
                if (point.kind == "reduction" and point.position is not None and last is not None
                        and point.position < last):
                    _refuse_phase_variant_reduction(name, point)
        return target

    @property
    def qualification_notice(self):
        """The once-per-Run warning that names the execution host and spool."""
        return (f"NWQ-Sim {self.backend}/{self.method} runs on execution host {platform.node()}; "
                f"that host or VM must remain running until completion. Results are stored under {self.spool}. "
                "An available native target does not establish GPU, MPI or site qualification.")

    def native_job_id_length(self):
        """The local job identifier is the canonical 36-character submission UUID."""
        return 36

    def _lower(self, logical, *, run, seed, exact, amplitudes=False):
        """Translate one logical circuit to U and CX at the configured optimization level.

        Levels 0 and 1 receive the exact synthesis of each dense unitary
        (``Run._exact_dense_unitaries``). Levels 2 and 3 resynthesize two-qubit
        blocks with Qiskit's own synthesis, so they keep the logical circuit
        as given (docs/dependency_issues.md). Without a coupling map, levels 2
        and 3 may elide SWAP and permutation gates and relabel the wires that
        follow them, which Qiskit reports as a layout. Measurements follow the
        relabeling, so counts stay correct and their preparation record keeps the final
        layout, but an exact readout (``exact``) reads the state in logical wire
        order and is refused.

        Levels 2 and 3 can remove diagonal gates immediately before terminal
        measurements. This preserves computational-basis probabilities and their
        marginals but can change the pre-measurement amplitudes. Amplitude readouts
        of measured circuits therefore require level 0 or 1, or a circuit without
        measurements. Exact probability readouts remain subject to the separate
        refusal whenever translation reports a layout.

        For a computational-basis diagonal unitary D=diag(d_x) with |d_x|=1,
        |(D psi)_x|^2 = |psi_x|^2 for every x. Summing over unobserved
        coordinates gives the same equality for every computational-basis
        marginal, including a proper-prefix marginal and an arbitrary ordered
        subset. For a mixed state the diagonal of D rho D^dagger is also
        unchanged. This requires the removed gates to be terminal relative to
        the affected measured wires, with no later operation that can turn
        their phases into the requested probabilities. NWQ-Sim's accepted
        single-endpoint circuits have terminal measurements only and reject
        reset and dynamic control. Qiskit's RemoveDiagonalGatesBeforeMeasure
        pass removes diagonal one- and two-qubit gates (checked with Qiskit
        2.6.0). Counts use the measurement map after translation, and Pauli
        readouts refuse a measured circuit at every level.
        """
        from qiskit import transpile
        from qiskit.circuit import Measure
        if (amplitudes and self.optimization_level >= 2
                and any(isinstance(item.operation, Measure) for item in logical.data)):
            raise ValueError(
                f"NWQ-Sim optimization_level={self.optimization_level} removes diagonal gates before "
                "measurements. Amplitude readouts at levels 2 and 3 need a circuit without measurements, "
                "or use optimization_level 0 or 1"
            )
        native = transpile(run._exact_dense_unitaries(logical) if self.optimization_level <= 1 else logical,
                           basis_gates=["u", "cx"], optimization_level=self.optimization_level, seed_transpiler=seed)
        if exact and native.layout is not None:
            raise ValueError(f"NWQ-Sim optimization_level={self.optimization_level} relabeled wires by eliding "
                             "permutations; exact readouts need optimization_level 0 or 1")
        return native

    def _exclusions(self, exclusions):
        """Add the marker of a non-default optimization level to a preparation record's exclusions."""
        return exclusions | ({"optimization_level"} if self.optimization_level != 0 else set())

    def _check_output(self, needed):
        """Refuse a readout whose result file needs more than ``max_output_bytes`` (``_output_bytes``), before any job."""
        if needed > self.max_output_bytes:
            raise ValueError(f"NWQ-Sim result needs more than {needed} bytes for its values and side files, "
                             f"over max_output_bytes={self.max_output_bytes}. Use a connection with a larger "
                             "max_output_bytes.")

    def _build(self, context):
        """The runner's checked ``--describe`` output, run once per Run and kept in the backend context."""
        if "build" not in context:
            context["build"] = _describe(self.executable, self.backend, self.method)
        return context["build"]

    def prepare(self, circuit, *, observation, runtime, position, source_definitions, run, snapshot, views=None):
        """Check one observation, translate it to U and CX and encode the runner request.

        The readout, width, classical-bit, MPI rank and shot, and state-buffer
        checks run before the runner is described or the circuit is
        translated. The MPI global-gate transfer check runs during translation,
        and the input-byte limit applies while the request is encoded
        (``_stream_request``). An amplitude readout at the end of the circuit,
        or a trajectory with a reduction at its last boundary, forms the output
        phase factor ``exp(i*global_phase)`` after translation (``_phase_factor``)
        and records the error bound of that factor in ``statevector_roundoff``. A Pauli readout keeps only the
        instruction prefix before its original position. Measurements must be
        terminal, and their clbit-to-qubit map travels with the request so the
        runner builds count keys in NWQLib order. The runtime seed selects
        both the transpiler seed and NWQ-Sim's sampler seed. A trajectory
        (CPU/SV) is translated once and executed as one evolution
        (``_trajectory_request``). ``views`` maps each view's tail and inverse
        definition to its logical circuit on the body's registers.
        """
        context = run._state["backend_context"]
        from qiskit.circuit import Barrier, ControlFlowOp, Measure, Reset
        from qiskit.circuit.library import CXGate, UGate
        from nwqlib.backends.connection import NativePreparation, circuit_layout, environment
        from nwqlib.backends.capabilities import unsupported_readout
        target = self.target_for(observation)
        if observation.kind == "trajectory":
            if "trajectory" not in target.readouts:
                observation.reject_unsupported_schedule(f"NWQ-Sim {self.backend}/{self.method}")
            unsupported = unsupported_readout(target, observation)
            if unsupported is not None:
                raise ValueError(f"NWQ-Sim {self.backend}/{self.method} does not execute {unsupported}")
        if observation.kind not in target.readouts:
            raise ValueError(f"NWQ-Sim {self.backend}/{self.method} does not support {observation.kind}; only CPU/SV has exact readouts")
        # Representability guards for signed 64-bit state indices, the 64-bit
        # count key and MPI's int count (ENGINEERING_CONSTANTS.md, "NWQ-Sim
        # runner guards"). They do not promise an allocatable state.
        # SV at 58 qubits and DM at 29 qubits both store 2**58 entries, so one
        # entry-count limit serves both methods. The runner applies the same
        # width guard.
        if circuit.num_qubits < 1 or circuit.num_qubits > (58 if self.method == "SV" else 29):
            raise ValueError("NWQ-Sim state index/byte products exceed their representable width")
        if circuit.num_clbits > 63:
            raise ValueError("NWQ-Sim native counts support at most 63 classical bits")
        if self.backend == "MPI" and (circuit.num_qubits < self.ranks.bit_length() + 1 or observation.shots > 2**31 - 1):
            raise ValueError("NWQ-Sim MPI requires at least two local qubits and an MPI int-sized shot count")
        if self.backend == "NVGPU_MPI":
            if circuit.num_qubits < self.ranks.bit_length() + 4:
                raise ValueError("NWQ-Sim NVGPU_MPI requires at least five local qubits")
            if observation.shots >= 2**63 or ((self.ranks - 1) << circuit.num_qubits) >= 2**63:
                raise ValueError("NVGPU_MPI shot count and rank times state dimension must fit signed 64-bit indices")
        state_bytes, readout_bytes = _buffer_bytes(self.backend, self.method, self.ranks, circuit.num_qubits, observation)
        if state_bytes + readout_bytes > self.max_buffer_bytes:
            raise ValueError("native state/readout arrays exceed the selected byte limit")
        build = self._build(context)
        if observation.kind == "trajectory":
            return self._trajectory_request(circuit, observation, runtime, position, views, run, snapshot, build, target)
        # A Pauli readout names an original logical instruction boundary. Only
        # its prefix determines the requested expectation, and only that prefix
        # is translated (connection.executed_stop, which the Run's check of
        # direct preparation trees also counts).
        from nwqlib.backends.connection import executed_stop
        selected = circuit
        stop = executed_stop(len(circuit.data), position=position if observation.kind == "pauli_expectation" else None)
        if stop != len(circuit.data):
            selected = circuit.copy_empty_like()
            selected.data = circuit.data[:stop]
        if any(isinstance(item.operation, (ControlFlowOp, Reset)) for item in selected.data):
            raise ValueError("NWQ-Sim does not support dynamic control or reset in the selected observation prefix")
        # Qiskit would lower a dense UnitaryGate with its inexact synthesis.
        # The Run makes the exact synthesis of each distinct matrix once per Run
        # object and records the work of each new one first.
        native = self._lower(
            selected, run=run, seed=runtime.seed,
            exact=observation.kind != "counts",
            amplitudes=observation.kind == "amplitudes",
        )
        # The measurement map is part of the request's fixed fields, which are
        # admitted before any gate is written, so it is read first.
        measurements = {native.find_bit(item.clbits[0]).index: native.find_bit(item.qubits[0]).index
                        for item in native.data if isinstance(item.operation, Measure)}
        local_dim = (1 << native.num_qubits) // self.ranks

        def gates():
            """Yield each U/CX gate of the translated circuit as its request object, one at a time, in circuit order."""
            measured = False
            for item in native.data:
                operation = item.operation
                if isinstance(operation, Barrier):
                    continue
                if isinstance(operation, Measure):
                    measured = True
                    continue
                if measured or not isinstance(operation, (UGate, CXGate)):
                    raise ValueError("NWQ-Sim requires typed U/CX gates and terminal measurements only")
                params = [float(value) for value in operation.params]
                if any(not isfinite(value) for value in params):
                    raise ValueError("NWQ-Sim gate arguments must be finite")
                wires = [native.find_bit(bit).index for bit in item.qubits]
                if (self.backend == "MPI" and local_dim > 2**31 - 1
                        and any(1 << wire >= local_dim for wire in wires)):
                    raise ValueError("NWQ-Sim MPI global gates require an int-sized local state transfer count")
                yield dict(name=operation.name, qubits=wires, params=params)
        if observation.kind == "counts" and not measurements:
            raise ValueError("NWQ-Sim counts require actual terminal measurements")
        if observation.kind == "pauli_expectation" and measurements:
            raise ValueError("NWQ-Sim exact Pauli readout cannot follow a measurement")
        self._check_output(_output_bytes(observation, width=native.num_qubits, classical_width=native.num_clbits,
                                         measured=len(set(measurements.values()))))
        phase = float(native.global_phase)
        if not isfinite(phase):
            raise ValueError("NWQ-Sim global phase must be finite")
        input_id = snapshot
        kind = "pauli" if observation.kind == "pauli_expectation" else observation.kind
        readout = dict(kind=kind, labels=list(observation.labels),
            qubits=list(measurements.values()) if kind == "counts" else list(observation.qubits),
            clbits=list(measurements) if kind == "counts" else [])
        head = dict(format=NWQSIM_FORMAT, input_id=input_id, backend=self.backend, method=self.method, ranks=self.ranks,
            num_qubits=native.num_qubits, num_clbits=native.num_clbits)
        factor = _phase_factor(phase) if kind == "amplitudes" else None
        tail = dict(phase_factor=None if factor is None else [factor.real, factor.imag],
            observation=readout, shots=observation.shots, seed=runtime.seed,
            max_buffer_bytes=self.max_buffer_bytes, max_output_bytes=self.max_output_bytes)
        payload, operations = _stream_request(head, gates(), tail, least(self.max_input_bytes, run.limits.max_data_bytes))
        metadata = dict(readout_population="unconditional", statevector_semantics="pre_final_measurement" if self.method == "SV" else None,
                        nwqsim_revision=build["nwqsim_revision"], native_simulations=None,
                        native_readout=kind, requested_shots=observation.shots, num_qubits=native.num_qubits,
                        marginal_width=len(observation.qubits) if kind == "probabilities" else None)
        prepared = _PreparedNWQSim(native, payload, input_id, metadata)
        return NativePreparation(native=prepared,
            target=Source(name=target.name, version=build["nwqsim_revision"],
                          domain=target.description, reference=self.executable),
            compiler=Source(name="Qiskit U/CX lowering", version=version("qiskit"),
                domain=f"optimization_level={self.optimization_level}; runtime seed selects compilation and sampling; native C++ {build['compiler']}; executable architecture {build.get('architecture', 'unknown')}",
                reference="qiskit.transpile and NWQLib native runner"),
            native_basis=("u", "cx"), environment=environment(("nwqlib", "numpy", "qiskit")),
            quantum_layout=circuit_layout(native, native.qregs), classical_layout=circuit_layout(native, native.cregs),
            logical_to_native=(tuple(range(circuit.num_qubits)) if native.layout is None
                              else tuple(native.layout.final_index_layout())), operations=operations, population="unconditional",
            transformation=("exact dense-unitary synthesis and " if self.optimization_level <= 1 else "")
                + f"Qiskit U/CX lowering; original observation boundary and logical bit order; {self.backend}/{self.method} native kernels",
            payload=payload, payload_format=NWQSIM_FORMAT,
            statevector_roundoff=_phase_envelope(factor, native.num_qubits),
            counts_sampling=CountsSampling(kind="fixed_seed", seed=runtime.seed) if kind == "counts" else None,
            probability_window_exclusions=None if kind == "counts" and self.optimization_level == 0 else tuple(sorted(
                self._exclusions(({"amplitude-derived masses"} if kind == "amplitudes" else set())
                                 | _roundoff_exclusions(build)))))

    def _trajectory_request(self, circuit, observation, runtime, boundaries, views, run, snapshot, build, target):
        """Translate a trajectory once and encode it as one runner evolution read at every point.

        Evaluate all point readouts while advancing one coherent simulator
        state. A point's boundary precedes its reversible readout view. Saving a
        Pauli expectation leaves the state unchanged. A probability view applies
        its tail, saves the marginal, and applies the exact inverse before
        continuation. Count the U/CX gates executed through the final point,
        including all executed view operations, and check the summed point
        outputs against the limits before execution.

        Trajectory readout evaluates the declared points of one deterministic,
        noiseless coherent evolution. The body and every view must pass
        ``connection.coherent_body_issue`` (no measurement, reset, control flow
        or opaque instruction, also inside composite definitions). The CPU/SV
        runner has no noise and evolves a pure state. The body is cut after the
        last point, since nothing after the last observation is executed, and a
        full-width barrier labeled ``nwqlib_boundary_<b>`` marks each distinct
        boundary b of the bound body before Qiskit translates it to U/CX once,
        at the adapter's optimization level. Saves are thus placed at the
        original boundaries of the bound circuit before translation can move
        independent gates across them, and each boundary's position in the U/CX
        sequence is read from its barrier, without constructing any prefix
        again. Each view's tail is translated once, and its inverse is the
        reversed, adjointed tail of that same translated sequence (U(t, p, l)
        becomes U(-t, -l, -p), and CX is its own inverse), so the declared
        inverse definition is not translated separately. The runner
        applies an inverse only when a later point follows.

        The CPU/SV roundoff model counts the U/CX gates executed through each
        point, including earlier reversible readout tails and their inverses.
        Fusion within a segment uses no more than the counted fold and
        application operations. The model remains first order and subject to
        the preparation record's exclusions. The record's G is therefore the
        body's U/CX gates through the last point plus every forward tail and
        every inverse that runs, and the runner reports the same count back.
        Save instructions add readout work but no coherent gates. G is counted
        after the body is translated with a marker at every requested boundary,
        and every readout tail and inverse that executes is added to it. Adding
        a point can therefore change the translated body, for example by
        extending it or by preventing gate cancellations across the new
        marker, and it can require additional view operations, including the
        inverse of a formerly final view's tail. The number of simulations
        stays one, whatever the number of points.

        An intermediate output that depends on the global phase needs the phase
        accumulated through its boundary in the translated circuit. Scalar
        reducers declared invariant under one common input phase can use raw
        saved amplitudes. Relative branch phases remain part of the coherent
        preparation. Qiskit's translation reports one global phase for the whole
        translated prefix and no phase per segment, so a reduction point before
        the last boundary is served only for a reducer registered
        ``phase_invariant`` and reads the raw saved amplitudes. A saved state at
        the last boundary is multiplied, as an output copy, by the phase of the
        translated prefix through that boundary, which includes the logical
        circuit's own top-level phase. Amplitude points are refused at every
        boundary. Before the last boundary their values would need the missing
        per-segment phase, and the last boundary, which has its phase factor, is
        refused only because this adapter does not serve it.
        """
        from qiskit.circuit import Barrier
        from qiskit.circuit.library import CXGate, UGate
        from nwqlib.backends.connection import (NativePreparation, circuit_layout, coherent_body_issue, environment,
                                                executed_stop)
        name = f"NWQ-Sim {self.backend}/{self.method}"
        last = executed_stop(len(circuit.data), last=boundaries[-1])
        issue = coherent_body_issue(circuit, last)
        if issue is None:
            issue = next((f"view {key!r}: {found}" for key, tail in (views or {}).items()
                          if (found := coherent_body_issue(tail)) is not None), None)
        if issue is not None:
            raise ValueError(f"{name} trajectory requires a coherent body; {issue}")
        for point, boundary in zip(observation.positions, boundaries, strict=True):
            if point.kind == "reduction" and boundary != last:
                _refuse_phase_variant_reduction(name, point)
        marks = set(boundaries)
        marked = circuit.copy_empty_like()
        for index, item in enumerate(circuit.data[:last]):
            if index in marks:
                marked.append(Barrier(circuit.num_qubits, label=f"nwqlib_boundary_{index}"), marked.qubits)
            marked.append(item)
        if last in marks:
            marked.append(Barrier(circuit.num_qubits, label=f"nwqlib_boundary_{last}"), marked.qubits)

        def lowered(logical):
            """Translate one logical circuit to U/CX at the configured level (``_lower``)."""
            return self._lower(logical, run=run, seed=runtime.seed, exact=True)

        native = lowered(marked)
        # Native gate position of each boundary, read from its barrier.
        position, native_boundaries = 0, {}
        for item in native.data:
            operation = item.operation
            if isinstance(operation, Barrier):
                label = operation.label or ""
                if label.startswith("nwqlib_boundary_"):
                    native_boundaries[int(label.removeprefix("nwqlib_boundary_"))] = position
                continue
            if not isinstance(operation, (UGate, CXGate)):
                raise ValueError(f"{name} requires typed U/CX gates in a trajectory body")
            position += 1
        if set(native_boundaries) != marks:
            raise ValueError("Qiskit lowering changed the trajectory's boundary markers")

        def gate_list(logical):
            """U/CX request gates of one translated view tail."""
            tail = lowered(logical)
            gates = []
            for item in tail.data:
                operation = item.operation
                if isinstance(operation, Barrier):
                    continue
                if not isinstance(operation, (UGate, CXGate)):
                    raise ValueError(f"{name} requires typed U/CX gates in a readout view")
                params = [float(value) for value in operation.params]
                if any(not isfinite(value) for value in params):
                    raise ValueError("NWQ-Sim gate arguments must be finite")
                gates.append(dict(name=operation.name, qubits=[tail.find_bit(bit).index for bit in item.qubits],
                                  params=params))
            return gates

        def inverse(gates):
            """The reversed, adjointed sequence: U(t, p, l) -> U(-t, -l, -p), CX -> CX."""
            return [dict(name=gate["name"], qubits=gate["qubits"],
                         params=[] if gate["name"] == "cx" else [-gate["params"][0], -gate["params"][2], -gate["params"][1]])
                    for gate in reversed(gates)]

        phase = float(native.global_phase)
        if not isfinite(phase):
            raise ValueError("NWQ-Sim global phase must be finite")
        corrected = any(point.kind == "reduction" and boundary == last
                        for point, boundary in zip(observation.positions, boundaries, strict=True))
        factor = _phase_factor(phase) if corrected else None
        factor_pair = None if factor is None else [factor.real, factor.imag]
        self._check_output(_output_bytes(observation, width=native.num_qubits))
        tails, points, executed = {}, [], position
        kinds = {"pauli_expectation": "pauli", "probabilities": "probabilities", "reduction": "state"}
        for index, (point, boundary) in enumerate(zip(observation.positions, boundaries, strict=True)):
            view = None
            if point.view is not None:
                if point.view.tail not in tails:
                    tails[point.view.tail] = gate_list(views[point.view.tail])
                forward = tails[point.view.tail]
                view = dict(tail=forward, inverse=inverse(forward))
                executed += len(forward) * (2 if index + 1 < len(boundaries) else 1)
            points.append(dict(id=point.id, kind=kinds[point.kind], boundary=native_boundaries[boundary],
                labels=list(point.labels), qubits=list(point.qubits) if point.kind == "probabilities" else [],
                phase_factor=factor_pair if point.kind == "reduction" and boundary == last else None, view=view))

        def gates():
            """Yield each body U/CX gate through the last point as its request object."""
            for item in native.data:
                operation = item.operation
                if isinstance(operation, Barrier):
                    continue
                params = [float(value) for value in operation.params]
                if any(not isfinite(value) for value in params):
                    raise ValueError("NWQ-Sim gate arguments must be finite")
                yield dict(name=operation.name, qubits=[native.find_bit(bit).index for bit in item.qubits], params=params)

        head = dict(format=NWQSIM_FORMAT, input_id=snapshot, backend=self.backend, method=self.method, ranks=self.ranks,
            num_qubits=native.num_qubits, num_clbits=native.num_clbits)
        tail = dict(observation=dict(kind="trajectory", points=points), shots=0, seed=runtime.seed,
            max_buffer_bytes=self.max_buffer_bytes, max_output_bytes=self.max_output_bytes)
        payload, _ = _stream_request(head, gates(), tail, least(self.max_input_bytes, run.limits.max_data_bytes))
        metadata = dict(readout_population="unconditional", statevector_semantics="pre_final_measurement",
                        nwqsim_revision=build["nwqsim_revision"], native_simulations=None, native_readout="trajectory",
                        requested_shots=0, num_qubits=native.num_qubits, marginal_width=None,
                        operations=executed, points=_trajectory_points(observation))
        segments = len(marks)
        return NativePreparation(native=_PreparedNWQSim(native, payload, snapshot, metadata),
            target=Source(name=target.name, version=build["nwqsim_revision"],
                          domain=target.description, reference=self.executable),
            compiler=Source(name="Qiskit U/CX lowering", version=version("qiskit"),
                domain=f"optimization_level={self.optimization_level}; runtime seed selects compilation; native C++ {build['compiler']}; executable architecture {build.get('architecture', 'unknown')}",
                reference="qiskit.transpile and NWQLib native runner"),
            native_basis=("u", "cx"), environment=environment(("nwqlib", "numpy", "qiskit")),
            quantum_layout=circuit_layout(native, native.qregs), classical_layout=circuit_layout(native, native.cregs),
            logical_to_native=tuple(range(circuit.num_qubits)), operations=executed, population="unconditional",
            transformation=(("exact dense-unitary synthesis and " if self.optimization_level <= 1 else "")
                            + f"one Qiskit U/CX lowering of the body through its last "
                            f"point with {segments} boundary marker(s); one {self.backend}/{self.method} evolution of "
                            f"{position} body gates in {segments} segment(s); view tails lowered once with "
                            f"reversed adjoint inverses; G={executed} counts every executed forward tail and inverse; "
                            "no phase ledger: reductions before the last boundary read raw saved amplitudes of "
                            "phase-invariant reducers, and a saved state at the last boundary carries the lowered "
                            "prefix phase"),
            payload=payload, payload_format=NWQSIM_FORMAT,
            statevector_roundoff=_phase_envelope(factor, native.num_qubits),
            # A reduction save hands the saved amplitudes to a host reducer,
            # whose masses the native readout derivation does not cover. A
            # reducer whose own arithmetic bounds them resolves this label
            # (Reducer.state_error_resolutions). A trajectory of only
            # probability and Pauli points carries no such label.
            probability_window_exclusions=tuple(sorted(self._exclusions(
                _roundoff_exclusions(build)
                | ({"amplitude-derived masses"}
                   if any(point.kind == "reduction"
                          for point in observation.positions) else set())
            ))))

    def admit_batch(self, natives):
        """Accept exactly one prepared circuit, since one runner request evolves one circuit."""
        if len(natives) != 1:
            raise ValueError("one NWQ-Sim runner request executes exactly one prepared circuit")

    def admit_submission(self, natives, *, run):
        """Check the bytes of one runner request against the Run's data limit, before its submission is saved.

        The input is written once and read by every cooperating rank. Rank zero
        writes the combined JSON and artifact output once, and refresh checks
        its read again.
        """
        native, = natives
        run.check_data((1 + self.ranks) * len(native.payload) + self.max_output_bytes)

    def launch(self, natives, *, submission_id, run):
        """Create the spool directory once, write the request and start the runner in its own session.

        ``mkdir(exist_ok=False)`` makes a repeated launch for the same UUID
        fail before a second process starts. The process runs in its own
        session, so it outlives the Python process, and the job locator records
        its PID and host, so that later checks can tell whether it still runs.
        """
        from nwqlib.execution import JobLocator
        self.admit_batch(natives)
        native, = natives
        if str(UUID(submission_id)) != submission_id:
            raise ValueError("local native submission requires its canonical UUID")
        directory = Path(self.spool) / submission_id
        directory.mkdir(parents=True, exist_ok=False)
        source, output = directory / "input.json", directory / "result.json"
        with source.open("xb") as stream:
            stream.write(native.payload)
        command = [self.executable, str(source), str(output), str(self.max_input_bytes)]
        if self.backend in {"MPI", "NVGPU_MPI"}:
            command = [self.mpi_launcher, "-n", str(self.ranks), *command]
        process = subprocess.Popen(command,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        run._state["backend_context"].setdefault("processes", {})[submission_id] = process
        return JobLocator(provider=self.kind, job_id=submission_id, process_id=process.pid, host=platform.node())

    def restore_native(self, record, payload=None, *, run):
        """Restore the result association from a preparation record and its saved request bytes, if any."""
        if record.payload.format != NWQSIM_FORMAT:
            raise ValueError("prepared NWQ-Sim payload has an unsupported format")
        kind = "pauli" if record.observation.kind == "pauli_expectation" else record.observation.kind
        width = sum(len(register.bits) for register in record.native_quantum_layout)
        # Fetch needs only the saved association, never circuit deserialization.
        trajectory = kind == "trajectory"
        return _PreparedNWQSim(None, payload, record.snapshot,
            dict(readout_population=record.population, statevector_semantics="pre_final_measurement" if self.method == "SV" else None,
                 nwqsim_revision=record.target.version, native_simulations=None, native_readout=kind,
                 requested_shots=record.observation.shots, num_qubits=width,
                 marginal_width=len(record.observation.qubits) if kind == "probabilities" else None,
                 **(dict(operations=record.native_operations, points=_trajectory_points(record.observation))
                    if trajectory else {})))

    def refresh(self, locator, natives, *, run):
        """Read the original spool once and report pending, completed, failed or uncertain.

        Without a result file, a process known to have exited, or a PID absent
        on the same host, makes the outcome uncertain and terminal without a
        result, so ``Run.wait`` stops instead of polling. A process on another
        host cannot be checked and stays pending. The run is never relaunched.
        A result file is decoded against the original request.
        """
        from nwqlib.backends.connection import BackendRefresh
        self.admit_batch(natives)
        native, = natives
        if locator.provider != self.kind or str(UUID(locator.job_id)) != locator.job_id:
            raise ValueError("native locator does not identify this backend's request")
        output = Path(self.spool) / locator.job_id / "result.json"
        process = run._state["backend_context"].get("processes", {}).get(locator.job_id)
        code = None if process is None else process.poll()
        if not output.is_file():
            if code is not None:
                return BackendRefresh("uncertain", failure="native process exited without a terminal result",
                                      terminal_without_result=True)
            if locator.process_id is not None and locator.host == platform.node():
                try:
                    os.kill(locator.process_id, 0)
                except ProcessLookupError:
                    return BackendRefresh("uncertain", failure="native process is absent and no terminal result is available",
                                          terminal_without_result=True)
            return BackendRefresh("acknowledged", provider_status="terminal result unavailable")
        # Every actual result read has its own finite allowance. Status-only
        # checks do not reserve a nonexistent output transfer.
        run.check_data(self.max_output_bytes)
        try:
            result = self._result(output, native=native, job_id=locator.job_id, returncode=code or 0)
        except NWQSimExecutionError as error:
            return BackendRefresh("failed", provider_status="failed", failure=str(error),
                                  native_simulations=error.native_simulations)
        return BackendRefresh("completed", results=(("0", result),), provider_status="completed", native_simulations=1)

    def can_reconcile(self, submission, *, run):
        """Whether automatic waiting has an original process or terminal output.

        A directory alone does not establish that Popen ran. Without a process
        or result that NWQLib can check, report the uncertain outcome instead of
        polling forever. A later explicit resume can still collect output that
        arrives at the original path, without replacing the job or returning
        its counted work. This checks file metadata and an existing child
        process object only.
        """
        output = Path(self.spool)/submission.submission_id/"result.json"
        process = run._state["backend_context"].get("processes", {}).get(submission.submission_id)
        return output.is_file() or (process is not None and process.poll() is None)

    def reconcile(self, submission, natives, *, run):
        """Match a lost launch acknowledgement with the result file at the original spool path, if any.

        The deterministic spool location of the submission UUID ties the
        final result to the saved intent, and no replacement process is
        launched. The result is not read here: ``refresh`` parses it once and
        checks its ``input_id`` against the original request before any value
        is used, and a mismatch fails there.
        """
        from nwqlib.execution import JobLocator
        self.admit_batch(natives)
        if str(UUID(submission.submission_id)) != submission.submission_id:
            raise ValueError("native reconciliation requires its original UUID")
        output = Path(self.spool) / submission.submission_id / "result.json"
        if not output.is_file():
            return None
        return JobLocator(provider=self.kind, job_id=submission.submission_id, host=platform.node())

    def _packet(self, output, native):
        """Check and parse a result file that names this request and, when completed, this build.

        A completed packet must report exactly one evolution, since the
        runner evolves the circuit once regardless of shots or ranks.
        """
        if output.stat().st_size > self.max_output_bytes:
            raise ValueError("native result exceeds its byte limit")
        data = json.loads(output.read_bytes())
        if (data.get("format") != NWQSIM_FORMAT or data.get("input_id") != native.input_id
                or data.get("status") not in {"completed", "failed"}):
            raise ValueError("NWQ-Sim result differs from its actual prepared input")
        if data["status"] == "completed" and (
                data.get("backend") != self.backend or data.get("method") != self.method
                or type(data.get("ranks")) is not int or data["ranks"] != self.ranks
                or data.get("nwqsim_revision") != native.metadata["nwqsim_revision"]
                or type(data.get("native_simulations")) is not int or data["native_simulations"] != 1):
            raise ValueError("NWQ-Sim completed result has an unexpected native target/ranks/build or evolution population")
        return data

    def _result(self, output, *, native, job_id, returncode=0):
        """Decode a completed packet, or raise NWQSimExecutionError for a failed or mismatched one.

        A nonzero process or scheduler exit blocks success even when a
        completed packet exists. Amplitudes and probability marginals come
        from binary side files (``_sidecar``): interleaved complex128 amplitudes
        and a dense float64 marginal of ``2**k`` values whose index bit zero
        is the first observed qubit. A marginal, of a single endpoint or of a
        trajectory point (``_trajectory_values``), reaches the decoder as that
        dense buffer.
        """
        from nwqlib.backends.results import BackendRunResult
        from nwqlib.execution import ExecutionMode
        if not output.is_file():
            raise RuntimeError(f"NWQ-Sim exited {returncode} without a terminal result; reconcile {output.parent}")
        data = self._packet(output, native)
        if data.get("status") != "completed" or returncode:
            raise NWQSimExecutionError(f"NWQ-Sim execution failed: {data.get('error', 'unknown native error')}",
                                      native_simulations=data.get("native_simulations"))
        kind = data["kind"]
        if kind != native.metadata["native_readout"] or data["shots"] != native.metadata["requested_shots"]:
            raise NWQSimExecutionError("NWQ-Sim result differs from its requested readout/shot population", native_simulations=1)
        if kind == "amplitudes":
            values = {"statevector": self._sidecar(output, data[kind], kind, 1 << native.metadata["num_qubits"])}
        elif kind == "probabilities":
            values = {kind: self._sidecar(output, data[kind], kind, 1 << native.metadata["marginal_width"])}
        elif kind == "trajectory":
            values = {kind: self._trajectory_values(output, data, native)}
        else:
            values = {"pauli_expectations" if kind == "pauli" else kind: data[kind]}
        return BackendRunResult(execution_mode=ExecutionMode.SHOTS if kind == "counts" else ExecutionMode.STATEVECTOR,
            backend_target=self.target_for(None), raw_output=values,
            metadata=dict(native.metadata, native_job_id=job_id, native_simulations=1))


    def _sidecar(self, output, descriptor, name, count, *, earlier=0):
        """Read one binary side file ``<result>.<name>`` after checking its declared layout and bytes.

        ``name`` ends in ``amplitudes`` (``complex128-native``) or
        ``probabilities`` (``float64-native``). The descriptor must name the
        file beside the result, its native dtype, the accepted element count
        and bytes, and the file must have exactly those bytes. The result, the
        ``earlier`` bytes of side files already read for it and this side file
        must together fit ``max_output_bytes``, which ``refresh`` set aside
        before this read.
        """
        import numpy as np
        dtype = (("complex128-native", np.complex128) if name.endswith("amplitudes")
                 else ("float64-native", np.float64))
        path = output.with_name(output.name + "." + name)
        if (type(descriptor) is not dict or descriptor.get("file") != path.name or descriptor.get("dtype") != dtype[0]
                or descriptor.get("count") != count or descriptor.get("bytes") != np.dtype(dtype[1]).itemsize * count
                or path.stat().st_size != descriptor["bytes"]
                or output.stat().st_size + earlier + descriptor["bytes"] > self.max_output_bytes):
            raise ValueError(f"NWQ-Sim {name} artifact differs from its admitted layout/bytes")
        return np.fromfile(path, dtype=dtype[1])

    def _trajectory_values(self, output, data, native):
        """Each point's values under its point ID, from one completed trajectory packet.

        The packet must list the prepared points in schedule order and report
        the prepared executed gate count G. Pauli values are keyed by
        ``(point_id, label)``. A marginal is read from its dense float64 file
        and handed to the shared trajectory decoder as that buffer, ``2**k``
        values with outcome j at position j (bit zero the first observed
        qubit), and a saved state from its complex128 file as
        ``statevector``, which the shared decoder reduces with the point's
        registered reducer.
        """
        entries, points = data.get("trajectory"), native.metadata["points"]
        if (type(entries) is not list or len(entries) != len(points)
                or any(type(entry) is not dict or (entry.get("id"), entry.get("kind")) != (point_id, kind)
                       for entry, (point_id, kind, _) in zip(entries, points))
                or data.get("executed_gates") != native.metadata["operations"]):
            raise NWQSimExecutionError("NWQ-Sim trajectory result differs from its prepared points or gate count",
                                      native_simulations=1)
        values, read = {}, 0
        for index, (entry, (point_id, kind, width)) in enumerate(zip(entries, points, strict=True)):
            if kind == "pauli":
                values[point_id] = {"pauli_expectations": entry["pauli"]}
            elif kind == "probabilities":
                dense = self._sidecar(output, entry["probabilities"], f"p{index}.probabilities", 1 << width, earlier=read)
                read += dense.nbytes
                values[point_id] = {"probabilities": dense}
            else:
                state = self._sidecar(output, entry["amplitudes"], f"p{index}.amplitudes",
                                      1 << native.metadata["num_qubits"], earlier=read)
                read += state.nbytes
                values[point_id] = {"statevector": state}
        return values


def _refuse_phase_variant_reduction(name, point):
    """Refuse a reduction before the last boundary unless its reducer is registered phase invariant."""
    from nwqlib.core.planning import READOUT_REDUCERS
    reducer = READOUT_REDUCERS.get(point.reducer)
    # An unregistered reducer is left to the capability check, which names it.
    if reducer is not None and not reducer.phase_invariant:
        raise ValueError(f"{name} has no phase ledger for the reduction point {point.id!r} before the last "
                         f"boundary; its reducer {point.reducer!r} is not registered phase invariant; move the point to "
                         "the last boundary, or register the reducer with phase_invariant=True when it is invariant")


def _trajectory_points(observation):
    """The (point ID, runner kind, marginal width) of each trajectory point, in schedule order."""
    kinds = {"pauli_expectation": "pauli", "probabilities": "probabilities", "reduction": "state"}
    return tuple((point.id, kinds[point.kind], len(point.qubits) if point.kind == "probabilities" else None)
                 for point in observation.positions)


def _request_refusal(needed, limit, part):
    """The refusal of a request that needs at least ``needed`` bytes, known once ``part`` is encoded."""
    return (f"the NWQ-Sim request needs at least {needed} bytes through {part}, more than its limit of {limit} "
            "bytes, the smaller of max_input_bytes and the Run's max_data_bytes when that is set. Raise that "
            "limit or shorten the circuit")


def _stream_request(head, gates, tail, limit):
    """Encode the runner request with its gates written one at a time. Return (bytes, gate count).

    The request is the compact run-log JSON of ``head``, then ``"gates"``,
    then ``tail``, in that key order, so it is the same bytes as encoding the
    whole request object at once. The fixed fields of ``head`` and ``tail``
    are encoded first. Each gate is then encoded, and the request is refused
    before that gate is written when its actual bytes, with the closing
    suffix, would exceed ``limit``. No list of all gate objects and no second
    text copy of the request is made. ``limit`` is the smaller of the
    input-byte limit and the Run's data limit.
    """
    from io import BytesIO
    from nwqlib._run_journal import JSONBytesExceeded, encode
    try:
        prefix = encode(head, limit)[:-1].encode("utf-8") + b',"gates":['
        suffix = b"]," + encode(tail, limit)[1:].encode("utf-8")
    except JSONBytesExceeded:
        raise ValueError(_request_refusal(limit + 1, limit, "its fixed fields")) from None
    needed = len(prefix) + len(suffix)
    if needed > limit:
        raise ValueError(_request_refusal(needed, limit, "its fixed fields"))
    stream = BytesIO()
    stream.write(prefix)
    used, count = len(prefix), 0
    for gate in gates:
        data = (b"," if count else b"") + json.dumps(gate, separators=(",", ":"), allow_nan=False).encode("ascii")
        used += len(data)
        if used + len(suffix) > limit:
            raise ValueError(_request_refusal(used + len(suffix), limit, f"its first {count + 1} gates"))
        stream.write(data)
        count += 1
    stream.write(suffix)
    return stream.getvalue(), count


_CUDA_MPI_UPSTREAM = "bc7743b0a293d06a516130dae657a93e99a8cd6d"
_CUDA_MPI_BASE_REVISION = "c63e7c73abd1f39a5efe7a184edf0ea8fd444797"
_CUDA_MPI_HEADERS = {
    "include/svsim/sv_cuda_mpi.cuh": (
        "4bfbb19816694cdcfc31eaded16c1e5e3b17f0fe",
        "f5dc4d103f41c0238e42e3e5d611c57f3e54ad16",
    ),
    "include/private/cuda_util.cuh": ("37a6620b77d751a571b2edf62092b5d0275ba5f0",),
}


def _cuda_mpi_flags(source, mpi_root, nvshmem_root, cuda_arch):
    """Check the corrected CUDA/MPI sources and locate the host and device link libraries."""
    git = ["git", "-C", str(source)]
    unchanged = ("include/backendManager.hpp", "include/state.hpp", "include/gate.hpp", "include/circuit.hpp",
                 "include/config.hpp", "include/nwq_util.hpp", "include/private/macros.hpp",
                 "include/private/sim_gate.hpp", "include/private/exp_gate_declarations.cuh",
                 "include/private/gate_factory/sv_gate.hpp", "include/circuit_pass/fusion.hpp")
    if (subprocess.run([*git, "merge-base", "--is-ancestor", _CUDA_MPI_UPSTREAM, "HEAD"],
                       capture_output=True).returncode or
            subprocess.run([*git, "diff", "--quiet", _CUDA_MPI_UPSTREAM, "HEAD", "--", *unchanged]).returncode):
        raise ValueError("NVGPU_MPI requires the inspected NWQ-Sim CUDA/MPI factory, types and gate implementation")
    for path, qualified_blobs in _CUDA_MPI_HEADERS.items():
        tracked = subprocess.run([*git, "rev-parse", "--verify", "HEAD:" + path], capture_output=True, text=True)
        if tracked.returncode or tracked.stdout.strip() not in qualified_blobs:
            raise ValueError(f"NVGPU_MPI requires the corrected nlibdev source for {path}")

    flags = ["-DMPI_ENABLED", "-DCUDA_ENABLED", "-DCUDA_MPI_ENABLED", "-DGPU_ERROR_CHECK",
             "-DMPICH_SKIP_MPICXX=1", "-DOMPI_SKIP_MPICXX=1", "-rdc=true", "-x", "cu",
             f'-DNWQLIB_CUDA_MPI_SOURCE="{_CUDA_MPI_BASE_REVISION}"']
    if cuda_arch:
        flags.append(f"-arch={cuda_arch}")
    links = []
    for root, env, header, candidates in [
        (mpi_root, "MPICH_DIR", "mpi.h", (("mpi", "mpich"),)),
        (nvshmem_root, "NVSHMEM_HOME", "nvshmem.h", (("nvshmem_host",), ("nvshmem_device",))),
    ]:
        root = root or os.environ.get(env)
        if not root or not (Path(root) / "include" / header).is_file():
            raise ValueError(f"set {env} or pass the corresponding SDK root containing include/{header}")
        root = Path(root).resolve()
        flags.extend(["-I", str(root / "include")])
        for names in candidates:
            # nvcc's device linker needs the NVSHMEM device archive.
            suffixes = (".a",) if names == ("nvshmem_device",) else (".so", ".a")
            library = next((directory / ("lib" + name + suffix)
                            for directory in (root/"lib", root/"lib64") for name in names for suffix in suffixes
                            if (directory / ("lib" + name + suffix)).is_file()), None)
            if library is None:
                raise ValueError(f"missing {' or '.join(names)} library in {root}/lib or {root}/lib64")
            links.extend(["-L"+str(library.parent), "-l"+library.stem[3:]])
            if library.suffix == ".so":
                links.extend(["-Xlinker", "-rpath", "-Xlinker", str(library.parent)])
    return flags, links


def build_runner(source: str | Path, output: str | Path, *, backend: str = "CPU", method: str = "SV",
                 compiler: str | None = None, mpi_root: str | Path | None = None,
                 nvshmem_root: str | Path | None = None, cuda_arch: str | None = None) -> Path:
    """Build the runner for one backend/method pair from a clean NWQ-Sim source checkout.

    This explicit operation invokes the existing C++17 compiler. It installs or
    downloads nothing and builds no separate frontend. The executable's
    ``--describe`` output keeps the NWQ-Sim revision, the compiler used and
    whether the exact-probability roundoff derivation covers that revision
    (``_ROUNDOFF_BASE_REVISION``). Ordinary backend imports never call this
    operation.

    Args:
        source: NWQ-Sim source checkout containing its bundled headers.
        output: New executable path. An existing file is not overwritten.
        backend: NWQ-Sim backend, CPU, MPI, NVGPU, NVGPU_MPI or AMDGPU.
        method: SV or DM. MPI and NVGPU_MPI require SV.
        compiler: Existing compiler. Defaults to c++, mpic++, nvcc or hipcc for the chosen backend.
        mpi_root: MPI installation for NVGPU_MPI, defaulting to `MPICH_DIR`.
        nvshmem_root: NVSHMEM installation for NVGPU_MPI, defaulting to `NVSHMEM_HOME`.
        cuda_arch: CUDA architecture for NVGPU_MPI, such as `sm_80` for A100.
            Defaults to the CUDA compiler's configured target.

    Returns:
        Absolute path of the newly built executable.
    """
    _route(backend, method, 1)
    compiler = compiler or {"CPU": "c++", "MPI": "mpic++", "NVGPU": "nvcc", "NVGPU_MPI": "nvcc", "AMDGPU": "hipcc"}[backend]
    if backend != "NVGPU_MPI" and any(x is not None for x in (mpi_root, nvshmem_root, cuda_arch)):
        raise ValueError("mpi_root, nvshmem_root and cuda_arch configure the NVGPU_MPI build")
    source = Path(source).resolve(strict=True)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"native runner already exists: {output}")
    if not (source / "include" / "backendManager.hpp").is_file():
        raise ValueError("NWQ-Sim source must contain include/backendManager.hpp")
    executable = shutil.which(compiler)
    if executable is None:
        raise FileNotFoundError(f"C++17 compiler not found: {compiler}")
    revision = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"],
        check=True, capture_output=True, text=True,
    ).stdout
    # The build includes every header under include/, so an untracked or
    # ignored header there would enter a runner that reports this revision.
    dirty += subprocess.run(
        ["git", "-C", str(source), "ls-files", "--others", "--", "include"],
        check=True, capture_output=True, text=True,
    ).stdout
    if dirty:
        raise ValueError("record a clean NWQ-Sim revision before building its runner")
    # Roundoff derivation rule (_ROUNDOFF_BASE_REVISION). merge-base exits 0
    # when the base is HEAD or its ancestor, 1 when it is not, and 128 when the
    # base commit is absent from this checkout, which cannot show descent.
    roundoff = []
    if subprocess.run(["git", "-C", str(source), "merge-base", "--is-ancestor", _ROUNDOFF_BASE_REVISION, "HEAD"],
                      check=False, capture_output=True).returncode == 0:
        # ls-tree lists mode, blob id and path of each derivation source, so a
        # changed or deleted file changes the listing.
        base, head = (subprocess.run(["git", "-C", str(source), "ls-tree", commit, "--", *_ROUNDOFF_SOURCES],
                                     check=True, capture_output=True, text=True).stdout
                      for commit in (_ROUNDOFF_BASE_REVISION, "HEAD"))
        roundoff = [f'-DNWQLIB_ROUNDOFF_BASE_REVISION="{_ROUNDOFF_BASE_REVISION}"',
                    f"-DNWQLIB_ROUNDOFF_SOURCES_IDENTICAL={int(base == head)}"]
    output.parent.mkdir(parents=True, exist_ok=True)
    native = Path(__file__).with_name("_native") / "nwqsim_runner.cpp"
    with TemporaryDirectory(prefix=".nwqsim-build-", dir=output.parent) as directory:
        built = Path(directory) / output.name
        links = []
        if backend == "NVGPU_MPI":
            flags, links = _cuda_mpi_flags(source, mpi_root, nvshmem_root, cuda_arch)
        else:
            flags = {"CPU": [], "MPI": ["-DMPI_ENABLED"],
                     "NVGPU": ["-DCUDA_ENABLED", "-DGPU_ERROR_CHECK", "-x", "cu"],
                     "AMDGPU": ["-DHIP_ENABLED", "-DGPU_ERROR_CHECK", "-x", "hip"]}[backend]
        subprocess.run([
            executable, "-std=c++17", "-O3", *flags, "-I", str(source / "include"),
            f'-DNWQLIB_BACKEND="{backend}"', f'-DNWQLIB_METHOD="{method}"',
            f'-DNWQLIB_NWQSIM_REVISION="{revision}"', *roundoff, str(native), *links, "-o", str(built),
        ], check=True)
        # Linking within the same directory/filesystem makes publication atomic
        # and refuses a concurrently created output instead of replacing it.
        os.link(built, output)
    return output


def _main():
    """Command-line entry for ``build_runner``: ``python -m nwqlib.backends.nwqsim SOURCE OUTPUT``."""
    import argparse

    parser = argparse.ArgumentParser(description="Build one NWQLib NWQ-Sim native target")
    parser.add_argument("source", type=Path, help="clean NWQ-Sim source checkout")
    parser.add_argument("output", type=Path, help="new native executable path")
    parser.add_argument("--backend", choices=("CPU", "MPI", "NVGPU", "NVGPU_MPI", "AMDGPU"), default="CPU")
    parser.add_argument("--method", choices=("SV", "DM"), default="SV")
    parser.add_argument("--compiler", help="existing target compiler; defaults to c++, mpic++, nvcc or hipcc")
    parser.add_argument("--mpi-root", type=Path, help="MPI prefix for NVGPU_MPI (default: MPICH_DIR)")
    parser.add_argument("--nvshmem-root", type=Path, help="NVSHMEM prefix for NVGPU_MPI (default: NVSHMEM_HOME)")
    parser.add_argument("--cuda-arch", help="NVGPU_MPI GPU architecture, e.g. sm_80 for A100")
    print(build_runner(**vars(parser.parse_args())))


if __name__ == "__main__":
    _main()
