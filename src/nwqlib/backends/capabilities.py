"""Backend capabilities and supported readouts."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import model_validator

from nwqlib.core.records import Record, Text
from nwqlib.operators.access import Count


class BackendCapability(str, Enum):
    """Execution features that algorithms may require from a backend."""

    STATEVECTOR = "statevector"
    COUNTS = "counts"
    EXPECTATION = "expectation"
    ESTIMATED_OBSERVABLE = "estimated_observable"
    QASM_EXPORT = "qasm_export"
    HARDWARE_SUBMIT = "hardware_submit"
    NOISE_MODEL = "noise_model"
    NATIVE_GATE_TARGET = "native_gate_target"
    HOST_KERNEL = "host_kernel"


class BackendTarget(Record):
    """Execution capabilities and readouts declared by a backend.

    Start from a built-in target such as
    [`AER_STATEVECTOR_TARGET`][nwqlib.backends.targets.AER_STATEVECTOR_TARGET]
    and change fields with `revise`, or build one with keyword arguments,
    for example `BackendTarget(name="my_target", provider="my_provider")`.
    `name` and `provider` are required.

    For each optional collection, `None` means unknown and an empty tuple
    means none. Each readout needs its own declaration.

    Attributes:
        name: Required. Backend or target name.
        provider: Required. Provider family, such as `"qiskit_aer"` or
            `"ionq"`.
        capabilities: Default `None`, unknown. Coarse execution
            capabilities among `"statevector"`, `"counts"`, `"expectation"`,
            `"estimated_observable"`, `"qasm_export"`, `"hardware_submit"`,
            `"noise_model"`, `"native_gate_target"` and `"host_kernel"`.
        description: Default `""`. Text for reports.
        native_basis_gates: Default `()`. Native or preferred basis gates
            when known, in the given order.
        max_qubits: Default `None`. Advertised or configured qubit limit.
        artifacts: Default `None`, unknown. Accepted input formats.
        readouts: Default `None`, unknown. Supported observation kinds among
            `"pauli_expectation"`, `"counts"`, `"probabilities"`,
            `"host_scalars"`, `"amplitudes"`, `"estimated_observable"` and
            `"trajectory"`, declared separately from `capabilities`.
            `"trajectory"` is the exact schedule with several observation
            points, and each point also needs its own readout kind listed.
        readout_features: Default `None`, unknown. Trajectory features the
            target executes: `"multi_position"` (several observation points
            of one coherent state in one execution) and `"views"`
            (reversible basis changes before a Pauli or probability point,
            undone exactly afterwards).
        reducers: Default `None`, unknown. The registered reducers that the
            target runs at a trajectory point, which turn a saved state into
            statistics during execution: a tuple of reducer names, or
            `"registered"` for every reducer in
            `nwqlib.core.planning.READOUT_REDUCERS`.

    Raises:
        ValueError: If a collection declares a value twice.
    """

    name: Text
    provider: Text
    capabilities: tuple[BackendCapability, ...] | None = None
    description: str = ""
    native_basis_gates: tuple[Text, ...] = ()
    max_qubits: Count | None = None
    artifacts: tuple[Text, ...] | None = None
    readouts: tuple[Literal["pauli_expectation", "counts", "probabilities", "host_scalars", "amplitudes",
                            "estimated_observable", "trajectory"], ...] | None = None
    readout_features: tuple[Literal["multi_position", "views"], ...] | None = None
    reducers: tuple[Text, ...] | Literal["registered"] | None = None

    @model_validator(mode="after")
    def _sets(self):
        """Reject duplicate declarations and store set-like fields in sorted order.

        Sorting gives equal declarations one content hash, so a saved target
        compares equal however its sets were written. The basis gate tuple
        keeps its given order.
        """
        for name in ("capabilities", "native_basis_gates", "artifacts", "readouts", "readout_features",
                     "reducers"):
            values = getattr(self, name)
            if values is not None and not isinstance(values, str):
                if len(set(values)) != len(values):
                    raise ValueError(f"duplicate {name} declaration")
                if name != "native_basis_gates":
                    object.__setattr__(self, name, tuple(sorted(values)))
        return self

def unsupported_readout(target, observation):
    """Name the first part of ``observation`` that ``target`` does not declare, or return None.

    A trajectory needs the ``trajectory`` readout, the ``multi_position``
    feature, each point's readout kind, the ``views`` feature for a point with
    a view, and each reducer by name, or any registered reducer on a target
    that declares ``reducers="registered"``. The ``views`` feature covers Pauli and
    probability points. A view on an amplitude or reduction point is named
    as unsupported on every target. An unknown (None) or absent declaration
    supports nothing.
    """
    readouts = getattr(target, "readouts", None) or ()
    features = getattr(target, "readout_features", None) or ()
    reducers = getattr(target, "reducers", None) or ()
    if observation.kind not in readouts:
        return f"readout {observation.kind!r}"
    if observation.kind != "trajectory":
        return None
    if "multi_position" not in features:
        return f"a {len(observation.positions)}-point trajectory schedule"
    for point in observation.positions:
        if point.kind == "reduction":
            if reducers == "registered":
                from nwqlib.core.planning import registered_reducer
                if registered_reducer(point.reducer) is None:
                    return f"unregistered reduction {point.reducer!r} at point {point.id!r}"
            elif point.reducer not in reducers:
                return f"reduction {point.reducer!r} at point {point.id!r}"
        elif point.kind not in readouts:
            return f"readout {point.kind!r} at point {point.id!r}"
        if point.view is not None and ("views" not in features
                                       or point.kind not in {"pauli_expectation", "probabilities"}):
            return (f"the readout view of {point.kind} point {point.id!r}; "
                    "remove view= from that point to observe it without a view")
    return None
