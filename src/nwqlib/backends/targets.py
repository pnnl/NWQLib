"""Built-in target declarations, independent of all provider SDKs.

These declarations ship with the package version and are not device
specifications refreshed from a provider. A DeviceProfile supplies their
runtime and build sources and their validity window. Instruction and readout
lists that a target does not declare remain unknown. Coarse capabilities alone
do not establish that an execution is supported.
"""

from nwqlib.backends.capabilities import BackendCapability, BackendTarget

AER_STATEVECTOR_TARGET = BackendTarget(
    name="aer_statevector",
    provider="qiskit_aer",
    capabilities=(BackendCapability.STATEVECTOR,),
    description="Qiskit Aer exact statevector simulator.",
    readouts=("pauli_expectation", "probabilities", "amplitudes", "trajectory"),
    readout_features=("multi_position", "views"),
    reducers="registered",
)
"""Built-in target of the Qiskit Aer statevector simulator, for exact readouts.

It declares the `statevector` capability and the readouts `pauli_expectation`,
`probabilities`, `amplitudes` and `trajectory`, with the trajectory features
`multi_position` and `views` and every reducer registered by name in
`nwqlib.core.planning.READOUT_REDUCERS`. It leaves `artifacts`,
`instructions` and `program_nodes` unknown. The capability checks that read
these fields report `"unknown"`, so the capability axis of an assessment
with this target cannot be `"feasible"` until `revise` declares them.

Use it as `DeviceConfiguration(target=...)` for exact readouts, which are
computed without shot sampling, subject to numerical rounding. Use
[`AER_COUNTS_TARGET`][nwqlib.backends.targets.AER_COUNTS_TARGET] for sampled
shots. It is a fixed declaration that imports no SDK, not a description of a
live device.
"""
AER_COUNTS_TARGET = BackendTarget(
    name="aer_counts",
    provider="qiskit_aer",
    capabilities=(BackendCapability.COUNTS, BackendCapability.NOISE_MODEL),
    description="Qiskit Aer finite-shot measured circuit simulator.",
    readouts=("counts",),
)
"""Built-in target of the Qiskit Aer simulator with measured shots.

It declares the `counts` and `noise_model` capabilities and the `counts`
readout. It leaves `readout_features`, `reducers`, `artifacts`, `instructions`
and `program_nodes` unknown. The capability checks that read these fields
report `"unknown"`, so the capability axis of an assessment with this target
cannot be `"feasible"` until `revise` declares them. Use it as
`DeviceConfiguration(target=...)` for a Plan with sampled shots. It is a
fixed declaration that imports no SDK, not a description of a live device.
"""
