"""Readouts supported by the built-in Qiskit Aer targets."""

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
"""Exact statevector readouts, including trajectories with registered reducers."""

AER_COUNTS_TARGET = BackendTarget(
    name="aer_counts",
    provider="qiskit_aer",
    capabilities=(BackendCapability.COUNTS, BackendCapability.NOISE_MODEL),
    description="Qiskit Aer finite-shot measured circuit simulator.",
    readouts=("counts",),
)
"""Finite-shot readout of measured circuits."""
