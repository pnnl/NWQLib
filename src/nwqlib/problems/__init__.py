"""Scientific questions, output quantities, and optional accuracy requests.

The submodule `nwqlib.problems.oscillators` builds `LinearDynamics` Problems
and energy outputs for passive networks of masses, springs, Maxwell arms and
dashpots.
"""

from .records import (
    Accuracy, ActiveSpaceProblem, ConstrainedOptimization, Eigenphase, Eigenproblem, Eigenvalue, Expectation, LinearDynamics,
    LinearSystem, NormalizedExpectation, NormSquared, Optimization,
    OptimizationCandidate, OutputRecord, ProblemRecord, QuadraticForm, Samples,
    Solution, SpectralEstimation, StateVector,
)

__all__ = [
    "Accuracy", "ActiveSpaceProblem", "ConstrainedOptimization", "Eigenphase", "Eigenproblem", "Eigenvalue", "Expectation",
    "LinearDynamics", "LinearSystem", "NormalizedExpectation", "NormSquared",
    "Optimization", "OptimizationCandidate", "OutputRecord", "ProblemRecord",
    "QuadraticForm", "Samples", "Solution", "SpectralEstimation", "StateVector",
]

_INPUT_EXPORTS = (
    "PhysicalScale", "QiskitPreparation", "StateInput", "StatePreparationSpec",
    "ingest_occupation", "ingest_product", "ingest_vector",
    "prepare_qiskit", "bind_preparation_circuit", "state_input",
)
__all__ += list(_INPUT_EXPORTS)


def __getattr__(name):
    if name in _INPUT_EXPORTS:
        from importlib import import_module
        return getattr(import_module(".inputs", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
