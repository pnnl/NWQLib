"""Resource estimates of a Plan's circuit construction (`SelectedConstruction`), with the evidence of each metric.

No quantum SDK is imported.
"""

from typing import TYPE_CHECKING

from .records import (TYPICAL_ROTATION_SYNTHESIS, MeasurementStage, PlanMeasurements, ResourceContext, ResourceLaw,
                      ResourceQuantity, WorkloadEstimate, Workspace)

if TYPE_CHECKING:
    from .fold import estimate

__all__ = ["MeasurementStage", "PlanMeasurements", "ResourceContext", "ResourceLaw", "ResourceQuantity",
           "TYPICAL_ROTATION_SYNTHESIS", "WorkloadEstimate", "Workspace", "estimate"]


def __getattr__(name):
    if name == "estimate":
        from .fold import estimate
        return estimate
    raise AttributeError(name)
