"""Quantum-selected configuration interaction (QSCI): the Method, its options and Result, and occupation counts.

`QSCI` itself is also exported by `nwqlib.algorithms`. The counts that it
analyzes are built with `occupation_counts` from `CountStratum` records, or
taken from a Result's `acquisition` or, without a Result, from a completed
Run with `run_counts`.
"""

from .acquisition import CountStratum, OccupationCounts, occupation_counts, run_counts
from .method import QSCI, quartet_preparations
from .pauli import pauli_qsci
from .records import (
    FrontierEnrichment, LogicalPreparation, MeasuredSpaceRecord, QSCIPools, QSCIResult, QSCIStep, RecoveryRecord, SettingCounts,
    SpinPartnerCheck, SpinStrings,
)

__all__ = [
    "QSCI", "QSCIResult", "SpinStrings", "CountStratum", "OccupationCounts", "occupation_counts", "run_counts", "pauli_qsci",
    "LogicalPreparation", "quartet_preparations", "FrontierEnrichment",
    "QSCIStep", "QSCIPools", "SettingCounts", "SpinPartnerCheck", "RecoveryRecord", "MeasuredSpaceRecord",
]
