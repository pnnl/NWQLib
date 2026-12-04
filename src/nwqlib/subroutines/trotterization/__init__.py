"""Trotterization subroutines.

At orders 1 and 2, step selection uses the commutator bounds of Childs,
Su, Tran, Wiebe and Zhu (doi:10.1103/PhysRevX.11.011020). Higher even
orders use a Taylor remainder bound for the recursive Suzuki formula of
arXiv:1912.08854v3, Eq. (14), and a connected-support commutator bound
derived from Schubert and Mendl, arXiv:2306.10603v2, Theorem 1. Order four also
supports the two-block commutator bound in Proposition J.1, Eq. (319). The
module ``error_budget`` gives the derivations and the term-ordering
convention. The module ``signed_transport`` gives an opt-in enclosure of
the global error that keeps cancellation between steps.
"""

from nwqlib.subroutines.trotterization.error_budget import (
    TROTTER_BOUND_REFERENCE,
    TrotterStepSelection,
    build_trotter_evolution_circuit,
    dense_trotter_bound_coefficient,
    evaluate_trotter_bound,
    select_trotter_step_count,
    trotter_bound_coefficient,
)
from nwqlib.subroutines.trotterization.signed_transport import (
    SignedTransportBound,
    SignedTransportSelection,
    select_signed_transport_steps,
    signed_transport_bound,
)

__all__ = [
    "SignedTransportBound",
    "SignedTransportSelection",
    "TROTTER_BOUND_REFERENCE",
    "TrotterStepSelection",
    "build_trotter_evolution_circuit",
    "dense_trotter_bound_coefficient",
    "evaluate_trotter_bound",
    "select_signed_transport_steps",
    "select_trotter_step_count",
    "signed_transport_bound",
    "trotter_bound_coefficient",
]
