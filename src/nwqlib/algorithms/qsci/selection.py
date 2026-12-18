"""Candidate policies and the reduction of measured occupation counts to a selected-configuration energy.

Two policies select the core with the same ACI kernel (`kernels.nested_aci`). The measured
policy admits the distinct jointly valid outcomes D of positive count and the
reference f, optionally with their spin partners. The spin-string policy
admits a determinant x when its alpha half is in A and its beta half in B,
storing only A and B although the eligible dimension is ``|A| |B|``. A pair
of different valid outcomes ``(a1, b1)``, ``(a2, b2)`` then admits
``(a1, b2)`` with no measured witness. Its measured frequency is zero.
The unrestricted frontier uses the measured core and admits every
coupled external determinant in the requested sector for enrichment.

Spin partners. F exchanges alpha orbital k and beta orbital k, which for
determinant labels swaps the two halves. The physical exchange permutes
creation operators and can change a determinant's sign, but membership uses
only the label, and the full H builds every matrix element, so neither equal
partner coefficients nor a singlet projection is implied. Partners are
admitted only when the orbitals correspond (a restricted basis), the two spin
populations are equal, and the one-body and antisymmetrized two-body
coefficients are invariant under F: exactly, or within 1e-9 hartree when the
value of one hartree in the Problem's energy unit is known. The tolerance
check is numerical evidence for the input, not a proof of the symmetry.

Units. ``hartree`` is the value of one hartree in the Problem's energy unit,
or None. Under ``H' = a H`` with ``a > 0`` the energies, gaps, residuals,
gains and skews all scale by a, so the hartree-denominated thresholds scale
with ``hartree`` and the selection is unchanged up to rounding. The nested
solve itself needs no unit. Without ``hartree`` only the choices that compare
with a hartree threshold are unavailable: partner admission at a nonzero
skew, and the measured-space stop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import comb

import numpy as np

from .kernels import ProductAdmission, SortedAdmission, label_array, measured_space, nested_aci, popcount
from .kernels import _positions as _positions_in
from .recovery import ALGORITHM, recover

# Hartree-denominated thresholds of the reference protocol. A caller converts
# them to the Problem's energy unit through the ``hartree`` argument.
SPIN_EXCHANGE_TOL_HARTREE = 1e-9
RESIDUAL_TOL_HARTREE = 1e-4
SKEW_TOL_HARTREE = 2e-9

CANDIDATES = ("measured", "spin_strings", "unrestricted_frontier")
SPIN_PARTNERS = ("off", "if_verified", "on")
HALF_SOURCES = ("individual", "joint", "recovered")
SOLVERS = ("nested", "measured_space")

# Exclusive attribution of a selected label, in priority order.
MEASURED, PARTNER, POLICY_EXTRA, REFERENCE, FRONTIER = 0, 1, 2, 3, 4
# Independent flags of a selected label.
DIRECT, INFERRED, REPAIRED, RECOMBINED = 1, 2, 4, 8
FRONTIER_ORIGIN = 32


@dataclass(frozen=True)
class Reduction:
    """Result of `reduce_counts`. Label arrays are canonical (see `kernels`).

    ``selected``, ``coefficients``, ``energy`` and ``stop_reason`` are the
    primary result: with ``solver="nested"`` the nested ACI space, its Ritz
    pair and why the growth stopped; with ``solver="measured_space"`` the
    admitted set, the final variational iterate over it and why the
    correction stopped. ``core_*`` always hold the nested ACI space, its Ritz
    vector, energy and stop reason. Coefficients keep the eigensolver's
    global phase. ``string_applications`` counts determinant-source x
    ladder-string applications in nested selection, strings assembly and
    frontier enrichment. Residue assembly, diagonal evaluations, eigensolves
    and sparse products are separate work.
    """

    candidates: str
    half_source: str | None
    solver: str
    spin_partners: dict
    returned_shots: int
    in_sector_shots: int
    returned_distinct: int
    measured: np.ndarray
    partners: np.ndarray
    admitted: np.ndarray | None
    alpha_strings: np.ndarray | None
    beta_strings: np.ndarray | None
    eligible_dimension: int
    recovery: dict | None
    curve: list
    steps: list
    stop_reason: str
    selected: np.ndarray
    coefficients: np.ndarray
    energy: float
    raw_counts: np.ndarray
    membership: np.ndarray
    membership_counts: dict
    flags: np.ndarray
    core_selected: np.ndarray
    core_coefficients: np.ndarray
    core_energy: float
    core_stop_reason: str
    string_applications: int
    measured_space: dict | None = field(default=None)
    enrichment: dict | None = None


def _halves(labels, m):
    """Return the alpha and beta halves of labels."""
    mask = (1 << m) - 1
    return labels & (mask if labels.dtype == object else np.uint64(mask)), labels >> m


def _partner(labels, m):
    """Return F(x), the label with its alpha and beta halves exchanged."""
    alpha, beta = _halves(labels, m)
    return (alpha << m) | beta


def _spin_partner_decision(skew, requested, spin_orbitals, n_alpha, n_beta, hartree):
    """Return the realized partner choice and its record, refusing an explicit request that cannot be honored.

    ``skew`` is the largest change of a normal-ordered coefficient of H when
    alpha orbital k and beta orbital k are exchanged, in the energy unit of
    H (``problems.records._fermion_structure``). The same coefficients
    describe H in every written order, so the decision does not depend on
    that order. It is compared inclusively with the 1e-9 hartree tolerance.
    """
    tolerance = None if hartree is None else SPIN_EXCHANGE_TOL_HARTREE * hartree
    record = {"requested": requested, "realized": "off", "reason": "not requested", "skew": skew,
              "tolerance": tolerance}
    if requested == "off":
        return False, record
    if spin_orbitals != "restricted":
        reason = "alpha and beta orbitals are indexed independently, so exchanging them is not a symmetry of the basis"
    elif n_alpha != n_beta:
        reason = "the alpha and beta populations differ"
    elif skew == 0:
        return True, record | {"realized": "on", "reason": "coefficients exactly invariant under the exchange"}
    elif tolerance is None:
        reason = (f"the coefficients change by {skew} under the exchange, and the 1e-9 hartree allowance needs "
                  "the value of one hartree in the Problem's energy unit")
    elif skew > tolerance:
        reason = f"the coefficients change by {skew} under the exchange, above {tolerance}"
    else:
        return True, record | {"realized": "on", "reason": f"coefficients invariant within {tolerance}"}
    if requested == "on":
        raise ValueError(f"spin partners cannot be added: {reason}")
    return False, record | {"reason": reason}


def _sector_halves(labels, m, n_alpha, n_beta):
    alpha, beta = _halves(labels, m)
    return alpha, beta, popcount(alpha) == n_alpha, popcount(beta) == n_beta


def _measured_set(measured, partners, reference):
    return np.union1d(np.union1d(measured, partners), reference)


def reduce_counts(action, labels, counts, *, n_alpha, n_beta, reference, candidates, spin_partners, spin_orbitals,
                  exchange_skew, caps, hartree, half_source=None, prior=None, recovery_seed=None, solver="nested",
                  max_bytes=None, exact_hermitian=False, assembly="strings"):
    """Reduce pooled occupation counts to a selected-configuration energy under one candidate policy.

    ``labels`` are distinct canonical outcome labels of every sector,
    ascending, and ``counts`` their positive multiplicities (see
    `kernels.pool_outcomes`). ``reference`` is the canonical label of the
    reference determinant f. ``exchange_skew`` is the largest change of a
    normal-ordered coefficient of the action's operator under the exchange
    of alpha orbital k and beta orbital k (``ActiveSpaceProblem`` finds it
    when it checks H). ``hartree`` is the value of one hartree in the
    action's energy unit, or None when that unit has no hartree conversion;
    the hartree-denominated thresholds that decide spin-partner admission and
    the measured-space stop are then unavailable, and so are those choices.

    Measured policy: ``D`` is the jointly valid outcomes, and the admitted set
    is ``D``, the reference and, when partners are realized, ``F(D)``.

    Spin-string policy (``half_source``, default ``"individual"``):

    - ``"individual"``: A holds the alpha half of every outcome whose alpha
      half has ``n_alpha`` electrons, including outcomes whose beta half
      fails, and B likewise for beta.
    - ``"joint"``: A and B hold the halves of D only.
    - ``"recovered"``: one `recovery.recover` pass on every distinct outcome
      with its multiplicity, ``prior`` and ``recovery_seed``; A and B hold
      the halves of the corrected rows.

    Each of A and B also holds the reference half. Realized partners make the
    half sets closed under F, ``A = B = A | B``.

    ``caps`` is the nested ACI schedule. With ``solver="measured_space"`` it is
    the core schedule on the measured set. The final Ritz solve for
    spin strings adds coupled products. The unrestricted frontier uses the
    same ranking and cap on all coupled external determinants in the sector.

    Raises:
        ValueError: For an invalid choice, a spin-partner request that cannot
            be honored, a recovery without a prior and seed, or a solver that
            does not apply to the policy or to the unit.
    """
    if candidates not in CANDIDATES or spin_partners not in SPIN_PARTNERS or solver not in SOLVERS:
        raise ValueError(f"candidates, spin_partners and solver must be among {CANDIDATES}, {SPIN_PARTNERS}, {SOLVERS}")
    if spin_orbitals not in ("restricted", "unrestricted"):
        raise ValueError("spin_orbitals must be 'restricted' or 'unrestricted'")
    if candidates == "unrestricted_frontier" and solver != "measured_space":
        raise ValueError('unrestricted_frontier requires the measured_space solver')
    if candidates != "spin_strings":
        if half_source is not None or prior is not None or recovery_seed is not None:
            raise ValueError("half_source, prior and recovery_seed belong to the spin_strings policy")
    else:
        half_source = "individual" if half_source is None else half_source
        if half_source not in HALF_SOURCES:
            raise ValueError(f"half_source must be one of {HALF_SOURCES}")
        if (half_source == "recovered") != (prior is not None) or (prior is None) != (recovery_seed is None):
            raise ValueError("half_source='recovered' needs both an occupation prior and recovery_seed, and only it uses them")
    if hartree is not None and not (np.isfinite(hartree) and hartree > 0):
        raise ValueError("hartree must be a finite positive value of one hartree in the Problem's energy unit, or None")
    if solver == "measured_space" and hartree is None:
        raise ValueError("the measured-space stop is 1e-4 hartree and the Problem's energy unit has no hartree conversion")
    m = action.m
    labels = label_array(labels, action.num_modes)
    counts = np.asarray(counts, dtype=np.int64)
    reference = label_array([reference], action.num_modes)
    ref_alpha, ref_beta = _halves(reference, m)
    if popcount(ref_alpha)[0] != n_alpha or popcount(ref_beta)[0] != n_beta:
        raise ValueError(f"the reference determinant must hold {n_alpha} alpha and {n_beta} beta electrons")
    alpha, beta, alpha_valid, beta_valid = _sector_halves(labels, m, n_alpha, n_beta)
    valid = alpha_valid & beta_valid
    measured = labels[valid]
    partners_on, partner_record = _spin_partner_decision(exchange_skew, spin_partners, spin_orbitals, n_alpha, n_beta,
                                                         hartree)
    partners = np.setdiff1d(_partner(measured, m), measured) if partners_on else measured[:0]
    recovery, corrected = None, None
    admitted, alpha_strings, beta_strings = None, None, None
    if candidates == "measured" or solver == "measured_space":
        admitted = _measured_set(measured, partners, reference)
        measured_rule = SortedAdmission(admitted)
        admit = measured_rule
    if candidates == "spin_strings":
        if half_source == "individual":
            alpha_strings, beta_strings = alpha[alpha_valid], beta[beta_valid]
        elif half_source == "joint":
            alpha_strings, beta_strings = _halves(measured, m)
        else:
            corrected, weights = recover(labels, counts, prior, n_alpha=n_alpha, n_beta=n_beta, m=m, seed=recovery_seed)
            recovery = {"seed": recovery_seed, "rows": len(labels), "corrected": corrected, "weights": weights,
                        "algorithm": ALGORITHM}
            alpha_strings, beta_strings = _halves(corrected, m)
        alpha_strings = np.union1d(alpha_strings, ref_alpha)
        beta_strings = np.union1d(beta_strings, ref_beta)
        if partners_on:
            alpha_strings = beta_strings = np.union1d(alpha_strings, beta_strings)
        admit = ProductAdmission(alpha_strings, beta_strings, m)
    if candidates == "unrestricted_frontier":
        eligible_dimension = comb(m, n_alpha) * comb(m, n_beta)

        def admit(x):
            _, _, valid_a, valid_b = _sector_halves(x, m, n_alpha, n_beta)
            return valid_a & valid_b
    else:
        eligible_dimension = admit.size
    hybrid = candidates != "measured" and solver == "measured_space"
    core = nested_aci(action, reference[0], caps, admit=measured_rule if hybrid else admit,
                      max_bytes=max_bytes)
    correction = enrichment = None
    selected, coefficients, energy = core.states, core.vector, core.energy
    stop = core.stop_reason
    applications = core.string_applications
    if solver == "measured_space":
        skew_tol = SKEW_TOL_HARTREE * hartree
        correction = measured_space(action, admitted, core, reference[0], residual_tol=RESIDUAL_TOL_HARTREE * hartree,
                                    skew_tol=skew_tol, max_bytes=max_bytes, keep_residual=hybrid, assembly=assembly)
        stop = correction["stop_reason"]
        applications += correction["string_applications"]
        final = correction
        if hybrid:
            from .kernels import enrich_frontier
            final = enrich_frontier(action, admitted, core, correction, admit, caps[-1], max_bytes, skew_tol,
                                    exact_hermitian=exact_hermitian)
            enrichment = dict(added=final["added"], residual=final["residual"], measured_energy=correction["energy"],
                              measured_stop_reason=stop)
            applications += final["string_applications"]
            if final["added"]:
                stop = "frontier_enriched"
        selected, coefficients, energy = final["labels"], final["vector"], final["energy"]
        correction.pop("labels")
        correction.pop("vector")
        correction.pop("residual_vector", None)
    position, observed = _positions_in(labels, selected)
    # Index only the observed positions: with no returned outcomes the
    # counts array is empty and every primary label has measured count zero.
    raw_counts = np.zeros(len(selected), dtype=np.int64)
    raw_counts[observed] = counts[position[observed]]
    in_measured = _positions_in(measured, selected)[1]
    in_partners = _positions_in(partners, selected)[1]
    is_reference = selected == reference[0]
    external_code = FRONTIER if candidates == "unrestricted_frontier" else POLICY_EXTRA
    membership = np.full(len(selected), external_code, dtype=np.int8)
    membership[is_reference & ~in_measured & ~in_partners] = REFERENCE
    membership[in_partners] = PARTNER
    membership[in_measured] = MEASURED
    flags = (in_measured * DIRECT + in_partners * INFERRED).astype(np.int8)
    if corrected is not None:
        flags |= (_positions_in(np.unique(corrected), selected)[1] & ~in_measured) * np.int8(REPAIRED)
    if candidates != "measured":
        flags |= ((flags == 0) & ~is_reference) * np.int8(
            FRONTIER_ORIGIN if candidates == "unrestricted_frontier" else RECOMBINED)
    names = {MEASURED: "measured", PARTNER: "partner_only", POLICY_EXTRA: "policy_extra", REFERENCE: "reference_only"}
    if candidates == "unrestricted_frontier":
        names[FRONTIER] = "hamiltonian_frontier"
    return Reduction(
        candidates=candidates, half_source=half_source, solver=solver, spin_partners=partner_record,
        returned_shots=int(counts.sum()), in_sector_shots=int(counts[valid].sum()), returned_distinct=len(labels),
        measured=measured, partners=partners, admitted=admitted, alpha_strings=alpha_strings,
        beta_strings=beta_strings, eligible_dimension=eligible_dimension, recovery=recovery, curve=core.curve,
        steps=core.steps, stop_reason=stop,
        selected=selected, coefficients=coefficients, energy=energy,
        raw_counts=raw_counts, membership=membership,
        membership_counts={name: int(np.count_nonzero(membership == code)) for code, name in names.items()},
        flags=flags, core_selected=core.states, core_coefficients=core.vector, core_energy=core.energy,
        core_stop_reason=core.stop_reason,
        string_applications=applications, measured_space=correction, enrichment=enrichment)
