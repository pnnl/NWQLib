"""Occupation measurements from double excitations and Hamiltonian-guided single substitutions.

The NWQLib measurement rule and its derivation are in
docs/algorithms/qsci_guide.md#guided-ground-state. The Slater–Condon element below
supplies the weights for an exchange matching chosen separately for each spin.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from nwqlib._limits import check_memory
from nwqlib.algorithms.protocol import ApplicabilityError

from .kernels import fermion_action
from .quartets import excitation_operations, group_excitations, reference_quartets, window_layers
from .records import LogicalPreparation


def _spectator_integrals(problem, max_bytes):
    """Build h[a,i] and V[a,i,k] for the single-substitution Slater–Condon matrix element.

    In a determinant D the magnitude of this element is |h[a,i] + sum_{k in D} V[a,i,k]|.
    In written order a†_p a†_q a_r a_s the common spectator k can occupy either
    creation and either annihilation position. Anticommuting the two operators
    into a†_a a†_k a_k a_i gives signs +,-,-,+ for q=r, q=s, p=r, p=s.
    The sign from the ordering of D drops out of the squared magnitude.
    """
    table = problem.H.fermion_terms()
    n = table.num_modes
    check_memory(8 * (n**3 + n**2), max_bytes, "QSCI single-substitution integrals")
    canonical = np.empty(n, dtype=np.intp)
    canonical[list(problem.alpha_modes + problem.beta_modes)] = np.arange(n)
    h = np.zeros((n, n))
    interaction = np.zeros((n, n, n))
    # Groups of written strings are processed in input order, including repeated terms.
    for start in range(0, len(table), 8192):
        stop = min(start + 8192, len(table))
        offsets = table.offsets[start:stop + 1]
        coefficients = table.coefficients[start:stop].real
        sizes = np.diff(offsets)
        one = sizes == 2
        pos = offsets[:-1][one]
        np.add.at(h, (canonical[table.modes[pos]], canonical[table.modes[pos + 1]]), coefficients[one])
        two = sizes == 4
        pos = offsets[:-1][two]
        p, q, r, s = (canonical[table.modes[pos + j]] for j in range(4))
        c = coefficients[two]
        alive = (p != q) & (r != s)
        for a, i, k, other, sign in ((p, s, q, r, 1), (p, r, q, s, -1),
                                      (q, s, p, r, -1), (q, r, p, s, 1)):
            present = alive & (k == other)
            np.add.at(interaction, (a[present], i[present], k[present]), sign * c[present])
    return h, interaction


def _exchange_matchings(group, occupied, virtual, reference_fock, interaction):
    """Return two sets of disjoint same-spin exchanges and their flip angles.

    Each double parent contributes its lower two-state eigenvector population times
    the squared single-substitution coupling. The two-state splitting is
    hypot(gap, 2V). Rationalizing (1-gap/splitting)/2 for a nonnegative gap
    avoids subtracting nearly equal numbers. Remove the first matching's edges
    before constructing the next. For weight w and matching total S, p=w/(S+w)
    makes the flip odds sum to one. A Qiskit XX+YY rotation flips with sin²(angle/2).
    """
    m = reference_fock.shape[0] // 2
    weights = np.zeros((2 * m, 2 * m))
    for double in group:
        holes, particles = double["holes"], double["particles"]
        gap, coupling = double["gap"], double["coupling"]
        splitting = np.hypot(gap, 2 * coupling)
        population = (2 * (coupling / splitting)**2 / (1 + gap / splitting) if gap >= 0
                      else (1 - gap / splitting) / 2)
        fock = (reference_fock - interaction[:, :, holes].sum(axis=2)
                + interaction[:, :, particles].sum(axis=2))
        for occ, virt in zip(occupied, virtual, strict=True):
            i = [k for k in occ if k not in holes]
            a = [k for k in virt if k not in particles]
            weights[np.ix_(i, a)] += population * fock[np.ix_(a, i)].T**2

    for _ in range(2):
        edges = []
        for occ, virt in zip(occupied, virtual, strict=True):
            indices, targets = linear_sum_assignment(weights[np.ix_(occ, virt)], maximize=True)
            for source, target in zip(indices, targets, strict=True):
                i, a = occ[source], virt[target]
                weight = weights[i, a]
                if weight > 0:
                    edges.append((i, a, weight))
                    weights[i, a] = 0
        total = sum(w for _, _, w in edges)
        yield [("xx_plus_yy", (i, a), 2 * np.arcsin(np.sqrt(w / (total + w)))) for i, a, w in edges]


def guided_measurements(problem, reference, total_shots, max_bytes):
    """Construct the four preparations per group and their share of the total shots."""
    from .orbitals import exchange_windows

    action = fermion_action(problem.H.fermion_terms(), alpha_modes=problem.alpha_modes,
                            beta_modes=problem.beta_modes, max_bytes=max_bytes)
    if not action.integral_form or action.dtype.kind == "c":
        raise ApplicabilityError("guided QSCI requires a real Hamiltonian in one- and two-body integral form. "
                                 "Supply circuits with QSCI.from_preparations or use analyze_counts.")
    doubles = reference_quartets(action, reference, alpha_modes=problem.alpha_modes, beta_modes=problem.beta_modes,
                                 max_bytes=max_bytes)
    # Keep all four settings represented even for a small measurement budget.
    count = min(320, total_shots // 4)
    groups = group_excitations(doubles, count, recycle=True) if doubles else [[] for _ in range(count)]
    windows = exchange_windows(action, reference)
    h, interaction = _spectator_integrals(problem, max_bytes)
    m = action.m
    occupied = [[k for k in range(s, s + m) if reference & (1 << k)] for s in (0, m)]
    virtual = [[k for k in range(s, s + m) if not reference & (1 << k)] for s in (0, m)]
    reference_fock = h + interaction[:, :, occupied[0] + occupied[1]].sum(axis=2)
    preparations, repetitions = [], []
    common_total = total_shots // 2
    for g, group in enumerate(groups):
        base = excitation_operations(group, reference, 2 * m)
        window = windows[g % 2]
        mixed = excitation_operations(group, reference, 2 * m, mixing=window_layers(window, window))
        first, second = _exchange_matchings(group, occupied, virtual, reference_fock, interaction)
        # Cumulative integer allocation distributes every shot, including the remainder.
        direct, guided = ((g + 1) * t // count - g * t // count
                          for t in (common_total, total_shots - common_total))
        for label, gates, shots in (("double", base, direct // 2), ("window", mixed, direct - direct // 2),
                                    ("exchange_1", base + first, guided // 2),
                                    ("exchange_2", base + second, guided - guided // 2)):
            preparations.append(LogicalPreparation(label=f"{label}_{g}", operations=tuple(gates)))
            repetitions.append(shots)
    return tuple(preparations), tuple(repetitions)
