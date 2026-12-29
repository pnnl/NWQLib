"""Orbital rotations and exchange windows for QSCI with a paired reference determinant.

See docs/algorithms/qsci_guide.md#guided-ground-state for the reference, virtual
density and window construction. The virtual density contracts the first-order
double-excitation state in the relaxed orbitals. The windows use the transformed
Hamiltonian's couplings to that reference determinant.
"""

from __future__ import annotations

from hashlib import blake2b
from itertools import combinations

import numpy as np
from scipy.linalg import block_diag, expm
from scipy.optimize import minimize

from nwqlib._limits import check_memory
from nwqlib.algorithms.protocol import ApplicabilityError
from nwqlib.operators import ingest_fermion

from .integrals import rotate_integrals
from .kernels import _integral_form, label_array


def _ordered_integrals(table, modes, max_bytes):
    """Gather real written integrals with spin orbitals in the order given by modes."""
    if not _integral_form(table) or np.any(table.coefficients.imag):
        raise ApplicabilityError("orbital preparation requires real scalar, one-body and two-body integrals "
                                 "in creation-then-annihilation order. For other supported Hamiltonians, "
                                 "supply circuits with QSCI.from_preparations or use analyze_counts.")
    q = len(modes)
    # The full four-index rotation needs the input tensor and its work arrays.
    check_memory(4 * np.dtype(float).itemsize * q**4, max_bytes, "orbital rotation of the two-body integrals")
    start = table.offsets[:-1]
    lengths = np.diff(table.offsets)
    renumber = np.argsort(modes)
    indices = renumber[table.modes]
    h = np.zeros((q, q))
    w = np.zeros((q, q, q, q))
    for body, array in ((1, h), (2, w)):
        mask = lengths == 2 * body
        starts = start[mask]
        np.add.at(array, tuple(indices[starts + k] for k in range(2 * body)), table.coefficients.real[mask])
    return table.coefficients.real[lengths == 0].sum(), h, w


def _determinant_coefficients(h, w):
    """Form the linear and quadratic coefficients in the common spatial occupied projector.

    For P=C_occ C_occ.T both spins have density P. Wick contraction of the
    written coefficient W[p,q,r,s] gives D[p,s]D[q,r]-D[p,r]D[q,s] with
    D=diag(P,P). Summing spin blocks gives E-c0 = h1·P + P·K·P, treating
    each spatial matrix as a vector. Only the symmetric part of K enters.
    """
    n = len(h) // 2
    spins = (slice(0, n), slice(n, 2 * n))
    coupling = np.zeros((n, n, n, n))
    for a in spins:
        for b in spins:
            coupling += w[a, b, b, a] - w[a, b, a, b].swapaxes(2, 3)
    kernel = coupling.transpose(0, 3, 1, 2).reshape(n * n, n * n)
    return (h[:n, :n] + h[n:, n:]).ravel(), (kernel + kernel.T) / 2


def _optimized_rotation(h, w, occupied, hartree):
    """Relax a shared spatial determinant, then diagonalize its occupied and virtual Fock blocks."""
    n = len(h) // 2
    h1, kernel = _determinant_coefficients(h, w)
    zero = np.zeros(occupied * (n - occupied))
    initial = np.diag(np.arange(n) < occupied).ravel()

    def rotate(x):
        # The exponential of this real antisymmetric generator is orthogonal.
        generator = np.zeros((n, n))
        generator[:occupied, occupied:] = -x.reshape(occupied, n - occupied)
        generator[occupied:, :occupied] = -generator[:occupied, occupied:].T
        return expm(generator)

    def objective(x):
        columns = rotate(x)[:, :occupied]
        density = (columns @ columns.T).ravel()
        # Difference of two quadratics, with the scalar core energy cancelled.
        return ((h1 + kernel @ (density + initial)) @ (density - initial)) / hartree

    best = start = zero
    best_energy = 0.0
    if zero.size:
        # Finite BFGS endpoints improve a trial determinant. The two gradient
        # thresholds in hartree per radian and iteration limit set search effort.
        for tol in (1e-7, 1e-8):
            fit = minimize(objective, start, method="BFGS", options={"gtol": tol, "maxiter": 100})
            if np.isfinite(fit.x).all() and np.isfinite(fit.fun):
                start = fit.x
                if fit.fun < best_energy:
                    best, best_energy = start, fit.fun

    u = rotate(best)
    density = (u[:, :occupied] @ u[:, :occupied].T).ravel()
    # Half the derivative with respect to the shared P averages both spin Fock matrices.
    fock = (0.5 * h1 + kernel @ density).reshape(n, n)
    fock = u.T @ ((fock + fock.T) / 2) @ u
    eo, co = np.linalg.eigh(fock[:occupied, :occupied])
    ev, cv = np.linalg.eigh(fock[occupied:, occupied:])
    return u[:, :occupied] @ co, u[:, occupied:] @ cv, eo, ev


def _virtual_density(w, co, cv, eo, ev):
    """Spin-summed virtual density from first-order double-substitution amplitudes.

    All three spin pairs use the same restricted semicanonical energies.
    For like spins the ordered hole indices i,j describe each physical
    pair twice. For opposite spins each amplitude contributes once to the
    alpha density at its first virtual index and once to the beta density
    at its second virtual index.
    """
    n = len(co)
    alpha, beta = slice(0, n), slice(n, 2 * n)
    gaps = eo[:, None] - ev[None, :]
    denominators = gaps[:, None, :, None] + gaps[None, :, None, :]
    density = np.zeros((len(ev), len(ev)))
    for s, u in ((alpha, alpha), (alpha, beta), (beta, beta)):
        if s == u and (len(eo) < 2 or len(ev) < 2):
            continue
        # Coefficient of a†_(p,s) a†_(q,u) a_(r,u) a_(l,s), including
        # the signs of interchanging the creation and annihilation indices.
        integrals = (w[s, u, u, s] - w[u, s, u, s].swapaxes(0, 1)
                     - w[s, u, s, u].swapaxes(2, 3) + w[u, s, s, u].transpose(1, 0, 3, 2))
        t = np.einsum("pqrl,pa,qb,rj,li->ijab", integrals, cv, cv, co, co, optimize=True)
        t /= denominators
        first = np.einsum("ijab,ijcb->ac", t, t)
        if s == u:
            density += 0.5 * first
        else:
            density += first + np.einsum("ijba,ijbc->ac", t, t)
    return density


def _natural_virtuals(w, co, cv, eo, ev):
    """Order virtual orbitals by decreasing population in the double-excitation density."""
    if not len(ev) or not len(eo):
        return cv
    if ev[0] <= eo[-1]:
        raise ApplicabilityError("virtual natural orbitals need a positive occupied–virtual Fock gap. "
                                 "With integrals in the desired measurement basis, use "
                                 "QSCI(..., optimize_orbitals=False)")
    density = _virtual_density(w, co, cv, eo, ev)
    _, vectors = np.linalg.eigh(density)
    vectors = vectors[:, ::-1]
    pivots = np.argmax(np.abs(vectors), axis=0)
    vectors = vectors * np.sign(vectors[pivots, np.arange(len(ev))])
    return cv @ vectors


def _rotated_operator(c0, h, w, native, exact_hermitian, max_bytes):
    """Emit one coefficient per independent ladder product in native mode order."""
    p, q = np.triu_indices(len(h), 1)
    a, i = p[:, None], p[None, :]
    b, j = q[:, None], q[None, :]
    pairs = w[a, b, j, i] - w[b, a, j, i] - w[a, b, i, j] + w[b, a, i, j]
    # The input conserves both spin counts, and a common spatial rotation
    # acts within each spin. Keep those structural zeros exactly.
    spin = np.arange(len(h)) >= len(h) // 2
    pair_spin = spin[p].astype(int) + spin[q]
    pairs[pair_spin[:, None] != pair_spin[None, :]] = 0
    h[spin[:, None] != spin[None, :]] = 0
    if exact_hermitian:
        # An orthogonal change of orbitals preserves a Hermitian input.
        # Store a common rounded coefficient for both members of each adjoint pair.
        pairs = (pairs + pairs.T) / 2
        h = (h + h.T) / 2

    def terms():
        yield c0, ()
        for i, j in zip(*np.nonzero(h), strict=True):
            yield h[i, j], ((native[i], 1), (native[j], 0))
        for a, b in zip(*np.nonzero(pairs), strict=True):
            yield pairs[a, b], ((native[p[a]], 1), (native[q[a]], 1),
                                (native[q[b]], 0), (native[p[b]], 0))

    return ingest_fermion(terms(), num_modes=len(h), max_bytes=max_bytes)


def prepare_orbitals(problem, *, reference, orbital_basis=None, hartree_in_unit=None, max_bytes=None):
    """Return the Hamiltonian in relaxed occupied and natural virtual orbitals, and the spatial rotation.

    Both spins use the same orbitals. Two BFGS passes minimize the reference
    determinant energy over occupied–virtual rotations, keeping the lowest
    finite endpoint or the starting determinant. Diagonalizing the restricted
    Fock matrix within each subspace gives common semicanonical energies
    for both spins. The first-order double-substitution amplitudes give
    the spin-summed virtual density. All virtual orbitals are rotated
    into its eigenbasis in order of decreasing population. This changes
    the orbitals of the samples and keeps the entire active space.

    An exactly Hermitian input retains equal adjoint coefficients. For an
    input with nonzero skew the rotation retains its antisymmetric part,
    and the new coefficients must satisfy the supplied `hermitian_tol`.

    Args:
        problem (ActiveSpaceProblem): Restricted active space with a real
            Hamiltonian written as scalar, one-body and two-body integrals.
        reference (Sequence[int]): Occupied native mode indices of the
            initial determinant, with each spatial orbital empty or doubly
            occupied. The output uses these same indices for the relaxed
            reference.
        orbital_basis (str | None): Name of the new measured orbitals for
            associating occupation counts. By default the name identifies
            the source basis and the computed rotation.
        hartree_in_unit (float | None): Value of one hartree in the unit
            of the Problem. A hartree unit label supplies the value 1.
        max_bytes (int | None): Limit on the dense integral workspace and
            construction of the resulting operator. Default physical memory.

    Returns:
        (ActiveSpaceProblem, numpy.ndarray): Rotated problem and real
            orthogonal spatial matrix U in the supplied orbital order.
            New creators are b†_i = sum_p U[p,i] a†_p, for each spin.
            A rotated basis must be the one used to acquire its counts.

    Raises:
        ValueError: If the reference modes are invalid.
        ApplicabilityError: If the reference, integral form, orbital type,
            energy unit or occupied–virtual gap is unsuitable for the rotation.
    """
    from .method import _hartree, _reference_label

    alpha, beta = problem.alpha_modes, problem.beta_modes
    n = len(alpha)
    ref = _reference_label(problem, reference)
    occupied = [i for i in range(n) if ref & (1 << i)]
    if (problem.spin_orbitals != "restricted" or len(beta) != n
            or (ref & ((1 << n) - 1)) != ref >> n):
        raise ApplicabilityError("preparing common occupied and virtual orbitals requires a restricted, "
                                 "doubly occupied reference. For paired occupations and integrals in the desired "
                                 "measurement basis, use QSCI(..., optimize_orbitals=False). "
                                 "For unpaired occupations, use QSCI.from_preparations.")
    hartree = _hartree(problem, hartree_in_unit)
    if hartree is None or not np.isfinite(hartree) or hartree <= 0:
        raise ApplicabilityError("orbital preparation needs the positive finite value of one hartree; "
                                 "use a hartree unit label or pass hartree_in_unit")
    perm = occupied + [i for i in range(n) if not ref & (1 << i)]
    native = tuple(modes[i] for modes in (alpha, beta) for i in perm)
    c0, h, w = _ordered_integrals(problem.H.fermion_terms(), native, max_bytes)
    co, cv, eo, ev = _optimized_rotation(h, w, len(occupied), hartree)
    rotated = np.column_stack((co, _natural_virtuals(w, co, cv, eo, ev)))
    h, w, _ = rotate_integrals(h, w, block_diag(rotated, rotated), max_bytes=max_bytes)
    op = _rotated_operator(c0, h, w, native, problem._hermitian_skew == 0, max_bytes)
    order = np.argsort(perm)
    rotation = rotated[np.ix_(order, order)]
    if orbital_basis is None:
        identity = blake2b(rotation.astype("<f8", copy=False).tobytes(), digest_size=16).hexdigest()
        orbital_basis = f"{problem.orbital_basis} (relaxed and natural orbitals {identity})"
    return problem.revise(H=op, orbital_basis=orbital_basis, coordinates=None, facts=()), rotation


def exchange_windows(action, reference):
    """Return the two ordered spatial windows for single-sweep occupation exchanges.

    Each window keeps ceil(2/3 of the occupied orbitals) and ceil(2/3 of
    the virtual orbitals). On dropping an orbital, its lost weight is the
    sum of |H_xf|² for still covered transitions from the reference f that
    change its occupation. The second window first covers all orbitals omitted
    by the first, with weights restricted to transitions the first missed.
    Within the contiguous segments of the resulting path, the orbital order
    favors short distances for strongly coupled hole–particle pairs.

    Args:
        action (FermionAction): Real fermionic Hamiltonian action in the
            measurement orbitals, with the alpha spatial indices first.
        reference (int): Bit label of the doubly occupied determinant in
            those canonical indices.

    Returns:
        tuple: Two tuples of spatial orbital indices in exchange order.
            Each sweep acts on even and then odd adjacent pairs. Successive
            groups of double excitations alternate between the two sweeps.

    Raises:
        ValueError: When the reference has different alpha and beta occupations.
    """
    n = action.num_modes // 2
    f = int(reference)
    mask = (1 << n) - 1
    if f >> n != (f & mask):
        raise ValueError("exchange windows require the same occupied spatial orbitals for both spins")
    occupied = {i for i in range(n) if f & (1 << i)}
    _, labels, terms = action.connections(label_array([f], action.num_modes))
    targets, idx = np.unique(labels, return_inverse=True)
    amplitudes = np.bincount(idx.ravel(), weights=terms)
    weights = np.square(amplitudes)
    weights[targets == f] = 0
    changed = ((targets ^ f) | ((targets ^ f) >> n)) & mask
    covered = weights > 0
    windows = []
    orbitals = set(range(n))
    for _ in range(2):
        keep = orbitals.copy()
        eligible = keep if not windows else windows[0]
        active = covered.copy()
        # Both quotas apply at each step because dropping a site removes
        # transitions that may also affect the opposite occupation block.
        remaining = [len(occupied), n - len(occupied)]
        quotas = tuple((2 * size + 2) // 3 for size in remaining)
        while tuple(remaining) != quotas:
            choices = (i for i in eligible & keep if remaining[int(i not in occupied)] > quotas[int(i not in occupied)])
            drop = min(choices, key=lambda i: (weights[active & ((changed & (1 << i)) != 0)].sum(), i))
            remaining[int(drop not in occupied)] -= 1
            keep.remove(drop)
            active &= (changed & (1 << drop)) == 0
        windows.append(keep)
        covered &= ~active

    # Distribute each transition's weight over its own spin-preserving
    # hole–particle pairs. A double of like spins has no preferred pairing.
    edges = np.zeros((n, n))
    virtual = orbitals - occupied
    for target, weight in zip(targets.tolist(), weights, strict=True):
        if weight:
            for shift in (0, n):
                bits = (int(target) >> shift) & mask
                holes = [i for i in occupied if not bits & (1 << i)]
                particles = [i for i in virtual if bits & (1 << i)]
                if holes:
                    edges[np.ix_(holes, particles)] += weight / len(holes)
    a, b = windows
    groups = (sorted(a - b), sorted(a & b), sorted(b - a))
    path = [i for group in groups for i in group]
    swaps = [(path.index(i), path.index(j)) for group in groups for i, j in combinations(group, 2)]

    def cost(order):
        positions = np.argsort(order)
        return np.sum(edges * np.subtract.outer(positions, positions)**2)

    for _ in range(n):
        old_cost = cost(path)
        best_cost, best = old_cost, path
        for i, j in swaps:
            candidate = path.copy()
            candidate[i], candidate[j] = candidate[j], candidate[i]
            value = cost(candidate)
            if value < best_cost or (value == best_cost and candidate < best):
                best_cost, best = value, candidate
        if best_cost >= old_cost:
            break
        path = best
    return tuple(tuple(i for i in path if i in window) for window in windows)
