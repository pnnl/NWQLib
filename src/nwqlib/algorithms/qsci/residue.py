"""Slater–Condon matrix elements from residue arrays (Tubman et al., arXiv:1807.00821, Algorithm 5)."""

from itertools import combinations
from math import comb

import numpy as np
from scipy.sparse import csr_array

from nwqlib._limits import check_memory
from .kernels import SLAB, popcount

# Vectorize pair evaluation without making a Cartesian product for a large group.
PAIR_BLOCK = 65536


def workspace(n, modes, electrons, itemsize, entries, strings, two_body, visits=None):
    """Upper estimate of the dominant arrays when storing two directed entries per connected pair."""
    vectors = (45 * itemsize + 59) * n
    if n < 2 or not electrons or not strings:
        return vectors
    integrals = itemsize * (modes**2 + (comb(modes, 2)**2 if two_body else 0))
    records = n * max(electrons, comb(electrons, 2) if two_body else 0)
    if visits is None:
        visits = min(PAIR_BLOCK, comb(n, 2) * (max(1, electrons - 1) if two_body else 1))
    # Keys, sort indices and scratch, group boundaries, parent labels and cumulative pair counts.
    grouping = 48 * records + 8 * n * (1 + electrons)
    # Labels, orbital indices, parities, matrix elements and their indexing temporaries for a block.
    evaluation = (320 + 8 * itemsize) * visits
    return (vectors + integrals + max(128 * min(strings, SLAB), grouping + evaluation)
            + (44 + 3 * itemsize) * entries)


def _pair(i, j):
    """Index an unordered pair of distinct orbitals in the packed two-body table."""
    hi = np.maximum(i, j)
    return hi * (hi - 1) // 2 + np.minimum(i, j)


def _integrals(action, two_body):
    """Read the already antisymmetrized coefficients in the action's canonical mode order."""
    q = action.num_modes
    h = np.zeros((q, q), dtype=action.dtype)
    pairs = comb(q, 2)
    v = np.zeros((pairs, pairs), dtype=action.dtype) if two_body else None
    two, one = action._groups
    for group in ((two, one) if two_body else (one,)):
        for start in range(0, len(group.coefficients), SLAB):
            end = start + SLAB
            modes = [popcount(lower[start:end]) for _, lower in group.steps]
            if group is one:
                i, a = modes
                h[a, i] = group.coefficients[start:end]
            else:
                i, j, b, a = modes
                v[_pair(a, b), _pair(i, j)] = group.coefficients[start:end]
    return h, v


def _pairs(labels, occupied, degree, check_block):
    """Yield each unordered pair at the requested substitution distance once."""
    n = len(labels)
    keys = np.empty((comb(len(occupied), degree), n), dtype=np.uint64)
    for row, holes in enumerate(combinations(occupied, degree)):
        np.bitwise_xor(labels, holes[0], out=keys[row])
        if degree == 2:
            keys[row] ^= holes[1]
    keys = keys.ravel()
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    parents = order % n
    del order
    rows = np.arange(len(keys), dtype=np.int64)
    starts = np.zeros_like(rows)
    starts[1:] = np.where(keys[1:] != keys[:-1], rows[1:], 0)
    del keys
    np.maximum.accumulate(starts, out=starts)
    # Row j pairs with j-starts[j] preceding rows in its group. Cumulative counts
    # map a flat range of pair numbers to both parent rows without a quadratic temporary.
    ends = np.cumsum(rows - starts)
    del rows, starts
    total = int(ends[-1])
    for start in range(0, total, PAIR_BLOCK):
        size = min(PAIR_BLOCK, total - start)
        check_block(size)
        index = np.arange(start, start + size, dtype=np.int64)
        j = np.searchsorted(ends, index, side="right")
        left, right = parents[j], parents[j - (ends[j] - index)]
        if degree == 2:
            # Singles share multiple two-hole residues and have already been emitted.
            keep = np.bitwise_count(labels[left] ^ labels[right]) == 4
            left, right = left[keep], right[keep]
        if len(left):
            yield left, right, size


def _orbital(bit):
    return np.bitwise_count(bit - np.uint64(1)).astype(np.intp)


def _elements(source, target, degree, electrons, h, v):
    """Evaluate both orientations, keeping the supplied Hamiltonian's coefficient skew."""
    holes, particles = source & ~target, target & ~source
    ibit, abit = holes & -holes, particles & -particles
    i, a = _orbital(ibit), _orbital(abit)
    rest = source ^ ibit
    # Each ladder operator contributes the parity of the occupied modes below its bit.
    parity = np.bitwise_count(source & (ibit - 1))
    if degree == 1:
        parity ^= np.bitwise_count(rest & (abit - 1))
        forward, reverse = h[a, i], h[i, a]
        shared = rest
        for _ in range(electrons - 1 if v is not None else 0):
            bit = shared & -shared
            k = _orbital(bit)
            ak, ik = _pair(a, k), _pair(i, k)
            # Ordering the pairs (a,k) and (i,k) changes the sign if only one is reversed.
            same_order = (a < k) == (i < k)
            f, r = v[ak, ik], v[ik, ak]
            forward += np.where(same_order, f, -f)
            reverse += np.where(same_order, r, -r)
            shared = shared ^ bit
    else:
        jbit, bbit = holes ^ ibit, particles ^ abit
        parity ^= np.bitwise_count(rest & (jbit - 1))
        rest ^= jbit
        parity ^= np.bitwise_count(rest & (bbit - 1))
        parity ^= np.bitwise_count((rest | bbit) & (abit - 1))
        ab, ij = _pair(a, _orbital(bbit)), _pair(i, _orbital(jbit))
        forward, reverse = v[ab, ij], v[ij, ab]
    odd = (parity & 1).astype(bool)
    return np.where(odd, -forward, forward), np.where(odd, -reverse, reverse)


def offdiagonal(action, labels, electrons, itemsize, max_bytes):
    """Build CSR on a fixed measured set using only its single and double substitutions."""
    n, q = len(labels), action.num_modes
    if not action.integral_form or q > 64:
        raise ValueError("QSCI residue assembly needs normal-ordered one- and two-body integrals on at most 64 modes")

    strings = action.num_strings
    two_body = electrons >= 2 and bool(len(action._groups[0].coefficients))
    entries = 0

    def check(visits):
        check_memory(workspace(n, q, electrons, itemsize, entries, strings, two_body, visits), max_bytes,
                     "QSCI measured-space residue assembly")

    check(0)
    labels = np.asarray(labels, dtype=np.uint64)
    if np.any(np.bitwise_count(labels) != electrons) or (n and int(labels[-1]).bit_length() > q):
        raise ValueError("QSCI residue assembly needs determinants of the specified electron number and mode width")
    if n < 2 or not electrons or not strings:
        return csr_array((n, n), dtype=action.dtype)
    h, v = _integrals(action, two_body)
    remaining = labels.copy()
    occupied = np.empty((electrons, n), dtype=np.uint64)
    for bit in occupied:
        np.bitwise_and(remaining, -remaining, out=bit)
        remaining ^= bit
    del remaining
    rows, cols, values = [], [], []
    for degree in range(1, 3 if two_body else 2):
        for left, right, size in _pairs(labels, occupied, degree, check):
            forward, reverse = _elements(labels[left], labels[right], degree, electrons, h, v)
            for targets, sources, elements in ((right, left, forward), (left, right, reverse)):
                keep = elements != 0
                count = int(np.count_nonzero(keep))
                if count:
                    entries += count
                    check(size)
                    rows.append(targets[keep])
                    cols.append(sources[keep])
                    values.append(elements[keep])
    if not entries:
        return csr_array((n, n), dtype=action.dtype)
    return csr_array((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
