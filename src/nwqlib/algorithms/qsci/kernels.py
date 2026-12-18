"""Determinant-space kernels of selected-configuration interaction: the ordered fermionic action, ACI ranking and projected diagonalization.

A determinant is a label integer in the canonical blocked order. Bit k (value
``2**k``) is alpha orbital k for ``k < m`` and beta orbital ``k - m`` for
``m <= k < 2m``, each spin in the declared within-spin orbital order. The
determinant is the ascending product of occupied creation operators in that
bit order applied to the vacuum, so a ladder operator on bit p carries the
sign ``(-1)**popcount(x & (2**p - 1))``. Labels are ``numpy.uint64`` arrays up
to 64 modes. Wider bases use object arrays of nonnegative Python ints, which
every operation here accepts unchanged.

The Hamiltonian is a scalar plus ordered ladder strings, the rightmost
operator acting first. Relabeling every ladder operator from its native mode
to its canonical bit, in the written operator order, gives the same abstract
operator, so energies, rankings and residual magnitudes do not depend on the
native mode order. Only amplitudes change by the sign of reordering the
occupied creation operators, which `native_phase` returns.

The selected-space energy is the lowest eigenvalue of ``B^dagger H B`` on the
orthonormal determinant columns B of a finite set S. A larger set containing S
cannot raise it, so a nested selection gives a nonincreasing sequence of
variational upper bounds to the sector ground energy (Kanno et al.,
arXiv:2302.11320v1, Sec. II.B). Counts select the space. A Ritz energy
carries neither a sampling confidence interval for the ground energy nor a
bound on the correlation that the space misses.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
from math import comb

import numpy as np
import scipy.linalg
import scipy.sparse

from nwqlib._limits import check_memory, memory_limit
from nwqlib._validation import integer

# Sources processed together by one connection pass. The order in which the
# contributions of a pass reach a matrix entry or a residual is part of the
# numerical result, so the tile size is a fixed recipe, not a capacity knob.
TILE = 48
# Labels per block of the dense diagonal formula.
DIAGONAL_CHUNK = 4096
# Written strings per slab of the bounded passes that build the action: the
# integral-form test, the canonical quartets and the antisymmetrized
# coefficients. No result depends on the slab, which only bounds workspace.
SLAB = 4096
# Coarse bytes per element of one connection pass: the uint64 working label,
# its masked copies, popcounts, validity and sign flags.
_PASS_BYTES = 40
# Object arrays of Python ints hold a pointer and an int object per element.
_WIDE_PASS_BYTES = 160


def _pass_bytes(sources, width, num_modes):
    """Coarse bytes of one connection pass over ``sources`` determinants and ``width`` strings of one pattern.

    A stage passes at most `TILE` sources at a time, so its callers charge
    ``min(TILE, sources)``: a stage with fewer sources never holds a full
    tile, and the passes and their summation order are the same either way.
    """
    return sources * width * (_WIDE_PASS_BYTES if wide(num_modes) else _PASS_BYTES)


def _label_bytes(num_modes):
    """Bytes of one stored label or bit mask: a uint64, or for wide bases a pointer and a Python int of ``num_modes`` bits.

    A CPython int is a 24-byte header plus 4 bytes per 30-bit digit; the
    allocator's rounding is not counted.
    """
    return 8 + 24 + 4 * -(-num_modes // 30) if wide(num_modes) else 8


def _complex(table):
    """Return whether any coefficient of the table has a nonzero imaginary part."""
    return bool(np.any(np.asarray(table.coefficients).imag))


def _integral_form(table):
    """Return whether every string is ``()``, ``(p^ q)`` or ``(p^ q^ r s)``, testing `SLAB` strings at a time."""
    offsets, actions = np.asarray(table.offsets), np.asarray(table.actions)
    for start in range(0, len(offsets) - 1, SLAB):
        bounds = offsets[start:start + SLAB + 1]
        lengths, firsts = np.diff(bounds), bounds[:-1]
        if not np.all((lengths == 0) | (lengths == 2) | (lengths == 4)):
            return False
        for length, pattern in ((2, (1, 0)), (4, (1, 1, 0, 0))):
            selected = firsts[lengths == length]
            if not all(np.all(actions[selected + j] == a) for j, a in enumerate(pattern)):
                return False
    return True


def action_bytes(table):
    """Return the bytes `fermion_action` charges for building the action of a table, before any table-sized array.

    With M written strings, P written ladder operators, q modes, s = 8 or 16
    bytes per real or complex coefficient and e bytes per stored bit mask
    (`_label_bytes`), the construction runs in phases whose arrays coexist
    as follows; every count of distinct keys, canonical strings and applied
    strings is at most M, and a slab holds at most ``min(SLAB, M)`` entries.

    Integral form (the K applied strings are canonical quartets and one-body
    pairs):

    - written sums: the string lengths, a start index, a key, two gathers,
      then a sorted copy, the distinct keys, an inverse index, the
      coefficients and their sums, ``33 + 2s`` per string;
    - a slab of written two-body keys or of canonical quartets: four modes
      and either the canonical key or the four lookups of the
      antisymmetrized coefficient, at most ``81 + 4s`` per entry;
    - the two-body group: the canonical keys, their coefficients, the keep
      mask, the operator masks ``8e`` and one decoded mode with its copy,
      ``17 + s + 8e`` per applied string;
    - the diagonal interaction: two index grids, one key, two lookups and
      the matrix, ``33 + 3s`` per entry of ``q**2``.

    Written form (every other table; the K applied strings are the written
    ones): the lengths, row, inverse and member indices, the keep mask and
    two copies of the coefficients, ``41 + 2s`` per string, plus per operator
    the modes, their gathered copy and the masks of the string and of its
    diagonal copy, ``16 + 4e``.

    The charge adds, for each size (M, P, ``q**2`` and the slab), a
    per-entry figure at least the largest of any phase, so it bounds every
    phase without claiming a process total. The integral form is charged
    ``max(17 + s + 8e, 49 + 4s)`` per string and both forms ``81 + 4s`` per
    slab entry. Python objects of fixed size are not counted
    (`nwqlib._limits.check_memory`). Tables that write each two-body
    integral in several orderings apply fewer strings than they write, and
    are charged up to about twice their peak. A caller can apply the same
    check before any acquisition.
    """
    strings, operators, q = len(table.coefficients), len(table.modes), int(table.num_modes)
    s, e = 16 if _complex(table) else 8, _label_bytes(q)
    slab = (81 + 4 * s) * min(SLAB, strings)
    if _integral_form(table):
        # shortcut: 49 + 4s per string and 81 + 4s per slab entry exceed the integral-form phases above; lower
        # them to those phases' figures if this charge refuses tables that would fit.
        return max(17 + s + 8 * e, 49 + 4 * s) * strings + (33 + 3 * s) * q * q + slab
    return (41 + 2 * s) * strings + (16 + 4 * e) * operators + slab


def reference_projection_bytes(table):
    """Return an upper bound on the bytes of projecting the reference alone, from the written table.

    The one-source pass applies at most the M written strings (the canonical
    integral form and the pattern groups never hold more), plus the 1x1
    matrix and its copies. This is the first mandatory stage of every
    reduction; later stages depend on the counts.
    """
    return 3 * (16 if _complex(table) else 8) + _pass_bytes(1, len(table.coefficients), int(table.num_modes))


def wide(num_modes):
    """Return whether labels of ``num_modes`` bits need Python ints instead of uint64."""
    return num_modes > 64


def label_array(values, num_modes):
    """Return ``values`` as a label array: uint64 up to 64 modes, else an object array of Python ints."""
    if wide(num_modes):
        return np.array([int(v) for v in np.asarray(values, dtype=object).ravel()], dtype=object)
    return np.asarray(values, dtype=np.uint64).ravel()


def popcount(labels):
    """Return the number of set bits of each label as int64."""
    if labels.dtype == object:
        return np.array([int(v).bit_count() for v in labels.ravel()], dtype=np.int64).reshape(labels.shape)
    return np.bitwise_count(labels).astype(np.int64)


def _bits(modes, num_modes):
    """Return ``2**mode`` for each mode, in the label representation of ``num_modes``."""
    modes = np.asarray(modes, dtype=np.int64)
    if wide(num_modes):
        return np.array([1 << int(p) for p in modes.ravel()], dtype=object).reshape(modes.shape)
    return np.left_shift(np.uint64(1), modes.astype(np.uint64))


def label_words(labels, num_modes):
    """Return labels as ``(n, W)`` uint64 words, ``W = max(1, ceil(num_modes/64))``, word 0 least significant.

    This is the packed outcome layout of `nwqlib.execution`, used to store
    labels of any width as numbers.
    """
    words = max(1, -(-num_modes // 64))
    if not wide(num_modes):
        return np.asarray(labels, dtype=np.uint64).reshape(-1, 1)
    mask = (1 << 64) - 1
    return np.array([[(int(v) >> (64 * w)) & mask for w in range(words)] for v in labels],
                    dtype=np.uint64).reshape(-1, words)


def labels_from_words(words, num_modes):
    """Return the label array of ``(n, W)`` uint64 words stored by `label_words`."""
    words = np.asarray(words, dtype=np.uint64)
    if not wide(num_modes):
        return words.reshape(-1).copy()
    return np.array([sum(int(row[w]) << (64 * w) for w in range(words.shape[1])) for row in words], dtype=object)


def canonical_labels(packed, canonical_bit_of_word_bit, num_modes):
    """Return canonical labels of recorded outcomes given as packed words.

    ``packed`` is the ``(entries, W)`` uint64 layout of
    `ObservationChunk.packed_indices` (word 0 least significant).
    ``canonical_bit_of_word_bit[j]`` is the canonical bit that outcome bit j
    reads. Outcome bits not listed are ignored. The map is applied once,
    bit by bit, so no Fock-space array is formed.
    """
    packed = np.asarray(packed, dtype=np.uint64)
    if packed.ndim == 1:
        packed = packed.reshape(-1, 1)
    out = np.zeros(len(packed), dtype=object if wide(num_modes) else np.uint64)
    for j, k in enumerate(canonical_bit_of_word_bit):
        bit = (packed[:, j // 64] >> np.uint64(j % 64)) & np.uint64(1)
        if wide(num_modes):
            out = out | (bit.astype(object) << int(k))
        else:
            out |= bit << np.uint64(k)
    return out


def pool_outcomes(labels, counts):
    """Return ``(distinct labels ascending, summed counts)`` of outcome labels with positive multiplicities.

    Zero counts carry no evidence and are dropped. Negative counts are not
    counts and are refused.
    """
    counts = np.asarray(counts, dtype=np.int64)
    if len(counts) != len(labels):
        raise ValueError("labels and counts must have the same length")
    if np.any(counts < 0):
        raise ValueError("outcome counts must be nonnegative")
    keep = counts > 0
    distinct, inverse = np.unique(labels[keep], return_inverse=True)
    summed = np.zeros(len(distinct), dtype=np.int64)
    np.add.at(summed, inverse.ravel(), counts[keep])
    return distinct, summed


def native_phase(labels, alpha_modes, beta_modes):
    """Return the int8 sign that converts canonical-phase amplitudes to the native ascending-mode phase.

    The canonical determinant orders its occupied creation operators by
    canonical bit; the native one orders them by native mode. They differ by
    the parity of the inversions among the occupied native modes listed in
    canonical-bit order, so ``c_native = sign * c_canonical``.
    """
    modes = list(alpha_modes) + list(beta_modes)
    num_modes = len(modes)
    parity = np.zeros(len(labels), dtype=np.int64)
    one = _bits([0], num_modes)[0]
    for k, native in enumerate(modes):
        later = [l for l in range(k + 1, num_modes) if modes[l] < native]
        if not later:
            continue
        mask = sum(1 << l for l in later)
        occupied = ((labels >> k) & one) != 0
        parity += occupied * popcount(labels & (np.uint64(mask) if not wide(num_modes) else mask))
    return np.where(parity % 2, -1, 1).astype(np.int8)


def _excitation_counts(m, n_alpha, n_beta):
    """Numbers of distinct spin-preserving single and double substitutions from one determinant."""
    ua, ub = m - n_alpha, m - n_beta
    singles = n_alpha * ua + n_beta * ub
    doubles = comb(n_alpha, 2) * comb(ua, 2) + comb(n_beta, 2) * comb(ub, 2) + n_alpha * ua * n_beta * ub
    return singles, doubles


def _source_contributions(m, n_alpha, n_beta, others):
    """Return the most off-diagonal contributions an integral-form action gives from one determinant to ``others`` others of its sector.

    The action applies each distinct one-body pair ``a+_p a_q`` and each
    distinct canonical quartet ``a+_p a+_q a_r a_s``, ``p < q`` and
    ``r > s``, at most once to a source x (`fermion_action`), and a nonzero
    application gives ``x - {q} + {p}`` or ``x - {r, s} + {p, q}``. With
    ``Na`` alpha and ``Nb`` beta electrons, ``N = Na + Nb`` and
    ``ua = m - Na``, ``ub = m - Nb`` empty orbitals, a determinant y of the
    same populations other than x is reached only as

    - a single, one electron moved from i to a within its spin, of which
      there are ``T1 = Na ua + Nb ub``. Only the pair ``(a, i)`` and the
      quartets ``{p, q} = {a, k}``, ``{r, s} = {i, k}`` with an occupied
      spectator ``k != i`` reach it, at most ``1 + (N - 1) = N``
      contributions;
    - a double, ``x - y`` and ``y - x`` of two orbitals each, of which there
      are ``T2 = C(Na,2) C(ua,2) + C(Nb,2) C(ub,2) + Na ua Nb ub``. Only the
      quartet ``{p, q} = y - x``, ``{r, s} = x - y`` reaches it, at most one
      contribution.

    Pairs ``p = q`` and quartets ``{p, q} = {r, s}`` return x itself, which
    the correction does not store, and a string that changes the
    populations reaches no determinant of the sector, whatever its
    coefficient. Among at most ``others`` targets, s singles and d doubles
    give at most ``N s + d``, largest for ``s = min(T1, others)`` and
    ``d = min(T2, others - s)``, which is ``N T1 + T2`` when
    ``others >= T1 + T2``. It counts contributions, not distinct targets,
    because a single can receive N of them.
    """
    singles, doubles = _excitation_counts(m, n_alpha, n_beta)
    singles = min(singles, others)
    return (n_alpha + n_beta) * singles + min(doubles, others - singles)


def _residue_pairs(residues):
    """Count unordered pairs of equal keys, including runs crossing a block boundary."""
    keys = residues.ravel()
    keys.sort()
    pairs, previous, run_length = 0, None, 0
    for start in range(0, len(keys), SLAB):
        part = keys[start:start + SLAB]
        lengths = np.diff(np.r_[0, np.flatnonzero(part[1:] != part[:-1]) + 1, len(part)])
        pairs += int(lengths @ (lengths - 1)) // 2
        shared = run_length if previous == part[0] else 0
        pairs += shared * int(lengths[0])
        run_length = int(lengths[-1]) + (shared if len(lengths) == 1 else 0)
        previous = part[-1]
    return pairs


def _measured_entries(labels, populations, num_modes, width, allowance, ceiling, *, distinct=False):
    """Bound directed raw contributions or distinct connections among known sector labels."""
    n = len(labels)
    na, nb = populations
    electrons = na + nb
    if n <= 1 or electrons == 0:
        return 0
    if electrons == 1:
        return min(ceiling, n * (n - 1))
    pair_counts = (comb(na, 2), na * nb, comb(nb, 2))
    dtype = np.dtype(np.uint32 if num_modes <= 32 else np.uint64)
    # Occupied bits, two work vectors, the larger residue array and the run lengths in one sorted block.
    rows = max(electrons, *pair_counts)
    scratch = dtype.itemsize * n * (electrons + rows + 4) + 64 * min(SLAB, n * rows)
    if wide(num_modes) or (electrons + sum(pair_counts)) * (n * rows).bit_length() > width or scratch > allowance:
        return ceiling
    labels = labels.astype(dtype, copy=False)
    occupied = np.empty((electrons, n), dtype=dtype)
    remaining = labels.copy()
    for row in occupied:
        row[:] = remaining & -remaining
        remaining ^= row
    one_deletion = _residue_pairs(labels ^ occupied)
    # Removing two alpha, one of each, or two beta electrons produces disjoint residue sets.
    alpha, beta = range(na), range(na, electrons)
    groups = (combinations(alpha, 2), product(alpha, beta), combinations(beta, 2))
    two_deletions = 0
    residues = np.empty((max(pair_counts), n), dtype=dtype)
    for count, pairs in zip(pair_counts, groups, strict=True):
        for index, (i, j) in enumerate(pairs):
            residues[index] = labels ^ occupied[i] ^ occupied[j]
        two_deletions += _residue_pairs(residues[:count])
    # A single substitution has one one-hole match and N-1 two-hole matches.
    pairs = one_deletion + two_deletions
    if distinct:
        pairs -= (electrons - 1) * one_deletion
    return min(ceiling, 2 * pairs)


def _projection_bytes(r, itemsize, width, num_modes):
    """Bytes checked by the projection of r determinants: the matrix, eigh's copy, the Hermiticity difference and the residual product, plus one pass."""
    return 3 * itemsize * r * r + _pass_bytes(min(TILE, r), width, num_modes)


def _accumulator_bytes(targets, itemsize, sources, width, num_modes):
    """Bytes checked by a residual pass over ``sources`` determinants whose accumulator grows to ``targets`` residuals.

    Growing the sorted accumulator holds its old labels and residuals, the
    merged ones and the index of the old labels in the merged ones, at most
    ``2 (itemsize + e) + 8`` bytes per target with e the label bytes.
    """
    return ((2 * (itemsize + _label_bytes(num_modes)) + 8) * targets
            + _pass_bytes(min(TILE, sources), width, num_modes))


def _diagonal_bytes(count, itemsize, num_modes, *, pairs=True, written=None):
    """Bytes `FermionAction.diagonal` holds beyond its float64 result for ``count`` labels.

    Integral form, one block of ``min(DIAGONAL_CHUNK, count)`` labels (no
    block when both products vanish): the float64 occupations, 8 bytes per
    label and mode, their complex copy when a complex product casts them
    (16), the pair product with the interaction matrix when it is nonzero
    (itemsize), one shifted label column with its parity bits (e + 8) and
    three row values. Written form, ``written = (strings, width)`` for the
    diagonal strings and their largest group: one tile of
    ``min(TILE, count)`` labels holds each contribution's row, label and
    value before and after concatenation, ``2 (8 + e + itemsize)`` per label
    and string, the tile's totals and one connection pass.
    """
    e = _label_bytes(num_modes)
    if written is None:
        per_mode = 8 + (16 if itemsize == 16 else 0) + (itemsize if pairs else 0)
        return min(DIAGONAL_CHUNK, count) * (num_modes * per_mode + e + 8 + 3 * itemsize)
    strings, width = written
    rows = min(TILE, count)
    return rows * (2 * strings * (8 + e + itemsize) + itemsize) + _pass_bytes(rows, width, num_modes)


def _ranking_bytes(targets, itemsize, num_modes):
    """Bytes held while ranking ``targets`` scored labels, beyond the diagonal workspace.

    The labels and residuals, the diagonal and its difference from E, |r|,
    the root and the gain, and four temporaries over the nonnegative part of
    `two_state_gain`, ``e + itemsize + 65`` per target.
    """
    return (_label_bytes(num_modes) + itemsize + 65) * targets


def _connection_bytes(n, entries, itemsize, width, num_modes):
    """Tile, two copies of the int64 indices and values, and CSR assembly.

    The sparse conversion adds two int32 coordinates, one int32 index and
    another value, giving 2 (16 + itemsize) + 12 + itemsize bytes per entry.
    """
    return (44 + 3 * itemsize) * entries + _pass_bytes(min(TILE, n), width, num_modes)


def _measured_space_bytes(n, entries, itemsize, width, num_modes, diagonal=0):
    """Bytes checked by the measured-space correction on n labels with ``entries`` stored off-diagonal contributions.

    Per label: the 13 directions and 13 images, a conjugate copy of the
    directions, five work vectors and one product, ``45 itemsize``, and the
    label, the float64 diagonal, the int64 ranks, three float64 work vectors,
    one temporary and three masks, ``e + 51``. Then the larger of the
    ``diagonal`` workspace (`_diagonal_bytes`) and the connections assembled
    after it (`_connection_bytes`).
    """
    return ((45 * itemsize + 51 + _label_bytes(num_modes)) * n
            + max(diagonal, _connection_bytes(n, entries, itemsize, width, num_modes)))


def stage_bytes(table, *, dimension, eligible=None, populations=None, measured_space=False, measured_labels=None,
                max_bytes=None, assembly="strings"):
    """Bound the largest workspace checked by nested selection and measured-space correction.

    ``dimension`` is the largest projected dimension the reduction can reach
    (at most the largest cap, the sector dimension and the eligible size
    including the reference); ``eligible`` the number of admitted labels
    when known, and ``populations`` the alpha and beta electron numbers
    of every admitted label. The written string count M bounds the strings
    of every pattern group and the contributions of one source, so each
    figure is at least what the corresponding stage charges: the projection
    at ``dimension``, a residual pass whose distinct targets are at most
    ``min(eligible, dimension M)`` and the ranking of those targets with
    their diagonal entries, and with ``measured_space`` the correction over
    ``eligible`` labels. Each label stores at most M contributions, and
    for an integral-form table at most `_source_contributions` toward the
    other ``eligible - 1``. The diagonal figures assume nonzero one-body
    and pair terms. A frontier can stop earlier, a cap need not be reached
    and most connections can fall outside the admitted labels, so the
    figure is a ceiling for display, not an expected allocation. When the
    measured labels are known, their common one- and two-electron residues
    bound the stored contributions as derived in the QSCI guide.
    """
    width, num_modes = len(table.coefficients), int(table.num_modes)
    itemsize = 16 if _complex(table) else 8
    written = None if _integral_form(table) else (width, width)
    targets = dimension * width if eligible is None else min(eligible, dimension * width)
    figures = [_projection_bytes(dimension, itemsize, width, num_modes),
               _accumulator_bytes(targets, itemsize, dimension, width, num_modes),
               _ranking_bytes(targets, itemsize, num_modes) + _diagonal_bytes(targets, itemsize, num_modes, written=written)]
    if measured_space:
        if eligible is None or populations is None:
            raise ValueError("the measured-space forecast needs the eligible size and the populations")
        per_source = width
        if written is None:
            per_source = min(width, _source_contributions(num_modes // 2, *populations, eligible - 1))
        entries = eligible * per_source
        diagonal = _diagonal_bytes(eligible, itemsize, num_modes, written=written)
        coarse = _measured_space_bytes(eligible, entries, itemsize, width, num_modes, diagonal)
        if measured_labels is not None and written is None and coarse > max(figures):
            allowance = min(_pass_bytes(min(TILE, eligible), width, num_modes),
                            _measured_space_bytes(eligible, 0, itemsize, 0, num_modes))
            if max_bytes is not None:
                allowance = min(max_bytes, allowance)
            entries = _measured_entries(measured_labels, populations, num_modes, width, allowance, entries,
                                        distinct=assembly == "residue")
        if assembly == "residue":
            from . import residue
            neighbors = sum(_excitation_counts(num_modes // 2, *populations))
            entries = min(entries, eligible * min(eligible - 1, neighbors))
            figures.append(_measured_space_bytes(eligible, 0, itemsize, 0, num_modes, diagonal))
            electrons = sum(populations)
            offsets = np.asarray(table.offsets)
            two_body = electrons >= 2 and any(np.any(np.diff(offsets[i:i + SLAB + 1]) == 4)
                                               for i in range(0, width, SLAB))
            figures.append(residue.workspace(eligible, num_modes, electrons, itemsize, entries, width, two_body))
        elif assembly == "strings":
            figures.append(_measured_space_bytes(eligible, entries, itemsize, width, num_modes, diagonal))
        else:
            raise ValueError('assembly must be "residue" or "strings"')
    return max(figures)


def two_state_gain(delta, magnitude):
    """Return the ACI two-state energy lowering ``g = (hypot(delta, 2|r|) - delta)/2`` for each candidate.

    In the basis of the normalized Ritz vector and one outside determinant x,
    the shifted 2x2 matrix has diagonal ``(0, delta)`` with
    ``delta = H_xx - E`` and off-diagonal ``r_x = sum_j H_xj c_j``. Its lower
    eigenvalue is ``-g``. For ``delta >= 0`` the conjugate form
    ``2|r|**2/(hypot(delta, 2|r|) + delta)`` avoids cancellation; for
    ``delta < 0`` the direct form has none (Schriber and Evangelista,
    arXiv:1603.08063v1, Eqs. 4-5). The values rank candidates and are not
    additive energy predictions.
    """
    root = np.hypot(delta, 2 * magnitude)
    gain = (root - delta) / 2
    positive = delta >= 0
    gain[positive] = 2 * magnitude[positive] ** 2 / (root[positive] + delta[positive])
    return gain


def lowest(matrix, *, diagonal_minima=None):
    """Return the lowest eigenpair of a projected matrix and its numerical diagnostics.

    ``scipy.linalg.eigh`` reads the lower triangle, ``matrix[target, source]``
    with target at or after source. The diagnostics use the full matrix, so an
    asymmetric projection shows up in the residual instead of being hidden by
    the solver. When the initial projection is diagonal, ``diagonal_minima``
    can mark its lowest entries to report their normalized equal superposition.
    """
    if diagonal_minima is None:
        energy, vector = scipy.linalg.eigh(matrix, subset_by_index=[0, 0])
        energy, c = float(energy[0]), vector[:, 0]
    else:
        energy = float(matrix.diagonal().real.min())
        c = diagonal_minima.astype(matrix.dtype)
        c /= np.linalg.norm(c)
    diagnostics = {
        "hermiticity_error": float(np.max(np.abs(matrix - matrix.conj().T))),
        "normalization_error": abs(float(np.linalg.norm(c)) - 1.0),
        "residual_norm": float(np.linalg.norm(matrix @ c - energy * c)),
    }
    return energy, c, diagnostics


def _positions(sorted_labels, x):
    """Return the insertion index of each x in ``sorted_labels`` and whether x is present there."""
    if len(sorted_labels) == 0:
        return np.zeros(len(x), dtype=np.int64), np.zeros(len(x), dtype=bool)
    idx = np.searchsorted(sorted_labels, x).clip(max=len(sorted_labels) - 1)
    return idx, sorted_labels[idx] == x


class _Group:
    """Ladder strings sharing one creation/annihilation pattern, kept in their original order.

    ``steps`` lists ``(bit, lower-bit mask)`` per operator in the order the
    operators act, rightmost written operator first, and ``creates`` whether
    each one creates.
    """

    __slots__ = ("coefficients", "steps", "creates")

    def __init__(self, coefficients, modes_in_action_order, creates, num_modes):
        self.coefficients = coefficients
        bits = [_bits(modes, num_modes) for modes in modes_in_action_order]
        self.steps = [(bit, bit - (1 if wide(num_modes) else np.uint64(1))) for bit in bits]
        self.creates = tuple(creates)


class FermionAction:
    """The ordered fermionic Hamiltonian acting on canonical determinant labels.

    Build it with `fermion_action`. ``connections`` returns every nonzero term
    contribution ``<target|H - c0|source>`` and ``diagonal`` the diagonal
    entries ``H_xx``. An integral-form input (only ``()``, ``(p^ q)`` and
    ``(p^ q^ r s)`` strings) is applied as its canonical antisymmetrized
    strings; any other input applies its written strings directly. Both
    representations store only the represented terms.
    """

    coalesced_connections = False

    def __init__(self, *, num_modes, constant, dtype, groups, integral_form, diagonal_h=None,
                 interaction=None, diagonal_groups=None):
        self.num_modes = num_modes
        self.m = num_modes // 2
        self.constant = constant
        self.dtype = dtype
        self.integral_form = integral_form
        self._groups = groups
        self._diagonal_h = diagonal_h
        self._interaction = interaction
        self._diagonal_groups = diagonal_groups
        # Whether the dense diagonal formula has a nonzero one-body or pair
        # term; a vanishing term contributes exactly +0.0 and is skipped.
        self._pairs = integral_form and bool(np.any(interaction))
        self._occupations = self._pairs or (integral_form and bool(np.any(diagonal_h)))

    @property
    def num_strings(self):
        """Number of ladder strings applied to each source, the K of the raw work ``R K`` per connection pass."""
        return sum(len(g.coefficients) for g in self._groups)

    @property
    def largest_group(self):
        """Strings of the largest pattern group, which sets the width of one connection pass."""
        return max((len(g.coefficients) for g in self._groups), default=0)

    def connections(self, sources):
        """Return ``(rows, targets, values)`` of every nonzero ``<target|H - c0|source>`` contribution.

        Sources are processed `TILE` at a time. Within a pass the groups
        follow their stored order and contributions are row-major in
        (source, string). Each string applies its operators right to left. An
        annihilator on an empty bit or a creator on an occupied bit gives
        zero; otherwise the operator flips the bit and adds the popcount of
        the lower bits to the sign. A value is the string coefficient times
        that sign, exactly, so no arithmetic beyond a sign enters here.
        """
        return _apply(self._groups, sources, self.dtype)

    def adjoint_connections(self, sources):
        """Apply the adjoint ladder strings to sources, excluding the scalar."""
        return _apply(self._groups, sources, self.dtype, adjoint=True)

    def diagonal(self, labels):
        """Return the diagonal entries ``H_xx`` as float64.

        The integral form evaluates
        ``c0 + sum_p h_pp n_p + sum_pq (w_pqqp - w_pqpq) n_p n_q`` from the
        written integral coefficients as ``c0 + n @ h_diag + sum((n @ W) * n)``
        on the float64 occupations n of blocks of `DIAGONAL_CHUNK` labels,
        filled one mode at a time. Only strings with ``{p, q} = {r, s}``
        preserve a determinant, and ``a+_p a+_q a_q a_p = n_p n_q`` while
        ``a+_p a+_q a_p a_q = -n_p n_q`` for ``p != q``. The coefficient sums
        are never -0.0, so a vanishing W adds exactly +0.0 and a vanishing
        h_diag and W leave ``(c0 + 0) + 0``; those products are skipped. The
        written-string form sums, per label in string order, the strings that
        flip every mode an even number of times, `TILE` labels at a time. For
        a Hermitian H the imaginary part is roundoff and is discarded.
        `_diagonal_workspace` gives the bytes either form holds.
        """
        out = np.empty(len(labels))
        if self.integral_form and not self._occupations:
            zero = self.dtype.type(0)
            out[:] = (self.constant + zero + zero).real
            return out
        size = DIAGONAL_CHUNK if self.integral_form else TILE
        for start in range(0, len(labels), size):
            block = labels[start:start + size]
            out[start:start + len(block)] = (self._dense_diagonal(block) if self.integral_form
                                             else self._written_diagonal(block)).real
        return out

    def _dense_diagonal(self, block):
        """Return ``c0 + n @ h_diag + sum((n @ W) * n)`` for one block; its arrays are freed on return."""
        occupied = np.empty((len(block), self.num_modes))
        narrow = not wide(self.num_modes)
        for k in range(self.num_modes):
            occupied[:, k] = (block >> (np.uint64(k) if narrow else k)) & 1
        value = self.constant + occupied @ self._diagonal_h
        if self._pairs:
            pairs = occupied @ self._interaction
            pairs *= occupied
            value += np.sum(pairs, axis=1)
        else:
            value += self.dtype.type(0)
        return value

    def _written_diagonal(self, block):
        """Return the constant plus each label's diagonal strings for one tile; its arrays are freed on return."""
        total = np.full(len(block), self.constant, dtype=self.dtype)
        rows, _, values = _apply(self._diagonal_groups, block, self.dtype)
        np.add.at(total, rows, values)
        return total

    def _diagonal_workspace(self, count):
        """Return the bytes `diagonal` holds beyond its result for ``count`` labels (`_diagonal_bytes`)."""
        itemsize = np.dtype(self.dtype).itemsize
        if self.integral_form:
            return _diagonal_bytes(count if self._occupations else 0, itemsize, self.num_modes, pairs=self._pairs)
        sizes = [len(g.coefficients) for g in self._diagonal_groups]
        return _diagonal_bytes(count, itemsize, self.num_modes, written=(sum(sizes), max(sizes, default=0)))


def _apply(groups, sources, dtype, *, adjoint=False):
    """Apply each group of ladder strings to the sources, one `TILE` of sources per pass (see `FermionAction.connections`)."""
    rows, targets, values = [], [], []
    is_wide = sources.dtype == object
    for start in range(0, len(sources), TILE):
        b = sources[start:start + TILE, None]
        for group in groups:
            k = len(group.coefficients)
            if k == 0:
                continue
            cur = np.broadcast_to(b, (b.shape[0], k))
            ok = np.ones(cur.shape, bool)
            sign = np.zeros(cur.shape, np.int64 if is_wide else np.uint8)
            steps = zip(group.steps, group.creates, strict=True)
            if adjoint:
                steps = zip(reversed(group.steps), (not c for c in reversed(group.creates)), strict=True)
            for (bit, low), create in steps:
                occupied = (cur & bit) != 0
                ok &= ~occupied if create else occupied
                sign += popcount(cur & low) if is_wide else np.bitwise_count(cur & low)
                cur = cur ^ bit
            i, j = np.nonzero(ok)
            rows.append(i + start)
            targets.append(cur[i, j])
            values.append(group.coefficients[j] * (1.0 - 2.0 * (sign[i, j] & 1)))
            if adjoint:
                np.conjugate(values[-1], out=values[-1])
    if not rows:
        return np.empty(0, np.int64), sources[:0].copy(), np.empty(0, dtype)
    return np.concatenate(rows), np.concatenate(targets), np.concatenate(values)


def fermion_action(table, *, alpha_modes, beta_modes, max_bytes=None):
    """Return the `FermionAction` of an ordered fermionic table on canonical labels.

    ``alpha_modes`` and ``beta_modes`` list the native modes of the alpha and
    beta orbitals in within-spin orbital order. They must have equal length m
    and together list every mode of the table once. Native mode
    ``alpha_modes[k]`` becomes canonical bit k and ``beta_modes[k]`` bit
    ``m + k``.

    Integral form. When every string is ``()``, ``(p^ q)`` or
    ``(p^ q^ r s)``, the operator is ``c0 + sum h_pq a+_p a_q +
    sum w_pqrs a+_p a+_q a_r a_s`` with coefficients summed in written order.
    Since ``a+_p a+_q a_r a_s`` changes sign under ``p <-> q`` and under
    ``r <-> s``, it equals the canonical string ``p < q, r > s`` with
    coefficient ``w_pqrs - w_qprs - w_pqsr + w_qpsr``, evaluated left to right.
    Only the canonical strings with a nonzero coefficient are applied, in
    ascending ``(p, q, r, s)`` order, followed by the nonzero one-body strings
    in ascending ``(p, q)``. A table that already holds only canonical
    strings keeps its coefficients exactly, because the three other terms
    are zero. Storage is proportional to the written strings plus the
    ``(2m)**2`` diagonal interaction matrix.

    Any other table applies its written strings directly, grouped by
    creation/annihilation pattern in first-appearance order. A
    non-normal-ordered string such as ``a_p a+_p`` is applied as written.

    The action assumes a sector-conserving operator, the premise of the
    Problem that owns the table. Coefficients with an exactly zero imaginary
    part are applied in float64, otherwise in complex128. `action_bytes` is
    checked against ``max_bytes`` before any table-sized array exists.

    Raises:
        ValueError: If the mode lists do not partition the table's modes into
            two equal halves.
    """
    alpha, beta = [integer(p, "alpha mode", 0) for p in alpha_modes], [integer(p, "beta mode", 0) for p in beta_modes]
    num_modes = int(table.num_modes)
    if len(alpha) != len(beta) or len(alpha) == 0 or sorted(alpha + beta) != list(range(num_modes)):
        raise ValueError("alpha_modes and beta_modes must have equal nonzero length and list every mode once")
    check_memory(action_bytes(table), max_bytes, "QSCI Hamiltonian action")
    canonical = np.empty(num_modes, dtype=np.int64)
    canonical[np.asarray(alpha + beta, dtype=np.int64)] = np.arange(num_modes)
    coefficients = np.asarray(table.coefficients, dtype=np.complex128)
    real = not _complex(table)
    dtype = np.dtype(np.float64) if real else np.dtype(np.complex128)
    values = coefficients.real if real else coefficients
    if _integral_form(table):
        return _integral_action(num_modes, dtype, values, table, canonical)
    return _written_action(num_modes, dtype, values, table, canonical)


def _distinct_sorted(ordered):
    """Return the distinct values of a sorted array."""
    first = np.ones(len(ordered), dtype=bool)
    np.not_equal(ordered[1:], ordered[:-1], out=first[1:])
    return ordered[first]


def _accumulate(keys, coefficients, dtype):
    """Sum coefficients of equal keys in written order and return ``(sorted distinct keys, sums)``.

    ``np.add.at`` adds in input order from zero, the same sequence as adding
    each written coefficient into a zero-initialized dense array.
    """
    distinct = _distinct_sorted(np.sort(keys))
    sums = np.zeros(len(distinct), dtype=dtype)
    np.add.at(sums, np.searchsorted(distinct, keys), coefficients)
    return distinct, sums


def _lookup(keys, values, query):
    """Return ``values`` at ``query`` keys, and zero for keys not present."""
    idx, found = _positions(keys, query)
    if len(keys) == 0:
        return np.zeros(len(query), dtype=values.dtype)
    return np.where(found, values[idx], 0)


def _written_keys(firsts, length, native, canonical, n):
    """Return the key ``(c_0 n + c_1) n + ...`` of the canonical modes c_j of strings starting at ``firsts``, in written order."""
    key = canonical[native[firsts]]
    for j in range(1, length):
        key *= n
        key += canonical[native[firsts + j]]
    return key


def _key(n, p, q, r, s):
    """Return the two-body key ``((p n + q) n + r) n + s``."""
    key = p * n
    key += q
    key *= n
    key += r
    key *= n
    key += s
    return key


def _decode(keys, n):
    """Return the modes ``(p, q, r, s)`` of two-body keys ``((p n + q) n + r) n + s``."""
    rest, s = np.divmod(keys, n)
    rest, r = np.divmod(rest, n)
    p, q = np.divmod(rest, n)
    return p, q, r, s


def _antisymmetrized(keys, w, n, p, q, r, s):
    """Return ``w_pqrs - w_qprs - w_pqsr + w_qpsr``, evaluated left to right, from sorted two-body keys (absent keys are zero)."""
    def wv(a, b, c, d):
        return _lookup(keys, w, _key(n, a, b, c, d))

    return wv(p, q, r, s) - wv(q, p, r, s) - wv(p, q, s, r) + wv(q, p, s, r)


def _integral_action(n, dtype, values, table, canonical):
    """Build the canonical antisymmetrized action of an integral-form table.

    Whole-table arrays are released as soon as their phase ends, the phases
    that `action_bytes` charges.
    """
    lengths = np.diff(table.offsets)
    firsts, native = np.asarray(table.offsets)[:-1], np.asarray(table.modes)
    constant = dtype.type(0)
    for c in values[lengths == 0]:
        constant += c
    keys1, h = _accumulate(_written_keys(firsts[lengths == 2], 2, native, canonical, n), values[lengths == 2], dtype)
    keys2, w = _accumulate(_written_keys(firsts[lengths == 4], 4, native, canonical, n), values[lengths == 4], dtype)
    del lengths

    # The canonical quartets, one slab of written two-body keys at a time.
    quartets = np.empty(len(keys2), dtype=np.int64)
    for start in range(0, len(keys2), SLAB):
        p, q, r, s = _decode(keys2[start:start + SLAB], n)
        # -1 marks p = q or r = s, whose strings vanish.
        quartets[start:start + len(p)] = np.where(
            (p != q) & (r != s), _key(n, np.minimum(p, q), np.maximum(p, q), np.maximum(r, s), np.minimum(r, s)), -1)
    quartets.sort()
    quartets = _distinct_sorted(quartets[np.searchsorted(quartets, 0):])
    diag = np.arange(n)
    diagonal_h = _lookup(keys1, h, diag * n + diag)
    pp, qq = (grid.ravel() for grid in np.meshgrid(diag, diag, indexing="ij"))
    interaction = (_lookup(keys2, w, _key(n, pp, qq, qq, pp)) - _lookup(keys2, w, _key(n, pp, qq, pp, qq))).reshape(n, n)
    del pp, qq
    antisymmetric = np.empty(len(quartets), dtype=dtype)
    for start in range(0, len(quartets), SLAB):
        antisymmetric[start:start + SLAB] = _antisymmetrized(keys2, w, n, *_decode(quartets[start:start + SLAB], n))
    del keys2, w
    keep = antisymmetric != 0
    quartets, antisymmetric = quartets[keep], antisymmetric[keep]
    # The modes s, r, q, p in action order, decoded one at a time.
    two_body = _Group(antisymmetric, (quartets // n ** j % n for j in range(4)), (0, 0, 1, 1), n)
    keep1 = h != 0
    hp, hq = np.divmod(keys1[keep1], n)
    groups = [two_body, _Group(h[keep1], (hq, hp), (0, 1), n)]
    return FermionAction(num_modes=n, constant=constant, dtype=dtype, groups=groups, integral_form=True,
                         diagonal_h=diagonal_h, interaction=interaction)


def _diagonal_rows(modes):
    """Return which rows of string modes list every mode an even number of times.

    Exactly those strings preserve every determinant they do not annihilate.
    """
    if modes.shape[1] % 2:
        return np.zeros(len(modes), dtype=bool)
    ordered = np.sort(modes, axis=1)
    return np.all(ordered[:, 0::2] == ordered[:, 1::2], axis=1)


def _written_action(n, dtype, values, table, canonical):
    """Build the direct action of written strings, grouped by pattern in first-appearance order, rows ascending."""
    lengths = np.diff(table.offsets)
    firsts, native, actions = np.asarray(table.offsets)[:-1], np.asarray(table.modes), np.asarray(table.actions)
    constant = dtype.type(0)
    for c in values[lengths == 0]:
        constant += c
    built = []
    for length in np.unique(lengths[lengths > 0]).tolist():
        rows = np.flatnonzero(lengths == length)
        index = firsts[rows][:, None] + np.arange(length)
        patterns, inverse = np.unique(actions[index], axis=0, return_inverse=True)
        written = canonical[native[index]]
        del index
        for k, pattern in enumerate(patterns):
            members = np.flatnonzero(inverse == k)
            modes, coefficients = written[members], values[rows[members]]
            order = tuple(modes[:, j] for j in range(length - 1, -1, -1))
            creates = tuple(pattern[::-1].tolist())
            even = _diagonal_rows(modes)
            diagonal = _Group(coefficients[even], tuple(o[even] for o in order), creates, n) if np.any(even) else None
            built.append((rows[members[0]], _Group(coefficients, order, creates, n), diagonal))
    built.sort(key=lambda entry: entry[0])
    return FermionAction(num_modes=n, constant=constant, dtype=dtype, groups=[group for _, group, _ in built],
                         integral_form=False, diagonal_groups=[d for _, _, d in built if d is not None])


class SortedAdmission:
    """Admits the labels of an explicit sorted set."""

    def __init__(self, labels):
        self.labels = np.unique(labels)

    @property
    def size(self):
        return len(self.labels)

    def __call__(self, x):
        return _positions(self.labels, x)[1]


class ProductAdmission:
    """Admits a label when its alpha half is in A and its beta half in B, storing only A and B."""

    def __init__(self, alpha, beta, m):
        self.alpha, self.beta, self.m = np.unique(alpha), np.unique(beta), m
        self._mask = (1 << m) - 1

    @property
    def size(self):
        return len(self.alpha) * len(self.beta)

    def __call__(self, x):
        mask = self._mask if x.dtype == object else np.uint64(self._mask)
        return _positions(self.alpha, x & mask)[1] & _positions(self.beta, x >> self.m)[1]


@dataclass(frozen=True)
class NestedResult:
    """Outcome of nested ACI or a single projection on the sampled subspace.

    ``states`` are the final labels ascending, ``vector`` the Ritz vector in
    that order, ``energy`` its eigenvalue, ``curve`` one row per ACI cap or
    a single row at the dimension of the sampled subspace,
    ``steps`` the selection records and ``stop_reason`` the final selection
    condition (``"caps_reached"``, ``"schedule_completed"``, ``"frontier_exhausted"``
    or ``"sampled_subspace"``). With Pauli counts, ``observed`` counts distinct
    positive-count labels and ``observed_used`` counts those in ``states``.
    ``string_applications`` counts basis configurations times operator-string
    applications performed: every projection of R determinants and every
    residual pass over R determinants applies each of the K strings to each
    source, ``R K``.
    """

    states: np.ndarray
    vector: np.ndarray
    energy: float
    diagnostics: dict
    curve: list
    steps: list
    stop_reason: str
    string_applications: int
    observed: int | None = None
    observed_used: int | None = None

    @property
    def solver(self):
        return "sampled_subspace" if self.stop_reason == "sampled_subspace" else "nested"

    def __repr__(self):
        sample = hint = ""
        if self.observed is not None:
            sample = f", observed_used={self.observed_used}/{self.observed}"
            if self.observed_used < self.observed:
                hint = " Use caps=None to include all observed bitstrings."
        return (f"NestedResult(energy={self.energy!r}, dimension={len(self.states)}{sample}, "
                f"solver={self.solver!r}, residual_norm={self.diagnostics['residual_norm']:.3g}, "
                f"stop_reason={self.stop_reason!r}){hint}")


def projected_matrix(action, states, max_bytes=None):
    """Return ``(H_S, generated contributions)`` on sorted labels, ``matrix[target, source]`` accumulated in connection order.

    The scalar is added to the diagonal after all string contributions.
    """
    r = len(states)
    check_memory(_projection_bytes(r, np.dtype(action.dtype).itemsize, action.largest_group, action.num_modes),
                 max_bytes, "QSCI projected matrix")
    matrix = np.zeros((r, r), dtype=action.dtype)
    generated = 0
    for start in range(0, r, TILE):
        row, x, v = action.connections(states[start:start + TILE])
        generated += len(v)
        inside, hit = _positions(states, x)
        np.add.at(matrix, (inside[hit], row[hit] + start), v[hit])
    matrix.flat[:: r + 1] += action.constant
    return matrix, generated


def _project(action, states, max_bytes):
    """Assemble ``H_S`` and return its lowest Ritz pair, diagnostics and generated contributions."""
    matrix, generated = projected_matrix(action, states, max_bytes)
    energy, vector, diagnostics = lowest(matrix)
    return energy, vector, diagnostics, generated


def _residuals(action, states, vector, admit, max_bytes, *, tied=None):
    """Return admitted outside labels with nonzero ``r_x = sum_j H_xj c_j`` and their residuals.

    The connections are generated a second time after the eigensolve and
    accumulated tile by tile into a running sorted accumulator, so storage
    grows with the distinct admitted targets rather than with every term
    application. Each residual still receives its contributions in
    connection order starting from zero. A tile's new labels are disjoint
    from the held ones, so their sum is the grown size, checked before the
    accumulator grows. For tied minimum-energy basis states in a diagonal
    initial projection, use the norm of their couplings to each target
    (`nested_aci`). This needs one summed entry per source and target.
    """
    keys = states[:0].copy()
    acc = np.zeros(0, dtype=np.result_type(action.dtype, vector.dtype) if tied is None else float)
    accumulate = np.add if tied is None else np.hypot
    kept = 0
    for start in range(0, len(states), TILE):
        row, x, v = action.connections(states[start:start + TILE])
        ok = ~_positions(states, x)[1]
        if admit is not None:
            ok &= admit(x)
        if tied is not None:
            ok &= tied[row + start]
        if not np.any(ok):
            continue
        x = x[ok]
        weights = vector[row[ok] + start] * v[ok] if tied is None else np.abs(v[ok])
        kept += len(x)
        new = _distinct_sorted(np.sort(x[~_positions(keys, x)[1]]))
        if len(new):
            check_memory(_accumulator_bytes(len(keys) + len(new), acc.itemsize, len(states), action.largest_group,
                                            action.num_modes), max_bytes, "QSCI residual accumulator")
            merged = np.concatenate((keys, new))
            merged.sort()
            grown = np.zeros(len(merged), dtype=acc.dtype)
            grown[np.searchsorted(merged, keys)] = acc
            keys, acc = merged, grown
        accumulate.at(acc, np.searchsorted(keys, x), weights)
    nonzero = acc != 0
    return keys[nonzero], acc[nonzero], kept


def _validated_caps(caps):
    caps = [integer(c, "cap", 1) for c in caps]
    if not caps or any(b <= a for a, b in zip(caps, caps[1:])):
        raise ValueError("caps must be a nonempty strictly increasing sequence of positive integers")
    return caps


def nested_aci(action, reference, caps, *, admit=None, max_bytes=None, initial=None):
    """Grow a determinant space from the reference by ACI ranking on a nested cap schedule.

    At each requested cap the lowest Ritz pair (E, c) of the current set S is
    computed. Outside labels x that ``admit`` accepts (all, when None) are
    scored with ``r_x = sum_{j in S} H_xj c_j`` and ``delta_x = H_xx - E``;
    labels with ``r_x = 0`` are dropped, and the rest are ranked by
    decreasing `two_state_gain`, then by increasing label. At most
    ``cap - |S|`` are added, every earlier label is kept, and the enlarged set
    is diagonalized again. A frontier with no admitted nonzero residual stops
    the growth: every remaining cap reports the same reached R and energy,
    and no unconnected label is added to fill a cap.

    ``caps`` must be strictly increasing positive integers. A cap of one
    reports the reference energy ``H_ff``. Each curve row holds the cap,
    the actual R, the energy, the solver diagnostics and whether the
    frontier was exhausted before that cap.

    If supplied, `initial` adds entire basis configurations to the reference
    for the first projection. Admission applies only to subsequent additions.
    For a diagonal initial Pauli projection let D contain all seeds of
    minimum energy E. For each x the largest coupling over normalized
    vectors on D is the norm of H[x,D] by Cauchy-Schwarz. That direction
    and x give the two-state gain, while the orthogonal directions on D
    stay at E. This ranking needs only the existing pass over connections.
    """
    caps = _validated_caps(caps)
    states = label_array([reference], action.num_modes)
    if initial is not None:
        seeds = [integer(x, "initial label", 0) for x in initial]
        if any(x.bit_length() > action.num_modes for x in seeds):
            raise ValueError("an initial label exceeds the number of modes")
        states = np.union1d(states, label_array(seeds, action.num_modes))
        if len(states) > caps[0]:
            raise ValueError("the starting configurations exceed the first cap")
    curve, steps = [], []
    exhausted = False
    matrix, generated = projected_matrix(action, states, max_bytes)
    tied = None
    if (len(states) > 1 and action.coalesced_connections
            and np.count_nonzero(matrix) == np.count_nonzero(matrix.diagonal())):
        tied = matrix.diagonal().real == matrix.diagonal().real.min()
    energy, vector, diagnostics = lowest(matrix, diagonal_minima=tied)
    del matrix
    applications = len(states) * action.num_strings
    for index, cap in enumerate(caps):
        if cap > len(states) and not exhausted:
            x, r, kept = _residuals(action, states, vector, admit, max_bytes, tied=tied)
            tied = None
            applications += len(states) * action.num_strings
            steps.append({"source_R": len(states), "next_requested_R": cap, "generated_term_contributions": generated,
                          "stored_external_terms": kept, "external_labels_scored": len(x)})
            if len(x) == 0:
                exhausted = True
            else:
                check_memory(_ranking_bytes(len(x), r.itemsize, action.num_modes) + action._diagonal_workspace(len(x)),
                             max_bytes, "QSCI candidate ranking")
                gains = two_state_gain(action.diagonal(x) - energy, np.abs(r))
                states = np.union1d(states, x[np.lexsort((x, -gains))[:cap - len(states)]])
                energy, vector, diagnostics, generated = _project(action, states, max_bytes)
                applications += len(states) * action.num_strings
        curve.append({"requested": cap, "R": len(states), "energy": energy, **diagnostics, "exhausted": exhausted})
    steps.append({"source_R": len(states), "next_requested_R": None, "generated_term_contributions": generated,
                  "stored_external_terms": 0, "external_labels_scored": 0})
    stop = "caps_reached" if len(states) == caps[-1] else "schedule_completed"
    return NestedResult(states=states, vector=vector, energy=energy, diagnostics=diagnostics, curve=curve,
                        steps=steps, stop_reason="frontier_exhausted" if exhausted else stop, string_applications=applications)


def _offdiagonal(action, labels, itemsize, max_bytes, *, workspace=_measured_space_bytes):
    """Return the off-diagonal connections between sorted labels as a CSR matrix ``[target, source]``.

    Each tile's kept contributions are counted and checked, with the
    assembly they lead to, before they are stored.
    """
    n = len(labels)
    rows, cols, values = [], [], []
    entries = 0
    for start in range(0, n, TILE):
        row, x, v = action.connections(labels[start:start + TILE])
        target, inside = _positions(labels, x)
        source = row + start
        keep = inside & (target != source)
        entries += int(np.count_nonzero(keep))
        check_memory(workspace(n, entries, itemsize, action.largest_group, action.num_modes,
                               action._diagonal_workspace(n)), max_bytes, "QSCI measured-space connections")
        rows.append(target[keep])
        cols.append(source[keep])
        values.append(v[keep])
    return scipy.sparse.csr_array((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


def measured_space(action, admitted, core, reference, *, residual_tol, skew_tol, max_bytes=None, keep_residual=False,
                   assembly="strings"):
    """Lower the energy within an explicit admitted set M by block Davidson steps from a nested core.

    ``core`` is the `NestedResult` on M. Its Ritz vector, embedded in M with
    zeros elsewhere, is the first direction, and the shift is the core
    energy sigma. The operator is ``L = P_M H P_M - sigma`` applied as the
    diagonal plus the off-diagonal connections between labels of M. With
    Q orthonormal directions and images W = L Q, the small Hermitian
    problem ``Q^dagger W a = lambda a`` gives ``v = Q a``, ``E = sigma + lambda``
    and the in-space residual ``r = W a - lambda v = (P_M H P_M - E) v``,
    which excludes coupling outside M and is zero also for an excited
    eigenvector.

    Each update uses ``u_x = -2 r_x / (delta_x + sgn(delta_x) hypot(delta_x, 2|r_x|))``,
    ``delta_x = H_xx - E``, ``sgn(0) = +1`` and ``u_x = 0`` where ``r_x = 0``:
    for ``delta >= 0`` the outside-to-inside amplitude ratio of the two-level
    lower eigenvector, and ``|u_x| <= 1``. u is split by excitation rank
    ``popcount(x XOR f)/2`` into at most 2, exactly 3 and at least 4; each
    nonzero block is normalized, acted on, and twice orthogonalized against
    Q with the same coefficients applied to its image. A block is kept when
    its norm after orthogonalization exceeds 1e-10 of its unit norm. Previous
    directions are kept, so each iterate is a Rayleigh quotient and a
    variational upper bound, nonincreasing in exact arithmetic. The loop
    stops when the residual norm is below ``residual_tol``, after four
    rounds, or when no block is independent.

    ``skew_tol`` bounds the anti-Hermitian part of ``Q^dagger W``, which is
    roundoff of the orthogonalization. The symmetrized matrix is solved only
    when the skew is within it. Both tolerances are in the energy unit of
    the action.

    Returns a dict with the final iterate's ``energy``, ``vector`` over the
    sorted ``admitted`` labels, ``residual``, ``directions``, ``support``
    (nonzero entries of the vector), ``rounds`` (block updates),
    ``stop_reason``, per-round ``history``, ``matrix_actions`` and
    ``offdiagonal_entries``, the realized ``assembly`` and ``string_applications``
    (one pass over M for strings, zero for residues). With ``keep_residual=True``, the result also
    includes the final residual vector for a subsequent Ritz calculation.
    """
    labels = np.unique(admitted)
    n = len(labels)
    pos, ok = _positions(labels, core.states)
    if not np.all(ok):
        raise ValueError("the core determinants must belong to the admitted set")
    dtype = np.result_type(action.dtype, core.vector.dtype)
    itemsize = np.dtype(dtype).itemsize
    width = action.largest_group if assembly == "strings" else 0
    check_memory(_measured_space_bytes(n, 0, itemsize, width, action.num_modes,
                                       action._diagonal_workspace(n)), max_bytes, "QSCI measured-space vectors")
    sigma = core.energy
    diagonal = action.diagonal(labels)
    ranks = popcount(labels ^ label_array([reference], action.num_modes)[0]) // 2
    if assembly == "residue":
        from . import residue
        offdiagonal = residue.offdiagonal(action, labels, int(reference).bit_count(), itemsize, max_bytes)
    elif assembly == "strings":
        offdiagonal = _offdiagonal(action, labels, itemsize, max_bytes)
    else:
        raise ValueError('assembly must be "residue" or "strings"')
    actions = 0

    def apply(vector):
        nonlocal actions
        actions += 1
        return offdiagonal @ vector + (diagonal - sigma) * vector

    # At most the first direction and three blocks in each of four rounds.
    directions, images = np.zeros((13, n), dtype=dtype), np.zeros((13, n), dtype=dtype)
    directions[0, pos] = core.vector
    images[0] = apply(directions[0])
    k, history = 1, []
    stop = "four_rounds"
    for iteration in range(5):
        q, w = directions[:k], images[:k]
        small = q.conj() @ w.T
        skew = float(np.max(np.abs(small - small.conj().T)))
        if skew > skew_tol:
            raise ArithmeticError(f"projected measured-space matrix has anti-Hermitian part {skew}, above {skew_tol}")
        eigenvalues, coefficients = np.linalg.eigh((small + small.conj().T) * 0.5)
        vector = coefficients[:, 0] @ q
        residual = coefficients[:, 0] @ w - eigenvalues[0] * vector
        norm = float(np.linalg.norm(residual))
        energy = sigma + float(eigenvalues[0])
        history.append({"block_updates": iteration, "directions": k, "energy": energy,
                        "residual": norm, "skew": skew, "support": int(np.count_nonzero(vector))})
        if norm < residual_tol:
            stop = "residual_below_cutoff"
            break
        if iteration == 4:
            break
        delta = diagonal - energy
        root = np.hypot(delta, 2 * np.abs(residual))
        denominator = delta + np.where(delta < 0, -root, root)
        update = np.divide(-2 * residual, denominator, out=np.zeros_like(residual), where=denominator != 0)
        before = k
        for block in (ranks <= 2, ranks == 3, ranks >= 4):
            direction = np.where(block, update, 0)
            scale = np.linalg.norm(direction)
            if not scale:
                continue
            direction = direction / scale
            acted = apply(direction)
            # The image changes by the same Gram-Schmidt coefficients, so no
            # second action is needed after orthogonalization.
            for _ in range(2):
                projection = directions[:k].conj() @ direction
                direction = direction - projection @ directions[:k]
                acted = acted - projection @ images[:k]
            remaining = np.linalg.norm(direction)
            if remaining > 1e-10:
                directions[k], images[k] = direction / remaining, acted / remaining
                k += 1
        if k == before:
            stop = "no_independent_direction"
            break
    return {**({"residual_vector": residual} if keep_residual else {}),
            "labels": labels, "energy": energy, "vector": vector, "residual": norm, "directions": k,
            "support": int(np.count_nonzero(vector)), "rounds": history[-1]["block_updates"], "stop_reason": stop,
            "history": history, "matrix_actions": actions, "offdiagonal_entries": int(offdiagonal.nnz),
            "assembly": assembly, "string_applications": n * action.num_strings if assembly == "strings" else 0,
            "core_energy": sigma, "core_R": len(core.states)}


def _frontier_ritz_bytes(measured, added, strings, itemsize, num_modes):
    """Dominant arrays for the Ritz problem and residual on the explicit union.

    Each pass holds at most one tile of strings and their source, target,
    value and membership arrays. The dense matrices have one row per added
    determinant plus one for the base state. The base state, residual,
    intermediate products and output vectors otherwise scale with the union.
    """
    e = _label_bytes(num_modes)
    pairs = min(TILE, added) * strings
    return ((measured + added) * (8 * itemsize + 3 * e + 16) + 5 * itemsize * (added + 1)**2
            + _pass_bytes(min(TILE, added), strings, num_modes) + (32 + 2 * (e + itemsize)) * pairs)


def enrichment_bytes(measured, cap, string_count, itemsize, *, num_modes, eligible=None, integral_form=True,
                     populations=None):
    """Forecast the largest workspace checked by frontier enrichment, in bytes.

    Up to ``min(measured, cap)`` core sources nominate at most one new
    label per written string and source. In integral form only spin-preserving
    singles and doubles can reach a new product. Product membership can bound
    this number further. The runtime checks the reached frontier and addition
    counts. No matrix with a row and column for every product is built.
    """
    core = min(measured, cap)
    per_source = string_count
    if integral_form and populations is not None:
        per_source = min(per_source, sum(_excitation_counts(num_modes // 2, *populations)))
    targets = core * per_source
    if eligible is not None:
        targets = min(targets, eligible)
    added = min(targets, cap)
    base = measured * (_label_bytes(num_modes) + 2 * itemsize)
    written = None if integral_form else (string_count, string_count)
    return max(base + _accumulator_bytes(targets, itemsize, core, string_count, num_modes),
               base + _ranking_bytes(targets, itemsize, num_modes)
               + _diagonal_bytes(targets, itemsize, num_modes, written=written),
               _frontier_ritz_bytes(measured, added, string_count, itemsize, num_modes))


def enrich_frontier(action, measured, core, correction, admit, cap, max_bytes, skew_tol, *, exact_hermitian=False):
    """Take a Ritz step in the span of the measured state and at most cap additional determinants.

    M is the sorted measured set, C its nested core, and ψ the corrected
    state on M. Rank outside labels admitted by the candidate rule by their
    two-state gain against the core Ritz pair. T consists of the highest
    ranked labels, breaking ties by ascending label. Contract H against ψ
    on all of M when building the small matrix on (ψ, T).

    The base diagonal is the measured energy. The other diagonal entries
    are real as in the measured-space solver. For exactly Hermitian H the
    cross entries are conjugates. Otherwise H† acting on T gives the other
    orientation without another pass over M. Check the skew of the full
    trial matrix in the action's energy unit, then solve its Hermitian
    part. If the Ritz coefficients are (a,b), the new state is (a ψ,b)
    on (M,T). Its residual uses the original off-diagonal action on that
    entire union, including directions on M orthogonal to ψ.

    One string pass over C nominates T, one over T builds the trial matrix,
    and a second over T adds H_MT b to the residual. An input with unverified
    exact Hermiticity requires the additional adjoint pass on T. There is
    no stored M-by-T block. An empty frontier returns the base state.
    """
    psi = correction["vector"]
    base_energy = correction["energy"]
    dtype = np.result_type(action.dtype, psi.dtype)
    itemsize = dtype.itemsize
    resident = len(measured) * (_label_bytes(action.num_modes) + 2 * itemsize)
    check_memory(resident + _accumulator_bytes(0, itemsize, len(core.states), action.largest_group, action.num_modes),
                 max_bytes, "QSCI frontier nomination")

    def outside(x):
        return admit(x) & ~_positions(measured, x)[1]

    limit = memory_limit(max_bytes)
    x, coupling, _ = _residuals(action, core.states, core.vector, outside, None if limit is None else limit - resident)
    work = len(core.states) * action.num_strings
    if not len(x):
        return dict(labels=measured, vector=psi, energy=base_energy, residual=correction["residual"],
                    added=0, string_applications=work)
    check_memory(resident + _ranking_bytes(len(x), itemsize, action.num_modes) + action._diagonal_workspace(len(x)),
                 max_bytes, "QSCI frontier ranking")
    gains = two_state_gain(action.diagonal(x) - core.energy, np.abs(coupling))
    additions = np.sort(x[np.lexsort((x, -gains))[:cap]])
    del x, coupling, gains

    k = len(additions)
    check_memory(_frontier_ritz_bytes(len(measured), k, action.num_strings, itemsize, action.num_modes),
                 max_bytes, "QSCI frontier Ritz space")
    psi_norm = np.linalg.norm(psi)
    psi = psi / psi_norm
    trial = np.zeros((k + 1, k + 1), dtype=dtype)
    block = trial[1:, 1:]
    for start in range(0, k, TILE):
        sources = additions[start:start + TILE]
        row, targets, values = action.connections(sources)
        col = start + row
        idx, hit = _positions(additions, targets)
        np.add.at(block, (idx[hit], col[hit]), values[hit])
        idx, hit = _positions(measured, targets)
        np.add.at(trial[0, 1:], col[hit], psi[idx[hit]].conj() * values[hit])
        if not exact_hermitian:
            row, targets, values = action.adjoint_connections(sources)
            idx, hit = _positions(measured, targets)
            np.add.at(trial[1:, 0], start + row[hit], psi[idx[hit]] * values[hit].conj())
    if exact_hermitian:
        trial[1:, 0] = trial[0, 1:].conj()
    # Work relative to the measured energy. The projected value on ψ is
    # then exactly zero, and a large scalar shift cancels from the solve.
    np.fill_diagonal(block, block.diagonal().real + (action.constant.real - base_energy))
    skew = float(np.max(np.abs(trial - trial.conj().T)))
    if skew > skew_tol:
        raise ArithmeticError(f"projected frontier matrix has anti-Hermitian part {skew}, above {skew_tol}")
    eigenvalues, coefficients = scipy.linalg.eigh((trial + trial.conj().T) / 2, subset_by_index=[0, 0])
    shift = float(eigenvalues[0])
    a, b = coefficients[0, 0], coefficients[1:, 0]
    measured_residual = a * (correction["residual_vector"] / psi_norm - shift * psi)
    for start in range(0, k, TILE):
        row, targets, values = action.connections(additions[start:start + TILE])
        idx, hit = _positions(measured, targets)
        np.add.at(measured_residual, idx[hit], b[start + row[hit]] * values[hit])
    added_residual = a * trial[1:, 0] + block @ b - shift * b
    norm = float(np.hypot(np.linalg.norm(measured_residual), np.linalg.norm(added_residual)))
    labels = np.union1d(measured, additions)
    vector = np.empty(len(labels), dtype=dtype)
    vector[np.searchsorted(labels, measured)] = a * psi
    vector[np.searchsorted(labels, additions)] = b
    work += (2 if exact_hermitian else 3) * k * action.num_strings
    return dict(labels=labels, vector=vector, energy=base_energy + shift, residual=norm,
                added=k, string_applications=work)
