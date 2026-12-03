"""One seeded pass of occupation-guided configuration recovery on distinct measured outcomes.

Label bit i is alpha orbital i and bit ``m + i`` beta orbital i, in the
canonical order of `kernels`. Each spin with target population N and
occupation prior p (length m, in [0, 1]) is repaired on its own half:

- a half with N electrons is kept;
- ``N = 0`` or ``N = m`` fixes the half, all empty or all occupied, with no
  draw;
- otherwise, with ``eta = N/m`` and ``w_h`` the line segments through
  (0, 0), (h, DELTA) and (1, 1), a deficit of d electrons fills d empty
  orbitals with weights ``w_eta(p_i)``, and an excess of e electrons empties
  e occupied orbitals with weights ``w_{1-eta}(1 - p_i)``.

``w_h`` is the weight of Robledo-Moreno et al., arXiv:2405.05068v3, Materials
and Methods, Eq. (18), whose argument is the distance ``|x - n|`` between a
bit and the orbital's occupation, with ``DELTA = 0.01`` as used there. Two
choices are NWQLib's own. The paper's breakpoint is ``h = N_tot/M``, the
electrons of both spins over all spin-orbitals, for filling and emptying
alike. Filling here uses eta of the spin being corrected, which equals
``N_tot/M`` when the spin populations are equal. Emptying uses the
complementary breakpoint ``1 - eta``, the particle-hole image of filling,
which also equals ``N_tot/M`` when in addition each spin is half filled.
Otherwise the weights can differ from the paper's.

The paper does not say how the orbitals are drawn. Here they are drawn
without replacement by successive sampling: each next orbital is chosen with
probability proportional to its weight among the eligible orbitals not yet
chosen. Taking the k largest keys ``log w_i + G_i``, with independent
standard Gumbel ``G_i = -log E_i`` and ``E_i ~ Exp(1)``, gives exactly this
law (Kool, van Hoof and Welling, arXiv:1903.06059v2, Sec. 2.4, Theorem 1),
so all draws of a chunk of rows take a few array operations. An orbital of
zero weight is never chosen, and a repair that needs more orbitals of
positive weight than its half has is refused, because the law is then
undefined.

Each distinct outcome gets one draw and carries its whole multiplicity.
Corrected outcomes that coincide add their multiplicities as integers, and
each output weight is that sum divided by the total multiplicity.
"""

from __future__ import annotations

import numpy as np

from .kernels import label_array, label_words, labels_from_words

# Name and revision of this routine, recorded as `RecoveryRecord.algorithm`.
# Increase the revision whenever the corrected outcomes of given labels,
# multiplicities, prior, populations and seed change.
ALGORITHM = "nwqlib.algorithms.qsci.recovery 1"

DELTA = 0.01
# Rows of one chunk times m: a chunk's key and rank arrays hold at most this
# many entries each, about 2 MB, whatever the number of distinct outcomes.
_KEY_ENTRIES = 1 << 18


def _log_weights(y, h):
    """Return ``log w_h(y)`` for y in [0, 1] and ``0 < h < 1``, and -inf where y is 0.

    Below the breakpoint the logarithm of each factor is taken, so a tiny
    positive y keeps a finite weight instead of underflowing to zero.
    """
    out = np.full(y.shape, -np.inf)
    low, high = (y > 0) & (y <= h), y > h
    out[low] = np.log(DELTA) + np.log(y[low]) - np.log(h)
    out[high] = np.log(DELTA + (1 - DELTA) * (y[high] - h) / (1 - h))
    return out


def _repair(half, target, log_fill, log_empty, rng, spin):
    """Bring every row of the 0/1 matrix ``half`` (rows x m) to ``target`` electrons, in place.

    ``log_fill`` and ``log_empty`` are the log weights of filling an empty and
    emptying an occupied orbital, None for a zero or full target. Each row
    that needs a draw takes m standard exponentials from ``rng``, rows in
    order.
    """
    m = half.shape[1]
    if target in (0, m):
        half[:] = 1 if target else 0
        return
    count = half.sum(axis=1, dtype=np.int64)
    wrong = np.flatnonzero(count != target)
    if not len(wrong):
        return
    rows = half[wrong]
    needed = np.abs(count[wrong] - target)
    fill = count[wrong] < target
    log_w = np.where(fill[:, None], log_fill, log_empty)
    # A filling row may choose its empty orbitals and an emptying row its
    # occupied ones, of positive weight in either case.
    eligible = (rows.astype(bool) != fill[:, None]) & (log_w > -np.inf)
    available = eligible.sum(axis=1)
    if np.any(available < needed):
        i = np.flatnonzero(available < needed)[0]
        what = (f"{needed[i]} of its empty {spin} orbitals filled, but the prior gives only {available[i]} of them a "
                "positive occupation" if fill[i] else
                f"{needed[i]} of its occupied {spin} orbitals emptied, but the prior gives only {available[i]} of them "
                "an occupation below one")
        raise ValueError(f"a measured determinant needs {what}, so the weighted draw is undefined; "
                         "SpinStrings(halves='individual') and halves='joint' take no prior")
    with np.errstate(divide="ignore"):
        gumbel = -np.log(rng.standard_exponential(rows.shape))
    keys = np.full(rows.shape, -np.inf)
    keys[eligible] = log_w[eligible] + gumbel[eligible]
    # Rank 0 is the largest key; a stable sort breaks the zero-probability
    # ties by orbital index, so equal inputs give equal outputs.
    order = np.argsort(-keys, axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(m), axis=1)
    # Every chosen orbital is eligible, so the flip fills an empty orbital
    # of a filling row and empties an occupied orbital of an emptying row.
    rows ^= (rank < needed[:, None]).astype(rows.dtype)
    half[wrong] = rows


def recover(labels, weights, prior, *, n_alpha, n_beta, m, seed):
    """Return ``(corrected labels, normalized weights)`` of one recovery pass, the labels ascending.

    ``labels`` are the distinct measured outcomes of every sector, strictly
    ascending and below ``2**(2m)``, and ``weights`` their positive integer
    multiplicities. ``prior`` is ``(alpha occupations, beta occupations)``,
    each of length m in the canonical within-spin orbital order and in
    [0, 1]. ``seed`` goes directly to ``numpy.random.default_rng``, whose two
    spawned streams draw the alpha and the beta repairs. Within a spin, the
    outcomes whose half needs a draw take m standard exponentials each in
    ascending order, so the chunk size does not change the result.

    The corrected labels are distinct and ascending, in the representation
    of `kernels.label_array` for 2m modes. Each weight is the summed
    multiplicity of the outcomes corrected to that label divided by the total
    multiplicity, in float64.

    Raises:
        ValueError: If the prior is not two finite arrays of length m in
            [0, 1], a population is outside [0, m], the labels are not
            strictly ascending below ``2**(2m)``, the multiplicities are not
            positive integers, one per label, or a repair needs more orbitals
            of positive weight than its half has, where the weighted draw is
            undefined. The half-string choices without a prior remain
            available.
    """
    alpha, beta = (np.asarray(p, dtype=np.float64) for p in prior)
    if alpha.shape != (m,) or beta.shape != (m,):
        raise ValueError(f"the occupation prior must hold {m} alpha and {m} beta orbitals")
    if not all(np.all(np.isfinite(p) & (p >= 0) & (p <= 1)) for p in (alpha, beta)):
        raise ValueError("occupation prior values must be finite and in [0, 1]")
    if not (0 <= n_alpha <= m and 0 <= n_beta <= m):
        raise ValueError(f"n_alpha and n_beta must lie in [0, {m}]")
    num_modes = 2 * m
    labels = label_array(labels, num_modes)
    counts = np.asarray(weights)
    if counts.shape != labels.shape or counts.dtype.kind not in "iu" or np.any(counts <= 0):
        raise ValueError("the multiplicities must be positive integers, one per label")
    if not len(labels):
        return labels, np.zeros(0)
    values = labels.tolist()
    if any(a >= b for a, b in zip(values, values[1:])) or values[-1] >> num_modes:
        raise ValueError(f"the labels must be distinct, ascending and below 2**{num_modes}")

    streams = np.random.default_rng(seed).spawn(2)
    spins = []
    for name, p, n, rng in (("alpha", alpha, n_alpha, streams[0]), ("beta", beta, n_beta, streams[1])):
        logs = (_log_weights(p, n / m), _log_weights(1 - p, (m - n) / m)) if 0 < n < m else (None, None)
        spins.append((n, *logs, rng, name))
    words = label_words(labels, num_modes)
    corrected = np.empty_like(words)
    step = max(1, _KEY_ENTRIES // max(m, 1))
    for start in range(0, len(words), step):
        chunk = np.ascontiguousarray(words[start:start + step], dtype="<u8")
        # Column j of the unpacked matrix is label bit j.
        bits = np.unpackbits(chunk.view(np.uint8), axis=1, count=num_modes, bitorder="little")
        _repair(bits[:, :m], *spins[0])
        _repair(bits[:, m:], *spins[1])
        packed = np.zeros((len(chunk), 8 * words.shape[1]), dtype=np.uint8)
        packed[:, :-(-num_modes // 8)] = np.packbits(bits, axis=1, bitorder="little")
        corrected[start:start + step] = packed.view("<u8")
    # Ascending labels: lexsort's last key, the most significant word, leads.
    order = np.lexsort(corrected.T)
    ordered = corrected[order]
    first = np.ones(len(ordered), dtype=bool)
    first[1:] = np.any(ordered[1:] != ordered[:-1], axis=1)
    starts = np.flatnonzero(first)
    merged = np.add.reduceat(counts.astype(np.int64)[order], starts)
    return labels_from_words(ordered[starts], num_modes), merged / merged.sum()
