"""Read integral files and rotate integrals into fixed orbitals, as ordered fermionic rows.

A row is ``(coefficient, ((mode, action), ...))`` in written operator order,
action 1 creating and 0 annihilating, the rightmost operator acting first.
`nwqlib.operators.ingest_fermion` reads these rows. The functions that form
dense integral arrays, of a file format or of an orbital rotation, compare
their bytes with ``max_bytes`` before allocating them.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np

from nwqlib._limits import check_memory
from nwqlib._validation import integer

# Same line syntax as nwqlib.subroutines.xacc.parse_xacc: "(real,imag) p^ q ..."
# with an optional trailing "+", "^" marking creation.
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_LINE = re.compile(rf"\s*\(\s*({_NUMBER})\s*,\s*({_NUMBER})\s*\)(.*?)\s*\+?\s*$")
_MODE = re.compile(r"([0-9]+)(\^?)")


def xacc_rows(text, *, num_modes):
    """Return the rows of XACC text in written order, without summing equal strings.

    Each nonblank line is ``(real,imag)`` followed by mode operators, ``p^``
    creating and ``p`` annihilating. Coefficients are taken as written.

    Raises:
        ValueError: With the line number, for a malformed line, a nonfinite
            coefficient or a mode outside ``num_modes``.
    """
    num_modes = integer(num_modes, "num_modes", 1)
    rows = []
    for number, line in enumerate(text.removeprefix("﻿").splitlines(), 1):
        if not line.strip():
            continue
        match = _LINE.fullmatch(line)
        if match is None:
            raise ValueError(f"XACC line {number}: expected (real,imag) followed by mode operators")
        coefficient = complex(float(match[1]), float(match[2]))
        if not np.isfinite(coefficient):
            raise ValueError(f"XACC line {number}: coefficient must be finite")
        ops = []
        for token in match[3].split():
            mode_match = _MODE.fullmatch(token)
            if mode_match is None or int(mode_match[1]) >= num_modes:
                raise ValueError(f"XACC line {number}: invalid mode operator {token!r} for num_modes={num_modes}")
            ops.append((int(mode_match[1]), int(bool(mode_match[2]))))
        rows.append((coefficient, tuple(ops)))
    return rows


def integral_arrays(rows, *, num_modes, max_bytes=None):
    """Return dense ``(c0, h, w)`` of rows that hold only ``()``, ``(p^ q)`` and ``(p^ q^ r s)`` strings.

    The operator is ``c0 + sum h_pq a+_p a_q + sum w_pqrs a+_p a+_q a_r a_s``,
    each coefficient added in written order to a zero-initialized entry. The
    arrays are float64 when every imaginary part is exactly zero, and
    complex128 otherwise. This dense form, ``(num_modes)**4`` entries, is the
    input of `rotate_integrals`. The Hamiltonian action itself never forms
    it.

    Raises:
        ValueError: For any other operator pattern.
    """
    rows = list(rows)
    real = all(complex(c).imag == 0 for c, _ in rows)
    dtype = np.float64 if real else np.complex128
    check_memory(np.dtype(dtype).itemsize * (num_modes ** 4 + num_modes ** 2), max_bytes, "dense integral arrays")
    c0 = 0.0 if real else 0j
    h = np.zeros((num_modes,) * 2, dtype=dtype)
    w = np.zeros((num_modes,) * 4, dtype=dtype)
    for coefficient, ops in rows:
        value = complex(coefficient).real if real else complex(coefficient)
        actions = tuple(a for _, a in ops)
        modes = tuple(p for p, _ in ops)
        if not ops:
            c0 += value
        elif actions == (1, 0):
            h[modes] += value
        elif actions == (1, 1, 0, 0):
            w[modes] += value
        else:
            raise ValueError(f"integral arrays hold only a+a and a+a+aa strings, not actions {actions}")
    return c0, h, w


def rotate_integrals(h, w, u, *, max_bytes=None):
    """Return the one- and two-body coefficients in the orbitals ``b+_i = sum_p U_pi a+_p``.

    Inverting the rotation gives ``a+_p = sum_i U*_pi b+_i`` and
    ``a_p = sum_i U_pi b_i``, so ``h'_ij = sum_pq U*_pi h_pq U_qj``
    (``U^dagger h U``) and
    ``w'_ijkl = sum_pqrs U*_pi U*_qj U_rk U_sl w_pqrs``, the two creation
    factors conjugated, in the written operator order. The scalar is
    unchanged. To rotate both spins of a spin-orbital basis by one spatial
    U, pass ``block_diag(U, U)`` when all alpha modes precede all beta modes,
    and ``np.kron(U, np.eye(2))`` when they alternate with alpha mode 2p and
    beta mode 2p+1. That matrix has ``W[2p+s, 2i+t] = U[p, i]`` for equal
    spins s and t, and zero otherwise. Rotating a
    Hamiltonian after its counts were collected in another basis changes the
    problem. Apply the rotation that defined the measured basis.

    For real U this is ``U.T @ h @ U`` and
    ``einsum("pqrs,pi,qj,rk,sl->ijkl", w, U, U, U, U, optimize=True)``, in
    that order of operations, so the same inputs give bit-identical
    coefficients in the same environment.

    Args:
        h (numpy.ndarray): The (n, n) one-body coefficients.
        w (numpy.ndarray): The (n, n, n, n) two-body coefficients of
            ``a+_p a+_q a_r a_s``.
        u (numpy.ndarray): The (n, n) matrix U.
        max_bytes (int | None): Limit on the bytes of the rotated two-body
            array and its work arrays, by default the physical memory.

    Returns:
        (h', w', unitarity_error): The rotated arrays and
            ``max |U^dagger U - I|``, which the caller compares with the
            deviation from orthogonality it accepts for U.

    Raises:
        ResourceLimitError: If ``4 * itemsize * n**4`` bytes exceed
            ``max_bytes``.
    """
    u = np.asarray(u)
    n = u.shape[0]
    itemsize = np.result_type(h, w, u).itemsize
    check_memory(4 * itemsize * n ** 4, max_bytes, "orbital rotation of the two-body integrals")
    left = u.conj() if np.iscomplexobj(u) else u
    rotated_h = left.T @ h @ u
    rotated_w = np.einsum("pqrs,pi,qj,rk,sl->ijkl", w, left, left, u, u, optimize=True)
    error = float(np.max(np.abs(left.T @ u - np.eye(n))))
    return rotated_h, rotated_w, error


def integral_rows(c0, h, w):
    """Return the rows of dense integral arrays: the scalar, then nonzero ``a+_p a_q``, then nonzero ``a+_p a+_q a_r a_s``.

    Each group lists its nonzero entries in C order. Reading the rows back
    with `integral_arrays`, or as the integral form of the Hamiltonian
    action, restores the same coefficients, because each index occurs once.
    """
    rows = [(c0, ())]
    for p, q in zip(*np.nonzero(h), strict=True):
        rows.append((h[p, q].item(), ((int(p), 1), (int(q), 0))))
    for p, q, r, s in zip(*np.nonzero(w), strict=True):
        rows.append((w[p, q, r, s].item(), ((int(p), 1), (int(q), 1), (int(r), 0), (int(s), 0))))
    return rows


@dataclass(frozen=True)
class UHFIntegrals:
    """Unrestricted integrals of an interleaved FCIDUMP in chemists' notation.

    ``aa[p,q,r,s] = (pq|rs)`` with all four orbitals alpha, ``bb`` all beta,
    and ``ab[p,q,r,s] = (p_alpha q_alpha | r_beta s_beta)``. ``nelec`` is
    ``(N_alpha, N_beta)`` and ``ecore`` the core energy.
    """

    h_alpha: np.ndarray
    h_beta: np.ndarray
    aa: np.ndarray
    ab: np.ndarray
    bb: np.ndarray
    norb: int
    nelec: tuple[int, int]
    ecore: float


def read_uhf_fcidump(path, *, max_bytes=None):
    """Read an FCIDUMP whose spin orbitals are interleaved.

    The header is the namelist that opens the file with ``&FCI`` and ends
    on the first line holding ``&END`` or ``/``, the two namelist
    terminators, and can span several lines. A ``!`` starts a comment that
    runs to the end of its line, and text after the terminator is not part
    of the header. ``NORB``, ``NELEC`` and ``MS2`` are read from the header
    outside its comments as integers in any letter case and spacing. As in
    a Fortran namelist read, a field assigned more than once takes its last
    value, and every one of its assignments must be an integer. The other
    fields, such as ``ORBSYM`` and ``ISYM``, are not used.
    ``NELEC = N_alpha + N_beta`` and ``MS2 = N_alpha - N_beta`` give
    ``N_alpha = (NELEC + MS2)/2`` and ``N_beta = (NELEC - MS2)/2``, which
    must be integers from 0 to ``NORB``.
    The records follow the terminator line. Each holds a value and four
    indices. A zero index names no orbital, and an orbital index i, from 1
    to ``2*NORB``, gives the spatial orbital ``(i-1)//2``, with beta for odd
    ``i-1``. A record has one of four forms:

    - ``0 0 0 0`` is the core energy.
    - ``i 0 0 0`` is the energy of spin orbital i, such as a Hartree-Fock
      eigenvalue. It is not a term of the Hamiltonian and is skipped.
    - ``i j 0 0`` is a one-body integral of one spin, symmetric in i and j.
    - ``i j k l`` is the integral ``(ij|kl)`` with i, j of one spin and
      k, l of one spin.

    A same-spin record fills its eight permutations, a mixed record the four
    within-pair permutations, and a beta-alpha record is stored as its
    alpha-beta transpose. Values are assigned, not summed, as in the reader
    of the published dataset (doi:10.5281/zenodo.23064186).

    Raises:
        ValueError: For a file that does not open with ``&FCI``, a header
            without a terminator or without ``NORB``, ``NELEC`` and ``MS2``
            as integers, ``NELEC`` and ``MS2`` that give no such
            populations, a record of another form or with an orbital index
            outside 1 to ``2*NORB``, and a record that mixes spins within
            one index pair. The message of a refused record gives its
            indices.
    """
    with open(path, encoding="utf-8") as stream:
        header = []
        for line in stream:
            # A namelist comment runs from ! to the end of its line and can hold / or a field name.
            line = line.split("!", 1)[0].upper()
            if not header:
                if not line.strip():
                    continue
                if not line.lstrip().startswith("&FCI"):
                    raise ValueError(f"{path} does not start with the FCIDUMP namelist &FCI")
            ends = [at for at in (line.find("&END"), line.find("/")) if at >= 0]
            header.append(line[:min(ends)] if ends else line)
            if ends:
                break
        else:
            raise ValueError(f"the FCIDUMP header of {path} ends without &END or /")
        text = " ".join(header)
        fields = {}
        for key in ("NORB", "NELEC", "MS2"):
            values = re.findall(rf"\b{key}\s*=\s*([^\s,/&]+)", text)
            if not values or not all(re.fullmatch(r"[+-]?\d+", value) for value in values):
                raise ValueError(f"the FCIDUMP header of {path} does not give {key} as an integer")
            # A namelist variable assigned more than once takes its last value.
            fields[key] = int(values[-1])
        norb, total, ms2 = fields["NORB"], fields["NELEC"], fields["MS2"]
        n_alpha, n_beta = (total + ms2) // 2, (total - ms2) // 2
        if (total + ms2) % 2 or not (0 <= n_alpha <= norb and 0 <= n_beta <= norb):
            raise ValueError(f"NELEC={total} and MS2={ms2} of {path} give no integer populations "
                             f"N_alpha = (NELEC + MS2)/2 and N_beta = (NELEC - MS2)/2 from 0 to NORB={norb}")
        check_memory(8 * (3 * norb ** 4 + 2 * norb ** 2), max_bytes, "UHF FCIDUMP integrals")
        h_alpha, h_beta = np.zeros((norb, norb)), np.zeros((norb, norb))
        aa, ab, bb = (np.zeros((norb,) * 4) for _ in range(3))
        ecore = 0.0

        def orbital(index):
            return (index - 1) // 2, bool((index - 1) % 2)

        for line in stream:
            parts = line.split()
            if not parts:
                continue
            value = float(parts[0])
            i, j, k, l = indices = tuple(int(x) for x in parts[1:5])
            # The form of a record is the number of orbital indices before its first zero: 0 is the core energy,
            # 1 an orbital energy, 2 a one-body and 4 a two-body integral. Zero has no orbital, so the form is fixed
            # before any index is looked up.
            given = next((at for at, index in enumerate(indices) if index == 0), 4)
            if given == 3 or any(indices[given:]):
                raise ValueError(f"record ({i},{j},{k},{l}) of {path} is none of the forms 0 0 0 0, i 0 0 0, "
                                 "i j 0 0 and i j k l")
            if not all(1 <= index <= 2 * norb for index in indices[:given]):
                raise ValueError(f"record ({i},{j},{k},{l}) of {path} has an orbital index outside 1 to "
                                 f"2*NORB = {2 * norb}")
            if given == 0:
                ecore = value
                continue
            if given == 1:
                continue
            (pi, bi), (pj, bj) = orbital(i), orbital(j)
            if given == 2:
                if bi != bj:
                    raise ValueError(f"one-body record ({i},{j}) mixes spins")
                target = h_beta if bi else h_alpha
                target[pi, pj] = target[pj, pi] = value
                continue
            (pk, bk), (pl, bl) = orbital(k), orbital(l)
            if bi != bj or bk != bl:
                raise ValueError(f"two-body record ({i},{j},{k},{l}) mixes spins within an index pair")
            if bi == bk:
                target, same = (bb if bi else aa), True
            else:
                target, same = ab, False
                if bi:
                    pi, pj, pk, pl = pk, pl, pi, pj
            perms = [(pi, pj, pk, pl), (pj, pi, pk, pl), (pi, pj, pl, pk), (pj, pi, pl, pk)]
            if same:
                perms += [(pk, pl, pi, pj), (pl, pk, pi, pj), (pk, pl, pj, pi), (pl, pk, pj, pi)]
            for index in perms:
                target[index] = value
    return UHFIntegrals(h_alpha, h_beta, aa, ab, bb, norb, (n_alpha, n_beta), ecore)


def uhf_rows(integrals, *, max_bytes=None):
    """Return rows of the unrestricted Hamiltonian with alpha orbitals in modes ``0..n-1`` and beta in ``n..2n-1``.

    With spin-orbital indices ``a = (p, sigma)``, the chemists' integrals
    define ``D[p sigma, r tau, q sigma, s tau] = (pq|rs)_{sigma tau}`` on the
    blocks alpha-alpha, alpha-beta, beta-alpha (the alpha-beta block with its
    pairs exchanged) and beta-beta, zero elsewhere.

    The operator
    ``(1/2) sum (pq|rs) a+_{p sigma} a+_{r tau} a_{s tau} a_{q sigma}`` pairs
    the integral with its simultaneous particle exchange and combines the
    two annihilation orders, which gives once, for ``a < b`` and ``i < j``,
    ``V_abij = D_abij - D_abji`` as the coefficient of ``a+_a a+_b a_j a_i``.
    These rows are already canonical, so the action does not antisymmetrize
    them again.

    One-body rows come from ``h = diag(h_alpha, h_beta)`` and the scalar is
    ``ecore``. Two-body rows are the nonzero ``V_abij`` in C order of
    ``(a, b, i, j)``.
    """
    n = integrals.norb
    check_memory(8 * 3 * (2 * n) ** 4, max_bytes, "UHF two-body tensor")
    h = np.zeros((2 * n, 2 * n))
    h[:n, :n], h[n:, n:] = integrals.h_alpha, integrals.h_beta
    direct = np.zeros((2 * n,) * 4)
    a, b = slice(0, n), slice(n, 2 * n)
    for left, right, tensor in ((a, a, integrals.aa), (a, b, integrals.ab),
                                (b, a, integrals.ab.transpose(2, 3, 0, 1)), (b, b, integrals.bb)):
        direct[left, right, left, right] = tensor.transpose(0, 2, 1, 3)
    v = direct - direct.swapaxes(2, 3)
    del direct
    rows = [(integrals.ecore, ())]
    for p, q in zip(*np.nonzero(h), strict=True):
        rows.append((h[p, q].item(), ((int(p), 1), (int(q), 0))))
    first, second, low, high = np.nonzero(v)
    keep = (first < second) & (low < high)
    for p, q, i, j in zip(first[keep], second[keep], low[keep], high[keep], strict=True):
        rows.append((v[p, q, i, j].item(), ((int(p), 1), (int(q), 1), (int(j), 0), (int(i), 0))))
    return rows
