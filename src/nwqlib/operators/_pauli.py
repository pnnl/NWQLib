"""Pauli coefficient summation, arithmetic on packed Pauli words and the action of a Pauli sum on states.

None of it uses Qiskit. The action works on tiles of coordinates, in
little-endian qubit order.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np

from nwqlib._limits import ResourceLimitError, exceeds, optional_limit
from nwqlib._numerics import stable_complex_sum
from .access import _check_bytes

# Tile length C of the label decoder, the product and grouping candidate
# blocks and the coordinate tiles of the action. The default C = 1024 is an
# engineering choice, not a scientific threshold. Changing C changes
# storage, not labels, order or scientific records.
_PAULI_TILE = 1024


def _label_bytes(rows, num_qubits):
    """Return the bytes that ``PauliTerms.labels`` checks for ``rows`` > 0 labels of ``num_qubits`` letters."""
    return rows * (num_qubits + 16) + num_qubits + 4 + min(rows, _PAULI_TILE) * (num_qubits + 25)


# i**e for e = 0..3, the same binary64 values as the Python powers 1j**e.
_PHASES = np.array([1j ** power for power in range(4)], dtype=np.complex128)


def _half_sum(left, right):
    """Finite componentwise average without overflowing or halving tiny peers."""
    result = np.empty_like(left)
    safe = np.maximum(np.abs(left), np.abs(right)) <= np.finfo(float).max/2
    result[safe] = (left[safe]+right[safe])*.5
    result[~safe] = left[~safe]*.5+right[~safe]*.5
    return result


def pauli_coefficients(matrix):
    """I/X/Y/Z block transform, without Qiskit, of a dense matrix whose size has already been checked.

    Labels proceed from the most significant qubit to the least significant.
    This function checks no limit. Each caller checks the transform's bytes
    and work against its own formula before the call. Only exact zero coefficients
    are omitted. The caller applies its own explicit pruning policy
    afterward.

    Returns the coefficients ``c_P = tr(P M)/D`` of ``M = sum_P c_P P``.
    Splitting M on its most significant qubit into blocks
    ``[[a, b], [c, d]]`` gives ``M = I (x) (a+d)/2 + X (x) (b+c)/2 +
    Y (x) i(b-c)/2 + Z (x) (a-d)/2``, applied recursively to the half-size
    blocks. All blocks at one level share a vectorized pass, avoiding a
    Python call for each of the 4**q leaves. The two active levels occupy
    O(D²) storage and the arithmetic is O(q*D²). Each component average uses
    ``_half_sum`` so finite entries near the binary64 maximum do not overflow.
    """
    coefficients = _block_transform(matrix)
    if coefficients is None:
        return ()
    width = matrix.shape[0].bit_length()-1
    # Half-label tables need O(q*D) characters. Joining two halves avoids
    # decoding q base-four digits in Python for each of the possible D² words.
    low_width = width//2
    low = tuple(map("".join, product("IXYZ", repeat=low_width)))
    high = low if width % 2 == 0 else tuple(map("".join, product("IXYZ", repeat=width-low_width)))
    low_bits, mask = 2*low_width, (1 << (2*low_width))-1
    return tuple(
        (high[int(index) >> low_bits]+low[int(index) & mask], complex(coefficients[index]))
        for index in np.flatnonzero(coefficients != 0)
    )


def pauli_coefficient_masks(matrix, *, max_bytes):
    """Return the nonzero coefficients of ``pauli_coefficients`` as packed masks, without labels.

    Returns ``(x, z, coefficients)``: uint64 X and Z masks of shape
    ``(R, W)`` with ``W = ceil(q/64)`` and the complex128 coefficients of
    the R nonzero words, in the order of ``pauli_coefficients``. Base-four
    digit j of a word's transform index, I, X, Y or Z as 0, 1, 2 or 3, is
    the letter of qubit j, so X and Y set bit j of x, and Y and Z bit j of
    z. The masks denote the same words as the labels in the convention of
    ``inputs.ingest_pauli_masks``, so ingesting them gives the operator and
    content hash of ingesting the labels.

    The caller checks the transform, 64*D**2 bytes for the D-by-D matrix,
    the two active levels and their componentwise temporaries, before the
    call. R is known only after the transform, so the packing stage is
    checked here against ``max_bytes`` (None is the physical memory) before
    any mask exists: the caller's matrix and the coefficient vector,
    32*D**2 bytes, and per word the flat index, the two mask rows, the
    selected coefficient and the per-qubit digit temporaries, (48+16W)*R
    bytes.
    """
    return _coefficient_masks(_block_transform(matrix), matrix.shape[0].bit_length()-1, max_bytes=max_bytes)


def _coefficient_masks(coefficients, width, *, max_bytes):
    """Pack the nonzero words of ``_block_transform`` output, or of None for a zero matrix, as ``pauli_coefficient_masks`` does.

    A caller that counts the nonzero words first packs them only when it
    needs the words, with the same byte check.
    """
    words = -(-width // 64)
    if coefficients is None:
        empty = np.zeros((0, words), dtype=np.uint64)
        return empty, empty.copy(), np.zeros(0, dtype=np.complex128)
    nonzero = coefficients != 0
    _check_bytes(32 * len(coefficients) + (48 + 16 * words) * int(np.count_nonzero(nonzero)), max_bytes,
                 "Pauli mask packing")
    index = np.flatnonzero(nonzero)
    del nonzero
    x, z = _index_masks(index, width)
    return x, z, coefficients[index]


def _index_masks(index, width):
    """Return the packed uint64 X and Z masks of the words at transform indices ``index`` of a width-qubit operator.

    Base-four digit j of an index, I, X, Y or Z as 0, 1, 2 or 3, is the
    letter of qubit j (``pauli_coefficient_masks``).
    """
    words = -(-width // 64)
    x = np.zeros((len(index), words), dtype=np.uint64)
    z = np.zeros((len(index), words), dtype=np.uint64)
    for qubit in range(width):
        digit = (index >> (2 * qubit)) & 3
        bit = np.uint64(1) << np.uint64(qubit % 64)
        x[:, qubit // 64] |= np.where((digit == 1) | (digit == 2), bit, np.uint64(0))
        z[:, qubit // 64] |= np.where(digit >= 2, bit, np.uint64(0))
    return x, z


def _inverse_block_transform(coefficients, width):
    """Return ``sum_P c_P P`` from the 4**width coefficients in transform-index order of ``_block_transform``.

    Each level rebuilds the blocks ``[[a, b], [c, d]]`` of the next larger
    size from the I, X, Y and Z blocks of ``_block_transform``:
    a = I + Z, d = I - Z, b = X - iY and c = X + iY. Two complex levels of
    d**2 entries are live at once, and the arithmetic is O(q*d**2).
    """
    blocks = np.asarray(coefficients, dtype=complex).reshape(-1, 1, 1)
    for _ in range(width):
        size = blocks.shape[-1]
        quads = blocks.reshape(-1, 4, size, size)
        identity, x, y, z = quads[:, 0], quads[:, 1], quads[:, 2], quads[:, 3]
        merged = np.empty((len(quads), 2 * size, 2 * size), dtype=complex)
        merged[:, :size, :size] = identity + z
        merged[:, size:, size:] = identity - z
        merged[:, :size, size:] = x - 1j * y
        merged[:, size:, :size] = x + 1j * y
        blocks = merged
    return blocks[0]


def _block_transform(matrix):
    """Return the complex128 coefficients of every Pauli word of ``matrix`` in transform-index order, or None when it is zero."""
    if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]
            or matrix.shape[0] < 1 or matrix.shape[0] & (matrix.shape[0]-1)):
        raise ValueError("Pauli block transform requires a square power-of-two matrix")
    width = matrix.shape[0].bit_length()-1
    if not np.any(matrix != 0):
        return None
    blocks = matrix[None, :, :]
    for _ in range(width):
        half = blocks.shape[-1]//2
        a, b = blocks[:, :half, :half], blocks[:, :half, half:]
        c, d = blocks[:, half:, :half], blocks[:, half:, half:]
        next_level = np.empty((len(blocks), 4, half, half), dtype=complex)
        for component in ("real", "imag"):
            aa, bb, cc, dd = (getattr(block, component) for block in (a, b, c, d))
            output = getattr(next_level, component)
            output[:, 0] = _half_sum(aa, dd)
            output[:, 1] = _half_sum(bb, cc)
            output[:, 3] = _half_sum(aa, -dd)
        # i(b-c)/2 rotates real and imaginary parts without a complex product.
        next_level[:, 2].real = _half_sum(c.imag, -b.imag)
        next_level[:, 2].imag = _half_sum(b.real, -c.real)
        blocks = next_level.reshape(-1, half, half)
    coefficients = blocks.reshape(-1)
    if not np.isfinite(coefficients).all():
        raise ValueError("Pauli block transform produced a nonfinite coefficient")
    return coefficients



def pc(words):
    """Population count summed over the final packed uint64-word axis, as int64.

    ``np.bitwise_count`` returns uint8 per word. The sum over all W words is
    accumulated in int64 before any subtraction, so multiword sums include
    every word and signed differences cannot wrap. Padding bits above the
    qubit width are zero, because input conversion rejects masks with such
    bits set.
    """
    return np.bitwise_count(words).sum(axis=-1, dtype=np.int64)


def product_words(xa, za, xb, zb):
    """Ordered product ``P_a P_b = i**e P(xa ^ xb, za ^ zb)`` of packed rows.

    Inputs broadcast on all but their final uint64-word axis. Bit j of a
    mask describes qubit j, the rightmost printed letter. x_j is set for
    X/Y and z_j for Z/Y. With ``y(x, z) = popcount(x & z)`` a row denotes
    ``P(x, z) = i**y X**x Z**z`` and ``P(x, z)|j> = i**y
    (-1)**popcount(j & z) |j XOR x>``. Moving the left Z factors through the
    right X factors gives ``e = y_a + y_b + 2*popcount(za & xb)
    - popcount((xa ^ xb) & (za ^ zb))`` modulo four, where the last term
    converts ``X**x Z**z = i**(-popcount(x & z)) P(x, z)``. Popcounts are
    added over all packed words before the reduction. The orientation
    matters: XZ = -iY, ZX = iY, XY = iZ and YX = -iZ.

    Returns:
        (x, z, phase): product masks and the complex128 factors ``i**e``,
        the same binary64 values as the Python powers ``1j**e``.
    """
    x, z = xa ^ xb, za ^ zb
    exponent = (pc(xa & za) + pc(xb & zb) + 2 * pc(za & xb) - pc(x & z)) & 3
    return x, z, _PHASES[exponent]


def anticommutes(xa, za, xb, zb):
    """Whether packed rows anticommute: odd ``popcount(xa & zb) + popcount(za & xb)``."""
    return ((pc(xa & zb) + pc(za & xb)) & 1).astype(bool)


def qwc(xa, za, xb, zb):
    """Whether packed rows are qubit-wise compatible, over the final word axis.

    With ``overlap = (xa | za) & (xb | zb)`` the rows are QWC exactly when
    every packed word of ``overlap & ((xa ^ xb) | (za ^ zb))`` is zero. For a
    QWC group, the OR of its member masks is its accumulated basis, and a
    new term need only pass this test against that basis.
    """
    overlap = (xa | za) & (xb | zb)
    return ~np.any(overlap & ((xa ^ xb) | (za ^ zb)), axis=-1)


def _product_tile(left, right):
    """Candidate block length C = min(max(M, K), 1024) of an M-by-K Pauli product, 0 when empty."""
    return min(max(left, right), _PAULI_TILE) if left * right else 0


def pauli_product_requirements(left, right, words):
    """Bytes that PauliTerms.product checks for an ordered product of M = left and K = right rows.

    With N = MK output terms, W = words packed words per mask and the block
    length ``C = min(max(M, K), 1024)``, the output plus its immutable
    copy take ``2N(16W+16)`` bytes, and a conservative upper bound of
    ``64CW + 128C`` bytes on the scratch arrays covers two result masks,
    intermediate masks and popcounts, signed exponent vectors and
    coefficient temporaries of one block, released before the next. The
    total is ``2N(16W+16) + 64CW + 128C``. An empty product reserves 0.
    PauliTerms.product checks this formula, and
    FactorizedOperatorProduct.expansion_requirements counts it for each
    Pauli product of a chain, so the two cannot differ.
    """
    count = left * right
    tile = _product_tile(left, right)
    return 2 * count * (16 * words + 16) + 64 * tile * words + 128 * tile


class PauliTerms:
    """Immutable packed Pauli table, a Pauli sum stored as X and Z bit masks with complex coefficients.

    [`pauli_table`][nwqlib.operators.inputs.pauli_table] and
    `OperatorInput.pauli_terms()` return it, and constructing it directly
    raises `TypeError`. M is the number of rows, `len(table)`, and q is
    `num_qubits`.

    Row ``(x, z)`` denotes the word ``i**popcount(x & z) X**x Z**z``, so a
    qubit with both bits set carries Y itself and the stored coefficient
    multiplies the canonical I/X/Y/Z label. Bit b of mask word j refers to
    qubit `64*j + b`, so word j covers qubits `64*j` through `64*j+63`.

    Code that works on packed masks reads these fields and should not call
    ``labels()``. The functions ``pc``, ``product_words``, ``anticommutes``
    and ``qwc`` of the module ``nwqlib.operators._pauli`` operate on rows of
    ``x`` and ``z`` and broadcast over leading axes. ``apply_terms`` of the
    same module acts with a single-word table on a state or a block of
    state columns.

    The raw layout is `M*(16*W+16)` bytes, with `W=ceil(q/64)`. Python
    object overhead is outside logical byte limits. Product tables keep pair
    order and duplicates, so a later sum can accumulate all contributions
    only once.

    **Storage.** A table built in memory holds copies of its arrays in
    immutable ``bytes`` objects, and a table loaded from a saved archive
    holds the archive's read-only memory-mapped arrays without copying
    them. Each read of ``x``, ``z`` or ``coefficients`` returns a new
    read-only view with its own dtype and shape. The table keeps its own
    headers, and no attribute can be assigned.

    Attributes:
        num_qubits: Positive number of qubits, with qubit zero rightmost.
        x: uint64 X (flip) mask words, shape (M,W).
        z: uint64 Z (phase) mask words, shape (M,W).
        coefficients: complex128 coefficients, shape (M,).
    """

    __slots__ = ("num_qubits", "_x", "_z", "_coefficients")

    def __init__(self, *args, **kwargs):
        raise TypeError("Pauli tables require bounded input admission")

    @classmethod
    def _snapshot(cls, num_qubits, x, z, coefficients):
        """Build a table from read-only byte copies, so later changes to the caller's arrays cannot reach it."""
        instance = object.__new__(cls)
        object.__setattr__(instance, "num_qubits", num_qubits)
        for name, array in (("_x", x), ("_z", z), ("_coefficients", coefficients)):
            # reshape gives a private header above the frombuffer root, which later views take as their base.
            frozen = np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)
            object.__setattr__(instance, name, frozen)
        return instance

    @classmethod
    def _from_saved(cls, num_qubits, x, z, coefficients):
        """Hold arrays without copying them, each under the table's own header.

        The arrays are ones that a saved archive maps read-only, or fresh
        arrays that no other owner keeps or changes.
        """
        instance = object.__new__(cls)
        object.__setattr__(instance, "num_qubits", num_qubits)
        for name, array in (("_x", x), ("_z", z), ("_coefficients", coefficients)):
            object.__setattr__(instance, name, array.view())
        return instance

    # Each read returns a new view, so a change to its dtype or shape cannot reinterpret the stored table.
    @property
    def x(self):
        return self._x.view()

    @property
    def z(self):
        return self._z.view()

    @property
    def coefficients(self):
        return self._coefficients.view()

    def __setattr__(self, name, value):
        raise AttributeError("a PauliTerms table cannot be changed")

    def __delattr__(self, name):
        raise AttributeError("a PauliTerms table cannot be changed")

    def __reduce__(self):
        # New views, so the returned arrays' headers are not the stored ones. Unpickling copies the
        # arrays into new bytes storage again.
        return _pauli_terms, (self.num_qubits, self._x.view(), self._z.view(), self._coefficients.view())

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __len__(self):
        return len(self._coefficients)

    def labels(self, *, max_bytes=None):
        """Return the ``(label, coefficient)`` pairs in table order.

        The code ``x_bit + 2*z_bit`` indexes ``b"IXZY"`` (I, X, Z, Y for
        0..3), and bits are written from q-1 down to 0, so qubit zero stays
        the rightmost letter. An empty table returns ``()`` and counts
        nothing. The returned tuple belongs to the caller and is not cached
        by the table.

        The labels are decoded in tiles of ASCII columns. In addition to the
        returned logical payload ``M*(q+16)``, a tile of t rows sets aside
        ``t*(q+25)+q+4`` bytes on a 64-bit machine for the character table,
        word/code buffers and one transient encoded row. Python object
        headers are not counted by this byte formula. Decoding visits
        `M*(q+1)` entries.

        **Byte count.** A tile of ``t = min(M, C)`` rows, with C = 1024,
        holds these arrays, ``tq + 16t + 8t + t = t(q+25)`` bytes with an
        eight-byte intp:

        - one (t, q) uint8 character table
        - two t-entry uint64 word buffers
        - one t-entry intp code buffer
        - one t-entry uint8 output column

        The alphabet takes four bytes, and one row converted to ``bytes``
        adds q transient bytes. The checked total is therefore
        ``M(q+16) + t(q+25) + q + 4`` for M > 0, checked before the first
        tile is allocated.

        Args:
            max_bytes (int | None): Byte limit of the returned labels and
                the decoding workspace, checked before decoding. Default
                `None`, the physical memory.

        Returns:
            labels (tuple[tuple[str, complex], ...]): One `(label,
                coefficient)` pair per row, in table order, with qubit 0 as
                the rightmost letter.

        Raises:
            ValueError: For a nonempty table, if `max_bytes` is neither None
                nor a positive integer, or if the checked bytes exceed it.
        """
        m, q = len(self), self.num_qubits
        if m == 0:
            return ()
        tile = min(m, _PAULI_TILE)
        _check_bytes(_label_bytes(m, q), max_bytes, "Pauli labels")
        alphabet = np.frombuffer(b"IXZY", dtype=np.uint8)
        result = []
        for start in range(0, m, tile):
            stop = min(m, start + tile)
            t = stop - start
            letters = np.empty((t, q), dtype=np.uint8)
            xx = np.empty(t, dtype=np.uint64)
            zz = np.empty(t, dtype=np.uint64)
            index = np.empty(t, dtype=np.intp)
            char = np.empty(t, dtype=np.uint8)
            for col, bit in enumerate(range(q - 1, -1, -1)):
                np.right_shift(self.x[start:stop, bit // 64], np.uint64(bit % 64), out=xx)
                np.bitwise_and(xx, np.uint64(1), out=xx)
                np.right_shift(self.z[start:stop, bit // 64], np.uint64(bit % 64), out=zz)
                np.bitwise_and(zz, np.uint64(1), out=zz)
                np.left_shift(zz, np.uint64(1), out=zz)
                np.bitwise_or(xx, zz, out=xx)
                np.copyto(index, xx, casting="unsafe")
                # Every index is in 0..3, so clip leaves it unchanged and
                # avoids take's exception-buffering route.
                np.take(alphabet, index, out=char, mode="clip")
                letters[:, col] = char
            for row, coefficient in zip(letters, self.coefficients[start:stop], strict=True):
                result.append((row.tobytes().decode("ascii"), complex(coefficient)))
            del letters, xx, zz, index, char, row
        return tuple(result)

    def product(self, other, *, max_bytes=None):
        """Return the ordered product P*Q, without pruning and without summing identical words.

        A packed row denotes ``i**popcount(x & z) X**x Z**z``. Ordered
        multiplication XORs the masks and multiplies the coefficients by
        ``i**e``, where, modulo four,

            e = popcount(xa & za) + popcount(xb & zb) + 2*popcount(za & xb)
                - popcount((xa ^ xb) & (za ^ zb))

        Popcounts include every packed word (``product_words``).

        For a left table P of M rows and a right table Q of K rows, with W
        mask words per row, output row ``i*K+j`` holds left row i times
        right row j, without combining duplicate products. Each coefficient
        is ``(c_i*c_j)*1j**e`` in that order, as a scalar loop would form
        it.

        One row of the shorter table is multiplied by blocks of at most C
        rows of the longer one, with ``C = min(max(M, K), 1024)``, and the
        products of a block are written to their rows ``i*K+j``.

        The `N=M*K` output terms, their immutable copy and the scratch
        arrays of one block, in total ``2N(16W+16) + 64CW + 128C`` bytes,
        are checked against ``max_bytes`` before enumeration. An empty
        product sets aside no bytes. The work formula `N*(W+1)` counts
        word-pair visits and coefficients (constant arithmetic per visit),
        not CPU instructions.

        Args:
            other (PauliTerms): The right factor Q, with the same
                `num_qubits`.
            max_bytes (int | None): Byte limit, checked before the product
                is formed. Default `None`, the physical memory.

        Returns:
            table (PauliTerms): The M*K product rows, row ``i*K+j`` being
                left row i times right row j.

        Raises:
            ValueError: If `other` is not a PauliTerms of the same width,
                `max_bytes` is neither None nor a positive integer or the
                product exceeds it, or a product coefficient is not finite.
        """
        if not isinstance(other, PauliTerms) or self.num_qubits != other.num_qubits:
            raise ValueError("Pauli product requires equal qubit widths")
        w, m, k = self.x.shape[1], len(self), len(other)
        count = m * k
        tile = _product_tile(m, k)
        _check_bytes(pauli_product_requirements(m, k, w), max_bytes, "Pauli product")
        x, z = np.empty((count, w), dtype=np.uint64), np.empty((count, w), dtype=np.uint64)
        coefficients = np.empty(count, dtype=np.complex128)
        if count == 0:
            return self._snapshot(self.num_qubits, x, z, coefficients)
        if k >= m:
            for i in range(m):
                for start in range(0, k, tile):
                    stop = min(k, start + tile)
                    rows = slice(i * k + start, i * k + stop)
                    x[rows], z[rows], phase = product_words(
                        self.x[i], self.z[i], other.x[start:stop], other.z[start:stop])
                    coefficients[rows] = self.coefficients[i] * other.coefficients[start:stop] * phase
        else:
            for j in range(k):
                for start in range(0, m, tile):
                    stop = min(m, start + tile)
                    rows = slice(start * k + j, stop * k, k)
                    x[rows], z[rows], phase = product_words(
                        self.x[start:stop], self.z[start:stop], other.x[j], other.z[j])
                    coefficients[rows] = self.coefficients[start:stop] * other.coefficients[j] * phase
        if not np.isfinite(coefficients).all():
            raise ValueError("Pauli product coefficients must be finite")
        return PauliTerms._snapshot(self.num_qubits, x, z, coefficients)

    def group(self, *, strategy, max_bytes=None, max_comparisons=None, limit_name="max_comparisons"):
        """Partition the terms deterministically into first-fit qubit-wise commuting (QWC) or commuting groups.

        QWC compares each term with the group's accumulated basis, while
        general commutation compares it with each group member. General
        groups are algebraic partitions, not QWC measurement settings.

        For two words with packed X/Z masks (x1, z1) and (x2, z2), they
        commute exactly when ``popcount(x1 & z2) + popcount(z1 & x2)`` is
        even (``anticommutes``).

        A word with masks (x, z) is qubit-wise compatible with a QWC group
        whose basis masks are (bx, bz) when
        ``overlap & ((x ^ bx) | (z ^ bz))`` is zero in every word, with
        ``overlap = (x | z) & (bx | bz)`` (``qwc``). On success the basis
        ``(bx, bz)`` is updated by OR.

        **Memory.** Let M = L be the number of input terms, W the number of
        uint64 words per mask and t the length of a comparison block.
        Grouping stores ordered member indices and QWC basis masks, then
        tests the comparisons in blocks of at most t. The block length is
        ``t = min(M, C)`` with C = 1024, so the memory limit never changes
        the blocks or the comparison count.

        For M > 1 grouping sets aside ``M*(16*W+16)+64*t*W+64*t+32*W`` bytes
        of logical buffers. Grouping raises `ValueError` for a table whose
        buffer bytes exceed ``max_bytes``. These bytes cover:

        - two M-by-W basis arrays and two M-entry membership sequences
          (``M(16W+16)``)
        - four t-by-W uint64 arrays of one comparison block, their t-entry
          reductions and, for commuting groups, the gathered member rows,
          masks and popcounts (``64tW + 64t``)
        - the scalar term masks (``32W``)

        **Comparison count.** QWC compares group masks, while general
        commuting groups compare members. ``comparison_count`` counts every
        comparison evaluated. It counts all comparisons in the evaluated
        blocks. For L input terms it is at most L(L-1)/2. General commuting
        grouping counts the member-pair tests it performs and can reach the
        quadratic count even with one group. The groups partition the
        preceding terms, and each member is evaluated at most once for each
        new term, so the total is at most ``L(L-1)/2``.

        **Comparison limit.** With an explicit ``max_comparisons``, grouping
        checks each block of comparisons against it before evaluating the
        block. The next block is evaluated only if
        ``C_so_far + charge <= max_comparisons``, where ``C_so_far`` is the
        count already accepted and ``charge`` is the number of comparisons in
        the next block. The `ValueError` raised otherwise names the
        comparisons already counted, the comparisons of the next block and
        the limit. Later steps that use the same option check their own
        counts separately.

        A caller that passes a Method field as ``max_comparisons`` passes
        that field's name as ``limit_name``, such as
        ``"FixedGCIM.max_analysis_work"``, and the error message names it.

        **QWC count bound.** If ``g_i`` is the number of groups present
        before term i, indexed from zero, ``g_0 = 0`` and a QWC pass costs at
        most ``sum_i g_i`` comparisons. Forming all G final groups as early
        as possible maximizes every ``g_i``, giving ``0+1+...+(G-1)+(L-G)G``.
        For a nonempty table the count is at most ``LG - G(G+1)/2 < LG``. The
        inequality ``g_i <= i`` gives ``L(L-1)/2``. When every term fits one
        group the count is ``L-1``.

        An empty table makes no comparisons.

        A block that contains the first compatible group is still counted in
        full, so the count can exceed a scalar early-exit count. With ``j_i``
        the zero-based first compatible group and t the block length, term i
        costs ``min(g_i, t*(floor(j_i/t)+1))`` when a compatible group exists
        and ``g_i`` otherwise.

        Args:
            strategy (str): `"qwc"` for qubit-wise commuting groups or
                `"commuting"` for general commuting groups.
            max_bytes (int | None): Byte limit of the grouping arrays,
                checked before grouping. Default `None`, the physical memory.
            max_comparisons (int | None): Positive limit on the counted
                comparisons. Default `None`, no limit.
            limit_name (str): Name of the caller's option that supplies
                `max_comparisons`, used in the error message. Default
                `"max_comparisons"`.

        Returns:
            grouping (PauliGrouping): Its `groups` holds the original row
                indices of each group, in first-fit and member order, and
                its `comparison_count` is the number of QWC group masks or
                commuting member pairs compared, including every
                comparison of an evaluated block. The comparison count is
                not a measurement count.

        Raises:
            ValueError: If `strategy` is another value, `max_bytes` or
                `max_comparisons` is neither None nor a positive integer, the
                grouping arrays exceed `max_bytes`, or the next block of
                comparisons would exceed `max_comparisons`.
        """
        if strategy not in ("qwc", "commuting"):
            raise ValueError("grouping strategy must be qwc or commuting")
        m, w = len(self), self.x.shape[1]
        max_comparisons = optional_limit(max_comparisons, limit_name)
        tile = max(1, min(m, _PAULI_TILE))
        fixed = m * (16 * w + 16) + 32 * w if m else 0
        _check_bytes(fixed + (64 * tile * w + 64 * tile if m > 1 else 0), max_bytes, "Pauli grouping")
        groups = []
        comparisons = 0

        def admit(charge):
            nonlocal comparisons
            total = comparisons + charge
            if exceeds(total, max_comparisons):
                raise ResourceLimitError(
                    f"Pauli grouping exceeds {limit_name}={max_comparisons}: "
                    f"grouping used={comparisons}, next charge={charge}. "
                    f"Increase {limit_name} or reduce the term population.")
            comparisons += charge

        admit(0)
        if strategy == "qwc":
            bx, bz = np.empty((m, w), dtype=np.uint64), np.empty((m, w), dtype=np.uint64)
            for i in range(m):
                found = None
                for start in range(0, len(groups), tile):
                    stop = min(len(groups), start + tile)
                    admit(stop - start)
                    compatible = qwc(self.x[i], self.z[i], bx[start:stop], bz[start:stop])
                    if compatible.any():
                        found = start + int(np.argmax(compatible))
                        break
                if found is None:
                    found = len(groups)
                    groups.append([])
                    bx[found], bz[found] = self.x[i], self.z[i]
                else:
                    bx[found] |= self.x[i]
                    bz[found] |= self.z[i]
                groups[found].append(i)
        else:
            for i in range(m):
                for group in groups:
                    for start in range(0, len(group), tile):
                        members = group[start:start + tile]
                        admit(len(members))
                        if anticommutes(self.x[i], self.z[i], self.x[members], self.z[members]).any():
                            break
                    else:
                        group.append(i)
                        break
                else:
                    groups.append([i])
        return PauliGrouping(tuple(tuple(group) for group in groups), comparisons)


def _pauli_terms(num_qubits, x, z, coefficients):
    """Rebuild a pickled ``PauliTerms`` table (``PauliTerms.__reduce__``)."""
    return PauliTerms._snapshot(num_qubits, x, z, coefficients)


@dataclass(frozen=True, slots=True)
class PauliGrouping:
    """Partition of a Pauli table into QWC or commuting groups, in first-fit order.

    Its comparison count is not a measurement count.

    Attributes:
        groups: Original table indices, in first-fit and member order.
        comparison_count: Number of QWC group masks or commuting member pairs compared, including every comparison of an evaluated block.
    """

    groups: tuple[tuple[int, ...], ...]
    comparison_count: int


def _pauli_masks(label: str) -> tuple[int, int, int]:
    """Return flip mask, phase mask, and Y count in Qiskit little-endian order."""
    flip_mask = phase_mask = y_count = 0
    for qubit, factor in enumerate(reversed(label)):
        if factor in "XY":
            flip_mask |= 1 << qubit
        if factor in "YZ":
            phase_mask |= 1 << qubit
        if factor == "Y":
            y_count += 1
    return flip_mask, phase_mask, y_count


def combine_terms(terms):
    """Sum the coefficients of identical labels in a finite sequence of terms, keeping every nonzero residue.

    Terms with identical labels are summed with ``stable_complex_sum``, which
    keeps a small nonzero residue of near cancellation. Only a sum that is
    exactly zero is removed.
    """
    buckets = {}
    for label, coefficient in terms:
        value = complex(coefficient)
        if not np.isfinite(value):
            raise ValueError("Pauli coefficients must be finite")
        buckets.setdefault(label, []).append(value)
    combined = []
    for label, values in buckets.items():
        value = stable_complex_sum((v.real for v in values), (v.imag for v in values))
        if value != 0.0:
            combined.append((label, value))
    return tuple(combined)


def _rotate(value, exponent):
    """Return ``value * i**exponent`` as an exact component permutation or negation."""
    return (value, complex(-value.imag, value.real), -value, complex(value.imag, -value.real))[exponent & 3]


def pauli_action_requirements(rows, terms, flips, columns=1, *, complex_input=False, label_width=None):
    """Return the ``(bytes, work)`` allowances for one ``apply_terms`` call.

    N = rows, b = columns >= 1, L = terms (including stored zeros),
    g = flips >= the number of distinct flip masks, and t = min(N, C),
    where C = _PAULI_TILE. The caller supplies checked dimensions and
    a valid upper bound on the number of groups. A single-word N-coordinate action
    can use g = min(L, N) from counts alone. This helper reads no table.

    Bytes are ``(33 if complex_input else 49)*N*b + 254*L + 1282
    + max(9*L, (64+32*b)*t)``. Input, output and a finite-mask reserve
    occupy 33Nb. A possible conversion to complex128 adds 16Nb, whose
    result stays live throughout the action. Set complex_input=True
    only for an already complex128 input. An existing out buffer counts
    as the resident output. The formula reserves at most 16 bytes per input
    or output entry, which covers the float64 and complex128 entries that
    the callers pass.

    ``apply_terms`` groups the rows in Python containers, a dict from
    each flip key to a list of member indices and a list of rotated
    complex coefficients, which stay live through the tiles. On CPython
    3.12 with 64-bit flip keys and one group per row, tracemalloc
    measured their peak at most 254 bytes per row from 6 to 300,000 rows
    and at most 1,282 bytes in all for 1 to 5 rows
    (``_projected_workspace`` in ``nwqlib._quantum_readout``), so
    254L + 1282 bounds them. Merging rows into fewer groups removes lists
    and dict entries and adds only list slots, so one group per row is
    the largest case and g does not enter the bytes. Revisit when the
    grouping of ``apply_terms`` or the Python version changes.
    Forming the Y counts holds an 8L AND array beside an L-byte popcount
    array. Both are released before the grouped tiles. The larger of the
    grouped (64+16b)t and ordered-retry (64+32b)t buffers therefore
    shares a maximum with 9L.
    If label_width=q is supplied, add 32L for the packed x, z and
    coefficient arrays. Those arrays stay live through both phases.

    Work is ``(L+g) + 3*L + N*(L+g*b+b) + N*b + L*N*b``. Metadata
    visits L+g and the AND, popcount and rotation visits 3L precede
    the grouped term-phase and group-column work N*(L+g*b), plus its
    output zero fill Nb. The possible ordered retry adds Nb+LNb.
    The 3L preprocessing work is independent of b. Labels add L*(q+1) work.
    The retry is reserved in full because grouping can fail late.

    These are conservative counts of passes over the data and of buffer
    bytes, including an overestimate for empty tables. They exclude the
    caller's packed table or labels, workspace allocated inside NumPy and
    the resident memory of the process.
    """
    if type(columns) is not int or columns < 1:
        raise ValueError("a Pauli action requires at least one state column")
    n, b, tile = rows, columns, min(rows, _PAULI_TILE)
    size = (
        (33 if complex_input else 49) * n * b
        + 254 * terms + 1282
        + max(9 * terms, (64 + 32 * b) * tile)
    )
    work = (
        (terms + flips) + 3 * terms
        + n * (terms + flips * b + b)
        + n * b + terms * n * b
    )
    if label_width is not None:
        size += 32 * terms
        work += terms * (label_width + 1)
    return size, work


def _grouped_pass(groups, rotated, phase_masks, columns, result, tile):
    """Accumulate each flip group's tiled diagonal action into result, and return False after overflow.

    For each group and coordinate tile the diagonal ``sum_t rotated[t] *
    (-1)**popcount(k & z_t)`` is summed in member order, the source rows
    ``k XOR f`` are gathered once for all columns, multiplied by it and added
    to the output rows k. Overflow or an invalid operation stops the pass
    and returns False, and the tile arrays are released with this frame.
    """
    dimension = len(result)
    try:
        with np.errstate(over="raise", invalid="raise"):
            for flip, members in groups.items():
                for start in range(0, dimension, tile):
                    k = np.arange(start, min(dimension, start + tile), dtype=np.uint64)
                    diagonal = np.zeros(k.size, dtype=np.complex128)
                    for t in members:
                        signs = 1 - 2 * (np.bitwise_count(k & phase_masks[t]) & 1).astype(np.int8)
                        diagonal += rotated[t] * signs
                    block = columns[(k ^ np.uint64(flip)).astype(np.intp)]
                    block *= diagonal[:, None]
                    result[start:start + k.size] += block
                    del block, diagonal, k
    except FloatingPointError:
        return False
    return True


def apply_terms(
    terms,
    state: np.ndarray,
    *,
    num_qubits: int,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Apply a Pauli sum to one state or a block of state columns.

    Terms with the same flip mask share a diagonal phase sum and one gather
    of the state rows. For N coordinates, b columns, L terms and G distinct
    flip masks, the arithmetic costs O(LN + GNb). Coordinate tiles bound
    the temporary arrays. Grouping changes summation order, so results
    agree with the termwise formula within floating-point error rather than
    necessarily bit for bit. An overflow in grouped arithmetic retries the
    original term order.

    ``terms`` is a single-word ``PauliTerms`` table or an iterable of
    ``(label, value)`` pairs, which is packed once (32L bytes). Each label
    must be a string of exactly num_qubits letters from IXYZ, qubit zero
    rightmost, and any other label raises ValueError naming it. ``state``
    has shape (N,) or (N, b) with ``N = 2**num_qubits`` and b >= 1. A
    float input is converted to complex128 once. ``out`` must have the
    same shape, a complex dtype and no overlap with the input. It is
    zero-filled and returned.

    For a Pauli word with X/Z masks x and z, put ``y = popcount(x & z)``
    and ``P(x, z) = i**y X**x Z**z``, with i the imaginary unit. On a basis
    coordinate j it acts as ``P|j> = i**y (-1)**popcount(j & z) |j XOR x>``.
    Let ``c_t`` be the coefficient of term t, with masks ``x_t``, ``z_t``
    and Y count ``y_t``, and let A be their Pauli sum and V the input state
    block. For each distinct flip f, the diagonal at destination coordinate
    k is
    ``d_f(k) = sum_{t: x_t=f} c_t (-i)**y_t (-1)**popcount(k & z_t)`` and
    ``(A V)[k, :] = sum_f d_f(k) V[k XOR f, :]``, because the parity of
    ``(k XOR f) & z`` is that of ``k & z`` plus ``f & z`` and
    ``popcount(f & z) = y``. A Y term on ``|0>`` gives +i at destination 1.
    Groups are built once in first-occurrence order and keep member order.
    Each diagonal entry is computed once per tile and shared by all b
    columns, with b, L and N as defined above. For b = 1 the phase sum
    still does O(LN) work. The saving is fewer state gathers and their
    reuse across columns. Empty tables return zero. Terms with f = 0
    share the identity permutation.

    Rounding for nonempty tables and complex128 output uses G as defined
    above. With ``u = 2**-53``, ``gamma_r = r*u/(1-r*u)`` for a nonnegative
    operation count r with ``r*u < 1``, ``C1 = sum abs(c_t)``,
    ``m*`` the largest group size, ``mu = sqrt(2)*gamma_2``, finite
    intermediate results, normal nonzero products, round to nearest and
    ``(L+G+m*)u < 1``, let ``Y_old`` and ``Y_group`` be the termwise and
    grouped results, respectively, and use the Frobenius norm ``||.||_F``.
    Then ``||Y_old - AV||_F <= e_o*C1*||V||_F`` with
    ``e_o = (1+mu)(1+gamma_(L-1)) - 1`` and
    ``||Y_group - AV||_F <= e_g*C1*||V||_F`` with
    ``e_g = (1+gamma_(m*-1))(1+mu)(1+gamma_(G-1)) - 1``, so the grouped and
    termwise results differ by at most ``(e_o+e_g)*C1*||V||_F`` (to first
    order ``[L + m* + G - 3 + 4*sqrt(2)]u C1 ||V||_F``). For a group f
    containing ``m_f`` terms, its diagonal sum errs by at most
    ``gamma_(m_f-1)*sum_group abs(c_t)``. A permutation preserves the state
    norm, the complex product adds mu, and the group errors add by the
    triangle inequality. Quarter turns and sign changes are exact. Since
    ``m* + G - 2 <= L - 1``, ``e_g <= e_o``. With gradual underflow and
    ``(L+G+4)*u < 1``, add
    ``4*(L+G)*eta*sqrt(N*b)/(1-(L+G+4)*u)``, ``eta = 2**-1074``, per action
    (flush-to-zero excluded). Summing coefficients first can overflow
    where the termwise products are finite (two ``DBL_MAX`` identity
    terms on amplitudes near 1e-308), so an overflow or invalid result in
    grouped arithmetic retries the original ordered action once. An
    ordered result that also overflows stays nonfinite.

    Memory: the input and output of 16Nb bytes each, O(L) group metadata
    and at most ``(64+16b)C`` explicit scratch bytes per tile of length C
    (``(64+32b)C`` on the ordered retry), never a full diagonal.
    ``pauli_action_requirements`` states the checked upper bound.
    """
    if (isinstance(num_qubits, (bool, np.bool_)) or not isinstance(num_qubits, (int, np.integer))
            or not 0 <= num_qubits < 63):
        raise ValueError("full-state Pauli action requires 0 <= num_qubits < 63")
    num_qubits = int(num_qubits)
    vector = np.asarray(state, dtype=np.complex128)
    dimension = 1 << num_qubits
    if vector.ndim not in (1, 2) or vector.shape[0] != dimension:
        raise ValueError("state length must match the Pauli operator qubit count")
    if vector.ndim == 2 and vector.shape[1] < 1:
        raise ValueError("a state block requires at least one column")
    if out is None:
        output = np.zeros(vector.shape, dtype=np.complex128)
    else:
        output = np.asarray(out)
        if output.shape != vector.shape or output.dtype.kind != "c":
            raise ValueError("out must be a complex state-sized buffer")
        if np.may_share_memory(output, vector):
            raise ValueError("out must not overlap the input state")
        output.fill(0.0)
    if isinstance(terms, PauliTerms):
        if terms.num_qubits != num_qubits or terms.x.shape[1] != 1:
            raise ValueError("full-state action requires a matching single-word Pauli table")
        flips, phase_masks, coefficients = terms.x[:, 0], terms.z[:, 0], terms.coefficients
    else:
        terms = tuple(terms)
        flips = np.empty(len(terms), dtype=np.uint64)
        phase_masks = np.empty(len(terms), dtype=np.uint64)
        coefficients = np.empty(len(terms), dtype=np.complex128)
        for index, (label, value) in enumerate(terms):
            # _pauli_masks reads any other letter as I and a short label as
            # acting on the low qubits, so the label is checked here first.
            if not isinstance(label, str) or len(label) != num_qubits or set(label) - set("IXYZ"):
                raise ValueError(f"Pauli label {label!r} must have num_qubits={num_qubits} IXYZ letters")
            flip, phase, _ = _pauli_masks(label)
            flips[index], phase_masks[index], coefficients[index] = flip, phase, complex(value)
    if len(coefficients) == 0:
        return output
    columns = vector if vector.ndim == 2 else vector[:, None]
    result = output if output.ndim == 2 else output[:, None]
    # Group metadata: member indices (8L), rotated coefficients (16L) and
    # the flip keys (8G). Each term's Y count is formed again on the retry.
    groups = {}
    for index, flip in enumerate(flips):
        groups.setdefault(int(flip), []).append(index)
    rotated = [_rotate(complex(c), -int(count))
               for c, count in zip(coefficients, np.bitwise_count(flips & phase_masks), strict=True)]
    tile = min(dimension, _PAULI_TILE)
    if _grouped_pass(groups, rotated, phase_masks, columns, result, tile):
        return output
    # Grouped coefficient sums can overflow even when c_t*v is finite. The
    # grouped tile arrays were released with the pass before this retry.
    result.fill(0.0)
    with np.errstate(over="ignore", invalid="ignore"):
        for t in range(len(coefficients)):
            phase = _rotate(complex(coefficients[t]), int(np.bitwise_count(flips[t] & phase_masks[t])))
            for start in range(0, dimension, tile):
                k = np.arange(start, min(dimension, start + tile), dtype=np.uint64)
                signs = 1 - 2 * (np.bitwise_count(k & phase_masks[t]) & 1).astype(np.int8)
                block = phase * columns[start:start + k.size]
                block *= signs[:, None]
                result[(k ^ flips[t]).astype(np.intp)] += block
                del block, k
    return output
