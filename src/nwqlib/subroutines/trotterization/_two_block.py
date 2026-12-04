"""Fourth-order Suzuki bound for two contiguous qubit-wise commuting groups."""

from fractions import Fraction
from struct import calcsize
from sys import getsizeof

from nwqlib._limits import ResourceLimitError, check_memory, exceeds


def two_block_work(terms, width):
    """Return the work units of the two-block site passes, 3*m*(q + 1) + 4*q for m terms on q qubits."""
    return 3 * terms * (width + 1) + 4 * width


def two_block_coefficient(terms, width, *, label_bytes, base_work, max_bytes, max_work):
    """Return an upper coefficient or None if the term order needs a third group.

    Ignore zero terms and take the longest qubit-wise commuting prefix A.
    If the remaining suffix B is also qubit-wise commuting, within-group
    factors of every Strang stage combine exactly. The resulting Suzuki
    product has the term order in arXiv:1912.08854v3, App. J, Eq. (305).

    A pair that anticommutes has differing nonidentity axes at one or more
    sites. Summing the product of the two incident masses at these sites
    bounds its weight, counting each such pair at least once. For an outer
    commutator with group G, a term must anticommute with an odd number of
    the existing Pauli factors. Only opposite-group factors can contribute
    to this parity. Their count times the maximum mass of their neighbors
    in G bounds the weight of all possible outer terms, as does the whole
    mass of G. Each of the four nonzero Pauli commutators contributes a
    factor of two. In Eq. (319), A contributes the outside half-step.
    For C=[B,A], Jacobi gives [A,[B,C]]-[B,[A,C]]=[[A,B],C]=0.
    Use the smaller of the two bounds on this common nested commutator.
    """
    size = len(terms)
    work = base_work + two_block_work(size, width)
    if exceeds(work, max_work):
        raise ResourceLimitError(f"two_block needs work={work}, above max_work={max_work}")
    # Store exact site masses as integers in the finest dyadic unit present
    # in the coefficients. Each site holds at most the total mass of a group.
    denominator = max((c.as_integer_ratio()[1] for _, c in terms), default=1)
    max_mass = size * int(denominator * Fraction(max((abs(c) for _, c in terms), default=0.0)))
    site_bytes = width * (4 * calcsize("P") + 2 * getsizeof(max_mass))
    check_memory(label_bytes + site_bytes, max_bytes, "two_block labels and site masses")

    axes = [["I"] * width, ["I"] * width]
    sites = [[0] * width, [0] * width]
    mass = [0, 0]
    group = 0
    split = size
    for i, (label, c) in enumerate(terms):
        if not c:
            continue
        if any(axis != "I" and known not in ("I", axis) for axis, known in zip(label, axes[group])):
            if group == 1:
                return None
            group = 1
            split = i
        numerator, divisor = abs(c).as_integer_ratio()
        weight = numerator * (denominator // divisor)
        mass[group] += weight
        for k, axis in enumerate(label):
            if axis != "I":
                axes[group][k] = axis
                sites[group][k] += weight
    if group == 0:
        return Fraction(0)

    pair_mass = 0
    for k in range(width):
        if axes[0][k] == axes[1][k]:
            sites[0][k] = sites[1][k] = 0
        else:
            pair_mass += sites[0][k] * sites[1][k]
    pair_mass = min(mass[0] * mass[1], pair_mass)
    degree = [0, 0]
    for i, (label, c) in enumerate(terms):
        if c:
            opposite = int(i < split)
            neighbors = sum(s for axis, s in zip(label, sites[opposite]) if axis != "I")
            degree[opposite] = max(degree[opposite], neighbors)

    # a_j and b_j are the outer-term masses with j opposite-group factors
    # already present. The weights in Eq. (319) are in units of 1/10000.
    a1, a2, a3 = (min(mass[0], j * degree[0]) for j in (1, 2, 3))
    b1, b2, b3 = (min(mass[1], j * degree[1]) for j in (1, 2, 3))
    common = min(a1 * b2, b1 * a2)
    weight = (47 * a1**3 + 74 * b1**2 * a3 + 97 * a1**2 * b3 + 284 * b1**3
              + common * ((57 + 46) * a2 + (97 + 173) * b2))
    return Fraction(16 * pair_mass * weight, 10000 * denominator**5)
