"""Exact target admission and explicit processed-generator correction evidence."""

from decimal import Decimal, localcontext
import pytest
from test_adapt_primary import plan_for
from nwqlib.operators import ingest_pauli


def test_absolute_pruning_preserves_combination_identity_shift_and_dropped_bound():
    with localcontext() as context:
        context.prec = 80
        remainder = float(sum(map(Decimal.from_float, (0.1, 0.2, -0.3))))
    cutoff = 1e-14
    rows = (
        ("II", 1e6),
        ("XI", 4e-7),
        ("IZ", 1e16),
        ("IZ", 6e-15),
        ("IZ", 6e-15),
        ("IZ", -1e16),
        ("ZI", cutoff),
        ("ZZ", 0.1),
        ("ZZ", 0.2),
        ("ZZ", -0.3),
    )
    expected = float(Decimal.from_float(cutoff) + Decimal.from_float(remainder))
    for shift in (0.0, -1e6, 1e10):
        plan = plan_for(
            A=ingest_pauli((*rows, ("II", shift)), num_qubits=2),
            initial_state=[1, 0, 0, 0],
            pool_rows=((("IY", 1j),),),
            max_iterations=1,
            pauli_cutoff=cutoff,
        )
        rec = plan.reconstruction
        assert {t.label: t.coefficient for t in rec.terms if t.label != "II"} == {
            "XI": 4e-7,
            "IZ": 1.2e-14,
        }
        assert rec.hamiltonian_dropped_l1 == pytest.approx(expected, rel=2e-16, abs=0.0)
    # An identity coefficient at or below the cutoff stays whole, so H -> H + bI moves every energy by b
    # whichever side of the cutoff the sum falls on, and it adds nothing to the removed mass.
    rec = plan_for(A=ingest_pauli((("II", cutoff / 2), ("ZI", 1.0)), num_qubits=2), initial_state=[1, 0, 0, 0],
                   pool_rows=((("IY", 1j),),), max_iterations=1, pauli_cutoff=cutoff).reconstruction
    assert rec.identity_shift == cutoff / 2 and rec.hamiltonian_dropped_l1 == 0.0


def _exact_commutator(h_rows, a_rows):
    """[H, A] by exact single-qubit Pauli products with rational coefficients."""
    from fractions import Fraction

    table = {("X", "Y"): (1j, "Z"), ("Y", "Z"): (1j, "X"), ("Z", "X"): (1j, "Y"),
             ("Y", "X"): (-1j, "Z"), ("Z", "Y"): (-1j, "X"), ("X", "Z"): (-1j, "Y")}

    def product(left, right):
        phase, letters = 1 + 0j, []
        for p, r in zip(left, right):
            if p == "I" or r == "I" or p == r:
                letters.append(r if p == "I" else p if r == "I" else "I")
            else:
                factor, letter = table[p, r]
                phase *= factor
                letters.append(letter)
        return phase, "".join(letters)

    total = {}
    for hp, hc in h_rows:
        for ap, ac in a_rows:
            for sign, (left, right) in ((1, (hp, ap)), (-1, (ap, hp))):
                phase, label = product(left, right)
                c = complex(hc) * complex(ac) * phase * sign
                re, im = total.get(label, (Fraction(0), Fraction(0)))
                total[label] = (re + Fraction(c.real), im + Fraction(c.imag))
    return {label: value for label, value in total.items() if value != (0, 0)}


def test_commutator_from_anticommuting_pairs_equals_product_and_cancel_table():
    """The surviving-pair commutator equals the ordered-product table and exact rational [H, A]."""
    from nwqlib.algorithms.gcim.adapt_inputs import _commutator_arrays
    from nwqlib.operators._pauli import PauliTerms, combine_terms
    from nwqlib.operators.inputs import pauli_table

    h_rows = (("III", 0.75), ("IXZ", 0.5), ("YZI", -0.25), ("ZZI", 0.125), ("XIY", -1.5),
              ("IIZ", 0.375))
    a_rows = (("IXY", 0.5j), ("YII", -0.25j), ("ZXX", 0.125j), ("IYZ", 1.0j))
    q = len(h_rows[0][0])
    h = pauli_table(h_rows, num_qubits=q)
    a = pauli_table(a_rows, num_qubits=q)
    ledger = [0]
    x, z, values, removed = _commutator_arrays(h, a, cutoff=0.0, ledger=ledger, held=0,
                                               max_bytes=1 << 30, max_products=1 << 40)
    assert removed == 0.0 and ledger[0] > 0
    found = tuple(sorted((p, c.real) for p, c in PauliTerms._snapshot(q, x, z, values).labels()))
    ha, ah = h.product(a), a.product(h)
    rows = combine_terms((*ha.labels(), *((p, -c) for p, c in ah.labels())))
    expected = tuple((p, c.real) for p, c in sorted(rows) if c.real != 0)
    assert all(c.imag == 0 for _, c in rows)
    assert found == expected
    exact = _exact_commutator(h_rows, a_rows)
    assert {p: (c, 0) for p, c in found} == exact


@pytest.mark.parametrize("q", (2, 6, 32, 33, 40, 64))
def test_shared_commutator_table_holds_each_member_commutator_in_label_order(q):
    """Each member's rows in the shared table are its exact [H, A_i] in label order, over labels shared by members.

    The oracle is the exact rational product-and-cancel commutator
    ``_exact_commutator``, with coefficients that are multiples of 1/8 so
    that every product and sum is exact in binary64. H and the five random
    generators use sparse words on qubits next to the 32-qubit boundary of
    the label keys and the highest qubit, drawn from a small population so
    that members share labels; q = 33, 40 and 64 need two key words. A
    generator i X_0 commutes with H and has no row and no removed mass. A
    generator i Z_0 meets only the term 2**-40 X_0 of H, so its one row
    2**-39 Y_0 is at or below the cutoff 2**-38, and the member keeps no
    row and removes 2**-39. The distinct labels must be Python's sorted
    union, each gradient at random label values must equal the fsum over
    the member's oracle rows, and the active labels of a screening round
    the union over the members not removed.
    """
    from fractions import Fraction
    from math import fsum
    from types import SimpleNamespace
    import numpy as np
    from nwqlib.algorithms.gcim.adapt_inputs import commutator_table
    from nwqlib.operators.inputs import pauli_table

    rng = np.random.default_rng(q)
    sites = sorted({b for b in (1, 30, 31, 32, 33, q - 1) if 0 < b < q})

    def word(letters):
        return "".join(letters.get(q - 1 - j, "I") for j in range(q))

    population = sorted({word({int(b): rng.choice(list("XYZ")) for b in rng.choice(sites, rng.integers(1, 3))})
                         for _ in range(10)})

    def rows(count, scale):
        labels = sorted({str(label) for label in rng.choice(population, count)})
        return tuple((label, scale * int(rng.choice([-3, -2, -1, 1, 2, 3])) / 8) for label in labels)

    h_rows = (("I" * q, 0.75), (word({0: "X"}), 2.0 ** -40)) + rows(6, 1.0)
    a_rows = [rows(int(rng.integers(1, 4)), 1j) for _ in range(5)] + [((word({0: "X"}), 1j),),
                                                                      ((word({0: "Z"}), 1j),)]
    cutoff = 2.0 ** -38
    table, removed = commutator_table(pauli_table(h_rows, num_qubits=q),
                                      [SimpleNamespace(pauli_terms=a) for a in a_rows],
                                      cutoff=cutoff, max_bytes=1 << 30, max_products=1 << 40)
    labels = table.labels()
    exact = [_exact_commutator(h_rows, a) for a in a_rows]
    kept = [tuple(sorted((p, float(c)) for p, (c, _) in member.items() if abs(c) > cutoff)) for member in exact]
    assert all(im == 0 for member in exact for _, im in member.values())
    assert labels == tuple(sorted({p for member in kept for p, _ in member}))
    for i, member in enumerate(kept):
        positions, coefficients = table.member(i)
        assert tuple(zip((labels[k] for k in positions), coefficients.tolist())) == member
        assert removed[i] == float(sum((abs(c) for c, _ in exact[i].values() if abs(c) <= cutoff), Fraction(0)))
    assert kept[-2:] == [(), ()] and removed[-2:] == (0.0, 2.0 ** -39)
    measured = {label: float(rng.normal()) for label in labels}
    values = np.array([measured[label] for label in labels])
    for i, member in enumerate(kept):
        assert table.gradient(i, values) == fsum(c * measured[p] for p, c in member)
    for gone in (set(), {0}, {0, 1, 2}):
        union = tuple(sorted({p for i, member in enumerate(kept) if i not in gone for p, _ in member}))
        assert table.active_labels(gone) == (union, frozenset(union))
