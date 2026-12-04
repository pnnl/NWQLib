"""Sector spectra, occupied/virtual subspaces and grouped orbital exchange sweeps."""

from itertools import combinations

import numpy as np
import pytest

from nwqlib import ActiveSpaceProblem
from nwqlib.algorithms.qsci import CountStratum, QSCI, occupation_counts
from nwqlib.algorithms.qsci.integrals import integral_arrays
from nwqlib.algorithms.qsci.kernels import fermion_action, label_array, projected_matrix
from nwqlib.algorithms.qsci.orbitals import _virtual_density, exchange_windows, prepare_orbitals
from nwqlib.operators import ingest_fermion


def problem(rows, alpha, beta, occupied, *, hermitian_tol=0.):
    return ActiveSpaceProblem(
        H=ingest_fermion(rows, num_modes=len(alpha) + len(beta)), alpha_modes=alpha, beta_modes=beta,
        n_alpha=occupied, n_beta=occupied, spin_orbitals="restricted", orbital_basis="supplied orbitals",
        unit="Ha", hermitian_tol=hermitian_tol,
    )


def action(p):
    return fermion_action(p.H.fermion_terms(), alpha_modes=p.alpha_modes, beta_modes=p.beta_modes)


def test_rotated_determinant_in_permuted_modes_and_nonleading_reference():
    # The unrestricted minimum over one occupied spatial orbital is the
    # lowest eigenvector of h when both spins share this one-body operator.
    h = np.array([[1.0, 0.42], [0.42, -0.2]])
    alpha, beta = (2, 0), (1, 3)
    rows = [(0.7, ())] + [(h[i, j], ((spin[i], 1), (spin[j], 0)))
                           for spin in (alpha, beta) for i, j in np.ndindex(h.shape)]
    original = problem(rows, alpha, beta, 1)
    reference = (alpha[1], beta[1])
    measured, rot = prepare_orbitals(original, reference=reference)
    energies, vec = np.linalg.eigh(h)
    # The finite-difference optimizer returns the occupied projector to
    # about its gradient step; flipping an eigenvector sign changes no energy.
    np.testing.assert_allclose(np.outer(rot[:, 1], rot[:, 1]), np.outer(vec[:, 0], vec[:, 0]), atol=1e-6, rtol=0)
    core = action(measured).diagonal(label_array([0b1010], 4))[0]
    assert core == pytest.approx(0.7 + 2 * energies[0], rel=0, abs=1e-12)
    assert measured.orbital_basis != original.orbital_basis
    assert measured.alpha_modes == alpha and measured.beta_modes == beta
    counts = occupation_counts(
        (CountStratum(setting="reference", modes=(0, 1, 2, 3), shots=1),), ({0b1001: 1},),
        orbital_basis=measured.orbital_basis,
    )
    method = QSCI(reference=reference, caps=(1,))
    assert method.analyze_counts(measured, acquisition=counts).eigenvalue == pytest.approx(core, rel=0, abs=1e-12)
    with pytest.raises(ValueError, match="orbital basis"):
        method.analyze_counts(original, acquisition=counts)
    with pytest.raises(ValueError, match="doubly occupied"):
        prepare_orbitals(original, reference=(alpha[0], beta[1]))


@pytest.mark.parametrize("skew,tolerance", [(0., 1e-22), (1e-8, 1e-7)])
def test_rotation_preserves_actual_input_hermiticity(skew, tolerance):
    # The eigenbasis of this one-body Hamiltonian requires a nontrivial
    # rotation. An admitted antisymmetric component must rotate with it.
    h = np.array([[1., .42, -.32], [.42 + skew, -.2, .11], [-.32, .11, 2.1]])
    alpha, beta = (0, 1, 2), (3, 4, 5)
    rows = [(h[i, j], ((spin[i], 1), (spin[j], 0))) for spin in (alpha, beta) for i, j in np.ndindex(h.shape)]
    original = problem(rows, alpha, beta, 1, hermitian_tol=tolerance)
    measured, rotation = prepare_orbitals(original, reference=(1, 4))
    actual, _ = projected_matrix(action(measured), label_array([1 << i for i in alpha], 6))
    assert measured.hermitian_tol == tolerance
    if skew == 0:
        np.testing.assert_array_equal(actual, actual.T)
    np.testing.assert_allclose(actual, rotation.T @ h @ rotation, atol=1e-15, rtol=0)


def test_natural_virtuals_and_rotated_interacting_spectrum():
    # Only a double substitution out of spatial orbital zero changes the reference.
    # The occupied and virtual Fock blocks are diagonal before the MP2 rotation.
    eps = np.array([-1.0, 0.5, 1.25])
    coupling = np.array([[0.18, 0.11], [0.11, -0.08]])
    rows = [(e, ((k, 1), (k, 0))) for k, e in enumerate(np.tile(eps, 2))]
    for (i, j), v in np.ndenumerate(coupling):
        term = ((1 + i, 1), (4 + j, 1), (3, 0), (0, 0))
        rows += [(v, term), (v, tuple((k, 1 - op) for k, op in reversed(term)))]
    alpha, beta = (0, 1, 2), (3, 4, 5)
    original = problem(rows, alpha, beta, 1)
    measured, rotation = prepare_orbitals(original, reference=(0, 3), orbital_basis="MP2 virtuals")
    # One alpha and one beta electron: the beta trace gives the alpha
    # virtual density T T.T. Spin exchange supplies a second identical copy.
    t = coupling / (2 * eps[0] - eps[1:, None] - eps[None, 1:])
    density = t @ t.T
    natural = rotation[1:, 1:]
    actual = natural.T @ density @ natural
    assert abs(actual[0, 1]) < 1e-11 and actual[0, 0] > actual[1, 1]

    # In this sector each pair of occupied spatial indices labels one basis state.
    sector = label_array([1 << a | 1 << b for b in beta for a in alpha], 6)
    matrix, _ = projected_matrix(action(measured), sector)
    expected = np.diag((eps[:, None] + eps[None, :]).ravel())
    for (i, j), v in np.ndenumerate(coupling):
        child = (1 + j) * 3 + 1 + i
        expected[0, child] = expected[child, 0] = v
    np.testing.assert_allclose(np.linalg.eigvalsh(matrix), np.linalg.eigvalsh(expected), rtol=0, atol=1e-12)


def test_same_spin_pair_hops_rotate_the_virtual_orbitals():
    eps = np.array([-2., -1., 0.5, 1., 1.5])
    alpha, beta = tuple(range(5)), tuple(range(5, 10))
    rows = [(e, ((k, 1), (k, 0))) for k, e in enumerate(np.tile(eps, 2))]
    for s in (alpha, beta):
        for b, v in ((3, 0.25), (4, 0.30)):
            ops = ((s[2], 1), (s[b], 1), (s[1], 0), (s[0], 0))
            rows.extend([(v, ops), (v, tuple((k, 1 - op) for k, op in reversed(ops)))])
    original = problem(rows, alpha, beta, 2)
    _, rotation = prepare_orbitals(original, reference=(0, 1, 5, 6))
    # Each spin has double amplitudes x and y on (2,3) and (2,4).
    # Orbital 2 is shared, giving the 3,4 coherence 2*x*y after summing spins.
    x, y = -0.25 / 4.5, -0.30 / 5.
    density = 2 * np.array([[x*x + y*y, 0, 0], [0, x*x, x*y], [0, x*y, y*y]])
    virtual = rotation[2:, 2:]
    np.testing.assert_allclose(virtual.T @ density @ virtual,
                               np.diag(np.linalg.eigvalsh(density)[::-1]), atol=1e-14, rtol=0)


def test_spin_summed_density_matches_first_order_determinant_wavefunction():
    # A different coefficient for every allowed double, with the creation
    # and annihilation indices written in either order in the input table.
    rng = np.random.default_rng(193)
    occupied = [0, 1, 5, 6]
    virtual = [2, 3, 4, 7, 8, 9]
    eps = np.array([-2., -1., 0.5, 1., 1.5])
    rows = []
    for i, j in combinations(occupied, 2):
        for a, b in combinations(virtual, 2):
            if (i // 5 + j // 5) != (a // 5 + b // 5):
                continue
            creation = ((a, 1), (b, 1)) if rng.integers(2) else ((b, 1), (a, 1))
            annihilation = ((j, 0), (i, 0)) if rng.integers(2) else ((i, 0), (j, 0))
            ops = creation + annihilation
            value = rng.normal()
            rows.extend([(value, ops), (value, tuple((k, 1 - op) for k, op in reversed(ops)))])

    # Apply the Jordan–Wigner Hamiltonian to the reference and divide each
    # coupled determinant's amplitude by its own unperturbed energy gap.
    def mapped(terms):
        return ingest_fermion(terms, num_modes=10).fermion_terms().to_pauli(mapping="jw")

    ref = sum(1 << i for i in occupied)
    ket = np.zeros(1 << 10, complex)
    ket[ref] = 1
    couplings = mapped(rows).matvec(ket)
    er = 2 * eps[:2].sum()
    first_order = np.zeros_like(ket)
    for k in np.flatnonzero(couplings):
        if int(k ^ ref).bit_count() == 4:
            ek = sum(eps[p % 5] for p in range(10) if k & (1 << p))
            first_order[k] = couplings[k] / (er - ek)

    # <a_p psi|a_q psi> is the virtual density for each spin.
    expected = np.zeros((3, 3))
    for spin in (0, 5):
        holes = np.array([mapped([(1., ((spin + a, 0),))]).matvec(first_order) for a in (2, 3, 4)])
        expected += (holes.conj() @ holes.T).real
    _, _, w = integral_arrays(rows, num_modes=10)
    basis = np.eye(5)
    actual = _virtual_density(w, basis[:, :2], basis[:, 2:], eps[:2], eps[2:])
    np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=0)


def test_exchange_windows_prioritize_uncovered_transitions_and_pair_distances():
    alpha, beta = tuple(range(8)), tuple(range(8, 16))
    weights = (0.12, 0.23, 0.48, 0.97)
    rows = [(v, ((spin[i], 1), (spin[j], 0))) for spin in (alpha, beta)
            for k, v in enumerate(weights) for i, j in ((k + 4, k), (k, k + 4))]
    p = problem(rows, alpha, beta, 4)
    first, second = exchange_windows(action(p), 0b0000111100001111)
    # Each window keeps three of the four occupied and virtual orbitals.
    # The weakest transition omitted from the first must appear in the second.
    assert set(first) == {1, 2, 3, 5, 6, 7}
    assert set(second) == {0, 2, 3, 4, 6, 7}
    for path in (first, second):
        for k in (2, 3):
            assert abs(path.index(k) - path.index(k + 4)) == 1
