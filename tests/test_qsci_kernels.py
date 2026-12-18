"""Determinant-space QSCI kernels against independent references.

The dense reference maps the ordered fermionic table with Jordan-Wigner
(mode j on qubit j, |1> occupied) and applies the Pauli operator to basis
vectors. With that mapping the computational basis state x is the
determinant with ascending creation operators, so its matrix elements are
the determinant-space entries the kernel must reproduce.
"""

from collections import Counter
from itertools import combinations, permutations, product
from math import comb
import tracemalloc

import numpy as np
import pytest
from scipy.linalg import block_diag, expm

from nwqlib._limits import ResourceLimitError
from nwqlib.operators._fermion import fermion_table
from nwqlib.algorithms.qsci import integrals, kernels, quartets, recovery, residue, selection
from nwqlib.problems.records import _fermion_structure


def _dense(table):
    operator = table.to_pauli(mapping="jw")
    dimension = 2 ** table.num_modes
    return np.array([operator.matvec(np.eye(dimension)[k].astype(complex)) for k in range(dimension)]).T


def _sector(m, na, nb):
    return np.array(sorted(sum(1 << p for p in a) | sum(1 << (m + p) for p in b)
                           for a in combinations(range(m), na) for b in combinations(range(m), nb)), dtype=np.uint64)


def _random_integrals(rng, m, *, complex_values=False):
    """Spin-conserving Hermitian one- and two-body coefficients in the raw ``a+a+aa`` convention."""
    n = 2 * m
    spin = (np.arange(n) >= m).astype(int)
    h = rng.normal(size=(n, n)) + (1j * rng.normal(size=(n, n)) if complex_values else 0)
    h = (h + h.conj().T) / 2
    h[spin[:, None] != spin[None, :]] = 0
    w = rng.normal(size=(n,) * 4) * 0.2 + (1j * rng.normal(size=(n,) * 4) * 0.2 if complex_values else 0)
    w = (w + w.transpose(3, 2, 1, 0).conj()) / 2
    pair = spin[:, None] + spin[None, :]
    w[pair[:, :, None, None] != pair[None, None, :, :]] = 0
    return h, w


@pytest.mark.parametrize("complex_values", [False, True])
def test_projected_matrix_matches_jordan_wigner_for_integral_and_written_strings(complex_values):
    # Raw integral strings with a scalar, plus a separate table of written
    # strings that are not normal ordered (a_p a+_p, a_q a+_p a_r a+_s), which
    # takes the direct ladder path. Both must equal the dense JW sector block.
    rng = np.random.default_rng(11)
    m = 3
    h, w = _random_integrals(rng, m, complex_values=complex_values)
    integral = fermion_table(integrals.integral_rows(0.75, h, w), num_modes=2 * m)
    written = fermion_table([(0.5, ((1, 0), (1, 1))), (-0.25 + (0.1j if complex_values else 0), ((0, 0), (2, 1), (3, 0), (5, 1))),
                             (-0.25 - (0.1j if complex_values else 0), ((5, 0), (3, 1), (2, 0), (0, 1))), (2.0, ())],
                            num_modes=2 * m)
    labels = _sector(m, 1, 2)
    for table in (integral, written):
        action = kernels.fermion_action(table, alpha_modes=range(m), beta_modes=range(m, 2 * m))
        matrix, _ = kernels.projected_matrix(action, labels)
        expected = _dense(table)[np.ix_(labels.astype(int), labels.astype(int))]
        if table is integral:
            off = residue.offdiagonal(action, labels, 3, action.dtype.itemsize, None).toarray()
            np.testing.assert_allclose(off + np.diag(action.diagonal(labels)), expected, rtol=0, atol=1e-12)
        # Exact zero-one sign arithmetic in the kernel; the JW path multiplies
        # Pauli coefficients of order one over at most 16 rows per string.
        np.testing.assert_allclose(matrix, expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(action.diagonal(labels), np.diag(expected).real, rtol=0, atol=1e-12)
    assert kernels.fermion_action(integral, alpha_modes=range(m), beta_modes=range(m, 2 * m)).integral_form
    assert not kernels.fermion_action(written, alpha_modes=range(m), beta_modes=range(m, 2 * m)).integral_form


def test_interleaved_native_modes_give_the_same_energy_and_native_phase():
    # Native modes interleave alpha and beta. The canonical relabeling keeps
    # the spectrum, and native_phase maps the canonical Ritz vector onto the
    # native-order JW eigenvector up to one global sign.
    rng = np.random.default_rng(3)
    m = 3
    h, w = _random_integrals(rng, m)
    native = np.array([0, 2, 4, 1, 3, 5])  # canonical bit k -> native mode
    hn = np.zeros_like(h)
    wn = np.zeros_like(w)
    hn[np.ix_(native, native)] = h
    wn[np.ix_(native, native, native, native)] = w
    table = fermion_table(integrals.integral_rows(0.3, hn, wn), num_modes=2 * m)
    action = kernels.fermion_action(table, alpha_modes=native[:m], beta_modes=native[m:])
    labels = _sector(m, 1, 1)
    energy, vector, _ = kernels.lowest(kernels.projected_matrix(action, labels)[0])
    native_labels = np.array([sum(1 << int(native[k]) for k in range(2 * m) if (int(x) >> k) & 1) for x in labels])
    block = _dense(table)[np.ix_(native_labels, native_labels)]
    phases = kernels.native_phase(labels, native[:m], native[m:])
    off = residue.offdiagonal(action, labels, 2, action.dtype.itemsize, None).toarray()
    canonical = off + np.diag(action.diagonal(labels))
    np.testing.assert_allclose(canonical, phases[:, None] * block * phases, rtol=0, atol=1e-12)
    values, vectors = np.linalg.eigh(block)
    assert energy == pytest.approx(values[0], abs=1e-12, rel=0)
    converted = kernels.native_phase(labels, native[:m], native[m:]) * vector
    assert abs(abs(converted @ vectors[:, 0].conj()) - 1) < 1e-10


def test_residue_assembly_keeps_bit_63_and_both_orientations():
    # A spectator in mode 2 stays occupied as the beta electron hops 32 <-> 63.
    # No occupied mode lies between the hopping orbitals, so both signs are positive.
    forward, reverse = 0.5 + 1j, 0.5 - (1 + 1e-10)*1j
    table = fermion_table([(forward, ((63, 1), (32, 0))), (reverse, ((32, 1), (63, 0)))], num_modes=64)
    action = kernels.fermion_action(table, alpha_modes=range(32), beta_modes=range(32, 64))
    labels = kernels.label_array([4 + (1 << 32), 4 + (1 << 63)], 64)
    block = residue.offdiagonal(action, labels, 2, 16, 1_000_000)
    np.testing.assert_array_equal(block.toarray(), [[0, reverse], [forward, 0]])


def test_residue_workspace_uses_actual_pair_blocks_for_sparse_hopping():
    m = 13
    table = fermion_table([(1., ((0, 1), (1, 0))), (1., ((1, 1), (0, 0)))], num_modes=2*m)
    action = kernels.fermion_action(table, alpha_modes=range(m), beta_modes=range(m, 2*m))
    sector = _sector(m, 2, 2)
    sources = np.random.default_rng(37).choice(sector[(sector & 3) == 1], 128, replace=False)
    labels = np.union1d(sources, sources ^ 3)
    # One-body hopping needs one-hole residues. The sparse sample fits well below the
    # workspace for a dense comparison of all pairs of these 256 determinants.
    limit = 8 * 1024**2
    off = residue.offdiagonal(action, labels, 4, 8, limit)
    strings = kernels._offdiagonal(action, labels, 8, limit)
    assert off.nnz == 256 and (off != strings).nnz == 0
    with pytest.raises(ResourceLimitError, match="residue assembly"):
        residue.offdiagonal(action, labels, 4, 8, 1024)


@pytest.mark.parametrize("delta, scale", [(-0.7, 1.0), (0.0, 27.0), (0.7, 1 / 16), (1e8, 1.0)])
def test_two_state_gain_is_the_lowering_of_the_two_level_problem(delta, scale):
    # The lower eigenvalue of [[0, r], [r, delta]] is -g = (delta - sqrt(delta**2 + 4 r**2))/2,
    # evaluated here in 50-digit arithmetic, at both gap signs, zero gap and a
    # large gap where the direct form cancels, each once; scaling H by a scales g by a.
    mpmath = pytest.importorskip("mpmath")
    mpmath.mp.dps = 50
    r, d = 0.42 * scale, delta * scale
    exact = float((mpmath.sqrt(mpmath.mpf(d) ** 2 + 4 * mpmath.mpf(r) ** 2) - mpmath.mpf(d)) / 2)
    gain = kernels.two_state_gain(np.array([d]), np.array([r]))[0]
    # A few roundings of order-one operations.
    assert gain == pytest.approx(exact, rel=1e-14, abs=0)


@pytest.mark.parametrize("complex_values", [False, True])
def test_nested_aci_bounds_cap_one_exhaustion_and_exact_scaling(complex_values):
    rng = np.random.default_rng(7)
    m = 4
    h, w = _random_integrals(rng, m, complex_values=complex_values)
    table = fermion_table(integrals.integral_rows(1.5, h, w), num_modes=2 * m)
    action = kernels.fermion_action(table, alpha_modes=range(m), beta_modes=range(m, 2 * m))
    reference = 0b0011_0011
    sector = _sector(m, 2, 2)
    exact = np.linalg.eigvalsh(kernels.projected_matrix(action, sector)[0])[0]
    result = kernels.nested_aci(action, reference, (1, 4, 12, 200))
    # Cap one is the reference diagonal element; energies never increase and
    # stay above the sector ground energy; the last cap exceeds the sector
    # and the frontier empties at the sector size with the same energy.
    assert result.curve[0]["R"] == 1
    assert result.curve[0]["energy"] == pytest.approx(action.diagonal(np.array([reference], np.uint64))[0], abs=1e-12)
    energies = [row["energy"] for row in result.curve]
    assert all(b <= a + 1e-12 for a, b in zip(energies, energies[1:]))
    assert min(energies) >= exact - 1e-10
    assert result.curve[-1]["R"] <= len(sector) and result.curve[-1]["energy"] == pytest.approx(exact, abs=1e-10)
    # Scaling H by a power of two scales every gain, gap and residual
    # exactly, so the selection is identical and every energy scales by a.
    scaled = fermion_table(integrals.integral_rows(1.5 / 16, h / 16, w / 16), num_modes=2 * m)
    again = kernels.nested_aci(kernels.fermion_action(scaled, alpha_modes=range(m), beta_modes=range(m, 2 * m)),
                               reference, (1, 4, 12, 200))
    assert np.array_equal(again.states, result.states)
    assert [row["energy"] for row in again.curve] == [e / 16 for e in energies]
    # First step: from the reference alone c = 1, so r_x = H_xf and
    # delta_x = H_xx - H_ff. Rank the outside determinants by the lowering of
    # their dense 2x2 problems, ties by label, and compare the three added.
    dense = _dense(table)
    ref = reference
    gains = {int(x): -np.linalg.eigvalsh(np.array([[0, dense[x, ref]], [np.conj(dense[x, ref]), dense[x, x] - dense[ref, ref]]]))[0]
             for x in sector if int(x) != ref and abs(dense[int(x), ref]) > 0}
    top = sorted(gains, key=lambda x: (-round(gains[x], 12), x))[:3]
    first = kernels.nested_aci(action, reference, (1, 4))
    assert [int(x) for x in first.states] == sorted([ref, *top])


def test_nested_aci_projects_the_initial_group_before_growth():
    table = fermion_table([(1., ((1, 1), (0, 0))), (1., ((0, 1), (1, 0)))], num_modes=4)
    action = kernels.fermion_action(table, alpha_modes=(0, 1), beta_modes=(2, 3))
    # With mode 2 occupied, a hop between modes 0 and 1 couples the two
    # initial determinants by one even when no later additions are allowed.
    result = kernels.nested_aci(action, 5, (2,), initial=[6, 5], admit=kernels.SortedAdmission([]))
    assert result.states.tolist() == [5, 6]
    assert result.energy == pytest.approx(-1., rel=0, abs=1e-14)
    assert result.string_applications == 4


def test_exhausted_frontier_repeats_reached_size_without_unconnected_labels():
    # One-body hopping between modes 0 and 1 only: from |mode 0> the
    # connected space has two determinants, so larger caps keep R = 2.
    table = fermion_table([(-1.0, ((0, 1), (1, 0))), (-1.0, ((1, 1), (0, 0))), (0.3, ((2, 1), (2, 0)))], num_modes=4)
    action = kernels.fermion_action(table, alpha_modes=(0, 1), beta_modes=(2, 3))
    result = kernels.nested_aci(action, 0b0101, (2, 3, 4))
    assert [row["R"] for row in result.curve] == [2, 2, 2]
    assert [row["exhausted"] for row in result.curve] == [False, True, True]
    assert result.energy == pytest.approx(0.3 - 1.0, abs=1e-14)
    # Three strings: project 1 source, residual pass on 1, project 2,
    # residual pass on 2 that finds no frontier.
    assert result.string_applications == 3 * (1 + 1 + 2 + 2)


def test_stage_checks_charge_the_sources_the_stage_holds():
    # 24 modes, density-density 0.2 n_p n_q on all 276 pairs plus one hopping
    # pair. A pass holds at most 48 sources: the reference projection holds one
    # and the first frontier two, so a 300,000-byte budget admits both, while a
    # full 48-source pass of the 276-string group (529,920 bytes) would not.
    m = 12
    rows = [(0.2, ((p, 1), (q, 1), (q, 0), (p, 0))) for p, q in combinations(range(2 * m), 2)]
    rows += [(-0.3, ((2, 1), (0, 0))), (-0.3, ((0, 1), (2, 0)))]
    table = fermion_table(rows, num_modes=2 * m)
    action = kernels.fermion_action(table, alpha_modes=range(m), beta_modes=range(m, 2 * m), max_bytes=300_000)
    reference = 0b11 | 0b11 << m
    assert kernels.nested_aci(action, reference, (1,), max_bytes=300_000).energy == pytest.approx(1.2, abs=1e-14)
    grown = kernels.nested_aci(action, reference, (1, 2), max_bytes=300_000)
    assert [row["R"] for row in grown.curve] == [1, 2]
    # The bound itself still refuses: one source of 276 strings needs 11,064 bytes.
    with pytest.raises(ResourceLimitError):
        kernels.nested_aci(action, reference, (1,), max_bytes=10_000)
    # The forecast from the written table is at least each stage's check.
    assert kernels.reference_projection_bytes(table) >= 3 * 8 + 276 * 40
    assert kernels.stage_bytes(table, dimension=2) >= 3 * 8 * 4 + 2 * 276 * 40


def test_action_check_bounds_the_construction_it_admits():
    # Raw complex integrals written with every ordering (1,536 two-body
    # strings on 8 modes), so the slabs decode every written key. The charged
    # bytes admit the construction and hold its traced peak; one byte less
    # refuses it.
    m = 4
    h, w = _random_integrals(np.random.default_rng(31), m, complex_values=True)
    table = fermion_table(integrals.integral_rows(0.5, h, w), num_modes=2 * m)
    limit = kernels.action_bytes(table)
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        kernels.fermion_action(table, alpha_modes=range(m), beta_modes=range(m, 2 * m), max_bytes=limit)
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()
    assert peak <= limit
    with pytest.raises(ResourceLimitError):
        kernels.fermion_action(table, alpha_modes=range(m), beta_modes=range(m, 2 * m), max_bytes=limit - 1)


def test_uhf_rows_match_the_chemists_hamiltonian_with_distinct_spin_blocks(tmp_path):
    # Unequal alpha/beta one-body blocks, a nonzero mixed-spin coupling and a
    # core energy separate a spin swap and a factor-of-two error; two alpha
    # electrons make the same-spin exchange term act. The reference is
    # H = E + sum h + (1/2) sum (pq|rs) a+_ps a+_rt a_st a_qs written with
    # every index, mapped by JW.
    rng = np.random.default_rng(5)
    n = 3
    records = []

    def sym4(t):
        return (t + t.transpose(1, 0, 2, 3) + t.transpose(0, 1, 3, 2) + t.transpose(1, 0, 3, 2)
                + t.transpose(2, 3, 0, 1) + t.transpose(3, 2, 0, 1) + t.transpose(2, 3, 1, 0) + t.transpose(3, 2, 1, 0)) / 8

    aa, bb = sym4(rng.normal(size=(n,) * 4)), sym4(rng.normal(size=(n,) * 4))
    ab = rng.normal(size=(n,) * 4)
    ab = (ab + ab.transpose(1, 0, 2, 3) + ab.transpose(0, 1, 3, 2) + ab.transpose(1, 0, 3, 2)) / 4
    ha, hb = rng.normal(size=(n, n)), rng.normal(size=(n, n))
    ha, hb = ha + ha.T, hb + hb.T
    for p in range(n):
        for q in range(p + 1):
            records.append((ha[p, q], 2 * p + 1, 2 * q + 1, 0, 0))
            records.append((hb[p, q], 2 * p + 2, 2 * q + 2, 0, 0))
    for (tensor, si, sk) in ((aa, 1, 1), (bb, 2, 2), (ab, 1, 2)):
        for p, q, r, s in np.ndindex(tensor.shape):
            records.append((tensor[p, q, r, s], 2 * p + si, 2 * q + si, 2 * r + sk, 2 * s + sk))
    records.append((0.6, 0, 0, 0, 0))
    path = tmp_path / "tiny.fcidump"
    path.write_text(" &FCI NORB=3,NELEC=3,MS2=1,\n &END\n"
                    + "".join(f"{v:.17e} {i} {j} {k} {l}\n" for v, i, j, k, l in records))
    read = integrals.read_uhf_fcidump(path)
    table = fermion_table(integrals.uhf_rows(read), num_modes=2 * n)
    spin = {(p, 0): p for p in range(n)} | {(p, 1): n + p for p in range(n)}
    rows = [(0.6, ())]
    for s, hs in ((0, ha), (1, hb)):
        rows += [(hs[p, q], ((spin[p, s], 1), (spin[q, s], 0))) for p in range(n) for q in range(n)]
    blocks = {(0, 0): aa, (1, 1): bb, (0, 1): ab, (1, 0): ab.transpose(2, 3, 0, 1)}
    for (s, t), tensor in blocks.items():
        rows += [(0.5 * tensor[p, q, r, u], ((spin[p, s], 1), (spin[r, t], 1), (spin[u, t], 0), (spin[q, s], 0)))
                 for p, q, r, u in np.ndindex(tensor.shape)]
    assert read.nelec == (2, 1)
    labels = _sector(n, 2, 1)
    action = kernels.fermion_action(table, alpha_modes=range(n), beta_modes=range(n, 2 * n))
    expected = _dense(fermion_table(rows, num_modes=2 * n))[np.ix_(labels.astype(int), labels.astype(int))]
    np.testing.assert_allclose(kernels.projected_matrix(action, labels)[0], expected.real, rtol=0, atol=1e-12)
    assert _fermion_structure(table, range(n), range(n, 2 * n))[3] > 0.1  # independently indexed spins


@pytest.mark.parametrize("complex_rotation", [False, True])
def test_frozen_rotation_preserves_the_sector_spectrum(complex_rotation):
    # b+_i = sum_p U_pi a+_p is a change of orbitals within each spin, so the
    # sector spectrum is unchanged; a wrong conjugation or index order breaks it.
    rng = np.random.default_rng(13)
    m = 3
    h, w = _random_integrals(rng, m)
    generator = rng.normal(size=(m, m)) + (1j * rng.normal(size=(m, m)) if complex_rotation else 0)
    u = expm(generator - generator.conj().T)
    rotated_h, rotated_w, error = integrals.rotate_integrals(h, w, block_diag(u, u))
    assert error < 1e-12
    labels = _sector(m, 1, 2)
    spectra = []
    for hh, ww in ((h, w), (rotated_h, rotated_w)):
        table = fermion_table(integrals.integral_rows(0.0, hh, ww), num_modes=2 * m)
        action = kernels.fermion_action(table, alpha_modes=range(m), beta_modes=range(m, 2 * m))
        spectra.append(np.linalg.eigvalsh(kernels.projected_matrix(action, labels)[0]))
    np.testing.assert_allclose(spectra[1], spectra[0], rtol=0, atol=1e-10)


@pytest.mark.parametrize("assembly", ["strings", "residue"])
def test_measured_space_lowers_energy_and_matches_an_explicit_restricted_matrix(assembly):
    # A non-invariant cap-one core: the first correction must lower the
    # energy, and E_core >= E_final >= lambda_min(H_M), with energy and
    # residual recomputed from the explicit H_M.
    rng = np.random.default_rng(17)
    m = 4
    h, w = _random_integrals(rng, m)
    table = fermion_table(integrals.integral_rows(0.0, h, w), num_modes=2 * m)
    action = kernels.fermion_action(table, alpha_modes=range(m), beta_modes=range(m, 2 * m))
    admitted = _sector(m, 2, 2)[::3]
    reference = int(admitted[0])
    core = kernels.nested_aci(action, reference, (1,), admit=kernels.SortedAdmission(admitted))
    result = kernels.measured_space(action, admitted, core, reference, residual_tol=1e-4, skew_tol=1e-9, assembly=assembly)
    explicit = kernels.projected_matrix(action, result["labels"])[0]
    v = result["vector"]
    assert result["history"][1]["energy"] < core.energy - 1e-6
    assert core.energy >= result["energy"] >= np.linalg.eigvalsh(explicit)[0] - 1e-10
    assert v @ explicit @ v / (v @ v) == pytest.approx(result["energy"], abs=1e-10)
    assert np.linalg.norm(explicit @ v - result["energy"] * v) == pytest.approx(result["residual"], abs=1e-9)
    assert 1 <= result["directions"] <= min(len(admitted), 13)
    # Through the reducer, the primary result and stop reason are the final
    # iterate's; the nested core keeps its own.
    r = selection.reduce_counts(action, admitted, np.ones(len(admitted), np.int64), n_alpha=2, n_beta=2,
                                reference=reference, candidates="measured", spin_partners="off",
                                spin_orbitals="restricted", exchange_skew=0.0, caps=(1,), hartree=1.0,
                                solver="measured_space", assembly=assembly)
    assert r.energy == r.measured_space["energy"] < r.core_energy
    assert r.stop_reason == r.measured_space["stop_reason"] and r.core_stop_reason == "caps_reached"
    assert np.array_equal(r.selected, np.unique(admitted)) and len(r.core_selected) == 1
    # Cap one projects just the reference. Only strings applies the Hamiltonian strings to all admitted labels.
    assert r.measured_space["assembly"] == assembly
    assert r.string_applications == action.num_strings * (1 + (len(admitted) if assembly == "strings" else 0))


def test_correction_and_residual_checks_bound_what_they_store_at_the_byte_boundary():
    # Complex same-spin hopping on the 400-determinant (3, 3) sector of 6
    # orbitals: each determinant has 9 alpha and 9 beta single excitations,
    # so the correction stores 7,200 complex contributions while its
    # connection pass stays small. The smallest limit the correction admits
    # holds its traced peak, one byte less refuses, and the admitted result
    # equals the unlimited one. The residual accumulator is checked at the
    # exact count of distinct outside targets it grows to.
    rng = np.random.default_rng(29)
    m = 6
    h = rng.normal(size=(2 * m, 2 * m)) + 1j * rng.normal(size=(2 * m, 2 * m))
    h = (h + h.conj().T) / 2
    spin = np.arange(2 * m) >= m
    h[spin[:, None] != spin[None, :]] = 0
    table = fermion_table([(h[p, q], ((p, 1), (q, 0))) for p in range(2 * m) for q in range(2 * m) if h[p, q] != 0],
                          num_modes=2 * m)
    action = kernels.fermion_action(table, alpha_modes=range(m), beta_modes=range(m, 2 * m))
    labels = _sector(m, 3, 3)
    reference = int(labels[0])
    core = kernels.nested_aci(action, reference, (1, 8), admit=kernels.SortedAdmission(labels))
    row, x, _ = action.connections(labels)
    target, inside = kernels._positions(labels, x)
    entries = int(np.count_nonzero(inside & (target != row)))
    assert len(labels) == 400 and entries == 400 * 18
    limit = kernels._measured_space_bytes(len(labels), entries, 16, action.largest_group, 2 * m,
                                          action._diagonal_workspace(len(labels)))

    def correct(max_bytes):
        return kernels.measured_space(action, labels, core, reference, residual_tol=1e-4, skew_tol=1e-9,
                                      max_bytes=max_bytes)

    unlimited = correct(None)
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        bounded = correct(limit)
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()
    assert peak <= limit
    assert bounded["energy"] == unlimited["energy"] and np.array_equal(bounded["vector"], unlimited["vector"])
    with pytest.raises(ResourceLimitError):
        correct(limit - 1)
    _, reached, _ = action.connections(core.states)
    targets = len(np.setdiff1d(reached, core.states))
    limit = kernels._accumulator_bytes(targets, 16, len(core.states), action.largest_group, 2 * m)
    free = kernels._residuals(action, core.states, core.vector, None, None)
    bounded = kernels._residuals(action, core.states, core.vector, None, limit)
    assert all(np.array_equal(a, b) for a, b in zip(free, bounded))
    with pytest.raises(ResourceLimitError):
        kernels._residuals(action, core.states, core.vector, None, limit - 1)


@pytest.mark.parametrize("block_size", [kernels.SLAB, 12])
def test_mixed_spin_residue_pairs_across_blocks(monkeypatch, block_size):
    # Removing one electron of each spin from the full (3, 3) sector on seven orbitals
    # leaves (2, 2). Each residue has five choices of parent orbital for each spin.
    residues = _sector(7, 2, 2)
    parents = 5 * 5
    keys = np.tile(residues, parents)
    # A 25-key run can cross the normal block boundary and spans at least three 12-key blocks.
    monkeypatch.setattr(kernels, "SLAB", block_size)
    assert kernels._residue_pairs(keys) == len(residues) * comb(parents, 2)


def test_each_source_stores_at_most_its_counted_singles_and_doubles():
    # Dense Hermitian integrals of every spin combination, including strings that move an electron
    # between spins, give each canonical pair and quartet a nonzero coefficient. A source then reaches
    # each single target through its pair and the quartet of every other occupied orbital as spectator,
    # and each double target through one quartet. The expected count comes from the Hamming distances
    # to the other determinants of the sector, 2 for a single and 4 for a double.
    rng = np.random.default_rng(31)
    m, n = 4, 8
    h = rng.normal(size=(n, n))
    w = rng.normal(size=(n,) * 4)
    table = fermion_table(integrals.integral_rows(0.0, (h + h.T) / 2, (w + w.transpose(3, 2, 1, 0)) / 2),
                          num_modes=n)
    action = kernels.fermion_action(table, alpha_modes=range(m), beta_modes=range(m, n))
    assert action.integral_form
    for na, nb in ((2, 1), (2, 2), (1, 0), (0, 0), (4, 4)):
        labels = _sector(m, na, nb)
        row, x, _ = action.connections(labels)
        target, inside = kernels._positions(labels, x)
        keep = inside & (target != row)
        distance = kernels.popcount(labels[:, None] ^ labels[None, :])
        expected = (na + nb) * np.sum(distance == 2, axis=1) + np.sum(distance == 4, axis=1)
        assert np.array_equal(np.bincount(row[keep], minlength=len(labels)), expected)
        subset = labels[::2]
        internal = np.isin(labels[row], subset) & np.isin(x, subset) & (labels[row] != x)
        ceiling = len(subset) * len(table)
        assert kernels._measured_entries(subset, (na, nb), n, len(table), 1_000_000, ceiling) == int(internal.sum())
        edges = np.unique(np.stack([row[internal], x[internal]]), axis=1).shape[1]
        assert kernels._measured_entries(subset, (na, nb), n, len(table), 1_000_000, ceiling, distinct=True) == edges
        assert np.all(expected == kernels._source_contributions(m, na, nb, len(labels) - 1))
        # A single target receives N contributions, a double one.
        pairs, multiplicity = np.unique(np.stack([row[keep], target[keep]]), axis=1, return_counts=True)
        rank = distance[pairs[0], pairs[1]]
        assert np.all(multiplicity[rank == 2] == na + nb) and np.all(multiplicity[rank == 4] == 1)
    # Among five other determinants a source stores at most N contributions to each, all reached
    # when the five are singles of it.
    labels = _sector(m, 2, 1)
    source = labels[0]
    singles = labels[kernels.popcount(labels ^ source) == 2][:5]
    subset = np.sort(np.append(singles, source))
    row, x, _ = action.connections(np.array([source]))
    assert np.count_nonzero(kernels._positions(subset, x)[1] & (x != source)) == 15
    assert kernels._source_contributions(m, 2, 1, 5) == 15
    # The correction over the full (2, 2) sector stores N T1 + T2 = 50 contributions per source, and
    # every byte check it makes fits the forecast.
    labels = _sector(m, 2, 2)
    reference = int(labels[0])
    forecast = kernels.stage_bytes(table, dimension=1, eligible=len(labels), populations=(2, 2), measured_space=True)
    core = kernels.nested_aci(action, reference, (1,), admit=kernels.SortedAdmission(labels), max_bytes=forecast)
    kernels.measured_space(action, labels, core, reference, residual_tol=1e-4, skew_tol=1e-9, max_bytes=forecast)


def test_enrichment_bound_counts_distinct_substitutions_from_each_source():
    labels = _sector(8, 4, 4)
    distances = kernels.popcount(labels ^ labels[0])
    neighbors = int(np.count_nonzero((distances == 2) | (distances == 4)))
    # Each of four core determinants can nominate at most this many distinct external labels.
    args = (4, 4, 700, 8)
    expected = kernels.enrichment_bytes(*args, num_modes=16, eligible=4 * neighbors)
    forecast = kernels.enrichment_bytes(*args, num_modes=16, eligible=len(labels), populations=(4, 4))
    written = kernels.enrichment_bytes(*args, num_modes=16, eligible=len(labels), integral_form=False)
    assert forecast == expected < written


def test_written_strings_keep_the_row_bound_per_source():
    # The hop a0 -> a1 written as a+_1 a_0, as the non-normal-ordered -a_0 a+_1 (which keeps the table in
    # written form) and with each ordering of the spectator b0 (mode 2), plus the reverse hops. The
    # written action applies every string, so |a0 b0> (label 5) gives |a1 b0> (6) six contributions,
    # more than the N T1 + T2 = 5 an integral-form action gives a source of this sector, and at most the
    # M written strings, which the forecast keeps per source.
    hops = [((1, 1), (0, 0)), ((0, 0), (1, 1)), ((1, 1), (2, 1), (2, 0), (0, 0)), ((2, 1), (1, 1), (2, 0), (0, 0)),
            ((1, 1), (2, 1), (0, 0), (2, 0)), ((2, 1), (1, 1), (0, 0), (2, 0))]
    signs = [1, -1, 1, -1, -1, 1]
    reverse = [tuple((mode, 1 - create) for mode, create in reversed(ops)) for ops in hops]
    table = fermion_table([(0.5 * s, ops) for s, ops in zip(signs + signs, hops + reverse)], num_modes=4)
    action = kernels.fermion_action(table, alpha_modes=(0, 1), beta_modes=(2, 3))
    assert not action.integral_form
    labels = _sector(2, 1, 1)
    row, x, _ = action.connections(labels)
    target, inside = kernels._positions(labels, x)
    keep = inside & (target != row)
    stored = np.bincount(row[keep], minlength=len(labels))
    assert stored[labels.tolist().index(5)] == 6 > kernels._source_contributions(2, 1, 1, 3) == 5
    assert stored.max() <= len(table.coefficients)
    forecast = kernels.stage_bytes(table, dimension=1, eligible=4, populations=(1, 1), measured_space=True)
    assert forecast >= kernels._measured_space_bytes(4, int(stored.sum()), 8, action.largest_group, 4,
                                                     action._diagonal_workspace(4))
    core = kernels.nested_aci(action, 5, (1,), admit=kernels.SortedAdmission(labels), max_bytes=forecast)
    kernels.measured_space(action, labels, core, 5, residual_tol=1e-4, skew_tol=1e-9, max_bytes=forecast)


def _traced(function):
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        value = function()
        return value, tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("hopping", [False, True])
def test_wide_correction_charges_its_diagonal_before_allocating(hopping):
    # 72 modes, one alpha and one beta electron, on 512 determinants (alpha
    # orbital i // 36, beta orbital i % 36): a constant that cancels, or one
    # alpha hopping pair whose 2x2 blocks have eigenvalues -1 and 1. Neither
    # has a diagonal one-body or pair term. The correction's smallest
    # admitting limit holds its traced peak, one byte less refuses, and the
    # energy is 0 or -1.
    m = 36
    rows = [(1.0, ((0, 1), (1, 0))), (1.0, ((1, 1), (0, 0)))] if hopping else [(0.75, ()), (-0.75, ())]
    action = kernels.fermion_action(fermion_table(rows, num_modes=2 * m), alpha_modes=range(m), beta_modes=range(m, 2 * m))
    labels = kernels.label_array([1 << (i // m) | 1 << (m + i % m) for i in range(512)], 2 * m)
    reference = 1 | 1 << m
    core = kernels.nested_aci(action, reference, (1,), admit=kernels.SortedAdmission(labels))
    # Alpha orbitals 0 and 1 exchange with every beta orbital, in both directions.
    entries = 2 * m if hopping else 0
    limit = kernels._measured_space_bytes(512, entries, 8, action.largest_group, 2 * m, action._diagonal_workspace(512))

    def correct(max_bytes):
        return kernels.measured_space(action, labels, core, reference, residual_tol=1e-4, skew_tol=1e-9, max_bytes=max_bytes)

    result, peak = _traced(lambda: correct(limit))
    assert peak <= limit
    assert result["offdiagonal_entries"] == entries
    assert result["energy"] == pytest.approx(-1.0 if hopping else 0.0, abs=1e-12)
    with pytest.raises(ResourceLimitError):
        correct(limit - 1)


@pytest.mark.parametrize("skew", [0., 1e-9])
def test_frontier_trial_and_full_residual_against_independent_hamiltonian(skew):
    # In the one-alpha-electron sector the supplied one-body array is the
    # entire Hamiltonian. The measured ground vector on orbitals 0 and 1 is
    # proportional to (1,i). Its contributions to orbital 2 cancel, even
    # though orbital 2 couples to the core's single orbital 0.
    h = np.diag([-1., -1., 0.4, -0.3, 2.]).astype(complex)
    for i, j, value in ((0, 1, 0.5j), (2, 0, 0.55+0.2j), (2, 1, -0.2+0.55j),
                        (3, 0, 0.3j), (3, 1, -0.1+0.15j), (2, 3, 0.2+0.5j), (4, 0, 2.)):
        h[i, j], h[j, i] = value, value.conjugate()
    h[2, 1] += skew * (0.7 + 0.5j)
    h[2, 3] -= skew * 0.3j
    rows = [(h[i, j], ((i, 1), (j, 0))) for i, j in zip(*np.nonzero(h), strict=True)]
    table = fermion_table(rows, num_modes=10)
    action = kernels.fermion_action(table, alpha_modes=range(5), beta_modes=range(5, 10))
    measured = kernels.label_array([1, 2], 10)
    core = kernels.nested_aci(action, 1, (1,), admit=kernels.SortedAdmission(measured))
    correction = kernels.measured_space(action, measured, core, 1, residual_tol=1e-12, skew_tol=2e-9, keep_residual=True)
    psi = correction["vector"]
    np.testing.assert_allclose(correction["residual_vector"], h[:2, :2] @ psi - correction["energy"] * psi,
                               rtol=0, atol=1e-14)
    product = kernels.ProductAdmission([1, 2, 4, 8], [0], 5)  # exclude the strongly coupled fifth orbital
    limit = kernels.enrichment_bytes(2, 2, len(table), 16, num_modes=10, eligible=product.size)
    result = kernels.enrich_frontier(action, measured, core, correction, product, 2, limit, 2e-9, exact_hermitian=not skew)
    assert result["added"] == 2 and result["labels"].tolist() == [1, 2, 4, 8]
    assert result["string_applications"] == (1 + (3 if skew else 2) * 2) * len(rows)

    basis = np.zeros((4, 3), complex)
    basis[:2, 0], basis[2:, 1:] = psi, np.eye(2)
    trial = basis.conj().T @ h[:4, :4] @ basis
    energies, vectors = np.linalg.eigh((trial + trial.conj().T) / 2)
    expected = basis @ vectors[:, 0]
    actual = result["vector"]
    np.testing.assert_allclose(np.outer(actual, actual.conj()), np.outer(expected, expected.conj()), rtol=0, atol=1e-13)
    assert result["energy"] == pytest.approx(energies[0], rel=0, abs=1e-14)
    residual = np.linalg.norm(h[:4, :4] @ expected - energies[0] * expected)
    assert result["residual"] == pytest.approx(residual, rel=0, abs=1e-13)
    assert residual > 1e-4 and result["energy"] < correction["energy"]
    with pytest.raises(ResourceLimitError):
        kernels.enrich_frontier(action, measured, core, correction, product, 2, 100, 2e-9)
    if skew:
        with pytest.raises(ArithmeticError, match="anti-Hermitian"):
            kernels.enrich_frontier(action, measured, core, correction, product, 2, limit, 1e-12)
    empty = kernels.enrich_frontier(action, measured, core, correction, kernels.SortedAdmission(measured),
                                    2, limit, 2e-9)
    assert empty["added"] == 0 and empty["string_applications"] == len(rows)
    assert empty["energy"] == correction["energy"] and empty["residual"] == correction["residual"]
    np.testing.assert_array_equal(empty["vector"], psi)


def test_wide_ranking_charges_its_diagonal_entries_before_scoring():
    # 72 modes, (1, 1): alpha orbital 0 hops to every other alpha orbital,
    # with an on-site energy on alpha 0 and a pair term between alpha 0 and
    # beta 0, so ranking the 35 alpha singles of the reference forms the
    # occupation and pair products. That stage needs the most here; its
    # check admits the run at its figure with the traced peak inside (up to
    # 1 KiB of fixed-size Python objects, which the checks do not count) and
    # the result unchanged, and refuses one byte below.
    m = 36
    rows = [(0.4, ((0, 1), (0, 0))), (0.9, ((0, 1), (m, 1), (m, 0), (0, 0)))]
    rows += [(-0.2, ((p, 1), (0, 0))) for p in range(1, m)] + [(-0.2, ((0, 1), (p, 0))) for p in range(1, m)]
    action = kernels.fermion_action(fermion_table(rows, num_modes=2 * m), alpha_modes=range(m), beta_modes=range(m, 2 * m))
    reference = 1 | 1 << m
    limit = kernels._ranking_bytes(m - 1, 8, 2 * m) + action._diagonal_workspace(m - 1)
    free = kernels.nested_aci(action, reference, (1, 2))
    bounded, peak = _traced(lambda: kernels.nested_aci(action, reference, (1, 2), max_bytes=limit))
    assert peak <= limit + 1024
    assert bounded.steps[0]["external_labels_scored"] == m - 1
    assert np.array_equal(bounded.states, free.states) and bounded.energy == free.energy
    with pytest.raises(ResourceLimitError):
        kernels.nested_aci(action, reference, (1, 2), max_bytes=limit - 1)


def test_double_excitation_ranking_respects_workspace_limit():
    # Two alpha and two beta electrons in four spatial orbitals. Each occupied
    # alpha-beta pair can move to each of four virtual alpha-beta pairs.
    alpha, beta = (0, 1, 2, 3), (4, 5, 6, 7)
    rows = [(1., ((0, 1), (4, 1), (4, 0), (0, 0)))]
    for i, j, a, b in product(alpha[:2], beta[:2], alpha[2:], beta[2:]):
        rows.extend([(0.2, ((a, 1), (b, 1), (j, 0), (i, 0))),
                     (0.2, ((i, 1), (j, 1), (b, 0), (a, 0)))])
    action = kernels.fermion_action(fermion_table(rows, num_modes=8), alpha_modes=alpha, beta_modes=beta)

    def ranked(limit):
        return quartets.reference_quartets(action, 0b00110011, alpha_modes=alpha, beta_modes=beta, max_bytes=limit)

    with pytest.raises(ResourceLimitError, match="QSCI double excitation ranking"):
        ranked(3000)
    assert len(ranked(5000)) == 16


def test_spin_string_product_admits_unmeasured_recombinations_and_partner_rules():
    rng = np.random.default_rng(19)
    m = 3
    h, w = _random_integrals(rng, m)
    h = (h + h[np.ix_(np.r_[m:2 * m, :m], np.r_[m:2 * m, :m])]) / 2  # exchange-symmetric copy
    swap = np.r_[m:2 * m, :m]
    w = (w + w[np.ix_(swap, swap, swap, swap)]) / 2
    table = fermion_table(integrals.integral_rows(0.0, h, w), num_modes=2 * m)
    action = kernels.fermion_action(table, alpha_modes=range(m), beta_modes=range(m, 2 * m))
    exact_skew = _fermion_structure(table, range(m), range(m, 2 * m))[3]
    reference = 0b001_001
    # Two measured valid outcomes (a1, b1) and (a2, b2) and one with an invalid beta half.
    labels = np.array(sorted([0b010_001, 0b001_100, 0b011_010]), dtype=np.uint64)
    counts = np.array([5, 3, 2], dtype=np.int64)
    common = dict(n_alpha=1, n_beta=1, reference=reference, spin_orbitals="restricted", caps=(1, 4))
    # Joint halves {001, 100} x {001, 010} (reference halves included); the
    # individual source adds alpha 010 from the outcome whose beta half fails.
    joint = selection.reduce_counts(action, labels, counts, candidates="spin_strings", half_source="joint",
                                    spin_partners="off", exchange_skew=exact_skew, hartree=None, **common)
    individual = selection.reduce_counts(action, labels, counts, candidates="spin_strings", half_source="individual",
                                         spin_partners="off", exchange_skew=exact_skew, hartree=None, **common)
    assert joint.eligible_dimension == 4 and len(joint.selected) == 4 and individual.eligible_dimension == 6
    recombined = joint.flags & selection.RECOMBINED
    assert 0b010_100 in [int(x) for x in joint.selected]  # (a2, b1): no measured witness
    assert np.all(joint.raw_counts[recombined != 0] == 0) and np.any(recombined)
    # The exactly symmetric input verifies partners without a hartree value.
    exact = selection.reduce_counts(action, labels, counts, candidates="measured", spin_partners="if_verified",
                                    exchange_skew=exact_skew, hartree=None, **common)
    assert exact_skew == 0 and exact.spin_partners["realized"] == "on"
    # A shift of 1e-6 on the alpha one-body diagonal is a skew that needs the hartree scale: off with
    # if_verified, refused with on.
    skewed_table = fermion_table(integrals.integral_rows(0.0, h + 1e-6 * np.eye(2 * m) * (np.arange(2 * m) < m), w),
                                 num_modes=2 * m)
    skewed = kernels.fermion_action(skewed_table, alpha_modes=range(m), beta_modes=range(m, 2 * m))
    skew = _fermion_structure(skewed_table, range(m), range(m, 2 * m))[3]
    assert skew == pytest.approx(1e-6, rel=1e-9)
    off = selection.reduce_counts(skewed, labels, counts, candidates="measured", spin_partners="if_verified",
                                  exchange_skew=skew, hartree=None, **common)
    assert off.spin_partners["realized"] == "off"
    with pytest.raises(ValueError, match="hartree"):
        selection.reduce_counts(skewed, labels, counts, candidates="measured", spin_partners="on",
                                exchange_skew=skew, hartree=None, **common)


def _recovery_weight(y, h):
    """w_h(y) of arXiv:2405.05068v3 Eq. (18) with delta = 0.01: the segments through (0, 0), (h, 0.01) and (1, 1)."""
    return float(np.interp(y, [0.0, h, 1.0], [0.0, 0.01, 1.0]))


def _successive_sets(weights, k):
    """Probability of each k-set drawn one at a time, each draw proportional to weight among those left."""
    out = {}
    for ordered in permutations(range(len(weights)), k):
        probability, left = 1.0, sum(weights)
        for i in ordered:
            probability *= weights[i] / left
            left -= weights[i]
        out[frozenset(ordered)] = out.get(frozenset(ordered), 0.0) + probability
    return out


def test_recovery_draws_each_repair_by_successive_sampling_with_the_occupation_weights():
    # m = 6, one outcome per seed. Its alpha half holds orbitals 0 and 1 and
    # n_alpha = 4, so two of the empty orbitals 2-5 are filled with weights
    # w_eta(p), eta = 2/3. Orbital 5 has occupation 0 and weight 0, and the
    # occupations 0.55 and 0.45 of orbitals 2 and 4 lie between 1/3 and 2/3,
    # where the breakpoint 1/3 would raise their weights 40-fold and 27-fold.
    # Its beta half holds orbitals 0-2 and n_beta = 1, so two of them are
    # emptied with weights w_{1-eta}(1 - p), eta = 1/6, the complementary
    # breakpoint.
    m, draws = 6, 4000
    alpha = np.array([0.5, 0.5, 0.55, 0.9, 0.45, 0.0])
    beta = np.array([0.5, 0.9, 0.95, 0.1, 0.1, 0.1])
    label = kernels.label_array([0b000011 | 0b000111 << m], 2 * m)
    fill = _successive_sets([_recovery_weight(p, 4 / 6) for p in alpha[2:]], 2)
    empty = _successive_sets([_recovery_weight(1 - p, 5 / 6) for p in beta[:3]], 2)
    filled, emptied = Counter(), Counter()
    for seed in range(draws):
        (out,), weights = recovery.recover(label, np.array([3]), (alpha, beta), n_alpha=4, n_beta=1, m=m, seed=seed)
        out = int(out)
        assert weights.tolist() == [1.0] and out & 0b11 == 0b11 and out >> (m + 3) == 0
        filled[frozenset(i - 2 for i in range(2, m) if out >> i & 1)] += 1
        emptied[frozenset(i for i in range(3) if not out >> (m + i) & 1)] += 1
    for observed, expected in ((filled, fill), (emptied, empty)):
        assert set(observed) <= {s for s, p in expected.items() if p > 0}
        for subset, p in expected.items():
            # Binomial count over independent draws, within 5 standard deviations.
            assert abs(observed[subset] - draws * p) <= 5 * np.sqrt(draws * p * (1 - p))
    # Emptying with the filling breakpoint eta = 1/6 instead of 1 - eta = 5/6
    # would keep beta orbital 0 in all but about 1 of the 4000 draws.
    single = _successive_sets([_recovery_weight(1 - p, 1 / 6) for p in beta[:3]], 2)[frozenset({1, 2})]
    assert abs(emptied[frozenset({1, 2})] - draws * single) > 10 * np.sqrt(draws * single)


@pytest.mark.parametrize("m", [32, 36])
def test_recovery_repairs_each_spin_within_its_own_population_and_prior(m):
    # 64- and 72-mode labels, n_alpha = 5 and n_beta = 9. The alpha prior is 0
    # and the beta prior 1 on the even orbitals, so alpha may fill only odd
    # orbitals and beta may empty only odd orbitals; exchanged spins or
    # misplaced bits would fill or empty an even orbital. Kept halves stay.
    rng = np.random.default_rng(5)
    odd = np.arange(m) % 2 == 1
    alpha, beta = np.where(odd, rng.uniform(0.05, 1.0, m), 0.0), np.where(odd, rng.uniform(0.05, 0.95, m), 1.0)

    def half(count):
        return sum(1 << int(i) for i in rng.choice(m, count, replace=False))

    for seed in range(30):
        a, b = half([2, 5, 8][seed % 3]), half([6, 9, 12][seed // 3 % 3])
        (out,), _ = recovery.recover(kernels.label_array([a | b << m], 2 * m), [1], (alpha, beta), n_alpha=5,
                                     n_beta=9, m=m, seed=seed)
        a2, b2 = int(out) & ((1 << m) - 1), int(out) >> m
        assert a2.bit_count() == 5 and b2.bit_count() == 9
        for before, after in ((a, a2), (b, b2)):
            assert after & before in (before, after)
        assert not any((a2 & ~a) >> i & 1 for i in range(0, m, 2))
        assert not any((b & ~b2) >> i & 1 for i in range(0, m, 2))


def test_recovery_gives_the_same_corrections_for_the_same_seed_whatever_the_chunk_size(monkeypatch):
    # 72 modes, 200 distinct outcomes with halves of 3 to 9 electrons. The
    # same seed gives the same corrected outcomes and weights when each chunk
    # holds one outcome.
    m, rng = 36, np.random.default_rng(3)
    rows = {sum(1 << int(i) for i in rng.choice(m, rng.integers(3, 10), replace=False))
            | sum(1 << int(i) for i in rng.choice(m, rng.integers(3, 10), replace=False)) << m for _ in range(200)}
    labels = kernels.label_array(sorted(rows), 2 * m)
    counts = rng.integers(1, 50, len(labels))
    prior = (rng.uniform(0.01, 0.99, m), rng.uniform(0.01, 0.99, m))
    first = recovery.recover(labels, counts, prior, n_alpha=6, n_beta=5, m=m, seed=11)
    again = recovery.recover(labels, counts, prior, n_alpha=6, n_beta=5, m=m, seed=11)
    other = recovery.recover(labels, counts, prior, n_alpha=6, n_beta=5, m=m, seed=12)
    monkeypatch.setattr(recovery, "_KEY_ENTRIES", m)
    chunked = recovery.recover(labels, counts, prior, n_alpha=6, n_beta=5, m=m, seed=11)
    for result in (again, chunked):
        assert result[0].tolist() == first[0].tolist() and np.array_equal(result[1], first[1])
    assert other[0].tolist() != first[0].tolist()
    assert first[0].tolist() == sorted(first[0].tolist()) and first[1].sum() == pytest.approx(1.0, abs=1e-12)


def test_recovery_fixes_empty_and_full_targets_and_adds_multiplicities_exactly():
    # m = 3. n_alpha = 0 and n_beta = 3 allow one determinant, so every
    # outcome becomes it, even with a prior of zeros that weights no orbital.
    m = 3
    labels = kernels.label_array([0b000_001, 0b010_000, 0b011_110, 0b101_111], 2 * m)
    corrected, weights = recovery.recover(labels, np.array([3, 5, 7, 11]), (np.zeros(m), np.zeros(m)), n_alpha=0,
                                          n_beta=m, m=m, seed=0)
    assert [int(x) for x in corrected] == [0b111_000] and weights.tolist() == [1.0]
    # With n_alpha = 0 and valid beta halves, outcomes with equal beta halves
    # merge, and each weight is the integer sum of their counts over the total.
    rows = {0b010_001: 2**40 + 1, 0b010_110: 3, 0b100_000: 2**40, 0b100_011: 5, 0b001_111: 7}
    labels = kernels.label_array(sorted(rows), 2 * m)
    corrected, weights = recovery.recover(labels, np.array([rows[int(x)] for x in labels]), (np.zeros(m), np.zeros(m)),
                                          n_alpha=0, n_beta=1, m=m, seed=0)
    total = sum(rows.values())
    assert [int(x) for x in corrected] == [0b001_000, 0b010_000, 0b100_000]
    assert weights.tolist() == [7 / total, (2**40 + 4) / total, (2**40 + 5) / total]


def test_recovery_fills_and_empties_only_orbitals_of_positive_weight_and_refuses_bad_inputs():
    # m = 2, one electron per spin. A deficient alpha half (00) with prior
    # (1, 0) can only fill alpha orbital 0; an excess beta half (11) with
    # prior (0, 1) can only empty beta orbital 0. Exchanged spins or reversed
    # bits pick the other orbital.
    labels = np.array([0b11_00], dtype=np.uint64)
    prior = (np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    corrected, weights = recovery.recover(labels, np.array([4]), prior, n_alpha=1, n_beta=1, m=2, seed=1)
    assert [int(x) for x in corrected] == [0b10_01] and weights.tolist() == [1.0]
    # No empty alpha orbital of positive occupation, or no occupied beta
    # orbital of occupation below one: the weighted draw is undefined.
    for bad in ((np.zeros(2), prior[1]), (prior[0], np.ones(2))):
        with pytest.raises(ValueError, match="halves='individual'"):
            recovery.recover(labels, np.array([4]), bad, n_alpha=1, n_beta=1, m=2, seed=1)
    cases = [(labels, [4], (np.ones(3), prior[1]), {}, "2 alpha and 2 beta"),
             (labels, [4], (np.array([np.nan, 0.0]), prior[1]), {}, "finite"),
             (labels, [4], (np.array([1.5, 0.0]), prior[1]), {}, "finite"),
             (labels, [4], prior, {"n_alpha": 3}, r"\[0, 2\]"),
             (np.array([5, 3], np.uint64), [1, 1], prior, {}, "ascending"),
             (np.array([3, 3], np.uint64), [1, 1], prior, {}, "ascending"),
             (np.array([16], np.uint64), [1], prior, {}, "below 2\\*\\*4"),
             (labels, [4.0], prior, {}, "positive integers"),
             (labels, [0], prior, {}, "positive integers")]
    for rows, counts, bad, populations, message in cases:
        with pytest.raises(ValueError, match=message):
            recovery.recover(rows, np.array(counts), bad, m=2, seed=1, **({"n_alpha": 1, "n_beta": 1} | populations))


@pytest.mark.parametrize("m", [32, 36])
def test_recovery_keeps_high_bits_of_64_and_72_mode_labels(m):
    # One electron per spin, prior alpha = e_0, beta = e_{m-1}: a deficient
    # alpha half can only fill alpha orbital 0 and an excess beta half can
    # only empty beta orbital 0, so every outcome is deterministic. Valid rows
    # reach bits 0, 28, m-1, m, m+28 and 2m-1 (63 or 71); the mixed row
    # (alpha empty, beta orbitals 0 and m-1) becomes the first valid row and
    # adds its weight there.
    top, q = 2 * m - 1, 2 * m
    first, second, third = 1 | 1 << top, 1 << (m - 1) | 1 << m, 1 << 28 | 1 << (m + 28)
    mixed = 1 << m | 1 << top
    labels = kernels.label_array(sorted([first, second, third, mixed]), q)
    weights = {first: 3, second: 2, third: 4, mixed: 5}
    prior = (np.eye(m)[0], np.eye(m)[m - 1])
    corrected, probabilities = recovery.recover(labels, np.array([weights[int(x)] for x in labels]), prior,
                                                n_alpha=1, n_beta=1, m=m, seed=132)
    expected = [x for x in sorted([first, second, third])]
    assert [int(x) for x in corrected] == expected
    np.testing.assert_allclose(probabilities, [{first: 8, second: 2, third: 4}[x] / 14 for x in expected], rtol=0,
                               atol=1e-15)


def test_empty_counts_give_the_reference_result_with_zero_measured_support():
    # No returned outcome: the reference is still admitted, so both policies
    # return the one-determinant reference energy, no measured label and no
    # fabricated count.
    table = fermion_table([(0.75, ()), (-1.0, ((0, 1), (1, 0))), (-1.0, ((1, 1), (0, 0)))], num_modes=4)
    action = kernels.fermion_action(table, alpha_modes=(0, 1), beta_modes=(2, 3))
    empty = kernels.label_array([], 4)
    for candidates in ("measured", "spin_strings"):
        r = selection.reduce_counts(action, empty, np.zeros(0, np.int64), n_alpha=1, n_beta=1, reference=0b0101,
                                    candidates=candidates, spin_partners="off", spin_orbitals="restricted",
                                    exchange_skew=0.0, caps=(1, 4), hartree=None)
        assert [int(x) for x in r.selected] == [0b0101] and r.energy == 0.75
        assert r.raw_counts.tolist() == [0] and r.returned_shots == 0 and r.membership_counts["reference_only"] == 1
        assert r.stop_reason == "frontier_exhausted"


def test_wide_labels_select_a_high_bit_determinant_without_a_dense_tensor():
    # 72 modes: hopping between alpha orbital 5 and alpha orbital 34 (canonical
    # bit 34) plus a beta electron. A dense two-body tensor would need
    # 8 * 72**4 bytes, far above the 10 MB limit used here.
    m = 36
    table = fermion_table([(-0.5, ((5, 1), (34, 0))), (-0.5, ((34, 1), (5, 0))), (0.2, ((34, 1), (34, 0))),
                           (1.0, ())], num_modes=2 * m)
    action = kernels.fermion_action(table, alpha_modes=range(m), beta_modes=range(m, 2 * m), max_bytes=10_000_000)
    reference = (1 << 5) | (1 << (m + 70 - m))
    high = (1 << 34) | (1 << 70)
    labels = kernels.label_array(sorted([reference, high]), 2 * m)
    r = selection.reduce_counts(action, labels, np.array([7, 3]), n_alpha=1, n_beta=1, reference=reference,
                                candidates="measured", spin_partners="off", spin_orbitals="unrestricted",
                                exchange_skew=0.0, caps=(1, 2), hartree=None, max_bytes=10_000_000)
    assert [int(x) for x in r.selected] == [reference, high]
    expected = 1.0 + np.linalg.eigvalsh(np.array([[0.0, -0.5], [-0.5, 0.2]]))[0]
    assert r.energy == pytest.approx(expected, abs=1e-14)
    words = kernels.label_words(r.selected, 2 * m)
    assert words.shape == (2, 2) and [int(x) for x in kernels.labels_from_words(words, 2 * m)] == [reference, high]
    # Recorded two-word outcomes whose bit j is reversed onto canonical bit 71 - j.
    reversed_words = kernels.label_words(kernels.label_array([int(f"{high:072b}"[::-1], 2)], 2 * m), 2 * m)
    assert [int(x) for x in kernels.canonical_labels(reversed_words, range(71, -1, -1), 2 * m)] == [high]


def test_quartet_amplitudes_signs_and_window_order():
    pytest.importorskip("qiskit")
    from qiskit.quantum_info import Statevector

    # Two disjoint quartets with opposite angle signs: all four amplitudes.
    blocks = [{"holes": [0, 4], "particles": [2, 6], "theta": -0.37},
              {"holes": [1, 5], "particles": [3, 7], "theta": 0.58}]
    reference = 0b00110011
    state = Statevector(quartets.circuit_of(quartets.excitation_operations(blocks, reference, 8), 8)).data
    expected = np.zeros(256)
    for a in (0, 1):
        for b in (0, 1):
            expected[reference ^ (0x55 if a else 0) ^ (0xAA if b else 0)] = \
                (np.sin(-0.37) if a else np.cos(-0.37)) * (np.sin(0.58) if b else np.cos(0.58))
    np.testing.assert_allclose(state, expected, rtol=0, atol=1e-13)
    # Dressed sign witness: two sites, one electron per spin, one quartet to
    # |1a 1b>, one exchange per spin. The reference amplitude is
    # (3 cos t - sin t)/4, so t = +pi/4 and -pi/4 give 1/8 and 1/2.
    for theta, probability in ((np.pi / 4, 1 / 8), (-np.pi / 4, 1 / 2)):
        ops = quartets.excitation_operations([{"holes": [0, 2], "particles": [1, 3], "theta": theta}], 0b0101, 4,
                                       mixing=[[(0, 1)]])
        amplitude = Statevector(quartets.circuit_of(ops, 4)).data[0b0101]
        assert abs(amplitude) ** 2 == pytest.approx(probability, abs=1e-13)
    # Window composition: one electron per spin at site 0; only A then B
    # moves it 0 -> 1 -> 2, each exchange with probability 1/4.
    design = {"n": 3, "ref": 0b001_001, "A": [0, 1], "B": [1, 2], "path": [0, 1, 2], "phase": [0, -1.07, 0]}
    for arm in ("AB", "BA", "AA", "BB"):
        probabilities = Statevector(quartets.circuit_of(quartets.window_operations(design, arm), 6)).probabilities([2, 5])
        assert probabilities[3] == pytest.approx(1 / 256 if arm == "AB" else 0, abs=1e-13)
    counts = quartets.logical_counts(quartets.window_operations(design, "AB"))
    assert counts == {"x": 2, "xx_plus_yy": 4, "cp": 1}
    # The onsite phases sit between the windows, where they change the
    # interference of the second window. A diagonal phase after the last
    # window could not change any measured probability.
    design = {"n": 5, "ref": 0b00011_00011, "A": [0, 1, 2, 3], "B": [1, 2, 3, 4], "path": [0, 2, 1, 3, 4],
              "phase": [0.1, -1.07, 0.8, -0.9, 0.6]}
    with_phase = Statevector(quartets.circuit_of(quartets.window_operations(design, "AB"), 10)).probabilities()
    without = Statevector(quartets.circuit_of(quartets.window_operations({**design, "phase": [0.0] * 5}, "AB"),
                                              10)).probabilities()
    assert np.abs(with_phase - without).sum() > 1e-3
