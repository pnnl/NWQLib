"""Chemistry-input anchors for ADAPT-GCiM."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from _h2_sto3g_reference import (
    H2_STO3G_JW_TERMS,
    H2_STO3G_M7_ROUNDING,
    H2_STO3G_M7_TERMS,
)
from nwqlib.algorithms.gcim import (
    build_gcim_chemistry_problem,
    chemistry_reference_diagnostic,
    qubit_operator_to_sparse_pauli,
)
from nwqlib._prepared_execution import Run
from nwqlib.core.planning import RandomStreams
from _fermionic_references import (
    jw_double_excitation_generator,
    jw_single_excitation_generator,
)


def _require_chemistry_extras() -> None:
    pytest.importorskip("openfermion")
    pytest.importorskip("pyscf")


def _sparse_pauli_dict(operator) -> dict[str, float]:
    return {
        str(pauli): float(np.real_if_close(coefficient))
        for pauli, coefficient in zip(operator.paulis, operator.coeffs, strict=True)
    }


def test_h2_pyscf_openfermion_pipeline_matches_stored_table_and_published_m7() -> None:
    _require_chemistry_extras()

    data = build_gcim_chemistry_problem(
        "H 0 0 0; H 0 0 0.7414",
        basis="sto-3g",
        unit="Angstrom",
        name="H2/STO-3G chemistry input anchor",
        reference_methods=("mp2", "ccsd"),
    )

    assert data.num_qubits == 4
    assert data.metadata["active_space"] is None
    assert data.reference_occupations == (1, 1, 0, 0)
    np.testing.assert_array_equal(data.adapt_method().initial_state._physical, (1, 1, 0, 0))
    panel = data.reference_panel
    assert panel["label"] == "application context, not a validation gate"
    # PySCF energies are iterative-solver convergence anchors; platform BLAS
    # variance makes 1e-8 the intended tolerance class.
    assert panel["e_hf"] == pytest.approx(-1.116684387085341, rel=0.0, abs=1.0e-8)
    assert panel["e_mp2"] == pytest.approx(-1.1298551535553099, rel=0.0, abs=1.0e-8)
    assert panel["e_ccsd"] == pytest.approx(-1.1372703406409217, rel=0.0, abs=1.0e-8)
    assert data.metadata["chemistry_reference_panel"] == panel

    terms = _sparse_pauli_dict(data.hamiltonian)
    electronic_terms = dict(terms)
    electronic_terms["IIII"] -= data.nuclear_repulsion_energy
    assert set(electronic_terms) == {label for label, _ in H2_STO3G_JW_TERMS}
    for label, expected in H2_STO3G_JW_TERMS:
        assert electronic_terms[label] == pytest.approx(expected, rel=0.0, abs=1.0e-8)
    # Independent published anchor at its printed precision; M7 includes the
    # nuclear repulsion in the identity term, like the total Hamiltonian here.
    for label, printed in H2_STO3G_M7_TERMS:
        assert terms[label] == pytest.approx(printed, rel=0.0, abs=H2_STO3G_M7_ROUNDING + 1.0e-9)

    exact_total_ground = float(np.linalg.eigvalsh(data.hamiltonian.to_matrix())[0])
    problem = data.eigenproblem()
    method = data.adapt_method()
    plan = method.plan(
        problem,
        output=problem.default_output(),
        execution="classical",
        shots=None,
        rng=RandomStreams(7),
    )
    result = Run(plan).wait(timeout=30, poll_interval=0)
    assert all(row.residual_norm is None for row in result.history)
    assert result.eigenvalue == pytest.approx(exact_total_ground, rel=0.0, abs=1.0e-6)
    chemistry_refs = chemistry_reference_diagnostic(data.metadata, energy=result.eigenvalue)
    assert chemistry_refs["reference_panel"] == panel
    assert chemistry_refs["correlation_fraction"] == (
        (result.eigenvalue - panel["e_hf"]) / (panel["e_ccsd"] - panel["e_hf"])
    )
    assert chemistry_refs["correlation_fraction"] == pytest.approx(1.0, rel=0.0, abs=1e-4)
    assert plan.reconstruction.pool[result.selected[0]].family == "double_singlet"

    # Actual chemistry reference production remains occupation/order preserving.
    # Little-endian basis index: each occupied mode j contributes 2**j.
    reference = np.zeros(2**data.num_qubits, dtype=complex)
    reference[sum(2**mode for mode, bit in enumerate(data.reference_occupations) if bit)] = 1.0
    expectation = float(
        np.vdot(reference, data.hamiltonian.to_matrix(sparse=True) @ reference).real
    )
    assert expectation == pytest.approx(data.rhf_energy, rel=0.0, abs=1.0e-8)
    np.testing.assert_allclose(
        Statevector.from_instruction(data.reference_preparation).data, reference, rtol=0.0, atol=0.0
    )


def test_h4_closed_shell_reference_expectation_equals_rhf_energy() -> None:
    _require_chemistry_extras()

    data = build_gcim_chemistry_problem(
        "H 0 0 0; H 0 0 0.75; H 0 0 1.5; H 0 0 2.25",
        basis="sto-3g",
        unit="Angstrom",
        name="H4/STO-3G closed-shell reference anchor",
    )

    assert data.num_qubits == 8
    # PySCF energies are iterative-solver convergence anchors; platform BLAS
    # variance makes 1e-8 the intended tolerance class.
    assert data.reference_panel["e_hf"] == pytest.approx(
        -2.103290822999874, rel=0.0, abs=1.0e-8
    )
    # For a computational basis state |n>, <n|Z_j|n> = (-1)**n_j and every
    # string containing X or Y has zero expectation, so the sum below over the
    # I/Z strings is <n|H|n>. H uses the converged RHF orbitals, in which the
    # closed-shell determinant's energy is exactly E_HF, so SCF convergence
    # does not enter. Each discarded term with |c| <= coefficient_cutoff = 1e-12
    # moves the sum by at most 1e-12. On eight modes at most 120 number-diagonal
    # fermionic terms (8 one-body, 112 two-body) and 256 I/Z strings can
    # contribute, below 4e-10 in total. Floating-point roundoff in the
    # coefficients, this sum and E_HF stays below 1e-12 at this size.
    paulis = data.hamiltonian.paulis
    diagonal = ~paulis.x.any(axis=1)
    signs = (-1.0) ** (paulis.z[diagonal] @ np.array(data.reference_occupations))
    expectation = float(np.sum(signs * data.hamiltonian.coeffs[diagonal].real))
    assert expectation == pytest.approx(data.rhf_energy, rel=0.0, abs=1.0e-9)


def test_rhf_orbital_signs_do_not_change_the_hamiltonian(monkeypatch) -> None:
    _require_chemistry_extras()
    import pyscf.scf

    # Stretched linear H4: its MOs alternate inversion parity, so flipping one
    # MO changes the sign of integrals with an odd count of that index. In H2
    # every nonzero integral has an even count of each index.
    geometry = "; ".join(f"H 0 0 {2.0 * index}" for index in range(4))
    reference = build_gcim_chemistry_problem(geometry, basis="sto-3g")
    original = pyscf.scf.RHF

    def rhf_with_flipped_orbital(mol):
        # An MO column's sign is arbitrary, and another LAPACK build may return
        # the opposite one. Energies and densities are unchanged.
        mean_field = original(mol)
        kernel = mean_field.kernel

        def kernel_then_flip(*args, **kwargs):
            energy = kernel(*args, **kwargs)
            mean_field.mo_coeff = mean_field.mo_coeff * np.array([1.0, -1.0, 1.0, 1.0])
            return energy

        mean_field.kernel = kernel_then_flip
        return mean_field

    monkeypatch.setattr(pyscf.scf, "RHF", rhf_with_flipped_orbital)
    flipped = build_gcim_chemistry_problem(geometry, basis="sto-3g")

    assert flipped.rhf_energy == pytest.approx(reference.rhf_energy, rel=0.0, abs=1.0e-12)
    # The two builds differ only in floating-point summation order, far below
    # 1e-8 Hartree. An orbital-sign-dependent Hamiltonian changes coefficients
    # of this molecule by O(0.1) Hartree.
    left, right = (_sparse_pauli_dict(data.hamiltonian) for data in (reference, flipped))
    assert max(abs(left.get(label, 0.0) - right.get(label, 0.0)) for label in left | right) < 1.0e-8


def test_lih_cas22_active_space_matches_pyscf_casci() -> None:
    _require_chemistry_extras()

    data = build_gcim_chemistry_problem(
        "Li 0 0 0; H 0 0 1.6",
        basis="sto-3g",
        unit="Angstrom",
        name="LiH/STO-3G CAS(2,2) anchor",
        active_space=(2, 2),
        reference_methods=("casci",),
    )

    assert data.n_spatial_orbitals == 2
    assert data.num_qubits == 4
    assert data.num_electrons == 2
    assert data.reference_occupations == (1, 1, 0, 0)
    assert data.metadata["active_space"] == {
        "n_active_electrons": 2,
        "n_active_orbitals": 2,
        "system_spatial_orbitals": 6,
        "core_energy": pytest.approx(-6.804012298302049, rel=0.0, abs=1.0e-8),
    }
    panel = data.reference_panel
    assert panel["mp2"]["status"] == "not_requested"
    assert panel["ccsd"]["status"] == "not_requested"
    assert panel["casci"]["status"] == "computed"
    assert panel["e_casci"] == pytest.approx(-7.8621288334385895, rel=0.0, abs=1.0e-8)

    lowest = float(np.linalg.eigvalsh(data.hamiltonian.to_matrix())[0])
    assert lowest == pytest.approx(panel["e_casci"], rel=0.0, abs=1.0e-8)
    diagnostic = chemistry_reference_diagnostic(data.metadata, energy=lowest)
    assert diagnostic is not None
    assert diagnostic["active_space_casci_correlation_fraction"] == pytest.approx(
        1.0,
        rel=0.0,
        abs=1.0e-8,
    )
    no_reference = build_gcim_chemistry_problem(
        "Li 0 0 0; H 0 0 1.6",
        active_space=(2, 2),
    )
    assert no_reference.reference_panel["casci"]["status"] == "not_requested"
    # Same RHF frame, with the iterative chemistry tolerance for separate RHF runs.
    np.testing.assert_allclose(
        data.hamiltonian.to_matrix(),
        no_reference.hamiltonian.to_matrix(),
        rtol=0.0,
        atol=1.0e-8,
    )


def test_spin_nonzero_input_is_rejected() -> None:
    _require_chemistry_extras()

    with pytest.raises(ValueError, match="spin=0"):
        build_gcim_chemistry_problem(
            "H 0 0 0; H 0 0 0.7414",
            basis="sto-3g",
            unit="Angstrom",
            spin=2,
        )


def test_openfermion_jw_matches_hand_rolled_e4_e5_generators() -> None:
    _require_chemistry_extras()
    from openfermion.ops import FermionOperator
    from openfermion.transforms import jordan_wigner

    single_fermion = FermionOperator(((2, 1), (0, 0)), 1.0)
    single_fermion += FermionOperator(((0, 1), (2, 0)), -1.0)
    single_openfermion = qubit_operator_to_sparse_pauli(
        jordan_wigner(single_fermion),
        num_qubits=4,
    )
    single_native = jw_single_excitation_generator(2, 0, num_qubits=4)
    np.testing.assert_allclose(
        single_openfermion.to_matrix(),
        single_native.to_matrix(),
        rtol=0.0,
        atol=1.0e-12,
    )

    double_fermion = FermionOperator(((2, 1), (3, 1), (0, 0), (1, 0)), 1.0)
    double_fermion += FermionOperator(((1, 1), (0, 1), (3, 0), (2, 0)), -1.0)
    double_openfermion = qubit_operator_to_sparse_pauli(
        jordan_wigner(double_fermion),
        num_qubits=4,
    )
    double_native = jw_double_excitation_generator(2, 3, 0, 1, num_qubits=4)
    np.testing.assert_allclose(
        double_openfermion.to_matrix(),
        double_native.to_matrix(),
        rtol=0.0,
        atol=1.0e-12,
    )


def _ladder_action(table, x):
    """Return ``{y: <y|H|x>}`` of a fermionic table on the occupation integer x, as exact rationals.

    Each string is applied from its rightmost operator. Operator j on the
    current occupation y gives zero when a creation meets an occupied mode
    or an annihilation an empty one, and otherwise the sign
    ``(-1)**popcount(y & (2**j - 1))`` before flipping bit j. This is the
    Jordan-Wigner action with mode j on qubit j, evaluated without a Pauli
    mapping.
    """
    from fractions import Fraction

    out = {}
    for k in range(len(table.coefficients)):
        y, sign = x, 1
        for position in reversed(range(int(table.offsets[k]), int(table.offsets[k + 1]))):
            j, create = int(table.modes[position]), int(table.actions[position])
            if (y >> j) & 1 == create:
                sign = 0
                break
            sign *= (-1) ** bin(y & ((1 << j) - 1)).count("1")
            y ^= 1 << j
        if sign:
            coefficient = complex(table.coefficients[k])
            assert coefficient.imag == 0
            out[y] = out.get(y, 0) + sign * Fraction(coefficient.real)
    return {y: value for y, value in out.items() if value != 0}


def _hand_data(one_body, two_body, constant=.5):
    """Two spatial orbitals, two electrons in the lowest one, built without an SCF calculation."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import SparsePauliOp
    from nwqlib.algorithms.gcim.chemistry import GCIMChemistryProblemData

    return GCIMChemistryProblemData(
        hamiltonian=SparsePauliOp.from_list([("IIII", constant)]), reference_preparation=QuantumCircuit(4),
        reference_occupations=(1, 1, 0, 0), n_spatial_orbitals=2, num_qubits=4, num_electrons=2,
        nuclear_repulsion_energy=constant, constant_energy=constant, rhf_energy=0.0,
        one_body_integrals=np.asarray(one_body, float), two_body_integrals=np.asarray(two_body, float),
        metadata={"name": "two-orbital model", "orbital_basis": "two-orbital model orbitals"})


def test_the_active_space_target_of_hand_integrals_has_the_hand_computed_matrix_elements():
    """n = 2, E_c = 1/2, h00 = -1, h11 = 1/2, h01 = h10 = 1/4, v0000 = 3/4, v1100 = v0011 = 1/8.

    Modes are interleaved, alpha 2p and beta 2p + 1, and the reference
    occupies modes 0 and 1, the integer 3. The two spin orders of v0000/2
    give 3 n0 n1/4. a_2^dagger a_0 removes mode 0 and then passes the
    occupied mode 1 (sign -1), a_3^dagger a_1 passes mode 0 twice (+1), and
    v1100 gives half of the double excitation from each spin order, so

        H|3> = -3/4 |3> - 1/4 |6> + 1/4 |9> + 1/8 |12>,

    with <3|H|3> = E_c + 2 h00 + v0000, and the normalized trace 2**-4 tr H
    is 1/2 - 1 + 1/2 + 3/16 = 3/16. All values are dyadic, so the
    comparisons are exact. A second table with v0110 = 1/8 but v1001 = 3/16,
    which breaks the exchange of the two spatial indices, is made Hermitian
    by the exact midpoint and keeps the alpha-beta exchange symmetry of the
    RHF spin copy, so QSCI accepts spin_partners="on" for it.
    """
    from fractions import Fraction

    import nwqlib

    h = [[-1.0, .25], [.25, .5]]
    v = np.zeros((2, 2, 2, 2))
    v[0, 0, 0, 0], v[1, 1, 0, 0], v[0, 0, 1, 1] = .75, .125, .125
    data = _hand_data(h, v)
    problem = data.active_space_problem()
    assert (problem.alpha_modes, problem.beta_modes, problem.n_alpha, problem.n_beta) == ((0, 2), (1, 3), 1, 1)
    assert problem.orbital_basis == "two-orbital model orbitals" and problem.unit.symbol == "Hartree"
    assert data.qsci_method().reference == (0, 1)
    np.testing.assert_array_equal(data.reference_state()._physical, (1, 1, 0, 0))
    table = problem.H.fermion_terms()
    column = _ladder_action(table, 3)
    assert column == {3: Fraction(-3, 4), 6: Fraction(-1, 4), 9: Fraction(1, 4), 12: Fraction(1, 8)}
    assert column[3] == Fraction(.5) + 2 * Fraction(-1) + Fraction(3, 4)
    trace = sum(_ladder_action(table, x).get(x, 0) for x in range(16))
    assert trace / 16 == Fraction(3, 16)

    v[0, 1, 1, 0], v[1, 0, 0, 1] = .125, .1875
    asymmetric = _hand_data(h, v).active_space_problem()
    nwqlib.plan(asymmetric, method=data.qsci_method(spin_partners="on", optimize_orbitals=False), shots=8, seed=7)


def test_a_5e_9_hartree_hopping_stays_in_the_active_target_and_leaves_the_pauli_hamiltonian() -> None:
    """OpenFermion's addition drops a running coefficient below 1e-8, so a 5e-9 Hartree h01 never reaches the Pauli route.

    The Pauli route assembles the same integrals with cutoff 0, maps them by
    Jordan-Wigner and keeps no X or Y word, while the active target keeps
    5e-9 on both hopping pairs of each spin, the exact stored value, since
    h01 = h10 makes every midpoint exact.
    """
    _require_chemistry_extras()
    from openfermion import FermionOperator, jordan_wigner
    from nwqlib.algorithms.gcim.chemistry import _assemble_spin_orbital_fermion_operator, _spin_orbital_integrals

    h = [[-1.0, 5e-9], [5e-9, .5]]
    v = np.zeros((2, 2, 2, 2))
    v[0, 0, 0, 0] = .75
    one_spin, two_spin = _spin_orbital_integrals(np.asarray(h), v)
    pauli = qubit_operator_to_sparse_pauli(jordan_wigner(_assemble_spin_orbital_fermion_operator(
        FermionOperator, one_spin, two_spin, constant_energy=.5, coefficient_cutoff=0.0)), num_qubits=4,
        coefficient_cutoff=0.0)
    assert not any(set(str(label)) & {"X", "Y"} for label in pauli.paulis)
    table = _hand_data(h, v).active_space_problem().H.fermion_terms()
    hops = {tuple(zip(table.modes[table.offsets[k]:table.offsets[k + 1]].tolist(),
                      table.actions[table.offsets[k]:table.offsets[k + 1]].tolist())): complex(table.coefficients[k])
            for k in range(len(table.coefficients)) if table.offsets[k + 1] - table.offsets[k] == 2}
    assert {key: value for key, value in hops.items() if key[0][0] != key[1][0]} == {
        ((2, 1), (0, 0)): 5e-9, ((0, 1), (2, 0)): 5e-9, ((3, 1), (1, 0)): 5e-9, ((1, 1), (3, 0)): 5e-9}


@pytest.mark.parametrize("molecule", ["H2", "LiH"])
def test_one_rhf_calculation_gives_the_reference_and_targets_of_four_methods(molecule, monkeypatch) -> None:
    """H2/STO-3G at 0.74 A and LiH/STO-3G at 1.6 A with the active space (2, 3), one RHF calculation each.

    The active space of LiH freezes one doubly occupied orbital and keeps
    six modes. In both, the reference occupies spatial orbital 0, so
    <3|H|3> = E_c + 2 h00 + v0000 exactly: the constant enters once, h00
    twice and the two spin orders of v0000/2 sum to v0000 without rounding.
    The double excitation <12|H|3> is the stored midpoint of v1100 and
    v0011, the only rounding being that midpoint. ADAPT, Lanczos and QFD plan
    on `eigenproblem()` from `reference_state()`, and QSCI plans on
    `active_space_problem()` with its reference modes (0, 1) and with
    `spin_partners="on"`, which the exact alpha-beta copy of the RHF integrals
    admits. Planning all four runs no further RHF calculation.
    """
    _require_chemistry_extras()
    from fractions import Fraction

    from pyscf.scf import hf

    import nwqlib
    from nwqlib.algorithms import QFD, Lanczos
    from nwqlib.algorithms.qfd import chemistry_evolution_terms

    calls, kernel = [], hf.RHF.kernel

    def counted(self, *args, **kwargs):
        calls.append(self)
        return kernel(self, *args, **kwargs)

    monkeypatch.setattr(hf.RHF, "kernel", counted)
    geometry, active = (("H 0 0 0; H 0 0 0.74", None) if molecule == "H2" else ("Li 0 0 0; H 0 0 1.6", (2, 3)))
    data = build_gcim_chemistry_problem(geometry, basis="sto-3g", active_space=active)
    problem = data.active_space_problem()
    assert problem.H.fermion_terms().num_modes == data.num_qubits == (4 if molecule == "H2" else 6)
    assert (problem.n_alpha, problem.n_beta) == (1, 1) and data.metadata["orbital_frame_id"] in problem.orbital_basis
    table = problem.H.fermion_terms()
    column = _ladder_action(table, 3)
    h, v = data.one_body_integrals, data.two_body_integrals
    assert column[3] == Fraction(data.constant_energy) + 2 * Fraction(h[0, 0]) + Fraction(v[0, 0, 0, 0])
    assert column[12] == Fraction(float((Fraction(v[1, 1, 0, 0]) + Fraction(v[0, 0, 1, 1])) / 2))
    target, state = data.eigenproblem(), data.reference_state()
    terms, diagnostics = chemistry_evolution_terms(data)
    for method in (data.adapt_method(), Lanczos(initial_state=state, krylov_dimension=2),
                   QFD(initial_state=state, time_step=.1, powers=(0, 1), evolution="fermionic_blocks",
                       evolution_terms=terms, evolution_diagnostics=diagnostics)):
        nwqlib.plan(target, method=method, seed=7)
    for method in (data.qsci_method(), data.qsci_method(spin_partners="on", optimize_orbitals=False)):
        assert method.reference == (0, 1)
        nwqlib.plan(problem, method=method, shots=400, seed=7)
    assert len(calls) == 1


def test_qsci_counts_belong_to_the_orbitals_of_their_own_geometry(tmp_path) -> None:
    """H2 at 0.74 and 1.0 A: each build names its orbitals by their coordinates, so counts stay with their own Problem.

    QSCI with optimize_orbitals=False measures in the RHF orbitals of the
    Problem, and its default measures in orbitals it optimizes, named apart.
    The saved and reloaded Result analyzes its counts again with the
    measurement Problem saved with them, and the Problem of the other bond
    length refuses them.
    """
    _require_chemistry_extras()
    import nwqlib

    near = build_gcim_chemistry_problem("H 0 0 0; H 0 0 0.74", basis="sto-3g")
    far = build_gcim_chemistry_problem("H 0 0 0; H 0 0 1.0", basis="sto-3g")
    assert near.metadata["orbital_basis"] != far.metadata["orbital_basis"]
    problem = near.active_space_problem()
    fixed = nwqlib.plan(problem, method=near.qsci_method(optimize_orbitals=False), shots=400, seed=7)
    assert fixed.reconstruction.measurement_problem.orbital_basis == problem.orbital_basis
    optimized = nwqlib.plan(problem, method=near.qsci_method(), shots=400, seed=7)
    assert optimized.reconstruction.measurement_problem.orbital_basis != problem.orbital_basis
    result = nwqlib.load_result(nwqlib.solve(fixed).save(tmp_path / "h2"))
    method = near.qsci_method(optimize_orbitals=False)
    reanalyzed = method.analyze_counts(result.plan.reconstruction.measurement_problem,
                                       acquisition=result.acquisition)
    assert reanalyzed.eigenvalue == result.eigenvalue
    with pytest.raises(ValueError, match="measured in orbital basis"):
        far.qsci_method(optimize_orbitals=False).analyze_counts(far.active_space_problem(),
                                                                acquisition=result.acquisition)


def test_a_bond_scan_that_edits_one_coordinate_list_keeps_each_geometry_with_its_own_result() -> None:
    """H2 built from a nested coordinate list keeps 0.74 Angstrom after the list moves the atom to 1.0 Angstrom.

    The computed nuclear repulsion of the two protons, 1/R with R in bohr, is BOHR/0.74 Hartree for BOHR in
    Angstrom, which ties the calculation to 0.74. The metadata and the summary exported before the edit keep that
    distance, and editing the exported summary changes neither the record nor the caller's list.
    """
    _require_chemistry_extras()
    from pyscf.lib.parameters import BOHR

    geometry = [["H", [0.0, 0.0, 0.0]], ["H", [0.0, 0.0, 0.74]]]
    near = build_gcim_chemistry_problem(geometry, basis="sto-3g")
    summary = near.to_dict()
    geometry[1][1][2] = 1.0
    # PySCF's distance in bohr and its reciprocal take a few binary64 roundings, each below 1.2e-16 relative.
    # The distance 1.0 would give 0.74 times this value.
    assert near.nuclear_repulsion_energy == pytest.approx(BOHR / 0.74, rel=1e-14, abs=0)
    assert near.metadata["geometry"][1][1][2] == summary["metadata"]["geometry"][1][1][2] == 0.74
    summary["metadata"]["geometry"][1][1][2] = 2.0
    summary["reference_panel"]["hf"]["energy"] = 0.0
    summary["metadata"]["chemistry_reference_panel"]["mp2"]["status"] = "edited"
    assert near.metadata["geometry"][1][1][2] == 0.74 and geometry[1][1][2] == 1.0
    assert near.reference_panel["hf"]["energy"] == near.rhf_energy
    assert near.metadata["chemistry_reference_panel"]["mp2"]["status"] != "edited"


def test_the_active_space_answer_is_the_minimum_of_its_electron_sector_not_of_all_occupations():
    """One spatial orbital with h00 = 1 and no interaction: H = n0 + n1, with two electrons in the Problem.

    The vacuum has energy 0, the lowest of the Pauli Hamiltonian
    I - Z0/2 - Z1/2 over all occupations, while the only determinant with
    one alpha and one beta electron, |11>, has energy 2. QSCI on
    `active_space_problem()` answers 2.
    """
    import nwqlib
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import SparsePauliOp
    from nwqlib.algorithms.gcim.chemistry import GCIMChemistryProblemData

    data = GCIMChemistryProblemData(
        hamiltonian=SparsePauliOp.from_list([("II", 1.0), ("IZ", -.5), ("ZI", -.5)]),
        reference_preparation=QuantumCircuit(2), reference_occupations=(1, 1), n_spatial_orbitals=1, num_qubits=2,
        num_electrons=2, nuclear_repulsion_energy=0.0, constant_energy=0.0, rhf_energy=0.0,
        one_body_integrals=np.array([[1.0]]), two_body_integrals=np.zeros((1, 1, 1, 1)),
        metadata={"name": "one orbital", "orbital_basis": "one orbital"})
    assert np.linalg.eigvalsh(data.hamiltonian.to_matrix()).min() == 0.0
    result = nwqlib.solve(data.active_space_problem(), method=data.qsci_method(optimize_orbitals=False), shots=8,
                          seed=7)
    assert result.eigenvalue == 2.0


@pytest.mark.parametrize("cutoff", [np.nan, np.inf])
def test_nonfinite_cutoff_cannot_discard_hamiltonian_terms(cutoff):
    _require_chemistry_extras()
    from openfermion import QubitOperator

    with pytest.raises(ValueError, match="coefficient_cutoff"):
        build_gcim_chemistry_problem("H 0 0 0; H 0 0 0.74", coefficient_cutoff=cutoff)
    with pytest.raises(ValueError, match="coefficient_cutoff"):
        qubit_operator_to_sparse_pauli(QubitOperator("Z0"), num_qubits=1, coefficient_cutoff=cutoff)


def test_core_and_active_orbitals_must_fit_the_ao_space_before_rhf(monkeypatch):
    _require_chemistry_extras()
    from pyscf import scf

    attempts, rhf = [], scf.RHF

    def counted(mol):
        attempts.append(mol.nao_nr())
        return rhf(mol)

    monkeypatch.setattr(scf, "RHF", counted)
    # LiH has six spatial AOs in STO-3G. Two of the four electrons
    # occupy one frozen core orbital, leaving five for the active space.
    geometry = "Li 0 0 0; H 0 0 1.6"
    with pytest.raises(ValueError, match="core and active orbitals"):
        build_gcim_chemistry_problem(geometry, active_space=(2, 6))
    assert not attempts
    data = build_gcim_chemistry_problem(geometry, active_space=(2, 5))
    assert attempts == [6] and data.n_spatial_orbitals == 5


def test_h2_in_angstrom_or_bohr_gives_one_hamiltonian_and_other_units_are_refused(monkeypatch):
    """The H2 nuclear repulsion is 1/R for the bond length R in Bohr.

    0.74 Angstrom is R = 0.74/a0 Bohr, with a0 the Bohr radius in Angstrom
    that PySCF converts with. Read as Angstrom, a length in nm would give ten
    times that repulsion.
    """
    _require_chemistry_extras()
    from pyscf import scf
    from pyscf.lib import param

    bond = 0.74 / param.BOHR
    in_angstrom = build_gcim_chemistry_problem("H 0 0 0; H 0 0 0.74", unit="angstrom")
    in_bohr = build_gcim_chemistry_problem(f"H 0 0 0; H 0 0 {bond!r}", unit="BOHR")
    for data, unit in ((in_angstrom, "Angstrom"), (in_bohr, "Bohr")):
        assert data.metadata["unit"] == unit
        # Two roundings of R and one division separate the values.
        assert data.nuclear_repulsion_energy == pytest.approx(1 / bond, rel=1.0e-14, abs=0.0)
    # Same RHF frame, with the iterative chemistry tolerance for separate RHF runs.
    np.testing.assert_allclose(in_bohr.hamiltonian.to_matrix(), in_angstrom.hamiltonian.to_matrix(),
                               rtol=0.0, atol=1.0e-8)
    attempts, rhf = [], scf.RHF
    monkeypatch.setattr(scf, "RHF", lambda mol: attempts.append(mol) or rhf(mol))
    for unit in ("nm", "pm", "Bohrium"):
        with pytest.raises(ValueError, match="unit"):
            build_gcim_chemistry_problem("H 0 0 0; H 0 0 0.074", unit=unit)
    assert not attempts


def test_one_reference_method_name_requests_that_method_and_unknown_names_are_refused(monkeypatch):
    """A bare name requests one reference, and a request with an unknown name runs none."""
    _require_chemistry_extras()
    from pyscf import scf

    panel = build_gcim_chemistry_problem("H 0 0 0; H 0 0 0.74", reference_methods="MP2").reference_panel
    assert panel["mp2"]["status"] == "computed" and panel["ccsd"]["status"] == "not_requested"
    # The value PySCF 2.14 gave in the chemistry example of docs/algorithms/gcim_guide.md,
    # within the iterative-solver tolerance class used above.
    assert panel["e_mp2"] == pytest.approx(-1.12989738099, rel=0.0, abs=1.0e-8)
    attempts, rhf = [], scf.RHF
    monkeypatch.setattr(scf, "RHF", lambda mol: attempts.append(mol) or rhf(mol))
    for methods in (("mp2", "ccsd(t)"), "fci"):
        with pytest.raises(ValueError, match="reference_methods"):
            build_gcim_chemistry_problem("H 0 0 0; H 0 0 0.74", reference_methods=methods)
    assert not attempts
