"""Actual ADAPT input and point-domain admission, without compatibility records."""

import pytest
from test_adapt_primary import commutator_rows, plan_for
from nwqlib.algorithms.gcim import ADAPT
from nwqlib.operators import ingest_pauli


def test_original_hermiticity_and_explicit_pool_correction_have_distinct_owners():
    from nwqlib.problems.records import Eigenproblem

    with pytest.raises(ValueError, match="exactly Hermitian"):
        Eigenproblem(A=[[1, 1e-15], [0, -1]])
    near = ingest_pauli((("Y", 1j + 1e-14),), num_qubits=1)
    plan = plan_for(pool=(near,), symmetry_tol=1e-12)
    assert plan.reconstruction.pool[0].symmetry.correction_applied
    with pytest.raises(ValueError, match="anti-Hermitian"):
        plan_for(pool=(near,), symmetry_tol=0)


def test_spin_adapted_pool_counts_only_the_ladder_strings_it_maps():
    """Two spatial orbitals give one single and three doubles.

    The single has four length-2 strings, the doubles ten length-4
    strings. At width four, mapping_requirements counts 3+16+4*17=87
    units per length-2 string and 5+72+16*17=349 per length-4 string.
    """
    from nwqlib import Eigenproblem, plan
    from nwqlib.problems import ingest_occupation

    problem = Eigenproblem(A=ingest_pauli((("ZIII", 1.), ("XIIX", .25)), num_qubits=4))
    method = ADAPT(initial_state=ingest_occupation((1, 1, 0, 0), num_qubits=4),
                   pool="spin_adapted_sd", n_spatial_orbitals=2)
    work = 4*87 + 10*349
    with pytest.raises(ValueError, match=f"{work} scalar products"):
        plan(problem, method=method.revise(max_products=work - 1), shots=128, seed=7)
    plan(problem, method=method.revise(max_products=work), shots=128, seed=7)


def test_commutator_table_holds_the_exact_rows_and_its_construction_is_checked_where_it_is_built(monkeypatch):
    """The [H, A] table holds the exact commutator rows, and building it is the byte check that binds.

    The commutator construction counts its pair tiles, surviving products,
    sort, label keys and final table against ``max_bytes`` before each
    allocation. Half its largest count refuses planning at that check, and
    the largest count passes it. The four kept rows on four qubits share no
    label, so the table holds one key word per label, two member offsets and
    an int64 position and float64 coefficient per row, 4*8 + 2*8 + 4*16 bytes.
    """
    import nwqlib.algorithms.gcim.adapt_inputs as owner
    from qiskit.quantum_info import SparsePauliOp

    rows = (("IIIZ", 0.5), ("IIZZ", 0.25), ("IZIZ", 0.125),
            ("ZIIZ", 0.75), ("IIZI", 0.375))
    settings = dict(
        A=ingest_pauli(rows, num_qubits=4),
        pool=(ingest_pauli((("IIIY", 1j),), num_qubits=4),),
        initial_state=(1,) + (0,) * 15,
    )
    checked = []
    original = owner._check_bytes

    def observe(size, limit, what, *args, **kwargs):
        if what == "ADAPT commutators":
            checked.append(size)
        return original(size, limit, what, *args, **kwargs)

    monkeypatch.setattr(owner, "_check_bytes", observe)
    planned = plan_for(**settings)
    h = SparsePauliOp.from_list(rows)
    a = SparsePauliOp.from_list((("IIIY", 1j),))
    expected = tuple(sorted((label, c.real) for label, c in (h @ a - a @ h).simplify().to_list()))
    assert commutator_rows(planned, 0) == expected
    assert planned._native["inputs"].commutators.nbytes == 4 * 8 + 2 * 8 + 4 * 16
    needed = max(checked)
    with pytest.raises(ValueError, match="ADAPT commutators needs about"):
        plan_for(max_bytes=needed // 2, **settings)
    try:
        plan_for(max_bytes=needed, **settings)
    except ValueError as error:
        assert "ADAPT commutators" not in str(error)


def test_classical_hydrogen_checks_only_the_query_being_executed():
    """The same H2 reference fits independent of the permitted number of later rounds."""
    from nwqlib import plan, solve
    from nwqlib.algorithms.gcim import build_gcim_chemistry_problem

    pytest.importorskip("pyscf")
    pytest.importorskip("openfermion")
    data = build_gcim_chemistry_problem("H 0 0 0; H 0 0 .74", basis="sto-3g")
    p = data.eigenproblem()
    # Each Pauli word flips both occupied and both empty modes of the H2 determinant.
    pool = tuple(ingest_pauli(((label, 1j),), num_qubits=4) for label in ("XXXY", "XXYX", "XYXX", "YXXX"))
    short = data.adapt_method(pool=pool, max_iterations=1, gradient_norm_floor=100.)
    limited = plan(p, method=short, execution="classical", seed=7)
    cap = limited.construction.kernels[0].workspace[0].bytes + limited.reconstruction.reference_action_bytes
    for steps in (1, 4):
        result = solve(p, method=short.revise(max_iterations=steps, max_bytes=cap), execution="classical",
                       seed=7, progress=False)
        # The reference is the RHF determinant in these orbitals.
        assert result.eigenvalue == pytest.approx(data.rhf_energy, rel=0, abs=1e-10)
        assert not result.selected
