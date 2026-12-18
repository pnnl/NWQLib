import numpy as np
import pytest

from nwqlib import Eigenproblem
from nwqlib.algorithms import ApplicabilityError, QSCI, ResourceLimitError
from nwqlib.algorithms.qsci import CountStratum, occupation_counts, pauli_qsci
from nwqlib.operators import ingest_pauli


def test_pauli_qsci_mixes_weights_and_keeps_phases():
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1, -1])
    ident = np.eye(2)
    matrix = (0.3*np.kron(z, ident) + 0.5*np.kron(x, x)
              + 0.8*np.kron(ident, y) + 0.2*np.eye(4))
    problem = Eigenproblem(A=ingest_pauli(
        [('ZI', 0.3), ('XX', 0.5), ('IY', 0.8), ('II', 0.2)], num_qubits=2))
    result = pauli_qsci(problem, reference=0, caps=(2, 3, 4))
    assert list(result.states) == [0, 1, 2, 3]
    assert result.energy == pytest.approx(np.linalg.eigvalsh(matrix)[0])
    assert np.linalg.norm(matrix @ result.vector - result.energy * result.vector) < 1e-12
    counts = occupation_counts([CountStratum(setting='s', modes=(1, 0))],
                               [{2: 3}], orbital_basis='computational')
    restricted = pauli_qsci(problem, reference=0, counts=counts, caps=(2,))
    assert list(restricted.states) == [0, 1]
    assert restricted.energy == pytest.approx(np.linalg.eigvalsh(matrix[:2, :2])[0])
    direct = pauli_qsci(problem, reference=0, counts={"01": 7, "10": 2, "11": 1}, caps=None)
    assert direct.energy == pytest.approx(np.linalg.eigvalsh(matrix)[0])
    assert np.linalg.norm(matrix @ direct.vector - direct.energy * direct.vector) < 1e-12


def test_pauli_qsci_includes_disconnected_samples_within_the_cap():
    problem = Eigenproblem(A=ingest_pauli([("ZZ", 1)], num_qubits=2))
    result = pauli_qsci(problem, reference="00", counts={"00": 1, "01": 99, "10": 0})
    assert result.energy == -1
    assert result.states.tolist() == [0, 1]
    assert result.stop_reason == "sampled_subspace"
    assert len(result.curve) == 1 and result.curve[0]["R"] == 2


def test_pauli_qsci_default_cap_includes_the_reference():
    problem = Eigenproblem(A=ingest_pauli([("I" * 9 + "X", 1)], num_qubits=10))
    counts = dict.fromkeys(range(1, 512), 1)
    full = pauli_qsci(problem, reference=0, counts=counts)
    assert full.states.tolist() == list(range(512))
    counts[512] = 1
    selected = pauli_qsci(problem, reference=0, counts=counts)
    assert selected.states.tolist() == [0, 1]
    assert selected.stop_reason == "frontier_exhausted"
    # The unobserved reference contributes to dimension only.
    assert "observed_used=511/511" in repr(full) and "array(" not in repr(full)
    assert "observed_used=1/512" in repr(selected) and "caps=None" in repr(selected)


def test_pauli_counts_can_follow_the_molecular_method_hint():
    problem = Eigenproblem(A=ingest_pauli([("Z", 1)], num_qubits=1))
    counts = occupation_counts([CountStratum(setting="s", modes=(0,))], [{1: 2}], orbital_basis="Z")
    with pytest.raises(ApplicabilityError, match="pauli_qsci"):
        QSCI(reference=(0,)).analyze_counts(problem, acquisition=counts)
    assert pauli_qsci(problem, reference=0, counts=counts).energy == -1


@pytest.mark.parametrize("axis", ["X", "Y"])
def test_sampled_ritz_in_joules(axis):
    # Each independent spin can minimize its own term. Compare in GHz so
    # the solver's relative tolerance is tested at the energy scale of the sum.
    scale = 6.62607015e-25
    weights = np.linspace(0.05, 1, 8)
    terms = [("I"*j + axis + "I"*(7-j), -w*scale) for j, w in enumerate(weights)]
    problem = Eigenproblem(A=ingest_pauli(terms, num_qubits=8), unit="J")
    result = pauli_qsci(problem, reference=0, counts=dict.fromkeys(range(256), 1))
    assert result.energy / scale == pytest.approx(-4.2, rel=1e-12, abs=0)
    assert result.diagnostics["residual_norm"] / scale < 4.2e-12


def test_pauli_transition_distinguishes_cancellation_from_a_one_ulp_change():
    # On |000>, XX and YY have opposite signs. Only the change in ZXX
    # connects |011>, whose IIZ energy is lower by two.
    for weight, expected in [(0.1, [0]), (np.nextafter(0.1, 1.), [0, 3])]:
        z = [("ZXX", weight), ("ZYY", 0.1)]
        identity = [("IXX", 0.5), ("IYY", 0.5)]
        for terms in (z + identity, identity + z):
            problem = Eigenproblem(A=ingest_pauli(terms + [("IIZ", 1)], num_qubits=3))
            result = pauli_qsci(problem, reference=0, counts={0: 50, 3: 40, 4: 10}, caps=(2,))
            assert result.states.tolist() == expected


def test_degenerate_initial_configurations_under_qubit_exchange():
    # Each conditional X couples only the reference to |00> with amplitude one.
    for words, reference, seed in [(("XI", "XZ"), 2, 1), (("IX", "ZX"), 1, 2)]:
        problem = Eigenproblem(A=ingest_pauli([(p, .5) for p in words], num_qubits=2))
        result = pauli_qsci(problem, reference=reference, initial=[seed],
                            counts=dict.fromkeys(range(4), 1), caps=(3,))
        assert result.states.tolist() == [0, 1, 2]
        assert result.energy == pytest.approx(-1, rel=1e-14, abs=0)


def test_tied_seeds_with_opposite_couplings_can_lower_the_energy():
    # |01> and |10> each couple to |00> with magnitude one. In the
    # three-state projection one combination couples by sqrt(2), the other by zero.
    for sign in (-1, 1):
        problem = Eigenproblem(A=ingest_pauli([("YI", 1), ("IY", sign)], num_qubits=2))
        start = pauli_qsci(problem, reference=1, initial=[2], caps=(2,))
        np.testing.assert_allclose(start.vector, np.full(2, 1 / np.sqrt(2)), rtol=1e-15, atol=0)
        result = pauli_qsci(problem, reference=1, initial=[2], caps=(2, 3))
        assert result.states.tolist() == [0, 1, 2]
        assert result.energy == pytest.approx(-np.sqrt(2), rel=1e-14, abs=0)


def test_diagonal_sample_needs_only_labels_diagonal_and_vector():
    problem = Eigenproblem(A=ingest_pauli([("I"*11 + "Z", 1)], num_qubits=12))
    counts = dict.fromkeys(range(4096), 1)
    # Three 4096-entry 64-bit arrays and a tile fit in 128 KiB.
    result = pauli_qsci(problem, reference=0, counts=counts, caps=None, max_bytes=128 * 1024)
    assert result.energy == -1 and np.all(result.vector[::2] == 0)
    with pytest.raises(ResourceLimitError, match="max_bytes"):
        pauli_qsci(problem, reference=0, counts=counts, caps=None, max_bytes=32 * 1024)


def test_pauli_qsci_distinct_pauli_words_can_cancel_a_transition():
    problem = Eigenproblem(A=ingest_pauli([('XX', 1), ('YY', 1)], num_qubits=2))
    result = pauli_qsci(problem, reference=0, counts={1: 1, 3: 4}, caps=(2,))
    assert list(result.states) == [0]
    assert result.energy == 0


def test_pauli_qsci_can_accept_a_group_across_a_zero_residual():
    problem = Eigenproblem(A=ingest_pauli([('XX', 1), ('YY', 1)], num_qubits=2))
    result = pauli_qsci(problem, reference=0, counts={3: 1}, initial=[1, 2], caps=(3,))
    assert result.energy == pytest.approx(-2)
    with pytest.raises(ValueError, match="exceed the first cap"):
        pauli_qsci(problem, reference=0, initial=[1, 2], caps=(2,))


def test_pauli_qsci_bit_order_above_one_word():
    problem = Eigenproblem(A=ingest_pauli([('X'+'I'*64, 1)], num_qubits=65))
    result = pauli_qsci(problem, reference=1, counts={(1 << 64) + 1: 1}, caps=(2,))
    assert list(result.states) == [1, (1 << 64) + 1]
    assert result.energy == pytest.approx(-1)


@pytest.mark.parametrize("word", ["IIIIIX", "IIIIIY"])
def test_sampled_zero_ground_energy_survives_an_identity_shift(word):
    # Each pair of basis states gives I - X or I - Y, with eigenvalues 0 and 2.
    counts = dict.fromkeys(range(64), 1)
    for shift in (0., 0.125):
        problem = Eigenproblem(A=ingest_pauli([("IIIIII", 1 + shift), (word, -1)], num_qubits=6))
        result = pauli_qsci(problem, reference=0, counts=counts, caps=None)
        assert result.energy == pytest.approx(shift, rel=0, abs=1e-12)
        assert result.diagnostics["residual_norm"] < 1e-12


def test_pauli_qsci_all_samples_include_an_isolated_lowest_diagonal():
    problem = Eigenproblem(A=ingest_pauli([('ZI', 1), ('XX', 1), ('YY', 1)], num_qubits=2))
    result = pauli_qsci(problem, reference=0, counts={2: 1, 3: 1}, caps=None)
    assert result.energy == pytest.approx(-1)
    assert result.diagnostics['residual_norm'] < 1e-12
