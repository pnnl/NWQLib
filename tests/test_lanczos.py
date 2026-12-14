"""Independent Chebyshev, sensitivity and physical-spectrum relations."""

from fractions import Fraction

import numpy as np
import pytest
from nwqlib.algorithms.lanczos import Lanczos, numerical
from nwqlib.algorithms.lanczos.records import MomentStatistics
from nwqlib.core.planning import RandomStreams
from nwqlib.problems.records import Eigenproblem
from nwqlib.operators import ingest_pauli


def selected(*, terms=(("I", 1.0), ("X", -1.0), ("Z", 0.5)), m=2):
    q = len(terms[0][0])
    problem = Eigenproblem(A=ingest_pauli(terms, num_qubits=q))
    method = Lanczos(initial_state=[1] + [0] * ((1 << q) - 1), krylov_dimension=m)
    return method.plan(
        problem,
        output=problem.default_output(),
        execution="quantum",
        shots=None,
        rng=RandomStreams(7),
    )


def kernel(plan, moments):
    statistics = {
        k: MomentStatistics(mean=v, second_moment=1.0, shots=None) for k, v in moments.items()
    }
    return numerical.reconstruct(plan.reconstruction, statistics, cutoff=None, sampled=False)


def test_signed_centered_pencil_from_independent_moments():
    result = kernel(selected(), {1: 1 / 3, 2: 1 / 9, 3: -7 / 27})
    np.testing.assert_allclose(result["overlap"], [[1, 1 / 3], [1 / 3, 5 / 9]], rtol=0, atol=2e-15)
    np.testing.assert_allclose(
        result["hamiltonian"], [[1.5, 7 / 6], [7 / 6, 5 / 6]], rtol=0, atol=2e-15
    )
    np.testing.assert_allclose(
        result["eigenvalues"], [1 - np.sqrt(5) / 2, 1 + np.sqrt(5) / 2], rtol=0, atol=2e-14
    )


def test_analytical_readout_moments_reconstruct_sector_pencil():
    from nwqlib.algorithms.lanczos.readout import decode_histogram
    from nwqlib.execution import Histogram
    from nwqlib.problems.inputs import ingest_occupation

    # H = X0 + Z0 + Z1 + Z2 + Z3 on |1110> stays in basis indices
    # (14, 15), where H = [[-2, 1], [1, -4]]. Direct pair recurrence
    # gives raw moments (1, -2, 5, -16), hence the Chebyshev moments
    # (1, -2/5, -3/5, 86/125) for H/5.
    labels = ("IIIX", "IIIZ", "IIZI", "IZII", "ZIII")
    problem = Eigenproblem(
        A=ingest_pauli(((label, 1) for label in labels), num_qubits=4)
    )
    state = ingest_occupation((0, 1, 1, 1), num_qubits=4)
    plan = Lanczos(initial_state=state, krylov_dimension=2).plan(
        problem,
        output=problem.default_output(),
        execution="quantum",
        shots=None,
        rng=RandomStreams(7),
    )
    rec = plan.reconstruction
    assert (rec.center, rec.alpha, rec.num_system_qubits, rec.num_index_qubits) == (0, 5, 4, 3)
    assert [s.histogram_width for s in rec.settings] == [7, 3, 7]
    # Integer ratios specify exact analytical readout marginals. The odd
    # settings use label-controlled Pauli parity, the even setting reflection.
    weights = (
        {112: 1, 120: 1, 113: 2, 114: 2, 115: 2, 116: 2},
        {0: 1, 1: 4},
        {112: 49, 120: 1, 113: 162, 121: 8, 114: 2, 122: 8, 115: 2, 123: 8, 116: 2, 124: 8},
    )
    statistics = {}
    expected_moments = (-2 / 5, -3 / 5, 86 / 125)
    for degree, (setting, histogram, expected) in enumerate(
        zip(rec.settings, weights, expected_moments, strict=True), start=1
    ):
        marginal = {bits: weight / sum(histogram.values()) for bits, weight in histogram.items()}
        marginal = Histogram(setting.histogram_width, list(marginal),
                             np.array(list(marginal.values()), dtype=np.float64))
        stats = decode_histogram(plan._native["readout"], setting, marginal, counts=False)
        assert setting.degree == degree
        assert stats.mean == pytest.approx(expected, rel=0, abs=2e-15)
        assert stats.shots is None
        statistics[setting.degree] = stats
    result = numerical.reconstruct(rec, statistics, cutoff=None, sampled=False)
    # Direct sector algebra gives det(Hp-E*S)=(E²+6E+7)/25.
    np.testing.assert_allclose(
        result["overlap"], [[1, -2 / 5], [-2 / 5, 1 / 5]], rtol=0, atol=2e-15
    )
    np.testing.assert_allclose(result["hamiltonian"], [[-2, 1], [1, -16 / 25]], rtol=0, atol=2e-15)
    assert result["eigenvalue"] == pytest.approx(-3 - np.sqrt(2), rel=0, abs=2e-13)


def test_missing_moment_is_partial_and_identity_needs_no_solve(monkeypatch):
    """A missing moment makes the result partial; analysis never acquires it again.

    The exact trajectory reads mu_1, mu_2 and mu_3 as three point chunks of
    one acquisition. Without the point chunk of mu_2, exactly degree 2 is
    unacquired, every other moment equals the full analysis bitwise, and no
    backend preparation or simulation runs. The chunks of mu_1 and mu_3 carry
    the same one-point readout. Swapping their point and chunk key alone
    keeps the probability arrays' old acquisition and is refused as a
    provenance mismatch. Swapping the point, the chunk key and the arrays'
    manifests while each chunk keeps its own boundary is refused by the
    receipt's point boundary. These checks establish that a chunk's labels
    agree with its receipt, not that its payload belongs to its point: no
    per-chunk payload digest is recorded, so a relabel that also moves the
    boundary is not among the refused cases.
    """
    import dataclasses
    import nwqlib.algorithms.lanczos.numerical as owner
    from nwqlib._prepared_execution import Run
    from nwqlib.backends import qiskit_aer as aer
    from nwqlib.execution import ObservationView, point_chunk_key

    plan = selected()
    run = Run(plan)
    full = run.wait(timeout=5, poll_interval=0)
    data = run.data
    for name in ("_prepare_aer_execution", "_submit_aer_execution"):
        monkeypatch.setattr(aer, name, lambda *a, _name=name, **k: pytest.fail(f"{_name} during analysis"))
    monkeypatch.setattr(
        owner, "_solve_projected_pencil", lambda *a, **k: pytest.fail("unexpected solve")
    )
    kept = tuple(chunk for chunk in data.observations.chunks if chunk.point != "moment_2")
    assert len(kept) == len(data.observations.chunks) - 1 == 2
    missing = plan.method.analyze(
        plan, dataclasses.replace(data, observations=ObservationView(chunks=kept)), settings={}
    )
    assert missing.eigenvalue is None and missing.missing == (2,) and missing.moments[2] is None
    assert [missing.moments[k] for k in (0, 1, 3)] == [full.moments[k] for k in (0, 1, 3)]
    swap = {"moment_1": "moment_3", "moment_3": "moment_1"}

    def relabelled(chunk):
        key = point_chunk_key(chunk.chunk.rsplit("/", 1)[0], swap[chunk.point])
        with pytest.raises(ValueError, match="provenance differs"):
            chunk.revise(point=swap[chunk.point], chunk=key)
        arrays, acquisition = chunk.values[0], (*chunk.acquisition_key[:-1], key)
        manifests = {name: getattr(arrays, name).revise(acquisition=acquisition)
                     for name in ("probabilities", "indices") if getattr(arrays, name) is not None}
        return chunk.revise(point=swap[chunk.point], chunk=key, values=(arrays.revise(**manifests),))

    swapped = tuple(relabelled(chunk) if chunk.point in swap else chunk for chunk in data.observations.chunks)
    with pytest.raises(ValueError, match="receipt's point boundary"):
        plan.method.analyze(
            plan, dataclasses.replace(data, observations=ObservationView(chunks=swapped)), settings={}
        )
    partial = kernel(selected(), {1: 1 / 3})
    assert partial["eigenvalue"] is None and partial["missing"] == (2, 3)
    scalar = kernel(selected(terms=(("I", 3.0),)), {})
    assert scalar["eigenvalue"] == 3 and not scalar["missing"]


def test_regularized_sensitivity_rotates_the_kept_projector():
    from nwqlib._projected_eigensolver import _solve_projected_pencil

    mu = np.array([1.0, 0.0, -0.5, 0.0])
    h, s = numerical._projected_matrices(mu, 2)
    result, _, failure, _ = _solve_projected_pencil(
        h, s, overlap_eigenvalue_cutoff=0.5, _sampled_overlap=True, _keep_overlap_eigenvectors=True
    )
    assert failure is None and result.kept_overlap_rank == 1
    derivative = numerical._moment_energy_derivatives(result, h, s, 0.5)
    # S=[[1,t],[t,1/4]] rotates the kept vector by (0,4/3).
    # K=[[t,1/4],[1/4,t/4]] gives 1 + 2*(1/4)*(4/3)=5/3.
    assert derivative @ [0.0, 1.0, 0.0, -2.0] == pytest.approx(5 / 3, rel=0, abs=2e-14)


def test_shared_moment_covariance_and_rank_policy():
    # S00=mu0; S01=S10=mu1; S11=(mu0+mu2)/2. Correlated
    # repeated entries give E||delta S||F^2=2*v1+v2/4, not v1+v2/4.
    cutoff, record = numerical._resolve_overlap_cutoff(
        None, 2, sampled=True, variances=np.array([0.0, 0.04, 0.16, 0.01]),
        moment_shots=[0, 100, 200, 1], policy="confidence"
    )
    assert record["empirical_gram_noise_frobenius_rms"] == pytest.approx(np.sqrt(0.12), rel=0, abs=2e-16)
    assert record["source"] == "hoeffding_gram_bound"
    # Two sampled moments enter S. With m=2 and n_min=100, the
    # two-sided union bound at cutoff/(2m) spends exactly delta=.05.
    assert 4*np.exp(-100*(cutoff/4)**2/2) == pytest.approx(.05, rel=2e-14, abs=0)
    assert numerical._allocate(101, np.array([1e308, 1e308])).sum() == 101
    # An overflowing product that the opposite-sign center cancels, and a
    # value whose exact restoration is outside binary64.
    values = numerical.restore_ritz_values(np.array([2.0, -2.0]), -1.7e308, 1e308)
    assert values[0] == pytest.approx(3e307, rel=2e-15, abs=0) and values[1] == -np.inf


def test_two_stage_allocation_spends_exactly_its_budget_beyond_binary64():
    from nwqlib.algorithms.lanczos.method import SensitivitySampling, sensitivity_split

    # Expected values are exact integer arithmetic: the minimum 2 per setting,
    # then divmod of the rest with the leftover to the largest remainders.
    assert numerical._allocate(280, np.ones(3)).tolist() == [94, 93, 93]
    quotient, leftover = divmod(2**56 - 6, 3)
    assert leftover == 1
    assert numerical._allocate(2**56, np.ones(3)).tolist() == [
        quotient + 3, quotient + 2, quotient + 2,
    ] == [24019198012642646, 24019198012642645, 24019198012642645]
    # Both stages of B = 2**57, f = 1/2 over three settings, with every pilot
    # shot returned: the stage totals add up to B.
    pilot, main = sensitivity_split(SensitivitySampling(total_shots=2**57, pilot_fraction=0.5), 3)
    assert (pilot, main) == (2**56, 2**56)
    pilot_shots = numerical._allocate(pilot, np.ones(3))
    allocation, _, binding = numerical._apply_pilot_floor(
        numerical._allocate(main, np.ones(3)), pilot_shots
    )
    assert sum(map(int, pilot_shots)) + sum(map(int, allocation)) == 2**57 and binding == 0
    # One setting: 2**54 + 9 shots split into a pilot 2**53 + 4 and a main 2**53 + 5.
    assert numerical._allocate(2**53 + 5, np.ones(1)).tolist() == [2**53 + 5]
    assert numerical._allocate(2**63, np.ones(2)).tolist() == [2**62, 2**62]
    # Integer weights 2**60 and 2**60 + 1 round to the same binary64 value, whose
    # equal shares would give the leftover shot to the first. Exactly, 3 shots
    # leave remainders 2**60 - 1 and 2**60 + 2 over 2**61 + 1, so it goes to the second.
    assert numerical._allocate(3, np.array([2**60, 2**60 + 1]), minimum=0).tolist() == [1, 2]

    # The pilot floor F = min(max(2, r), C) with C = 2 + (U - 2)//2 for the uniform main share U
    # (numerical._apply_pilot_floor). M = 15, proposal (2, 5, 8), 4 pilot shots each: U = 5 gives
    # C = F = 3, and the 6 left go by the surpluses (0, 2, 5): 12/7 and 30/7 floor to 1 and 4, and the
    # larger remainder 5/7 takes the last shot, giving (3, 5, 7).
    allocation, floor, binding = numerical._apply_pilot_floor(np.array([2, 5, 8]), np.full(3, 4))
    assert (allocation.tolist(), floor.tolist(), binding) == ([3, 5, 7], [3, 3, 3], 1)
    # Weights (1, 0, 0) propose (M - 4, 2, 2). M = 600 with 200 pilot shots each (B = 1200, f = .5)
    # has U = 200, C = 101, so 600 - 303 = 297 shots follow the weights: (398, 101, 101), where
    # F = min(r, U) left only the uniform split. Swapping the weights moves those shots to the second
    # setting. f = .2 (M = 960, r = 80 < C = 161) keeps the full pilot floor. A short pilot return of
    # 96 lowers its own floor, an odd M = 601 has U = (201, 200, 200), M = 120 with r = 360 has C = 21,
    # M = 2k = 6 is all floor, and a uniform fallback stays uniform.
    for main, pilot, weights, expected in (
            (600, (200, 200, 200), (1, 0, 0), [398, 101, 101]), (600, (200, 200, 200), (0, 1, 0), [101, 398, 101]),
            (960, (80, 80, 80), (1, 0, 0), [800, 80, 80]), (600, (200, 96, 200), (1, 0, 0), [403, 96, 101]),
            (601, (200, 200, 200), (1, 0, 0), [399, 101, 101]), (120, (360, 360, 360), (1, 0, 0), [78, 21, 21]),
            (6, (398, 398, 398), (1, 0, 0), [2, 2, 2]), (600, (200, 1, 200), (1, 1, 1), [200, 200, 200])):
        allocation, _, _ = numerical.main_allocation(main, np.array(weights, dtype=float), np.array(pilot))
        assert allocation.tolist() == expected
    # The same rule with D = 2**62 and M = 2D + 1, beyond int64: the floor 3 takes
    # 9, the remaining 2D - 8 is one less than the donors' surplus 2D - 7, and the
    # larger donor (fraction 1/2 - 1/(2(2D-7)) of a shot) gives up that one shot.
    big = 2**62
    allocation, floor, binding = numerical._apply_pilot_floor(
        np.array([2, big, big - 1]), np.full(3, 3)
    )
    assert (allocation.tolist(), floor.tolist(), binding) == ([3, big - 1, big - 1], [3, 3, 3], 1)
    # Three int64 counts that add up to 2**63 + 1 keep their nonbinding allocation.
    allocation, _, binding = numerical._apply_pilot_floor(
        np.full(3, 3074457345618258603), np.full(3, 3)
    )
    assert allocation.tolist() == [3074457345618258603] * 3 and binding == 0

    # One setting requests at most L = 2**63 - 1 shots, and only the final
    # main allocation must respect it. Weights (1, 0, 0) propose M - 4, 2, 2.
    # With 64 pilot shots each the floor is 64, the M - 192 left all go to the
    # first setting, and the result is (M - 128, 64, 64), so M = L + 5 is legal
    # although its proposal is L + 1. With 38 pilot shots the result is
    # (M - 76, 38, 38): L + 76 gives exactly L, and L + 77 is refused.
    limit = 2**63 - 1
    for main, pilot, first in ((limit + 5, 64, limit - 123), (limit + 76, 38, limit)):
        allocation, floor, binding = numerical.main_allocation(main, np.array([1., 0., 0.]), np.full(3, pilot))
        assert allocation.tolist() == [first, pilot, pilot] and binding == 2
    with pytest.raises(ValueError, match="gives one setting 9223372036854775808 shots"):
        numerical.main_allocation(limit + 77, np.array([1., 0., 0.]), np.full(3, 38))


def test_sampling_cutoff_does_not_treat_zero_sample_variance_as_certainty():
    kwargs = dict(sampled=True, variances=np.zeros(4), moment_shots=[0, 100, 400, 1],
                  policy="confidence")
    cutoff, _ = numerical._resolve_overlap_cutoff(None, 2, **kwargs)
    assert cutoff > .1
    refined, _ = numerical._resolve_overlap_cutoff(None, 2,
        **dict(kwargs, moment_shots=[0, 400, 1600, 1]))
    assert refined == pytest.approx(cutoff/2, rel=2e-15, abs=0)
    fixed, evidence = numerical._resolve_overlap_cutoff(1e-5, 2, **kwargs)
    assert fixed == 1e-5 and evidence["source"] == "user_fixed"
    # mu_1 affects H only for m=1. Its shot count must not regularize S00=1.
    single, _ = numerical._resolve_overlap_cutoff(None, 1, sampled=True, moment_shots=[0, 1],
                                                 policy="confidence")
    assert single == numerical.DEFAULT_OVERLAP_EIGENVALUE_CUTOFF


def test_large_identity_shift_keeps_the_normalized_pencil():
    terms = (("ZI", 0.4), ("IZ", 0.6), ("ZZ", 0.1))
    base = selected(terms=terms, m=4)
    shifted = selected(terms=(*terms, ("II", 1e8)), m=4)
    # These four values follow directly from Pauli diagonal signs.
    energies = np.array([1.1, -0.3, 0.1, -0.9])
    weights = np.array([1.0, 1.0, 1.0, 1.0]) / 4
    moments = {
        degree: float(weights @ np.cos(degree * np.arccos(energies / 1.1)))
        for degree in range(1, 8)
    }
    result = kernel(base, moments)
    translated = kernel(shifted, moments)
    assert result["coefficients"] == translated["coefficients"]
    assert result["kept_rank"] == translated["kept_rank"] == 4
    np.testing.assert_allclose(
        result["eigenvalues"], [-0.9, -0.3, 0.1, 1.1], rtol=0, atol=1e-12
    )
    assert translated["eigenvalue"] - 1e8 == pytest.approx(
        result["eigenvalue"], rel=0, abs=2 * np.spacing(1e8)
    )


def test_sensitivity_weights_match_independent_quadratic_root():
    selection = selected(terms=(("X", 1.0), ("Y", 1.0), ("Z", 1.0)), m=2)
    counts = ((45, 35, 20), (21, 39, 0), (32, 16, 32))
    statistics = tuple(
        MomentStatistics(
            mean=(p - n) / (p + n + z), second_moment=(p + n) / (p + n + z), shots=p + n + z
        )
        for p, n, z in counts
    )
    weights, evidence = numerical._sensitivity_weights(
        # This oracle differentiates the full-rank quadratic root. Select that
        # exploratory rank explicitly, independently of automatic sampling admission.
        selection.reconstruction, statistics, selection.method.revise(overlap_cutoff=1e-4)
    )
    assert evidence["fallback_reason"] is None
    # det(K-kappa*S)=a*kappa^2+b*kappa+c. Implicit differentiation
    # is independent of the production coefficient/projector derivative.
    u, v, w = 0.1, -0.3, 0.2
    a = (1 + v) / 2 - u * u
    b = u * (1 + v) / 2 - (3 * u + w) / 4
    c = u * (3 * u + w) / 4 - ((1 + v) / 2) ** 2
    kappa = (-b - np.sqrt(b * b - 4 * a * c)) / (2 * a)
    da = np.array([-2 * u, 0.5, 0.0])
    db = np.array([(1 + v) / 2 - 0.75, u / 2, -0.25])
    dc = np.array([(6 * u + w) / 4, -(1 + v) / 2, u / 4])
    derivatives = -selection.reconstruction.alpha * (
        kappa * kappa * da + kappa * db + dc
    ) / (2 * a * kappa + b)
    variances = np.array(
        [
            (p * (1 - mu) ** 2 + n * (-1 - mu) ** 2 + z * mu**2) / (p + n + z - 1)
            for (p, n, z), mu in zip(counts, (u, v, w), strict=True)
        ]
    )
    np.testing.assert_allclose(weights, abs(derivatives) * np.sqrt(variances), rtol=0, atol=1e-13)


@pytest.mark.parametrize("representation", ["dense", "csr"])
def test_classical_moments_do_not_depend_on_an_identity_offset(representation):
    from scipy import sparse
    from nwqlib.operators.inputs import ingest_dense, ingest_sparse

    # A0 has entries on the 2**-20 grid, so A0 + cI is exact for c on that
    # grid with |c| <= 2**30, and so are A0_ii + c - (center + c) =
    # A0_ii - center and the division by the power of two alpha. With the
    # offset removed from the stored diagonal before scaling,
    # K = (A - center*I)/alpha is then bitwise the same matrix for every c,
    # and so are the moments. Subtracting (center/alpha)*v after the product
    # would leave roundoff of size u*|c|/alpha in each action.
    rng = np.random.default_rng(11)
    d = 16
    a0 = rng.normal(size=(d, d))
    a0 = np.round((a0 + a0.T) / 2 / np.linalg.norm(a0, 2) * 2**20) / 2**20
    psi = rng.normal(size=d)
    psi /= np.linalg.norm(psi)
    center, alpha = .25, 4.

    def moments(c):
        a = a0 + c * np.eye(d)
        operator = (ingest_dense(a) if representation == "dense"
                    else ingest_sparse(getattr(sparse, f"{representation}_matrix")(a)))
        return numerical.chebyshev_moments(operator, psi, m=8, center=center + c, alpha=alpha)

    np.testing.assert_array_equal(moments(1e6), moments(0.))


def test_projected_backward_error_is_stated_on_the_normalized_pencil():
    """Lanczos reports the backward error of its normalized pencil (K, S), not of (H, S)."""
    from nwqlib import solve

    rng = np.random.default_rng(11)
    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = 3.0 * np.eye(4) + 0.25 * (M + M.conj().T)
    psi0 = tuple(rng.normal(size=4) + 1j * rng.normal(size=4))

    def backward(h, s, c, e):
        residual = np.linalg.norm(h @ c - e * s @ c)
        return residual / ((np.linalg.norm(h) + abs(e) * np.linalg.norm(s)) * np.linalg.norm(c))

    result = solve(Eigenproblem(A=H), method=Lanczos(initial_state=psi0, krylov_dimension=3), shots=400, seed=5)
    rec = result.plan.reconstruction
    S, physical = np.array(result.overlap), np.array(result.hamiltonian)
    c = np.array(result.coefficients)
    K = (physical - rec.center * S) / rec.alpha
    x = (result.eigenvalue - rec.center) / rec.alpha
    assert result.projected_backward_error == pytest.approx(backward(K, S, c, x), rel=1e-6)
    # The physical-pencil value differs, so the two frames are distinguishable here.
    assert abs(backward(physical, S, c, result.eigenvalue) - result.projected_backward_error) > 1e-3


@pytest.mark.parametrize("execution", ["quantum", "classical"])
def test_exhausted_krylov_space_above_the_ground_keeps_its_rank_and_ritz_values(execution):
    """A Krylov space that misses the ground state returns its own eigenvalues, whatever m is requested.

    span{|100>, |111>} is invariant under H = Z0 Z1 + X0 X1/2 + 0.3 Z2 + 0.25,
    where H acts as 0.25 + [[0.7, 0.5], [0.5, 0.7]] with eigenvalues 0.45 and
    1.45, while the ground energy is -1.55. Requesting m = 4 or 8 leaves
    numerically zero overlap eigenvalues, which the default 1e-12 cutoff must
    remove; keeping one would give a Ritz value outside this pair.
    """
    from qiskit.quantum_info import SparsePauliOp
    from nwqlib import solve

    terms = (("IZZ", 1.0), ("IXX", 0.5), ("ZII", 0.3), ("III", 0.25))
    state = np.zeros(8)
    state[0b100] = 1.0
    ground = np.linalg.eigvalsh(SparsePauliOp.from_list(list(terms)).to_matrix())[0]
    assert ground == pytest.approx(-1.55, rel=0, abs=1e-12)
    for m in (2, 4, 8):
        result = solve(Eigenproblem(A=ingest_pauli(terms, num_qubits=3)),
                       method=Lanczos(initial_state=state, krylov_dimension=m),
                       execution=execution, seed=7)
        assert result.kept_rank == 2
        # Machine precision. The kept overlap eigenvalues are at least 0.06, so
        # moment roundoff near 1e-15 moves the Ritz values by about 1e-14; 1e-12
        # is the regression threshold.
        np.testing.assert_allclose(result.eigenvalues, [0.45, 1.45], rtol=0, atol=1e-12)


def rational_sqrt_interval(x, precision=160):
    """Rational lower and upper bounds of sqrt(x) from an integer square root."""
    from math import isqrt

    x = Fraction(x)
    if x < 0:
        raise ValueError("negative square")
    if not x:
        return Fraction(0), Fraction(0)
    e = (x.numerator.bit_length()-x.denominator.bit_length())//2+1
    scale = Fraction(2)**(precision-e)
    y = x*scale*scale
    root = isqrt(y.numerator//y.denominator)
    exact = root*root*y.denominator == y.numerator
    return Fraction(root)/scale, Fraction(root+int(not exact))/scale


def check_gershgorin_union(A, stored_lo, stored_hi):
    """Compare stored endpoints with the exact Gershgorin union of the stored Hermitian matrix A.

    The target is l_* = min_i(a_ii - r_i), h_* = max_i(a_ii + r_i) with
    r_i = sum_(j != i) |a_ij|. Rational square-root intervals [l_-, l_+] and
    [h_-, h_+] enclose l_* and h_*, and E_ref, the largest distance from the
    floating reference endpoints to those intervals, bounds the reference
    rounding. With n = d-1, s the largest absolute real or imaginary input
    component and S >= max_i(|a_ii| + r_i), the small-fixture production
    widening is E_prod = gamma_(32n+128) S + 32 s tiny + 16 eta for
    (32n+128)u <= 1/4, under round-to-nearest, gradual underflow, finite
    values and a one-ulp hypot. The signed discrepancies then satisfy
    -E_ref <= l_hat - l_stored <= E_prod + E_ref and
    -E_ref <= h_stored - h_hat <= E_prod + E_ref, evaluated as rationals,
    and stored_lo <= l_- and stored_hi >= h_+ establish enclosure of the
    exact union on the fixture. The owner is _eigen_inputs.gershgorin_frame.
    """
    from math import fsum, hypot

    Q = Fraction
    d = len(A)
    diag = [Q(float(A[i,i].real)) for i in range(d)]
    rlo, rhi, rfloat = [], [], []
    scale = max(max(abs(Q(float(z.real))), abs(Q(float(z.imag)))) for z in A.flat)
    for i in range(d):
        lower = upper = Q(0)
        magnitudes = []
        for j in range(d):
            if i == j:
                continue
            re, im = Q(float(A[i,j].real)), Q(float(A[i,j].imag))
            lo, hi = rational_sqrt_interval(re*re+im*im)
            lower += lo
            upper += hi
            magnitudes.append(hypot(float(re), float(im)))
        rlo.append(lower)
        rhi.append(upper)
        rfloat.append(fsum(magnitudes))
    lminus = min(c-r for c,r in zip(diag,rhi))
    lplus = min(c-r for c,r in zip(diag,rlo))
    hminus = max(c+r for c,r in zip(diag,rlo))
    hplus = max(c+r for c,r in zip(diag,rhi))
    lf = Q(min(float(c)-r for c,r in zip(diag,rfloat)))
    hf = Q(max(float(c)+r for c,r in zip(diag,rfloat)))
    Eref = max(abs(lf-lminus),abs(lf-lplus),abs(hf-hminus),abs(hf-hplus))
    n, u = d-1, Q(1,2**53)
    k = 32*n+128
    if k*u > Q(1,4):
        raise ValueError("outside this small-fixture comparison law")
    S = max(abs(c)+r for c,r in zip(diag,rhi))
    Eprod = (k*u/(1-k*u))*S+32*scale*Q(1,2**1022)+16*Q(1,2**1074)
    gl, gh = lf-Q(stored_lo), Q(stored_hi)-hf
    assert -Eref <= gl <= Eprod+Eref
    assert -Eref <= gh <= Eprod+Eref
    assert Q(stored_lo) <= lminus and Q(stored_hi) >= hplus
    return gl, gh, Eprod+Eref


@pytest.mark.parametrize("representation", ["dense", "csr", "csc"])
def test_classical_gershgorin_frame_encloses_the_spectrum_with_empty_rows(representation):
    """The recorded frame of _eigen_inputs.gershgorin_frame encloses the Gershgorin union and the spectrum.

    Rows 0, 3 and 6 are empty (leading, middle and trailing), so the
    compressed reduction must give them zero radius without reading past the
    stored values. The eigenvalues come from an independent dense eigvalsh.
    The stored interval is compared with an independently computed
    Gershgorin union of the stored matrix. Rational square-root intervals
    bound rounding in the floating reference. The signed comparison allows
    that reference error and the derived production widening, and a
    separate interval check establishes enclosure on the fixture. The
    reference includes empty rows and excludes every diagonal entry from its
    radius.

    The seven-dimensional fixture's outer intervals are wide enough that
    the radius a start-pointer reduction error assigns to an empty leading
    or middle row changes neither returned endpoint. In the five-dimensional fixture with only
    a_11 = a_33 = 2 and a_13 = a_31 = 1 (zero-based), the true intervals
    are {0}, [1,3], {0}, [1,3], {0}, so the exact hull is [0,3]; a nonzero
    radius on the empty middle row moves the lower endpoint below 0. With
    d = 5, n = d-1 = 4, k = 32n+128 = 256, input scale 2 and S = 3, the
    small-fixture allowance of the comparison above is
    gamma_256*3 + 64 tiny + 16 eta.
    """
    from scipy import sparse

    rng = np.random.default_rng(3)
    d = 7
    block = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    matrix = block + block.conj().T
    matrix[[0, 3, 6], :] = 0
    matrix[:, [0, 3, 6]] = 0
    # The comparison law needs exact Hermiticity, a real diagonal and finite entries.
    assert np.array_equal(matrix, matrix.conj().T) and not np.diag(matrix).imag.any()
    assert np.isfinite(matrix).all()
    A = matrix if representation == "dense" else getattr(sparse, f"{representation}_matrix")(matrix)
    problem = Eigenproblem(A=A)
    plan = Lanczos(krylov_dimension=2).plan(
        problem, output=problem.default_output(), execution="classical", shots=None,
        rng=RandomStreams(5),
    )
    rec = plan.reconstruction
    spectrum = np.linalg.eigvalsh(matrix)
    assert rec.enclosure_source == "gershgorin"
    assert rec.spectral_lower <= spectrum[0] and spectrum[-1] <= rec.spectral_upper
    check_gershgorin_union(matrix, rec.spectral_lower, rec.spectral_upper)
    if representation == "dense":
        return
    Q = Fraction
    matrix = np.zeros((5, 5))
    matrix[1, 1] = matrix[3, 3] = 2.0
    matrix[1, 3] = matrix[3, 1] = 1.0
    problem = Eigenproblem(
        A=getattr(sparse, f"{representation}_matrix")(matrix)
    )
    plan = Lanczos(krylov_dimension=2).plan(
        problem,
        output=problem.default_output(),
        execution="classical",
        shots=None,
        rng=RandomStreams(5),
    )
    rec = plan.reconstruction
    # Exact Gershgorin hull [0,3]. n=4, scale=2, S=3.
    u = Q(1, 2**53)
    ku = 256 * u
    error = 3 * ku / (1 - ku) + 64 * Q(1, 2**1022) + 16 * Q(1, 2**1074)
    assert -error <= Q(rec.spectral_lower) <= 0
    assert 3 <= Q(rec.spectral_upper) <= 3 + error


def test_gershgorin_frame_encloses_the_spectrum_at_extreme_scales(monkeypatch):
    """Direct magnitudes give an enclosing frame at every representable scale.

    H = [[2, 3+4i], [3-4i, -1]] has eigenvalues 0.5 +/- sqrt(27.25). Scaled
    by 1, 2**-500 and 2**500, its dense, CSR and CSC frames enclose them,
    and the rows are formed once, without scaling.
    With a diagonal 2**60 times its off-diagonal entry, the frame contains
    the exact Gershgorin union [a - b, a + b] and the spectrum
    +/- sqrt(a**2 + b**2), compared as rationals. Near the binary64 maximum,
    [[0, 1e308], [1e308, 0]] has a finite frame, and
    [[1e308, 1e308], [1e308, -1e308]] is refused because its Gershgorin
    endpoints exceed the binary64 maximum, although its eigenvalues do not.
    """
    from scipy.sparse import csc_matrix, csr_matrix
    from nwqlib.algorithms import _eigen_inputs
    from nwqlib.algorithms._eigen_inputs import gershgorin_frame
    from nwqlib.operators import ingest_dense, ingest_sparse

    exponents = []
    rows = _eigen_inputs._gershgorin_rows
    monkeypatch.setattr(_eigen_inputs, "_gershgorin_rows", lambda *a: exponents.append(a[-1]) or rows(*a))

    def frames(matrix):
        return [gershgorin_frame(source, max_bytes=None) for source in (
            ingest_dense(matrix), ingest_sparse(csr_matrix(matrix)), ingest_sparse(csc_matrix(matrix)))]

    regular = np.array([[2, 3 + 4j], [3 - 4j, -1]])
    for scale in (1.0, 2.0**-500, 2.0**500):
        spectrum = np.array([0.5 - np.sqrt(27.25), 0.5 + np.sqrt(27.25)]) * scale
        for low, high, center, alpha in frames(regular * scale):
            assert low <= spectrum[0] and spectrum[1] <= high and np.max(np.abs(spectrum - center)) <= alpha
    assert exponents == [0] * 9
    a, b = 2.0**60, 1.0
    for low, high, _, _ in frames(np.array([[a, b], [b, -a]])):
        assert Fraction(high) >= Fraction(a) + Fraction(b) and Fraction(low) <= -Fraction(a) - Fraction(b)
        assert Fraction(high)**2 >= Fraction(a)**2 + Fraction(b)**2 <= Fraction(low)**2
    for low, high, center, alpha in frames(np.array([[0.0, 1e308], [1e308, 0.0]])):
        assert low <= -1e308 and 1e308 <= high and np.isfinite(alpha)
    for source in (ingest_dense, lambda m: ingest_sparse(csr_matrix(m))):
        with pytest.raises(ValueError, match="outside binary64 range"):
            gershgorin_frame(source(np.array([[1e308, 1e308], [1e308, -1e308]])), max_bytes=None)


@pytest.mark.parametrize("exponent, widening", [
    (-500, 1.0000000000000058), (-1020, 1.000000000000006), (-1039, 1.0000000000582077),
    (-1045, 1.0000000037252903), (-1065, 1.00390625),
])
def test_subnormal_hamiltonian_keeps_an_accurate_frame_and_its_ritz_value(exponent, widening):
    """H = a X near or below the smallest normal binary64 keeps a frame close to its spectrum.

    Its Gershgorin interval is exactly [-a, a], and the frame encloses it.
    A matrix whose largest row extent is below 2**-969 is framed after an
    exact power-of-two scaling, so alpha/a stays at most the listed value,
    1 + 2**-8 at a = 2**-1065, whose entries carry 9 significant bits.
    Classical Lanczos with two Krylov directions from |0> then keeps both
    directions and returns the eigenvalue -a exactly in dense, CSR and CSC
    storage.
    """
    from math import ldexp
    from scipy import sparse
    from nwqlib import solve
    from nwqlib.algorithms._eigen_inputs import gershgorin_frame
    from nwqlib.operators import ingest_dense, ingest_sparse

    a = ldexp(1.0, exponent)
    matrix = np.array([[0.0, a], [a, 0.0]])
    for source in (ingest_dense(matrix), ingest_sparse(sparse.csr_matrix(matrix)),
                   ingest_sparse(sparse.csc_matrix(matrix))):
        low, high, center, alpha = gershgorin_frame(source, max_bytes=None)
        assert low <= -a and a <= high and center - alpha <= low and high <= center + alpha
        assert float(Fraction(alpha) / Fraction(a)) <= widening
        result = solve(Eigenproblem(A=source), method=Lanczos(initial_state=[1.0, 0.0], krylov_dimension=2),
                       execution="classical", seed=3)
        assert result.eigenvalue == -a
