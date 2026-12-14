"""Chebyshev moments to projected pencil, overlap cutoff and shot allocation.

The Gram and projected matrices follow from the moments by the product
identity T_i T_j=(T_(i+j)+T_|i-j|)/2, as in Kirby, Motta and Mezzacapo,
arXiv 2208.00567v4, Eqs. (16), (17) and (19), p. 5. Oumarou et al., arXiv
2603.15552v1, Eqs. (12), (14) and (15), pp. 10-11, state the same assembly.
The shared projected eigensolver thresholds the overlap spectrum as in
Epperly, Lin and Nakatsukasa, arXiv 2110.07492v2, Algorithm 1.1, p. 5. Shot
allocation follows the moment-sensitivity idea of Oumarou et al., Section
3.3.2, Eqs. (59)-(60), p. 29. The sampled cutoff, the allocation weights,
the pilot floor and the analytic derivative are NWQLib's own choices,
documented at their functions.

Every matrix here is m by m in the raw Chebyshev coordinates
T_0(K)|psi>, ..., T_(m-1)(K)|psi>, and every moment mu_k=<psi|T_k(K)|psi>
is dimensionless in the normalized frame K=(H-center*I)/alpha.
"""

from __future__ import annotations

from nwqlib._limits import exceeds
from nwqlib._validation import MAX_COUNT

import math

import numpy as np

from nwqlib._projected_eigensolver import (
    DEFAULT_OVERLAP_EIGENVALUE_CUTOFF,
    _solve_projected_pencil,
)


def _moment_indices(m: int) -> tuple[np.ndarray, ...]:
    """Return the six m-by-m integer arrays of moment degrees used by S and K.

    Entry (i, j) of the arrays (a, b) holds the degrees i+j and |i-j| of the
    two moments in S_ij. Entry (i, j) of (c, d, e, f) holds i+j+1, |i+j-1|,
    |i-j+1| and |i-j-1|, the degrees of the four moments in K_ij. The
    absolute values use T_(-n)=T_n. The largest degree, 2m-1, occurs in c at
    i=j=m-1.
    """
    i, j = np.indices((m, m))
    return i + j, abs(i - j), i + j + 1, abs(i + j - 1), abs(i - j + 1), abs(i - j - 1)


def _projected_matrices(moments: np.ndarray, m: int):
    """Return the projected operator K and the Gram matrix S built from moments.

    S_ij=(mu_(i+j)+mu_|i-j|)/2 and K_ij=(mu_(i+j+1)+mu_|i+j-1|+mu_|i-j+1|
    +mu_|i-j-1|)/4 (Kirby et al., arXiv 2208.00567v4, Eqs. (17) and (19),
    p. 5. Oumarou et al., arXiv 2603.15552v1, Eqs. (14) and (15), p. 11).
    S_ii=(mu_(2i)+1)/2, so the raw Chebyshev columns are not normalized. Both
    matrices are in the normalized K frame. reconstruct forms the physical
    matrix center*S+alpha*K.

    Args:
        moments: Real array of the 2m moments mu_0, ..., mu_(2m-1).
        m: Trial dimension.

    Returns:
        (K, S), two real symmetric m-by-m float64 arrays.
    """
    a, b, c, d, e, f = _moment_indices(m)
    # S_ij = <T_i T_j> = (mu_(i+j) + mu_|i-j|)/2 by T_i T_j = (T_(i+j) + T_|i-j|)/2.
    overlap = (moments[a] + moments[b]) / 2
    # c,d are symmetric. e,f exchange under transpose. Pair the latter so
    # cancellation cannot make opposite entries follow different sum orders.
    shifted = moments[c] + moments[d]
    paired = moments[e]  # Advanced indexing owns this temporary.
    paired += moments[f]
    shifted += paired
    del paired
    # K_ij = <T_i T_1 T_j>. The product identity applied twice gives
    # T_1 T_j = (T_(j+1) + T_|j-1|)/2 and then four moments, each with weight 1/4.
    shifted = shifted / 4
    return shifted, overlap


def _allocate(total: int, weights: np.ndarray, *, minimum: int = 2) -> np.ndarray:
    """Allocate exactly total shots, with stable-index largest-remainder ties.

    Shares are proportional to weights, as in Oumarou et al., arXiv
    2603.15552v1, Eq. (60). Where the paper floors each share and sets a
    one-shot minimum, this function first sets aside the minimum per setting,
    splits the rest in proportion to the weights and spends the total
    exactly. The shots left after flooring go one each to the largest
    fractional shares, lower index first on ties. Two shots make the
    empirical variance denominator shots-1 positive (ENGINEERING_CONSTANTS
    "Per-setting stage minimum"). Revisit the minimum only if the
    observation model or variance estimator changes.

    The shares are computed in binary64. When their floors cannot spend the
    total exactly, which can happen once the rest exceeds 2**53 (2**56 shots
    over three equal settings would otherwise give three too many), the
    same rule runs in exact integers: R = total - minimum*count splits as
    divmod(R*W_i, sum(W)) over integer weights W_i on a common denominator,
    and the R - sum(quotients) < count leftover shots go to the largest
    remainders, lower index first. Integer weights are used as given, and
    when they or the rest exceed 2**53, which binary64 cannot hold exactly,
    the exact rule applies at once, since rounded weights could move a shot
    between settings, as for the surplus weights of _apply_pilot_floor. An
    array of Python integers (dtype object) counts as integer weights.

    A share can exceed the count limit 2**63 - 1 of one setting. This is
    not refused here, because _apply_pilot_floor can move shots away from
    it, and the caller checks the final allocation.

    Returns:
        Integer array of shots per setting, summing to total: int64 when
        every share fits, else Python integers (dtype object).

    Raises:
        ValueError: If total is below minimum*count, or the weights are not
            finite, nonnegative and not all zero.
    """
    count = len(weights)
    if count == 0:
        return np.zeros(0, dtype=int)
    if total < minimum * count:
        raise ValueError(f"total shots requires at least {minimum * count} for {count} settings")
    given = np.asarray(weights)
    scaled = given.astype(float)
    if np.any(~np.isfinite(scaled)) or np.any(scaled < 0) or not np.any(scaled > 0):
        raise ValueError("allocation weights must be finite, nonnegative, and not all zero")
    rest = total - minimum * count
    # Normalize by the maximum before summing to keep finite weights finite.
    scaled = scaled / np.max(scaled)
    shares = rest * scaled / math.fsum(scaled)
    floors = [int(share) for share in np.floor(shares)]
    leftover = rest - sum(floors)
    integral = given.dtype == object or np.issubdtype(given.dtype, np.integer)
    if 0 <= leftover < count and not (integral and max(rest, int(given.max())) > 2**53):
        order = np.argsort(-(shares - np.floor(shares)), kind="stable").tolist()
    else:
        if integral:
            exact = [int(weight) for weight in given]
        else:
            ratios = [float(weight).as_integer_ratio() for weight in given]
            denominator = max(den for _, den in ratios)  # Binary64 denominators are powers of two.
            exact = [num * (denominator // den) for num, den in ratios]
        whole = sum(exact)
        split = [divmod(rest * weight, whole) for weight in exact]
        floors = [quotient for quotient, _ in split]
        leftover = rest - sum(floors)
        order = sorted(range(count), key=lambda i: (-split[i][1], i))
    for index in order[:leftover]:
        floors[index] += 1
    return _counts([share + minimum for share in floors])


def _counts(shots):
    """The Python integers ``shots`` as an int64 array when each fits, else as an array of Python integers."""
    return np.array(shots, dtype=np.int64 if max(shots) <= MAX_COUNT else object)


def _apply_pilot_floor(allocation: np.ndarray, pilot_shots: np.ndarray):
    """Give every setting a floor of main-stage shots that leaves the weights room to act, keeping nonbinding allocations.

    A pilot sensitivity near zero, possibly from sampling noise alone, would
    otherwise leave that moment with almost no main-stage shots. Let M be
    the main budget, k the number of settings, U_i the uniform split of M
    (``_allocate(M, ones)``, the leftover to lower indices) and r_i the shots
    that setting i returned in the pilot. The floor is

        F_i = min(max(2, r_i), C_i),  C_i = 2 + floor((U_i - 2)/2).

    Each setting keeps the two shots that its variance estimate needs. C_i
    is the largest integer F with U_i - F >= F - 2, so the part of the
    uniform share that the weights can still move is at least the
    protection added above two. Hence 2 <= F_i <= U_i, and since
    sum_i floor((U_i - 2)/2) <= (M - 2k)/2, the shots left after the floors
    are M - sum_i F_i >= ceil((M - 2k)/2). For M > 2k the floors therefore
    never use the whole main budget, whatever the pilot returned. Below C_i
    the floor protects what the pilot returned, so a short pilot return
    lowers it. This is a protection rule (ENGINEERING_CONSTANTS
    "Sensitivity main floor"), not a variance optimum or a confidence
    statement.

    If no proposal falls below its floor, the allocation is unchanged, so a
    uniform fallback (A = U >= F) stays uniform. Otherwise every setting
    receives its floor, and the R = M - sum F_i shots left go to the
    settings' surpluses s_i = max(A_i - F_i, 0) above their floors by
    ``_allocate(R, s, minimum=0)``, ties to the lower index. A binding
    setting makes sum s_i > R, so a donor always exists.

    Args:
        allocation: Integer main-stage shots per setting from _allocate.
        pilot_shots: Integer shots each setting returned in the pilot.

    Returns:
        (allocation, floor, binding): the final main-stage shots per setting,
        which keep the same total, the per-setting floor, and the number of
        settings whose proposed allocation was below its floor.
    """
    # Python sums: three int64 counts can add up beyond 2**63 - 1.
    total = sum(map(int, allocation))
    uniform = _allocate(total, np.ones(len(allocation)))
    # Python integers: U_i + 2 can exceed int64, so C_i is 2 + (U_i - 2)//2.
    floor = _counts([min(max(2, int(returned)), 2 + (int(share) - 2) // 2)
                     for returned, share in zip(pilot_shots, uniform, strict=True)])
    binding = int(np.count_nonzero(allocation < floor))
    if binding:
        remaining = total - sum(map(int, floor))
        # A deficient setting implies positive donor surplus whenever any
        # budget remains. Preserve donor proportions and stable-index ties.
        extra = _allocate(remaining, np.maximum(allocation - floor, 0), minimum=0) if remaining else np.zeros_like(floor)
        # Python integers: a floor and its share of the rest can add up beyond 2**63 - 1.
        allocation = _counts([int(low) + int(more) for low, more in zip(floor, extra)])
    return allocation, floor, binding


def main_allocation(total: int, weights: np.ndarray, pilot_shots: np.ndarray):
    """Return the main-stage shots of each setting: _allocate by the weights, then _apply_pilot_floor.

    One setting can request at most 2**63 - 1 shots, the count limit of a
    counts readout. Only the final allocation is checked against it, in
    Python integers, because the floor can move shots away from a setting
    whose proposal exceeds it (M = 2**63 + 4 with weights (1, 0, 0) and
    64 pilot shots each proposes M - 4 to the first setting and ends at
    M - 128).

    Returns:
        (allocation, floor, binding) of _apply_pilot_floor.

    Raises:
        ValueError: If a setting of the final allocation needs more than
            2**63 - 1 shots, before any main-stage work.
    """
    allocation, floor, binding = _apply_pilot_floor(_allocate(total, weights), pilot_shots)
    largest = max(map(int, allocation))
    if largest > MAX_COUNT:
        raise ValueError(
            f"the main-stage allocation gives one setting {largest} shots, more than {MAX_COUNT}, the most one "
            "setting can request. Nothing of the main stage was prepared or sent, and the pilot's results stay "
            "saved. A new Plan with a lower total_shots measures both stages again")
    return allocation, floor, binding


def _assemble_moments(reconstruction, statistics) -> tuple[np.ndarray, np.ndarray]:
    """Place known and obtained moments and their sample-mean variances by degree.

    Args:
        reconstruction: LanczosReconstruction with the known moments and the
            obtained degrees.
        statistics: MomentStatistics aligned with reconstruction.moment_indices.

    Returns:
        (moments, variances), two float64 arrays of length 2m indexed by
        degree. A variance is (second_moment - mean**2)/(shots - 1), the
        unbiased estimate of the sample-mean variance. It is zero for a known
        moment or an exact probability, and NaN for a moment from one shot.
    """
    moments = np.zeros(2 * reconstruction.krylov_dimension)
    variances = np.zeros_like(moments)
    for degree, value in reconstruction.known_moments.items():
        moments[degree] = value
    for degree, stat in zip(reconstruction.moment_indices, statistics, strict=True):
        moments[degree] += stat.mean
        if stat.shots is not None:
            # This is an empirical estimate, not an uncertainty certificate.
            variance = (
                (stat.second_moment - stat.mean**2) / (stat.shots - 1) if stat.shots > 1 else np.nan
            )
            variances[degree] += variance
    return moments, variances


def _overlap_regularization_record(
    *, requested, cutoff, source, radius, bound, kept_rank, tolerance, tolerance_source
):
    """Return the dict that records how the overlap cutoff was chosen.

    The sensitivity allocation records it as allocation evidence, and
    reconstruct copies the source, bound and RMS into LanczosResult. Its
    gram_input_tolerance entry is the input part of the solver's allowance
    for a slightly negative deterministic Gram eigenvalue.
    """
    return {
        "requested_cutoff": requested,
        "resolved_cutoff": cutoff,
        "source": source,
        "empirical_gram_noise_frobenius_rms": radius,
        "gram_sampling_bound": bound,
        "kept_rank": kept_rank,
        "gram_input_tolerance": tolerance,
        "gram_input_tolerance_source": tolerance_source,
    }


def _resolve_overlap_cutoff(requested, m, *, sampled, variances=None,
                            moment_shots=None, failure_probability=0.05,
                            policy="empirical", noise_multiplier=1.0):
    """Choose the Gram-eigenvalue cutoff and compute both sampling noise scales.

    The cutoff, in priority order, is the caller's fixed value, the numerical
    floor DEFAULT_OVERLAP_EIGENVALUE_CUTOFF for deterministic moments,
    noise_multiplier times the empirical Gram RMS (default policy) or twice
    the Hoeffding Gram bound (confidence policy). Both sampled policies are
    raised to at least the numerical floor. The empirical RMS is the
    adjustable default because the strict bound can remove useful trial
    directions, or all of them, at modest shot counts (Lanczos guide,
    "Reanalyze with another cutoff" and "Gram noise and the confidence
    cutoff").

    Empirical RMS. Independent moment estimates with sample-mean variances
    sigma_k^2 (the per-shot variance divided by the shot count) give
    Var(S_ij)=(sigma_a^2+sigma_b^2+2[a=b]sigma_a^2)/4 for a=i+j and b=|i-j|.
    Summing entry variances gives E||Delta S||_F^2 without assuming entries
    of S are independent. Plugging in sample variances gives the empirical
    noise scale. The default multiplier 1 filters at that scale, without
    claiming coverage or energy accuracy. It is a tunable working choice.

    Hoeffding bound. For r sampled moments entering S and independent
    observations in [-1,1], Hoeffding (1963),
    doi:10.1080/01621459.1963.10500830, Theorem 2, Eq. (2.6), p. 16,
    with b_i-a_i=2 gives P(mu_hat-mu >= e) <= exp(-n e^2/2). Adding the
    lower tail as in Eq. (1.4), p. 13, gives P(|mu_hat-mu| >= e) <=
    2 exp(-n e^2/2) per moment. A union bound over the r moments at
    delta/r each gives the simultaneous error
    e=sqrt(2*log(2*r/delta)/n_min), where n_min is the smallest shot count.
    Since S_ij=(mu_(i+j)+mu_|i-j|)/2,
    ||Delta S||_2 <= ||Delta S||_F <= m*e. The confidence policy cuts at twice
    this bound, so Weyl places each kept population eigenvalue above m*e.
    This does not bound Hamiltonian bias, subspace error or the Ritz energy.
    Only scalar shot counts are needed, independent of Hilbert-space width.

    Args:
        requested: Caller's fixed positive cutoff, or None.
        m: Trial dimension.
        sampled: Whether the moments are finite-shot estimates.
        variances: Sample-mean variance per degree (length 2m), or None.
        moment_shots: Shot count per degree, 0 for a known moment and None
            when unavailable.
        failure_probability: delta of the Hoeffding bound.
        policy: ``empirical`` or ``confidence``.
        noise_multiplier: Positive scale applied to the empirical RMS.

    Returns:
        (cutoff, record). cutoff is None when the requested policy lacks its
        data. record is the _overlap_regularization_record dict.
    """
    if not 0 < failure_probability < 1:
        raise ValueError("overlap_fail_prob must lie strictly between zero and one")
    if policy not in {"empirical", "confidence"}:
        raise ValueError("cutoff_policy must be empirical or confidence")
    if not math.isfinite(noise_multiplier) or noise_multiplier <= 0:
        raise ValueError("noise_multiplier must be finite and positive")
    radius = None
    gram_variances = None if variances is None else variances[:2*m-1]
    if (gram_variances is not None and np.all(np.isfinite(gram_variances))
            and np.all(gram_variances >= 0)):
        # sum_ij Var(S_ij) collected by moment degree k: sigma_k^2 appears
        # m-|k-(m-1)| times as i+j (Hankel part), m times for k=0 and 2(m-k)
        # times for 0<k<m as |i-j| (Toeplitz part), and once more with weight 2
        # in each entry where i+j=|i-j|=k, which is (0,0) for k=0 and (0,k),
        # (k,0) for 0<k<m. The result equals the m*m entry sum in O(m) scalar
        # work, which archive validation also repeats.
        def weight(k):
            hankel = m-abs(k-(m-1))
            toeplitz = m if k == 0 else 2*(m-k) if k < m else 0
            coincident = 2 if k == 0 else 4 if k < m else 0
            return (hankel+toeplitz+coincident)/4
        squared = math.fsum(weight(k)*float(variances[k]) for k in range(2*m-1))
        if math.isfinite(squared):
            radius = math.sqrt(squared)
    # Deterministic moments are declared known to eta=1e-12 relative to
    # mu_0=1, the solver's numerical-null resolution. Each S_ij averages two
    # moments, so |Delta S_ij| <= eta and ||Delta S||_2 <= ||Delta S||_F <= m*eta.
    # That m*eta is the input part of the solver's allowance for a slightly
    # negative Gram eigenvalue (ENGINEERING_CONSTANTS "Gram input allowance"),
    # to which the solver adds its own m*eps*max|s|. It is a declared
    # resolution, not a proved arithmetic bound, and it is separate from the
    # positive rank cutoff.
    numerical_resolution = DEFAULT_OVERLAP_EIGENVALUE_CUTOFF
    bound = None
    if sampled and moment_shots is not None:
        # mu_(2m-1) enters H but not S. Zero names an algebraically known
        # moment, while None means the sampling population is unavailable.
        populations = tuple(moment_shots[:2*m-1])
        if len(populations) == 2*m-1 and all(n is not None and n >= 0 for n in populations):
            counts = tuple(n for n in populations if n)
            # m*e with e=sqrt(2*log(2r/delta)/n_min) and r=len(counts).
            # log(2r)-log(delta) stays finite where 2r/delta overflows for a tiny delta.
            bound = (m*math.sqrt(2*(math.log(2*len(counts))-math.log(failure_probability))
                                 / min(counts))) if counts else 0.
    if requested is not None:
        cutoff, source = requested, "user_fixed"
    elif not sampled:
        cutoff, source = numerical_resolution, "deterministic_default"
    elif policy == "empirical":
        cutoff, source = ((max(numerical_resolution, noise_multiplier*radius), "empirical_gram_rms")
                          if radius is not None else (None, "unavailable_empirical_variance"))
    elif bound is not None:
        cutoff, source = max(numerical_resolution, 2*bound), "hoeffding_gram_bound"
    else:
        cutoff, source = None, "unavailable_sampling_population"
    if cutoff is not None and not math.isfinite(cutoff):
        raise ValueError("resolved Gram cutoff exceeds the finite scalar range")
    return cutoff, _overlap_regularization_record(
        requested=requested,
        cutoff=cutoff,
        source=source,
        radius=radius,
        bound=bound,
        kept_rank=None,
        tolerance=0.0 if sampled else m * numerical_resolution,
        tolerance_source=(
            "not_applicable_sampled" if sampled else "declared_normalized_moment_resolution"
        ),
    )


def _sensitivity_weights(reconstruction, statistics, options):
    """Return main-stage allocation weights from the pilot's regularized solve.

    Variance formula and its assumptions. Let the main stage estimate each
    measured moment mu_k from n_k fresh shots with per-shot variance v_k, and
    let g_k=dE/dmu_k. The pilot outcomes fix n_k before any main shot is
    taken. Conditional on the pilot, n_k is therefore a fixed sample size,
    and if the main shots are independent of the pilot and of each other, the
    first-order (delta-method) variance of the main-stage Ritz value is
    sum_k g_k**2*v_k/n_k. At fixed total N=sum n_k, Cauchy-Schwarz gives
    (sum_k |g_k|*sqrt(v_k))**2 <= N*sum_k g_k**2*v_k/n_k, with equality at
    n_k proportional to |g_k|*sqrt(v_k). These are the returned weights, with
    g_k evaluated at the pilot moments and v_k the pilot's unbiased per-shot
    sample variance. Oumarou et al., arXiv:2603.15552v1, Section 3.3.2,
    Eq. (60), p. 29, instead allocate by |g_k|, which gives the same shares
    when every v_k is equal. Integer floors, changing Gram rank and nonlinear
    Ritz error are outside that optimality statement.
    Only main-stage moments enter the final estimate (Lanczos.analyze).

    For a fixed cutoff, require a one-RMS margin to that boundary. For an
    automatic cutoff, require kept modes above twice the Gram RMS and a
    kept/discarded gap above twice the RMS, since two independently moving
    endpoints can close that gap. Numerical null modes need no distance from
    the automatic cutoff. This empirical derivative-stability heuristic is
    separate from the policy that selects the cutoff.
    Unresolved setting variances or spectral derivatives use uniform weights.

    Args:
        reconstruction: LanczosReconstruction of the sensitivity Plan, including
            its fixed physical frame E = center + alpha*kappa. The pilot solve
            and derivative use the normalized pencil (K,S). Multiplication by
            reconstruction.alpha gives the physical energy derivatives used
            in the returned weights.
        statistics: Pilot MomentStatistics aligned with its moment_indices.
        options: The Lanczos Method, read for its overlap cutoff settings.

    Returns:
        (weights, evidence). weights has one nonnegative entry per measured
        moment, uniform ones after any fallback. evidence is a JSON-ready dict
        with the fallback reason, the cutoff record, the pilot Ritz value and
        the derivatives when available.
    """
    count = len(reconstruction.moment_indices)
    uniform = np.ones(count)
    evidence = {"policy": "regularized_solve_empirical_sensitivity", "fallback_reason": None}
    moments, moment_variances = _assemble_moments(reconstruction, statistics)
    populations = {degree: stat.shots for degree, stat in zip(reconstruction.moment_indices, statistics, strict=True)}
    populations.update({degree: 0 for degree in reconstruction.known_moments})
    cutoff, regularization = _resolve_overlap_cutoff(
        options.overlap_cutoff,
        reconstruction.krylov_dimension,
        sampled=True,
        variances=moment_variances,
        moment_shots=[populations.get(k) for k in range(2*reconstruction.krylov_dimension)],
        failure_probability=options.overlap_fail_prob,
        policy=options.cutoff_policy,
        noise_multiplier=options.noise_multiplier,
    )
    evidence["overlap_regularization"] = regularization
    if cutoff is None:
        evidence["fallback_reason"] = "unavailable_sampling_population"
        return uniform, evidence
    h, s = _projected_matrices(moments, reconstruction.krylov_dimension)
    result, spectrum, failure, _ = _solve_projected_pencil(
        h,
        s,
        overlap_eigenvalue_cutoff=cutoff,
        _sampled_overlap=True,
        _keep_overlap_eigenvectors=True,
    )
    regularization["kept_rank"] = None if spectrum is None else int(np.sum(spectrum > cutoff))
    if result is None:
        evidence["fallback_reason"] = failure
        return uniform, evidence
    # In this normalized operator frame, unity is the declared spectral scale.
    # Resolve the Ritz gap above the m*eps eigensolver arithmetic floor, including
    # ill-conditioned sampled pencils whose Ritz spectrum exceeds that scale.
    spectral_roundoff = reconstruction.krylov_dimension * np.finfo(float).eps
    ritz_resolution = spectral_roundoff * max(1.0, float(np.max(np.abs(result.eigenvalues))))
    if (
        len(result.eigenvalues) > 1
        and result.eigenvalues[1] - result.eigenvalues[0] <= ritz_resolution
    ):
        evidence["fallback_reason"] = "unresolved_lowest_pilot_ritz_gap"
        return uniform, evidence
    # One moment per setting: Var(single observation)=shots*Var(sample mean).
    # Reuse the assembled variance and reject unresolved evidence before the
    # projector derivative divides by a kept/discarded spectral gap.
    variances = np.array(
        [
            moment_variances[degree] * stat.shots if stat.shots is not None else np.nan
            for degree, stat in zip(reconstruction.moment_indices, statistics, strict=True)
        ]
    )
    if np.any(~np.isfinite(variances)) or np.any(variances <= 0):
        evidence["fallback_reason"] = "unavailable_or_nonpositive_empirical_setting_variance"
        return uniform, evidence
    radius = regularization["empirical_gram_noise_frobenius_rms"]
    if radius is None:
        evidence["fallback_reason"] = "unavailable_empirical_gram_variance"
        return uniform, evidence
    evidence["empirical_gram_noise_frobenius_rms"] = radius
    kept = spectrum > cutoff
    gap = float(np.min(spectrum[kept]) - np.max(spectrum[~kept])) if np.any(~kept) else math.inf
    overlap_resolution = spectral_roundoff * float(np.max(np.abs(spectrum)))
    if options.overlap_cutoff is None:
        evidence["rank_stability_rule"] = "kept_modes_and_gap_exceed_two_empirical_frobenius_rms"
        unstable = np.min(spectrum[kept]) <= 2 * radius or gap <= max(
            2 * radius, overlap_resolution
        )
    else:
        evidence["rank_stability_rule"] = (
            "distance_to_fixed_cutoff_exceeds_one_empirical_frobenius_rms"
        )
        unstable = np.any(np.abs(spectrum - cutoff) <= radius) or gap <= overlap_resolution
    if unstable:
        evidence["fallback_reason"] = "pilot_overlap_rank_unstable"
        return uniform, evidence
    energy = float(result.eigenvalues[0])
    # Differentiate normalized K/S first. Restoring center in the pencil or
    # subtracting E from center loses small offsets under large identity shifts.
    derivatives = reconstruction.alpha * _moment_energy_derivatives(result, h, s, cutoff)
    evidence["pilot_energy"] = reconstruction.center + reconstruction.alpha * energy
    evidence["pilot_normalized_ritz_value"] = energy
    evidence["pilot_kept_rank"] = result.kept_overlap_rank
    if np.any(~np.isfinite(derivatives)):
        evidence["fallback_reason"] = "nonfinite_energy_sensitivity"
        return uniform, evidence
    evidence["moment_derivatives"] = derivatives.tolist()
    weights = np.abs(derivatives[list(reconstruction.moment_indices)]) * np.sqrt(variances)
    if np.any(~np.isfinite(weights)) or not np.any(weights > 0):
        evidence["fallback_reason"] = "nonfinite_or_zero_allocation_weights"
        return uniform, evidence
    evidence["setting_weights"] = weights.tolist()
    return weights, evidence


def _moment_energy_derivatives(result, hamiltonian, overlap, cutoff):
    """Differentiate the fixed-rank normalized Ritz solve in O(m^3).

    The supplied matrices are the projected normalized operator K and
    Gram matrix S. The thresholded solve keeps the overlap eigenvectors
    V_R with eigenvalues s_R above cutoff and discards V_D with s_D.
    Its lowest kept Ritz value is kappa and its coefficient vector
    is c = V_R y, normalized by c^dagger S c = 1.

    For fixed rank and a simple lowest kept Ritz value, differentiation gives
    ``d kappa = c^dagger(dK-kappa*dS)c
                 + 2 Re[(dV_R y)^dagger(K-kappa*S)c]``.
    The kept projection of the residual vanishes. With
    ``r_D = V_D^dagger(K-kappa*S)c`` and ``y = V_R^dagger c``, define
    ``W = V_D [(r_D conj(y))/(s_R-s_D)] V_R^dagger``. The matrix gradients
    are ``D = c c^dagger`` for K and ``-kappa*D + W + W^dagger`` for S.
    This includes rotation of the kept overlap subspace. W is zero when
    all modes are kept. The derivation is Proposition 10 of
    ``docs/mathematics.md``.

    The six degree arrays (a,b,c,d,e,f) from ``_moment_indices`` give
    ``dS_ij/dmu_k = ([a_ij=k]+[b_ij=k])/2`` and
    ``dK_ij/dmu_k = ([c_ij=k]+[d_ij=k]+[e_ij=k]+[f_ij=k])/4``.
    Contracting these arrays with the matrix gradients gives each
    normalized moment derivative. Only kept/discarded gaps occur, so
    overlap degeneracies within either block require no division.
    The formula requires no cutoff crossing and a simple lowest kept Ritz
    value. The caller checks pilot stability before using it.

    Args:
        result: Thresholded solve of (K,S), keeping the overlap eigenbasis.
        hamiltonian: Projected normalized matrix K used by result.
        overlap: Gram matrix S used by result.
        cutoff: Overlap-eigenvalue cutoff used by result.

    Returns:
        Real array of length 2m with dimensionless d kappa/dmu_k for
        k = 0,...,2m-1. For a fixed physical frame
        E = reconstruction.center + reconstruction.alpha*kappa, the
        caller multiplies by reconstruction.alpha to obtain dE/dmu_k.
        These postprocessing sensitivities are not an error certificate.
    """
    eigenbasis = result.overlap_eigenvectors
    if eigenbasis is None:
        raise ValueError("regularized-solve sensitivity requires the kept pilot overlap eigenbasis")
    coefficients = result.ground_state_coefficients
    energy = float(result.eigenvalues[0])
    density = np.outer(coefficients, coefficients.conj())
    # On the normalized pencil, D = c c^dagger gives
    # d kappa = Tr(D dK) - kappa*Tr(D dS) plus the kept-projector rotation.
    # metric_gradient collects the dS terms. The caller applies physical alpha.
    metric_gradient = -energy * density
    keep = result.overlap_eigenvalues > cutoff
    if np.any(~keep):
        kept, discarded = eigenbasis[:, keep], eigenbasis[:, ~keep]
        residual = hamiltonian @ coefficients - energy * overlap @ coefficients
        residual_d = discarded.conj().T @ residual
        y = kept.conj().T @ coefficients
        gaps = (
            result.overlap_eigenvalues[keep][None, :] - result.overlap_eigenvalues[~keep][:, None]
        )
        rotation = discarded @ (residual_d[:, None] * y.conj()[None, :] / gaps) @ kept.conj().T
        metric_gradient += rotation + rotation.conj().T
    a, b, c, d, e, f = _moment_indices(len(coefficients))
    derivatives = np.zeros(2 * len(coefficients))
    # Tr(G dM) = sum_ij G_ji dM_ij. All moment derivatives are real.
    for index in (a, b):
        np.add.at(derivatives, index.ravel(), (metric_gradient.T.real / 2).ravel())
    for index in (c, d, e, f):
        np.add.at(derivatives, index.ravel(), (density.T.real / 4).ravel())
    return derivatives


def restore_ritz_values(values, center, alpha):
    """Return center+alpha*x for each normalized Ritz value x, without repeating the solve.

    The binary64 product alpha*x overflows only when |x| > DBL_MAX/alpha >= 1,
    that is, for a normalized Ritz value outside [-1, 1], from sampling
    noise, an ill-conditioned pencil or rounding, with a half-width alpha
    above DBL_MAX/|x|. center+alpha*x can still be finite when center has
    the opposite sign and cancels enough of the product. Such entries are
    recomputed once in exact rational arithmetic. Entries that remain
    unrepresentable stay nonfinite, and the caller reports them as outside
    the binary64 range.
    """
    from fractions import Fraction

    with np.errstate(over="ignore", invalid="ignore"):
        restored = center + alpha * values
    for index in np.flatnonzero(~np.isfinite(restored)):
        try:
            restored[index] = float(
                Fraction(center) + Fraction(alpha) * Fraction(float(values[index]))
            )
        except OverflowError:
            pass
    return restored


def _moment_payload(reconstruction, statistics):
    """Return the moment and variance tuples recorded in a Result, each of length 2m, by degree.

    Known moments carry variance 0. An obtained degree carries its pooled
    mean and MomentStatistics.variance, which is None for exact data or a
    moment from one shot. A degree without data stays None in both tuples.
    No pencil is built, so archive validation can call this cheaply.
    """
    moments = [None] * (2 * reconstruction.krylov_dimension)
    variances = [None] * len(moments)
    admitted = set(reconstruction.moment_indices)
    for degree, value in reconstruction.known:
        moments[degree], variances[degree] = value, 0.0
    for degree, stat in statistics.items():
        if degree not in admitted:
            raise ValueError("statistic is not an acquired degree of this reconstruction")
        moments[degree], variances[degree] = stat.mean, stat.variance
    return tuple(moments), tuple(variances)


def admit_projected_analysis(m, *, max_bytes):
    """Raise ValueError if the arrays of a projected analysis of trial dimension m exceed max_bytes.

    One analysis is what reconstruct does after the moments are assembled.
    Its byte bound depends on m alone, so Lanczos.plan calls this before any
    moment is obtained, and reconstruct calls it again for the limit it
    receives. The sensitivity pilot solves the same pencil and then
    differentiates the solve (_moment_energy_derivatives). The derivative
    keeps (K, S) and the solve's Ritz and overlap eigenvector matrices
    besides its own m-by-m temporaries, so the same bound covers the pilot.

    512*m*m bytes, the size of 32 complex128 m-by-m arrays, bound the
    projected arrays alive at once. They include the six index maps and
    moment gathers, K and S with their complex and Hermitian copies, the
    overlap eigenvectors, the Lowdin orthogonalizer, the effective
    Hamiltonian and its eigenvectors, and the S and physical H recorded in the Result.
    128*m bytes cover the length-2m moment, variance, spectrum and
    coefficient vectors. docs/ENGINEERING_CONSTANTS.md registers this bound.
    """
    from nwqlib.operators.access import _check_bytes

    _check_bytes(512 * m * m + 128 * m, max_bytes, "Lanczos projected analysis")


def reconstruct(
    reconstruction,
    statistics,
    *,
    cutoff,
    sampled,
    max_bytes=None,
    overlap_fail_prob=0.05,
    cutoff_policy="empirical",
    noise_multiplier=1.0,
):
    """Turn moment data into the lowest physical Ritz value and its diagnostics.

    Quantum analysis, classical analysis and reanalysis all call this one
    function. Known algebraic moments and the supplied statistics fill
    mu_0..mu_(2m-1).
    A scalar operator (alpha=0) returns its constant without a solve. A
    missing moment leaves the result partial, with no Ritz value. Otherwise
    the cutoff is resolved, the normalized pencil (K, S) is solved by
    thresholding and the Ritz values are restored as center+alpha*x. The
    physical pencil center*S+alpha*K is recorded only when representable,
    and the normalized solve does not depend on it.

    This numerical routine creates no observations. The caller keeps the
    record of where the supplied statistics came from.

    Args:
        reconstruction: LanczosReconstruction of the Plan.
        statistics: Dict from obtained degree to pooled MomentStatistics.
        cutoff: Caller's fixed overlap cutoff, or None for the policy.
        sampled: Whether the moments are finite-shot estimates.
        max_bytes: Byte limit for the projected arrays, None for the physical
            memory of this computer.
        overlap_fail_prob: delta of the Hoeffding Gram bound.
        cutoff_policy: ``empirical`` or ``confidence``.
        noise_multiplier: Scale of the empirical Gram RMS cutoff.

    Returns:
        Dict of the LanczosResult analysis fields, with Ritz values in the
        physical units of the operator.
    """
    m = reconstruction.krylov_dimension
    # Lanczos.plan admitted these bytes under the planning Method's limit.
    # The limit passed here comes from the Method that runs the analysis, or
    # from a direct caller, and can be smaller.
    admit_projected_analysis(m, max_bytes=max_bytes)
    moments, variances = _moment_payload(reconstruction, statistics)
    missing = tuple(i for i, value in enumerate(moments) if value is None)
    fields = dict(
        eigenvalue=None,
        eigenvalues=None,
        coefficients=None,
        moments=tuple(moments),
        moment_variances=tuple(variances),
        hamiltonian=None,
        overlap=None,
        kept_rank=None,
        overlap_spectrum=None,
        cutoff=cutoff,
        cutoff_source="not_evaluated",
        failure=None,
        missing=missing,
        projected_backward_error=None,
        overlap_normalization_error=None,
        gram_sampling_bound=None,
        empirical_gram_noise_frobenius_rms=None,
    )
    if reconstruction.alpha == 0:
        # All states have energy c. No pencil or solve is necessary.
        fields.update(
            eigenvalue=reconstruction.center,
            eigenvalues=(reconstruction.center,),
            coefficients=(1.0,),
            kept_rank=1,
            cutoff_source="scalar_operator",
        )
        return fields
    if missing:
        return fields
    values = np.asarray(moments)
    variance = np.array([np.nan if v is None else v for v in variances]) if sampled else None
    known = reconstruction.known_moments
    moment_shots = [0 if k in known else
                    statistics[k].shots if k in statistics else None for k in range(2*m)]
    cutoff, regularization = _resolve_overlap_cutoff(cutoff, m, sampled=sampled, variances=variance,
        moment_shots=moment_shots, failure_probability=overlap_fail_prob,
        policy=cutoff_policy, noise_multiplier=noise_multiplier)
    fields.update(cutoff=cutoff, cutoff_source=regularization["source"],
        gram_sampling_bound=regularization["gram_sampling_bound"],
        empirical_gram_noise_frobenius_rms=regularization["empirical_gram_noise_frobenius_rms"])
    if cutoff is None:
        fields["failure"] = "unavailable sampling information for the selected Gram cutoff policy"
        return fields
    h, s = _projected_matrices(values, m)
    result, spectrum, failure, _ = _solve_projected_pencil(
        h,
        s,
        overlap_eigenvalue_cutoff=cutoff,
        _sampled_overlap=sampled,
        overlap_input_tolerance=regularization["gram_input_tolerance"],
    )
    with np.errstate(over="ignore", invalid="ignore"):
        physical_h = reconstruction.center * s + reconstruction.alpha * h
    fields.update(
        overlap=tuple(map(tuple, s.tolist())),
        hamiltonian=tuple(map(tuple, physical_h.tolist()))
        if np.all(np.isfinite(physical_h))
        else None,
        overlap_spectrum=None if spectrum is None else tuple(spectrum),
        failure=failure,
    )
    if result is not None:
        physical = restore_ritz_values(
            result.eigenvalues, reconstruction.center, reconstruction.alpha
        )
        fields.update(
            eigenvalue=float(physical[0]) if np.isfinite(physical[0]) else None,
            eigenvalues=tuple(physical) if np.all(np.isfinite(physical)) else None,
            coefficients=tuple(float(x.real) for x in result.ground_state_coefficients),
            kept_rank=result.kept_overlap_rank,
            projected_backward_error=result.generalized_eigenpair_backward_error,
            overlap_normalization_error=result.overlap_normalization_error,
        )
        if not np.all(np.isfinite(physical)):
            fields["failure"] = "physical Ritz value outside binary64 range"
    return fields


def recurrence_requirements(operator, m, *, affine=False):
    """Return (bytes, work) that chebyshev_moments will need, before any vector exists.

    Callers check both against their limits before the reference state
    vector is built. bytes counts the peak live arrays (docs/CODE_TOUR.md,
    "Byte and work budgets"). work counts the m operator applications and
    the vector passes of the recurrence. affine selects the matrix path,
    which first forms (A - center*I)/alpha as a copy of the input matrix.
    """
    from nwqlib.operators.inputs import _matvec_requirements

    d, action_bytes, action_work = _matvec_requirements(operator)
    # m operator applications. Each recurrence step adds an allowance of 8
    # operations per coordinate for scaling by 2, subtracting v_(k-1) and the
    # two complex inner products. 4*d covers the initial finiteness,
    # normalization and first-moment scans.
    work = m * action_work + (8 * m + 4) * d
    scaled_bytes = 0
    if affine:
        if operator.reference.representation in ("csr", "csc"):
            nnz = operator._data.nnz
            # Forming A - center*I holds the d-entry identity and its multiple
            # center*I beside the difference. SciPy allocates the difference
            # at nnz + d entries, and its prune step may copy the result once
            # more, so at most 2*nnz + 4*d entries are live. 32 bytes per
            # entry exceed one complex128 value plus a 64-bit index, and
            # 32*(d+1) exceed the pointer arrays of the three matrices.
            scaled_bytes = 32 * (2 * nnz + 4 * d) + 32 * (d + 1)
            # Forming the identity and its multiple visits 2d entries, the
            # difference reads both operands and writes and may copy at most
            # nnz + d entries each, and the division visits each stored entry
            # once, at most 4*(nnz + 2*d) visits. Each of the m applications
            # visits up to d more entries than an action of A.
            work += 4 * (nnz + 2 * d) + m * d
        else:
            # The dense copy of A - center*I: 32 bytes per entry exceed one
            # complex128 value.
            scaled_bytes = 32 * d * d
            # d diagonal subtractions, then one division per entry.
            work += d + d * d
    # 64*d: four complex128 length-d vectors, enough for the supplied
    # reference and v_(k-1), v_k and v_(k+1). 16*m: the 2m float64 moments.
    # action_bytes: the shared matvec envelope of _matvec_requirements.
    return 64 * d + 16 * m + action_bytes + scaled_bytes, work


def chebyshev_moments(
    operator,
    reference,
    *,
    m,
    center=0.0,
    alpha=1.0,
    max_bytes=None,
    max_products=None,
):
    """Evaluate mu_0, ..., mu_(2m-1) classically with the Chebyshev recurrence.

    Only explicit classical execution calls this. Quantum analysis never
    does. The caller chooses this O(m * matvec_work), O(dimension)
    computation and supplies its work cap. The logical byte bound covers the
    recurrence vectors kept at once plus the complete bound of one shared
    operator action (including the Pauli conversion workspace), not a
    cumulative sum of allocations over all m calls or a bound on peak
    resident memory. No quantum access is
    inferred from the classical action.

    The recurrence v_(k+1)=2Kv_k-v_(k-1) gives v_k=T_k(K)|psi>. The product
    identity (Kirby et al., arXiv 2208.00567v4, Eq. (16)) then gives
    mu_2k=2<v_k|v_k>-mu_0 and mu_(2k+1)=2<v_k|v_(k+1)>-mu_1, so m operator
    applications yield all 2m moments.

    Args:
        operator: Matvec access. Pauli access must already be K, and its
            action ignores center and alpha. Dense, CSR or CSC access is the
            original A, and the routine applies K=(A-center*I)/alpha.
        reference: Normalized float64 or complex128 state of the operator
            dimension.
        m: Trial dimension.
        center: Identity shift of the matrix frame.
        alpha: Positive scale of the matrix frame.
        max_bytes: Byte limit for recurrence_requirements, None for the
            physical memory of this computer.
        max_products: Work limit for recurrence_requirements, None for no
            limit.

    Returns:
        Float64 array of the 2m moments, with mu_0=1.
    """
    if type(m) is not int or m < 1:
        raise ValueError("m must be positive")
    dimension = operator.manifest.basis.dimension
    from nwqlib.operators.access import _check_bytes

    affine = "pauli_terms" not in operator.manifest.access
    required_bytes, work = recurrence_requirements(operator, m, affine=affine)
    _check_bytes(required_bytes, max_bytes, "classical Chebyshev moments")
    if exceeds(work, max_products):
        raise ValueError("classical Chebyshev moments exceed max_products")
    if alpha <= 0 or not math.isfinite(alpha) or not math.isfinite(center):
        raise ValueError("recurrence needs a finite positive affine scale")
    if (
        type(reference) is not np.ndarray
        or reference.shape != (dimension,)
        or reference.dtype not in (np.dtype("float64"), np.dtype("complex128"))
    ):
        raise ValueError(
            "reference must be a native float64/complex128 vector of the admitted dimension"
        )
    previous = np.asarray(reference, dtype=complex)
    if not np.all(np.isfinite(previous)):
        raise ValueError("reference must be a finite vector matching operator dimension")
    norm = float(np.vdot(previous, previous).real)
    # 1e-12 admits a supplied normalized vector up to roundoff. It is an input
    # window, not an eigenvalue accuracy (ENGINEERING_CONSTANTS "Explicit
    # recurrence normalization admission").
    if not np.isfinite(norm) or abs(norm - 1.0) > 1e-12:
        raise ValueError("explicit recurrence requires a normalized reference")
    moments = np.zeros(2 * m)
    moments[0] = 1.0
    if affine:
        # Remove center from the stored diagonal before scaling. The product
        # (A/alpha) v rounds its diagonal term at the size |center/alpha|*|v_i|,
        # and subtracting (center/alpha)*v afterwards cannot remove that
        # rounding, so the moments would carry an error that grows with
        # |center|/alpha. In the Gershgorin frame of the caller A_ii - center
        # lies within alpha of zero and rounds once. Scaling once before multiplying
        # also avoids overflow of A@v when K@v is finite. The admitted copy
        # lives only here, and the sparse difference keeps CSR/CSC storage.
        representation = operator.reference.representation
        if representation in ("csr", "csc") and center:
            from scipy.sparse import identity

            scaled = operator._data - center * identity(dimension, format=representation)
        else:
            scaled = operator._data.copy()
            if center:
                scaled[np.diag_indices(dimension)] -= center
        entries = scaled.data if representation in ("csr", "csc") else scaled
        # Sparse scalar division may form 1/alpha first, which overflows for
        # subnormal alpha even though every elementwise quotient is finite.
        entries.real /= alpha
        if np.iscomplexobj(entries):
            entries.imag /= alpha

        def action(vector):
            return scaled @ vector
    else:

        def action(vector):
            return operator.matvec(vector, max_bytes=max_bytes, max_products=max_products)

    current = action(previous)
    moments[1] = float(np.vdot(previous, current).real)
    # At the top of each pass previous=v_(degree-1) and current=v_degree.
    # T_d T_d=(T_2d+T_0)/2 and T_d T_(d+1)=(T_(2d+1)+T_1)/2 give the two moments.
    for degree in range(1, m):
        moments[2 * degree] = 2 * float(np.vdot(current, current).real) - 1.0
        following = action(current)
        following *= 2
        following -= previous
        moments[2 * degree + 1] = 2 * float(np.vdot(current, following).real) - moments[1]
        previous, current = current, following
    return moments
