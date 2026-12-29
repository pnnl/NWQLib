"""Chebyshev moment reconstruction and scientific results.

References:
    Equation, theorem, section and page numbers in this module refer to the version that
    each entry names first, unless the text names another version.

    Hoeffding, W. (1963). Probability Inequalities for Sums of Bounded Random Variables.
    Journal of the American Statistical Association, 58(301), 13–30.
    doi:10.1080/01621459.1963.10500830

    Oumarou, O., Ollitrault, P. J., Polla, S., & Gogolin, C. (2026). Optimizing and
    Comparing Quantum Resources of Statistical Phase Estimation and Krylov Subspace
    Diagonalization. arXiv:2603.15552v1
"""

from typing import Annotated, Literal
from pydantic import Field
from nwqlib.core.analysis import Result
from nwqlib.core.planning import Plan
from nwqlib.core.records import ContentID, InputRef, Nonnegative, PositiveInt, Real, Record, StrictInteger, Text
from nwqlib.problems.inputs import PhysicalScale


class MomentSetting(Record):
    """Degree, Experiment and trajectory point of one signed-parity or positive-reflection readout.

    Degree k is read after walk_steps=floor(k/2) walk steps (Kirby et al.,
    arXiv 2208.00567v4, Eq. (24)). readout is ``reflection`` for even k,
    ``select`` for odd k and ``classical`` for the classical recurrence.
    qubits are the wires the readout uses, and histogram_width is the
    allowed bit width of a returned outcome key.

    Exact-probability settings share one simulated trajectory. Every exact
    setting names the one trajectory experiment and its own probability
    observation point, which reads the walk state after walk_steps steps
    through the even or odd view. Its qubits are the point's marginal and
    histogram_width their
    number. A sampled setting names its own experiment and no point, and its
    histogram_width is the full index and system width of a count outcome.
    Classical settings name their classical scalar and no point.

    Attributes:
        degree: Moment degree k.
        experiment: Experiment that obtains the degree.
        point: Trajectory point ID of an exact setting, None for sampled and classical settings.
        walk_steps: floor(k/2).
        readout: ``reflection``, ``select`` or ``classical``.
        qubits: Wires the readout reads.
        histogram_width: Allowed bit width of a returned outcome key.
    """

    degree: PositiveInt
    experiment: Text
    point: Text | None = None
    walk_steps: int
    readout: Literal["select", "reflection", "classical"]
    qubits: tuple[int, ...]
    histogram_width: int


class LanczosReconstruction(Record):
    """Everything analysis needs to turn moments into physical Ritz values.

    The packed Pauli table of the Plan's operator fixes the nonidentity term
    order. Center and alpha define H = center I + alpha K. Analysis derives
    each used SELECT address's coefficient sign and system-support mask from
    that table. Matrix-input plans use their recorded affine frame without a
    Pauli readout table. Moments known algebraically are independent of the
    settings of the other degrees.

    A normalized Ritz value x maps to the physical value center+alpha*x.
    Padding contributes zero without postselection. The readout table is
    readout.LanczosReadout, derived from the table that operator names.

    Attributes:
        schema_version: Version of this record layout.
        center: Identity shift of the frame, in the operator's units.
        alpha: Scale of the frame, in the operator's units. Zero marks a scalar operator.
        krylov_dimension: Trial dimension m.
        num_system_qubits: System qubits n.
        num_index_qubits: SELECT index qubits, zero for at most one term.
        known: (degree, value) pairs of algebraically known moments, always including mu_0=1.
        settings: One MomentSetting per requested degree not known algebraically, in ascending degree. Exact settings share one simulated trajectory and name their probability observation points.
        subspace: Content hash of the ChebyshevSubspace that planning chose.
        physical_scale: Scale of the supplied reference state before normalization.
        operator: Identifier of the operator access whose moments are read. For Pauli input it names the packed Pauli table that fixes the SELECT address order.
        spectral_lower: Lower enclosure endpoint, center-alpha up to outward rounding, not a computed eigenvalue.
        spectral_upper: Upper enclosure endpoint, center+alpha up to outward rounding, not a computed eigenvalue.
        enclosure_source: ``pauli_l1`` for the centered coefficient L1 norm or ``gershgorin`` for Gershgorin row intervals, or the equal column intervals of Hermitian CSC storage.
    """

    schema_version: Literal[4] = 4
    center: Real
    alpha: Real
    krylov_dimension: PositiveInt
    num_system_qubits: int
    num_index_qubits: int
    known: tuple[tuple[int, Real], ...]
    settings: tuple[MomentSetting, ...]
    subspace: InputRef
    physical_scale: PhysicalScale
    operator: InputRef | None = None
    spectral_lower: Real | None = None
    spectral_upper: Real | None = None
    enclosure_source: Literal["pauli_l1", "gershgorin"] = "pauli_l1"

    @property
    def known_moments(self):
        """Known moments as a dict from degree to value."""
        return dict(self.known)

    @property
    def moment_indices(self):
        """Requested degrees not known algebraically, in ascending order, aligned with settings."""
        return tuple(setting.degree for setting in self.settings)


class MomentStatistics(Record):
    """Sample mean and second moment of one obtained Chebyshev moment, with its shots.

    `LanczosResult.statistics` pairs each obtained degree with one. The
    property `variance` estimates the variance of the mean as
    `(second_moment - mean**2)/(shots - 1)`. This estimate is unbiased for
    independent, identically distributed shots when the number and choice
    of shots are independent of their outcomes. It is `None` without shots
    or for one shot. The fields below are read-only.

    Attributes:
        mean: Mean of the per-shot values of the moment.
        second_moment: Mean of their squares.
        shots: Number of sampled shots behind the mean, or `None` when the
            moment is computed without shot sampling, from exact readout or
            classical execution.
    """

    mean: Real
    second_moment: Real
    shots: PositiveInt | None

    @property
    def variance(self):
        if self.shots is None:
            return None
        return (self.second_moment - self.mean**2) / (self.shots - 1) if self.shots > 1 else None


Shots = Annotated[StrictInteger, Field(ge=0)]


class SensitivityAllocation(Record):
    """The shots of each measured moment in the pilot and the main stage of a `SensitivitySampling` Run.

    `LanczosResult.shot_allocation` holds it. The Run decides the main-stage
    shots once, after the last pilot setting returns and before the first
    main-stage setting is prepared, and saves the decision. Analysis,
    `result.analyze(...)` at another cutoff, `load_result` and a Run that
    `load_run` reopens read that decision as it was made. They read no
    pilot data, solve no pilot pencil and choose no shot again.

    The four arrays of requested and returned shots follow `degrees` and
    cover only the measurements that `SensitivitySampling` requested.
    The main-stage request of degree i is the
    proposal in proportion to `weights`, or the uniform split when
    `fallback_reason` is set, with the floor `floors[i]` set aside first
    whenever the proposal falls below it ([Allocation rule and its
    limits](../../algorithms/lanczos_guide.md#allocation-rule-and-its-limits)).
    The fields below are read-only.

    Attributes:
        degrees: The measured moment degrees, in increasing order. Empty
            when every moment is known and nothing is measured.
        pilot_requested: Shots requested for each degree in the pilot
            stage, the uniform split of the pilot budget.
        pilot_returned: Shots returned for each pilot request.
        main_requested: Shots requested for each degree in the main stage.
        main_returned: Shots returned for each main request. `None` in an
            analysis made before the main stage reports its returns.
        additional: Totals of the further main-stage measurements of a
            degree that an analysis uses beside its allocated one, as
            `("main", degree, requested, returned)` rows. Their shots are in
            `LanczosResult.statistics`. Empty for the Result of the Run's
            own measurements.
        floors: The main-stage floor of each degree,
            `min(max(2, r), 2 + (U - 2)//2)` for the pilot return r and the
            uniform main-stage share U.
        binding: Number of degrees whose weighted proposal fell below its
            floor. It counts floors that changed the proposal, and does not
            show whether the main stage ended uniform.
        weights: The weight `|g_k| sqrt(v_k)` of each degree from the pilot,
            with g_k the derivative of the lowest Ritz value with respect to
            moment k and v_k its per-shot pilot variance, in the energy unit
            of the Problem. Empty when `fallback_reason` is set.
        fallback_reason: Why the main stage starts from the uniform split
            instead of the weights, as a code, or None. Examples are
            `"unavailable_or_nonpositive_empirical_setting_variance"`, as for
            a degree with one pilot shot, and `"pilot_overlap_rank_unstable"`.
    """

    degrees: tuple[PositiveInt, ...]
    pilot_requested: tuple[PositiveInt, ...]
    pilot_returned: tuple[Shots, ...]
    main_requested: tuple[PositiveInt, ...]
    main_returned: tuple[Shots, ...] | None
    additional: tuple[tuple[Literal["main"], PositiveInt, PositiveInt, Shots], ...] = ()
    floors: tuple[PositiveInt, ...]
    binding: Shots
    weights: tuple[Nonnegative, ...] = ()
    fallback_reason: Text | None = None

    def _summary(self):
        """Return the lines that `print(result)` shows for this allocation."""
        if not self.degrees:
            return ("Shot allocation: none, because every moment is known and nothing is measured",)

        def shots(values):
            return ", ".join(map(str, values))

        if self.fallback_reason is not None:
            rule = f"uniform main stage ({self.fallback_reason})"
        else:
            total = sum(self.weights)
            rule = "main stage by pilot weight shares " + ", ".join(format(weight / total, ".3g")
                                                                    for weight in self.weights)
        main = "returns pending" if self.main_returned is None else f"{shots(self.main_returned)} returned"
        lines = [f"Shot allocation for degrees {shots(self.degrees)}: pilot {shots(self.pilot_requested)} requested, "
                 f"{shots(self.pilot_returned)} returned. Main {shots(self.main_requested)} requested, {main}",
                 f"{rule[0].upper() + rule[1:]}, floors {shots(self.floors)}, {self.binding} binding"]
        lines.extend(f"Additional {stage} shots at degree {degree}: {requested} requested, {returned} returned"
                     for stage, degree, requested, returned in self.additional)
        return lines


class LanczosResult(Result):
    """Projected estimate of the smallest eigenvalue from a `Lanczos` run.

    [`solve`][nwqlib.scientist.solve] returns it for a `Lanczos` method, and
    `load_result` reopens a saved one. The fields below are read-only. The
    fields of [`Result`][nwqlib.core.analysis.Result] are present too.

    The answer is `eigenvalue`, the lowest physical Ritz value
    `center + alpha*x`, in the unit of the `Eigenproblem`. Here `center` and
    `alpha` shift and scale `A` so that `(A - center*I) / alpha` has its
    spectrum in [-1, 1] (Oumarou et al. (2026), Section 2,
    Eqs. (1) and (4)), and x is the lowest Ritz value of that rescaled
    operator. `eigenvalue` is `None` when no Ritz value is available, and
    `failure` then gives the reason.

    The value is a projected estimate with unresolved error sources, and it
    does not establish the smallest full-space eigenvalue.

    `print(result)` shows the value with its cutoff and rank notes, and
    under `SensitivitySampling` the shots of each stage (`shot_allocation`).
    `result.analyze(...)` recomputes it from the same moments with other
    values of `overlap_cutoff`, `cutoff_policy`, `noise_multiplier` and
    `overlap_fail_prob`.

    `result.plan.reconstruction` records `center`, `alpha` and the trial
    dimension m as `krylov_dimension`, so `overlap` and `hamiltonian` are m
    by m, in raw Chebyshev coordinates of the trial basis rather than the
    full Hilbert space. Missing moments are `None`. Moments shared by several
    pencil entries make those entries correlated, and `moment_variances` are
    empirical values, not confidence bounds.

    `projected_backward_error`. FixedGCIM and ADAPT state their backward
    errors on the physical pencil (H, S) instead of the normalized pencil
    (K_proj, S), so the two values are not comparable. Adding `c_I I` to a
    Pauli input, or scaling it by a positive factor, leaves K_proj and this
    value unchanged in exact arithmetic.

    For a matrix input the Gershgorin enclosure that sets center and alpha
    is widened by a roundoff allowance proportional to `|center|`, so an
    offset `c_I` changes alpha and `projected_backward_error` by a relative
    amount of order `eps |c_I| / alpha`.

    `cutoff_source`. The codes name the rule that set the cutoff:

    - `"user_fixed"`, the `overlap_cutoff` that the caller set.
    - `"deterministic_default"`, the numerical floor for exact moments.
    - `"empirical_gram_rms"`, the empirical policy.
    - `"hoeffding_gram_bound"`, the confidence policy.
    - `"scalar_operator"`, an operator that is a multiple of the identity
      and needs no solve.
    - `"not_evaluated"`, missing moments.
    - `"unavailable_empirical_variance"`, no cutoff, because the empirical
      policy lacked the variances it needs.
    - `"unavailable_sampling_population"`, no cutoff, because the confidence
      policy lacked the shot counts it needs.

    `gram_sampling_bound`. With probability at least `1 - delta`, where
    delta is `analysis_failure_probability`, the field value `m*e` bounds
    the spectral norm of the Gram sampling error, provided the shots are
    independent outcomes in [-1, 1] and the measurements are unbiased.
    Conditional on any pilot, the tables selected and the number of shots
    received must be independent of the main outcomes. The bound follows
    from Hoeffding's inequality
    (Hoeffding (1963), Theorem 2, Eq. (2.6), p. 16, made two-sided as in
    Eq. (1.4), p. 13, with a union bound over the r sampled moments).
    [Proposition 12](../../mathematics.md#r12) derives
    `||Delta S||_2 <= ||Delta S||_F <= m*e` from the moment errors.

    Attributes:
        eigenvalue: Lowest physical Ritz value `center + alpha*x` of the
            pencil after the Gram eigenvalues at or below `cutoff` are
            discarded, or `None` when unavailable.
        eigenvalues: Physical Ritz values of the kept pencil in ascending order.
        coefficients: S-normalized lowest Ritz vector in raw Chebyshev coordinates.
        moments: `mu_0` to `mu_(2m-1)`, with `mu_k = <psi|T_k(K)|psi>` for the
            normalized initial state, used by the analysis, `None` where
            missing.
        moment_variances: Empirical sample-mean variance per moment, 0 for
            known moments and `None` when unavailable.
        hamiltonian: Physical projected matrix `center*S + alpha*K_proj`,
            where
            `K_proj_ij = (mu_(i+j+1) + mu_|i+j-1| + mu_|i-j+1| + mu_|i-j-1|)/4`
            is K projected onto the trial space, or `None` when not
            representable.
        overlap: Raw Chebyshev Gram matrix `S_ij = (mu_(i+j) + mu_|i-j|)/2`.
            Its diagonal need not equal one.
        kept_rank: Number of kept directions, the overlap eigenvalues above
            the cutoff.
        projected_backward_error: Dimensionless backward error
            `||K_proj c - x S c|| / ((||K_proj||_F + |x| ||S||_F) ||c||)` of
            the lowest pair (x, c) of the normalized pencil (K_proj, S) that
            the solve uses, with `K_proj = (H - center S) / alpha` and
            `x = (E - center) / alpha`. See `projected_backward_error`
            above.
        overlap_normalization_error: Defect in `c^dagger S c = 1` for the returned coefficients.
        overlap_spectrum: Eigenvalues of S before thresholding.
        cutoff: Overlap-eigenvalue cutoff that the analysis applied.
        cutoff_source: Rule that set the cutoff, as a code. See
            `cutoff_source` above.
        gram_sampling_bound: `m*e` with `e = sqrt(2*log(2*r/delta)/n_min)`,
            where m is `krylov_dimension`, r counts the sampled moments that
            enter S, n_min is the smallest of their shot counts and delta is
            `analysis_failure_probability`. It is independent of the cutoff
            policy. It does not bound the error of `eigenvalue`. See
            `gram_sampling_bound` above.
        empirical_gram_noise_frobenius_rms: Estimate, from sample variances,
            of the root-mean-square Frobenius norm of the same Gram sampling
            error, without a coverage claim. It does not bound the error of
            `eigenvalue`.
        failure: Reason no Ritz value is available, or None.
        missing: Moment degrees without data.
        statistics: Pooled per-degree moment statistics that entered the analysis.
        physical_scale: Physical scale of the supplied reference state.
        subspace: Reference, by content hash, to the Chebyshev trial subspace that the Plan chose.
        selected_construction_ids: Content hash of the circuit construction behind each entry of `contribution_ids`, in the same order.
        analysis_cutoff: Cutoff requested for this analysis, or None for the default rule.
        analysis_cutoff_policy: Empirical or confidence policy requested for this analysis.
        analysis_noise_multiplier: Empirical-noise multiplier used by this analysis.
        analysis_failure_probability: Tail probability used for this analysis's Gram sampling bound.
        target_identification: Statement that the value is a projected estimate, not an identified ground state.
        shot_allocation: Default `None`. Under `SensitivitySampling`, the
            pilot and main-stage shots of each measured degree, with
            additional measurements listed separately ([`SensitivityAllocation`][nwqlib.algorithms.lanczos.records.SensitivityAllocation]).
            None without `SensitivitySampling` and when the moments are
            analyzed without the Run's saved iteration state.
        schema_version: Format version of the record, 5.
    """

    schema_version: Literal[5] = 5
    eigenvalue: Real | None
    eigenvalues: tuple[Real, ...] | None
    coefficients: tuple[Real, ...] | None
    moments: tuple[Real | None, ...]
    moment_variances: tuple[Real | None, ...]
    hamiltonian: tuple[tuple[Real, ...], ...] | None
    overlap: tuple[tuple[Real, ...], ...] | None
    kept_rank: int | None
    projected_backward_error: Nonnegative | None
    overlap_normalization_error: Nonnegative | None
    overlap_spectrum: tuple[Real, ...] | None
    cutoff: Annotated[Real, Field(gt=0)] | None
    cutoff_source: Literal[
        "scalar_operator",
        "not_evaluated",
        "user_fixed",
        "deterministic_default",
        "hoeffding_gram_bound",
        "unavailable_sampling_population",
        "empirical_gram_rms",
        "unavailable_empirical_variance",
    ]
    gram_sampling_bound: Nonnegative | None = None
    empirical_gram_noise_frobenius_rms: Nonnegative | None = None
    failure: Text | None
    missing: tuple[int, ...]
    statistics: tuple[tuple[int, MomentStatistics], ...]
    physical_scale: PhysicalScale
    subspace: InputRef
    selected_construction_ids: tuple[ContentID, ...]

    def projected_diagnostics(self):
        """Return the saved Gram matrix and solve diagnostics for projected checks.

        It reads the Result's fields and runs no reconstruction or solve.
        `result.verify(checks=ProjectedVerificationOptions(...))` uses it.

        Returns:
            diagnostics (ProjectedDiagnostics): Its `overlap`, `spectrum`,
                `normalization` and `backward_error` are this Result's
                `overlap`, `overlap_spectrum`, `overlap_normalization_error`
                and `projected_backward_error`, in raw Chebyshev coordinates.
        """
        from nwqlib.evidence.verification import ProjectedDiagnostics

        return ProjectedDiagnostics(
            self.overlap,
            self.overlap_spectrum,
            self.overlap_normalization_error,
            self.projected_backward_error,
        )

    analysis_cutoff: Annotated[Real, Field(gt=0)] | None = None
    analysis_cutoff_policy: Literal["empirical", "confidence"] = "empirical"
    analysis_noise_multiplier: Annotated[Real, Field(gt=0)] = 1.0
    analysis_failure_probability: Annotated[Real, Field(gt=0, lt=1)] = 0.05
    target_identification: Text = (
        "projected Ritz estimate; smallest full-space eigenvalue not established"
    )
    shot_allocation: SensitivityAllocation | None = None

    def _has_estimate(self):
        return self.eigenvalue is not None

    def _summary_lines(self):
        """Return the printed summary: the Ritz value, its scope, cutoff and rank notes, and the shot allocation."""
        lines = [
            f"Ritz eigenvalue: {self._scalar_text(self.eigenvalue)}{self._unit_text()}",
            self.target_identification,
        ]
        if self.missing:
            lines.append(f"Partial data: {len(self.missing)} missing moments")
        if self.failure:
            lines.append("Analysis unavailable: " + self.failure)
        if self.cutoff_source == "empirical_gram_rms":
            lines.append("Exploratory Gram noise cutoff. No sampling-confidence or Ritz-energy guarantee.")
        if self.gram_sampling_bound is not None:
            lines.append(f"Conditional Gram sampling bound: {self._scalar_text(self.gram_sampling_bound)} "
                         f"at failure probability {self.analysis_failure_probability:g}")
        # Only a solve applies the cutoff: missing moments, a scalar operator and an unavailable
        # policy leave no overlap spectrum, and a failed solve records its failure instead.
        if not self.failure and self.cutoff is not None and self.kept_rank is not None and self.overlap_spectrum is not None:
            lines.append(f"Overlap cutoff {self._scalar_text(self.cutoff)} ({self.cutoff_source}): Gram rank "
                         f"{self.kept_rank}/{len(self.overlap_spectrum)}")
        if self.shot_allocation is not None:
            lines.extend(self.shot_allocation._summary())
        return lines

    def validate_plan(self, plan):
        """Check that a saved or reloaded Result agrees with its Plan, without a solve.

        The Result must name the Plan's construction and subspace. For a
        nonscalar operator its moments and variances must equal those rebuilt
        from its recorded statistics and the Plan's known moments. Missing
        degrees must be exactly those without data. The eigenvalue must be
        the first recorded Ritz value, and no Ritz value may exist with
        missing moments. The cutoff source, cutoff, Gram bound and empirical
        RMS must equal what reconstruct would choose on the same branch, that
        is, for the scalar operator, for missing data, or by a recomputation
        from the recorded shot counts and variances in O(m) scalar work. No Gram
        matrix, eigensolve or state application is repeated. Raises
        ValueError on the first disagreement.
        """
        from .numerical import _moment_payload, _resolve_overlap_cutoff
        import numpy as np

        self._validate_common_plan(plan, Plan)
        rec = plan.reconstruction
        if self.construction_id != plan.construction.content_id or self.subspace != rec.subspace:
            raise ValueError(
                "Lanczos result differs from its actual selected construction/subspace"
            )
        m = rec.krylov_dimension
        statistics = dict(self.statistics)
        if len(statistics) != len(self.statistics):
            raise ValueError("Lanczos statistics repeat a moment degree")
        moments, variances = _moment_payload(rec, statistics)
        if rec.alpha != 0 and (self.moments != moments or self.moment_variances != variances):
            raise ValueError("Lanczos moments differ from their stored scalar populations")
        if len(self.moments) != 2 * m or self.missing != tuple(
            i for i, v in enumerate(self.moments) if v is None
        ):
            raise ValueError("Lanczos result differs from its original moment population")
        if self.eigenvalue is not None and (
            not self.eigenvalues or self.eigenvalue != self.eigenvalues[0]
        ):
            raise ValueError("eigenvalue differs from the reconstructed Ritz spectrum")
        if rec.alpha and self.missing and self.eigenvalue is not None:
            raise ValueError("missing moments cannot produce a Ritz estimate")
        # Follow reconstruct's branch order using this analysis's requested
        # cutoff. A later explicit analyze(overlap_cutoff=...) is lawful.
        if rec.alpha == 0:
            if self.eigenvalue != rec.center:
                raise ValueError("Lanczos identity eigenvalue differs from its exact constant")
            source, cutoff = "scalar_operator", self.analysis_cutoff
        elif self.missing:
            source, cutoff = "not_evaluated", self.analysis_cutoff
        else:
            # Recompute O(m) scalar evidence from its actual stored populations.
            # No Gram matrix, eigensolve or state application is repeated.
            from nwqlib.algorithms._eigen_support import sampled_counts

            sampled = sampled_counts(plan)
            known = rec.known_moments
            cutoff, evidence = _resolve_overlap_cutoff(self.analysis_cutoff, m, sampled=sampled,
                variances=np.array([np.nan if v is None else v for v in variances]) if sampled else None,
                moment_shots=[0 if k in known else statistics[k].shots for k in range(2*m)],
                failure_probability=self.analysis_failure_probability, policy=self.analysis_cutoff_policy,
                noise_multiplier=self.analysis_noise_multiplier)
            source = evidence["source"]
            if (self.gram_sampling_bound != evidence["gram_sampling_bound"]
                    or self.empirical_gram_noise_frobenius_rms != evidence["empirical_gram_noise_frobenius_rms"]):
                raise ValueError("Lanczos Gram noise evidence differs from its stored populations")
            if cutoff is None and not self.failure:
                raise ValueError("unavailable sampling cutoff requires an unavailable failed solve")
        if self.cutoff_source != source or self.cutoff != cutoff:
            raise ValueError("Lanczos cutoff/source differs from its actual analysis branch")
        if (rec.alpha == 0 or self.missing) and (
            self.gram_sampling_bound is not None or self.empirical_gram_noise_frobenius_rms is not None
        ):
            raise ValueError("unevaluated Gram noise cannot supply sampling evidence")
        allocation = self.shot_allocation
        if allocation is not None:
            sampling, degrees = plan.method.sampling, rec.moment_indices
            sizes = {len(getattr(allocation, name)) for name in (
                "pilot_requested", "pilot_returned", "main_requested", "floors")}
            extra = {d: received for _, d, _, received in allocation.additional}
            known = set(degrees)
            if (sampling is None or allocation.degrees != degrees or sizes != {len(degrees)}
                    or len(extra) != len(allocation.additional) or not extra.keys() <= known
                    or degrees and sum(allocation.pilot_requested) + sum(allocation.main_requested)
                    != sampling.total_shots
                    or allocation.main_returned is not None and allocation.main_returned != tuple(
                        (statistics[d].shots if d in statistics else 0) - extra.get(d, 0)
                        for d in degrees)):
                raise ValueError("Lanczos shot allocation belongs to another Plan or to other main-stage data")

    def energy_endpoint(self):
        """Return this Result's EnergyEndpoint for verify_energy_shift.

        The endpoint carries the Ritz value, the content hashes of the original
        operator and of the reference preparation, the Chebyshev subspace rule
        and Krylov dimension, and the entries of the original operator: its
        Pauli terms, or its matrix entries in its own dimension, also when
        quantum execution measured a padded Pauli form of a matrix.
        verify_energy_shift uses them to establish A_target-A_baseline=shift*I,
        unless that relation is asserted, before it compares two such values.
        """
        from nwqlib.evidence.energy_shift import EnergyEndpoint, _operator_table

        plan = self.plan
        operator = plan.problem.A
        reference = plan.method.initial_state
        if reference is None:
            reference = plan._native["reference"]
            if reference.basis.dimension != plan.problem.dimension:
                # draw_padded_state draws and normalizes only the original coordinates.
                from nwqlib.problems import ingest_vector
                reference = ingest_vector(reference.physical_vector()[:plan.problem.dimension],
                                          max_bytes=plan.method.max_bytes)
        return EnergyEndpoint(
            plan_id=self.plan_id,
            result_id=self.content_id,
            construction_id=self.construction_id,
            operator_id=plan.problem.A.reference.identity,
            basis=plan.problem.basis,
            unit=plan.output.frame(plan.problem).unit,
            preparations=(reference.preparation.content_id,),
            subspace_rule="chebyshev",
            order=plan.reconstruction.krylov_dimension,
            sector=plan.problem.sector,
            frame=plan.output.frame(plan.problem),
            **_operator_table(operator, max_bytes=plan.method.max_bytes),
            value=self.eigenvalue,
            analyzer=None if self.origin is None else self.origin.analyzer,
        )
