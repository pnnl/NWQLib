"""Finite binary populations and conditional inference.

A binary population records n0 zero and n1 one outcomes of a +/-1 variable, with sample
mean z=(n0-n1)/n and unbiased sample-mean variance 4*n0*n1/[n^2(n-1)]. The
selectable inferences are:

- ``hoeffding``: radius sqrt(2*log(2/alpha)/n). Hoeffding (1963),
  doi:10.1080/01621459.1963.10500830, Theorem 1,
  Eq. (2.3), p. 15, gives P(mean-mu >= t) <= exp(-2nt^2) for outcomes in
  [0,1]. The map x -> (x+1)/2 takes [-1,1] to [0,1] and halves every
  deviation (the substitution t -> t/(b-a) stated below Eq. (2.4)), so on
  [-1,1] the bound is exp(-nt^2/2). Adding the lower tail as in Eq. (1.4),
  p. 13, and solving 2exp(-nt^2/2)=alpha for t gives the radius.
- ``anytime_hoeffding``: the same radius at alpha_n=alpha/[n(n+1)] for every
  n, a union bound over n because sum_n 1/[n(n+1)]=1 (derived here).
- ``beta``: the conjugate posterior Beta(prior_alpha+n0, prior_beta+n1) for
  p=P(bit=0), mapped to 2p-1, with the equal-tail interval at alpha/2 and
  1-alpha/2. The lower endpoint inverts the regularized incomplete beta
  I_x(a,b) at alpha/2 and the upper endpoint inverts its complement
  1-I_x(a,b) at alpha/2. When a+b exceeds MAX_BETA_SHAPE_TOTAL the interval
  is unavailable, while the posterior mean and variance remain available.

Here alpha=delta/F, with delta the options' failure_probability and F the
number of predeclared binary populations. Each nonzero nonidentity
Pauli label counts once, including labels in the same group. Hoeffding
intervals give simultaneous coverage under their sampling assumptions.
Beta intervals give posterior credibility under their likelihood
assumptions.

These operations use only the supplied counts, which are sufficient statistics.
They never take measurements, infer independence from identifiers, or turn a
statistical model into a total physical guarantee. SciPy is imported only to
compute the scalar Beta quantiles of the ``beta`` method.

References:
    Equation, theorem, section and page numbers in this module refer to the version that
    each entry names first, unless the text names another version.

    Hoeffding, W. (1963). Probability Inequalities for Sums of Bounded Random Variables.
    Journal of the American Statistical Association, 58(301), 13–30.
    doi:10.1080/01621459.1963.10500830
"""

from math import exp, isfinite, log, nextafter, sqrt
from typing import Annotated, Literal

from pydantic import Field, StrictBool, model_validator

from nwqlib.core.records import ContentID, Nonnegative, Rational, Real, Record, Source, Text, storable_integer, _ConstructorDisplay
from nwqlib.operators.access import Count
from ._work import exact


# Largest Beta shape total a+b whose equal-tail interval is published. The
# endpoint error of SciPy's betaincinv and betainccinv grows about in
# proportion to a+b. Against a 50-digit mpmath reference, the sampled
# posteriors stayed below 1e-3 posterior standard deviations up to
# a+b = 5e11 and reached 1.2e-3 at 1e12 (docs/ENGINEERING_CONSTANTS.md,
# "Binary inference representation").
MAX_BETA_SHAPE_TOTAL = 5e11

BINARY_SOURCE = Source(name="binary_inference", version="1",
    domain="supplied +/-1 sufficient counts; conditional statistical models and scalar binary64 evaluation",
    reference="Hoeffding doi:10.1080/01621459.1963.10500830 for [-1,1]; alpha_n=alpha/(n*(n+1)); Beta(alpha+n0,beta+n1)")


class BinaryInferenceOptions(_ConstructorDisplay, Record):
    """Statistical model that turns measured binary counts into estimates and intervals.

    Build it with keyword arguments, for example
    `BinaryInferenceOptions(method="hoeffding", sampling_model="iid_bernoulli")`,
    and pass it as `ExpectationMethod(inference=...)` or to
    `result.analyze(inference=...)`. Every argument is optional, and the
    default returns empirical points without an interval. It applies to
    measured counts, so any other choice needs positive shots. It changes
    neither what is measured nor the physical accuracy, and its intervals
    describe sampling under the stated model only.

    Below, a binary population is the set of zero and one outcomes counted
    for one estimated binary mean
    ([`BinaryPopulation`][nwqlib.evidence.binary.BinaryPopulation]). The
    symbols are:

    - n0 and n1, the numbers of zero and one outcomes of a population, with
      `n = n0 + n1`
    - F, the number of nonzero nonidentity Pauli labels, including
      those that share a measurement setting.
    - delta, which is `failure_probability`. Each interval uses
      `alpha = delta/F`.

    Hoeffding intervals give simultaneous coverage under their sampling
    assumptions. Beta intervals give posterior credibility under their
    likelihood assumptions.

    `method`. The values other than `"point"` and `"hoeffding"` are:

    - `"anytime_hoeffding"` gives the radius of `"hoeffding"` at
      `alpha_n = alpha/(n*(n + 1))` for every n, a union bound over n.
    - `"beta"` gives the posterior `Beta(prior_alpha + n0, prior_beta + n1)`
      of `p = P(bit = 0)`, mapped to `2*p - 1`, with an equal-tail interval
      whose credibility is not frequentist coverage. That interval is
      unavailable when the shape total, the sum of the two posterior shape
      parameters, exceeds `5e11`, and the posterior mean and variance remain
      ([Engineering constants](../../ENGINEERING_CONSTANTS.md#binary-inference-representation)).

    `independent_populations`. What the assumption covers depends on the
    inference:

    - The empirical variance uses joint counts within each measurement
      group and this assumption between groups.
    - A product Beta model requires independence of the binary populations,
      here the individual
      Pauli labels. Each label's marginal posterior mean can be computed
      without that assumption.

    Independence between groups alone does not establish independence of
    labels measured from the same shots. NWQLib does not infer these
    assumptions from the data, and the aggregate Beta variance stays
    unavailable when distinct labels share group shots.

    Attributes:
        method: Default `"point"`, the empirical mean and variance without an
            interval. `"hoeffding"` gives a fixed-time interval of radius
            `sqrt(2*log(2/alpha)/n)` (Hoeffding (1963), Theorem 1, Eq. (2.3),
            p. 15, rescaled to outcomes in [-1, 1] and made two-sided as in
            Eq. (1.4), p. 13). See `method` above.
        failure_probability: Default `0.05`, strictly between 0 and 1. Family
            failure probability delta, divided equally across the F
            predeclared binary populations defined above.
        sampling_model: Default `"unknown"`. Assumed model of the shots, which
            NWQLib does not verify: `"iid_bernoulli"`,
            `"constant_conditional_mean"` or `"unknown"`. `"unknown"` keeps
            the empirical values and gives no interval.
            `"constant_conditional_mean"` does not supply the Beta likelihood.
        independent_populations: Default `False`. `True` asserts the
            independence assumptions of the chosen inference. See
            `independent_populations` above.
        prior_alpha: Default `1.0`, positive. Beta prior shape for
            `p = P(bit = 0)`, added to the zero count n0.
        prior_beta: Default `1.0`, positive. Beta prior shape added to the one
            count n1.

    Raises:
        ValueError: If `method="beta"` is combined with
            `sampling_model="constant_conditional_mean"`, or if a method other
            than `"point"` has a `failure_probability` whose complement
            `1 - failure_probability` is not representable strictly between 0
            and 1.
    """

    method: Literal["point", "hoeffding", "anytime_hoeffding", "beta"] = "point"
    failure_probability: Annotated[Real, Field(gt=0, lt=1)] = 0.05
    sampling_model: Literal["unknown", "iid_bernoulli", "constant_conditional_mean"] = "unknown"
    independent_populations: StrictBool = False
    prior_alpha: Annotated[Real, Field(gt=0)] = 1.0
    prior_beta: Annotated[Real, Field(gt=0)] = 1.0

    @model_validator(mode="after")
    def _model(self):
        if self.method == "beta" and self.sampling_model == "constant_conditional_mean":
            raise ValueError("Beta inference requires an iid Bernoulli likelihood, not only a conditional mean")
        if self.method != "point" and not 0 < 1.0 - self.failure_probability < 1:
            raise ValueError("selected interval probability must be representable strictly between zero and one")
        return self


class BinaryPopulation(Record):
    """A binary population: the counts of zeros and ones of one measured binary mean, with each source of sampled data counted once.

    `BinaryEstimate.population` holds it. A source is one set of sampled
    data. A preparation with a fixed seed reproduces its source each time it
    runs, so a repeated observation of that source is listed in
    `reused_observation_ids` and does not increase the sample size. One
    hardware preparation may supply many fresh sources, and many same-seed
    preparations may supply one source. Equal counts from distinct sources
    remain distinct data, not proof that the samples are independent and
    identically distributed.

    Attributes:
        name: Name of the setting, or `<setting>:<label>` for one label of a
            grouped setting.
        zeros: Number n0 of zero outcomes over the distinct sources.
        ones: Number n1 of one outcomes over the distinct sources.
        source_ids: Content hashes that identify the distinct counted
            sources.
        observation_ids: Content hash of the observation counted for each
            source, in the order of `source_ids`.
        reused_observation_ids: Default `()`. Further observations of the
            same sources, which add no sample size.
        preparation_ids: Default `()`. For each counted source, the content
            hashes of the preparation records that produced it, including
            repeated runs. Supplied data that no quantum preparation produced
            can leave it empty.
    """

    name: Text
    zeros: Count
    ones: Count
    source_ids: tuple[ContentID, ...]
    observation_ids: tuple[ContentID, ...]
    reused_observation_ids: tuple[ContentID, ...] = ()
    preparation_ids: tuple[tuple[ContentID, ...], ...] = ()

    @model_validator(mode="after")
    def _population(self):
        if (len(self.source_ids) != len(self.observation_ids)
                or len(set(self.source_ids)) != len(self.source_ids)
                or len(set(self.observation_ids)) != len(self.observation_ids)
                or len(set(self.reused_observation_ids)) != len(self.reused_observation_ids)
                or set(self.observation_ids) & set(self.reused_observation_ids)
                or (self.zeros + self.ones > 0 and not self.source_ids)):
            raise ValueError("binary populations require distinct actual source/observation identities")
        if self.preparation_ids and (len(self.preparation_ids) != len(self.source_ids)
                or any(len(set(group)) != len(group) for group in self.preparation_ids)):
            raise ValueError("binary source preparation associations must match the counted sources")
        return self


class BinaryInterval(Record):
    """Interval for one binary mean, separate from its empirical variance and its point estimate.

    See `BinaryEstimate.interval`.
    Binary64 evaluation is not a certified numerical enclosure. The fields
    below are read-only.

    Attributes:
        kind: `"fixed_time"` (Hoeffding endpoint coverage),
            `"time_uniform"` (anytime Hoeffding coverage) or `"bayesian"`
            (Beta posterior credibility), from the inference method.
        probability: Family probability `1 - delta`, with `delta` the
            options' `failure_probability`, strictly between 0 and 1.
        status: `"conditional"` with both endpoints, `"unavailable"`, or
            `"empty"` (not missing data) after a justified intersection with
            the physical parameter set.
        lower: Lower endpoint, `None` unless `status` is `"conditional"`.
        upper: Upper endpoint, `None` unless `status` is `"conditional"`.
        reason: Text recorded with the interval, including why it is
            unavailable or empty.
        assumptions: The assumptions the interval depends on.
        family_size: Number F of predeclared binary populations, positive.
            Count every nonzero nonidentity Pauli label, including those
            that share a measurement setting. Each
            interval is evaluated at `alpha = delta/F`. Hoeffding coverage
            and Beta posterior credibility depend on their respective
            sampling and likelihood assumptions.
    """

    kind: Literal["fixed_time", "time_uniform", "bayesian"]
    probability: Annotated[Real, Field(gt=0, lt=1)]
    status: Literal["conditional", "unavailable", "empty"]
    lower: Real | None
    upper: Real | None
    reason: Text
    assumptions: tuple[Text, ...]
    family_size: Annotated[Count, Field(gt=0)]

    @model_validator(mode="after")
    def _bounds(self):
        if self.status == "conditional":
            if self.lower is None or self.upper is None or self.lower > self.upper:
                raise ValueError("available binary interval requires ordered finite endpoints")
        elif self.lower is not None or self.upper is not None:
            raise ValueError("unavailable or empty interval cannot contain numeric endpoints")
        return self


class BinaryEstimate(Record):
    """Quantities derived from the counts of one binary population, with the empirical and posterior roles kept apart.

    `ExpectationStatistics.populations` holds one per measured label or
    setting, as the [Expectation
    guide](../../algorithms/expectation_guide.md) describes. The fields below are
    read-only.

    Attributes:
        population: The counted data: `zeros` (n0) and `ones` (n1) of the
            distinct counted sources, with their identifiers.
        options_id: Content hash of the `BinaryInferenceOptions` used.
        source: The `Source` of the binary inference.
        raw_mean: Sample mean `z = (n0 - n1)/n` in [-1, 1], `None` when
            `n = 0`.
        empirical_variance: Exact rational sample-mean variance
            `4*n0*n1/(n**2*(n - 1))`, `None` for `n <= 1`.
        point: The Beta posterior mean of `2p - 1` for `beta` inference,
            `None` when its assumptions fail, and `raw_mean` otherwise.
        posterior_variance: Beta posterior variance of `2p - 1`, which is
            not a sampling variance.
        interval: The [`BinaryInterval`][nwqlib.evidence.binary.BinaryInterval]
            for the selected inference. Point inference gives `None`. When interval
            inference cannot supply endpoints, the record gives the interval kind
            and explains why the endpoints are missing.
        unavailable: Reasons for quantities that could not be formed.
    """

    population: BinaryPopulation
    options_id: ContentID
    source: Source = BINARY_SOURCE
    raw_mean: Annotated[Real, Field(ge=-1, le=1)] | None
    empirical_variance: Rational | None
    point: Annotated[Real, Field(ge=-1, le=1)] | None
    posterior_variance: Annotated[Nonnegative, Field(le=1)] | None
    interval: BinaryInterval | None
    unavailable: tuple[Text, ...] = ()

    @model_validator(mode="after")
    def _domains(self):
        """Reject recorded values that do not follow from the counts they claim.

        raw_mean must be (n0-n1)/n and exist exactly when n>0.
        empirical_variance must equal 4*n0*n1/[n^2(n-1)] as an exact
        rational, checked by cross-multiplication, and exists only for n>1.
        A conditional interval must lie in [-1,1], the domain of a binary mean.
        """
        n = self.population.zeros + self.population.ones
        if (self.raw_mean is None) != (n == 0):
            raise ValueError("binary sample mean availability differs from its actual population")
        if n and self.raw_mean != (self.population.zeros - self.population.ones) / n:
            raise ValueError("binary sample mean differs from its exact counted population")
        if self.empirical_variance is not None:
            variance = self.empirical_variance
            if (n <= 1 or variance.numerator < 0
                    or variance.numerator * (n * n * (n - 1))
                    != variance.denominator * (4 * self.population.zeros * self.population.ones)):
                raise ValueError("binary empirical variance differs from its counted definition")
        if self.interval is not None and self.interval.status == "conditional" and (
                self.interval.lower < -1 or self.interval.upper > 1):
            raise ValueError("a binary mean parameter lies in [-1,1]")
        return self


def _kind(options):
    """Return the BinaryInterval kind of an interval-producing inference method."""
    return {"hoeffding": "fixed_time", "anytime_hoeffding": "time_uniform", "beta": "bayesian"}[options.method]


def _interval(options, family_size, *, reason, assumptions, bounds=None, empty=False):
    """Build the BinaryInterval of the selected method at family probability 1-delta.

    bounds gives a conditional interval, empty an empty one, and neither an
    unavailable one whose reason explains why.
    """
    probability = 1.0 - options.failure_probability
    return BinaryInterval(kind=_kind(options), probability=probability,
        status="empty" if empty else "conditional" if bounds is not None else "unavailable",
        lower=None if bounds is None else bounds[0], upper=None if bounds is None else bounds[1],
        reason=reason, assumptions=assumptions, family_size=family_size)


def infer_binary(population, *, options, family_size, fixed_time, fixed_time_reason,
                 applicability_reason):
    """Compute the estimate and interval of one finite population from its counts.

    No measurement is taken and no count is recomputed. fixed_time and
    applicability_reason are supplied by the code that ran the measurements
    and are not inferred from the counts or the option labels. A caller who
    supplies them directly is responsible for their validity and origin.

    Every interval uses alpha=delta/F, with delta the options'
    failure_probability and F=family_size. The family consists of the nonzero
    nonidentity Pauli labels. A union bound gives simultaneous coverage for
    the Hoeffding intervals under their sampling assumptions. Beta intervals
    describe posterior credibility under their likelihood assumptions. The ``hoeffding`` and ``anytime_hoeffding``
    radii and the Beta posterior are those of the module docstring.

    Args:
        population: BinaryPopulation with the counts n0 and n1.
        options: BinaryInferenceOptions selecting the method and its
            assumptions.
        family_size: Number F of binary populations sharing delta.
        fixed_time: Whether the data come from one complete, original run of
            the measurements, the assumption of the fixed-time Hoeffding
            interval.
        fixed_time_reason: Why fixed_time holds or fails.
        applicability_reason: Reason the sampling model cannot be applied
            to this population, such as missing preparation records, or None.

    Returns:
        BinaryEstimate with the raw mean (n0-n1)/n, the exact sample-mean
        variance 4*n0*n1/[n^2(n-1)] for n>1, the point (the posterior mean
        for Beta), the Beta posterior variance of 2p-1, the interval, and the
        reasons for any unavailable quantity.
    """
    if type(population) is not BinaryPopulation or type(options) is not BinaryInferenceOptions:
        raise TypeError("binary inference requires concrete population and options records")
    if type(family_size) is not int or family_size < 1:
        raise ValueError("binary inference requires a positive predeclared family size")
    n = population.zeros + population.ones
    mean = point = posterior_variance = variance = interval = None
    unavailable = []
    if n:
        raw = exact(population.zeros - population.ones) / exact(n)
        mean = point = float(raw)
        if n > 1:
            numerator = 4 * population.zeros * population.ones
            denominator = n * n * (n - 1)
            v = exact(numerator) / exact(denominator)
            if storable_integer(v.numerator) and storable_integer(v.denominator):
                variance = Rational(numerator=v.numerator, denominator=v.denominator)
            else:
                unavailable.append("exact sample-mean variance has integers beyond what a saved record holds")
    else:
        unavailable.append("no nonempty observed population")
    if options.method != "point":
        assumptions = (
            "fixed target and the selected sampling model are unverified premises",
            "finite family was declared before observing outcomes; no cross-Plan winner coverage",
            "scalar binary64 interval evaluation is not a certified arithmetic bound",
        )
        reason = applicability_reason
        if not n:
            reason = "no nonempty observed population"
        elif options.sampling_model == "unknown":
            reason = "sampling model is unspecified"
        elif options.method == "hoeffding" and not fixed_time:
            reason = reason or fixed_time_reason
        # alpha=delta/F for delta=failure_probability and F predeclared
        # settings, so all F intervals hold jointly with probability >=1-delta.
        # The exact quotient is rounded once, so a family beyond binary64 gives
        # its subnormal or zero alpha instead of overflowing.
        alpha = float(exact(options.failure_probability) / family_size)
        if alpha == 0:
            reason = "family error probability is unrepresentable in binary64"
        if reason is not None:
            interval = _interval(options, family_size, reason=reason, assumptions=assumptions)
            if options.method == "beta":
                point = None
                unavailable.append("selected posterior point unavailable: " + reason)
        elif options.method == "beta":
            # Conjugate update: prior Beta(prior_alpha, prior_beta) on p=P(bit=0)
            # and n0 zeros, n1 ones give Beta(prior_alpha+n0, prior_beta+n1).
            # Each addition must change both summands in binary64. Otherwise a
            # positive prior or count would silently vanish. The tail must
            # satisfy 0 < alpha/2 < 1-alpha/2 < 1 in binary64, which keeps
            # alpha/2 above 2**-54 (about 5.6e-17). That is the tail range of
            # the endpoint accuracy measurement behind MAX_BETA_SHAPE_TOTAL,
            # whose smallest tail is 6e-17.
            try:
                a, b = options.prior_alpha + population.zeros, options.prior_beta + population.ones
            except OverflowError:
                # A count beyond binary64 cannot enter the posterior shapes.
                a = b = float("inf")
            total = a + b
            tail = alpha / 2
            represented = (isfinite(total) and total > 0 and total != a and total != b and 0 < tail < 1 - tail < 1
                and (not population.zeros or (a != options.prior_alpha and a != float(population.zeros)))
                and (not population.ones or (b != options.prior_beta and b != float(population.ones))))
            if not represented:
                reason = "Beta posterior shapes or tail probabilities cannot keep the selected positive inputs in binary64"
                point = None
                unavailable.append(reason)
                interval = _interval(options, family_size, reason=reason, assumptions=assumptions)
            else:
                bounds = None
                if total <= MAX_BETA_SHAPE_TOTAL:
                    from scipy.special import betainccinv, betaincinv

                    # The upper endpoint solves 1-I_x(a,b) = alpha/2 directly.
                    # Passing 1-alpha/2 to betaincinv would round it to a
                    # multiple of 2**-53, an error of up to 2**-54 in the upper
                    # tail, which doubles a tail just above 2**-54.
                    lo, hi = float(betaincinv(a, b, tail)), float(betainccinv(a, b, tail))
                    if not (isfinite(lo) and isfinite(hi) and 0 <= lo <= hi <= 1):
                        raise ValueError("selected Beta kernel returned invalid posterior endpoints")
                    bounds = (2 * lo - 1, 2 * hi - 1)
                p = a / total
                point = 2 * p - 1
                # Var(2p-1)=4ab/[(a+b)^2 (a+b+1)] under Beta(a, b).
                posterior_variance = 4 * p * (b / total) / (total + 1)
                if not isfinite(posterior_variance) or posterior_variance <= 0:
                    reason = "positive Beta posterior variance is unrepresentable in binary64"
                    point = posterior_variance = None
                    unavailable.append(reason)
                    interval = _interval(options, family_size, reason=reason, assumptions=assumptions)
                elif bounds is None:
                    interval = _interval(options, family_size, assumptions=assumptions,
                        reason=f"Beta shape total a+b exceeds {MAX_BETA_SHAPE_TOTAL:g}, the largest total whose "
                            "quantile endpoints were validated to 1e-3 posterior standard deviations")
                else:
                    interval = _interval(options, family_size,
                        reason="equal-tail Beta posterior in p=P(bit=0), mapped by 2p-1; credibility is not coverage",
                        assumptions=(*assumptions, "iid Bernoulli likelihood and selected positive Beta prior"),
                        bounds=bounds)
        else:
            # On [-1,1], P(abs(z-mu)>=t)<=2exp(-n t^2/2) (Hoeffding 1963,
            # doi:10.1080/01621459.1963.10500830,
            # Theorem 1, Eq. (2.3), p. 15, rescaled as in the module docstring). Setting
            # the right side to alpha gives t=sqrt(2*log(2/alpha)/n). The anytime
            # option uses alpha/[n(n+1)] in place of alpha.
            # log(n)+log(n+1) avoids constructing n*(n+1) in binary64.
            logarithm = log(2.0) - log(alpha)
            if options.method == "anytime_hoeffding":
                logarithm += log(n) + log(n + 1)
            try:
                radius = sqrt(2 * logarithm / n)
            except OverflowError:
                # n beyond binary64: the same radius from logarithms, which accept any integer.
                radius = exp((log(2 * logarithm) - log(n)) / 2)
            lower, upper = max(-1.0, mean - radius), min(1.0, mean + radius)
            if mean - radius == mean or mean + radius == mean:
                # The radius is below the resolution of the mean, or underflows to
                # zero, which no n up to 2**53 reaches. The exact endpoints, with the
                # radius at least the smallest subnormal, are rounded outward so that
                # the interval keeps a positive width.
                bound = exact(max(radius, nextafter(0.0, 1.0)))
                lower = max(-1.0, _float(raw - bound, side="lower"))
                upper = min(1.0, _float(raw + bound, side="upper"))
            interval = _interval(options, family_size, assumptions=assumptions,
                reason=("Hoeffding endpoint for the prescribed complete acquisition; intersection with [-1,1]"
                    if options.method == "hoeffding" else
                    "union bound with alpha_n=alpha/[n(n+1)] at every n; intersection with [-1,1]"),
                bounds=(lower, upper))
    return BinaryEstimate(population=population, options_id=options.content_id,
        raw_mean=mean, empirical_variance=variance, point=point, posterior_variance=posterior_variance,
        interval=interval, unavailable=tuple(unavailable))


def _float(value, *, side=None):
    """Convert an exact scalar to binary64, or return None when it overflows or a nonzero value rounds to zero.

    With ``side="lower"`` or ``side="upper"`` the result is rounded outward
    so that it bounds the exact value. Otherwise it is the nearest binary64
    value.
    """
    try:
        result = float(value)
    except OverflowError:
        return None
    if not isfinite(result) or (result == 0 and value != 0):
        return None
    if side == "lower" and not (exact(result) <= value):
        result = nextafter(result, float("-inf"))
    elif side == "upper" and not (value <= exact(result)):
        result = nextafter(result, float("inf"))
    return result if isfinite(result) else None
