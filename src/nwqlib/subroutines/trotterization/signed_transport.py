"""Signed inter-step transport bound on the global error of an ordered product formula.

For an ordered real Pauli sum H = sum_l c_l P_l, total time t > 0, order p
(1 or a positive even integer) and r repetitions, this module encloses the
spectral norm ||S_p(t/r)**r - exp(-itH)|| of the ideal product formula of
``_schedule``. Unlike the monomial bounds of ``error_budget``, which bound
every step's error and add the bounds, it keeps the sign and orientation of
the one-step error while transporting it across the r steps, so errors of
different steps can cancel. It is an explicit, opt-in computation whose
cost grows with the support of the generated Pauli algebra.

Derivation (NWQLib's, written for this module; the
related two-generator fourth-order result is Xia, Xu and Wang,
arXiv:2611.27359v1, Theorem 3.2 and Prop. 4.1).

1. Global enclosure. With h = t/r, U = exp(-ihH), V = S_p(h) and D = V - U,
   V**r - U**r = sum_{j<r} U**(r-1-j) D V**j. Replacing V**j by U**j costs
   at most j*delta**2 per term with ||D|| <= delta, by unitarity and
   telescoping, in total binom(r, 2)*delta**2. Replacing D by a Pauli
   polynomial F with ||D - F|| <= b costs r*b. With an exactly specified
   B, ||B|| <= 1 and ||U - B|| <= beta, replacing U**k by B**k in
   L_r = sum_{j<r} B**(r-1-j) F B**j costs at most r*(r-1)*beta*f with
   ||F|| <= f. So with R = r*b + binom(r,2)*delta**2 + r*(r-1)*beta*f and
   ||L_r|| in [l, u], the global error lies in [max(0, l - R), min(2, u + R)].
2. Local data. T_{V,d} and T_{U,d} are the degree-d Taylor polynomials of
   s -> S_p(s) and s -> exp(-isH) at h. Every factor is unitary along real
   s, so the integral remainders are at most
   eta_V = (|h|*V_p*lambda)**(d+1)/(d+1)! and
   eta_U = (|h|*lambda)**(d+1)/(d+1)!, with lambda = sum |c_l| and V_p the
   absolute stage duration of one term (error_budget._suzuki_variation_upper).
   Orders through p agree exactly, so F is the sum over degrees p+1..d of
   the coefficient differences times h**j, and b = eta_V + eta_U + rho_D
   with rho_D the radius of the computed coefficients. delta =
   min(2, f + b). B = s*B_0, with B_0 the computed center of T_{U,d}(h),
   e = eta_U + rho_U and a dyadic s <= 1/(1+e), so ||B|| <= 1 and
   beta = 1 - s + s*e.
3. Series. The Strang series is the product of the exponential series of
   its occurrences, exp(-i*w*h*c*P) = sum_j (-i*w*c)**j P**j h**j/j!. At
   even order q > 2 the series of S_q(h) is the product
   S(uh) S(uh) S((1-4u)h) S(uh) S(uh) of the scaled order-(q-2) series,
   u = 1/(4 - 4**(1/(q-1))), so no Suzuki stage is expanded. Products are
   truncated at degree d, which leaves every lower coefficient unchanged.
4. Transport. (B**a, L_a) and (B**c, L_c) compose to
   (B**(a+c), B**a L_c + L_a B**c), so binary composition forms L_r in
   O(log r) products with every signed term kept until the norm is taken.
5. Norms. For a Pauli polynomial Z, Y = (Z^dagger Z)**k with k a power of
   two is positive semidefinite, so its identity coefficient y_I satisfies
   y_I**(1/(2k)) <= ||Z|| <= (sum_g |y_g|)**(1/(2k)), and the upper end
   exceeds ||Z|| by at most a factor S**(1/(4k)) for S labels of Y.

Arithmetic. Pauli labels are (x, z) bit masks with
P(x, z) = i**popcount(x & z) X**x Z**z, so Y = iXZ and
P_a P_c = i**(s_a + s_c - s_(a^c)) (-1)**popcount(z_a & x_c) P_(a^c). The
input coefficients and time are their exact binary64 values. Coefficients
are exact rationals rounded to a fixed number of significant bits, and each
polynomial carries a radius that bounds the coefficient one-norm, hence the
operator norm, of its accumulated difference from the exact quantity. A
product of centers adds ||A||_1 rho_B + rho_A ||B||_1 + rho_A rho_B. The
Suzuki weights are enclosed from integer roots on both sides. Every
returned upper endpoint is rounded up and every lower endpoint down.

Cost. With m nonzero terms of binary rank g, every polynomial has at most
S = 2**g labels, an envelope that the labels reachable by products of the
terms can stay far below. With S the largest support reached, the series
costs O(m d**2 S + p d**2 S**2) coefficient products once, and each count
O(d S + S**2 (log2(1 + r) + log2 k + 1)). Limits are checked on the actual
sparse products rather than on the envelope: before each product its count
of coefficient products, |A| |B|, is checked against what remains of
max_work, and while it forms, its label count is checked against the labels
that max_bytes allows at the live-polynomial estimate below. A stop returns
the work consumed, the largest support reached and the stage that stopped.
Every operation that adds a label to a polynomial (products, sums and the
initial series) checks the label limit before the label enters.
These are operation and support counts, not timings.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import comb, factorial
from typing import TYPE_CHECKING, Any

from nwqlib._limits import ResourceLimitError, exceeds, memory_limit

if TYPE_CHECKING:
    from collections.abc import Iterable

    from qiskit.quantum_info import SparsePauliOp


# Significant bits kept in each real and imaginary coefficient part. The
# relative rounding 2**-160 is far below the remainders of any bound that a
# binary64 budget can decide.
_PRECISION = 160
# Coarse bytes of one stored coefficient: a dictionary slot, the label key
# and two Fractions of about 160-bit numerators and denominators.
_ENTRY_BYTES = 256
# Live polynomials of the largest support in the byte estimate: the two
# series and their difference, d + 1 each, and 12 working polynomials of
# the norm and transport stages.
_LIVE_SERIES, _LIVE_WORKING = 3, 12


@dataclass(frozen=True, kw_only=True)
class SignedTransportBound:
    """Enclosure of the global error of one ordered product formula at one repetition count.

    Attributes:
        formula_order: Order p of the product formula.
        evolution_time: Total time t.
        step_count: Repetitions r.
        status: ``"enclosed"`` when the bounds were computed, or
            ``"resource_limited"`` when a sparse product would exceed
            ``max_work`` or the labels that ``max_bytes`` allows, in which
            case no bound is given, ``reason`` names the limit and
            ``limit_stage`` the stage. For a budget decision, see ``decision``.
        decision: Against ``error_budget`` when one was given:
            ``"sufficient"`` (``decision_upper`` at most the budget), ``"excluded"``
            (lower above it), ``"undetermined"`` (the budget lies between
            them) or ``"resource_limited"``. None without a budget.
        error_budget: The budget compared, or None.
        lower: Lower bound on the spectral-norm error, or None.
        upper: Upper bound on the spectral-norm error, or None.
        linear_lower, linear_upper: Enclosure of ||L_r||, the transported
            signed local error.
        local_remainder: r*b, the local truncation term.
        nonlinear_remainder: binom(r, 2)*delta**2, the two-defect term.
        transport_remainder: r*(r-1)*beta*f, the contraction term.
        taylor_tail: eta_V + eta_U of one step.
        coefficient_radius: rho_D, the arithmetic radius of F.
        unsigned_linear_lower, unsigned_linear_upper: r times the enclosure
            of ||F||, the same local model accumulated without signs.
        unsigned_upper: r*(||F||_up + b), the bound of the step norms
            summed without transport. ||V**r - U**r|| <= r*||D|| <= r*(f + b)
            by the triangle inequality, so it is also an upper bound.
        decision_upper: min(upper, unsigned_upper), the upper end that
            ``decision`` uses.
        decision_upper_source: ``"signed_transport"`` or
            ``"step_norm_sum"``, the bound that gave ``decision_upper``.
            The second is smaller when cancellation is weak, because the
            signed bound adds its two-defect and transport remainders.
        cancellation_proved: True when linear_upper plus the transport
            term is below unsigned_linear_lower, so the transported sum is
            provably shorter than the sum of its step norms.
        limiting_term: The largest of ``"local"``, ``"nonlinear"``,
            ``"transport"`` and ``"enclosure_width"`` (upper - lower of the
            linear term), the term that most widens the enclosure.
        degree: Taylor degree d.
        gram_power: k of the Gram norm estimate.
        precision_bits: Significant bits kept per coefficient part.
        generator_rank: Binary rank g of the term labels; 2**g bounds
            every support.
        max_support: Largest number of Pauli labels held by one polynomial
            in this call up to this record, counted as each label enters a
            product, sum or series and before any cancels, including a
            stopped calculation.
        work: Coefficient products performed for this count, including the
            series when this is the first record of the call. For a stopped
            count it is the work consumed before the stop.
        estimated_bytes: Byte estimate of the live polynomials at
            ``max_support`` labels each, the quantity checked against
            ``max_bytes``.
        limit_stage: For a stopped count, the stage that stopped:
            ``"series"``, ``"local error norm"``, ``"transport"`` or
            ``"transported norm"``. None otherwise, and None for a count not
            attempted after an earlier stop.
        reason: Why the bound is absent, otherwise an empty string.
    """

    formula_order: int
    evolution_time: float
    step_count: int
    status: str
    decision: str | None = None
    error_budget: float | None = None
    lower: float | None = None
    upper: float | None = None
    linear_lower: float | None = None
    linear_upper: float | None = None
    local_remainder: float | None = None
    nonlinear_remainder: float | None = None
    transport_remainder: float | None = None
    taylor_tail: float | None = None
    coefficient_radius: float | None = None
    unsigned_linear_lower: float | None = None
    unsigned_linear_upper: float | None = None
    unsigned_upper: float | None = None
    decision_upper: float | None = None
    decision_upper_source: str | None = None
    cancellation_proved: bool | None = None
    limiting_term: str | None = None
    degree: int = 0
    gram_power: int = 0
    precision_bits: int = _PRECISION
    generator_rank: int = 0
    max_support: int = 0
    work: int = 0
    estimated_bytes: int = 0
    limit_stage: str | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return the fields as a JSON-like dictionary."""
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True, kw_only=True)
class SignedTransportSelection:
    """Decisions over an explicit finite set of repetition counts.

    Attributes:
        bounds: One ``SignedTransportBound`` per tested count, in increasing
            count order, with its ``decision``.
        step_count: The smallest tested count whose decision is
            ``"sufficient"``, or None.
        minimal_over_tested: True when every smaller tested count was
            ``"excluded"``. The tested counts need not be all smaller
            positive integers.
        minimal: True when the tested counts include every positive integer
            below ``step_count`` and all were excluded, so no smaller
            repetition count meets the budget.
        work: Coefficient products of all tested counts and the series.
    """

    bounds: tuple[SignedTransportBound, ...]
    step_count: int | None
    minimal_over_tested: bool
    minimal: bool
    work: int


class _Budget:
    """Coefficient products and labels of the actual sparse products against explicit limits."""

    def __init__(self, max_work, max_labels, max_bytes):
        self.max_work, self.max_labels, self.max_bytes = max_work, max_labels, max_bytes
        self.used = self.support = 0
        self.stage = "series"

    def stop(self, why):
        raise ResourceLimitError(f"{why}, in the {self.stage} stage after {self.used} coefficient products")

    def charge(self, pairs):
        if exceeds(self.used + pairs, self.max_work):
            self.stop(f"the next sparse product needs {pairs} coefficient products, more than the "
                      f"{self.max_work - self.used} left of max_work={self.max_work}")
        self.used += pairs

    def admit(self, terms, unperformed=0):
        """Check before a new label enters ``terms``, and count it in the largest support reached.

        Every operation that can add a label (products, sums and the initial
        series) calls this first, so no map ever holds more than
        ``max_labels`` labels. ``unperformed`` coefficient products charged
        for a stopped product are given back.
        """
        if len(terms) >= self.max_labels:
            self.used -= unperformed
            self.support = max(self.support, len(terms))
            self.stop(f"a polynomial needs more than the {self.max_labels} labels that "
                      f"max_bytes={self.max_bytes} allows")
        self.support = max(self.support, len(terms) + 1)


def _exponent(value: Fraction) -> int:
    """Return e with 2**(e - 1) < |value| < 2**(e + 1) for a nonzero rational."""
    return abs(value.numerator).bit_length() - value.denominator.bit_length()


def _round_to(value: Fraction, shift: int) -> tuple[Fraction, Fraction]:
    """Return the multiple of 2**-shift nearest ``value`` and the absolute rounding error."""
    if not value:
        return value, Fraction(0)
    scaled, divisor = ((value.numerator << shift, value.denominator) if shift >= 0
                       else (value.numerator, value.denominator << -shift))
    quotient, remainder = divmod(scaled, divisor)
    if 2 * remainder >= divisor:
        quotient += 1
    rounded = Fraction(quotient, 1 << shift) if shift >= 0 else Fraction(quotient << -shift)
    return rounded, abs(rounded - value)


def _round_up(value: Fraction, bits: int = 64) -> Fraction:
    """Return the smallest dyadic of at most ``bits`` significant bits that is at least a nonnegative rational."""
    if not value:
        return value
    shift = bits - _exponent(value)
    if shift >= 0:
        return Fraction(-((-value.numerator << shift) // value.denominator), 1 << shift)
    return Fraction((-(-value.numerator // (value.denominator << -shift))) << -shift)


class _Poly:
    """A Pauli polynomial center {(x, z): (re, im)} and a radius bounding its coefficient one-norm distance."""

    __slots__ = ("terms", "radius")

    def __init__(self, terms=None, radius=Fraction(0)):
        self.terms, self.radius = ({} if terms is None else terms), Fraction(radius)

    def norm1(self):
        """Upper bound sum |re| + |im| on the coefficient one-norm of the center."""
        return sum((abs(re) + abs(im) for re, im in self.terms.values()), Fraction(0))

    def rounded(self, bits):
        """Round every coefficient part to a multiple of 2**(e - bits), e the exponent of the one-norm.

        The rounding errors are added to the radius, which is then rounded up
        to 64 significant bits. Every stored number therefore has a width of
        about ``bits`` plus the exponent range of its polynomial, whatever the
        number of preceding products.
        """
        total = self.norm1()
        if not total:
            return _Poly({}, _round_up(self.radius))
        shift = bits - _exponent(total)
        terms, radius = {}, self.radius
        for key, (re, im) in self.terms.items():
            re, error_re = _round_to(re, shift)
            im, error_im = _round_to(im, shift)
            radius += error_re + error_im
            if re or im:
                terms[key] = (re, im)
        return _Poly(terms, _round_up(radius))


_I_POWERS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def _phase(a, c):
    """Return k with P_a P_c = i**k P_(a^c) in the (x, z) convention of the module docstring."""
    (xa, za), (xc, zc) = a, c
    x, z = xa ^ xc, za ^ zc
    return ((xa & za).bit_count() + (xc & zc).bit_count() - (x & z).bit_count()
            + 2 * (za & xc).bit_count()) % 4


def _times_i(re, im, k):
    """Multiply re + i*im by i**k."""
    return ((re, im), (-im, re), (-re, -im), (im, -re))[k]


def _mul(a: _Poly, b: _Poly, budget: _Budget, bits: int) -> _Poly:
    """Return the rounded product of two polynomials with its radius (module docstring)."""
    budget.charge(len(a.terms) * len(b.terms))
    terms: dict = {}
    done = 0
    for ka, (ar, ai) in a.terms.items():
        for kb, (br, bi) in b.terms.items():
            key = (ka[0] ^ kb[0], ka[1] ^ kb[1])
            old = terms.get(key)
            if old is None:
                budget.admit(terms, len(a.terms) * len(b.terms) - done)
            re, im = _times_i(ar * br - ai * bi, ar * bi + ai * br, _phase(ka, kb))
            terms[key] = (re, im) if old is None else (old[0] + re, old[1] + im)
            done += 1
    radius = a.norm1() * b.radius + a.radius * b.norm1() + a.radius * b.radius
    return _Poly(terms, radius).rounded(bits)


def _add(a: _Poly, b: _Poly, budget: _Budget, scale=Fraction(1)) -> _Poly:
    """Return a + scale*b for a rational scale, exactly in the centers."""
    terms = dict(a.terms)
    for key, (re, im) in b.terms.items():
        old = terms.get(key)
        if old is None:
            budget.admit(terms)
            old = (Fraction(0), Fraction(0))
        terms[key] = (old[0] + scale * re, old[1] + scale * im)
    return _Poly({key: value for key, value in terms.items() if value[0] or value[1]},
                 a.radius + abs(scale) * b.radius)


def _scale(a: _Poly, re: Fraction, im: Fraction = Fraction(0)) -> _Poly:
    """Return (re + i*im)*a exactly in the center."""
    return _Poly({key: (re * x - im * y, re * y + im * x) for key, (x, y) in a.terms.items()},
                 (abs(re) + abs(im)) * a.radius)


def _adjoint(a: _Poly) -> _Poly:
    return _Poly({key: (re, -im) for key, (re, im) in a.terms.items()}, a.radius)


def _single(key, value, budget: _Budget) -> _Poly:
    """Return the one-label polynomial value*P_key after checking that one label fits."""
    budget.admit({})
    return _Poly({key: value})


def _identity(budget: _Budget) -> _Poly:
    return _single((0, 0), (Fraction(1), Fraction(0)), budget)


def _series_mul(left, right, budget, bits):
    """Truncated product of two series, lists of degree coefficients of equal length d + 1."""
    degree = len(left) - 1
    out = []
    for k in range(degree + 1):
        total = _Poly()
        for i in range(k + 1):
            if left[i].terms or left[i].radius:
                if right[k - i].terms or right[k - i].radius:
                    total = _add(total, _mul(left[i], right[k - i], budget, bits), budget)
        out.append(total.rounded(bits))
    return out


def _pauli_key(label: str):
    """Return the (x, z) masks of a Qiskit label, character n-1-q describing qubit q."""
    x = z = 0
    for qubit, character in enumerate(reversed(label)):
        if character in "XY":
            x |= 1 << qubit
        if character in "YZ":
            z |= 1 << qubit
    return x, z


def _exponential_series(key, coefficient: Fraction, weight: Fraction, degree, budget):
    """Series of exp(-i*weight*h*c*P): degree j holds (-i*weight*c)**j P**j / j!."""
    series = []
    value = Fraction(1)
    for j in range(degree + 1):
        re, im = _times_i(value, Fraction(0), (3 * j) % 4)
        series.append(_single((0, 0) if j % 2 == 0 else key, (re, im), budget))
        value = value * weight * coefficient / (j + 1)
    return series


def _root_enclosure(order):
    """Return dyadic (u_low, u_high) with u_low <= u_q <= u_high, u_q = 1/(4 - 4**(1/(q-1)))."""
    bits = _PRECISION + 8
    power = order - 1
    target = 4 << (bits * power)
    root = _floor_root(target, power)
    x_low = Fraction(root, 1 << bits)
    x_high = x_low if root**power == target else Fraction(root + 1, 1 << bits)
    return 1 / (4 - x_low), 1 / (4 - x_high)


def _floor_root(value: int, degree: int) -> int:
    """Largest integer whose degree-th power is at most a nonnegative integer."""
    if value < 2:
        return value
    root = 1 << ((value.bit_length() + degree - 1) // degree)
    while True:
        smaller = ((degree - 1) * root + value // root ** (degree - 1)) // degree
        if smaller >= root:
            break
        root = smaller
    while root**degree > value:
        root -= 1
    while (root + 1) ** degree <= value:
        root += 1
    return root


def _scaled_series(series, low: Fraction, high: Fraction, bits):
    """Return the series of X(w*h) for w in [low, high]: degree j times w**j, with |w**j - c**j| in the radius."""
    center = (low + high) / 2
    spread = (high - low) / 2
    out = []
    for j, term in enumerate(series):
        power = center**j
        error = (abs(center) + spread) ** j - abs(center) ** j
        scaled = _scale(term, power)
        scaled.radius += error * (term.norm1() + term.radius)
        out.append(scaled.rounded(bits))
    return out


def _product_formula_series(keys, coefficients, order, degree, budget, bits):
    """Degree-d Taylor coefficients of S_p(h) for the ordered terms (module docstring, item 3)."""
    from ._schedule import occurrence_weights

    base_order = 1 if order == 1 else 2
    series = [_identity(budget)] + [_Poly() for _ in range(degree)]
    for index, weight in occurrence_weights(len(keys), base_order):
        factor = _exponential_series(keys[index], coefficients[index], Fraction(weight), degree, budget)
        # A later occurrence acts after the earlier ones, so it multiplies from the left.
        series = _series_mul(factor, series, budget, bits)
    for level in range(4, order + 1, 2):
        low, high = _root_enclosure(level)
        outer = _scaled_series(series, low, high, bits)
        middle = _scaled_series(series, 1 - 4 * high, 1 - 4 * low, bits)
        product = _series_mul(outer, outer, budget, bits)
        product = _series_mul(product, middle, budget, bits)
        product = _series_mul(product, outer, budget, bits)
        series = _series_mul(product, outer, budget, bits)
    return series


def _exact_series(keys, coefficients, degree, budget, bits):
    """Degree-d Taylor coefficients of exp(-ihH): degree j holds (-iH)**j / j!."""
    generator = _Poly()
    for key, coefficient in zip(keys, coefficients, strict=True):
        old = generator.terms.get(key)
        if old is None:
            budget.admit(generator.terms)
            old = (Fraction(0), Fraction(0))
        generator.terms[key] = (old[0], old[1] - coefficient)
    generator.terms = {key: value for key, value in generator.terms.items() if value[0] or value[1]}
    series = [_identity(budget)]
    for j in range(1, degree + 1):
        series.append(_scale(_mul(series[-1], generator, budget, bits), Fraction(1, j)).rounded(bits))
    return series


def _evaluate(series, h: Fraction, first: int, bits, budget):
    """Return sum_{j >= first} series[j]*h**j with its radius."""
    total = _Poly()
    for j in range(first, len(series)):
        total = _add(total, series[j], budget, h**j)
    return total.rounded(bits)


def _ceil_root(value: Fraction, degree: int) -> Fraction:
    """Dyadic upper bound on value**(1/degree) for a nonnegative rational, about 64 significant bits."""
    if value <= 0:
        return Fraction(0)
    shift = 64 + max(0, (value.denominator.bit_length() - value.numerator.bit_length()) // degree + 1)
    scaled = value * (1 << (shift * degree))
    target = -(-scaled.numerator // scaled.denominator)
    root = _floor_root(target, degree)
    if root**degree < target:
        root += 1
    return Fraction(root, 1 << shift)


def _floor_root_fraction(value: Fraction, degree: int) -> Fraction:
    """Dyadic lower bound on value**(1/degree) for a nonnegative rational."""
    if value <= 0:
        return Fraction(0)
    shift = 64 + max(0, (value.denominator.bit_length() - value.numerator.bit_length()) // degree + 1)
    scaled = value * (1 << (shift * degree))
    return Fraction(_floor_root(scaled.numerator // scaled.denominator, degree), 1 << shift)


def _norm_enclosure(z: _Poly, gram_power: int, budget, bits):
    """Return (lower, upper) on the spectral norm of the center of z by the Gram power (module docstring, item 5)."""
    if not z.terms:
        return Fraction(0), Fraction(0)
    # Exact power-of-two scalings keep every Gram power near one-norm one:
    # ||z|| = 2**e ||z'|| and the computed y times 2**exponent is (z'^dagger z')**power.
    e = _exponent(z.norm1())
    y = _mul(_adjoint(z), z, budget, bits)
    y, exponent = _scale(y, Fraction(2) ** (-2 * e)), 0
    power = 1
    while power < gram_power:
        s = _exponent(y.norm1()) if y.terms else 0
        y, exponent = _scale(y, Fraction(2) ** -s), 2 * (exponent + s)
        y = _mul(y, y, budget, bits)
        power *= 2
    scale = Fraction(2) ** exponent
    identity = y.terms.get((0, 0), (Fraction(0), Fraction(0)))[0]
    upper = _ceil_root((y.norm1() + y.radius) * scale, 2 * power)
    lower = _floor_root_fraction(max(Fraction(0), identity - y.radius) * scale, 2 * power)
    return lower * Fraction(2) ** e, upper * Fraction(2) ** e


def _compose(left, right, budget, bits):
    """(B**a, L_a) with (B**c, L_c) gives (B**(a+c), B**a L_c + L_a B**c)."""
    (power_a, linear_a), (power_c, linear_c) = left, right
    power = _mul(power_a, power_c, budget, bits)
    linear = _add(_mul(power_a, linear_c, budget, bits), _mul(linear_a, power_c, budget, bits), budget).rounded(bits)
    return power, linear


def _transport(b: _Poly, f: _Poly, steps: int, budget, bits):
    """Return L_r = sum_{j<r} B**(r-1-j) F B**j by binary composition (module docstring, item 4)."""
    result = None
    base = (b, f)
    remaining = steps
    while remaining:
        if remaining & 1:
            result = base if result is None else _compose(result, base, budget, bits)
        remaining >>= 1
        if remaining:
            base = _compose(base, base, budget, bits)
    return result[1]


def _rank(keys):
    """Binary rank over GF(2) of the (x, z) masks, the generator rank g with at most 2**g labels."""
    width = max((max(x, z).bit_length() for x, z in keys), default=0)
    basis = []
    for x, z in keys:
        word = (x << width) | z
        for element in basis:
            word = min(word, word ^ element)
        if word:
            basis.append(word)
    return len(basis)


def _upward(value: Fraction) -> float:
    from .error_budget import _upward_float
    return _upward_float(value)


def _downward(value: Fraction) -> float:
    from .error_budget import _downward_float
    return _downward_float(max(value, Fraction(0)))


def _count(value, name):
    """Return a positive repetition count given as an exact integer (Python or NumPy), else raise ValueError."""
    from operator import index
    try:
        count = None if isinstance(value, bool) else index(value)
    except TypeError:
        count = None
    if count is None or count < 1:
        raise ValueError(f"{name} must be positive integers; got {value!r}")
    return count


def _validated(hamiltonian, order, time, degree, gram_power):
    from ._schedule import validate_formula_order
    from .error_budget import _validate_time, _validated_terms
    order = validate_formula_order(order)
    time = _validate_time(time)
    degree = order + 8 if degree is None else _count(degree, "degree")
    if degree < order + 1:
        raise ValueError(f"degree must be at least order + 1 = {order + 1}; got {degree}")
    if gram_power < 1 or gram_power & (gram_power - 1):
        raise ValueError(f"gram_power must be a positive power of two; got {gram_power}")
    terms = [(label, value) for label, value in _validated_terms(hamiltonian) if value]
    return order, time, degree, terms


def _bound_for(steps, *, terms, keys, coefficients, order, time, degree, gram_power, series, budget, bits,
               lam, variation, error_budget):
    """Compute one ``SignedTransportBound`` from the shared series."""
    v_series, u_series = series
    h = Fraction(time) / steps
    start = budget.used
    tail_v = (abs(h) * variation * lam) ** (degree + 1) / factorial(degree + 1)
    tail_u = (abs(h) * lam) ** (degree + 1) / factorial(degree + 1)
    difference = [_add(v, u, budget, Fraction(-1)) for v, u in zip(v_series, u_series, strict=True)]
    f = _evaluate(difference, h, order + 1, bits, budget)
    rho_d = f.radius
    f_center = _Poly(f.terms)
    b = tail_v + tail_u + rho_d
    budget.stage = "local error norm"
    f_low, f_up = _norm_enclosure(f_center, gram_power, budget, bits)
    delta = min(Fraction(2), f_up + b)
    if steps == 1:
        linear, beta = f_center, Fraction(0)
    else:
        b0 = _evaluate(u_series, h, 0, bits, budget)
        e = tail_u + b0.radius
        # The dyadic s = floor(2**bits/(1+e))/2**bits is at most 1/(1+e).
        s = Fraction(int(Fraction(1 << bits) / (1 + e)), 1 << bits)
        beta = 1 - s + s * e
        b_exact = _scale(_Poly(b0.terms), s)
        budget.stage = "transport"
        linear = _transport(b_exact, f_center, steps, budget, bits)
    budget.stage = "transported norm"
    l_low, l_up = _norm_enclosure(_Poly(linear.terms), gram_power, budget, bits)
    l_low, l_up = max(Fraction(0), l_low - linear.radius), l_up + linear.radius
    local = steps * b
    nonlinear = comb(steps, 2) * delta**2
    transport = steps * (steps - 1) * beta * f_up
    remainder = local + nonlinear + transport
    lower = max(Fraction(0), l_low - remainder)
    upper = min(Fraction(2), l_up + remainder)
    terms_by_size = {"local": local, "nonlinear": nonlinear, "transport": transport,
                     "enclosure_width": l_up - l_low}
    unsigned = min(Fraction(2), steps * (f_up + b))
    best, source = (upper, "signed_transport") if upper <= unsigned else (unsigned, "step_norm_sum")
    decision = None
    if error_budget is not None:
        budget_value = Fraction(error_budget)
        decision = ("sufficient" if best <= budget_value else "excluded" if lower > budget_value
                    else "undetermined")
    return SignedTransportBound(
        formula_order=order, evolution_time=time, step_count=steps, status="enclosed", decision=decision,
        error_budget=error_budget, lower=_downward(lower), upper=_upward(upper),
        linear_lower=_downward(l_low), linear_upper=_upward(l_up), local_remainder=_upward(local),
        nonlinear_remainder=_upward(nonlinear), transport_remainder=_upward(transport),
        taylor_tail=_upward(tail_v + tail_u), coefficient_radius=_upward(rho_d),
        unsigned_linear_lower=_downward(steps * f_low), unsigned_linear_upper=_upward(steps * f_up),
        unsigned_upper=_upward(unsigned), decision_upper=_upward(best), decision_upper_source=source,
        cancellation_proved=l_up + transport < steps * f_low,
        limiting_term=max(terms_by_size, key=terms_by_size.get), degree=degree, gram_power=gram_power,
        precision_bits=bits, max_support=budget.support, work=budget.used - start)


def _limited(steps, reason, *, order, time, degree, gram_power, error_budget, work=0, stage=None):
    return SignedTransportBound(formula_order=order, evolution_time=time, step_count=steps,
                                status="resource_limited", decision=None if error_budget is None else
                                "resource_limited", error_budget=error_budget, degree=degree,
                                gram_power=gram_power, work=work, limit_stage=stage, reason=reason)


def _positive_budget(error_budget):
    value = float(error_budget)
    if not 0 < value < float("inf"):
        raise ValueError(f"error budget must be positive and finite; got {error_budget!r}")
    return value


def select_signed_transport_steps(
    hamiltonian: SparsePauliOp,
    *,
    time: float,
    error_budget: float,
    candidates: Iterable[int],
    order: int = 2,
    degree: int | None = None,
    gram_power: int = 128,
    max_work: int | None = None,
    max_bytes: int | None = None,
) -> SignedTransportSelection:
    """Decide an error budget at each of a finite set of repetition counts with the signed transport bound.

    Each candidate count r is decided from the enclosure of
    ``signed_transport_bound``: ``"sufficient"`` when its upper end is at
    most ``error_budget``, ``"excluded"`` when its lower end is above it, and
    ``"undetermined"`` otherwise. A large upper end alone never excludes a
    count. Counts are tested in increasing order and the Taylor series is
    formed once. The limits apply to the cumulative work of the call and
    are checked on every sparse product before it is performed (module
    docstring, Cost). The count during which a limit is reached is
    ``"resource_limited"`` with the work it consumed and the stage, and the
    later counts are ``"resource_limited"`` without being attempted. Neither
    the bound nor the true error need be monotone in r, so every candidate
    is decided separately.

    Args:
        hamiltonian (SparsePauliOp): Ordered real Pauli sum without an
            identity term, as for `select_trotter_step_count`.
        time (float): Positive total time t.
        error_budget (float): Positive spectral-norm budget.
        candidates (Iterable[int]): Positive repetition counts to test, each a Python or
            NumPy integer. A float, bool or nonpositive value raises
            ValueError.
        order (int): Default `2`. 1 or a positive even order.
        degree (int | None): Default `None`, order + 8. Taylor degree d.
        gram_power (int): Default `128`. Power of two k of the Gram
            norm estimate.
        max_work (int | None): Default `None`, no limit. Coefficient
            products of the series and all candidates.
        max_bytes (int | None): Default `None`, the physical memory.
            Limit on the estimated bytes of the live polynomials.

    Returns:
        selection (SignedTransportSelection): Per-count decisions and the
            first sufficient count.
    """
    order, time, degree, terms = _validated(hamiltonian, order, time, degree, gram_power)
    budget_value = _positive_budget(error_budget)
    counts = sorted({_count(steps, "candidates") for steps in candidates})
    if not counts:
        raise ValueError("candidates must name at least one positive integer")
    bounds = _run(terms, order, time, degree, gram_power, counts, max_work, max_bytes, budget_value)
    step_count = next((bound.step_count for bound in bounds if bound.decision == "sufficient"), None)
    earlier = [bound for bound in bounds if step_count is not None and bound.step_count < step_count]
    over_tested = step_count is not None and all(bound.decision == "excluded" for bound in earlier)
    minimal = over_tested and len(earlier) == step_count - 1
    return SignedTransportSelection(bounds=tuple(bounds), step_count=step_count, minimal_over_tested=over_tested,
                                    minimal=minimal, work=sum(bound.work for bound in bounds))


def signed_transport_bound(
    hamiltonian: SparsePauliOp,
    *,
    time: float,
    steps: int,
    order: int = 2,
    error_budget: float | None = None,
    degree: int | None = None,
    gram_power: int = 128,
    max_work: int | None = None,
    max_bytes: int | None = None,
) -> SignedTransportBound:
    """Enclose the global error ||S_p(t/r)**r - exp(-itH)|| of an ordered product formula, keeping signed cancellation.

    The bound transports the signed one-step error of the ideal product of
    `select_trotter_step_count`'s term order across the r steps before
    taking a norm (module docstring). It is an explicit computation whose
    work grows with the Pauli algebra generated by the terms, so `auto`
    selection never uses it. Every sparse product is checked against the
    limits before it is performed (module docstring, Cost). A product that
    would exceed them returns ``status="resource_limited"`` with the limit
    in ``reason``, the stage in ``limit_stage``, and the work and largest
    support consumed up to the stop. The returned record also gives the
    same local model accumulated without signs, for comparison.

    Args:
        hamiltonian (SparsePauliOp): Ordered real Pauli sum without an
            identity term, as for `select_trotter_step_count`.
        time (float): Positive total time t.
        steps (int): Positive repetition count r, a Python or NumPy
            integer.
        order (int): Default `2`. 1 or a positive even order.
        error_budget (float | None): Default `None`. When given, the
            record's ``decision`` compares the enclosure with it.
        degree (int | None): Default `None`, order + 8. Taylor degree d,
            at least order + 1.
        gram_power (int): Default `128`. Power of two k of the Gram norm
            estimate.
        max_work (int | None): Default `None`, no limit. Coefficient
            products.
        max_bytes (int | None): Default `None`, the physical memory.
            Limit on the estimated bytes of the live polynomials.

    Returns:
        bound (SignedTransportBound): The enclosure and its components.
    """
    order, time, degree, terms = _validated(hamiltonian, order, time, degree, gram_power)
    steps = _count(steps, "steps")
    budget_value = None if error_budget is None else _positive_budget(error_budget)
    return _run(terms, order, time, degree, gram_power, [steps], max_work, max_bytes, budget_value)[0]


def _run(terms, order, time, degree, gram_power, counts, max_work, max_bytes, error_budget):
    """Form the series once and bound every count in increasing order, stopping at the first exceeded limit."""
    from .error_budget import _suzuki_variation_upper
    keys = [_pauli_key(label) for label, _ in terms]
    coefficients = [Fraction(value) for _, value in terms]
    label_bytes = (_LIVE_SERIES * (degree + 1) + _LIVE_WORKING) * _ENTRY_BYTES
    budget = _Budget(max_work, memory_limit(max_bytes) // label_bytes, max_bytes)
    bits = _PRECISION
    common = {"order": order, "time": time, "degree": degree, "gram_power": gram_power,
              "error_budget": error_budget}
    stopped = None
    try:
        if not terms:
            series = ([_identity(budget)] + [_Poly() for _ in range(degree)],) * 2
        else:
            series = (_product_formula_series(keys, coefficients, order, degree, budget, bits),
                      _exact_series(keys, coefficients, degree, budget, bits))
    except ResourceLimitError as error:
        stopped = str(error)
    series_used = budget.used
    lam = sum((abs(value) for value in coefficients), Fraction(0))
    variation = _suzuki_variation_upper(order)
    bounds = []
    for steps in counts:
        if stopped is not None:
            if not bounds:
                bound = _limited(steps, stopped, work=0, stage=budget.stage, **common)
            else:
                bound = _limited(steps, f"not attempted after the stop: {stopped}", **common)
        else:
            start = budget.used
            try:
                bound = _bound_for(steps, terms=terms, keys=keys, coefficients=coefficients, series=series,
                                   budget=budget, bits=bits, lam=lam, variation=variation, **common)
            except ResourceLimitError as error:
                stopped = str(error)
                bound = _limited(steps, stopped, work=budget.used - start, stage=budget.stage, **common)
        if not bounds:
            bound = _with(bound, work=bound.work + series_used)
        if bound.limit_stage is not None or bound.status == "enclosed":
            bound = _with(bound, max_support=budget.support)
        bounds.append(_with(bound, generator_rank=_rank(keys), estimated_bytes=bound.max_support * label_bytes))
    return bounds


def _with(bound, **changes):
    from dataclasses import replace
    return replace(bound, **changes)


__all__ = ["SignedTransportBound", "SignedTransportSelection", "select_signed_transport_steps",
           "signed_transport_bound"]
