"""Kernel-reflection polynomial of the Dalzell kernel shortcut for quantum linear systems.

The polynomial follows Dalzell (2024). Equation and page numbers refer to
arXiv version 2 of that work. The circuit of
[`QLS`][nwqlib.algorithms.qls.method.QLS] and its classical numerical model
use this polynomial.

Algorithm 1 (p. 5) applies kernel reflection (KR) to ``|e_n>`` through
quantum singular value transformation (QSVT) on the augmented matrix
``G_t`` of Eq. (11). KR uses the even degree-``2 ell`` polynomial ``K`` of
App. B.3, Eq. (62), built from the filter ``F`` of App. B.2,
Eq. (52), with ``Delta = 1/kappa`` and ``ell`` from Eq. (6).

Lemma 3 gives ``K(0) = 1`` and ``|K| <= 1`` on ``[-1, 1]``, and p. 4
states ``-1 <= K(x) <= -1 + 4 eta/(1 + eta)`` for ``1/kappa <= x <= 1``.

**Statement of Lemma 3.** Lemma 3, item 2, prints the upper bound of p. 4
for ``|K(x)|``, which cannot hold for ``eta < 1/3`` because the bound is
then negative. The proof, through Eq. (63), bounds ``K(x)`` itself. That signed
bound is the statement of p. 4 and the one behind Eqs. (5) and (17).

References:
    Equation, theorem, section and page numbers in this module refer to the version that
    each entry names first, unless the text names another version.

    Dalzell, A. M. (2024). A shortcut to an optimal quantum linear system solver.
    arXiv:2406.12086v2
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atanh, ceil, exp, log, sqrt

import numpy as np
from scipy.fft import dct

from nwqlib.operators.access import _check_bytes
from nwqlib.subroutines.qsp.inverse import _filter_complement
from nwqlib.subroutines.qsp.phases import chebyshev_grid


@dataclass(frozen=True, kw_only=True)
class KernelReflectionPolynomial:
    """Kernel-reflection polynomial `K` of Dalzell (2024), App. B.3, Eq. (62).

    [`plan_kernel_reflection`][nwqlib.subroutines.qsp.shortcut.plan_kernel_reflection]
    returns this record without coefficients, as a sizing plan, and
    [`QLS`][nwqlib.algorithms.qls.method.QLS] fills in the coefficients
    when it plans. The domain gap is `Delta = 1/kappa_be`. Its fields are
    read-only.

    Attributes:
        coefficients: Chebyshev coefficients of the even kernel-reflection
            polynomial, or empty for a sizing plan without coefficients.
        kr_ell: Integer half-degree from Dalzell (2024), Eq. (6).
        kappa_be: Reciprocal of the gap `Delta = 1/kappa_be`, a lower
            bound on the nonzero singular values of the normalized input.
            It is not a matrix condition number. QLS passes its polynomial
            domain parameter, which is at least its encoded inverse-gap
            parameter `alpha/sigma_min(A)` or the caller's bound on it (the
            `kappa` argument of [`QLS`][nwqlib.algorithms.qls.method.QLS]).
            That parameter can exceed `sigma_max(A)/sigma_min(A)`
            ([QLS guide](../../algorithms/qls_guide.md#inputs-scale-and-padding)).
        kr_eta: Kernel-reflection approximation parameter in `(0, 1]`.
    """

    coefficients: tuple[float, ...]
    kr_ell: int
    kappa_be: float
    kr_eta: float

    @property
    def degree(self) -> int:
        """Even kernel-reflection degree, always ``2 * kr_ell`` (Dalzell (2024), Eq. (6))."""

        return 2 * self.kr_ell


def dalzell_eta_from_precision(epsilon_inv: float) -> float:
    """Return the kernel-reflection parameter ``eta = eps / sqrt(2)`` for a norm estimate equal to the solution norm.

    Dalzell (2024), pp. 5-6, before Eq. (22), chooses this kernel-reflection
    parameter for the norm estimate ``t = ||x||``. Eq. (20) bounds the
    output trace distance by ``eta / cos(theta_t)``, and
    ``cos(theta_t) = 1/sqrt(2)`` at that ``t``, so the bound equals ``eps``.

    The solvers of the Dalzell kernel shortcut use this ``eta`` for every
    numeric ``t``. For ``t != ||x||`` the same bound is
    ``eta / cos(theta_t)`` with ``theta_t = arctan(||x||/t)`` (Eq. (7)).
    """

    epsilon_inv = float(epsilon_inv)
    if not 0.0 < epsilon_inv < 1.0:
        raise ValueError("epsilon_inv must be in the open interval (0, 1)")
    return epsilon_inv / sqrt(2.0)


def plan_kernel_reflection(kappa_be: float, eta: float) -> KernelReflectionPolynomial:
    """Return a sizing plan without coefficients, with the half-degree of Dalzell (2024), Eq. (6).

    The half-degree is ``kr_ell = ceil(kappa_be * ln(2 / eta) / 2)``. This
    is the upper bound in Dalzell (2024), Eq. (51), with
    ``Delta = 1/kappa_be``, so it satisfies the degree condition under which
    Lemma 3 holds with the filter value ``F(Delta) <= eta``.

    Args:
        kappa_be (float): Reciprocal of the gap `Delta`, greater than 1.
        eta (float): Kernel-reflection approximation parameter, in
            `(0, 1]`.

    Returns:
        plan (KernelReflectionPolynomial): Empty `coefficients`, the
            half-degree `kr_ell` above, and the arguments as `kappa_be` and
            `kr_eta`. The polynomial degree is `2*kr_ell`.

    Raises:
        ValueError: If `kappa_be <= 1`, or if `eta` is not in `(0, 1]`.
    """

    kappa_be = float(kappa_be)
    eta = float(eta)
    if kappa_be <= 1.0:
        raise ValueError("kappa_be must exceed 1")
    if not 0.0 < eta <= 1.0:
        raise ValueError("eta must lie in (0, 1]")
    return KernelReflectionPolynomial(
        coefficients=(),
        kr_ell=int(ceil(kappa_be * log(2.0 / eta) / 2.0)),
        kappa_be=kappa_be,
        kr_eta=eta,
    )


def _realize_kernel_reflection(plan: KernelReflectionPolynomial, *, max_bytes=None) -> KernelReflectionPolynomial:
    """Compute the Chebyshev coefficients of a sizing plan.

    The polynomial's integer half-degree is
    ``ell = ceil(kappa_be * ln(2/eta) / 2)``, where
    ``kappa_be = plan.kappa_be`` is the reciprocal of the polynomial-domain
    gap ``Delta = 1/kappa_be`` and ``eta = plan.kr_eta`` is the
    kernel-reflection approximation parameter.
    The values are Dalzell arXiv:2406.12086v2, App. B.3:
    start from the Chebyshev filter
    ``F(x) = T_ell((1 + Delta^2 - 2x^2)/(1 - Delta^2)) / T_ell((1 + Delta^2)/(1 - Delta^2))``
    of Eq. (52) and map it affinely into
    ``K(x) = (2F(x) - 1 + F(Delta)) / (1 + F(Delta))`` of Eq. (62), with
    ``K(0)=1`` and approximately ``-1`` off the kernel. Equivalently
    ``K = 1 - 2G/(1 + F(Delta))`` with ``G = 1 - F``, which
    ``inverse._filter_complement`` evaluates without cancellation. ``K``
    has degree ``2 ell``, so the DCT-II of its values at the ``2 ell + 1``
    Chebyshev zeros, divided by ``2 ell + 1`` with half weight for ``c_0``,
    gives its Chebyshev coefficients in exact arithmetic. Odd coefficients
    are then set to zero and the even ones divided by the represented
    ``K(0)``, so the coefficient table has exact even parity and
    ``K(0) = 1`` up to rounding. The work and storage are ``O(ell log ell)``
    and ``O(ell)``; ``max_bytes=None`` checks the arrays against the
    physical memory.

    The argument ``z(x) = (1 + Delta^2 - 2x^2)/(1 - Delta^2)`` maps
    ``Delta <= |x| <= 1`` onto ``[-1, 1]`` and ``|x| < Delta`` onto
    ``(1, z0]`` with ``z0 = z(0) = (1 + Delta^2)/(1 - Delta^2)``. The
    denominator is ``T_ell(z0)``, and its argument ``z0`` exceeds 1. For
    ``z > 1`` Dalzell arXiv:2406.12086v2, Eq. (53), gives
    ``T_ell(z) = cosh(ell arccosh z)``, and
    Eq. (54) applies it to this denominator. The code evaluates that closed
    form directly instead of a Chebyshev recurrence. Since
    ``arccosh z0 = ln((1 + Delta)/(1 - Delta)) = 2 artanh(Delta) >= 2 Delta``
    and ``2 ell Delta >= ln(2/eta)`` by the choice of ``ell``,
    ``T_ell(z0) >= cosh(ln(2/eta)) >= 1/eta``. Hence
    ``F(Delta) = 1/T_ell(z0) <= eta``, the filter bound of Lemma 1, item 2.
    The proof of Lemma 3 applies the same denominator bound to ``K``
    through Eq. (63).
    """

    ell = plan.kr_ell
    points = 2 * ell + 1
    _check_bytes(8 * 8 * points, max_bytes, "kernel reflection coefficients")
    delta = 1.0 / plan.kappa_be
    # F(Delta) = 1/T_ell(z0) = sech(B), B = ell arccosh(z0) = 2 ell artanh(Delta).
    e = exp(-2 * ell * atanh(delta))
    filter_delta = 2 * e / (1 + e * e)
    values = 1 - 2 * _filter_complement(chebyshev_grid(points), delta, ell) / (1 + filter_delta)
    coefficients = dct(values, type=2) / points
    coefficients[0] /= 2
    # K is even in x, so the odd coefficients are rounding residue.
    coefficients[1::2] = 0.0
    coefficients[0::2] /= np.polynomial.chebyshev.chebval(0.0, coefficients)

    return KernelReflectionPolynomial(
        coefficients=tuple(float(value) for value in coefficients),
        kr_ell=ell,
        kappa_be=plan.kappa_be,
        kr_eta=plan.kr_eta,
    )


__all__ = [
    "KernelReflectionPolynomial",
    "dalzell_eta_from_precision",
    "plan_kernel_reflection",
]
