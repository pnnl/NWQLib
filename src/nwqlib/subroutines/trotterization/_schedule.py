"""Ordered occurrence schedule of one Lie–Trotter or recursive Suzuki step.

One step of the order-p product formula for ordered terms H_1, ..., H_m
applies exp(-i w_k h H_{g(k)}) for k = 1, 2, ... in that order, first entry
first, for the signed stage weights w_k below:

- Lie–Trotter (p = 1): every term once with weight 1.
- Strang (p = 2): H_1, ..., H_{m-1} with weight 1/2, H_m with weight 1,
  then H_{m-1}, ..., H_1 with weight 1/2.
- Even p > 2: five copies of the order-(p-2) schedule with weights scaled by
  u_p, u_p, 1 - 4 u_p, u_p, u_p, where u_p = 1/(4 - 4**(1/(p-1))).

This is Suzuki's recursion, arXiv:1912.08854v3, Sec. 2.3, Eqs. (13)-(14)
(Childs et al., "A Theory of Trotter Error"). Every term of one step has the
same signed weight sum, one, and the same absolute weight sum
V_p = prod_{k=4,6,...,p} (4 u_k + |1 - 4 u_k|), with V_1 = V_2 = 1.

A step has m occurrences at order 1 and (2m - 1) * 5**(p/2 - 1) at even p,
for m > 0 terms, and none for m = 0. Adjacent occurrences of one label at a
Strang-stage boundary are kept separate, so this is the count before any
gate merging. ``occurrence_count`` gives it from integers alone, so a caller
can check work and memory before ``occurrence_weights`` materializes the
schedule.

Weights are binary64. At order 2 they are exactly 1/2 and 1. Above order 2
each weight is a product of at most p/2 binary64 factors, formed in the same
order as Qiskit's ``SuzukiTrotter`` recursion, so its relative rounding is a
few units in the last place. Bounds on the product-formula error describe
the ideal real weights. Rounding of weights and angles is separate from them.

References:
    Childs, A. M., Su, Y., Tran, M. C., Wiebe, N., & Zhu, S. (2021). Theory of Trotter
    error with commutator scaling. Physical Review X, 11, 011020.
    doi:10.1103/PhysRevX.11.011020 arXiv:1912.08854v3
"""

from __future__ import annotations


def validate_formula_order(order) -> int:
    """Return ``order`` as an int if it is 1 or a positive even integer, else raise ValueError."""
    if isinstance(order, bool) or not isinstance(order, int) and not hasattr(order, "__index__"):
        raise ValueError(f"product-formula order must be 1 or a positive even integer; got {order!r}")
    value = int(order)
    if value != order or value < 1 or (value > 1 and value % 2):
        raise ValueError(f"product-formula order must be 1 or a positive even integer; got {order!r}")
    return value


def stage_count(order: int) -> int:
    """Return the Strang stages of one order-p step, 5**(p/2 - 1) at even p and 1 at p = 1."""
    order = validate_formula_order(order)
    return 1 if order == 1 else 5 ** (order // 2 - 1)


def occurrence_count(terms: int, order: int) -> int:
    """Return the unmerged occurrences of one step: m at order 1, (2m - 1) * 5**(p/2 - 1) at even p, zero for m = 0."""
    order = validate_formula_order(order)
    if terms < 0:
        raise ValueError("term count must be nonnegative")
    if terms == 0:
        return 0
    return terms if order == 1 else (2 * terms - 1) * stage_count(order)


def reduction(order: int) -> float:
    """Return the binary64 value of u_p = 1/(4 - 4**(1/(p-1))) for even p > 2."""
    return 1.0 / (4.0 - 4.0 ** (1.0 / (order - 1)))


def occurrence_weights(terms: int, order: int) -> tuple[tuple[int, float], ...]:
    """Return ``(term index, signed weight)`` for every occurrence of one step, in application order.

    The caller checks ``occurrence_count(terms, order)`` against its limits
    first. The weights multiply the step's exponent: occurrence k applies
    exp(-i * weight_k * h * c_{g(k)} * P_{g(k)}).
    """
    order = validate_formula_order(order)
    if terms <= 0:
        return ()
    if order == 1:
        return tuple((index, 1.0) for index in range(terms))

    # The scale of a stage is multiplied from the outermost level inward,
    # ((1*f_p)*f_(p-2))*..., then halved, as Qiskit forms its coefficients.
    def expand(level, scale):
        if level == 2:
            halves = [(index, scale / 2) for index in range(terms - 1)]
            return [*halves, (terms - 1, scale), *reversed(halves)]
        u = reduction(level)
        outer = expand(level - 2, scale * u)
        return [*outer, *outer, *expand(level - 2, scale * (1 - 4 * u)), *outer, *outer]

    return tuple(expand(order, 1.0))


__all__ = ["occurrence_count", "occurrence_weights", "reduction", "stage_count", "validate_formula_order"]
