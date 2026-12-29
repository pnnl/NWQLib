#!/usr/bin/env python
"""LCHS error-budget figure and table values, with optional QLS values.

Run from the repository root after ``python -m pip install -e ".[notebook]"``::

    python docs/scripts/error_budget_figures.py

The script writes ``docs/assets/lchs_error_budget.svg`` and prints every
value of the error-budget section of ``docs/algorithms/lchs_accuracy.md``, followed
by the numerical environment. ``--preview PATH`` saves the same plot as PNG.

LCHS: heat flow ``du/dt = -L u`` with ``L = (2I - S - S†)/4`` on a ring of
``2**q`` sites, a unit point source at site 0 and ``T = 1``, planned with
``approx_tol=0.005`` and ``Trotter.synthesis_tol=0.005``
at every q of ``HEAT_FLOW_SIZES``. Planning and resource estimation build
no circuit. At ``ILLUSTRATION_Q`` the ideal finite-branch physical action is
evaluated with 8-by-8 matrices and compared with ``scipy.linalg.expm``.

With ``--qls`` and the Aer extra, the first QLS example,
``A = [[1.1, .1], [.1, .9]]`` and
``b = [1, .25]`` with ``QLS()``, solved once on the local Aer statevector
and checked with ``QLSVerification``. Then the compact ring of the guide's
"Plan and estimate beyond simulation" example is planned and estimated for
every tolerance of ``QLS_TOLERANCES`` at every q of ``QLS_SIZES``.
"""

from __future__ import annotations

import argparse
from math import fsum
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import expm

from nwqlib import LinearDynamics, LinearSystem, estimate, plan, solve
from nwqlib.algorithms import LCHS, QLS
from nwqlib.algorithms.lchs import Trotter, resolve_lchs_coefficient_plan
from nwqlib.algorithms.qls import QLSVerification
from nwqlib.operators import PeriodicStencil, operator_input
from nwqlib.problems import ingest_occupation, ingest_product
from nwqlib.resources import ResourceContext

ROOT = Path(__file__).resolve().parents[2]
FIGURE = ROOT / "docs" / "assets" / "lchs_error_budget.svg"
CX = ResourceContext(basis="cx")
SEED = 7

HEAT_FLOW_SIZES = (3, 10, 20, 40, 100)  # system qubits q of the ring
ILLUSTRATION_Q = 3                     # ideal finite-branch action on eight coordinates
TARGET = 0.01                           # sum of the two tolerances of LCHS_METHOD
LCHS_METHOD = LCHS(ham_evo=Trotter(steps=None, synthesis_tol=0.005),
                   approx_tol=0.005)

QLS_SIZES = (10, 20, 40)
QLS_TOLERANCES = (0.1, 0.01, 0.001, 0.0001)

# Okabe-Ito colors, distinguishable with the common color-vision deficiencies.
COLORS = {"kernel_approximation": "#56B4E9", "k_quadrature": "#009E73",
          "trotter_synthesis": "#D55E00", "illustration": "#000000"}


def heat_flow(q):
    """Return the LCHS guide's heat-flow problem on a ring of 2**q sites."""
    return LinearDynamics(A=PeriodicStencil(q, mass=0.0, diffusion=0.25),
                          initial_state=ingest_occupation("0" * q, num_qubits=q), time=1.0)


def number(value):
    """Return a stored Float64 or Rational value as a float."""
    return float(value.value) if hasattr(value, "value") else value.numerator / value.denominator


def fact_values(item):
    """Map each fact quantity of a Plan or Result to its float value."""
    return {fact.fact.quantity: number(fact.fact.value) for fact in item.facts}


def lchs_values():
    """Plan the heat flow and evaluate its small ideal finite-branch action."""
    rows = []
    for q in HEAT_FLOW_SIZES:
        selected = plan(heat_flow(q), method=LCHS_METHOD, seed=SEED)
        workload = estimate(selected, context=CX)
        bounds = fact_values(selected)
        cx = workload.quantity("cx")
        rows.append(dict(
            q=q, plan=selected, bounds=bounds,
            width=workload.quantity("logical_width", location="logical_device").fact.value.numerator,
            branches=selected.reconstruction.physical_branches,
            slots=selected.reconstruction.padded_branches,
            steps=selected.reconstruction.step_counts[0],
            cx=number(cx.fact.value), cx_kind=cx.interpretation,
        ))
    illustration_row = next(row for row in rows if row["q"] == ILLUSTRATION_Q)
    coefficients = resolve_lchs_coefficient_plan(illustration_row["plan"])
    r = illustration_row["steps"]
    n = 2**ILLUSTRATION_Q
    identity = np.eye(n)
    shift = np.roll(identity, 1, axis=0)  # S e_j = e_(j+1 mod n)
    even = identity[np.arange(n) ^ 1]
    odd = shift @ even @ shift.T
    terms = []
    # The emitted E-half/O-full/E-half product and separate identity phase
    # implement the selected heat branch. Raw complex weights recover the
    # physical vector without division by their L1 mass.
    for node, coefficient in zip(coefficients.nodes, coefficients.coefficients, strict=True):
        angle = node * .25 / r
        half = np.cos(angle / 2) * identity + 1j * np.sin(angle / 2) * even
        full = np.cos(angle) * identity + 1j * np.sin(angle) * odd
        step = half @ full @ half
        terms.append(coefficient * np.exp(-.5j * node)
                     * np.linalg.matrix_power(step, r)[:, 0])
    ideal = np.array([complex(fsum(v[j].real for v in terms),
                             fsum(v[j].imag for v in terms)) for j in range(n)])
    reference = expm(-(2 * identity - shift - shift.T) / 4)[:, 0]
    ideal_discrepancy = float(np.linalg.norm(ideal - reference))
    return rows, ideal_discrepancy


def print_lchs(rows, ideal_discrepancy):
    """Print the LCHS bounds, ideal-action discrepancy and scalar size table."""
    row = rows[-1]
    coefficients = resolve_lchs_coefficient_plan(row["plan"])
    rule = coefficients.quadrature
    bounds, steps = row["bounds"], row["steps"]
    strang = bounds["trotter_synthesis"]
    total = bounds["kernel_approximation"] + bounds["k_quadrature"] + strang
    print("LCHS heat flow, budget for q >= 3 (shown for q = %d)" % row["q"])
    print("  kernel", coefficients.resolved_lchs_kernel.implementation,
          coefficients.resolved_lchs_kernel.parameters)
    print("  cutoff K", f"{rule.range_k:.6g}")
    print("  Gauss rule", 2 * rule.interval_count_each_side, "panels x", rule.node_count, "points")
    print("  branches / address slots", row["branches"], "/", row["slots"])
    print("  coefficient 1-norm", f"{coefficients.coefficient_l1_norm:.6g}")
    for name, value in bounds.items():
        print("  fact", name, repr(value))
    print("  Strang coefficient B = r**2 * bound", f"{steps**2 * strang:.6g}")
    print("  Strang steps r", steps)
    print("  Strang bound at r - 1 and r", f"{strang * steps**2 / (steps - 1)**2:.6g}",
          f"{strang:.6g}")
    print("  sum of the three bounds", f"{total:.6g}", "target", TARGET)
    print(f"  ideal finite-branch L2 discrepancy at q = {ILLUSTRATION_Q}: {ideal_discrepancy!r}")
    print("LCHS heat flow, sizes: q, total qubits, branches (slots), steps, sum of bounds, CX")
    for row in rows:
        b = row["bounds"]
        print("  ", row["q"], row["width"], f"{row['branches']} ({row['slots']})", row["steps"],
              f"{b['kernel_approximation'] + b['k_quadrature'] + b['trotter_synthesis']:.6g}",
              f"{row['cx']:,.0f}", row["cx_kind"])
    return bounds, total, steps


def write_lchs_figure(bounds, total, steps, ideal_discrepancy, path, preview=None):
    """Draw the bounds and ideal-action discrepancy, with an optional PNG preview."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "svg.fonttype": "none",                 # keep labels as searchable text
        "svg.hashsalt": "nwqlib-error-budget",  # stable element ids between runs
        "font.family": "sans-serif",
        "font.size": 10,
    })
    fig, ax = plt.subplots(figsize=(8, 2.7), layout="constrained")
    # An opaque white background keeps the figure readable in the site's light and dark schemes.
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    handles, left = [], 0.0
    for name, key in (("Cutoff tail", "kernel_approximation"), ("Quadrature", "k_quadrature"),
                      (f"Strang (r = {steps})", "trotter_synthesis")):
        value = bounds[key]
        handles.append(ax.barh(1, value, left=left, height=0.55, color=COLORS[key],
                               label=f"{name} {value:.3g}"))
        left += value
    handles.append(ax.axvline(TARGET, color="black", linestyle="--", linewidth=1.2,
                              label=f"Target {TARGET:g}"))
    handles.extend(ax.plot([ideal_discrepancy], [0], linestyle="none", marker="D", markersize=7,
                           color=COLORS["illustration"],
                           label=f"Ideal finite-branch discrepancy, q = {ILLUSTRATION_Q}: "
                                 f"{ideal_discrepancy:.3g}"))
    ax.annotate(f"{ideal_discrepancy:.3g}", (ideal_discrepancy, 0),
                textcoords="offset points", xytext=(8, -4))
    ax.set(xlim=(0, 0.0115), ylim=(-0.6, 1.6), yticks=[0, 1],
           yticklabels=[f"Ideal finite-branch action, q = {ILLUSTRATION_Q}", "Bounds, q ≥ 3"],
           xlabel="L2 error of the physical vector, unit input",
           title=f"Sum of the three bounds: {total:.4g}")
    # Matplotlib fills legend columns first, so this order puts the three bounds in the first row.
    order = (0, 3, 1, 4, 2)
    fig.legend([handles[i] for i in order], [handles[i].get_label() for i in order],
               ncol=3, fontsize=8.5, loc="outside lower center", frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", facecolor="white", metadata={"Date": None})
    path.write_text("\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines())
                    + "\n", encoding="utf-8")
    if preview is not None:
        preview.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview, format="png", dpi=160, facecolor="white")
    plt.close(fig)


def qls_problem(q):
    """Return the compact ring of the QLS guide: A = 0.1 I + 0.1 (2I - S - S†), product b."""
    A = operator_input(PeriodicStencil(q, mass=0.1, diffusion=0.1))
    b = ingest_product([[np.cos(0.3 + 0.1 * j), np.sin(0.3 + 0.1 * j)] for j in range(q)])
    return LinearSystem(A=A, b=b)


def print_qls():
    """Print the QLS first-example budget and the tolerance table of the compact ring."""
    import qiskit
    import qiskit_aer

    result = solve(LinearSystem(A=[[1.1, .1], [.1, .9]], b=[1., .25]), method=QLS(), seed=SEED)
    rec = result.plan.reconstruction
    receipt, _ = result.verify(checks=QLSVerification(comparisons=("inverse_relative_error",)))
    application = receipt.applications[0]
    arguments = {item.parameter: item.value for item in application.arguments}
    norm = float(arguments["encoded_reference_norm"].value)
    print("QLS first example")
    print("  solution", result.x)
    print("  solver", result.plan.method.solver, "degree", rec.degree)
    print("  alpha", rec.alpha, "kappa_be", rec.kappa_be, "polynomial_kappa", rec.polynomial_kappa)
    print("  epsilon_inv", result.plan.method.epsilon_inv, "rescale s", rec.polynomial.rescale)
    print("  residual check value of the polynomial", repr(rec.polynomial.residual_check_value))
    print("  phase-fit residual bound delta", repr(result.phase_error))
    print("  phase term kappa_poly s delta / ||y_ref||",
          f"{rec.polynomial_kappa * rec.polynomial.rescale * result.phase_error / norm:.3g}")
    for item in application.facts:
        print("  fact", item.fact.quantity, repr(item.fact.value.value))
    exact = np.array([25 / 28, 5 / 28])
    print("  relative error against (25/28, 5/28)",
          repr(float(np.linalg.norm(result.x - exact) / np.linalg.norm(exact))))
    # Planning fixes the phase target; the residual exists only after a Run's first preparation.
    print("QLS compact ring: q, epsilon_inv, degree, residual check value, phase target, qubits, CX")
    for q in QLS_SIZES:
        for tolerance in QLS_TOLERANCES:
            selected = plan(qls_problem(q), method=QLS(epsilon_inv=tolerance), seed=SEED)
            workload = estimate(selected, context=CX)
            rec = selected.reconstruction
            cx = workload.quantity("cx")
            print("  ", q, tolerance, rec.degree, f"{rec.polynomial.residual_check_value:.6g}",
                  f"{rec.phase_recipe.tolerance:.2g}",
                  workload.quantity("logical_width", location="logical_device").fact.value.numerator,
                  f"{number(cx.fact.value):,.0f}", cx.interpretation)
    print(f"QLS SDKs: Qiskit {qiskit.__version__}, Aer {qiskit_aer.__version__}")


def main(argv=None):
    """Write the LCHS figure and optionally execute the QLS calculation."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figure", type=Path, default=FIGURE, help="SVG path to write")
    parser.add_argument("--preview", type=Path, help="PNG preview of the same figure")
    parser.add_argument("--qls", action="store_true", help="also run the QLS guide calculations")
    args = parser.parse_args(argv)
    rows, ideal_discrepancy = lchs_values()
    bounds, total, steps = print_lchs(rows, ideal_discrepancy)
    write_lchs_figure(bounds, total, steps, ideal_discrepancy, args.figure, args.preview)
    print("wrote", args.figure)
    if args.qls:
        print_qls()
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, "
          f"{platform.system()} {platform.machine()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
