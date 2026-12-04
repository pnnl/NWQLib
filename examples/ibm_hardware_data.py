"""Counts measured on the IBM device ibm_boston for QSCI on an 8-site Hubbard chain, and the Problem they belong to.

``boston_hubbard()`` returns the Problem and the QSCI Method of that run, which selects with the measured
rule and adaptive configuration interaction (ACI). ``read_boston_counts(problem.orbital_basis)`` returns the
counts of its three settings as `OccupationCounts` and a dictionary with the device, the date, the number of
jobs, the shots per setting and the IBM resource units the three jobs used.

Neither function contacts IBM or reads an account. Selecting and diagonalizing stay with the caller, for
example ``method.analyze_counts(problem, acquisition=counts)``.

The problem is an open chain of 8 sites with hopping t = -1 Ha, on-site repulsion U = 4 Ha and two electrons
of each spin, written in its Hückel orbitals phi_k(j) = sqrt(2/9) sin(pi (k+1)(j+1)/9). Mode k < 8 is alpha
orbital k and mode 8 + k beta orbital k, 16 modes in all, and the sector holds 784 determinants.

The three settings prepare two excitation groups built from the Hamiltonian and the AB ordering of a two-window
design. Each ran as one IBM Sampler job of 2000 shots on 1 December 2026. ``SECTOR_GROUND_ENERGY_HA`` and
``REFERENCE_DETERMINANT_ENERGY_HA`` are classical energies computed for this Problem, not measured.

The counts are the returned outcomes of the three jobs, unchanged. They hold every outcome with its count,
including outcomes outside two electrons of each spin. They contain no recombined or recovered determinant.
Such determinants arise only in the analysis. The setting names ``setting_0`` to ``setting_2`` are
the setting names of the NWQLib Plan, in submission order, not IBM job identifiers.

The data file ``data/ibm_boston_hubbard_counts.json`` next to this file holds the counts and the parameters
above. Keep this file, ``qsci_design.py`` and the ``data`` folder together, as in the repository's
``examples`` folder. They need NWQLib 1.0.5 or later.
"""

import json
import sys
from math import pi, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "ibm_boston_hubbard_counts.json"
# qsci_design.py sits next to this file. The path also lets a script elsewhere import this module.
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from qsci_design import rotated_problem, window_preparations  # noqa: E402

# Allowed difference between a rotated integral and its adjoint partner. Rotation forms each two-body
# entry from at most 16 products of U = 4 Ha and orbital coefficients below 0.5, so the rounding of an
# entry and of its partner stays below 1e-13 Ha.
HERMITIAN_TOL = 1e-12

# Precomputed classical reference energies, in hartree, of the Problem of boston_hubbard() only. They are
# total energies of its 16-mode Hamiltonian, which has no constant term, in the sector of two electrons of
# each spin (784 determinants). Another chain, t, U, electron number or orbital basis has other energies.
# - SECTOR_GROUND_ENERGY_HA is the lowest eigenvalue of the 784 x 784 sector matrix in the Hückel orbitals.
#   Diagonalizing the sector matrix built in the site basis, without the rotation, agrees with it to
#   5e-14 Ha.
# - REFERENCE_DETERMINANT_ENERGY_HA is <ref|H|ref> in the Hückel orbitals for the reference determinant,
#   modes 0, 1, 8 and 9. Its closed form 2 (eps_0 + eps_1) + U sum_j rho_j^2, with orbital energies
#   eps_k = 2 t cos(pi (k+1)/9) and the density of each spin rho_j = phi_0(j)^2 + phi_1(j)^2, is
#   -4.6007260333973235 Ha, 1.3e-15 Ha from the constant.
SECTOR_GROUND_ENERGY_HA = -5.634426758449097
REFERENCE_DETERMINANT_ENERGY_HA = -4.600726033397322


def _data():
    return json.loads(DATA.read_text(encoding="utf-8"))


def _site_integrals(sites, t, u):
    """Spin-orbital integrals of the open chain in the site basis, alpha modes first.

    ``h[p, q]`` multiplies a+_p a_q and ``w[p, q, r, s]`` multiplies a+_p a+_q a_r a_s. The repulsion
    U n_(i,alpha) n_(i,beta) is written as U a+_(i,alpha) a+_(i,beta) a_(i,beta) a_(i,alpha).
    """
    h = np.zeros((2 * sites, 2 * sites))
    for spin in (0, sites):
        for i in range(sites - 1):
            h[spin + i, spin + i + 1] = h[spin + i + 1, spin + i] = t
    w = np.zeros((2 * sites,) * 4)
    for i in range(sites):
        w[i, sites + i, sites + i, i] = u
    return h, w


def _huckel_orbitals(sites):
    """The Hückel orbitals of an open chain of L sites as columns: entry [j, k] is sqrt(2/(L+1)) sin(pi (k+1)(j+1)/(L+1))."""
    k = np.arange(sites)
    return sqrt(2 / (sites + 1)) * np.sin(pi * np.outer(k + 1, k + 1) / (sites + 1))


def boston_hubbard():
    """Return ``(problem, method)``: the Problem of the ibm_boston run and its QSCI Method with the measured rule and ACI.

    The Problem is the chain's Hamiltonian rotated into its Hückel orbitals, the basis in which the counts
    were measured. The Method lists the three preparations in the order of the settings (two excitation groups
    from ``quartet_preparations``, then ``window_AB``), the reference determinant of the two lowest
    orbitals of each spin and the caps 8, 16 and 32. ``method.revise(candidates="spin_strings")`` selects
    from products of measured spin strings instead.
    """
    from nwqlib.algorithms import QSCI
    from nwqlib.algorithms.qsci import quartet_preparations

    data = _data()
    spec = data["problem"]
    h, w = _site_integrals(spec["sites"], spec["hopping_Ha"], spec["onsite_Ha"])
    design = dict(data["design"], spatial_rotation=_huckel_orbitals(spec["sites"]))
    problem = rotated_problem(0.0, h, w, design, orbital_basis=data["orbital_basis"], unit="Hartree",
                              hermitian_tol=HERMITIAN_TOL)
    reference = tuple(spec["reference_modes"])
    groups = quartet_preparations(problem, reference=reference, groups=data["excitation_groups"])
    window = window_preparations(design, arms=(data["window_arm"],))
    method = QSCI.from_preparations((*groups, *window), reference=reference, candidates="measured",
                                    solver="nested", caps=tuple(data["caps"]))
    return problem, method


def read_boston_counts(orbital_basis):
    """Return ``(counts, metadata)``: the returned counts of the three settings and a summary of the run.

    ``counts`` is an `OccupationCounts` with one `CountStratum` per setting, in the order the settings ran:
    its ``setting`` name, its ``preparation`` label, ``modes`` (classical bit k reports mode ``modes[k]``)
    and its 2000 ``shots``. ``counts.outcomes(i)`` gives the outcomes and counts of setting i. ``metadata``
    has the keys ``device``, ``date``, ``jobs``, ``shots_per_setting`` and ``resource_units``, the IBM
    resource units the three jobs used.

    Args:
        orbital_basis (str): The Problem's ``orbital_basis``. It must be the basis the counts were
            measured in, that of ``boston_hubbard()``.

    Raises:
        ValueError: If ``orbital_basis`` is another basis than that of the counts.
    """
    from nwqlib.algorithms.qsci import CountStratum, occupation_counts

    data = _data()
    if orbital_basis != data["orbital_basis"]:
        raise ValueError(f"these counts were measured in the orbital basis {data['orbital_basis']!r}, "
                         f"not in {orbital_basis!r}")
    settings = data["settings"]
    strata = [CountStratum(setting=item["setting"], preparation=item["preparation"], modes=tuple(item["modes"]),
                           shots=data["shots_per_setting"],
                           provenance=(("device", data["device"]), ("date", data["date"])))
              for item in settings]
    counts = occupation_counts(strata, [item["counts"] for item in settings], orbital_basis=orbital_basis)
    metadata = {key: data[key] for key in ("device", "date", "jobs", "shots_per_setting", "resource_units")}
    return counts, metadata
