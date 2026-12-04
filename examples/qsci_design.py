"""Read a QSCI measurement design: the orbitals of its qubits, two mixing windows and optional excitation groups.

A design states how the states that QSCI measures are prepared, so that the
Hamiltonian and the circuits refer to the same orbitals. It is a mapping, or a
JSON file holding one, with these keys:

- ``n``: spatial orbitals per spin. Mode ``k < n`` is alpha orbital k and
  mode ``n + k`` beta orbital k, measured on the qubit of the same number.
- ``ref``: the reference determinant, an integer whose bit k is the
  occupation of mode k.
- ``spatial_rotation``: the n x n matrix U of the measured orbitals,
  ``b+_i = sum_p U[p][i] a+_p`` in terms of the orbitals of the integrals,
  applied to both spins.
- ``A``, ``B``: the spatial orbitals of the two mixing windows.
- ``path``: the order of the spatial orbitals. A window mixes the
  neighboring pairs of its orbitals along this order, even pairs first.
- ``phase``: one angle per spatial orbital. Between two windows, every
  orbital in both windows gets ``diag(1, 1, 1, exp(i phase))`` on its alpha
  and beta qubits.
- ``groups`` (optional): excitation groups, each with a ``name``, the ``window``
  whose sweep `excitation_preparations` appends with ``dressed=True`` and
  ``blocks`` of ``holes``, ``particles`` and the angle ``theta`` of one
  double excitation of the reference.
- ``ref_energy_Ha`` (optional): the energy of the reference determinant in
  hartree. When the input unit denotes hartree, `rotated_problem` compares
  this with the reference expectation of the rotated Hamiltonian.

The preparation uses the supplied windows, phases and groups unchanged. Copy
this file next to your notebook or script. It needs NWQLib, and building the
circuits needs Qiskit (``python -m pip install "nwqlib[aer]"``).
"""

import json
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag

from nwqlib import ActiveSpaceProblem
from nwqlib.algorithms.qsci import LogicalPreparation
from nwqlib.algorithms.qsci.integrals import integral_rows, rotate_integrals
from nwqlib.algorithms.qsci.quartets import excitation_operations, window_layers, window_operations
from nwqlib.operators import ingest_fermion

ARMS = ("AB", "AA", "BA", "BB")
# Largest |U^T U - I| of a stored rotation. An orthogonal n x n matrix stored with
# full binary64 precision gives about n * 1e-16, so this accepts rounding and
# rejects a matrix that does not rotate the orbitals.
UNITARITY_TOL = 1e-11
# Largest difference, in hartree, between the reference energy of the rotated
# Hamiltonian and the one a design records. It lies above the rounding of that
# sum of integrals and far below the energy differences that QSCI resolves.
REFERENCE_ENERGY_TOL = 1e-9


def load_design(path):
    """Return the design stored as JSON at ``path``."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def reference_modes(design):
    """Return the occupied modes of the reference determinant, for ``QSCI(reference=...)``."""
    return tuple(k for k in range(2 * design["n"]) if design["ref"] >> k & 1)


def rotated_problem(c0, h, w, design, *, orbital_basis, unit="Hartree", hermitian_tol=0.0, max_bytes=None):
    """Return the `ActiveSpaceProblem` of spin-orbital integrals written in the design's orbitals.

    The operator is ``c0 + sum h[p,q] a+_p a_q + sum w[p,q,r,s] a+_p a+_q a_r a_s``
    over the 2n spin orbitals, alpha first. The electron numbers of each spin
    are those of ``ref``.

    The design's rotation, applied to both spins, gives ``h' = U^T h U`` and
    the two-body coefficients with both creation indices rotated by U and both
    annihilation indices by U
    (`nwqlib.algorithms.qsci.integrals.rotate_integrals`). The scalar ``c0``
    stays unchanged.

    The rotation must be the one that defined the measured orbitals, because
    rotating a Hamiltonian into another basis than that of its counts changes
    the problem.

    Args:
        c0 (float): The constant term of the operator.
        h (numpy.ndarray): The (2n, 2n) one-body integrals.
        w (numpy.ndarray): The (2n, 2n, 2n, 2n) two-body integrals.
        design (Mapping): The design, with at least ``n``, ``ref`` and
            ``spatial_rotation``.
        orbital_basis (str): Name of the measured orbital basis, which the
            counts of this design must carry.
        unit (str): Energy unit of the integrals.
        hermitian_tol (float): Allowed difference between each coefficient
            and that of its adjoint string, for the rounding of the rotation.
        max_bytes (int | None): Limit on the bytes of the rotation arrays.

    Raises:
        ValueError: If ``U^T U`` differs from the identity by more than
            `UNITARITY_TOL`. For units ``hartree``, ``ha``, ``eh`` and
            ``e_h`` (case-insensitive), also raised if the rotated reference
            energy differs from a supplied ``ref_energy_Ha`` by more than
            `REFERENCE_ENERGY_TOL`.
    """
    n = design["n"]
    u = np.asarray(design["spatial_rotation"], dtype=float)
    rh, rw, unitarity_error = rotate_integrals(h, w, block_diag(u, u), max_bytes=max_bytes)
    if unitarity_error > UNITARITY_TOL:
        raise ValueError(f"the design's rotation is not orthogonal: max |U^T U - I| = {unitarity_error:.3g}")
    occupied = reference_modes(design)
    if "ref_energy_Ha" in design and unit.lower() in ("hartree", "ha", "eh", "e_h"):
        # <ref| a+_p a+_q a_r a_s |ref> is +1 for (r, s) = (q, p) and -1 for (p, q),
        # with p != q both occupied, and <ref| a+_p a_p |ref> is 1 for occupied p.
        energy = c0 + sum(rh[p, p] for p in occupied) + sum(
            rw[p, q, q, p] - rw[p, q, p, q] for p in occupied for q in occupied if p != q)
        if abs(energy - design["ref_energy_Ha"]) > REFERENCE_ENERGY_TOL:
            raise ValueError(f"the rotated Hamiltonian gives the reference energy {float(energy)!r} Ha, the design "
                             f"records {design['ref_energy_Ha']!r} Ha")
    return ActiveSpaceProblem(
        H=ingest_fermion(integral_rows(c0, rh, rw), num_modes=2 * n), alpha_modes=tuple(range(n)),
        beta_modes=tuple(range(n, 2 * n)), n_alpha=sum(1 for k in occupied if k < n),
        n_beta=sum(1 for k in occupied if k >= n), spin_orbitals="restricted", orbital_basis=orbital_basis,
        unit=unit, hermitian_tol=hermitian_tol)


def _preparation(label, operations):
    return LogicalPreparation(label=label, operations=tuple(
        (name, tuple(int(bit) for bit in bits), None if angle is None else float(angle))
        for name, bits, angle in operations))


def window_preparations(design, arms=ARMS):
    """Return one preparation per window ordering, labeled ``window_AB`` and so on.

    Each starts from the reference determinant, applies the exchange layers
    of the first window to both spins, the phases on the orbitals in both
    windows, then the layers of the second window. ``"AB"`` and ``"BA"``
    differ in general, and the phases change the interference in the second
    window.
    """
    return tuple(_preparation(f"window_{arm}", window_operations(design, arm)) for arm in arms)


def excitation_preparations(design, *, dressed=False):
    """Return one preparation per excitation group stored in the design, labelled by the group's name.

    A group prepares ``cos(theta)|ref> + sin(theta)|x>`` on the four modes of
    each of its double excitations x. With ``dressed=True`` one sweep of the
    group's window follows, without phases. Groups built from the Hamiltonian
    instead of read from a design come from
    `nwqlib.algorithms.qsci.quartet_preparations`.
    """
    n = design["n"]
    return tuple(_preparation(group["name"], excitation_operations(
        group["blocks"], design["ref"], 2 * n,
        mixing=window_layers(design["path"], design[group["window"]]) if dressed else None))
        for group in design.get("groups", ()))
