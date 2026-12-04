"""Occupation-basis preparations: reference excitation groups and two-window orbital mixing.

A preparation is described by a list of logical operations
``(name, wires, angle)`` on canonical bits (see `kernels`): ``"x"``, ``"ry"``,
``"cx"`` (control first), ``"xx_plus_yy"`` (the two-qubit XX+YY interaction
at angle pi/3) and ``"cp"``. The same list gives the circuit
(`circuit_of`) and the logical gate counts (`logical_counts`), so a count
always describes the circuit that is built. The circuits are unitary: they
have no classical bits or measurement, and the Method adds the
occupation-basis measurement of every mode.

Quartet. For a double excitation x of the reference f with holes ``i < j``
and particles ``a < b``, ``ry(2 theta)`` on a followed by ``cx`` from a to
i, j and b maps the reference pattern of these four modes to
``cos(theta)|f> + sin(theta)|x>`` in the qubit basis, with no fermionic
sign inside the circuit. On the Problem's wires a qubit basis state is the
determinant with ascending native modes, so the sign of the coupling enters
through ``theta`` as the coupling between those native determinants
(`reference_quartets`). Quartets on disjoint modes give product amplitudes
in the qubit basis. Each quartet's sign is therefore set relative to the
reference with the other quartets unexcited, and a component with two or
more excitations carries the product of their amplitudes, without the
fermionic sign of reordering the combined excitation.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from nwqlib._limits import check_memory

from .kernels import _ranking_bytes, label_array, native_phase, popcount, projected_matrix, two_state_gain

# XX+YY interaction angle of one mixing exchange. On |01>, |10> it acts as
# cos(pi/6) I - i sin(pi/6) X, so it moves one occupation with probability 1/4
# and preserves each spin's electron count.
EXCHANGE_ANGLE = np.pi / 3


def _set_bits(value, num_modes):
    return [k for k in range(num_modes) if (int(value) >> k) & 1]


def reference_quartets(action, reference, *, alpha_modes, beta_modes, max_bytes=None):
    """Return the double excitations of the reference with nonzero coupling, ranked for group construction.

    Each entry holds ``target``, ``holes`` and ``particles`` (ascending
    canonical bits), ``coupling`` ``H_xf`` between the native determinants,
    ``gap`` ``H_xx - H_ff`` and ``gain``, the `two_state_gain` of that gap
    and ``|H_xf|``. Entries are ordered by decreasing gain, then increasing
    target. The action gives the canonical coupling, the signed string
    contributions on f summed in connection order, and ``H_ff`` as the 1x1
    projected matrix. ``alpha_modes`` and ``beta_modes`` are the native
    modes of the canonical bits, as for `kernels.fermion_action`. With s
    the `kernels.native_phase` of a determinant's complete occupied set,
    spectators included, the native coupling is
    ``s(x) s(f) H_xf(canonical)``: each native determinant is s times the
    canonical one, and the sign enters once through the bra and once
    through the ket. The diagonal, ``|H_xf|``, the gain and the ranking do
    not depend on the order.

    Raises:
        ValueError: For a complex Hamiltonian; the signed real quartet
            amplitude does not represent a complex coupling.
        ResourceLimitError: If projecting the reference or ranking its
            coupled double excitations exceeds ``max_bytes``.
    """
    if np.dtype(action.dtype).kind == "c":
        raise ValueError("excitation groups need real couplings; the Hamiltonian has complex coefficients")
    f = label_array([reference], action.num_modes)
    reference_energy = projected_matrix(action, f, max_bytes)[0][0, 0]
    x, values = action.connections(f)[1:]
    labels, inverse = np.unique(x, return_inverse=True)
    couplings = np.bincount(inverse.ravel(), weights=values, minlength=len(labels))
    keep = (popcount(labels ^ f[0]) == 4) & (couplings != 0)
    labels, couplings = labels[keep], couplings[keep]
    del x, values, inverse, keep
    check_memory(_ranking_bytes(len(labels), couplings.itemsize, action.num_modes)
                 + action._diagonal_workspace(len(labels)), max_bytes, "QSCI double excitation ranking")
    signs = native_phase(np.concatenate((labels, f)), alpha_modes, beta_modes)
    couplings = couplings * signs[:-1] * signs[-1]
    gaps = action.diagonal(labels) - reference_energy
    gains = two_state_gain(gaps, np.abs(couplings))
    pool = []
    for k in np.lexsort((labels, -gains)):
        target = int(labels[k])
        pool.append({"target": target,
                     "holes": _set_bits(int(f[0]) & ~target, action.num_modes),
                     "particles": _set_bits(target & ~int(f[0]), action.num_modes),
                     "coupling": float(couplings[k]), "gap": float(gaps[k]), "gain": float(gains[k])})
    return pool


def group_excitations(pool, count, *, recycle):
    """Return ``count`` groups of mode-disjoint quartets chosen greedily from the ranked pool.

    Each group scans the pool in order and keeps a quartet when its target was
    not used by an earlier group and its four modes are disjoint from the
    quartets already in the group. With ``recycle`` the used targets are
    cleared at the start of a group once every target has been used.

    A group of k > 1 quartets with common excitation probability p has
    exactly one excitation with probability ``k p (1 - p)**(k - 1)``, whose
    derivative has the sign of ``1 - k p``, so ``p = 1/k`` maximizes it and
    gives one expected excitation. A single quartet takes ``p = 1/2`` to keep
    both amplitudes. Each block gets ``theta = -sign(H_xf) asin(sqrt(p))``
    with the native ``coupling`` of `reference_quartets`.

    Raises:
        ValueError: When a group finds no unused disjoint quartet, naming how
            many groups were built; without ``recycle`` that is the size of
            the inventory.
    """
    groups, used = [], set()
    for index in range(count):
        if recycle and len(used) == len(pool):
            used.clear()
        occupied, chosen = 0, []
        for candidate in pool:
            mask = sum(1 << k for k in candidate["holes"] + candidate["particles"])
            if candidate["target"] in used or mask & occupied:
                continue
            chosen.append(candidate)
            used.add(candidate["target"])
            occupied |= mask
        if not chosen:
            raise ValueError(f"no unused mode-disjoint quartet is left for group {index}; {index} groups were built")
        p = 1 / len(chosen) if len(chosen) > 1 else 0.5
        groups.append([{**c, "theta": float(-np.sign(c["coupling"]) * np.arcsin(np.sqrt(p)))} for c in chosen])
    return groups


def window_layers(path, window):
    """Return the two exchange layers of a window: even then odd adjacent pairs of its orbitals along ``path``.

    ``window`` lists spatial orbitals and ``path`` gives their order. Each
    layer is a list of ``(i, j)`` pairs of spatial orbitals, the first with
    the 1st and 2nd, 3rd and 4th, ... orbitals of the window along ``path``,
    the second with the 2nd and 3rd, 4th and 5th, and so on.
    """
    sites = [i for i in path if i in set(window)]
    return [list(zip(sites[p::2], sites[p + 1::2])) for p in (0, 1)]


def _mixing(layers, m):
    """Return XX+YY operations of exchange layers on spatial sites, alpha copy then beta copy for each pair."""
    return [("xx_plus_yy", (spin + i, spin + j), EXCHANGE_ANGLE)
            for layer in layers for i, j in layer for spin in (0, m)]


def excitation_operations(blocks, reference, num_modes, *, mixing=None):
    """Return the operations of one excitation group, optionally followed by exchange layers (a dressed group).

    The operations are the X gates of ``reference``, then for each block an
    RY on its first particle mode followed by CX gates from it to the hole
    modes and the second particle mode. The gates of a block prepare
    ``cos(theta)|f> + sin(theta)|x>`` on the four modes of its double
    excitation.

    The arguments are:

    - ``blocks`` holds one mapping per excitation with ``holes``,
      ``particles`` and ``theta``, as a stored excitation group of a design does.
    - ``reference`` is a label whose bit k is the occupation of mode k.
    - ``num_modes`` is the number of modes 2n.
    - ``mixing`` is a list of layers of spatial-orbital pairs, such as one
      window's `window_layers`, applied to both spins after the group.
    """
    ops = [("x", (k,), None) for k in _set_bits(reference, num_modes)]
    for block in blocks:
        first, second = block["particles"]
        ops.append(("ry", (first,), 2 * block["theta"]))
        ops.extend(("cx", (first, k), None) for k in (*block["holes"], second))
    return ops + _mixing(mixing or [], num_modes // 2)


def window_operations(design, arm):
    """Return the operations of a two-window mixing preparation such as ``"AB"``.

    ``design`` holds these entries:

    - ``n``, the number of spatial orbitals per spin
    - ``ref``, the reference label (bit k the occupation of mode k, alpha
      modes 0 to n - 1)
    - ``A`` and ``B``, the windows as lists of spatial orbitals
    - ``path``, the order of the spatial orbitals
    - ``phase``, one angle per spatial orbital

    The preparation starts from the reference, and each window in ``arm``
    applies its two exchange layers to both spins. After the first window,
    every orbital i of both ``A`` and ``B`` gets ``cp(phase[i])`` between its
    alpha and beta modes, also for the arms ``"AA"`` and ``"BB"``. This gate
    is ``diag(1, 1, 1, exp(i phase))`` and changes the interference in the
    second window.

    The windows, path and phases are used as given, without optimization.
    """
    n = design["n"]
    ops = [("x", (k,), None) for k in _set_bits(design["ref"], 2 * n)]
    for stage, window in enumerate(arm):
        ops += _mixing(window_layers(design["path"], design[window]), n)
        if stage == 0:
            ops += [("cp", (i, i + n), design["phase"][i]) for i in sorted(set(design["A"]) & set(design["B"]))]
    return ops


def logical_counts(operations):
    """Return the number of operations of each kind before any compilation."""
    return dict(Counter(name for name, _, _ in operations))


def circuit_of(operations, num_qubits, *, wires=None):
    """Return the Qiskit circuit of an operation list, with ``wires[k]`` the qubit of bit k (default k).

    ``operations`` are ``(gate, bits, angle)`` triples as in
    `LogicalPreparation.operations`, applied in order to ``num_qubits``
    qubits starting from the all-zero state. Requires Qiskit.
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import XXPlusYYGate

    wire = (lambda k: k) if wires is None else (lambda k: wires[k])
    circuit = QuantumCircuit(num_qubits)
    for name, qubits, angle in operations:
        q = [wire(k) for k in qubits]
        if name == "x":
            circuit.x(q[0])
        elif name == "ry":
            circuit.ry(angle, q[0])
        elif name == "cx":
            circuit.cx(q[0], q[1])
        elif name == "cp":
            circuit.cp(angle, q[0], q[1])
        else:
            circuit.append(XXPlusYYGate(angle), q)
    return circuit
