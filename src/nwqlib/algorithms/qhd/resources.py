"""Fault-tolerant resource counts of the QHD circuit and its separate error sources.

A Plan with quantum execution already records, as cost rules
(``ResourceLaw``), its CX count and in both encodings a rotation count that
includes every rotation gate before angle classification
(``onehot_rotation_bound``, ``method.QHD._select_binary_native``). This module
adds three things that a user planning for fault-tolerant hardware needs
without compiling a paper-scale circuit:

- the number of arbitrary rotations of the built circuit after angle
  classification, counted from the Plan's blocks and preparation for the
  one-hot encoding (``rotation_population``) and from the computed angles of
  a binary circuit (``_binary_population``).
- for an explicit total synthesis budget, the Clifford replacements that the
  budget pays for, the per-rotation allowance and a leading-order T estimate
  (``synthesis_projection``).
- the error sources of one circuit, each named separately with its own status
  (``circuit_resources``), and the totals of an augmented-Lagrangian run or a
  box refinement over its circuits and shots (``run_resources``).

The counts describe a stated decomposition, not a compiler output. Each
gate of the built circuit is expanded by its Qiskit 2.6.0 definition, or by
NWQLib's own phase-diagonal multiplexor, into Clifford gates and
single-axis rotations (``Rz``, ``Ry``, the phase gate
``P(phi) = exp(i phi/2) Rz(phi)``), before any cross-gate simplification or
routing. A single-axis rotation whose binary64 angle equals the binary64
value of a conventional Clifford angle is not counted, one that equals the
binary64 value of ``pi/4`` or ``-pi/4`` is an exact T gate, and every other
nonzero angle is an arbitrary rotation (``resources.records.CLIFFORD_ANGLES``
and ``T_ANGLES``, the classification of the library's resource totals). The
comparison is exact, so it describes the binary64 angles of the built
circuit. Nothing is counted as Clifford because it is near a Clifford angle.
That choice is the budgeted replacement of ``synthesis_projection``, which
describes an approximated construction and says so.

Liu et al., arXiv:2607.16996v1, Sec. VI A, count ``Rz`` gates after Qiskit's
optimization level 0 and replace every rotation within an angle threshold of
0, ``+-pi/2`` or ``pi`` by a Clifford for their encoding comparison. Their
analysis script (``experiments/res_ana/analyze_periodic_qasm_stats.py`` of
the authors' repository) sets that threshold to ``1e-12``. That fixed rule
serves one count. Its error per replacement is about ``5e-13``, but its
total grows with the number of replacements and is counted in no budget.
NWQLib therefore derives its threshold from the user's synthesis budget
instead, so every replacement it makes is counted in that same budget, and
the count of the built circuit uses no tolerance at all. The same authors
divide a total synthesis budget ``1e-4`` evenly over the remaining rotations
of each benchmark circuit (Sec. VI B). The even split is kept as the rule, because
it minimizes the logarithmic synthesis cost for a fixed number of rotations
(``synthesis_projection``). Their numerical budget is a benchmark choice, so
NWQLib has no default budget and the user states one.

References:
    Equation, theorem, section and page numbers in this module refer to the version that
    each entry names first, unless the text names another version.

    Ross, N. J., & Selinger, P. (2016). Optimal ancilla-free Clifford+T approximation of
    z-rotations. Quantum Information and Computation, 16(11–12), 901–953.
    arXiv:1403.2975v3
"""

from collections import Counter
from fractions import Fraction
from math import frexp, inf, isfinite, log2, nextafter, pi
from typing import Literal

import numpy as np
from pydantic import model_validator

from nwqlib._limits import exceeds
from nwqlib.core.records import ContentID, Float64, Nonnegative, Record, Source, Text
from nwqlib.evidence import Evidence
from nwqlib.operators.access import Count
from nwqlib.resources.records import CLIFFORD_ANGLES, T_ANGLES, ResourceLaw
from .binary import _integer_storage
from .circuit_errors import _PI_LOW, _PI_UP
from .evolution_bounds import QHDEvolutionBound, _upward, evolution_bound
from .validation import _normal_range

# Leading coefficient a of the typical Ross-Selinger T count
# 3 log2(1/eps) + O(log log(1/eps)) of one single-qubit Rz approximated to
# operator error eps (Ross and Selinger, arXiv:1403.2975v3). No finite
# intercept is supported by that result or by NWQEC 0.1.2's documentation,
# so the estimate uses the leading term alone (intercept 0). One QHD instance
# compiled by NWQEC 0.1.2 at a total budget of 1e-4 gave 348 T against the
# estimate 392.9 (docs/algorithms/qhd_resources.md, "Fault-tolerant resources", gives
# the instance), a model discrepancy, not an error bar. That comparison ran
# on 2026-09-26 with Python 3.12.14, Qiskit 2.5.2 and NWQEC 0.1.2 on macOS
# arm64. Registered in
# docs/ENGINEERING_CONSTANTS.md. Revisit with a qualified synthesis law.
T_PER_PRECISION_BIT = 3

T_ESTIMATE_SOURCE = Source(
    name="qhd.t_estimate",
    version="1",
    domain="leading-order T count of the budgeted Clifford+T synthesis of the QHD circuit",
    reference="Ross and Selinger arXiv:1403.2975v3 leading term 3 log2(1/eps), intercept 0; equal split",
)


def _mcx_rotations(controls):
    """Return ``(arbitrary, t)``, the rotations of Qiskit's ``synth_mcx_n_dirty_i15`` on ``controls`` controls.

    One control is a CX. Two controls give the seven-T Toffoli. Three give
    Qiskit's C3X with fifteen phases of ``+-pi/8``, arbitrary rotations in
    this classification. From k >= 4 controls each of two passes holds one
    seven-T Toffoli, one four-T relative-phase Toffoli and ``k - 3``
    action/reset pairs of four T each, ``2 (7 + 4 + 4 (k - 3)) = 8 k - 2`` T
    (qiskit/qiskit 2.6.0, ``crates/synthesis/src/multi_controlled/mcx.rs``).
    """
    if controls == 1:
        return 0, 0
    if controls == 2:
        return 0, 7
    if controls == 3:
        return 15, 0
    return 0, 8 * controls - 2


def _normal_scaling(magnitude, s, name):
    """For positive ``magnitude``, raise unless ``magnitude * 2**-s`` is finite
    and at least ``2**-1022``, compared by exponents without scaling.
    Zero is accepted only when ``s <= 1021``.

    With ``magnitude = m 2**e``, ``0.5 <= m < 1`` (``frexp``),
    ``magnitude >= 2**(s - 1022)`` holds exactly when ``e - 1 >= s - 1022``.
    """
    if not (isfinite(magnitude) and frexp(magnitude)[1] - 1 >= s - 1022):
        raise ValueError(f"{name} scaled by 2**-{s} lies outside the normal binary64 range that the rotation "
                         "census and the error ledger assume")


def _projector_slots(block):
    """Return ``(slots, fixed_arbitrary, fixed_t)`` of one number-projector block of the built circuit.

    The block applies ``exp(-i a (prod n - I/2**s))`` on s qubits as the
    phase ``P(-a)`` on the all-ones state (``pauli_evolution.append_number_projector_phase``).
    ``slots`` maps rotation magnitudes to their multiplicities. Its keys are
    the magnitudes of the parameter-dependent angles, each an exact
    power-of-two scaling of the stored angle a, and from s = 6 those of the
    fixed angles of the CRX gates.

    - s = 1: ``P(-a)``, one rotation at ``|a|``.
    - s = 2: ``CP(-a)`` decomposes into two CX and three phases at ``+-a/2``.
    - 3 <= s <= 5 with ``MCPhaseGate``: Qiskit's ``synth_mcp_noaux_v24``
      produces MCRZ gates with ``k = s - 1, ..., 1`` controls and one final
      phase. With ``lambda_k = -a/2**(s - 1 - k)``, an MCRZ with ``k >= 2``
      controls has four rotations at ``+-lambda_k/4``, magnitude
      ``|a|/2**(s + 1 - k)``, and two MCX gates on each of ``ceil(k/2)`` and
      ``floor(k/2)`` controls (``_mcx_rotations``). The CRZ (k = 1) has two
      rotations and the final phase one, all three at ``|a|/2**(s - 1)``.
      The parameter-dependent rotations number ``4 s - 5``.
    - s >= 6 with ``MCPhaseGate``: Qiskit's ``synth_mcp_noaux_sp22`` with
      ``n = s - 1`` controls applies ``2 n - 1`` CP and ``2 (n - 1)**2`` CRX
      gates. The CP angles are ``+-a/2**k`` for ``k = 1, ..., n - 1``, once
      per sign, and ``a/2**(n - 1)`` once more. A CP decomposes into three
      phases at half its angle, so the CP gates give six rotations at
      ``|a|/2**m`` for ``m = 2, ..., s - 2`` and nine at ``|a|/2**(s - 1)``,
      ``6 s - 9`` in total. The CRX angles are fixed: ``+-pi`` once per sign
      and ``+-pi/2**j``, ``2 (n - j) - 1`` times per sign, for
      ``j = 1, ..., n - 2``. A CRX decomposes into two RY at half its angle
      between Clifford gates, so the CRX at ``+-pi/2**j`` add
      ``4 (2 (n - j) - 1)`` rotations at ``pi/2**(j + 1)``, in total
      ``8 s - 20`` exact T gates (j = 1) and ``4 ((s - 3)**2 - 1)``
      arbitrary rotations. The CRX at ``+-pi`` add only Clifford gates.
    - 4 <= s <= 6 with the phase-diagonal multiplexor: the phase is first
      wrapped, ``lambda = angle(exp(-i a))``, and the table
      ``(0, ..., 0, lambda)`` has one nonzero pair difference at every
      recursion level. The level with k controls holds the difference
      ``lambda/2**(s - 1 - k)``, since the pair means halve it at each level,
      and its Gray-code Walsh transform spreads it over ``2**k`` angles of
      magnitude ``|lambda|/2**(s - 1)``, so all ``2**s - 1`` rotations have
      that magnitude. The wrap is computed as the multiplexor computes it. A
      zero wrap leaves an exactly zero table and no rotation.

    For 3 <= s <= 5, ``fixed_arbitrary`` and ``fixed_t`` count the fixed
    rotations of the multi-controlled X gates, the ``+-pi/8`` phases and
    the T gates. Otherwise both are zero.

    Range check (``validation._normal_range``). The nonzero angle a
    needs ``|a| 2**-s >= 2**-1022``, which also covers the smallest
    parameter-dependent rotation magnitude of the P, CP or MCPhase
    decomposition, ``|a|/2**(s - 1)`` for s >= 3, ``|a|`` for s = 1 and
    ``|a|/2`` for s = 2, and the compensation magnitude ``|a|/2**s`` of the
    Qiskit circuit. A nonzero wrapped phase lambda of the phase-diagonal
    construction (``provider="diagonal_synthesis"``) needs
    ``|lambda| 2**-s >= 2**-1022`` for its repeated means and final child
    phase. Every scaling is then an exact power-of-two scaling of
    a normal number. Otherwise this raises, at planning and when the rotation
    classification is performed again.
    """
    s, a = len(block.support), abs(block.angle)
    _normal_scaling(a, s, f"the angle {block.angle!r} of the number projector on {s} qubits")
    if block.provider == "diagonal_synthesis":
        from nwqlib.subroutines.hamiltonian_evolution.pauli_evolution import wrapped_projector_phase

        wrapped = wrapped_projector_phase(block.angle)
        if wrapped == 0.0:
            return {}, 0, 0
        _normal_scaling(wrapped, s, f"the wrapped phase {wrapped!r} of the projector diagonal on {s} qubits")
        return {wrapped / 2 ** (s - 1): 2**s - 1}, 0, 0
    if s == 1:
        return {a: 1}, 0, 0
    if s == 2:
        return {a / 2: 3}, 0, 0
    if s >= 6:
        n = s - 1
        slots = Counter({a / 2**m: 6 for m in range(2, s - 1)})
        slots[a / 2 ** (s - 1)] += 9
        for j in range(1, n - 1):
            slots[pi / 2 ** (j + 1)] += 4 * (2 * (n - j) - 1)
        return slots, 0, 0
    slots = Counter({a / 2 ** (s - 1): 3})
    fixed_arbitrary = fixed_t = 0
    for controls in range(2, s):
        slots[a / 2 ** (s + 1 - controls)] += 4
        for half in ((controls + 1) // 2, controls // 2):
            arbitrary, t = _mcx_rotations(half)
            fixed_arbitrary += 2 * arbitrary
            fixed_t += 2 * t
    return slots, fixed_arbitrary, fixed_t


class RotationPopulation(Record):
    """The arbitrary rotations and exact T gates of one built QHD circuit.

    Attributes:
        magnitudes: ``(|angle|, multiplicity)`` of the arbitrary rotations,
            one entry per distinct magnitude, in increasing magnitude. The
            sign does not enter the classification or the Clifford distance.
        exact_t: Exact T and T-inverse occurrences.
    """

    magnitudes: tuple[tuple[Nonnegative, Count], ...]
    exact_t: Count

    @property
    def arbitrary_rotations(self):
        """Number of arbitrary rotation occurrences, the sum of the multiplicities."""
        return sum(count for _, count in self.magnitudes)


def rotation_population(reconstruction, preparation, blocks):
    """Classify every single-axis rotation of the built one-hot circuit, from its blocks and the Plan's preparation.

    The classification reads the circuit as built, so rotations that
    ``rotation_threshold`` removed are absent (their error is bounded by the
    ``rotation_pruning`` entry of the error sources, not proved zero), and
    exact-zero angles add no gate. Per block kind:

    - Fused hopping ``XXPlusYYGate(theta)`` on one link, with theta twice
      the stored angle ``fl(2 dt c)`` (``pauli_evolution._hopping_parameter``):
      Qiskit's definition holds two ``Ry(-theta/2)`` between Clifford gates
      and two ``Rz(+-beta)`` at ``beta = 0``, and halving theta returns the
      stored angle exactly, so the link has two rotations at the stored
      ``|angle|``.
    - Number projector: ``_projector_slots``.
    - Structured one-hot preparation, the amplitude chain
      (``initial_state.append_amplitude_chain``): an X per register and, per
      chain link in the circuit, one ``CRY(theta_m)`` whose definition holds
      ``Ry(theta_m/2)`` and ``Ry(-theta_m/2)`` and two CX, followed by a CX.
      The angles come from ``initial_state.chain_angles``. For the uniform
      state the last link has ``theta = 2 atan2(r, r) = pi/2``, so its two
      rotations are exact T gates, and a zero amplitude before a positive
      tail gives ``theta = pi``, two Cliffords. ``preparation`` is
      ``QHD.init_prep``. ``"none"`` prepares nothing, and
      ``"qiskit_state_preparation"`` has no rotation count, so the caller
      does not pass it.

    Each rotation is then classified by its binary64 magnitude against the
    binary64 values of the conventional angles (module docstring). ``blocks``
    yields the circuit's kept blocks in order, derived one step at a time
    (``onehot_schedule.OneHotSchedule.blocks``), and the work is one pass
    over them and the ``d K`` preparation amplitudes.

    Range check. The classification raises when a scaling leaves the normal
    binary64 range: a projector (``_projector_slots``) or a chain parameter
    ``theta/2``, which must be normal (``validation._normal_range``), though
    the Gaussian amplitudes themselves need not be. The occurrences and chain
    links that planning keeps lie in range (``onehot_schedule`` module
    docstring, ``initial_state.chain_selection``), so the check confirms that
    the classification reads the same ones. The hopping angle is checked
    where it is formed (``onehot_schedule.hopping_layers``). Every rotation
    angle is then an exact power-of-two scaling of a normal stored angle, so
    the count is exact for the stated decomposition.
    """
    from .initial_state import chain_angles

    slots = Counter()
    fixed_arbitrary = fixed_t = 0
    for block in blocks:
        if block.kind == "kinetic":
            slots[abs(block.angle)] += 2
            continue
        projector, arbitrary, t = _projector_slots(block)
        slots.update(projector)
        fixed_arbitrary += arbitrary
        fixed_t += t
    if preparation == "structured":
        for alpha in reconstruction.initial_amplitudes:
            for theta in chain_angles(alpha):
                # Ry(theta/2) and Ry(-theta/2), and halving the doubled atan2 is exact once theta/2 is normal.
                half = _normal_range(theta / 2, "a CRY parameter theta/2 of the structured preparation",
                                     lambda theta=theta: Fraction(theta) / 2)
                slots[abs(half)] += 2
    if fixed_arbitrary:
        slots[pi / 8] += fixed_arbitrary
    magnitudes = Counter()
    exact_t = fixed_t
    for magnitude, count in slots.items():
        if magnitude in CLIFFORD_ANGLES:
            continue
        if magnitude in T_ANGLES:
            exact_t += count
        else:
            magnitudes[magnitude] += count
    return RotationPopulation(magnitudes=tuple(sorted(magnitudes.items())), exact_t=exact_t)


def _dense_diagonal_angles(phases):
    """Return the nonzero ``Rz`` angles that ``append_control_diagonal_phases`` appends for one phase table.

    The helper (``subroutines._multiplexors``) wraps every phase to
    ``(-pi, pi]`` with ``angle(exp(i phase))`` and then, level by level on
    the least-significant remaining qubit, appends one ``Rz`` multiplexor on the
    pairwise differences and keeps the pairwise means, whose multiplexor has
    the Gray-code angles ``gray_code_rotation_angles`` of the differences and
    omits an exactly zero angle. The same NumPy operations on the same values
    reproduce those angles bit for bit, so no circuit is built. An all-zero
    table and a table on no qubit give no rotation. The work is
    ``O(n 2**n)`` for n qubits.
    """
    from nwqlib.subroutines._multiplexors import gray_code_rotation_angles

    values = np.asarray(phases, dtype=float)
    if values.size < 2 or not np.any(values):
        return []
    values = np.angle(np.exp(1.0j * values))
    angles = []
    while values.size > 1:
        pairs = values.reshape(-1, 2)
        angles += [angle for angle in gray_code_rotation_angles(pairs[:, 1] - pairs[:, 0]).tolist() if angle != 0.0]
        values = pairs[:, 0] / 2 + pairs[:, 1] / 2
    return angles


def merge_angles(slots, angles, occurrences=1):
    """Add the absolute values of one block's nonzero angles in the built circuit, times ``occurrences``, to ``slots``.

    All classified angles are finite binary64 numbers. Their absolute values are
    exact. ``np.unique`` groups equal values and returns the exact
    multiplicity of each group. This is precisely the multiset used by
    ``Counter(abs(angle) for angle in angles)``, including merging +0 and -0
    if zeros are present. The functions that form the angles exclude zero
    angles. NaNs would make Python dictionary behavior and NumPy grouping
    different, and NaN angles lie outside the inputs this function supports.
    The merge costs Python work proportional to distinct magnitudes per
    block. ``np.unique`` normally sorts, so its work is O(N log N)
    comparisons in the general case, and its arrays are counted against the
    byte limit (``_admit_inspection``). ``_binary_population`` sorts the
    final magnitudes, so insertion order has no effect on its
    ``RotationPopulation``.
    """
    magnitudes, counts = np.unique(np.abs(np.asarray(angles, dtype=np.float64)), return_counts=True)
    for magnitude, count in zip(magnitudes.tolist(), counts.tolist(), strict=True):
        slots[float(magnitude)] += int(count) * int(occurrences)


def _distinct_blocks(steps):
    """Return ``(((block, occurrences), ...), kinetic)``: each distinct binary block of the Plan and its count.

    Blocks are equal when their kind, variables, exponent and synthesis are,
    which fixes the construction within one ``binary.BinaryModel``.
    ``kinetic`` counts the kinetic block occurrences.
    """
    distinct, kinetic = {}, 0
    for group in steps:
        for block in group:
            key = (block.kind, tuple(block.variables), float(block.exponent).hex(), block.synthesis)
            first, count = distinct.get(key, (block, 0))
            distinct[key] = (first, count + 1)
            kinetic += block.kind == "binary_kinetic"
    return tuple(distinct.values()), kinetic


def _unique_work(entries):
    """Return ``W_unique(N) = 2N ceil(log2 max(2, N)) + 8N``, the comparison visits counted for grouping N angles.

    A conservative count of comparison visits for ``np.unique`` when it
    sorts with a qualified introsort or merge sort, an O(N log N) upper
    bound that states this assumption on the sort (``_census_sizes``).
    """
    entries = int(entries)
    return 2 * entries * (max(2, entries) - 1).bit_length() + 8 * entries


def _dense_census_bytes(entries):
    """Return ``D_dense(E) = H0 + 112E + (16 + L(n)) floor(E/2)`` for a dense phase table of ``E = 2**n`` entries.

    A sufficient byte bound for ``_dense_diagonal_angles``,
    including its returned Python list, excluding the input phase array
    already held by the construction:

    1. ``np.asarray(phases, dtype=float)`` shares the construction's
       float64 array, which is already counted. A dtype conversion or a
       Python-list input would add its conversion buffer.
    2. In ``np.angle(np.exp(1j*values))`` the complex multiplication and
       exponential can overlap at 32E. The exponential and real argument
       array overlap at 24E.
    3. At a recursion level with m real entries, ``q = m/2``. The enclosing
       real array, difference input, copied transform array, two copied
       butterfly halves, arithmetic intermediates, index conversion and
       gathered result fit within 32E numerical bytes. The final gather can
       have ``8m + 40q = 28m`` numerical bytes. The wrapping and recursion
       numerical phases are successive.
    4. The Gray-code helper (``subroutines._multiplexors.gray_code_rotation_angles``)
       builds ``[index ^ (index >> 1) for index in range(q)]``, at most
       ``q <= E/2`` Python integers: 16 bytes per list slot, including
       capacity slack, and ``L(n)`` per integer. Small integers shared by
       CPython are counted as if independent.
    5. At most ``E - 1`` returned Python floats over all levels: referents at
       most 24E, old and replacement destination slots during growth 32E,
       the ``.tolist()`` and filtered-comprehension slots at most
       ``24q <= 12E``. ``72E`` covers these, rounded up from 68E.
    6. Steps 3 and 5 give 104E. 112E is a conservative bound for a whole
       level.

    The bound depends on the table length E even when the block reports
    zero rotations, because the helper still examines its dense phase array.
    For ``E < 2`` the helper returns immediately and H0 suffices. The array and
    Python-object allowances are qualified for 64-bit CPython 3.12.14, NumPy
    2.5.2, SymPy 1.14.0 and Pydantic 2.13.5. They are not process-RSS bounds
    and exclude allocator fragmentation, module import/code initialization
    and memory that compiled libraries allocate independently.
    """
    entries = int(entries)
    # H0 = 65536 bytes is the bookkeeping allowance BOOKKEEPING_BYTES of nwqlib.evidence._work
    # (docs/ENGINEERING_CONSTANTS.md). The other 65536 terms of this module are the same H0.
    if entries < 2:
        return 65536
    n = entries.bit_length() - 1
    if entries != 1 << n:
        raise ValueError("a binary phase table must have power-of-two length")
    return 65536 + 112 * entries + (16 + _integer_storage(n)) * (entries // 2)


def _inspection_group_sizes(steps):
    """Return ``(work, bytes)`` of grouping the Plan's blocks into distinct blocks, before grouping them.

    With B block occurrences,
    ``G = H0 + sum_occurrences [512 + 16*len(variables) + L(bit_length(max(1, B)))]``
    covers grouping keys, exponent hex strings, value pairs, counters,
    mapping resize storage, result slots and support-tuple references, and
    overcounts duplicates. The work is ``sum_occurrences [32 + 4*len(variables)]``,
    permitting support-tuple hashing/comparison visits as well as the scalar
    key operations.
    """
    blocks = sum(len(step) for step in steps)
    counter = _integer_storage(max(1, blocks).bit_length())
    work, size = 0, 65536
    for step in steps:
        for block in step:
            support_size = len(block.variables)
            work += 32 + 4 * support_size
            size += 512 + 16 * support_size + counter
    return work, size


def _census_sizes(rows, *, cp_pair, kinetic_occurrences, grouping_bytes, qft_gate_count, grouping_work):
    """Return ``(work, workspace)`` of the binary rotation classification from scalar metadata alone.

    ``rows`` has one ``(entries, diagonal_slots, occurrences, dense)`` tuple
    per distinct block u: its full phase-table length ``E_u = 2**n_u``, a
    bound ``N_u`` on its nonzero diagonal rotations, its occurrence
    multiplicity ``m_u`` and whether it is a dense diagonal. With
    ``P = 2*qft_controlled_phases(bits, cutoff)`` (``cp_pair``), the CP
    gates of the forward/inverse QFT pair, a kinetic occurrence contributes
    3P single-axis rotations, and with ``K_occ`` kinetic occurrences

    ``U_cap = P + sum_u N_u``, ``C_cap = 3P K_occ + sum_u m_u N_u``.

    ``U_cap`` bounds the distinct magnitudes, and ``C_cap`` bounds the count
    recorded at any one magnitude, the exact-T total and the total number of
    rotations. P is conservative, because many CP angles have the same
    magnitude, and it covers the zero-count keys of the QFT-half loop when
    there are no kinetic occurrences.

    Grouping uses the ``np.unique`` formulas ``B_unique(N) = 64N + H0`` and
    ``W_unique(N) = 2N ceil(log2(max(2, N))) + 8N`` (``_unique_work``). The
    merge holds the ``magnitudes.tolist()`` and ``counts.tolist()``
    arguments simultaneously while ``zip`` is consumed, which fit
    ``B_merge_lists(N) = [56 + L(bit_length(max(1, N)))] N``, with 24 + 16
    for floats and list slots plus 16 for count-list slots, and L for the
    Python counts. The product ``int(count)*occurrences``, old value, new sum
    and scalar conversions need at most a further ``4L(b_C)`` at one merge
    operation, with ``b_C = bit_length(max(1, C_cap))``. A returned dense
    list is input to grouping and stays in memory there, 40N for its floats and
    slots. Walsh angles are the construction's array and are counted with
    the model and its cache. The block-local byte bound is

    ``B_group(N) = H0 + 64N + B_merge_lists(N) + 4L(b_C)``,
    ``B_local,u = max(D_dense(E_u), 40N_u + B_group(N_u))`` (dense),
    ``B_local,u = B_group(N_u)`` (Walsh), with D_dense of
    ``_dense_census_bytes``.

    The Python objects that classify the rotations (the ``slots`` and
    ``magnitudes`` Counters with resize overlap, float keys, original and
    classified integer counts, sorted pair tuples and list, sort scratch, and
    ``RotationPopulation`` validation and construction) fit

    ``B_population(U, C) = H0 + [1024 + 4L(bit_length(max(1, C)))] U``.

    The loop keeps its previous dense ``angles`` list while evaluating the
    next one, another ``40 N_max``. The QFT-half list and its temporary
    concatenation fit ``128 (G_qft + 1)``, with ``G_qft`` the combined
    forward/inverse gate count. With the grouping bound G, computed before
    grouping (``_inspection_group_sizes``),

    ``B_census = G + 128 (G_qft + 1) + B_population(U_cap, C_cap) + 40 N_max + max_u B_local,u``.

    The work is the grouping visits, the dense formation work
    ``W_dense(E) = (8n + 32) E`` of each distinct dense block (butterflies,
    copies, Gray-index formation, gather, filtering and means, plus the
    initial scan and wrap, in the qualified array-operation/visit unit, not
    a CPU-cycle bound), ``sum_u W_unique(N_u)``, at most ``sum_u N_u`` merge
    visits, the QFT-half loop, classification of ``U_cap`` magnitudes and
    ``W_unique(U_cap)`` for the final sort. It supplements the model's own
    construction work.
    """
    # rows is an admitted small metadata sequence, not a sequence of arrays.
    unique_cap = int(cp_pair) + sum(n for _, n, _, _ in rows)
    count_cap = 3 * int(cp_pair) * int(kinetic_occurrences)
    count_cap += sum(n * multiplicity for _, n, multiplicity, _ in rows)
    count_bytes = _integer_storage(max(1, count_cap).bit_length())
    population = 65536 + (1024 + 4 * count_bytes) * unique_cap
    largest = previous_list = dense_work = merge_visits = 0
    grouping_work = int(grouping_work) + int(cp_pair)
    for entries, n, multiplicity, dense in rows:
        lists = (56 + _integer_storage(max(1, n).bit_length())) * n
        group = 65536 + 64 * n + lists + 4 * count_bytes
        local = group
        if dense:
            local = max(_dense_census_bytes(entries), 40 * n + group)
            previous_list = max(previous_list, 40 * n)
            dense_work += (8 * (entries.bit_length() - 1) + 32) * entries
        largest = max(largest, local)
        grouping_work += _unique_work(n)
        merge_visits += n
    workspace = (int(grouping_bytes) + 128 * (int(qft_gate_count) + 1)
                 + population + previous_list + largest)
    work = (grouping_work + dense_work + merge_visits
            + unique_cap + _unique_work(unique_cap))
    return work, workspace


def _admit_inspection(plan, held_bytes=0, *, classify=True):
    """Check a binary Plan's rotation classification against its QHD limits (``_admit_census``).

    Return the result of ``_admit_census`` for a binary Plan, or None for a
    one-hot Plan. Without ``classify`` no census runs, so none is admitted,
    and the result is ``(None, None, held)`` with the held bytes of the
    caller's data and the Plan's source records, beside which the model for
    the angle formation is built.
    """
    if plan.method.encoding != "binary":
        return None
    r = plan.reconstruction
    from .method import _binary_source_reservation

    method = plan.method
    specs = tuple((int(t.values.array.size), len(t.support)) for t in r.support_values)
    source, _ = _binary_source_reservation(
        len(plan.problem.variables), method.num_grid_points, specs,
        method.num_steps, method.trotter_order)
    if not classify:
        return None, None, int(held_bytes) + source
    # The source reservation already includes the table payload, which _admit_census adds again, so it
    # is subtracted here to count it once.
    payload = 8 * sum(e for e, _ in specs)
    return _admit_census(method, r.steps, r.support_values,
                         held_bytes=int(held_bytes) + source - payload)


def _admit_census(method, steps, support_values, held_bytes=0):
    """Check the binary rotation classification of ``circuit_resources`` or ``run_resources`` against the QHD limits.

    The rotation classification sorts the circuit's rotations into Clifford
    gates, exact T gates and arbitrary rotations. Before it runs, the work
    and bytes of its distinct-block grouping, the full dense-table
    angle-formation workspace, NumPy unique/grouping arrays, Python
    magnitude/count objects, final sorting and RotationPopulation validation
    are compared with the Plan's QHD limits. Dense formation is counted by
    the phase-table length even when no rotation survives. Count integers
    are sized from the total occurrence bound. The model, its construction
    cache and the caller's data in memory share the same byte limit with the
    classification. The array and Python-object allowances describe the
    named allocations of the qualified runtime. Module initialization and
    process RSS lie outside their scope.

    The grouping bytes (``_inspection_group_sizes``) are checked before the
    blocks are grouped, and that one grouping is returned for the
    classification (``_binary_population``). The work of ``_census_sizes``
    is compared with ``QHD.max_work`` before any dense formation or sort,
    and an excess raises an error that names the resource inspection. The
    returned bytes are ``held_bytes`` (the caller's data in memory), the Plan's
    support tables, 8 bytes per entry, and ``B_census``. The caller passes them to
    ``binary.BinaryModel`` as its held bytes, and the model's baseline check
    (``BinaryModel.__init__``, documented under ``construction``) adds the
    model, one current construction per table and the largest synthesis or
    use workspace and compares the sum with ``QHD.max_bytes`` before any
    array is built. For each distinct block, ``entries`` is its table length
    (``2**b`` for a kinetic block, ``2**(b |S|)`` for a potential block on
    support S), its ``diagonal_slots`` are its recorded rotations less the
    ``3P`` of its QFT pair for a kinetic block and its recorded rotations
    for a potential block, and ``dense`` states whether its synthesis is
    ``dense_diagonal``. ``circuit_resources`` applies this check only for a
    synthesis budget and ``run_resources`` only for an inner Plan that it
    classifies, since the census runs only then. The returned held
    bytes include the caller's other records in memory, source table payloads
    once and the workspace of the classification. The model baseline is
    checked against the remainder before model construction. ``method``, ``steps``
    and ``support_values`` are the binary Plan's QHD Method, step blocks
    and support tables (``_admit_inspection`` passes a Plan's), so planning
    can apply the same check before its Plan exists. It returns
    ``(distinct, kinetic, held)``, the grouping and the held bytes.

    Raises:
        ValueError: The classification exceeds the Plan's QHD work or byte limit.
    """
    from .binary import _require_bytes, qft_controlled_phases, register_bits

    held = int(held_bytes) + 8 * sum(int(t.values.array.size) for t in support_values)
    grouping_work, grouping_bytes = _inspection_group_sizes(steps)
    _require_bytes(method.max_bytes, held=held, local=grouping_bytes,
                   stage="resource inspection of the binary block grouping", later=True)
    distinct, kinetic = _distinct_blocks(steps)
    bits = register_bits(method.num_grid_points)
    synthesis = method.binary_synthesis
    phases = qft_controlled_phases(bits, synthesis.aqft_cutoff)
    rows = []
    for block, _occurrences in distinct:
        slots = block.rotations - 6 * phases if block.kind == "binary_kinetic" else block.rotations
        rows.append((1 << (bits * len(block.variables)), slots, _occurrences, block.synthesis == "dense_diagonal"))
    # The QFT pair's gates: H on each qubit, its controlled phases and, with swaps, floor(b/2) swaps, twice.
    gates = 2 * (bits + phases + (bits // 2 if synthesis.qft_bit_reversal == "swap" else 0))
    work, workspace = _census_sizes(rows, cp_pair=2 * phases, kinetic_occurrences=kinetic,
                                    grouping_bytes=grouping_bytes, qft_gate_count=gates, grouping_work=grouping_work)
    if exceeds(work, method.max_work):
        raise ValueError(
            f"QHD resource inspection of the binary rotation census requires {work} work units, "
            f"with QHD(max_work={method.max_work}). Use QHD(max_work>={work})")
    return distinct, kinetic, held + workspace


def _binary_population(model, distinct, kinetic):
    """Classify every single-axis rotation of the built binary circuit from the Plan's blocks.

    ``model`` is the Plan's ``binary.BinaryModel``, whose ``construction``
    rebuilds each block's diagonal from its stored exponent and synthesis
    exactly as ``native.append_binary_steps`` does. Per block:

    - Kinetic block: the chosen QFT and its exact inverse
      (``model.forward``, ``model.inverse``). Qiskit's ``CPhaseGate(lambda)``
      definition holds ``P(lambda/2)``, ``P(-lambda/2)`` and ``P(lambda/2)``
      around two CX, so each controlled phase at ``lambda = pi/2**r`` gives
      three rotations of magnitude ``pi/2**(r+1)``, exact T gates for r = 1.
      H and swaps are Clifford. The cutoff of an approximate QFT has already
      removed the dropped phases from the gate list.
    - Walsh diagonal: one ``Rz(theta_m)`` per kept mask, as a single ``Rz``,
      inside ``RZZGate`` or between parity CX (``apply_pauli_rotation``).
    - Dense diagonal: the nonzero multiplexor angles
      (``_dense_diagonal_angles``). The recorded rotation count
      ``2**n - 1`` includes omitted zero angles.

    The structured binary preparation is an H layer and adds no rotation.
    Each magnitude is classified against the binary64 values of the
    conventional angles (module docstring). Every angle reaches its gate
    unchanged or, in a controlled phase, halved exactly in the normal range.
    The work is one synthesis of every block of the Plan, the transforms
    that planning performed, and for a dense diagonal on n qubits the
    ``O(n 2**n)`` Gray-code angles of each distinct block, which planning
    does not form, with no circuit.

    Each distinct block, keyed by kind, variables, exponent and synthesis,
    is synthesized once and its angles are merged with its occurrence
    multiplicity (``merge_angles``), so equal second-order halves are counted
    twice from one construction. ``_admit_inspection`` checks this
    classification against the QHD limits before any construction and
    passes its grouping, ``distinct`` and the kinetic occurrence count
    ``kinetic`` (``_distinct_blocks``).
    """
    slots = Counter()
    halves = [abs(gate[1]) / 2 for gate in model.forward + model.inverse if gate[0] == "cp"]
    for magnitude in halves:
        slots[magnitude] += 3 * kinetic
    for block, occurrences in distinct:
        built = model.construction(block.kind, block.variables, block.exponent, block.synthesis)
        angles = built.angles if built.phases is None else _dense_diagonal_angles(built.phases)
        merge_angles(slots, angles, occurrences)
    magnitudes, exact_t = Counter(), 0
    for magnitude, count in slots.items():
        if magnitude in CLIFFORD_ANGLES:
            continue
        if magnitude in T_ANGLES:
            exact_t += count
        else:
            magnitudes[magnitude] += count
    return RotationPopulation(magnitudes=tuple(sorted(magnitudes.items())), exact_t=exact_t)


def _onehot_census_bytes(method, reconstruction):
    """Return (source, local), the bytes of a one-hot rotation classification.

    Source tables, initial vectors, step rows and the schedule record follow
    the byte counts of planning (the table metadata of
    ``method._support_table_bytes``, the initial vectors of
    ``method._initial_state_bytes``, ``_STEP_BYTES`` and ``_BLOCK_BYTES``, as
    in ``method._binary_source_reservation``), and the classification derives
    the blocks of one step at a time with the transient storage of
    ``onehot_schedule.derivation_bytes`` (``rotation_population``). The local bytes of the
    classification use the qualified rate 1024+4*L(bit_length(C)) per
    possible magnitude, with C bounding the total rotation multiplicity. The rate covers Counter
    keys/counts, sorting and RotationPopulation construction. Further
    buffers of the caller in memory are passed separately as held_bytes.

    U counts possible distinct magnitudes and C total rotation or T
    occurrences, before the classification allocates memory. Each kinetic block adds
    at most one magnitude and two rotations. A diagonal projector on s qubits
    adds at most one magnitude and ``2**s - 1`` rotations. An MCPhase
    projector adds at most ``max(1, s-1, 2s-5)`` magnitudes, and ``16 s**2``
    bounds its rotations and T gates. Up to s = 5 it has at most ``max(1, s-1)``
    parameter-dependent magnitudes, and its fixed arbitrary rotations share
    the magnitude pi/8, for which one key is reserved globally.
    ``_projector_slots`` has at most ``4s - 5`` parameter rotations at
    3 <= s <= 5, and for each ``controls`` value the two copies on each half
    contribute at most ``16 controls`` fixed rotations or T gates, since
    ``_mcx_rotations(h)`` totals at most ``8h``. Summing controls from 2 to
    s-1 gives less than ``8 s**2`` with the parameter rotations, and
    ``16 s**2`` also covers s = 1 and 2. From s = 6 it has ``s - 2``
    parameter magnitudes and ``s - 3`` fixed ones, and its rotations total
    ``4 s**2 - 10 s + 3``. Structured preparation adds at most
    ``d(K-1)`` magnitudes and ``2d(K-1)`` rotations. The ``"none"``
    preparation adds none. ``L(b) = 32 + 4 ceil(max(1,b)/30)`` is
    ``binary._integer_storage``. The source byte count includes the table
    payload once, the table metadata ``65536 + 6144T + (24 + L(b_d))M +
    256d``, the initial vectors ``8dK + 357d + 64``, ``_STEP_BYTES`` per
    schedule row, ``_BLOCK_BYTES`` for the schedule record and each of its
    providers, and the derivation storage. The counts above take the kept blocks by
    kind and support size from ``QHDOneHotSchedule``.
    These are engineering allowances on CPython 3.12.14 and NumPy 2.5.2 for
    the named objects, not bounds on process RSS or on the internal
    allocations of symbolic or quantum SDK libraries.
    """
    from .binary import _integer_storage
    from .method import _BLOCK_BYTES, _STEP_BYTES
    from .onehot_schedule import derivation_bytes

    r = reconstruction
    schedule = r.onehot
    providers = {p.support_size: p.provider for p in schedule.providers}
    d, k = len(r.initial_amplitudes), method.num_grid_points
    preparation = method.init_prep == "structured"
    unique = 1 + (d * (k - 1) if preparation else 0) + schedule.hopping_blocks
    count = (2 * d * (k - 1) if preparation else 0) + 2 * schedule.hopping_blocks
    for s, blocks in schedule.projector_blocks:
        if not blocks:
            continue
        if providers[s] == "diagonal_synthesis":
            unique += blocks
            count += blocks * ((1 << s) - 1)
        else:
            unique += blocks * max(1, s - 1, 2 * s - 5)
            count += blocks * 16 * s * s
    t = len(r.support_values)
    indices = sum(len(table.support) for table in r.support_values)
    table_metadata = (65536 + 6144 * t
                      + (24 + _integer_storage(max(0, d - 1).bit_length())) * indices
                      + 256 * d)
    source = (8 * sum(int(table.values.array.size) for table in r.support_values)
              + table_metadata + 8 * d * k + 357 * d + 64
              + _STEP_BYTES * len(r.step_weights) + _BLOCK_BYTES * (1 + len(providers))
              + derivation_bytes(k, d, providers))
    population = 65536 + (1024 + 4 * _integer_storage(max(1, count).bit_length())) * unique
    return source, population


def _admitted_onehot_population(plan, held_bytes=0):
    """Check the bytes of the classification's objects and block derivation against ``max_bytes``, then classify.

    The byte check ``held_bytes + source + local`` of
    ``_onehot_census_bytes`` compares with the Method's ``max_bytes``
    before ``rotation_population`` derives a block or creates its
    Counters. Its zero work argument makes it an
    additional byte check, not a claim that the classification performs
    zero work.
    """
    from .method import _grid
    from .onehot_schedule import OneHotSchedule

    r, method = plan.reconstruction, plan.method
    source, local = _onehot_census_bytes(method, r)
    method._admit(0, int(held_bytes) + source + local, stage="one-hot rotation census")
    schedule = OneHotSchedule.of(r, method, _grid(plan))
    blocks = (block for step in range(len(r.step_weights)) for block in schedule.blocks(step))
    return rotation_population(r, method.init_prep, blocks)


def _plan_population(plan, held_bytes=0):
    """Return the ``RotationPopulation`` of the circuit of a quantum QHD Plan, for either encoding.

    A binary rotation classification is first checked against the QHD
    limits (``_admit_inspection``) with the caller's data in memory
    ``held_bytes``, and its model is built within the bytes set aside there.
    A one-hot classification checks the bytes of its objects and its block
    derivation, together with its source records and the same
    ``held_bytes`` (``_admitted_onehot_population``).
    """
    from .method import _grid

    r, method = plan.reconstruction, plan.method
    if method.encoding != "binary":
        return _admitted_onehot_population(plan, held_bytes)
    distinct, kinetic, held = _admit_inspection(plan, held_bytes)
    return _binary_population(_inspection_model(_grid(plan), method, r.support_values, held), distinct, kinetic)


def _inspection_model(grid, method, support_values, held_bytes):
    """Return the Plan's ``binary.BinaryModel`` built beside ``held_bytes``, which include any classification, or raise."""
    from .binary import BinaryModel

    try:
        return BinaryModel(grid, method, support_values, held_bytes=held_bytes)
    except ValueError as error:
        raise ValueError(f"QHD resource inspection of the binary circuit: {error}. Replan with larger "
                         "QHD limits to inspect this circuit") from error


def onehot_rotation_bound(reconstruction, links):
    """Return an upper bound on the arbitrary rotations of a built one-hot circuit, without classifying an angle.

    It counts every rotation gate that ``rotation_population`` classifies:
    two per hopping link, two per chain link of a structured preparation
    (``links``) and, per number projector on s qubits, the slots of
    ``_projector_slots``: one for s = 1, three for s = 2, ``4 s - 5`` with
    the C3X phases of its multi-controlled X gates for 3 <= s <= 5, ``6 s -
    9`` with the CRX rotations for s >= 6, and ``2**s - 1`` for the
    phase-diagonal multiplexor. Clifford, T and exactly zero angles count
    too, so the bound can exceed the classified number. Rotations that
    ``rotation_threshold`` removed are not among the kept blocks and are not
    counted. The kept blocks by kind and support size and the providers
    are the Plan's ``QHDOneHotSchedule``.
    """
    schedule = reconstruction.onehot
    providers = {p.support_size: p.provider for p in schedule.providers}
    total = 2 * links + 2 * schedule.hopping_blocks
    for s, count in schedule.projector_blocks:
        if providers[s] == "diagonal_synthesis":
            slots = 2**s - 1
        elif s <= 2:
            slots = 1 if s == 1 else 3
        elif s >= 6:
            slots = 6 * s - 9 + 4 * sum(2 * (s - 1 - j) - 1 for j in range(1, s - 2))
        else:
            slots = 4 * s - 5 + sum(2 * (_mcx_rotations((c + 1) // 2)[0] + _mcx_rotations(c // 2)[0])
                                    for c in range(2, s))
        total += count * slots
    return total


def _downward(value):
    """Return the greatest binary64 number not above the exact nonnegative rational ``value``."""
    result = float(value)
    if Fraction(result) > value:
        result = nextafter(result, -inf)
    return result


def _distance_bound(angle):
    """Return the exact rational upper bound on ``d_C`` of ``Rz(angle)`` that ``clifford_distance`` describes.

    A simpler valid bound is ``|delta|/2``, because ``|sin t| <= |t|`` gives
    ``2 sin(|delta|/4) <= |delta|/2`` for every delta. It is at most 0.65
    percent above ``d_C`` for ``|delta| <= pi/4``, the largest gap at
    ``|delta| = pi/4``, where the Taylor bound is within ``5e-9`` of ``d_C``.
    The simpler bound took about 5.3 us per distinct angle magnitude against
    12.6 us, for 20,000 magnitudes drawn uniformly below ``1e-6`` and below
    ``1e-2``. On the one-hot Ackley problem of Liu et al.'s Table II
    (arXiv:2607.16996v1) at 64 points per variable, with 100 first-order
    steps to time 10 under ``CubicSchedule(s=1)``, the form of their
    Eq. (92), no rotation threshold and no state preparation, which has
    155,063 distinct magnitudes, ``synthesis_projection`` took 0.85 s
    against 1.83 s, next to 11.9 s of planning, each projection time the
    best of three runs at the budget ``E = 1e-4``. These timings ran on
    2026-09-26 with Python 3.12.14 and Qiskit 2.5.2 on an Apple M3 Max. On this instance the
    Taylor bound added about 0.98 s to projection beside 11.9 s of planning,
    and both bounds made zero replacements. The Taylor bound is used for
    its tighter error bound, which can allow more replacements in other
    circuits.
    """
    magnitude = abs(angle)
    k = round(magnitude / (pi / 2))
    exact = Fraction(magnitude)
    # |angle - k pi/2| is convex in pi, so its largest value on [pi_low, pi_up] lies at an endpoint.
    delta = max(abs(exact - k * _PI_LOW / 2), abs(exact - k * _PI_UP / 2))
    if delta > 2 * _PI_LOW:
        return Fraction(2)
    # 2 sin(y) <= 2 y (1 - y**2/6 + y**4/120) for y = delta/4 >= 0.
    y2 = (delta / 4) ** 2
    return min(Fraction(2), delta / 2 * (1 - y2 / 6 + y2 * y2 / 120))


def clifford_distance(angle):
    """Return an upper bound on ``d_C = 2 sin(|delta|/4)``, the phase-minimized distance of ``Rz(angle)`` from the nearest Clifford rotation.

    With the nearest ``k pi/2`` and ``delta = angle - k pi/2``,
    ``|delta| <= pi/4``, multiplying by the inverse Clifford leaves
    ``Rz(delta)`` with eigenvalues ``exp(+-i delta/2)``, and the best common
    phase bisects them, so
    ``min_phi ||Rz(angle) - exp(i phi) Rz(k pi/2)|| = |exp(i delta/2) - 1| = 2 sin(|delta|/4)``,
    from ``|exp(i t) - 1| = 2 |sin(t/2)|``. A replacement is admissible for
    a per-rotation allowance eps when ``d_C <= eps``, that is
    ``|delta| <= 4 arcsin(eps/2)``, about ``2 eps`` for small eps, and every
    angle is replaceable once ``eps >= 2 sin(pi/16)``.

    The value is evaluated outward and uses no library sine. k is the rounded binary64
    quotient ``|angle|/(pi/2)``. Any integer k names a Clifford rotation, and
    the common phase 0 gives ``2 |sin(delta/4)|``, so a k that misses the
    nearest multiple, as for a huge angle, only loosens the bound. ``|delta|``
    is enclosed from above in exact rational arithmetic with the binary64
    neighbors of pi, where it takes its largest value because it is convex
    in pi. For ``y = |delta|/4`` up to pi/2, where sine increases,
    ``2 sin(y) <= 2 y (1 - y**2/6 + y**4/120)``, the alternating Taylor bound
    of sine for ``y >= 0``, and a larger ``|delta|`` gets the cap 2. The
    result is converted upward. It applies to a standalone circuit, whose
    global phase is free. Using the replaced rotation inside a controlled
    gate would need phase-consistent representatives.
    """
    return _upward(_distance_bound(angle))


class QHDSynthesisProjection(Record):
    """Budgeted Clifford replacement and a leading-order T estimate for one QHD circuit.

    `circuit_resources(plan, synthesis_epsilon=E)` returns it as `synthesis`. The fields
    below are read-only.

    This record describes an approximated construction and estimates its cost. The
    built circuit is unchanged, and replaced rotations are Cliffords only in that
    approximated construction. With N arbitrary rotations, every rotation whose
    distance from the nearest Clifford rotation is at most `q = E/N` becomes that
    Clifford, and the remaining budget is split evenly over the M rotations left.

    The T estimate is `T_exact + 3 M log2(1/epsilon_rot)`, the leading term of the
    typical count of Ross and Selinger (2016) with intercept zero. It treats the
    circuit's angles as typical Ross-Selinger instances. QHD's angles repeat and are
    structured, so a large rotation count gives the estimate no statistical support.
    The estimate carries no error bar. The guide's
    [fault-tolerant resources](../../algorithms/qhd_resources.md#fault-tolerant-resources) section
    derives the rule.

    Attributes:
        epsilon: E, the total operator-norm allowance of one circuit execution for
            Clifford replacement plus rotation synthesis.
        candidates: N, the number of arbitrary rotations of the built circuit, each a
            candidate for Clifford replacement.
        threshold: `q = E/N`, the initial per-rotation allowance, rounded downward, None
            when N is zero.
        replaced: Number of arbitrary rotations replaced by Cliffords, those whose
            distance bound `2 sin(|delta|/4)` is at most q, with delta the angle minus
            the nearest multiple of `pi/2`.
        replacement_error: `E_C`, the exact sum of the distance bounds of the replaced
            rotations, rounded upward.
        rotations: `M = N - replaced`, the rotations left to synthesize.
        rotation_epsilon: Per-rotation allowance obtained by rounding E minus the
            recorded `replacement_error` downward, dividing that remaining allowance by M
            exactly, and rounding downward again. None when M is zero. The recorded
            replacement error plus M times this allowance is at most E.
        exact_t: T and T-inverse occurrences of the built circuit, which need no
            synthesis and spend no budget.
        t: The T estimate as a cost rule, a `ResourceLaw` with metric `t`, basis
            `clifford_t`, interpretation `estimate` and precision E, or None.
        t_unavailable: Why there is no estimate, for example a per-rotation budget of 1
            or more, where the logarithmic model does not apply, or None.
    """

    epsilon: Nonnegative
    candidates: Count
    threshold: Nonnegative | None
    replaced: Count
    replacement_error: Nonnegative
    rotations: Count
    rotation_epsilon: Nonnegative | None
    exact_t: Count
    t: ResourceLaw | None
    t_unavailable: Text | None

    @model_validator(mode="after")
    def _population(self):
        if self.epsilon <= 0 or self.rotations != self.candidates - self.replaced:
            raise ValueError("a synthesis projection needs a positive budget and M = N - replaced")
        if (self.threshold is None) != (self.candidates == 0) or (
            self.rotation_epsilon is None) != (self.rotations == 0):
            raise ValueError("the threshold needs candidates and the rotation allowance remaining rotations")
        if (self.t is None) == (self.t_unavailable is None):
            raise ValueError("a synthesis projection has a T estimate or the reason it has none")
        return self


def synthesis_projection(population, epsilon):
    """Replace the rotations that the budget pays for, split the rest evenly and estimate the T count.

    Rule, for N arbitrary rotations sharing the total allowance E, with B
    the replacement set and ``M = N - |B|`` remaining rotations:

    1. For N > 0, test each candidate replacement against ``q = E/N`` in
       exact rational arithmetic.
    2. Let C be the exact sum of the distance bounds of the replaced
       rotations and record ``E_C = up64(C)``. Form ``R = down64(E - E_C)``
       from an exact subtraction.
    3. For M > 0 remaining rotations, record ``eps = down64(R/M)`` after
       exact division. If M = 0 no per-rotation tolerance is needed. If N = 0
       the threshold is also None. A positive M with eps = 0 raises ValueError.

    The threshold and the distance bounds of the replaced rotations are
    exact rationals. Their sum C is at most |B| E/N. The recorded
    replacement_error is C rounded upward. Since E is representable, that
    recorded error is at most E. The remaining allowance is E minus the
    recorded error, formed exactly and rounded downward. Dividing it by M
    and rounding downward gives the recorded rotation_epsilon. Thus the
    recorded replacement error plus M recorded per-rotation allowances is
    at most E. The exact unrounded allocation is at least E/N, while the
    recorded share may be slightly smaller because of rounding. Because the
    distance is an upper bound, a rotation near the threshold can remain
    among the rotations to synthesize, which costs T gates but adds no error
    outside the budget. Exact T gates spend no budget. Rotations that
    ``rotation_threshold`` pruned are not among the N rotations, and their
    error stays in the pruning entry, so no error is counted twice. Dividing
    the original E by M while also counting a nonzero ``E_C`` would exceed
    the budget.

    Even split. For a fixed number M > 0 of rotations and remaining real
    allowance R with 0 < R < M, minimize ``sum_j [a log2(1/eps_j) + beta]``
    subject to ``0 < eps_j < 1`` and ``sum_j eps_j <= R``, with a > 0. The
    objective decreases with each eps_j, so a real optimum uses the full
    allowance. Strict convexity and Jensen's inequality give the unique real
    allocation ``eps_j = R/M`` and cost at least ``M[a log2(M/R) + beta]``.
    The downward rounding of the recorded values can leave unused margin and
    does not claim an optimum over binary64 allocations. Discrete
    replacement choices, integer synthesis costs and cross-gate cancellation
    can change the global optimum, and this rule is a sufficient zero-T
    replacement rule, not that larger optimization.

    Estimate. ``T = T_exact + M a log2(1/eps)`` with ``a = T_PER_PRECISION_BIT``
    and intercept 0, the leading term of the Ross-Selinger count
    (arXiv:1403.2975v3). It treats the circuit's angles as typical
    Ross-Selinger instances. A large rotation count gives no
    law-of-large-numbers justification, because QHD's angles repeat and are
    structured, and the estimate carries no error bar. The model applies to
    allowances below 1. With no rotation left the count is the exact T count
    of the decomposition. The estimate describes synthesis of the stated
    decomposition before final compiler optimization. A compiler's own
    cleanup, grouping and angle transport are not modeled, and the requested
    budget is never an achieved error (docs/algorithms/qhd_resources.md,
    "Fault-tolerant resources").

    Raises:
        ValueError: ``epsilon`` is not a positive finite number, or the
            allowance ``(E - E_C)/M`` of the remaining rotations lies below
            the smallest positive binary64 number, which the record cannot
            state without rounding it up to an allowance above the budget.
    """
    epsilon = float(epsilon)
    if not 0 < epsilon < float("inf"):
        raise ValueError("synthesis_epsilon must be a positive finite total operator-norm budget")
    candidates = population.arbitrary_rotations
    threshold = Fraction(epsilon) / candidates if candidates else None
    replaced, charge = 0, Fraction(0)
    for magnitude, count in population.magnitudes:
        distance = _distance_bound(magnitude)
        if distance <= threshold:
            replaced += count
            charge += count * distance
    rotations = candidates - replaced
    # Publish E_C = up64(C) first, then allocate down64(E - E_C) so the stored fields compose within E.
    replacement_error = _upward(charge)
    remaining = _downward(Fraction(epsilon) - Fraction(replacement_error))
    rotation_epsilon = _downward(Fraction(remaining) / rotations) if rotations else None
    if rotation_epsilon == 0:
        raise ValueError(f"synthesis_epsilon={epsilon!r} leaves each of the {rotations} remaining rotations an "
                         "allowance below the smallest positive binary64 number 2**-1074. Give a larger budget")
    assumptions = (
        f"total budget {epsilon!r} for Clifford replacement plus synthesis of one circuit execution, "
        "replacement at the initial per-rotation allowance and an even split of the rest",
        f"leading-order Ross-Selinger count {T_PER_PRECISION_BIT} log2(1/eps) per remaining rotation, "
        "intercept 0, the circuit's angles treated as typical instances",
        "stated decomposition before cross-gate optimization; compiler cleanup, grouping and angle "
        "transport not modeled",
    )
    t, reason = None, None
    if rotations == 0:
        t = ResourceLaw(metric="t", basis="clifford_t", value=population.exact_t, interpretation="exact",
                        evidence=Evidence(kind="proved_relation", source=T_ESTIMATE_SOURCE),
                        precision=Float64(value=epsilon), synthesis=T_ESTIMATE_SOURCE, assumptions=assumptions)
    elif rotation_epsilon < 1:
        # T = T_exact + M a log2(1/eps), the leading-order estimate at the even split. The negated
        # logarithm stays finite where the reciprocal of a subnormal allowance overflows.
        value = population.exact_t + T_PER_PRECISION_BIT * rotations * -log2(rotation_epsilon)
        t = ResourceLaw(metric="t", basis="clifford_t", value=Float64(value=value), interpretation="estimate",
                        evidence=Evidence(kind="numerical_estimate", source=T_ESTIMATE_SOURCE),
                        precision=Float64(value=epsilon), synthesis=T_ESTIMATE_SOURCE, assumptions=assumptions)
    else:
        reason = (f"the per-rotation allowance {rotation_epsilon!r} is not below 1, where the logarithmic "
                  "synthesis model does not apply")
    return QHDSynthesisProjection(
        epsilon=epsilon, candidates=candidates, threshold=None if threshold is None else _downward(threshold),
        replaced=replaced, replacement_error=replacement_error, rotations=rotations, rotation_epsilon=rotation_epsilon,
        exact_t=population.exact_t, t=t, t_unavailable=reason,
    )


ErrorSourceName = Literal[
    "kinetic_model", "time_ordering", "midpoint_quadrature", "coefficient_rounding", "product_formula", "aqft", "angle_formation",
    "rotation_pruning", "gate_parameters", "diagonal_wrap", "identity_phase", "state_preparation",
    "clifford_replacement", "synthesis", "compiler",
]


class QHDErrorSource(Record):
    """One source of error of a QHD circuit against its finite model, with its own status.

    `circuit_resources` returns one per source in `error_sources`. The fields below are
    read-only. The `kinetic_model` source instead compares that finite model with the
    finite-difference one.

    The status of a source is one of these:

    - A `bound` is an upper bound on the operator-norm change that the source causes,
      or on the state 2-norm change for the preparation.
    - An `estimate` is a value without that guarantee, which `description` explains.
    - A `requested` value is a budget the user asked for, never an achieved error.
    - An `unavailable` source has no value and says why.
    - `not_applicable` names a source that this construction does not have.

    The sources add by telescoping only when each compares adjacent stages of one chain
    ([`circuit_resources`][nwqlib.algorithms.qhd.resources.circuit_resources] lists the
    stages). The record forms no combined total.

    Attributes:
        name: The source, one of the stages that `circuit_resources` lists.
        status: `bound`, `estimate`, `requested`, `unavailable` or `not_applicable`, as
            above.
        value: The value, None exactly for `unavailable` and `not_applicable`.
        description: What the value compares and on what it rests.
    """

    name: ErrorSourceName
    status: Literal["bound", "estimate", "requested", "unavailable", "not_applicable"]
    value: Nonnegative | None = None
    description: Text

    @model_validator(mode="after")
    def _value(self):
        if (self.value is None) != (self.status in ("unavailable", "not_applicable")):
            raise ValueError("an error source has a value exactly when its status is not unavailable or "
                             "not_applicable")
        return self


class QHDCircuitResources(Record):
    """Fault-tolerant resources and error sources of one QHD circuit, from `circuit_resources`.

    [`circuit_resources`][nwqlib.algorithms.qhd.resources.circuit_resources] returns it
    for a quantum QHD [Plan](../../glossary.md#plan). All counts are per circuit
    execution. Shots and outer rounds multiply them, and
    [`run_resources`][nwqlib.algorithms.qhd.resources.run_resources] gives these
    totals. The fields below are read-only.

    Attributes:
        plan_id: Content hash of the Plan.
        arbitrary_rotations: Arbitrary rotations of the built circuit, classified
            exactly by angle, from the Plan's blocks for one-hot and from the computed
            block angles for binary, or None when there is no synthesis budget, in
            which case no angle is classified.
        exact_t: Exact T and T-inverse occurrences of the built circuit, or None when
            there is no synthesis budget.
        rotation_law: The Plan's `arbitrary_rotations` count, a cost rule
            (`ResourceLaw`). It counts the rotation gates before angle
            classification, so Clifford, T and exactly zero angles are included,
            and it is an upper bound on `arbitrary_rotations`.
        synthesis: The budgeted Clifford replacement and T estimate, a
            [`QHDSynthesisProjection`][nwqlib.algorithms.qhd.resources.QHDSynthesisProjection],
            or None when there is no synthesis budget.
        evolution: Splitting and schedule bounds, a
            [`QHDEvolutionBound`][nwqlib.algorithms.qhd.evolution_bounds.QHDEvolutionBound].
        error_sources: The replacement of the finite-difference kinetic operator by the
            finite model's kinetic operator (`kinetic_model`), then every error source of
            the circuit against the finite model, in stage order, each a
            [`QHDErrorSource`][nwqlib.algorithms.qhd.resources.QHDErrorSource].
    """

    plan_id: ContentID
    arbitrary_rotations: Count | None
    exact_t: Count | None
    rotation_law: ResourceLaw
    synthesis: QHDSynthesisProjection | None
    evolution: QHDEvolutionBound
    error_sources: tuple[QHDErrorSource, ...]


def _native_plan(plan):
    """Return the Plan's rotation count after checking that it builds a quantum QHD circuit with one."""
    if plan.execution != "quantum":
        raise ValueError("fault-tolerant QHD resources describe a native circuit; plan with execution='quantum'")
    laws = [law for selection in plan.construction.selections for law in selection.resource_laws
            if law.metric == "arbitrary_rotations"]
    if len(laws) != 1:
        raise ValueError("the selected state preparation has no rotation law; init_prep="
                         "'qiskit_state_preparation' synthesizes an arbitrary amplitude vector per variable")
    return laws[0]


def _one_hot_sources(entry, r, method, grid):
    """Return the one-hot error sources from ``angle_formation`` through ``state_preparation`` (``circuit_resources``)."""
    from .circuit_errors import block_errors, phase_allowance, preparation_error

    counts = block_errors(r)
    phase = phase_allowance(r, method, grid, counts)
    omitted = r.range_omissions
    return [
        entry("angle_formation", "bound", counts["formation"],
              "stored angles of the kept hopping and projector blocks against their intended exponents"),
        entry("aqft", "not_applicable", None, "the one-hot circuit applies no Fourier transform"),
        entry("rotation_pruning", "bound", counts["omitted"],
              f"blocks omitted by rotation_threshold ({r.dropped_count} nonzero rotations) or below the normal "
              f"binary64 range ({omitted.projectors} projector occurrences), at their exact intended exponents"),
        entry("gate_parameters", "bound", counts["hopping"],
              "fused hopping gate parameter against twice the stored angle, and exact power-of-two scalings of "
              "the projector and chain angles"),
        entry("diagonal_wrap", "unavailable", None,
              f"phase wrap of {counts['dense']} phase-diagonal projector blocks, with no qualified error bound "
              "for NumPy's complex exponential and argument")
        if counts["dense"] else entry("diagonal_wrap", "not_applicable", None,
                                      "no projector uses the phase-diagonal provider"),
        entry("identity_phase", "bound", phase, "native global-phase bookkeeping against the exact identity "
              "phase, the ledger and native assignment allowances plus 21u per phase-diagonal child"
              + (", with the identity phases of contributions omitted below the normal binary64 range "
                 f"({omitted.identity_events} events)" if omitted.identity_events else "")),
        entry("state_preparation", "estimate", preparation_error(r, method, grid),
              "structured chain against the exact product target, first order in the chain's rounding"
              + (", plus the exact charge of chain links omitted below the normal binary64 range "
                 f"({sum(a - b for a, b, _ in omitted.chains)} links)" if any(c for _, _, c in omitted.chains)
                 else ""))
        if method.init_prep == "structured" else
        entry("state_preparation", "not_applicable", None, "init_prep='none' prepares no state"),
    ]


def _binary_sources(entry, r, method, grid, model):
    """Return the binary error sources from ``angle_formation`` through ``state_preparation`` (``circuit_resources``)."""
    from .binary import register_bits
    from .circuit_errors import binary_angle_formation, binary_phase_allowance

    phase = binary_phase_allowance(r, method, grid)
    formation = binary_angle_formation(r, method, grid, model)
    dense = sum(block.synthesis == "dense_diagonal" and block.rotations > 0 for group in r.steps for block in group)
    omitted = r.range_omissions
    # Omitted nonidentity coefficients enter angle_formation, omitted identity coefficients the Walsh formation.
    walsh = sum(table.walsh_coefficients for table in omitted.tables)
    identities = sum(table.walsh_identity for table in omitted.tables)
    cutoff = method.binary_synthesis.aqft_cutoff
    exact_qft = cutoff is None or cutoff >= register_bits(grid.num_grid_points) - 1
    return [
        entry("angle_formation", "bound", formation,
              "computed Walsh coefficients and angles, dense phases and QFT angles from binary64 pi against the "
              "exact stored-weight split product, before pruning, under the one-ulp premise for math.sin, "
              "math.cos and NumPy's sin"
              + (f", with Walsh coefficients omitted below the normal binary64 range ({walsh})" if walsh else ""))
        if formation is not None else entry("angle_formation", "unavailable", None,
                                            "a table value, kinetic energy or coefficient is not finite"),
        entry("aqft", "not_applicable", None, "every controlled phase of the QFT is kept") if exact_qft else
        entry("aqft", "bound", r.aqft_error_bound,
              f"full stored-angle QFTs against their truncation at cutoff {cutoff}, min(2, 2 N_s d e_F) over "
              "every kinetic conjugation (binary.qft_error_bound), with at most one ulp per library sine"),
        entry("rotation_pruning", "bound", r.pruning_error_bound,
              f"half the exact sum of the |Rz| angles that rotation_threshold removed ({r.dropped_count} "
              f"rotations), plus |x c_m| of each rotation omitted below the normal binary64 range "
              f"({omitted.rotations}) and, per dense block, the largest |x v_z| of its phase entries omitted there "
              f"({omitted.dense_entries} entries), rounded upward"),
        entry("gate_parameters", "bound", 0,
              "the Walsh rotation angles and the controlled phases reach their gates unchanged, a controlled "
              "phase's definition halving its angle exactly"),
        entry("diagonal_wrap", "unavailable", None,
              f"phase wrap, recursive means and Gray-code angles of {dense} dense phase-diagonal blocks, with no "
              "qualified error bound for NumPy's complex exponential and argument")
        if dense else entry("diagonal_wrap", "not_applicable", None, "no block uses the dense phase diagonal"),
        entry("identity_phase", "bound", phase, "native global-phase bookkeeping against the exact constant "
              "phase and the intended Walsh identity phases, the ledger, Walsh formation and native assignment "
              "allowances"
              + (", with constant contributions, Walsh identity phases and Walsh identity coefficients omitted "
                 f"below the normal binary64 range ({omitted.identity_events}, {omitted.identity_phases} and "
                 f"{identities})" if omitted.identity_events or omitted.identity_phases or identities else "")),
        entry("state_preparation", "bound", 0, "the H layer prepares the uniform state exactly, the only state "
              "that the structured binary preparation admits")
        if method.init_prep == "structured" else
        entry("state_preparation", "not_applicable", None, "init_prep='none' prepares no state"),
    ]


def circuit_resources(plan, *, synthesis_epsilon=None):
    """Count the rotations of one QHD circuit, estimate its T gates and list its error sources.

    `circuit_resources(plan, synthesis_epsilon=E)` reads a QHD
    [Plan](../../glossary.md#plan) with `execution="quantum"` and the structured or no
    initial-state preparation, in either encoding. It builds, transpiles and compiles no
    circuit.

    The record holds the arbitrary rotations and exact T gates of the built circuit, the
    [`evolution_bound`][nwqlib.algorithms.qhd.evolution_bounds.evolution_bound] of its
    product formula and every error source against the finite model, each with its
    status.

    With a synthesis budget E it also replaces by Clifford gates the rotations that the
    budget pays for and estimates the T count of the rest. The estimate is the leading
    term ``T_exact + 3 M log2(1/epsilon_rot)`` of the typical count of Ross and
    Selinger (2016). Here ``T_exact`` is the `exact_t` field, M is the `rotations`
    field and ``epsilon_rot`` is the `rotation_epsilon` field of
    [`QHDSynthesisProjection`][nwqlib.algorithms.qhd.resources.QHDSynthesisProjection].

    The guide's
    [fault-tolerant resources](../../algorithms/qhd_resources.md#fault-tolerant-resources) section
    gives the replacement rule, the budget split and a comparison with a compiled count.

    **Error sources.** The list below gives them in the order of the stages they
    compare. The finite model uses the exact schedule functions with the Plan's
    [support tables](../../algorithms/qhd_guide.md#terms), objective constant and binary64
    grid spacings, and the compiled product uses the step weights stored in the Plan as
    binary64 numbers. In the list below, a stored angle or weight is such a binary64
    value, as opposed to the exact value it approximates.

    - `kinetic_model`: the replacement of the finite-difference stencil by the finite
      model's kinetic operator.
        - It is not applicable to the finite-difference model, which every one-hot
          circuit applies.
        - It is unavailable for the spectral model of a binary circuit, against which
          every later entry is measured. The two kinetic operators differ by an
          operator norm that grows as `1/h**2`, so a uniform Duhamel bound on the
          change of the state can be weak. A sharper bound through the momentum content
          of the whole trajectory
          ([Split-step classical evaluation](../../algorithms/qhd_model.md#split-step-classical-flavor))
          needs information that the record does not have.
    - `time_ordering`, `midpoint_quadrature` (not applicable under the integrated
      coefficient rule), `coefficient_rounding` and `product_formula`: the stages of
      `evolution_bound`. The coefficient residual is exact except for the quadratic
      (gamma > 0) and cubic kinetic integrals, whose first-order estimate makes it an
      estimate.
    - `angle_formation`:
        - For one-hot it compares the stored angles of the kept blocks with their
          intended exponents. It uses the a priori rounding bound `3u/(1 - 6u)` per
          radian of a hopping angle and `2u/(1 - 4u)` of a projector's traceless part
          for an angle that the construction reproduces, and the exact discrepancy
          otherwise.
        - For binary it compares every computed Walsh angle before pruning, the dense
          phases and the QFT angles formed from binary64 pi with the exact
          stored-weight split product, under the one-ulp assumption for `math.sin`,
          `math.cos` and NumPy's `sin`. The Walsh coefficients omitted below the
          normal range are included.
    - `aqft`: with a cutoff, the Plan's `aqft_error_bound`, which bounds the full
      stored-angle QFTs against their truncation. It is not applicable to the one-hot
      circuit, which applies no Fourier transform, or to a binary circuit with exact
      QFTs.
    - `rotation_pruning`:
        - For one-hot it counts the blocks the circuit omits, pruned by
          `rotation_threshold` or omitted below the normal binary64 range, at their
          exact intended exponents.
        - For binary it is the Plan's `pruning_error_bound`, half the dropped `Rz`
          angles plus the exact contributions of the rotations and dense phase entries
          omitted below the normal range.
    - `gate_parameters`:
        - For one-hot it compares the fused hopping gate's own parameter with twice the
          stored angle. It is zero, since the circuit construction doubles the stored
          angle's own product, with the projector and chain rotations exact
          power-of-two scalings of their stored angles, which planning checks to lie in
          the normal binary64 range.
        - For binary it is zero, since every angle reaches its gate unchanged or halved
          exactly.
    - `diagonal_wrap`: the phase wrap `angle(exp(-i a))` of a phase diagonal, the
      one-hot projectors on 4 to 6 qubits or the binary dense diagonals, whose circuit
      construction then forms recursive means and Gray-code angles. NumPy documents no
      uniform error constant for its complex exponential and argument, so it is
      unavailable when the circuit has such a block and not applicable otherwise.
    - `identity_phase`: the circuit's global-phase bookkeeping against the exact
      identity phase, including the identity actions omitted below the normal range.
    - `state_preparation`, which is not applicable without preparation:
        - For one-hot it compares the prepared state with the exact target, as a
          first-order estimate whose chain-cutoff contribution is exact.
        - For binary it is zero, since the H layer prepares the uniform state exactly.
    - `clifford_replacement`: `E_C` of the synthesis projection, an outward bound of the
      replaced rotations' distances from their Clifford gates, describing the
      approximated construction, not the built circuit.
    - `synthesis`: the requested allowance `E - E_C`, rounded downward, of the remaining
      rotations. NWQEC 0.1.2 applies a fixed `1e-4` angle cleanup, groups angles to four
      significant digits and passes them as decimal strings, all outside the requested
      GridSynth tolerance, so an achieved synthesis error is unavailable
      ([fault-tolerant resources](../../algorithms/qhd_resources.md#fault-tolerant-resources)).
    - `compiler`: other compiler transformations. This source is unavailable.

    For a normalized input these add by telescoping to a bound on the final state's
    2-norm error when every entry is a bound on adjacent stages. The bound is against
    the finite model when the `kinetic_model` entry is left out, and against the
    finite-difference model when it is included.

    Any common measurement then changes by at most that amount in total variation,
    capped at 1, because measurement cannot increase the trace distance
    `sqrt(1 - |<psi|psi~>|**2)` of two pure states, which is at most their
    phase-aligned 2-norm distance.

    An entry built from an estimate makes such a sum conditional on it, and an
    unavailable entry leaves it unavailable, so the record forms no total. Sampling,
    device noise and the optimization gap are outside these error sources.

    **Cost.** The one-hot work is one pass over the Plan's blocks with a few binary64
    operations per block, exact rational ones only for a block that the construction
    does not reproduce or a step that omits blocks, and the bound's pass over tables
    and steps.

    The binary work reads the Plan's Walsh phase terms and synthesizes each distinct
    block once for its angles, with the table transforms of planning. It adds the
    `O(n 2**n)` Gray-code angles of each distinct dense-diagonal block on n qubits and
    two upward reductions per table for the angle formation, and builds no circuit.

    The bytes of the binary model that forms the angles are checked against the Plan's
    `QHD.max_bytes`. With a synthesis budget, the work and bytes of classifying the
    rotations of a binary circuit are first checked against the Plan's `QHD.max_work`
    and `QHD.max_bytes`.

    **Why the entries add.** Each entry compares two adjacent whole evolutions, so the
    entries add by the triangle inequality through the intermediate evolutions, with no
    independence assumption. Within an entry, for ideal factors U_j and their
    implementations U~_j, the identity

        U~_L ... U~_1 - U_L ... U_1 = sum_j U~_L ... U~_(j+1) (U~_j - U_j) U_(j-1) ... U_1

    bounds the product's error by the sum of the factors' errors, because the unitaries
    around each difference have norm one. The preparation error adds once, because
    later unitaries keep its norm.

    Args:
        plan (Plan): A QHD Plan from `nwqlib.plan(problem, method=QHD(...))` with
            `execution="quantum"`, the default, and `init_prep`
            `"structured"` or `"none"`.
        synthesis_epsilon (float | None): Total operator-norm allowance E of one circuit
            execution for Clifford replacement plus rotation synthesis, positive and
            finite. It has no default, because a budget is the user's accuracy choice.
            Without it the record has no synthesis projection or T estimate.

    Returns:
        record (QHDCircuitResources): Per circuit execution, the rotation counts in
            `arbitrary_rotations` and `exact_t`, the T estimate in `synthesis.t`, the
            evolution bound in `evolution` and the error sources in `error_sources`.

    Raises:
        ValueError: If any of these holds:

            - the Plan is classical
            - its state preparation has no rotation count
              (`"qiskit_state_preparation"`)
            - the binary model would exceed the Plan's QHD byte limit
            - with a budget, classifying the rotations of a binary circuit would
              exceed the Plan's QHD work or byte limit with the model's baseline
            - a budget leaves a per-rotation tolerance that rounds down to zero

    Examples:
        One first-order step of `(x - 1/5)**2` on three interior grid points of
        `[-1, 1]` has 8 arbitrary rotations and 2 exact T gates. At `E = 1e-4` no
        rotation is replaced, so `epsilon_rot = 1e-4/8` and the estimate is
        `2 + 24 log2(8e4) = 392.9` T. The evolution bound is the splitting term alone,
        because `QuadraticSchedule(gamma=0.0)` makes the Hamiltonian constant.

        >>> import sympy as sp
        >>> from nwqlib import plan
        >>> from nwqlib.problems import Optimization
        >>> from nwqlib.algorithms.qhd import (
        ...     QHD, QuadraticSchedule, UniformState, circuit_resources)
        >>> x = sp.Symbol("x", real=True)
        >>> problem = Optimization(objective=(x - sp.Rational(1, 5))**2,
        ...                        variables=(x,), bounds=((-1.0, 1.0),))
        >>> method = QHD(num_grid_points=3, total_time=0.17, trotter_order=1,
        ...              schedule=QuadraticSchedule(gamma=0.0),
        ...              initial_state=UniformState())
        >>> record = circuit_resources(plan(problem, method=method),
        ...                            synthesis_epsilon=1e-4)
        >>> print(record.arbitrary_rotations, record.exact_t)
        8 2
        >>> print(round(record.synthesis.t.value.value, 1))
        392.9
        >>> print(record.evolution.evolution, record.evolution.evolution_status)
        0.07225000000000002 bound
    """
    from .method import _grid

    law = _native_plan(plan)
    census = _admit_inspection(plan, classify=synthesis_epsilon is not None)
    r, method = plan.reconstruction, plan.method
    grid = _grid(plan)
    binary = method.encoding == "binary"
    model = _inspection_model(grid, method, r.support_values, census[2]) if binary else None
    # The angles are classified only for a requested synthesis budget. The
    # Plan's rotation law bounds the count otherwise.
    population = projection = None
    if synthesis_epsilon is not None:
        population = (_binary_population(model, *census[:2]) if binary
                      else _admitted_onehot_population(plan))
        projection = synthesis_projection(population, synthesis_epsilon)
    bound = evolution_bound(plan)

    def entry(name, status, value, description):
        # A distance between unitaries is at most 2, so every value but a requested budget is capped there.
        if value is not None:
            value = _upward(value) if status == "requested" else min(2.0, _upward(value))
        return QHDErrorSource(name=name, status=status, value=value, description=description)

    midpoint = method.coefficient_rule == "midpoint"
    factors = "potential and whole-kinetic factors with exact QFTs" if binary else "potential and link factors"
    sources = [
        entry("kinetic_model", "unavailable", None,
              "the spectral kinetic operator replaces the finite-difference stencil. Their operator-norm "
              "difference grows as 1/h**2, so a uniform state-error bound can be weak. Trajectory information "
              "can sharpen the bound, but this record does not contain it")
        if method.kinetic_model == "spectral" else
        entry("kinetic_model", "not_applicable", None, "the circuit applies the finite-difference stencil"),
        entry("time_ordering", "bound", bound.time_ordering,
              "exact time-ordered step against the exponential of the interval integrals"),
        entry("midpoint_quadrature", "bound", bound.midpoint_quadrature,
              "interval integrals against the midpoint values of the schedule weights")
        if midpoint else entry("midpoint_quadrature", "not_applicable", None,
                               "the integrated coefficient rule uses the interval integrals"),
        entry("coefficient_rounding", bound.coefficient_status, bound.coefficient_residual,
              bound.coefficient_unavailable or "exact products of dt and the stored step weights against the "
              "exact midpoint values or interval integrals, with the first-order integral estimate for the "
              "quadratic and cubic kinetic integrals"),
        entry("product_formula", "bound", bound.splitting,
              f"{bound.formula} splitting of the frozen step into its {factors}"),
    ]
    sources += (_binary_sources(entry, r, method, grid, model) if binary
                else _one_hot_sources(entry, r, method, grid))
    if projection is None:
        sources += [
            entry("clifford_replacement", "not_applicable", None, "no synthesis budget given, so no rotation is "
                  "replaced"),
            entry("synthesis", "unavailable", None, "no synthesis budget given"),
        ]
    else:
        sources += [
            entry("clifford_replacement", "bound", projection.replacement_error,
                  "outward sum of the distances 2 sin(|delta|/4) of the rotations replaced at the budget's "
                  "threshold, describing the approximated construction, not the emitted circuit"),
            entry("synthesis", "requested",
                  _downward(Fraction(projection.epsilon) - Fraction(projection.replacement_error)),
                  "requested allowance of the remaining rotations, split evenly, whose achieved synthesis error "
                  "is unavailable"),
        ]
    sources.append(entry("compiler", "unavailable", None,
                         "compiler cleanup, angle grouping and angle transport, not bounded"))
    return QHDCircuitResources(
        plan_id=plan.content_id, arbitrary_rotations=None if population is None else population.arbitrary_rotations,
        exact_t=None if population is None else population.exact_t,
        rotation_law=law, synthesis=projection, evolution=bound, error_sources=tuple(sources),
    )


class QHDRunEntry(Record):
    """The circuit of one augmented-Lagrangian round or refinement level and its multiplicities.

    `run_resources` returns one per started round or level in `entries`. The fields
    below are read-only.

    Attributes:
        label: `"round k"`, `"level z"` or, for a round with box refinement,
            `"round k level z"`.
        plan_id: Content hash of the inner Plan, or None when no Plan was chosen or the
            record does not name one.
        circuits: Number of circuits that its Run prepared, each a compiled circuit
            counted once.
        shots: Raw shots set aside by its execution attempts of every status, an upper
            bound on the shots it executed.
        arbitrary_rotations: The rotation count of its circuit as recorded in its
            resources, which in both encodings counts every rotation gate before angle
            classification, so it is an upper bound on the arbitrary rotations.
        t_estimate: T estimate of its circuit, as `circuit_resources` forms it.
        unavailable: `(field, reason)` for every per-circuit value that is None.
    """

    label: Text
    plan_id: ContentID | None
    circuits: Count | None
    shots: Count | None
    arbitrary_rotations: Count | None
    t_estimate: Nonnegative | None
    unavailable: tuple[tuple[Text, Text], ...] = ()


class QHDRunResources(Record):
    """Rotation and T totals of an augmented-Lagrangian run or a box refinement over its circuits and shots.

    [`run_resources`][nwqlib.algorithms.qhd.resources.run_resources] returns it. The
    fields below are read-only.

    Two totals are kept apart:

    - The body totals count every compiled circuit once (`circuits` of each entry),
      which is what a compiler synthesizes.
    - The shot totals weight each circuit by the raw shots set aside for its execution
      attempts of every status, `sum_e shots_e R_e`, because each executed shot runs
      the whole circuit, including the state preparation, and the shots set aside
      bound the executed ones from above.

    Exact readout, `shots=None`, means that the simulator computes the probabilities
    without shot sampling, subject to numerical rounding. It uses no shots, while
    hardware would need some, so its shot totals are None. The field `unavailable` then
    says to multiply each entry's per-circuit values by the intended shots.

    Per circuit the counts are those of `circuit_resources`. Each round and level uses
    its own tables, spacing and exponents, so its own circuit is counted rather than
    the first one multiplied. A total is None when an entry with a positive or unknown
    multiplicity has no per-circuit value, and `unavailable` names it. An entry with
    zero multiplicity contributes zero. A sum of T estimates is an estimate.

    The rotation totals add the recorded rotation counts. In both encodings the count
    includes every rotation gate before angle classification, including Clifford and
    exact T gates and the omitted zero angles of dense diagonals, so those totals are
    upper bounds on the arbitrary rotations. The T estimates use the exact angle
    classification of `circuit_resources`.

    Attributes:
        synthesis_epsilon: The per-circuit budget E of the T estimates, or None.
        rotation_interpretation: `"upper_bound"` when the run uses the binary encoding,
            when a Plan that the run result holds records a rotation count, or when a
            round or level adds a positive recorded count with a positive or unknown
            multiplicity and the run result does not hold the inner result of that
            round or level. The value is `"exact"` otherwise, when no recorded rotation
            count contributes to the totals.
        entries: One [`QHDRunEntry`][nwqlib.algorithms.qhd.resources.QHDRunEntry] per
            started round, or per started level of a refinement, in order.
        arbitrary_rotations: `sum_e circuits_e R_e`, with R_e the entry's arbitrary
            rotations.
        shot_arbitrary_rotations: `sum_e shots_e R_e`, None under exact readout.
        t_estimate: `sum_e circuits_e T_e`, with T_e the entry's T estimate.
        shot_t_estimate: `sum_e shots_e T_e`, None under exact readout.
        unavailable: `(total, reason)` for every total that is None.
    """

    synthesis_epsilon: Nonnegative | None
    rotation_interpretation: Literal["exact", "upper_bound"]
    entries: tuple[QHDRunEntry, ...]
    arbitrary_rotations: Count | None
    shot_arbitrary_rotations: Count | None
    t_estimate: Nonnegative | None
    shot_t_estimate: Nonnegative | None
    unavailable: tuple[tuple[Text, Text], ...] = ()


def _run_entry(label, plan_id, resources, result, epsilon, held_bytes=0):
    """Return the ``QHDRunEntry`` of one round or level from its record, its resources and its inner result, if any.

    ``held_bytes`` counts the inner Results that the run result holds while
    this entry's Plan is inspected (``_plan_population``).

    The rotation count is the per-circuit value of the cost rule
    (``ResourceLaw``) that the round's or level's resources already hold
    (``_outer.law_count``), with its recorded reason when it is unknown. The T estimate needs the Plan's
    blocks, so it comes from the inner result that the run result holds and
    is unknown without one. The recorded resources keep only the rotation
    count, which fixes neither the Clifford replacements, which depend on
    each angle's distance from a Clifford angle (``synthesis_projection``),
    nor the exact T gates, so no estimate is formed from them, and the entry
    states that reason.
    """
    counts = dict(resources.unavailable)
    reasons = [("arbitrary_rotations", counts["arbitrary_rotations"])] if resources.arbitrary_rotations is None else []
    t = None
    if result is None:
        reasons.append(("t_estimate", "its QHD result is not available, and the T estimate needs the rotation angles "
                                      "of its Plan, since the recorded rotation count fixes neither the Clifford "
                                      "replacements nor the exact T gates"))
    elif epsilon is None:
        reasons.append(("t_estimate", "no synthesis budget given"))
    elif resources.arbitrary_rotations is None:
        reasons.append(("t_estimate", counts["arbitrary_rotations"]))
    else:
        plan = result.plan
        projection = synthesis_projection(_plan_population(plan, held_bytes), epsilon)
        if projection.t is None:
            reasons.append(("t_estimate", projection.t_unavailable))
        else:
            t = float(projection.t.value if isinstance(projection.t.value, int) else projection.t.value.value)
    return QHDRunEntry(label=label, plan_id=plan_id, circuits=resources.circuit_preparations, shots=resources.shots,
                       arbitrary_rotations=resources.arbitrary_rotations, t_estimate=t, unavailable=tuple(reasons))


def _total(entries, multiplicity, value):
    """Return ``(sum_e multiplicity_e value_e, None)`` or ``(None, reason)`` (``QHDRunResources`` states the rule)."""
    total, missing = 0, []
    for entry in entries:
        count, per = getattr(entry, multiplicity), getattr(entry, value)
        if count == 0:
            continue
        if count is None:
            missing.append(f"{entry.label}: its {multiplicity} are unknown")
        elif per is None:
            missing.append(f"{entry.label}: {dict(entry.unavailable)[value]}")
        else:
            total += count * per
    return (None, "; ".join(missing)) if missing else (total, None)


def run_resources(result, *, synthesis_epsilon=None):
    """Total the rotations and T estimates of a quantum augmented-Lagrangian run or box refinement.

    `run_resources(result, synthesis_epsilon=E)` reads a
    [`ConstrainedQHDResult`][nwqlib.algorithms.qhd.constrained.ConstrainedQHDResult],
    with or without box refinement in each round, or a
    [`BoxRefinementResult`][nwqlib.algorithms.qhd.refinement_records.BoxRefinementResult],
    run with `execution="quantum"`. Nothing is planned, compiled or executed.

    Each started round, or each started level of a round's refinement, contributes:

    - the number of prepared circuits
    - the shots set aside
    - the per-circuit rotation count recorded in its resources (`ALResources`,
      `RefinementResources`)
    - the T estimate of the [Plan](../../glossary.md#plan) of its inner result, which
      the run result holds

    A round or level whose [Run](../../glossary.md#run) raised, and a refinement level
    that stopped the run, keep their recorded counts but have no inner result, so their
    T estimate is unknown when they prepared a circuit. A Plan with Qiskit's state
    preparation has no rotation count, which its resources record as unknown.

    **Cost.** Without a budget the totals come from the recorded counts alone. With
    one, the work is one pass over the blocks of each inner Plan, which for the binary
    encoding synthesizes each distinct block's diagonal once more to read its angles.
    Before that, the work and bytes of classifying the rotations are checked against
    the QHD limits of that Plan.

    Args:
        result (ConstrainedQHDResult | BoxRefinementResult): The run with its inner
            results, as `solve_augmented_lagrangian`, `refine_box` or their load and
            resume functions return it.
        synthesis_epsilon (float | None): The per-circuit budget E of
            `circuit_resources`, or None for rotation totals without T estimates.

    Returns:
        record (QHDRunResources): The body totals `arbitrary_rotations` and
            `t_estimate`, the shot-weighted totals `shot_arbitrary_rotations` and
            `shot_t_estimate`, and one entry per started round or level.

    Raises:
        ValueError: If the run used classical execution, which builds no circuit, or if,
            with a budget, classifying the rotations of an inner binary Plan would
            exceed that Plan's QHD work or byte limit.
    """
    from .constrained import ConstrainedQHDResult

    def levels(prefix, refinement, results):
        # One row per completed level with its live result, and one for the level that stopped it.
        rows = [(f"{prefix}level {level.level}", level.plan_id, level.resources, inner)
                for level, inner in zip(refinement.levels, results, strict=True)]
        if refinement.stopped_resources is not None:
            rows.append((f"{prefix}level {len(refinement.levels) + 1}", None, refinement.stopped_resources, None))
        return rows

    if isinstance(result, ConstrainedQHDResult):
        execution, rows, encoding = result.record.execution, [], result.record.qhd.encoding
        shots = result.record.shots
        for item, inner in zip(result.record.iterations, result.results, strict=True):
            if item.refinement is None:
                rows.append((f"round {item.iteration}", item.plan_id, item.resources, inner))
            else:
                rows += levels(f"round {item.iteration} ", item.refinement, inner or ())
    else:
        execution, rows, encoding = result.execution, levels("", result, result.results), result.qhd.encoding
        shots = result.shots
    if execution != "quantum":
        raise ValueError("run_resources describes the circuits of a run with execution='quantum'")
    epsilon = None if synthesis_epsilon is None else float(synthesis_epsilon)
    # The inner Results that the run result holds stay live while each Plan is inspected. Their
    # kept states, 16 bytes per entry, and the tables of the other distinct Plans, 8 bytes per
    # entry, are the caller's live data of the census admission (_admit_inspection), which
    # reserves the inspected Plan's own tables once.
    states = sum(16 * inner.data.artifact(inner.artifact).array.size
                 for *_, inner in rows if inner is not None and inner.artifact is not None)
    plans = {id(inner.plan): inner.plan for *_, inner in rows if inner is not None}
    table_bytes = {key: sum(8 * t.values.array.size for t in plan.reconstruction.support_values)
                   for key, plan in plans.items()}
    total_tables = sum(table_bytes.values())
    entries = tuple(
        _run_entry(*row, epsilon,
                   states + total_tables - (table_bytes[id(row[-1].plan)] if row[-1] is not None else 0))
        for row in rows)
    totals, reasons = {}, []
    for name, multiplicity, value in (("arbitrary_rotations", "circuits", "arbitrary_rotations"),
                                      ("shot_arbitrary_rotations", "shots", "arbitrary_rotations"),
                                      ("t_estimate", "circuits", "t_estimate"),
                                      ("shot_t_estimate", "shots", "t_estimate")):
        if shots is None and multiplicity == "shots":
            # Zero would read as zero executed work, while hardware needs shots that the run did not choose.
            totals[name], reason = None, ("exact readout acquires no shots. Multiply each entry's per-circuit "
                                          "value by the intended shots")
        else:
            totals[name], reason = _total(entries, multiplicity, value)
        if reason is not None:
            reasons.append((name, reason))
    for name in ("t_estimate", "shot_t_estimate"):
        if totals[name] is not None:
            totals[name] = float(totals[name])
    # A recorded positive count without its Plan comes from the same upper-bound law as one with its Plan.
    unproved = any(
        inner is None and resources.arbitrary_rotations and any(
            count is None or count > 0 for count in (resources.circuit_preparations, resources.shots))
        for *_, resources, inner in rows)
    upper = encoding == "binary" or unproved or any(
        law.interpretation == "upper_bound" for *_, inner in rows if inner is not None
        for selection in inner.plan.construction.selections for law in selection.resource_laws
        if law.metric == "arbitrary_rotations")
    return QHDRunResources(synthesis_epsilon=epsilon, rotation_interpretation="upper_bound" if upper else "exact",
                           entries=entries, **totals, unavailable=tuple(reasons))
