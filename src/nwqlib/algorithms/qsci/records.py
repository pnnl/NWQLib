"""Options, Plan reconstruction and Result of the QSCI Method.

References:
    Equation, theorem, section and page numbers in this module refer to the version that
    each entry names first, unless the text names another version.

    Kanno, K., Kohda, M., Imai, R., Koh, S., Mitarai, K., Mizukami, W., & Nakagawa, Y.
    O. (2023). Quantum-Selected Configuration Interaction: classical diagonalization of
    Hamiltonians in subspaces selected by quantum computers. arXiv:2302.11320v1

    Robledo-Moreno, J., Motta, M., Haas, H., Javadi-Abhari, A., Jurcevic, P., Kirby, W.,
    Martiel, S., Sharma, K., Sharma, S., Shirakawa, T., Sitdikov, I., Sun, R.-Y., Sung,
    K. J., Takita, M., Tran, M. C., Yunoki, S., & Mezzacapo, A. (2024). Chemistry Beyond
    the Scale of Exact Diagonalization on a Quantum-Centric Supercomputer.
    arXiv:2405.05068v3
"""

from __future__ import annotations

from typing import Annotated, Literal

import numpy as np
from pydantic import Field, InstanceOf, PrivateAttr, model_validator

from nwqlib.core.analysis import Result
from nwqlib.core.records import InputRef, PositiveInt, Real, Record, Text, _ConstructorDisplay
from nwqlib.ir.expressions import NonnegativeInt
from nwqlib.problems.records import ActiveSpaceProblem

Probability = Annotated[Real, Field(ge=0, le=1)]

# Category codes of `QSCIResult.membership`, one per determinant in this order
# of attribution: a returned outcome, a spin partner of a returned outcome
# only, a determinant that only the spin-string rule admits (a recovered
# outcome or a product of halves), and the reference when nothing else
# admits it. The unrestricted frontier marks external additions separately.
MEMBERSHIP = ("measured", "spin_partner", "spin_string_rule", "reference", "hamiltonian_frontier")
# Bits of `QSCIResult.origins`, independent and possibly several per determinant.
ORIGINS = ("measured", "spin_partner", "recovered", "recombined", "reference", "hamiltonian_frontier")
REFERENCE_ORIGIN = 1 << ORIGINS.index("reference")


def _count(number, noun, plural=None):
    """Return `number noun` with the noun in the plural unless the number is one."""
    return f"{number} {noun if number == 1 else plural or noun + 's'}"


class SpinStrings(_ConstructorDisplay, Record):
    """Options of the spin-string candidate rule of `QSCI`: which alpha and beta strings combine.

    A determinant is a candidate when its alpha string is in the set A and
    its beta string in the set B, so two measured determinants `(a1, b1)`
    and `(a2, b2)` also make `(a1, b2)` a candidate, which no shot may have
    shown.

    Pass it as `QSCI(candidates=SpinStrings(...))`. `candidates="spin_strings"`
    is the same as `SpinStrings()`.

    `halves`. Measured counts select A and B by one of three rules:

    - `"individual"` takes every alpha half with `n_alpha` electrons and
      every beta half with `n_beta` electrons from all measured outcomes,
      including outcomes whose other half has the wrong electron number.
    - `"joint"` takes the halves of outcomes in which both halves have the
      right numbers.
    - `"recovered"` first corrects the electron number of each wrong half of
      each distinct measured outcome once, filling empty orbitals that
      `prior` makes likely to be occupied and emptying occupied orbitals
      that it makes likely to be empty. The rule then takes the halves of
      all corrected outcomes.

    The reference determinant's halves are always included.

    The corrections of `"recovered"` are drawn at random with the
    piecewise-linear weight function of Robledo-Moreno et al. (2024),
    Eq. (18). NWQLib places its breakpoint at the spin's electron filling
    (its number of electrons over its number of orbitals) for additions and
    its hole filling (one minus the electron filling) for removals. The
    [QSCI guide](../../algorithms/qsci_selection.md#configuration-recovery) gives the
    weights.

    Attributes:
        halves: Default `"individual"`. Rule by which measured counts select
            the set A of alpha strings and the set B of beta strings,
            `"individual"`, `"joint"` or `"recovered"`. See `halves` above.
        prior: Default `None`. Orbital occupation probabilities
            `(alpha, beta)` in [0, 1], one per orbital in the order of the
            Problem's `alpha_modes` and `beta_modes`, for example the
            diagonal of a one-particle density matrix. Required when
            `halves` is `"recovered"` and rejected otherwise. They must be
            expressed in the `orbital_basis` of the
            [Problem](../../glossary.md#problem), which the
            [Plan](../../glossary.md#plan) records with them.
        seed: Default `None`. Seed of the random draws of the recovery,
            passed directly to `numpy.random.default_rng`, so the same seed
            and counts give the same corrected outcomes. Required when
            `halves` is `"recovered"` and rejected otherwise.
    """

    halves: Literal["individual", "joint", "recovered"] = "individual"
    prior: tuple[tuple[Probability, ...], tuple[Probability, ...]] | None = None
    seed: NonnegativeInt | None = None

    @model_validator(mode="after")
    def _recovery(self):
        if (self.halves == "recovered") != (self.prior is not None) or (self.prior is None) != (self.seed is None):
            raise ValueError('halves="recovered" requires prior and seed, and the other halves rules take neither')
        return self


class LogicalPreparation(_ConstructorDisplay, Record):
    """A state preparation given as logical gates on determinant bits, with its gate counts known.

    Pass it in `QSCI.preparations`. `quartet_preparations` builds such
    preparations from a Hamiltonian's reference double excitations. Bit k is
    alpha orbital k of the `alpha_modes` of the
    [Problem](../../glossary.md#problem) for `k < m` and beta orbital
    `k - m` of `beta_modes` otherwise, and QSCI places it on the qubit of
    that mode. The gates act on the all-zero state in order.

    Attributes:
        label: Required. Name of the preparation.
        operations: Required. `(gate, bits, angle)` triples: `("x", (k,),
            None)`, `("ry", (k,), angle)` with the angle of Qiskit's `RYGate`,
            `("cx", (control, target), None)`, `("cp", (k, l), angle)` and
            `("xx_plus_yy", (k, l), angle)` with the angle of Qiskit's
            `XXPlusYYGate`. The two bits of a two-qubit gate differ.
    """

    label: Text
    operations: tuple[tuple[Literal["x", "ry", "cx", "cp", "xx_plus_yy"], tuple[NonnegativeInt, ...], Real | None],
                      ...]

    @model_validator(mode="after")
    def _gates(self):
        for gate, bits, angle in self.operations:
            if len(bits) != (1 if gate in ("x", "ry") else 2) or (angle is None) != (gate in ("x", "cx")):
                raise ValueError(f"{gate} takes {1 if gate in ('x', 'ry') else 2} bits and "
                                 f"{'no angle' if gate in ('x', 'cx') else 'an angle'}")
            if len(set(bits)) != len(bits):
                raise ValueError(f"{gate} acts on two different bits, and {tuple(bits)} names one bit twice")
        return self

    @property
    def logical_counts(self):
        """Number of gates of each kind, before any compilation."""
        from collections import Counter
        return dict(Counter(gate for gate, _, _ in self.operations))


class QSCISetting(Record):
    """One measured preparation of a quantum QSCI Plan.

    Attributes:
        experiment: Name of the Plan's experiment that measures it.
        preparation: Index of the first preparation measured by this
            setting in the guided or user-supplied sequence.
        guided_shots: Pairs of index into `guided_preparations` and
            shots contributed to this setting. An allocation split at the
            shot limit contributes to both settings.
            The backend reports one histogram for the setting. Empty for
            supplied preparations.
        identity: Identity of that preparation's input.
        logical_counts: `(gate, count)` pairs of a `LogicalPreparation`,
            before compilation, or `()` for a state or circuit whose gates
            QSCI does not know.
    """

    schema_version: Literal[2] = 2
    experiment: Text
    preparation: NonnegativeInt
    guided_shots: tuple[tuple[NonnegativeInt, PositiveInt], ...] = ()
    identity: Text
    logical_counts: tuple[tuple[Text, NonnegativeInt], ...] = ()


class QSCIReconstruction(Record):
    """What QSCI analysis needs besides the counts: the reference, the settings and the planned size limits.

    The canonical label of a determinant puts alpha orbital i of the
    `alpha_modes` of the [Problem](../../glossary.md#problem) at bit i and
    beta orbital i of `beta_modes` at bit `m + i`. Classical bit k of every
    quantum setting reports mode k of `H`.

    `string_applications`. The bound counts every written string of H, the
    empty string of the scalar included, so it is zero only when H has no
    written string, and positive for a scalar-only H, whose analysis applies
    none. It is the declared work of the classical computation of the
    [Run](../../glossary.md#run) for supplied counts and excludes diagonal
    evaluations, residue assembly, candidate construction, eigensolves and other CPU time.

    Attributes:
        num_modes: Number of modes q of `H`.
        reference: Canonical label of the reference determinant.
        hartree: Value of one hartree in the Problem's energy unit, 1 for a
            Problem in hartree, `QSCI.hartree_in_unit` otherwise, or None when
            neither states it. It sets the scale for tolerances in hartree
            and for the energy changes used in orbital relaxation.
        settings: The measured preparations of a quantum Plan, in order.
        measurement_problem: Hamiltonian in the orbitals in which the
            counts were measured. Use it with `analyze_counts` to reanalyze
            those counts. `plan.problem` holds the original input.
        guided_preparations: All generated circuits in allocation order for
            the automatic quantum workflow, otherwise an empty tuple.
        spatial_rotation: Columns of the measured spatial orbitals expressed
            in the input basis, or None when no rotation was performed.
        acquisition: The counts analyzed by a Plan from
            `QSCI.analyze_counts`, or None.
        eligible_bound: Upper bound E on the candidates, the reference
            included, from the number of distinct outcomes the analysis can
            see (the stored outcomes of supplied counts, or one per shot)
            and the sector size.
        max_dimension: Upper bound on the dense dimension for nested
            selection and, with enrichment, for the final Ritz solve. The
            latter includes one direction for the whole measured state.
        workspace_bytes: Upper bound on the largest workspace the analysis
            checks against `max_bytes`. Before measurement it uses the
            electron numbers and shot budget. Supplied counts also determine
            the measured set and can bound its internal connections. Process
            memory includes other allocations, such as the input counts.
        string_applications: Upper bound on the strings of H applied to
            determinants by the projections, by the passes that find the
            candidates coupled to the selected determinants and by the
            strings assembly of the measured-space operator. See `string_applications` above.
    """

    schema_version: Literal[3] = 3
    num_modes: PositiveInt
    reference: NonnegativeInt
    hartree: Real | None
    settings: tuple[QSCISetting, ...] = ()
    measurement_problem: InstanceOf[ActiveSpaceProblem]
    guided_preparations: tuple[LogicalPreparation, ...] = ()
    spatial_rotation: tuple[tuple[Real, ...], ...] | None = None
    acquisition: InputRef | None = None
    eligible_bound: PositiveInt
    max_dimension: PositiveInt
    workspace_bytes: NonnegativeInt
    string_applications: NonnegativeInt

    def _plan_summary_lines(self):
        if self.acquisition is None:
            source = _count(len(self.settings), "measured preparation")
            if self.guided_preparations and len(self.settings) < len(self.guided_preparations):
                source += f" after combining {len(self.guided_preparations)} guided shot allocations"
            forecast = "Further workspace depends on the occupations in the counts."
        else:
            source = "supplied occupation counts"
            forecast = "The workspace forecast uses the supplied counts."
        return (f"QSCI from {source}. At most {_count(self.eligible_bound, 'candidate determinant')}, "
                f"with dense projected dimension at most {self.max_dimension}.",
                "Planning checked the Hamiltonian action and the reference projection. "
                f"{forecast} The analysis checks max_bytes at the sizes it reaches. "
                "See plan.reconstruction.workspace_bytes for the worst-case ceiling on a checked allocation.")


class QSCIStep(Record):
    """The projected solve at one cap of the nested schedule.

    Attributes:
        cap: Requested number of determinants.
        dimension: Number of determinants actually reached. It is smaller
            than `cap` when no further determinant couples to the selected
            ones, and then the energy is the one at that smaller dimension.
        energy: Lowest eigenvalue of the projected matrix `H_S`, in the
            Problem's unit. The solver takes `H_S` as Hermitian from its
            lower triangle and the real part of its diagonal, which is
            `H_S` itself for an exactly Hermitian `H`.
        residual_norm: Norm of `H_S c - E c`, computed with the full
            projected matrix `H_S`. For a Problem accepted with a positive
            `hermitian_tol` it also contains the part of `H_S` that the
            solver does not read.
        hermiticity_error: Largest `|H_S - H_S^dagger|` entry. The solver
            reads the lower triangle, so this is the part of the input that
            the solve does not see.
        exhausted: Whether no further determinant could be added before this
            cap.
    """

    cap: PositiveInt
    dimension: PositiveInt
    energy: Real
    residual_norm: Real
    hermiticity_error: Real
    exhausted: bool


class QSCIPools(Record):
    """Sizes of the measured outcomes and of the candidate determinants.

    Attributes:
        returned_shots: All counted shots of the analyzed settings.
        sector_shots: Shots whose outcome has the requested electron numbers.
        returned_distinct: Distinct outcomes of all shots.
        measured_distinct: Distinct outcomes with the requested electron
            numbers.
        spin_partners: Determinants added as spin partners of measured ones.
        eligible: Number of candidate determinants, including the
            reference. For the spin-string rule it is `len(A) * len(B)`.
            For the unrestricted frontier it counts the full electron sector,
            before testing coupling to the core.
        alpha_strings: Size of A for the spin-string rule, else None.
        beta_strings: Size of B for the spin-string rule, else None.
    """

    returned_shots: NonnegativeInt
    sector_shots: NonnegativeInt
    returned_distinct: NonnegativeInt
    measured_distinct: NonnegativeInt
    spin_partners: NonnegativeInt
    eligible: NonnegativeInt
    alpha_strings: NonnegativeInt | None = None
    beta_strings: NonnegativeInt | None = None


class SettingCounts(Record):
    """Counts of one analyzed setting.

    Attributes:
        setting: Label of the setting.
        shots: Its counted shots.
        sector_shots: Its shots with the requested electron numbers.
        distinct: Its distinct outcomes.
    """

    setting: Text
    shots: NonnegativeInt
    sector_shots: NonnegativeInt
    distinct: NonnegativeInt


class SpinPartnerCheck(Record):
    """Whether spin partners of the measured determinants were added as candidates, and why.

    The partner of a determinant exchanges its alpha and beta orbitals. It
    is added only in a restricted orbital basis with `n_alpha == n_beta` and
    a Hamiltonian whose normal-ordered coefficients are unchanged by that
    exchange. These coefficients are the same in every written order of the
    Hamiltonian's strings.

    Attributes:
        requested: The `spin_partners` option of the Method.
        realized: `"on"` when partners were added, else `"off"`.
        reason: Why partners were or were not added.
        skew: Largest change of a normal-ordered coefficient of the
            Hamiltonian under the exchange, in the Problem's unit.
        tolerance: The 1e-9 hartree tolerance in the Problem's unit, or None
            when the value of one hartree is unknown. Partners are then
            added only for an exactly zero `skew`.
    """

    requested: Literal["if_verified", "on", "off"]
    realized: Literal["on", "off"]
    reason: Text | None = None
    skew: Real | None = None
    tolerance: Real | None = None


class RecoveryRecord(Record):
    """The configuration recovery that corrected wrong halves before the spin strings were taken.

    The prior and seed are those of the `SpinStrings` of the
    [Method](../../glossary.md#method), with the prior in the
    `orbital_basis` of the [Problem](../../glossary.md#problem). The
    corrected rows themselves and their weights are
    `QSCIResult.recovered_outcomes`, saved with the
    [Result](../../glossary.md#result), so reopening it does not run the
    recovery again.

    Attributes:
        seed: Seed given to `numpy.random.default_rng`.
        rows: Distinct measured outcomes that were processed.
        corrected: Distinct outcomes after correction.
        algorithm: Name and revision of the routine that drew the
            corrections, `"nwqlib.algorithms.qsci.recovery 1"` for NWQLib's
            routine. A saved Result keeps the name it was computed with.
    """

    seed: NonnegativeInt
    rows: NonnegativeInt
    corrected: NonnegativeInt
    algorithm: Text


class MeasuredSpaceRecord(Record):
    """Diagnostics of the variational correction over all candidate determinants, and the nested core it started from.

    Let M be the candidate determinants, which `admitted` counts. The
    correction starts from the lowest projected vector of the nested core
    and runs at most four rounds. The core basis and vector are
    `QSCIResult.core_determinants` and `QSCIResult.core_coefficients`.

    For exactly Hermitian `H`, each round computes the residual
    `r = (P_M H P_M - E) v` of the current vector v with energy E on every
    candidate determinant, including those where v is nonzero. The residual
    r is orthogonal to the earlier search directions but need not vanish on
    the support of v after the first round.

    Each entry is scaled by a bounded rule, which is the two-state amplitude
    ratio only for a determinant on which v vanishes and whose diagonal
    energy is at least E. The scaled residual is split by excitation rank
    into at most three directions, which are orthogonalized against the
    earlier ones, and the next vector is the lowest eigenvector of `H` in the
    space of all directions kept.

    For an exactly Hermitian `H`, each energy is therefore the Rayleigh
    quotient of `H` restricted to M at that vector. In exact arithmetic the
    energy:

    - does not increase between rounds
    - lies at or below the core energy
    - lies at or above the lowest eigenvalue of that restriction
    - can stop above that eigenvalue, so the returned vector need not be an
      eigenvector of the restriction

    For a [Problem](../../glossary.md#problem) accepted with a positive
    `hermitian_tol`, the restriction takes the real part of the diagonal of
    `H`, and each round takes the lowest eigenpair of the Hermitian part of
    its projection onto the directions, after checking that no entry of that
    projection differs from its conjugate transpose by more than 2e-9
    hartree. A larger difference raises `ArithmeticError`. Each energy is
    then the Rayleigh quotient of the Hermitian part of the restriction.

    For such a Problem, the residual uses the full action with the real
    diagonal and can have a component in the search space. In exact
    arithmetic the energy does not increase between rounds and lies at or
    above the lowest eigenvalue of that Hermitian part. The core energy
    comes from the lower triangle of the core's projected matrix instead, so
    the energies need not lie at or below it.

    `residual`. For exactly Hermitian `H` and normalized `v`, `residual` is
    the norm of `(P_M H P_M - E) v`. At least one eigenvalue of the
    restriction then lies within this distance of `E`. A bound on the
    distance of `v` to an eigenvector additionally requires spectral
    separation.

    Attributes:
        admitted: Number of explicit determinants in the measured space M.
        assembly: Construction used for the off-diagonal Hamiltonian on M,
            either `"strings"` or `"residue"`.
        directions: Dimension of the final search space.
        support: Nonzero entries of the final vector.
        rounds: Correction rounds performed.
        residual: Norm of the final vector's residual within the candidate
            determinants, in the Problem's energy unit. The action uses the
            real diagonal and the original off-diagonal entries. Couplings
            to determinants outside the span are excluded. See `residual`
            above.
        core_stop_reason: Why the nested core stopped. See the nested solver
            codes in `QSCIResult.stop_reason`. Read the correction's own stop from
            `result.enrichment.measured_stop_reason` with either kind of
            enrichment, or from `result.stop_reason` otherwise.
        core_energy: Energy of the nested core, in the Problem's unit.
        core_dimension: Number of determinants of the nested core.
    """

    admitted: PositiveInt
    assembly: Literal["strings", "residue"] = Field(default="strings", exclude_if=lambda value: value == "strings")
    directions: PositiveInt
    support: PositiveInt
    rounds: NonnegativeInt
    residual: Real
    core_stop_reason: Literal["caps_reached", "schedule_completed", "frontier_exhausted"]
    core_energy: Real
    core_dimension: PositiveInt


class FrontierEnrichment(Record):
    """Classical Ritz correction using determinants outside the measured space.

    Attributes:
        added: Number of determinants outside the measured space in the
            final trial basis. Its other direction is the measured-space vector.
        measured_energy: Energy of that vector, in the Problem's unit.
        measured_stop_reason: Termination of the measured-space correction.
        residual: Norm of the returned vector's eigenvalue residual on all
            explicit determinants, in the Problem's energy unit.
    """

    added: NonnegativeInt
    measured_energy: Real
    measured_stop_reason: Literal["residual_below_cutoff", "four_rounds", "no_independent_direction"]
    residual: Annotated[Real, Field(ge=0)]

    @property
    def trial_dimension(self):
        """Dimension of the final Ritz problem, one measured vector plus the additional determinants."""
        return self.added + 1


class QSCIResult(Result):
    """Energy and determinant expansion from a `QSCI` analysis of measured occupations.

    [`solve`][nwqlib.scientist.solve] returns it for a quantum `QSCI`
    [Plan](../../glossary.md#plan), and `QSCI.analyze_counts` for counts
    measured elsewhere. The answer is `eigenvalue`, in the unit of the
    `ActiveSpaceProblem`. The fields of
    [`Result`][nwqlib.core.analysis.Result] are present too.

    The counts chose the determinants, so the shots give no confidence
    interval for the true ground energy, and the missing correlation energy
    is not bounded.

    The basis and its coefficients are arrays that the run data of the
    [Result](../../glossary.md#result) holds and a saved Result stores once
    as NPY files. Read them with `determinants`, `determinant_words`,
    `coefficients`, `membership`, `origins`, `returned_counts`,
    `core_determinants` and `core_coefficients`. `result.acquisition`
    returns the analyzed counts as `OccupationCounts`, which
    `QSCI.analyze_counts` accepts with another candidate rule.

    **Nested solver.** With the nested solver, `eigenvalue` is the lowest
    eigenvalue of the matrix of `H` projected onto the selected
    determinants, which the eigensolver takes as Hermitian from its lower
    triangle in the order of the labels.

    For an exactly Hermitian `H` this is the lowest eigenvalue of the
    projection and, in exact arithmetic, a variational upper bound on the
    lowest eigenvalue in the requested electron sector (Kanno et al. (2023),
    Section II.B, Eqs. 2-4 and 6). For a
    [Problem](../../glossary.md#problem) accepted with a positive
    `hermitian_tol`, the bound holds for the Hermitian operator that the
    lower triangle defines.

    **Measured-space solver.** With `solver="measured_space"` and an exactly
    Hermitian `H`, the answer is the Rayleigh quotient of `H` at the
    returned vector, the lowest eigenvalue of `H` in the search space that
    the correction built. For a Problem accepted with a positive
    `hermitian_tol` it is that of the Hermitian part of `H` restricted to
    the candidate determinants, with the real part of the diagonal
    (`MeasuredSpaceRecord`).

    With `solver="measured_space"`, the answer can lie above the lowest
    eigenvalue of `H` restricted to all candidate determinants, because the
    correction need not solve that restriction. The nested core is kept
    beside it. With either enrichment rule, the final Ritz
    solve has one direction for the corrected measured-space vector and one
    for each added determinant (`FrontierEnrichment.trial_dimension`), so
    the answer can also lie above the lowest eigenvalue of `H` restricted to
    the returned determinants.

    Attributes:
        eigenvalue: The energy, in the Problem's unit.
        dimension: Number of determinants of the final basis.
        curve: The `QSCIStep` of each cap in order.
        pools: The `QSCIPools` of the counts and candidates.
        settings: The `SettingCounts` of each analyzed setting.
        spin_partners: The `SpinPartnerCheck`.
        recovery: The `RecoveryRecord` of `SpinStrings(halves="recovered")`,
            else None.
        stop_reason: Stop of the solver that produced `eigenvalue`. The
            codes depend on `solver`:

            - For the nested solver, `"caps_reached"` means the dimension reached
              the last cap. With `"schedule_completed"`, the last step added
              determinants but the dimension fell short of the cap.
              `"frontier_exhausted"` means no eligible outside determinant
              had a nonzero residual for the current Ritz vector.
            - For `solver="measured_space"`, `"residual_below_cutoff"`,
              `"four_rounds"` or `"no_independent_direction"`. The nested
              core's stop is then `measured_space.core_stop_reason`.
              `"frontier_enriched"` means the final Ritz solve included
              determinants outside the measured space.
        string_applications: Strings of H that the analysis applied to
            determinants in its projections, in the passes that find the
            candidates coupled to the selected determinants and in the
            strings assembly of the measured-space operator, one per string and determinant. The
            Plan's `reconstruction.string_applications` bounds it. Diagonal
            evaluations, residue assembly, eigensolves and sparse products are other work.
        measured_space: The `MeasuredSpaceRecord` of
            `solver="measured_space"`, else None.
        enrichment: A `FrontierEnrichment` when spin-string or unrestricted frontier candidates
            accompany the measured-space solver. Default None.
    """

    eigenvalue: Real
    dimension: PositiveInt
    curve: tuple[QSCIStep, ...]
    pools: QSCIPools
    settings: tuple[SettingCounts, ...]
    spin_partners: SpinPartnerCheck
    recovery: RecoveryRecord | None = None
    stop_reason: Literal["caps_reached", "schedule_completed", "frontier_exhausted", "residual_below_cutoff", "four_rounds",
                         "no_independent_direction", "frontier_enriched"]
    string_applications: NonnegativeInt
    measured_space: MeasuredSpaceRecord | None = None
    enrichment: FrontierEnrichment | None = None
    _summary: object = PrivateAttr(default=None)

    @property
    def _arrays(self):
        """The recorded reduction that holds the basis and coefficient arrays."""
        if self._summary is not None:
            return self._summary
        context = None if self._data is None else self._data.method_context
        if context is None or "summary" not in context:
            raise ValueError("this QSCI Result has no recorded basis and coefficients in its run data")
        return context["summary"]

    @property
    def determinant_words(self):
        """Read-only uint64 canonical labels of the basis, of shape `(dimension, words)`, in increasing order, word 0 least significant.

        Bit i is alpha orbital i and bit `m + i` is beta orbital i of
        `plan.reconstruction.measurement_problem`.
        """
        return self._arrays.words

    @property
    def determinants(self):
        """The canonical labels of the basis as Python integers, in increasing order."""
        return _labels_to_ints(self.determinant_words)

    @property
    def coefficients(self):
        """Read-only normalized expansion coefficients in the order of `determinants`.

        A determinant is the ascending product of creation operators in the
        mode order and orbital basis of `plan.reconstruction.measurement_problem`,
        applied to the vacuum. The global phase is the
        eigensolver's. The array is float64 for a real Hamiltonian and
        complex128 otherwise.
        """
        return self._arrays.coefficients

    @property
    def membership(self):
        """One reason per determinant, as an int8 index into `MEMBERSHIP`.

        The reason is the first that applies, in this order:

        - `0` for a returned outcome with the requested electron numbers
        - `1` for a spin partner of such an outcome
        - `3` for the reference
        - `2` for a recovered outcome or a product of halves admitted by the spin-string rule
        - `4` for an external determinant selected by the unrestricted frontier

        `origins` gives the recorded bit flags, including 32 for the unrestricted frontier.
        """
        return self._arrays.membership

    @property
    def origins(self):
        """Read-only int8 bit flags of every reason each determinant was a candidate, in the order of `determinants`.

        Bit k is set for `ORIGINS[k]`. The flag values mean:

        - 1, a returned outcome with the requested electron numbers
        - 2, a spin partner of such an outcome that was not itself returned
        - 4, an outcome corrected by the configuration recovery of
          `SpinStrings(halves="recovered")` that was not itself returned
        - 8, a product of kept alpha and beta halves with no other reason
        - 16, the reference determinant
        - 32, an external determinant selected by the unrestricted frontier

        Several bits can be set, for example 17 for a returned reference. A
        reanalysis of the same counts adds no returned outcome.
        """
        return self._arrays.origins

    @property
    def origin_counts(self):
        """Number of determinants carrying each bit of `origins`, by name.

        A determinant can count under several names. The unrestricted frontier
        also reports `hamiltonian_frontier`.
        """
        origins = self.origins
        names = ORIGINS if self.plan.method.candidates == "unrestricted_frontier" else ORIGINS[:-1]
        return {name: int(np.count_nonzero(origins & (1 << bit))) for bit, name in enumerate(names)}

    @property
    def returned_counts(self):
        """Read-only int64 count of each determinant among the analyzed outcomes, 0 for one that was not returned."""
        return self._arrays.returned

    @property
    def core_determinants(self):
        """Canonical labels of the nested core of `solver="measured_space"` as Python integers, else None."""
        words = self._arrays.core_words
        return None if words is None else _labels_to_ints(words)

    @property
    def core_coefficients(self):
        """Read-only core coefficients in the same measurement orbitals as `coefficients`, ordered by `core_determinants`, else None."""
        return self._arrays.core_coefficients

    @property
    def recovered_outcomes(self):
        """The distinct corrected outcomes of `SpinStrings(halves="recovered")` and their weights, else None.

        Returns `(labels, weights)`: canonical labels as Python integers and a
        read-only float64 array, in the order the recovery returned them,
        which is increasing label order for `"nwqlib.algorithms.qsci.recovery 1"`.

        The weight of a row is the share of the analyzed outcomes' counts
        that the recovery assigned to it. The weights add up to one. These
        rows are the ones whose halves the rule kept. `origins` marks which
        selected determinants are such a row and were not returned. The
        returned counts themselves are `acquisition`, unchanged.
        """
        words = self._arrays.recovered_words
        return None if words is None else (_labels_to_ints(words), self._arrays.recovered_weights)

    @property
    def acquisition(self):
        """The analyzed counts as `OccupationCounts`, with their settings, bit maps and provenance."""
        from .acquisition import live_counts
        if self.plan.reconstruction.acquisition is not None:
            return self.plan._native["acquisition"]
        return live_counts(self.plan, self.data)

    def _summary_lines(self):
        last = self.curve[-1]
        nested = self.stop_reason if self.measured_space is None else self.measured_space.core_stop_reason
        origins = ", ".join(f"{name.replace('_', ' ')} {count}" for name, count in self.origin_counts.items())
        lines = [f"QSCI energy: {self._scalar_text(self.eigenvalue)}{self._unit_text()} with "
                 f"{_count(self.dimension, 'determinant')}",
                 f"Projected (variational) energy of the selected determinants; nested cap {last.cap}, "
                 f"reached {last.dimension}, {nested.replace('_', ' ')}",
                 f"Analyzed counts: {self.pools.sector_shots} of {_count(self.pools.returned_shots, 'returned shot')} "
                 f"with the requested electron numbers, {self.pools.measured_distinct} distinct; "
                 f"{_count(self.pools.eligible, 'candidate')}",
                 f"Origins of the selected determinants (one can have several): {origins}"]
        if self.measured_space is not None:
            stop = self.stop_reason if self.enrichment is None else self.enrichment.measured_stop_reason
            lines.append(f"Measured-space correction from core energy {self._scalar_text(self.measured_space.core_energy)}"
                         f" (core {self.measured_space.core_stop_reason.replace('_', ' ')}): "
                         f"{_count(self.measured_space.rounds, 'round')}, residual "
                         f"{self._scalar_text(self.measured_space.residual)}, {stop.replace('_', ' ')}")
        if self.enrichment is not None:
            rule = "Unrestricted frontier" if self.plan.method.candidates == "unrestricted_frontier" else "Spin-string"
            lines.append(f"{rule} enrichment from measured energy {self._scalar_text(self.enrichment.measured_energy)}"
                         f" with {_count(self.enrichment.added, 'additional determinant')} "
                         f"(trial dimension {self.enrichment.trial_dimension}), "
                         f"residual {self._scalar_text(self.enrichment.residual)} on the expanded basis")
        return tuple(lines)

    def validate_plan(self, plan):
        """Check that the Result's fields agree with its Plan, without a solve.

        The Plan must be the QSCI Plan named by `plan_id`. The curve must
        follow the Method's caps, and the energy must be the last step's
        energy for the nested solver, or the core energy of the
        measured-space record otherwise.
        """
        from nwqlib.core.planning import Plan
        self._validate_common_plan(plan, Plan)
        if self.measured_space is not None and self.measured_space.assembly != plan.method.assembly:
            raise ValueError("QSCI measured-space assembly differs from the Method")
        if tuple(step.cap for step in self.curve) != tuple(plan.method.caps):
            raise ValueError("QSCI curve differs from the Method's caps")
        nested = self.eigenvalue if self.measured_space is None else self.measured_space.core_energy
        if nested != self.curve[-1].energy:
            raise ValueError("QSCI energy differs from its last nested step")
        hybrid = plan.method.solver == "measured_space" and plan.method._candidate_rule != "measured"
        if hybrid != (self.enrichment is not None):
            raise ValueError("QSCI enrichment record differs from the Plan's candidate and solver choices")
        if hybrid and (self.measured_space is None
                       or self.dimension != self.measured_space.admitted + self.enrichment.added
                       or self.enrichment.added > plan.method.caps[-1]):
            raise ValueError("QSCI enrichment dimensions differ from the measured space and final cap")

    def validate_data(self, data):
        """Check that the run data holds this Result's basis and coefficients, and for supplied counts the energy computed.

        The recorded reduction must have one coefficient, membership code,
        origin flag set and returned count per determinant of `dimension`
        labels, increasing and within the Problem's modes, and the same
        energy and curve. A Result of supplied
        counts must also agree with the scalar energy and dimension that its
        classical computation recorded.
        """
        context = data.method_context
        if context is None or "summary" not in context:
            raise ValueError("a QSCI Result is saved with the run data that holds its basis and coefficients")
        summary = context["summary"]
        labels = _labels_to_ints(summary.words)
        if (len(labels) != self.dimension or summary.coefficients.shape != (self.dimension,)
                or any(array.shape != (self.dimension,) for array in (summary.membership, summary.origins,
                                                                      summary.returned))
                or summary.fields["eigenvalue"] != self.eigenvalue
                or tuple(summary.fields["curve"]) != self.curve
                or any(b <= a for a, b in zip(labels, labels[1:]))
                or labels[-1] >> self.plan.reconstruction.num_modes):
            raise ValueError("QSCI result differs from the basis and coefficients its run data holds")
        if self.plan.reconstruction.acquisition is not None:
            chunk, = (chunk for chunk in data.observations.chunks if chunk.content_id in self.contribution_ids)
            values = {item.label: item.value for item in chunk.values}
            if values.get("energy") != self.eigenvalue or values.get("dimension") != float(self.dimension):
                raise ValueError("QSCI result differs from its recorded classical computation")


def _labels_to_ints(words):
    """Return `(n, w)` uint64 or int64 bit-pattern rows as unsigned Python integers."""
    rows = np.ascontiguousarray(words).view(np.uint64).tolist()
    return [sum(int(word) << (64 * position) for position, word in enumerate(row)) for row in rows]


def _ints_to_words(labels, words):
    """Return unsigned Python integers as `(n, words)` uint64 rows, word 0 least significant."""
    mask = (1 << 64) - 1
    return np.array([[(label >> (64 * position)) & mask for position in range(words)] for label in labels],
                    dtype=np.uint64).reshape(len(labels), words)
