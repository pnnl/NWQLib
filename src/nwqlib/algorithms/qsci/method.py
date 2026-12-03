"""The QSCI Method: plan the occupation measurements, run them or take supplied counts, and select and diagonalize.

References:
    Equation, theorem, section and page numbers in this module refer to the version that
    each entry names first, unless the text names another version.

    Kanno, K., Kohda, M., Imai, R., Koh, S., Mitarai, K., Mizukami, W., & Nakagawa, Y.
    O. (2023). Quantum-Selected Configuration Interaction: classical diagonalization of
    Hamiltonians in subspaces selected by quantum computers. arXiv:2302.11320v1

    Schriber, J. B., & Evangelista, F. A. (2016). An adaptive configuration interaction
    approach for strongly correlated electrons with tunable accuracy. arXiv:1603.08063v1
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb
from typing import Annotated, Any, ClassVar, Literal


import numpy as np
from pydantic import BeforeValidator, Field, PlainSerializer, model_validator

from nwqlib._limits import check_memory
from nwqlib.algorithms.protocol import AlgorithmDescriptor, ApplicabilityError, Method
from nwqlib.core.records import PositiveInt, Real, Source, StrictInteger

from .records import (
    REFERENCE_ORIGIN, LogicalPreparation, MeasuredSpaceRecord, QSCIPools, QSCIReconstruction, QSCIResult, QSCISetting, QSCIStep,
    RecoveryRecord, SettingCounts, SpinPartnerCheck, SpinStrings, _ints_to_words,
)


def _preparation(value):
    """Accept a `LogicalPreparation` (or its saved fields) as it is and any other value as state data."""
    if isinstance(value, LogicalPreparation):
        return value
    if type(value) is dict and "operations" in value:
        return LogicalPreparation.model_validate(value)
    from nwqlib.problems.records import _state
    return _state(value)


def _preparation_record(value):
    return value.model_dump(mode="json") if isinstance(value, LogicalPreparation) else value.to_record()


PreparationData = Annotated[Any, BeforeValidator(_preparation), PlainSerializer(_preparation_record)]

METHOD = Source(name="qsci", version="1", domain="selected scientific method", reference="qsci")
DESCRIPTOR = AlgorithmDescriptor(
    method="qsci",
    version="1",
    problem_families=("active_space",),
    output_families=("eigenvalue",),
    access_families=("fermion",),
    resource_coverage=("occupation-basis settings and shots", "projected matrix bytes at the largest cap"),
    evidence_coverage=("projected residual and Hermiticity of each step",),
    limitations=("a projected energy does not identify the ground state or bound the missing correlation",
                 "shots select determinants; they give no confidence interval for the energy"),
    references=(
        Source(name="Kanno et al., quantum-selected configuration interaction", version="arXiv:2302.11320v1",
               domain="selected configuration interaction from measured determinants",
               reference="https://arxiv.org/abs/2302.11320v1"),
        Source(name="Schriber and Evangelista, adaptive configuration interaction", version="arXiv:1603.08063v1",
               domain="two-state energy ranking", reference="https://arxiv.org/abs/1603.08063v1"),
    ),
)

# Unit symbols that name the hartree. The tolerances QSCI takes from its
# published protocol are stated in hartree, and NWQLib converts no units.
_HARTREE_SYMBOLS = frozenset({"hartree", "ha", "eh", "e_h"})


def _candidates(value):
    """Accept the route name "spin_strings" as its default option record."""
    return SpinStrings() if value == "spin_strings" else value


_Cap = Annotated[StrictInteger, Field(gt=0)]


class QSCI(Method):
    """Quantum-selected configuration interaction for the lowest energy of an `ActiveSpaceProblem`.

    QSCI measures prepared states in the occupation-number basis and takes
    the measured determinants with the requested electron numbers as
    candidates. It grows a basis of them from the reference determinant by
    the two-state energy gain of each candidate coupled to the current basis
    (Schriber and Evangelista (2016), Eqs. 4–5). It returns the lowest
    eigenvalue of `H` projected onto that basis (Kanno et al. (2023),
    Section II.B). The [QSCI guide](../../algorithms/qsci.md) describes the
    selection rule, the spin-string candidates and the measured-space
    correction.

    Build it with keyword arguments and pass it as `method=`.
    `solve(problem, method=QSCI(...), shots=...)` prepares each state of
    `preparations`, measures all modes of `H` with the given shots per
    preparation, and analyzes the counts.
    `method.analyze_counts(problem, acquisition=counts)` analyzes counts
    measured elsewhere, or the `acquisition` of an earlier
    [Result](../../glossary.md#result), on this computer, without new
    measurements. A [Method](../../glossary.md#method) with another
    candidate rule analyzes the same counts as a separate
    [Plan](../../glossary.md#plan).

    `spin_partners`. With `"on"`, the request is rejected when the Plan is
    made, before any shot, if the premises in the `spin_partners` entry
    fail. `"off"` never adds partners.

    `hartree_in_unit`. A [Problem](../../glossary.md#problem) whose `unit`
    is the hartree (`"Hartree"`, `"Ha"`, `"Eh"` or `"E_h"`) supplies 1 by
    itself. Without `hartree_in_unit` or such a Problem, H is not converted,
    the nested selection is unchanged, partners need exact invariance and
    `"measured_space"` is rejected.

    Attributes:
        reference: Required. Modes of `H` occupied in the reference
            determinant, which always belongs to the basis. It must hold
            `n_alpha` alpha and `n_beta` beta modes.
        preparations: Default `()`. States to measure, each a circuit
            without measurements or another form that
            [`StateData`][nwqlib.problems.records.StateData] accepts, or a
            [`LogicalPreparation`][nwqlib.algorithms.qsci.records.LogicalPreparation].
            All use one qubit per mode of `H`, with qubit k representing
            mode k and `|1>` occupied. For a logical preparation such as a
            [quartet bank][nwqlib.algorithms.qsci.method.quartet_preparations],
            the Plan records the gate counts. A state listed twice is
            measured twice. Required for quantum execution.
        candidates: Default `"measured"`, the measured determinants with the
            requested electron numbers. `"spin_strings"` or a
            [`SpinStrings`][nwqlib.algorithms.qsci.records.SpinStrings]
            record makes every product of a measured alpha string and a
            measured beta string a candidate instead.
        spin_partners: Default `"if_verified"`. Also take as a candidate the
            determinant with alpha and beta orbitals exchanged of each
            measured one, when the basis is restricted, `n_alpha == n_beta`
            and the Hamiltonian's normal-ordered coefficients are unchanged
            by the exchange, exactly or within 1e-9 hartree when the value of
            one hartree in the Problem's unit is known (see
            `hartree_in_unit`). These coefficients are the same in every
            written order of the strings of `H`. See `spin_partners` above.
        caps: Default `(32, 64, 128, 256, 512)`. Increasing numbers of
            determinants at which the basis is diagonalized. Each step adds
            the highest-gain candidates until the next cap. A cap that no
            further coupled candidate can reach keeps the energy of the
            dimension reached, and no uncoupled determinant is added to fill
            it.
        solver: Default `"nested"`, the projected energy at the last cap.
            `"measured_space"` then corrects the vector of the last cap over
            all candidates with at most four rounds of search directions. It
            requires the `"measured"` candidates, a last cap of at most 512,
            and a known value of one hartree in the Problem's unit, because
            it stops at a residual of 1e-4 hartree.
        max_bytes: Default `None`, the physical memory of this computer.
            Limit on the workspaces checked for the Hamiltonian action,
            projection, adaptive configuration interaction (ACI) selection
            and measured-space solver. The Plan forecasts the largest of
            these. Pooling counts and recovering occupations also use memory
            outside this forecast.
        hartree_in_unit: Default `None`. Positive value of one hartree in the
            Problem's energy unit, for example `27.211386245981` for H in
            electronvolts. It only converts the documented tolerances that
            are stated in hartree: the 1e-9 hartree tolerance of
            `spin_partners` and the 1e-4 hartree stop of
            `solver="measured_space"`. See `hartree_in_unit` above.

    Examples:
        Two spatial orbitals with one electron of each spin: a pair hopping
        of strength 0.5 moves both electrons between the orbitals, coupling
        the two doubly occupied determinants, whose own energies are zero.
        Counts of both give the exact lowest energy of that pair, -0.5:

        >>> from nwqlib import ActiveSpaceProblem
        >>> from nwqlib.algorithms import QSCI
        >>> from nwqlib.algorithms.qsci import CountStratum, occupation_counts
        >>> from nwqlib.operators import ingest_fermion
        >>> rows = [(-0.5, ((1, 1), (3, 1), (2, 0), (0, 0))), (-0.5, ((0, 1), (2, 1), (3, 0), (1, 0)))]
        >>> problem = ActiveSpaceProblem(H=ingest_fermion(rows, num_modes=4), alpha_modes=(0, 1),
        ...     beta_modes=(2, 3), n_alpha=1, n_beta=1, spin_orbitals="restricted",
        ...     orbital_basis="two sites", unit="Hartree")
        >>> counts = occupation_counts([CountStratum(setting="a", modes=(0, 1, 2, 3))],
        ...                            [{"0101": 7, "1010": 3}], orbital_basis="two sites")
        >>> result = QSCI(reference=(0, 2), caps=(2,)).analyze_counts(problem, acquisition=counts)
        >>> print(round(result.eigenvalue, 12))
        -0.5
    """

    schema_version: Literal[1] = 1
    reference: tuple[Annotated[StrictInteger, Field(ge=0)], ...]
    preparations: tuple[PreparationData, ...] = ()
    candidates: Annotated[Literal["measured"] | SpinStrings, BeforeValidator(_candidates)] = "measured"
    spin_partners: Literal["if_verified", "on", "off"] = "if_verified"
    caps: tuple[_Cap, ...] = (32, 64, 128, 256, 512)
    solver: Literal["nested", "measured_space"] = "nested"
    max_bytes: PositiveInt | None = None
    hartree_in_unit: Annotated[Real, Field(gt=0)] | None = None
    result_type: ClassVar[type] = QSCIResult
    descriptor: ClassVar[AlgorithmDescriptor] = DESCRIPTOR
    # The counts of one setting form one stratum (`acquisition.live_counts`).
    _one_acquisition_per_point: ClassVar[bool] = True

    @model_validator(mode="after")
    def _schedule(self):
        if not self.caps or any(b <= a for a, b in zip(self.caps, self.caps[1:])):
            raise ValueError("caps must be a nonempty strictly increasing sequence of positive integers")
        if self.solver == "measured_space" and (self.candidates != "measured" or self.caps[-1] > 512):
            raise ValueError('solver="measured_space" corrects an explicitly enumerated measured set: it requires '
                             'candidates="measured" and a last cap of at most 512, the core of its protocol')
        return self

    @property
    def _candidate_rule(self):
        return "measured" if self.candidates == "measured" else "spin_strings"

    def plan(self, problem, *, output, execution, shots, rng, acquisition=None):
        """Plan the occupation measurements of the preparations, or the classical analysis of supplied counts.

        Quantum execution declares, for each preparation, one measurement
        of all q qubits in the computational basis with `shots` shots, one
        experiment per preparation in order. Classical bit k reports mode k.
        Classical execution is the analysis of supplied counts and is
        reached through `analyze_counts`. Planning computes no determinant
        or matrix. With `spin_partners="on"` it decides the exchange symmetry
        exactly as the analysis does, so an unmet premise is refused before
        any shot.

        Before any shot, planning checks against `max_bytes` the two
        allocations every reduction makes whatever the counts: the action of
        `H` and the projection of the reference determinant
        (`kernels.action_bytes`, `kernels.reference_projection_bytes`). The
        reconstruction records a forecast from the caps and an upper bound E
        on the candidates (`_eligible_bound`): the largest projected
        dimension, a worst-case ceiling on the bytes of the analysis's
        largest checked allocation at that size (`kernels.stage_bytes`, or
        the action if larger) and the string applications of the reduction
        (`_string_applications`). Planning refuses nothing on this forecast,
        because the reached dimension depends on the counts; the analysis
        checks `max_bytes` as it builds the projection, selection and solver
        workspaces at the sizes it reaches.
        When that fails after the measurements, `run_counts` returns the
        Run's counts for `analyze_counts`.

        Raises:
            ApplicabilityError: For another Problem or output, unequal
                numbers of alpha and beta modes, quantum execution without
                preparations or shots, classical execution without counts,
                a preparation of another width, or a premise of
                `spin_partners="on"`, `SpinStrings` or
                `solver="measured_space"` that the Problem does not meet.
            ValueError: If `reference` does not hold `n_alpha` alpha and
                `n_beta` beta modes of `H`.
            ResourceLimitError: If the action of `H` or the projection of
                the reference exceeds `max_bytes`.
        """
        from nwqlib.core.planning import Plan
        from nwqlib.problems.records import ActiveSpaceProblem, Eigenvalue
        from nwqlib.algorithms._eigen_support import eigen_error_model

        if type(problem) is not ActiveSpaceProblem or type(output) is not Eigenvalue:
            raise ApplicabilityError("QSCI requires ActiveSpaceProblem and Eigenvalue")
        m = len(problem.alpha_modes)
        if len(problem.beta_modes) != m:
            raise ApplicabilityError(f"QSCI pairs alpha orbital k with beta orbital k in its determinant labels and "
                                     f"needs as many alpha as beta modes; this Problem has {m} alpha and "
                                     f"{len(problem.beta_modes)} beta modes")
        q = 2 * m
        reference = _reference_label(problem, self.reference)
        hartree = _hartree(problem, self.hartree_in_unit)
        self._check_premises(problem, hartree)
        sector = comb(m, problem.n_alpha) * comb(m, problem.n_beta)
        # Distinct outcomes the analysis can see: the stored outcomes of supplied
        # counts, or one per shot before measurement.
        distinct = (len(acquisition) if acquisition is not None
                    else shots * len(self.preparations) if shots is not None else None)
        eligible = sector if distinct is None else _eligible_bound(self, problem, sector, distinct)
        largest = min(self.caps[-1], eligible)
        from .kernels import action_bytes, reference_projection_bytes, stage_bytes
        terms = problem.H.fermion_terms()
        strings = len(terms)
        built = action_bytes(terms)
        check_memory(built, self.max_bytes, "the QSCI action of H")
        check_memory(reference_projection_bytes(terms), self.max_bytes, "the QSCI projection of the reference")
        workspace = max(built, stage_bytes(terms, dimension=largest, eligible=eligible,
                                            populations=(problem.n_alpha, problem.n_beta),
                                            measured_space=self.solver == "measured_space"))
        work = _string_applications(self.caps, eligible, strings, self.solver == "measured_space")
        fields = dict(problem=problem, method=self, output=output, execution=execution, shots=shots,
                      randomness=rng.snapshot(), assumptions=(
                          "the projected energy is variational for the selected determinants only",
                          "counts select the determinants and carry no confidence interval for the energy"))
        common = dict(num_modes=q, reference=reference, hartree=hartree, eligible_bound=eligible,
                      max_dimension=largest, workspace_bytes=workspace, string_applications=work)
        if execution == "quantum":
            if acquisition is not None:
                raise ValueError("supplied counts are analyzed with execution='classical'")
            if not self.preparations or shots is None:
                raise ApplicabilityError("quantum QSCI measures its preparations with a shot count: give "
                                         "QSCI(preparations=...) and shots=, or analyze existing counts with "
                                         "method.analyze_counts(problem, acquisition=...)")
            construction, experiments, settings, blocks = _quantum_construction(self, problem, shots)
            plan = Plan(**fields, construction=construction, experiments=experiments,
                        reconstruction=QSCIReconstruction(**common, settings=settings))
            plan = plan.revise(error_model=eigen_error_model(plan, METHOD))
            return plan._bind(blocks=blocks)
        if acquisition is None:
            raise ApplicabilityError("classical QSCI analyzes supplied counts: use "
                                     "method.analyze_counts(problem, acquisition=...)")
        if shots is not None:
            raise ValueError("supplied counts carry their own shots; classical QSCI takes shots=None")
        from nwqlib.algorithms._eigen_support import host_construction
        from nwqlib.evidence.records import Evidence
        from nwqlib.resources.records import ResourceLaw, Workspace
        labels = tuple(f"energy_{cap}" for cap in self.caps) + ("energy", "dimension")
        law = ResourceLaw(metric="classical_work", basis="selected_logical", value=work, interpretation="upper_bound",
                          evidence=Evidence(kind="proved_relation", source=METHOD), assumptions=(
                              "unit: one string of H applied to one determinant in a projection, frontier or "
                              "measured-space connection pass; diagonal evaluations, candidate construction, "
                              "dense eigensolves, sparse products and other CPU time are not counted",))
        construction, experiments = host_construction(
            METHOD, (problem.H.reference, acquisition.reference), labels, work=work,
            description="QSCI selection and projected diagonalization of supplied occupation counts",
            frames=("physical",) * len(labels), resource_laws=(law,), dependencies=("numpy", "scipy"),
            workspace=(Workspace(location="host", purpose="workspace", bytes=workspace, source=METHOD),))
        plan = Plan(**fields, construction=construction, experiments=experiments,
                    reconstruction=QSCIReconstruction(**common, acquisition=acquisition.reference))
        plan = plan.revise(error_model=eigen_error_model(plan, METHOD))
        return plan._bind(blocks=_host_blocks(plan, acquisition), acquisition=acquisition)

    def _check_premises(self, problem, hartree):
        """Refuse an explicit request whose premise the Problem fails, before any measurement.

        `spin_partners="on"` takes the analysis's own decision
        (`selection._spin_partner_decision`) on the exchange skew that the
        Problem found when it checked `H`: exact invariance, or a skew within
        1e-9 hartree when the value of one hartree is known.
        """
        if self.spin_partners == "on":
            from .selection import _spin_partner_decision
            realized, record = _spin_partner_decision(problem._exchange_skew, "if_verified", problem.spin_orbitals,
                                                      problem.n_alpha, problem.n_beta, hartree)
            if not realized:
                hint = (" QSCI(hartree_in_unit=...) states the value of one hartree in the Problem's unit."
                        if hartree is None and record["skew"] != 0 else "")
                raise ApplicabilityError(f'spin_partners="on" cannot be honored: {record["reason"]}.{hint} Use '
                                         '"if_verified" or "off"')
        if self.solver == "measured_space" and hartree is None:
            raise ApplicabilityError('solver="measured_space" stops at a residual of 1e-4 hartree; give '
                                     "hartree_in_unit or a Problem unit of hartree")
        if self._candidate_rule == "spin_strings" and self.candidates.prior is not None:
            alpha, beta = self.candidates.prior
            if len(alpha) != len(problem.alpha_modes) or len(beta) != len(problem.beta_modes):
                raise ApplicabilityError("SpinStrings.prior needs one occupation per alpha and per beta orbital")

    def analyze_counts(self, problem, *, acquisition, output=None, seed=None, limits=None):
        """Analyze measured occupation counts on this computer and return the Result, without new measurements.

        Pass the same counts to [Methods](../../glossary.md#method) with
        other candidate rules to compare them on identical data. The
        Method's `preparations` are not read here, because the counts carry
        their own settings.

        The analysis is planned as a classical computation whose input is
        `acquisition`, and it runs as a [Run](../../glossary.md#run) with one
        computation on this computer and no shots. A Method that lists
        preparations gives the same [Result](../../glossary.md#result) under
        another [Plan](../../glossary.md#plan) id, so
        `method.revise(preparations=())` keeps one Plan for the same
        analysis.

        Args:
            problem (ActiveSpaceProblem): The Problem. Its `orbital_basis`
                must equal that of the counts.
            acquisition (OccupationCounts): The counts, from
                `occupation_counts` or an earlier Result's `acquisition`.
            output (Eigenvalue | None): Default `None`, `Eigenvalue()`.
            seed (int | None): Seed of the Plan's random streams. QSCI draws
                none of them. The recovery of `SpinStrings` uses its own seed.
            limits (ExecutionLimits | None): Limits of the Run.

        Returns:
            result (QSCIResult): The Result, attached to its Plan and Run data.

        Raises:
            ValueError: If the counts name another orbital basis or number of
                modes.
            ApplicabilityError, ResourceLimitError: As for `plan`.
        """
        from nwqlib.core.planning import RandomStreams
        from nwqlib.scientist import solve
        from .acquisition import OccupationCounts

        if not isinstance(acquisition, OccupationCounts):
            raise TypeError("acquisition must be OccupationCounts")
        if acquisition.orbital_basis != problem.orbital_basis:
            raise ValueError(f"the counts were measured in orbital basis {acquisition.orbital_basis!r}, the Problem "
                             f"is written in {problem.orbital_basis!r}")
        output = problem.default_output() if output is None else output
        streams = RandomStreams(seed)
        selected = self.plan(problem, output=output, execution="classical", shots=None, rng=streams,
                             acquisition=acquisition)
        return solve(selected, limits=limits)

    def analyze(self, plan, data, *, settings):
        """Select and diagonalize from the Plan's counts and return the Result.

        A quantum Plan's counts are read from the Run's chunks and reduced
        here. A Plan of supplied counts reads the reduction that its
        classical computation recorded. QSCI has no settings that can change
        after the measurement, so `result.analyze(...)` accepts none.
        """
        from nwqlib._validation import reanalysis_settings
        from nwqlib.core.analysis import capture_analysis_origin

        reanalysis_settings(settings, (), "QSCI")
        context = data.method_context
        summary = None if context is None else context.get("summary")
        ids = tuple(chunk.content_id for chunk in data.observations.chunks)
        if summary is None:
            if plan.reconstruction.acquisition is not None:
                raise ValueError("this Run holds no recorded QSCI reduction of its supplied counts")
            from .acquisition import live_counts
            summary = reduce(plan, live_counts(plan, data))
        result = QSCIResult(
            plan_id=plan.content_id, construction_id=plan.construction.content_id,
            observation_id=data.observations.content_id, contribution_ids=ids,
            origin=capture_analysis_origin(analyzer=METHOD, method_id=self.content_id,
                                           dependencies=("numpy", "scipy")),
            **summary.result_fields())
        if context is None or "summary" not in context:
            # Data without the recorded reduction: the Result keeps it in memory.
            result._summary = summary
        return result

    def execute(self, plan, *, run):
        """Run the static measurements, then record the reduction of their counts in the Run.

        The measured counts are reduced once, after the last setting
        returns. The Run keeps the reduction in its QSCI context, which it and
        a saved Result store as arrays once, so that reopening, reanalysis and
        `result.acquisition` reuse it without selecting again. A Plan of
        supplied counts records its reduction in its classical computation.
        """
        from nwqlib._prepared_execution import execute_static

        result = execute_static(plan, run=run)
        if result is None or plan.reconstruction.acquisition is not None or result._summary is None:
            return result
        run._method_context(dict)["summary"] = result._summary
        return self.analyze(plan, run.data, settings={})

    def save_archive(self, plan, files):
        from .archive import save
        return save(plan, files)

    @classmethod
    def load_archive(cls, data, files):
        from .archive import load
        return load(data, files)

    def save_run_context(self, context, files):
        """Save the recorded reduction of supplied counts, its arrays once each."""
        from .archive import save_summary
        return {name: save_summary(value, files) for name, value in context.items()}

    @staticmethod
    def load_run_context(data, files):
        from .archive import load_summary
        return {name: load_summary(value, files) for name, value in data.items()}

    @staticmethod
    def snapshot_result_context(context):
        """Share the recorded reduction, which is immutable, with the Result."""
        from types import MappingProxyType
        return MappingProxyType(dict(context))


def _hartree(problem, factor):
    """Return the value u of one hartree in the Problem's energy unit, or None when nothing states it.

    A Problem whose unit names the hartree supplies u = 1, and an explicit
    `hartree_in_unit` other than 1 then contradicts it. Otherwise u is the
    explicit factor or None: NWQLib does not convert H or choose a physical
    constant from a unit label. Under H' = aH with a > 0 every energy,
    residual and coefficient difference scales by a, so a tolerance stated in
    hartree is `tolerance_Ha * u` in the Problem's unit.
    """
    unit = problem.unit
    if unit is not None and unit.symbol.strip().lower() in _HARTREE_SYMBOLS:
        if factor is not None and factor != 1.0:
            raise ValueError(f"the Problem's unit {unit.symbol!r} is the hartree, so hartree_in_unit must be 1 or "
                             f"None, not {factor!r}")
        return 1.0
    return factor


def _eligible_bound(method, problem, sector, distinct):
    """Upper bound E on the candidates of the selection, the reference included, from `distinct` outcomes.

    Measured candidates are at most the distinct outcomes, their spin
    partners and the reference: `2 d + 1`, or `d + 1` with
    `spin_partners="off"`. Spin-string candidates are products of alpha and
    beta strings; each spin keeps at most one half per distinct outcome and
    the reference half, `d + 1`, and joining the two sets for spin partners
    at most doubles that. E never exceeds the sector.
    """
    partners = 1 if method.spin_partners == "off" else 2
    if method._candidate_rule == "measured":
        return min(sector, partners * distinct + 1)
    m = len(problem.alpha_modes)
    halves = partners * (distinct + 1)
    return min(sector, min(comb(m, problem.n_alpha), halves) * min(comb(m, problem.n_beta), halves))


def _string_applications(caps, eligible, strings, measured_space):
    """Upper bound on string applications of the reduction: one string applied to one determinant.

    With K = `strings` (the written strings of H, at least the strings the
    action applies), u_0 = 1 and u_i = min(cap_i, E), the first projection
    applies K strings to the reference; at a cap above one, the frontier
    pass applies them to at most u_(i-1) determinants and the projection
    to at most u_i. A cap of one adds nothing, and an exhausted frontier
    only removes passes. The measured-space correction applies them once
    to each of its at most E admitted determinants. Diagonal evaluations,
    candidate construction, eigensolves and sparse products are other work.
    """
    sizes = [1] + [min(cap, eligible) for cap in caps]
    sources = 1 + sum(sizes[i] + sizes[i + 1] for i, cap in enumerate(caps) if cap > 1)
    return strings * (sources + (eligible if measured_space else 0))


def _reference_label(problem, reference):
    """Return the canonical label of the reference determinant after checking its electron numbers."""
    if len(set(reference)) != len(reference) or any(mode >= len(problem.alpha_modes) + len(problem.beta_modes)
                                                    for mode in reference):
        raise ValueError("QSCI.reference must list distinct modes of H")
    alpha = [problem.alpha_modes.index(mode) for mode in reference if mode in problem.alpha_modes]
    beta = [problem.beta_modes.index(mode) for mode in reference if mode in problem.beta_modes]
    if len(alpha) != problem.n_alpha or len(beta) != problem.n_beta:
        raise ValueError(f"QSCI.reference holds {len(alpha)} alpha and {len(beta)} beta electrons, the Problem "
                         f"asks for {problem.n_alpha} and {problem.n_beta}")
    m = len(problem.alpha_modes)
    return sum(1 << i for i in alpha) + sum(1 << (m + j) for j in beta)


def _quantum_construction(method, problem, shots):
    """Return the construction, experiments, settings and blocks that measure each preparation.

    Each experiment allocates q qubits, applies its preparation, measures
    all qubits into classical bits 0..q-1 in order and releases them, with
    `shots` repetitions. A preparation listed twice shares one block and
    gets its own experiment and setting. A state input becomes the library's
    preparation block. A `LogicalPreparation` becomes a QSCI block
    (`_logical_block`) whose gate counts the resource estimate reads, and its
    setting records those counts.
    """
    from nwqlib.blocks import SelectedConstruction, select_preparation
    from nwqlib.core.planning import Experiment, ReadoutDetails
    from nwqlib.ir import (Allocate, BlockCall, ClassicalValue, Definition, Measure, MeasurementBatch, MetadataRef,
                           PortMap, Program, Register, Release, Sequence, Setting)

    q = len(problem.alpha_modes) + len(problem.beta_modes)
    blocks, by_identity, definitions, experiments, settings = [], {}, [], [], []
    definitions += [Definition(id="allocate", node=Allocate(wire="system")),
                    Definition(id="measure", node=Measure(wire="system", result="occupations")),
                    Definition(id="release", node=Release(wire="system"))]
    for index, preparation in enumerate(method.preparations):
        logical = isinstance(preparation, LogicalPreparation)
        if logical:
            reference = _logical_input(preparation, q)
            counts = tuple(sorted(preparation.logical_counts.items()))
        else:
            if preparation.basis.dimension != 1 << q:
                raise ApplicabilityError(f"preparation {index} acts on dimension {preparation.basis.dimension}, H "
                                         f"has {q} modes and needs dimension 2**{q}")
            reference, counts = preparation.reference, ()
        identity = reference.identity
        if identity not in by_identity:
            name = f"preparation_{len(blocks)}"
            blocks.append(_logical_block(name, preparation, problem) if logical else select_preparation(name, preparation))
            by_identity[identity] = name
            definitions.append(Definition(id=f"call_{name}", node=BlockCall(
                signature=name, ports=(PortMap(port="system", wire="system"),))))
        experiment = f"setting_{index}"
        definitions += [
            Definition(id=f"body_{index}", node=Sequence(children=(
                "allocate", f"call_{by_identity[identity]}", "measure", "release"))),
            Definition(id=f"batch_{index}", node=MeasurementBatch(
                body=f"body_{index}", settings=(Setting(label=experiment, metadata=MetadataRef(
                    format=METHOD, data=reference)),),
                repetitions=shots, observation_kind="counts")),
        ]
        experiments.append(Experiment(name=experiment, batch=f"batch_{index}", setting_index=0,
                                      readout=ReadoutDetails()))
        settings.append(QSCISetting(experiment=experiment, preparation=index, identity=identity,
                                    logical_counts=counts))
    definitions.append(Definition(id="root", node=Sequence(children=tuple(e.batch for e in experiments))))
    program = Program(root="root", definitions=tuple(definitions),
                      registers=(Register(name="system", width=q),),
                      classical=(ClassicalValue(name="occupations", dtype="bits", width=q),),
                      signatures=tuple(block.record.signature for block in blocks))
    construction = SelectedConstruction(program=program, selections=tuple(block.record for block in blocks))
    return construction, tuple(experiments), tuple(settings), tuple(blocks)


_LOGICAL = Source(name="qsci.logical_preparation", version="1", domain="state preparation from listed gates",
                  reference="nwqlib.algorithms.qsci.quartets.circuit_of")


def _logical_input(preparation, q):
    """Return the InputRef that names a LogicalPreparation by its label and gates, after checking its bits."""
    from nwqlib.core.records import InputRef

    if any(bit >= q for _, bits, _ in preparation.operations for bit in bits):
        raise ApplicabilityError(f"preparation {preparation.label!r} uses a bit beyond the {q} modes of H")
    gates = ";".join(f"{gate}{list(bits)}{'' if angle is None else repr(angle)}"
                     for gate, bits, angle in preparation.operations)
    return InputRef(identity=f"logical:{preparation.label}:{gates}", representation="logical gates", source=_LOGICAL)


def _logical_block(name, preparation, problem):
    """Return the preparation block of a LogicalPreparation, with exact per-call counts of the gates it builds.

    The constructor builds exactly the listed gates (`quartets.circuit_of`),
    with determinant bit k on the qubit of its mode of H, so the counts below
    describe the circuit before compilation: operations, one- and two-qubit
    gates, CX, controlled gates (CX and CP) and no global phase, Toffoli or
    CCZ. The serial gate count bounds the depth. Clifford, T and rotation
    counts are not declared, because they depend on the angles. The record is
    rebuilt identically from the same Method and Problem, which is how a
    saved Plan rebinds it (`archive.load`).
    """
    from nwqlib.blocks.records import BlockSemantics, SelectedDefinition
    from nwqlib.blocks.selection import SelectedBlock
    from nwqlib.core.records import Basis
    from nwqlib.evidence.records import Evidence
    from nwqlib.ir.records import BlockSignature, QuantumPort
    from nwqlib.problems.inputs import PhysicalScale, StatePreparationSpec
    from nwqlib.resources.records import ResourceLaw

    q = len(problem.alpha_modes) + len(problem.beta_modes)
    wires = list(problem.alpha_modes) + list(problem.beta_modes)
    gates = preparation.logical_counts
    counted = dict(operations=len(preparation.operations), single_qubit=gates.get("x", 0) + gates.get("ry", 0),
                   two_qubit=gates.get("cx", 0) + gates.get("cp", 0) + gates.get("xx_plus_yy", 0),
                   cx=gates.get("cx", 0), controlled=gates.get("cx", 0) + gates.get("cp", 0),
                   global_phases=0, toffoli=0, ccz=0)
    evidence = Evidence(kind="external_specification", source=_LOGICAL)
    laws = tuple(ResourceLaw(metric=metric, basis="selected_logical", value=value, interpretation="exact",
                             evidence=evidence) for metric, value in counted.items())
    laws += (ResourceLaw(metric="logical_depth", basis="selected_logical", value=len(preparation.operations),
                         interpretation="upper_bound", evidence=evidence,
                         assumptions=("serial gate count; gates on disjoint qubits can share a layer",)),)
    reference = _logical_input(preparation, q)
    basis = Basis(identity="computational", dimension=1 << q, ordering="qubit 0 is rightmost tensor/bit position")
    size = len(preparation.operations)
    # The listed gates are unitary, so the prepared state has norm 1. Each gate
    # is stored as its code, at most two qubit indices and one angle, 8 bytes each.
    spec = StatePreparationSpec(
        input=reference, basis=basis, physical_scale=PhysicalScale(mantissa=.5, exponent=1,
                                                                   evidence="supplied_unitary_contract"),
        required_ancillas=0, inverse_available=True, control_available=False, implementation="qiskit.supplied",
        work_law="one circuit instruction per listed gate", items=size, payload_bytes=32 * size, work=size)
    record = SelectedDefinition(
        signature=BlockSignature(name=name, target=_LOGICAL, quantum=(QuantumPort(name="system", width=q),)),
        semantics=BlockSemantics(
            kind="preparation", input=reference, basis=basis,
            relation="U|0> is the listed gates applied in order", input_projector="all-zero state",
            output_projector="prepared state", success="deterministic from all-zero input", workspace=0,
            restoration="no additional workspace; system is transformed", epsilon=0.0,
            approximation_metric="phase-sensitive state L2 on zero input",
            approximation_evidence="exact listed gates; no synthesis before compilation",
            inverse_legal=True, control_legal=False, phase="global phase of the listed gates", preparation=spec),
        implementation=_LOGICAL, choice=f"logical:{preparation.label}", decomposition=None, cost_law=None,
        cost_context="exact counts of the listed gates before compilation; native routing and synthesis not included",
        construction_work=size, resource_laws=laws)

    def construct(block, arguments, method_context):
        if arguments:
            raise ValueError("a logical preparation takes no arguments")
        from .quartets import circuit_of
        return circuit_of(preparation.operations, q, wires=wires)

    return SelectedBlock.bind(record, payload=preparation, constructor=construct)


def _host_blocks(plan, acquisition):
    """Bind the classical computation that reduces the supplied counts and records its result in the Run.

    The computation runs `reduce` once. It returns the energy at each cap,
    the final energy and the final dimension as the observation's scalars and
    keeps the complete reduction in the Run's QSCI context, which the
    analysis reads and the Run and Result save.
    """
    from nwqlib.blocks.kernels import BoundKernel, KernelOutput
    from nwqlib.execution import ScalarValue

    (declaration,) = plan.construction.kernels

    def bind(realization, selected, run):
        context = run._method_context(dict)

        def invoke():
            summary = reduce(plan, acquisition)
            context["summary"] = summary
            values = dict(summary.scalars())
            return KernelOutput(
                plan_id=plan.content_id, selected_kernel_id=selected.content_id,
                scalars=tuple(ScalarValue(label=label, value=float(values[label]), frame="physical")
                              for label in selected.scalars),
                physical_scale=None,
                physical_scale_unavailable="QSCI energies are physical values of H; no normalization is applied")

        return invoke

    return (BoundKernel._bind_pointwise(plan, declaration, bind),)


@dataclass(frozen=True)
class ReductionSummary:
    """The part of a QSCI reduction that a Result reports: its arrays, held once, and its records.

    `reduce` builds it from the kernel's reduction. A Run keeps it in its QSCI
    context, which `save_run_context` writes as NPY arrays and JSON records,
    and the Result reads its arrays from there. `words` are the canonical
    labels of the final basis as `(n, words)` uint64 rows, `coefficients`
    their expansion in the native phase of `H`, `membership` the exclusive
    candidate category, `origins` the independent origin flags (`ORIGINS`)
    and `returned` the count of each determinant in the analyzed outcomes;
    `core_*` hold the nested core of the measured-space correction and
    `recovered_*` the corrected outcomes of the configuration recovery with
    their normalized weights.
    `fields` holds the validated records of the Result.
    """

    words: np.ndarray
    coefficients: np.ndarray
    membership: np.ndarray
    origins: np.ndarray
    returned: np.ndarray
    core_words: np.ndarray | None
    core_coefficients: np.ndarray | None
    recovered_words: np.ndarray | None
    recovered_weights: np.ndarray | None
    fields: dict

    def __post_init__(self):
        for array in (self.words, self.coefficients, self.membership, self.origins, self.returned, self.core_words,
                      self.core_coefficients, self.recovered_words, self.recovered_weights):
            if array is not None and array.flags.writeable:
                array.flags.writeable = False

    def scalars(self):
        """Return the scalars that a classical computation records: energy per cap, energy and dimension."""
        out = [(f"energy_{step.cap}", step.energy) for step in self.fields["curve"]]
        return out + [("energy", self.fields["eigenvalue"]), ("dimension", float(len(self.words)))]

    def result_fields(self):
        """Return the scientific fields of `QSCIResult`; the arrays stay in this summary."""
        fields = dict(self.fields, dimension=len(self.words))
        if fields.get("measured_space") is not None:
            fields["measured_space"] = MeasuredSpaceRecord(**fields["measured_space"])
        return fields


def reduce(plan, acquisition):
    """Map the counts to determinants, run the kernel selection and keep what the Result reports.

    The kernel ranks, selects and diagonalizes, and decides the spin
    partners. This function passes the Problem's convention and the Method's
    options, maps the kernel's canonical-phase coefficients to the native
    phase of `H` (`kernels.native_phase`) and turns its counters into
    records. It recomputes no ranking. With `solver="measured_space"` the
    kernel's primary basis and vector are the corrected iterate over the
    admitted determinants, and its nested core is kept beside them.
    """
    from .acquisition import canonical_counts
    from .kernels import fermion_action, native_phase
    from .selection import reduce_counts

    problem, method, rec = plan.problem, plan.method, plan.reconstruction
    canonical = canonical_counts(problem, acquisition)
    action = plan._native.get("action")
    if action is None:
        action = fermion_action(problem.H.fermion_terms(), alpha_modes=problem.alpha_modes,
                                beta_modes=problem.beta_modes, max_bytes=method.max_bytes)
        plan._native["action"] = action
    rule = method._candidate_rule
    options = {} if rule == "measured" else dict(
        half_source=method.candidates.halves,
        prior=None if method.candidates.prior is None else tuple(np.asarray(p, dtype=np.float64)
                                                                for p in method.candidates.prior),
        recovery_seed=method.candidates.seed)
    r = reduce_counts(
        action, canonical.labels, canonical.weights, n_alpha=problem.n_alpha, n_beta=problem.n_beta,
        reference=rec.reference, candidates=rule, spin_partners=method.spin_partners,
        spin_orbitals=problem.spin_orbitals, exchange_skew=problem._exchange_skew, caps=method.caps,
        solver=method.solver, hartree=rec.hartree,
        max_bytes=method.max_bytes, **options)
    words = (rec.num_modes + 63) // 64

    def phased(labels, vector):
        return np.asarray(vector) * native_phase(labels, problem.alpha_modes, problem.beta_modes)

    spin = r.spin_partners
    fields = dict(
        curve=[dict(cap=row["requested"], dimension=row["R"], energy=float(row["energy"]),
                    residual_norm=float(row["residual_norm"]), hermiticity_error=float(row["hermiticity_error"]),
                    exhausted=bool(row["exhausted"])) for row in r.curve],
        pools=dict(returned_shots=r.returned_shots, sector_shots=r.in_sector_shots,
                   returned_distinct=r.returned_distinct, measured_distinct=len(r.measured),
                   spin_partners=len(r.partners), eligible=int(r.eligible_dimension),
                   alpha_strings=None if r.alpha_strings is None else len(r.alpha_strings),
                   beta_strings=None if r.beta_strings is None else len(r.beta_strings)),
        settings=[dict(setting=s, shots=n, sector_shots=k, distinct=d) for s, n, k, d in canonical.settings],
        spin_partners=dict(requested=spin["requested"], realized=spin["realized"],
                           reason=spin["reason"], skew=spin["skew"],
                           tolerance=spin["tolerance"]),
        recovery=None if r.recovery is None else dict(
            seed=r.recovery["seed"], rows=int(r.recovery["rows"]), corrected=len(r.recovery["corrected"]),
            algorithm=r.recovery["algorithm"]),
        stop_reason=r.stop_reason, eigenvalue=float(r.energy), string_applications=int(r.string_applications),
        measured_space=None)
    core = None
    if r.measured_space is not None:
        space = r.measured_space
        fields["measured_space"] = dict(
            admitted=len(r.admitted), directions=int(space["directions"]), support=int(space["support"]),
            rounds=int(space["rounds"]), residual=float(space["residual"]), core_stop_reason=r.core_stop_reason,
            core_energy=float(r.core_energy), core_dimension=len(r.core_selected))
        core = (_ints_to_words(_as_ints(r.core_selected), words), phased(r.core_selected, r.core_coefficients))
    selected = _as_ints(r.selected)
    origins = np.asarray(r.flags, dtype=np.int8) | np.array(
        [REFERENCE_ORIGIN if label == rec.reference else 0 for label in selected], dtype=np.int8)
    recovered = None if r.recovery is None else (
        _ints_to_words(_as_ints(r.recovery["corrected"]), words), np.asarray(r.recovery["weights"], dtype=np.float64))
    return ReductionSummary(
        words=_ints_to_words(selected, words), coefficients=phased(r.selected, r.coefficients),
        membership=np.asarray(r.membership), origins=origins, returned=np.asarray(r.raw_counts, dtype=np.int64),
        core_words=None if core is None else core[0], core_coefficients=None if core is None else core[1],
        recovered_words=None if recovered is None else recovered[0],
        recovered_weights=None if recovered is None else recovered[1], fields=_validated(fields))


def _as_ints(labels):
    """Return kernel labels (uint64 or object array of Python ints) as Python ints."""
    return [int(label) for label in np.asarray(labels).tolist()]


def _validated(fields):
    """Validate the JSON-ready records once, so a saved and a live summary give equal Result fields."""
    out = dict(fields)
    out["curve"] = tuple(QSCIStep(**row) for row in fields["curve"])
    out["pools"] = QSCIPools(**fields["pools"])
    out["settings"] = tuple(SettingCounts(**row) for row in fields["settings"])
    out["spin_partners"] = SpinPartnerCheck(**fields["spin_partners"])
    out["recovery"] = None if fields["recovery"] is None else RecoveryRecord(**fields["recovery"])
    return out


def quartet_preparations(problem, *, reference, banks, recycle=True, max_bytes=None):
    """Build `banks` quartet-bank preparations from the reference double excitations of a real Hamiltonian.

    Each double excitation x of the reference f that couples to it,
    `H_xf != 0`, is ranked by its two-state energy gain. Each bank scans that
    ranking and keeps an excitation whose modes are disjoint from those
    already in the bank and whose target no earlier bank used.

    The bank prepares `cos(theta)|f> + sin(theta)|x>` on the four modes of
    each kept excitation, with one RY and three CX gates after the X gates of
    the reference. With k excitations in a bank, every excitation has
    probability `1/k` (one expected excitation), and a single excitation has
    probability `1/2`. The angle for probability p is
    `theta = -sign(H_xf) asin(sqrt(p))`, with `H_xf` between the
    determinants whose creation operators are in ascending modes of `H`, the
    basis of the prepared qubits. In a bank of several excitations, each one
    has this sign relative to the reference with the others unexcited. Their
    gates act on disjoint qubits, so a component with several excitations
    carries the product of their amplitudes, without the fermionic sign of
    the combined excitation.

    With `recycle`, the targets are reused once every target has been used.
    The banks of one call form one measurement design. Pass them as
    `QSCI(preparations=...)`.

    Args:
        problem (ActiveSpaceProblem): The Problem, with real coefficients.
        reference (Sequence[int]): Occupied modes of the reference
            determinant, as for `QSCI.reference`.
        banks (int): Number of banks.
        recycle (bool): Default `True`. Whether targets are reused after all
            were used. With `False`, asking for more banks than the disjoint
            inventory allows raises `ValueError`.
        max_bytes (int | None): Default `None`, the physical memory. Limit on
            the bytes of the Hamiltonian action that ranks the excitations.

    Returns:
        preparations (tuple[LogicalPreparation, ...]): One per bank, labelled
            `quartet_bank_<i>`.

    Raises:
        ValueError: For a complex Hamiltonian, a reference with other
            electron numbers, or when a bank finds no unused disjoint
            excitation.
    """
    from .kernels import fermion_action
    from .quartets import bank_operations, quartet_banks, reference_quartets

    q = len(problem.alpha_modes) + len(problem.beta_modes)
    label = _reference_label(problem, tuple(reference))
    action = fermion_action(problem.H.fermion_terms(), alpha_modes=problem.alpha_modes,
                            beta_modes=problem.beta_modes, max_bytes=max_bytes)
    pool = reference_quartets(action, label, alpha_modes=problem.alpha_modes, beta_modes=problem.beta_modes)
    built = quartet_banks(pool, banks, recycle=recycle)
    return tuple(
        LogicalPreparation(label=f"quartet_bank_{index}", operations=tuple(
            (gate, tuple(int(bit) for bit in bits), None if angle is None else float(angle))
            for gate, bits, angle in bank_operations(bank, label, q)))
        for index, bank in enumerate(built))
