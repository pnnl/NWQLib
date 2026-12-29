"""Fixed GCiM: normalized preparations, exact pair reductions or grouped sampled counts, one H/S solve.

H=cI+H0 is reconstructed as Hproj=H0proj+cS from the same overlap
observations. The solve uses H0proj and adds c to its Ritz values, so the
identity term does not enter the ill-conditioned projection. Complex
off-diagonals and their conjugate partners are kept.

The method is the discretized Hill-Wheeler problem of Zheng et al., Phys. Rev.
Research 5, 023200 (2023), Eq. (13), with matrix elements Eqs. (14)-(15) and
their Pauli-sum form Eqs. (33)-(34) (numbering of arXiv:2212.09205v1). The
generating functions are caller-supplied normalized states rather than the
paper's states ``exp(Gamma(Z_p))|Phi>`` at discretized generator coordinates
``Z_p`` (Eq. (10), discretized in Eq. (17)).

References:
    Equation, theorem, section and page numbers in this module refer to the version that
    each entry names first, unless the text names another version.

    Epperly, E. N., Lin, L., & Nakatsukasa, Y. (2022). A theory of quantum subspace
    diagonalization. SIAM Journal on Matrix Analysis and Applications, 43(3), 1263–1290.
    arXiv:2110.07492v2

    Huggins, W. J., Lee, J., Baek, U., O'Gorman, B., & Whaley, K. B. (2020). A
    Non-Orthogonal Variational Quantum Eigensolver. New Journal of Physics, 22(7),
    073009. arXiv:1909.09114v2 doi:10.1088/1367-2630/ab867b

    Yoshioka, N., Amico, M., Kirby, W., Jurcevic, P., Dutt, A., Fuller, B., Garion, S.,
    Haas, H., Hamamura, I., Ivrii, A., Majumdar, R., Minev, Z., Motta, M., Pokharel, B.,
    Rivero, P., Sharma, K., Wood, C. J., Javadi-Abhari, A., & Mezzacapo, A. (2025).
    Diagonalization of large many-body Hamiltonians on a quantum processor. Nature
    Communications, 16(1), 5014. arXiv:2407.14431v3 doi:10.1038/s41467-025-59716-z

    Zheng, M., Peng, B., Li, A., Yang, X., & Kowalski, K. (2024). Unleashed from
    constrained optimization: quantum computing for quantum chemistry employing
    generator coordinate inspired method. npj Quantum Information, 10, 127.
    arXiv:2312.07691v3 doi:10.1038/s41534-024-00916-8

    Zheng, M., Peng, B., Wiebe, N., Li, A., Yang, X., & Kowalski, K. (2023). Quantum
    algorithms for generator coordinate methods. Physical Review Research, 5(2), 023200.
    arXiv:2212.09205v1 doi:10.1103/PhysRevResearch.5.023200
"""

from nwqlib._limits import ResourceLimitError, exceeds
from nwqlib._validation import AnalysisReal, reanalysis_settings

from math import fsum, isfinite, sqrt
from typing import Annotated, ClassVar, Literal
import numpy as np
from pydantic import Field, PrivateAttr, StrictBool, model_validator
from nwqlib.algorithms.protocol import Method, AlgorithmDescriptor, ApplicabilityError
from nwqlib.algorithms._eigen_inputs import (
    _mean_diagonal,
    eigen_operator,
    eigen_state,
    state_direction,
    preparation_requirements,
)
from nwqlib.algorithms._eigen_support import matched_chunks, host_construction, sampled_counts
from nwqlib._projected_eigensolver import (
    _sampled_pencil_diagnostics,
    _solve_projected_pencil,
    entrywise_gram_allowance,
    gram_formation_allowance,
)
from nwqlib.blocks import (
    SelectedConstruction,
    select_preparation,
    transform_block,
)
from nwqlib.blocks.selection import select_pauli_group_basis
from nwqlib.core.analysis import Result, capture_analysis_origin
from nwqlib.evidence.error_model import exact_readout_sampling
from nwqlib.core.planning import Plan, Experiment, ReadoutDetails
from nwqlib.core.records import (
    FrozenArray,
    Source,
    Complex128,
    ContentID,
    InputRef,
    Nonnegative,
    PositiveInt,
    Rational,
    Real,
    Record,
    Text,
    _ConstructorDisplay,
)
from nwqlib.operators.access import Count, _check_bytes
from nwqlib.operators.inputs import _basis, pauli_table
from nwqlib.problems.inputs import StatePreparationSpec, ingest_vector
from nwqlib.problems.records import StateData
from nwqlib.ir import (
    Allocate,
    BlockCall,
    ClassicalValue,
    Definition,
    Expression,
    ExprRef,
    Measure,
    MeasurementBatch,
    MetadataRef,
    Parameter,
    ParameterRef,
    PortMap,
    Program,
    Register,
    Release,
    Sequence,
    Setting,
)
from .pencil import (
    _projected_solve_bytes,
    _projected_solve_work,
    assemble_pair_pencil,
    pair_acquisitions,
    pair_count,
    physical_hamiltonian,
)
from .pencil_sampling import pilot_split
# Importing the pair reducer registers block_matrix_elements, so a Plan or
# Result holding pair reductions validates in any process that loads GCiM.
from . import pair_reducer  # noqa: E402,F401

METHOD = Source(
    name="fixed_gcim",
    version="6",
    domain="projected Hermitian eigenvalue",
    reference="Zheng et al., Phys. Rev. Research 5, 023200 (2023), arXiv:2212.09205v1, Eq. (13)",
)
DESCRIPTOR = AlgorithmDescriptor(
    method=METHOD.name,
    version=METHOD.version,
    problem_families=("eigenproblem",),
    output_families=("eigenvalue",),
    access_families=("pauli", "dense", "csr", "csc"),
    references=(METHOD,),
    limitations=("projected estimate does not establish smallest full-space eigenvalue",),
)


# Relative window for the sampled Ritz-versus-enclosure plausibility check,
# scaled by the largest enclosure endpoint (docs/ENGINEERING_CONSTANTS.md).
# It is an engineering allowance near the enclosure edge, not calibrated to
# the eigensolve error, and not a statistical or spectral bound.
SAMPLED_PENCIL_ENCLOSURE_RTOL = 1e-8


class FixedGCIMBasis(Record):
    """Record that names a `FixedGCIM` trial basis as an `Eigenproblem` subspace.

    Build it with keyword arguments from the preparation records of the
    trial states, with `state_input` from `nwqlib.problems`, for example
    `FixedGCIMBasis(preparations=tuple(state_input(v).preparation for v in basis))`.
    `preparations` is the only required argument. The record holds the
    ordered content hashes and physical scales of the states, not their
    data.

    Pass its `reference` as `Eigenproblem(subspace=...)` to request exactly
    this trial basis. `FixedGCIM` then rejects a basis that differs from it.

    Attributes:
        preparations: Required, nonempty. One preparation record per trial
            state, in basis order.
        convention: Default `"normalized prepared columns"`, the only
            accepted value. Each state enters as its normalized preparation
            column.

    Examples:
        >>> from nwqlib import Eigenproblem, solve
        >>> from nwqlib.algorithms import FixedGCIM
        >>> from nwqlib.algorithms.gcim import FixedGCIMBasis
        >>> from nwqlib.problems import state_input
        >>> basis = ([1, 1], [1, 1j])
        >>> preparations = tuple(state_input(v).preparation for v in basis)
        >>> record = FixedGCIMBasis(preparations=preparations)
        >>> problem = Eigenproblem(A=[[1, 0], [0, -1]], subspace=record.reference)
        >>> result = solve(problem, method=FixedGCIM(basis=basis), seed=7)
        >>> print(round(result.eigenvalue, 10))
        -1.0
    """

    preparations: Annotated[tuple[StatePreparationSpec, ...], Field(min_length=1)]
    convention: Literal["normalized prepared columns"] = "normalized prepared columns"

    @property
    def reference(self):
        """Reference to this basis by content hash, for `Eigenproblem(subspace=...)`."""
        return InputRef(
            identity=self.content_id, representation="fixed normalized GCiM basis", source=METHOD
        )


class PencilAcquisition(_ConstructorDisplay, Record):
    """How `FixedGCIM`, `ADAPT` and `QFD` measure the projected matrices H and S of their trial states.

    The choices of this record change how `H_ij = <phi_i|A|phi_j>` and
    `S_ij = <phi_i|phi_j>` are measured, not their ideal values. One basis
    has the same ideal H and S under every supported combination, while the
    circuits, the number of measurement settings and the finite-shot
    covariance differ.

    Build it with keyword arguments and pass it as `FixedGCIM(acquisition=...)`,
    `ADAPT(acquisition=...)` or `QFD(acquisition=...)`. Every field has a
    default.

    **Grouped measurement.** Write `A = c I + sum_k c_k P_k` with real `c_k`
    and partition the L nonidentity Pauli words into G qubit-wise commuting
    groups. For a pair `i < j` the grouped measurement prepares the joint
    state `chi_ij = (|0>|phi_i> + |1>|phi_j>)/sqrt(2)` of one ancilla and
    the system.

    With `z = <phi_i|P|phi_j>`, the ancilla Pauli operators give
    `<X_a P> = Re z` and `<Y_a P> = Im z`, with a positive imaginary sign
    (Huggins et al. (2020), Sec. II.A, Eqs. (4)-(10)).

    One [setting](../../glossary.md#setting) measures together:

    - the ancilla in the X basis (H, then a computational measurement) or
      in the Y basis (S^dagger, then H)
    - one group's system basis (H for X, S^dagger then H for Y, nothing
      for Z)

    The ancilla sign times each system parity estimates one term, and the
    first group's ancilla sign alone estimates the overlap. A diagonal pair
    prepares `phi_i` alone, because `S_ii = 1` and `H_ii` is real.

    For b trial states the complete pencil has `b**2 G` settings with both
    parts and `b(b+1)G/2` with real parts only. Reversing a pair conjugates
    its entries.

    `pair_preparation`. Quantum execution, with or without shots, uses this
    field, and the construction of every pair whose entries come from a
    joint state is recorded. Termwise measurement with shots prepares no
    joint state, so it records none.

    `FixedGCIM` treats each supplied state as one block, so only two
    identical preparations share a prefix. `QFD` uses the powers of its one
    step V instead. A pair runs the reference and `V**b` once without
    control, for the power b of smaller absolute value (of the smaller index
    on a tie), and controls `V**(q - b)` for the other power q. Because
    powers of V commute, this prepares the same joint state as controlling
    both preparations.

    `"vacuum_reference"` and `"vacuum_restore"` are for `ADAPT`, whose
    states are `phi_i = Q_i B|vac>` for the reference preparation B and a
    generator chain `Q_i` that maps the all-zero state `|vac>` to
    `exp(i gamma_i)|vac>` with a known vacuum phase `gamma_i`
    (Yoshioka et al. (2025), Fig. 1b and pp. 2-3). In the pairs they
    construct, both control B instead of the generators and run every chain
    completely, without a shared prefix.

    For the pair of the reference and `phi_j`, `"vacuum_reference"` applies:

    1. the Hadamard gate to the ancilla
    2. B controlled on ancilla value 1
    3. `Q_j` without control
    4. B controlled on ancilla value 0
    5. the phase gate `diag(1, exp(i gamma_j))` on the ancilla

    Every other pair uses the `"prefix"` construction.

    `"vacuum_restore"` orders the two chains of each pair lexicographically
    by their `(pool index, angle)` items, as Python compares tuples, `Q_L`
    first and `Q_R` second, which can reverse their basis order. It applies
    these gates, all without control except B:

    1. the Hadamard gate
    2. B controlled on 1
    3. `Q_R`
    4. the adjoint of `Q_L`
    5. B controlled on 0
    6. `Q_L`
    7. `diag(1, exp(i(gamma_R - gamma_L)))`

    It therefore runs `m_R + 2 m_L` generator exponentials for chains of
    `m_L` and `m_R` generators.

    The zero branch stays at the vacuum, with the phase
    `exp(i(gamma_R - gamma_L))`, until B prepares the reference on it and
    `Q_L` makes it `phi_L`. The other branch holds the adjoint of `Q_L`
    applied to `phi_R` until the final `Q_L` restores `phi_R`. This adjoint
    reverses the circuit already built for `Q_L` and inverts each of its
    gates. When the tuple order reverses the basis order, the pair's entries
    of H and S are conjugated back to basis order.

    `"vacuum_reference"` and `"vacuum_restore"` both give the same joint
    state as `"controlled"`, with the phase correction in the circuit for
    real-only and complex quadratures alike, so H and S, the settings and
    the count reduction are unchanged.

    `ADAPT` planning accepts them when the Pauli terms of every pool
    generator show that its exponential maps `|vac>` to itself up to a
    phase (`ADAPT`'s `acquisition`), and raises `ApplicabilityError`
    otherwise. `FixedGCIM` and `QFD` raise `ApplicabilityError` for both
    values in quantum execution, with exact readout (without shot sampling,
    subject to numerical rounding) or with shots, unless the
    [Plan](../../glossary.md#plan) measures nothing, because a `FixedGCIM`
    state is one supplied preparation and the step V of `QFD` has no known
    vacuum phase.

    `quadratures`. `"real"` requires a proof that A and every state the
    [Method](../../glossary.md#method) can prepare are real in the
    computational basis, so that `H` and `S` are real. The proof reads the
    stored inputs and needs these conditions:

    - every nonzero Pauli coefficient of A is real, with an even number of
      Y letters in its word
    - every trial state is an occupation state, a product state whose
      stored amplitudes are all real or a vector whose stored amplitudes
      are all real

    `ADAPT` needs its reference to meet the condition on trial states and
    every generator of its pool to have purely imaginary Pauli coefficients
    on words with an odd number of Y letters, so that each real-angle
    exponential is a real matrix. A supplied circuit never meets the
    condition. For `ADAPT`, A is the Hamiltonian after its `pauli_cutoff`,
    so the proof says nothing about the imaginary parts of matrix elements
    of the operator before that cutoff.

    No proof covers the time-evolved states of `QFD`, which are complex in
    general even for a real A, so `QFD` rejects `"real"`.

    Only measurement with shots uses `quadratures`. Exact readout and classical
    execution, and a Plan that measures nothing, leave the requested value
    without effect, so H and S keep both parts. `FixedGCIM`, `QFD` and the
    default growth of `ADAPT` measure nothing when A is a multiple of the
    identity, while `ADAPT` with bounded Ritz growth still measures overlaps
    for such an A whenever its basis can hold more than the reference.

    Real-only measurement does not show that an unmeasured imaginary part
    is zero on a noisy device.

    Attributes:
        matrix_measurement: Default `"grouped"`, the joint-state measurement
            above. `"termwise"` is `ADAPT`'s comparison construction: one
            Hadamard test per pair, Pauli term and part, `b**2 L + b(b-1)`
            settings with both parts and `bL + b(b-1)(L+1)/2` with real parts
            only. It requires `pair_preparation="controlled"`. `FixedGCIM`
            and `QFD` measure grouped joint states only. Only measurement
            with shots uses this field.
        pair_preparation: Default `"prefix"`. When the ordered preparations
            of a pair begin with exactly the same blocks (the same reference
            preparation, generators, binary64 angles, qubits and phases),
            those blocks run once without control and only the remaining
            blocks are controlled on the ancilla, which gives the same joint
            state. Otherwise, or with `"controlled"`, both complete
            preparations are controlled. `"vacuum_reference"` and
            `"vacuum_restore"` are for `ADAPT`. See `pair_preparation` above.
        quadratures: Default `"auto"`. `"complex"` measures the real and
            imaginary part of every off-diagonal pair. `"real"` measures real
            parts only and records the imaginary parts as exact zeros.
            `"auto"` chooses `"real"` exactly when the proof described
            above holds and `"complex"` otherwise. Planning decides once, and
            resuming or reanalyzing a run keeps that choice. See `quadratures`
            above.

    Raises:
        ValueError: If `matrix_measurement="termwise"` is combined with any
            `pair_preparation` other than `"controlled"`.
    """

    matrix_measurement: Literal["grouped", "termwise"] = "grouped"
    pair_preparation: Literal["prefix", "controlled", "vacuum_reference", "vacuum_restore"] = "prefix"
    quadratures: Literal["auto", "complex", "real"] = "auto"

    @model_validator(mode="after")
    def _termwise_controlled(self):
        """The termwise Hadamard test controls each complete preparation, so it has no prefix form."""
        if self.matrix_measurement == "termwise" and self.pair_preparation != "controlled":
            raise ValueError("matrix_measurement='termwise' controls each complete preparation; "
                             "use pair_preparation='controlled'")
        return self


class PencilSampling(_ConstructorDisplay, Record):
    """A shot budget that `FixedGCIM`, `QFD` or `ADAPT` splits between a uniform pilot stage and a main stage chosen from it.

    Build it with keyword arguments, for example
    `PencilSampling(total_shots=12000, pilot_fraction=0.2)`, and pass it as
    `FixedGCIM(sampling=...)`, `QFD(sampling=...)` or `ADAPT(sampling=...)`.
    Both arguments are required, and every method needs quantum execution
    for it.

    For `FixedGCIM` and `QFD`, it replaces `shots=`, which must then be
    omitted. The basis, the grouped [settings](../../glossary.md#setting),
    their circuits and the projected pencil stay those of `shots=`. Only
    the shots of each setting change.

    [`ADAPT`][nwqlib.algorithms.gcim.adapt.ADAPT] keeps a positive `shots=`
    for the queries that grow its basis and measures the final basis again
    in the two stages with this separate budget. A quantum ADAPT
    [Plan](../../glossary.md#plan) that measures nothing also accepts
    `shots=None` or termwise measurement and runs no stage.

    **Stage budgets.** For a complete pencil with m > 0 settings and
    B = `total_shots`, the pilot stage takes

        B_p = min(B - 2m, max(2m, floor(f B)))

    shots, with the exact rational value of the binary64 number
    f = `pilot_fraction`, and the main stage the other `B - B_p`, so each
    stage can give every setting at least two shots. The pilot gives every
    setting `floor(B_p/m)` shots and the first `B_p mod m` settings one
    more.

    **Main-stage shots.** The pilot pencil is solved at `overlap_cutoff`,
    and one decision then fixes the main-stage shots N_s of each setting s
    from v_s, the pilot estimate of the per-shot variance of the
    first-order change that one shot of s makes in the lowest Ritz value.

    Over real-valued N_s of at least 2 that sum to `B - B_p`, the
    proportional rule with that floor, `N_s = max(2, sqrt(v_s/lambda))` with
    lambda > 0 set by the sum, minimizes the local variance `sum_s v_s/N_s`
    that a linear model at the pilot solution predicts.

    The integer N_s round the real-valued N_s deterministically:

    - Settings at the floor get 2.
    - The others get their real-valued N_s rounded down.
    - The remaining shots go one each to the settings above the floor where
      one more shot lowers the local variance the most, with ties broken in
      setting order.

    The integer N_s are at least 2, spend `B - B_p` exactly and need not be
    the integer minimum of the local variance.

    **Limits of the local variance.** The local variance is no confidence
    bound. It leaves out:

    - the noise of the pilot estimates
    - a change of kept rank at the cutoff
    - near-degenerate Ritz values
    - device bias

    It can also understate the error when the kept rank does not change,
    because a setting with few shots can form an entry of S and the lowest
    Ritz value depends nonlinearly on S. At the same total shots the
    allocation can lower the median error and raise the large errors, as
    the [GCiM guide](../../algorithms/gcim_measurements.md#pilot-and-main-shot-allocation)
    measures.

    **Fallback to the uniform split.** Every setting gets the uniform split
    of `B - B_p` instead in these cases:

    - the pilot solve fails
    - a pilot Ritz value or coefficient is not finite
    - the two lowest offset-free Ritz values of the pilot solve
      (`ProjectedPencil.offset_free_eigenvalues`) are equal
    - a v_s is unusable
    - every v_s is zero

    **Cost and saved data.** The allocation counts every shot at the same
    cost, whatever its circuit. The main stage measures every setting
    afresh, and only its measurements form the final H and S. The pilot
    measurements stay in the [Run](../../glossary.md#run), and their shots
    count toward its totals like the main ones. The result's
    `shot_allocation`
    ([`ShotAllocation`][nwqlib.algorithms.gcim.fixed_basis.ShotAllocation])
    records the decision, and the
    [GCiM guide](../../algorithms/gcim_measurements.md#pilot-and-main-shot-allocation)
    describes the two stages.

    **Planning checks.** For `FixedGCIM` and `QFD`, planning rejects a
    budget below four shots per setting and gives m in its message.

    `ADAPT` checks the budget for its selected basis when growth ends.
    If fewer than 4m shots are available it reports `insufficient_final_shots`.
    Each Method checks its analysis limits using the actual histogram
    sizes before decoding the counts.

    For `FixedGCIM` and `QFD`, because the main stage chooses its shots from
    the pilot, `prepare(plan, settings="all")` is rejected, and
    `prepare(plan)` prepares the next setting.

    Attributes:
        total_shots: Required. Positive integer number of shots of both
            stages and all settings, at least 4m for m settings.
        pilot_fraction: Required, a finite number strictly between 0 and 1.
            Requested share of `total_shots` for the pilot stage, adjusted so
            that each stage keeps at least two shots per setting.
    """

    total_shots: PositiveInt
    pilot_fraction: Annotated[Real, Field(gt=0, lt=1)]


class PairPreparation(Record):
    """The selected construction of the joint state of one off-diagonal pair.

    Every construction (`route`) prepares
    `(|0>|phi_i> + |1>|phi_j>)/sqrt(2)` with the phases of the two
    preparations kept, for `ADAPT` possibly with `phi_i` and `phi_j`
    exchanged (`pair`).

    `ResolvedAcquisition.pairs` of a `FixedGCIM` or `QFD`
    [Plan](../../glossary.md#plan) holds one per off-diagonal pair, selected
    at planning. `ADAPTResult.pair_preparations` holds one per off-diagonal
    pair of the value basis when its pencil entries come from joint states.
    A record describes the construction and does not show that
    observations of the pair were obtained.

    `route`. `"vacuum_reference"` is the construction for the pair of the
    reference and one other state, which runs the reference preparation B
    twice under control and that state's generator chain once without
    control. `"vacuum_restore"` runs B twice under control and, without
    control, the chain that comes second in the tuple order that `pair`
    describes, the adjoint of the first chain and the first chain, so the
    first chain runs twice, once as its adjoint.

    Attributes:
        pair: `(i, j)` with `i < j`, positions in the basis of the pencil.
            The `ADAPT` method orders the two chains of the pair
            lexicographically by their `(pool index, angle)` items, as Python
            compares tuples, which can reverse these positions, and then
            conjugates the pair's entries of H and S back to basis order.
        route: `"prefix"` when the first `shared_blocks` preparation blocks
            of both states run once without control, `"controlled"` when
            both complete preparations are controlled on the ancilla.
            The two `ADAPT` constructions, `"vacuum_reference"` and
            `"vacuum_restore"`, control only the reference preparation B
            ([`PencilAcquisition`][nwqlib.algorithms.gcim.fixed_basis.PencilAcquisition])
            and apply the known vacuum phase on the ancilla. See `route`
            above.
        shared_blocks: Number of leading blocks that run once without
            control: 1 for two identical `FixedGCIM` preparations, the
            reference plus the common leading generators for `ADAPT`, and
            the reference plus the `abs(b)` uses of V or its adjoint for the
            shared power b of `QFD`. It is zero exactly for every
            construction other than `"prefix"`.
    """

    pair: tuple[Count, Count]
    route: Literal["prefix", "controlled", "vacuum_reference", "vacuum_restore"]
    shared_blocks: Count = 0

    @model_validator(mode="after")
    def _route(self):
        if self.pair[0] >= self.pair[1] or (self.route == "prefix") != (self.shared_blocks > 0):
            raise ValueError("pair preparation needs i < j and shared blocks exactly for the prefix route")
        return self


class ResolvedAcquisition(Record):
    """The requested and the resolved `PencilAcquisition` of one Plan, fixed when the Plan is made.

    `FixedGCIMReconstruction.acquisition` and `AdaptReconstruction.acquisition`
    hold it, and for `QFD` the `FixedGCIMReconstruction` in
    `QFDReconstruction.pencil`. Running, resuming and reanalyzing the
    [Plan](../../glossary.md#plan) read these values and never decide them
    again.

    A choice that the Plan's execution does not use is None. The choices
    used depend on the execution:

    - Classical execution and a Plan that measures nothing use none.
    - Exact readout, that is, without shot sampling, subject to numerical
      rounding, uses only `pair_preparation`.
    - Measurement with shots uses all three.

    A requested `"real"` that the execution does not use has no effect, and
    H and S keep both parts. A requested `"vacuum_reference"` or
    `"vacuum_restore"` that the execution does not use is kept in
    `requested` with `pair_preparation` None. When the execution uses it,
    only an `ADAPT` Plan resolves it, and only when every pool generator
    passes the vacuum rule of `ADAPT`'s `acquisition`, a check of the
    generators' Pauli terms.

    Attributes:
        requested: The Method's `PencilAcquisition`.
        matrix_measurement: The measurement of the matrix elements, or None.
        pair_preparation: The pair construction rule, one of the four
            values of `PencilAcquisition.pair_preparation`, or None.
        quadratures: `"complex"` or `"real"` as measured, or None.
        real_proof: `"proved"` when the stored inputs named in `scope` prove
            that the measured Hamiltonian and every preparable state are
            real, `"unknown"` when they do not, and None when no proof was
            needed because `"complex"` was requested or quadratures are not
            used.
        reason: Why `quadratures` has its value, naming the first input that
            failed the proof, or None.
        scope: The inputs the proof covered, or None. Its Hamiltonian is the
            operator the Plan measures. For `ADAPT` that is the Hamiltonian
            after `pauli_cutoff`, whose recorded truncation
            defines it, and a proof of it says nothing about the imaginary
            parts of matrix elements of the operator before that cutoff.
        pairs: The construction of every off-diagonal pair of a quantum
            `FixedGCIM` or `QFD` Plan, selected at planning before any
            observation exists, so a record does not show that observations
            of its pair were obtained. Empty for classical execution, for a
            Plan that measures nothing and for `ADAPT`, whose pairs arise
            during the run. For `ADAPT`, `ADAPTResult.pair_preparations`
            reports the joint-state constructions.
    """

    requested: PencilAcquisition
    matrix_measurement: Literal["grouped", "termwise"] | None = None
    pair_preparation: Literal["prefix", "controlled", "vacuum_reference", "vacuum_restore"] | None = None
    quadratures: Literal["complex", "real"] | None = None
    real_proof: Literal["proved", "unknown"] | None = None
    reason: Text | None = None
    scope: Text | None = None
    pairs: tuple[PairPreparation, ...] = ()

    @model_validator(mode="after")
    def _real_requires_proof(self):
        """A real-only pencil records unmeasured imaginary parts as exact zeros, which only a proof justifies."""
        if self.quadratures == "real" and self.real_proof != "proved":
            raise ValueError("real quadratures require a structural real proof")
        return self


def real_hamiltonian_reason(rows):
    """Return why the Pauli rows do not prove ``A* = A``, or None when they do.

    ``rows`` are the ``(label, coefficient)`` pairs of the canonical Hermitian
    Pauli table, identity included. Complex conjugation in the computational
    basis gives ``P* = (-1)**n_Y P`` for a Pauli word with ``n_Y`` letters Y,
    so ``A* = sum_k conj(c_k) (-1)**n_Y(k) P_k`` equals A exactly when every
    nonzero coefficient is real and its word has an even number of Y. Only
    exact zeros are skipped, never small coefficients. One pass over the
    stored rows, no matrix.
    """
    for label, coefficient in rows:
        value = complex(coefficient)
        if value == 0:
            continue
        if value.imag != 0:
            return f"Hamiltonian coefficient of {label} is not real"
        if label.count("Y") % 2:
            return f"Hamiltonian word {label} has an odd number of Y"
    return None


def real_state_reason(state):
    """Return why a selected state's stored representation does not prove a real prepared target, or None when it does.

    An occupation state is a computational basis state with phase +1. A
    product state qualifies when every stored local amplitude has an exact
    zero imaginary part, and a vector with the phase-faithful
    ``qiskit.direct`` preparation when every stored physical amplitude has
    one. Dividing a real nonzero vector by its positive norm keeps it real,
    and zero padding keeps it real. The raw stored amplitudes are scanned,
    not the normalized direction, because the division can round a nonzero
    imaginary part to zero: ``(2**1022 + 2**-1022 i, 1)`` normalizes to a
    direction whose first imaginary part underflows. A real dtype needs no
    scan. Otherwise ``np.count_nonzero`` of the imaginary view visits each
    stored amplitude once without a full temporary array. The proof reads
    the stored data, never the representation name, so a state rebuilt from
    its metadata record, which holds none, is unknown in every
    representation. A supplied circuit and a matrix-product-state circuit
    are unknown too, and no circuit is formed or simulated. The proof
    concerns the ideal target. It assigns no error to the floating-point
    synthesis or the device.
    """
    implementation = state.preparation.implementation
    if implementation not in ("qiskit.occupation", "qiskit.product", "qiskit.direct"):
        return f"{implementation} preparation of {state.reference.identity} has no structural real proof"
    physical = state._physical
    if physical is None:
        return f"{state.reference.representation} state {state.reference.identity} holds no stored data"
    if physical.dtype.kind == "c" and np.count_nonzero(physical.imag):
        return f"{state.reference.representation} state {state.reference.identity} has a stored complex amplitude"
    return None


def real_generator_reason(generator):
    """Return why a pool generator's Pauli sum does not give real exponentials, or None when it does.

    ``A = sum_k a_k P_k`` is real when every nonzero ``a_k`` is purely
    imaginary and its word has an odd number of Y, since
    ``(a P)* = conj(a) (-1)**n_Y P = a P``. A real anti-Hermitian A is real
    skew-symmetric, so ``exp(theta A)`` is a real orthogonal matrix for real
    theta, and so is every product of such factors. An
    anti-Hermitian check alone does not prove it, because ``i I`` passes it
    and has a complex exponential. Exact zeros only.
    """
    for label, coefficient in generator.pauli_terms:
        value = complex(coefficient)
        if value == 0:
            continue
        if value.real != 0 or label.count("Y") % 2 == 0:
            return f"pool generator {generator.pool_index} term {label} is not real"
    return None


def _no_vacuum_action():
    """The vacuum-action reason of the FixedGCIM and QFD states, which never have a known vacuum phase."""
    return ("a FixedGCIM state is one supplied preparation and the QFD step V has no known vacuum phase, so "
            "neither has a generator chain after the reference with a known action on the all-zero state")


def resolve_acquisition(requested, *, execution, shots, acquires, real_reason, scope, pairs=(),
                        vacuum_reason=_no_vacuum_action):
    """Resolve a Method's ``PencilAcquisition`` once, at planning, into its ``ResolvedAcquisition``.

    ``acquires`` is False when the Plan measures nothing, as for a scalar
    identity operator. Only measurement with shots that acquires uses
    quadratures. Classical execution, exact readout and a Plan that measures
    nothing keep the request unchanged in ``requested`` with no resolved
    quadratures or proof, and their consumers compute both parts of H and S.
    ``real_reason()`` returns None when the structural real proof of the
    whole preparable family holds and otherwise its first failing input,
    and it runs only when quadratures are used and not requested as
    ``"complex"``. The proof is exact for the target that ``scope`` names,
    the operator the Plan measures. A truncation recorded before the proof,
    such as ADAPT's ``pauli_cutoff``, defines that target, so
    the proof and its success ``reason`` say nothing about imaginary entries
    of the operator before truncation. ``pairs`` are the pair constructions
    of a ``FixedGCIM`` or ``QFD`` Plan. Where quadratures are used, an explicit
    ``"real"`` without a proof raises ``ApplicabilityError``, so a Plan never
    claims a real pencil it cannot justify.

    A Plan that prepares joint states, exactly or with shots, uses
    ``pair_preparation``, and there a requested ``"vacuum_reference"`` or
    ``"vacuum_restore"`` calls ``vacuum_reason()``. It returns None when
    every generator chain after the reference preparation maps the vacuum
    to itself with a known phase, and otherwise why not. A reason raises
    ``ApplicabilityError``, before any count or construction depends on the
    rule. The default reason refuses, because a FixedGCIM state and the QFD
    step have no such chain. Their pair rules (``fixed_pair_preparations``,
    ``qfd.construction.pair_preparations``) read every value other than
    ``"prefix"`` as controlled pairs, so without this refusal they would
    plan controlled pairs under a vacuum label. ADAPT passes its structural
    eligibility of the admitted pool (``adapt._admit_generator_routes``).
    Classical execution and a Plan that measures nothing do not use the
    rule and keep the request without a check.
    """
    if execution != "quantum" or not acquires:
        return ResolvedAcquisition(requested=requested)
    if requested.pair_preparation in ("vacuum_reference", "vacuum_restore"):
        reason = vacuum_reason()
        if reason is not None:
            raise ApplicabilityError(f"pair_preparation={requested.pair_preparation!r} needs a known vacuum "
                                     f"action of every generator chain after the reference: {reason}")
    if shots is None:
        return ResolvedAcquisition(requested=requested, pair_preparation=requested.pair_preparation, pairs=pairs)
    proof = reason = None
    quadratures = "complex"
    if requested.quadratures != "complex":
        reason = real_reason()
        proof = "unknown" if reason else "proved"
        if reason is None:
            quadratures, reason = "real", "the structural real proof holds for every input in scope"
        elif requested.quadratures == "real":
            raise ApplicabilityError(f"quadratures='real' needs a structural real proof: {reason}")
    return ResolvedAcquisition(
        requested=requested, matrix_measurement=requested.matrix_measurement,
        pair_preparation=requested.pair_preparation, quadratures=quadratures, real_proof=proof,
        reason=reason, scope=scope if proof else None, pairs=pairs)


class PauliTerm(Record):
    """One real Pauli term of a processed operator or of an ADAPT commutator ``[H, A]``.

    Operator tables include the identity term.

    Attributes:
        label: Qiskit Pauli label, qubit 0 rightmost.
        coefficient: Real coefficient in the problem's energy unit.
    """

    label: Text
    coefficient: Real


PAULI_LETTERS = "IXYZ"


class PauliArrays(Record):
    """Real-coefficient Pauli terms stored as one letter-code table and one coefficient array.

    ``labels`` is an int64 array of shape ``(rows, q)``. Entry ``[r, j]`` is
    the code of character ``j`` of row ``r``'s label string, with ``I = 0``,
    ``X = 1``, ``Y = 2`` and ``Z = 3``. Character ``j`` acts on qubit
    ``q - 1 - j``, so the rightmost character is qubit 0, as in every Pauli
    label string of the library. ``coefficients`` is the float64 array of
    shape ``(rows,)`` whose entry ``r`` belongs to row ``r``. Rows are distinct
    and in increasing label-string order. The codes increase with the letters,
    so that order is the lexicographic order of the code rows. Each row costs
    ``8q + 8`` raw bytes.

    Attributes:
        labels: Letter-code table described above.
        coefficients: Real coefficient of each row.
    """

    labels: FrozenArray
    coefficients: FrozenArray

    @model_validator(mode="after")
    def _layout(self):
        """Require the dtypes and shapes above, codes in 0..3 and strictly increasing rows."""


        labels, coefficients = self.labels.array, self.coefficients.array
        if (
            labels.dtype != np.int64
            or labels.ndim != 2
            or labels.shape[1] < 1
            or coefficients.dtype != np.float64
            or coefficients.shape != labels.shape[:1]
        ):
            raise ValueError("Pauli arrays need an int64 (rows, q) code table and float64 (rows,) coefficients")
        if labels.size and (labels.min() < 0 or labels.max() > 3):
            raise ValueError("Pauli letter codes must be 0 (I), 1 (X), 2 (Y) or 3 (Z)")
        if len(labels) > 1:
            differ = labels[1:] != labels[:-1]
            first = differ.argmax(axis=1)
            rows = np.arange(len(first))
            if not differ.any(axis=1).all() or not (
                labels[1:][rows, first] > labels[:-1][rows, first]
            ).all():
                raise ValueError("Pauli array rows must be distinct and in increasing label order")
        return self

    @classmethod
    def from_rows(cls, rows, num_qubits):
        """Build the arrays from ``(label, real coefficient)`` rows in increasing label order."""


        codes = {letter: code for code, letter in enumerate(PAULI_LETTERS)}
        rows = tuple(rows)
        labels = np.array(
            [[codes[letter] for letter in label] for label, _ in rows], dtype=np.int64
        ).reshape(len(rows), num_qubits)
        coefficients = np.array([float(c) for _, c in rows], dtype=np.float64)
        return cls(labels=FrozenArray(labels), coefficients=FrozenArray(coefficients))

    def rows(self):
        """Return the terms as ``((label, coefficient), ...)`` in stored order."""
        return tuple(
            ("".join(PAULI_LETTERS[code] for code in row), coefficient)
            for row, coefficient in zip(
                self.labels.array.tolist(), self.coefficients.array.tolist(), strict=True
            )
        )


class SampledGroup(Record):
    """One qubit-wise-commuting system basis and its indices into the reconstruction's nonidentity rows.

    Attributes:
        basis: The group's basis word of ``num_qubits`` letters, I where
            no member acts, qubit zero rightmost as in the Pauli labels.
        indices: Positions of the member rows in
            ``FixedGCIMReconstruction.nonidentity_terms``.
    """

    basis: Text
    indices: tuple[Count, ...]


class FixedGCIMReconstruction(Record):
    """Pauli table and basis size that turn the observed scalars back into ``H`` and ``S``.

    The identity coefficient ``c`` is not measured. The obtained scalars give
    ``H0`` without it, the recorded ``H`` adds ``c S`` from the obtained
    overlaps, and the solve adds ``c`` to the Ritz values. A QFD Plan holds
    one as ``QFDReconstruction.pencil``.

    Attributes:
        schema_version: Record layout version.
        terms: The processed operator's real Pauli terms as one letter-code
            table and one coefficient array (``PauliArrays``, rows in
            increasing label order), the identity row included. The exact
            pair reductions act with its nonidentity rows. Classical plans
            store an empty table because they read ``H0`` directly.
        basis_size: Number of trial states ``m``.
        num_qubits: System register width.
        host_identity_shift: For a classical plan, the mean diagonal
            ``c = trace(A)/d`` that the classical routine removes from ``A`` before
            it projects, so its ``h`` scalars are ``V^dagger (A - cI) V``. For
            Pauli input this is the identity coefficient. Zero for a quantum
            plan, whose ``c`` is the identity term of ``terms``.
        covariance: Fixed statement of the identity-term rule above.
        groups: For a sampled Plan with nonidentity terms, the recorded
            deterministic first-fit qubit-wise-commuting partition of the
            nonidentity rows (``PauliTerms.group(strategy="qwc")``), fixed
            before the measurements. Group zero supplies the overlap of each
            off-diagonal quadrature. Empty for exact and classical Plans.
        acquisition: The requested and resolved measurement choices
            (``ResolvedAcquisition``), with the construction of every
            off-diagonal pair of a quantum Plan.
    """

    schema_version: Literal[4] = 4
    terms: PauliArrays
    basis_size: PositiveInt
    num_qubits: PositiveInt
    host_identity_shift: Real = 0.0
    covariance: Literal["H_identity=c*S uses the same overlap observations"] = (
        "H_identity=c*S uses the same overlap observations"
    )
    groups: tuple[SampledGroup, ...] = ()
    acquisition: ResolvedAcquisition

    @model_validator(mode="after")
    def _one_identity_source(self):
        """A quantum table carries its own identity term, so only a classical plan sets ``host_identity_shift``."""
        if len(self.terms.coefficients.array) and self.host_identity_shift != 0:
            raise ValueError("a Pauli-table reconstruction takes c from its identity term")
        return self

    @model_validator(mode="after")
    def _sampled_partition(self):
        """Require recorded groups to partition the nonidentity rows into qubit-wise-commuting bases.

        Each group's rows form a byte matrix of their letters, ``I`` below
        ``X``, ``Y`` and ``Z`` in ASCII, so a column is qubit-wise commuting
        when its entries are ``I`` or its largest letter, and that largest
        letter of every column is the group's basis.
        """
        if not self.groups:
            return self
        rows = self.nonidentity_terms
        indices = [i for group in self.groups for i in group.indices]
        if sorted(indices) != list(range(len(rows))):
            raise ValueError("GCIM groups must partition the nonidentity rows exactly once")
        letters = _letter_matrix(rows, self.num_qubits)
        for group in self.groups:
            if not group.indices or len(group.basis) != self.num_qubits:
                raise ValueError("GCIM group has an empty membership or wrong basis width")
            members = letters[list(group.indices)]
            basis = members.max(axis=0)
            if not ((members == ord("I")) | (members == basis)).all():
                raise ValueError("GCIM group is not qubit-wise commuting")
            if group.basis != basis.tobytes().decode("ascii"):
                raise ValueError("GCIM group basis differs from its Pauli rows")
        return self

    def _identity_row(self):
        """Return the index of the all-identity row, or None.

        The rows of ``terms`` are distinct and in increasing order with I
        coded 0, so only the first row can be the identity.
        """
        labels = self.terms.labels.array
        return 0 if len(labels) and not labels[0].any() else None

    def _nonidentity_count(self):
        """Return the number of nonidentity rows without forming them."""
        return len(self.terms.labels.array) - (self._identity_row() is not None)

    def _nonidentity_coefficient_array(self):
        """Return the nonidentity coefficients in stored order as a view of the float64 coefficient array."""
        coefficients = self.terms.coefficients.array
        return coefficients if self._identity_row() is None else coefficients[1:]

    def settings(self):
        """Return the planned sampled settings ``(name, i, j, quadrature, group)`` of the complete pencil."""
        return tuple(sampled_settings(pencil_pairs(self.basis_size), len(self.groups),
                                      self.acquisition.quadratures or "complex"))

    @property
    def identity_shift(self):
        row = self._identity_row()
        return self.host_identity_shift if row is None else float(self.terms.coefficients.array[row])

    @property
    def nonidentity_terms(self):
        """The nonidentity rows as ``((label, coefficient), ...)`` in stored order."""
        rows = self.terms.rows()
        return rows if self._identity_row() is None else rows[1:]

    @property
    def nonidentity_coefficients(self):
        """The nonidentity coefficients in stored order, without forming labels."""
        return tuple(self._nonidentity_coefficient_array().tolist())


class ScalarEstimate(Record):
    """Pooled mean of one weighted group of Pauli terms in a sampled `FixedGCIM` or `QFD` run.

    `FixedGCIMResult.estimates` and `QFDResult.estimates` hold one per group
    [setting](../../glossary.md#setting). The fields below are read-only.

    Each count measurement of the setting measures `Y = sum_k c_k Z_k` from
    shared shots. `value` is the shot-weighted mean of the measurements'
    means and need not lie in [-1, 1].

    `chunk_mean_variances` contains the sample-mean variance `V_Y` of each
    measurement (`GroupMoment.mean_variance`) for N > 1 shots and None for
    N = 1. The group moments in `FixedGCIMResult.group_moments` and
    `QFDResult.group_moments` keep the raw moments of each measurement with
    these variances. Independent measurements pool their variances with
    squared shot weights. The overlap and physical-H covariance are
    recorded in the group and pair statistics.

    These variances and covariances are sample-mean variance estimates, not
    a joint bound on the pencil or a confidence interval for the projected
    eigenvalue.

    Attributes:
        experiment: Name of the group setting.
        value: Shot-weighted mean of the measurements' means of Y.
        contribution_ids: Content hashes of the contributing count data.
        weights: Fraction of the returned shots in each contribution.
        chunk_mean_variances: The sample-mean variance of Y of each
            contribution, or None for a one-shot contribution.
        sampled_shots: Total returned shots.
    """

    schema_version: Literal[2] = 2
    experiment: Text
    value: Real
    contribution_ids: tuple[ContentID, ...]
    weights: tuple[Real, ...]
    chunk_mean_variances: tuple[Real | None, ...]
    sampled_shots: Count


class GroupMoment(Record):
    """Moments of one independently measured counts histogram.

    Y is the coefficient-weighted group parity, including the ancilla sign
    on an off-diagonal pair. The optional X is that ancilla sign and is
    recorded only by group zero. Variances and covariance concern sample
    means. A one-shot measurement has unavailable variances and covariance,
    recorded as None. `label_means` preserves each term's first moment from
    the same histogram.

    With N returned shots of one fixed setting, the sample-mean variances
    and covariance are the sample covariance divided again by N, for N > 1.
    They are unbiased when the shots are independent and identically
    distributed. With ``w_a = n_a/N`` the weight of the ``n_a`` shots in
    stored bin a and the residuals ``dY_a = Y_a - mean(Y)`` and
    ``dX_a = X_a - mean(X)``, they are evaluated as

        V_Y = sum_a (w_a dY_a) dY_a/(N - 1)
        V_X = sum_a (w_a dX_a) dX_a/(N - 1)
        C_XY = sum_a (w_a dY_a) dX_a/(N - 1)

    In exact arithmetic ``V_Y`` equals ``(mean(Y**2) - mean(Y)**2)/(N - 1)``,
    ``V_X`` equals ``(1 - mean(X)**2)/(N - 1)`` and ``C_XY`` equals
    ``(mean(XY) - mean(X) mean(Y))/(N - 1)``. In binary64 every term of
    ``V_Y`` and ``V_X`` is a product of two numbers of the same sign, so
    neither variance is negative, while ``C_XY`` keeps its sign. The
    rounding of the mean can still give a constant outcome a tiny positive
    variance.

    Every numeric field must be finite, so a reduction whose moments
    overflow raises an error instead of reporting them unavailable.

    `ADAPT` measures each pair of generator chains once in a fixed chain
    order and reuses the counts in later bases. When a basis lists the two
    chains in the opposite order, the reported imaginary moments are those
    of the conjugate entry: `label_means`, `mean` and `overlap_mean` change
    sign, while `second`, `overlap_cross`, the variances and the covariance
    are unchanged.

    Attributes:
        experiment: The setting's experiment name. For `ADAPT` it is `pair`
            for an off-diagonal setting and `diagonal` for a diagonal one.
        contribution_id: Content hash of the count data these moments come from.
        pair: ``(i, j)`` with ``i <= j``, positions in the basis of the pencil.
        quadrature: `"real"` (ancilla X) or `"imag"` (ancilla Y).
        group: Index of the qubit-wise commuting group of nonidentity terms,
            into ``FixedGCIMReconstruction.groups`` or
            ``AdaptReconstruction.energy_groups``.
        shots: Returned shots N of the count data these moments come from.
        label_means: The mean of each member's ``Z_k`` in group order.
        mean: ``mean(Y)``.
        second: ``mean(Y**2)``.
        mean_variance: ``V_Y``, or None for N = 1.
        overlap_mean: ``mean(X)`` for the overlap-supplying group of an
            off-diagonal pair, otherwise None.
        overlap_cross: ``mean(XY)`` of the overlap-supplying group of an
            off-diagonal pair, otherwise None.
        overlap_variance: ``V_X`` of the overlap-supplying group of an
            off-diagonal pair, otherwise None.
        mean_covariance: ``C_XY`` of the overlap-supplying group of an
            off-diagonal pair, otherwise None.
    """

    experiment: Text
    contribution_id: ContentID
    pair: tuple[Count, Count]
    quadrature: Literal["real", "imag"]
    group: Count
    shots: Count
    label_means: tuple[Real, ...]
    mean: Real
    second: Real
    mean_variance: Real | None
    overlap_mean: Real | None
    overlap_cross: Real | None
    overlap_variance: Real | None
    mean_covariance: Real | None


class SampledPairVariance(Record):
    """Sample-mean variances of the pencil entries of one pair, for independent real and imaginary parts, including shared-shot covariance.

    Each variance and covariance field holds its entries as
    (real, imaginary). A diagonal overlap is algebraic one, with zero
    variance. None in an entry means that a required measurement has one
    shot. Negative estimates stay raw and set `variance_negative`. These
    estimates are not simultaneous confidence bounds or a Ritz-value
    certificate.

    Under independent measurements of different settings, each quadrature
    has

        V_H0 = sum_g V_(Y_g)
        V_H = sum_g V_(Y_g) + c_I**2 V_X + 2 c_I C_(X,Y_0)

    The diagonal uses ``V_S = 0`` and covariance zero because its solved
    overlap is algebraic. When ``c_I = 0``, an unavailable overlap variance
    does not make the physical-H variance unavailable. Independent real and
    imaginary settings give ``E|error|**2 = V_real + V_imag``.

    When the [Plan](../../glossary.md#plan) measures real parts only
    (``ResolvedAcquisition.quadratures == "real"``), the imaginary H0 and S
    entries of an off-diagonal pair are exact zeros of a real pencil, not
    measurements, and their entries here are zero.

    Attributes:
        pair: ``(i, j)`` with ``i <= j``.
        h0: Variance of the offset-free Hamiltonian entry per quadrature.
        overlap: Variance of the overlap entry per quadrature.
        covariance: Overlap–H0 sample-mean covariance per quadrature.
        physical_h: Variance of ``H0 + c_I S`` per quadrature.
        variance_negative: Whether any `h0`, `overlap` or `physical_h` entry is negative.
    """

    pair: tuple[Count, Count]
    h0: tuple[Real | None, Real | None]
    overlap: tuple[Real | None, Real | None]
    covariance: tuple[Real | None, Real | None]
    physical_h: tuple[Real | None, Real | None]
    variance_negative: StrictBool


class OverlapNoiseEstimate(Record):
    """Empirical size of the sampling noise in the overlap matrix S of a sampled pencil.

    `FixedGCIMResult.overlap_noise`, `QFDResult.overlap_noise` and
    `ADAPTResult.overlap_noise` compute it from the saved `group_moments` and
    `sampled_pair_variances`, with no new measurement. `overlap_cutoff`
    changes neither it nor anything it reads. The fields below are
    read-only.

    `frobenius_rms` is ``sqrt(2 sum_(i<j) sum_q V_S(i,j,q))`` over the measured
    quadratures q of each off-diagonal entry. For N shots of one setting with
    ancilla mean m, ``V = (1 - m**2)/(N - 1)`` is the unbiased estimate of the
    variance of that sample mean when the shots are independent and share one
    expected ancilla value, that is, for independent and identically
    distributed +-1 outcomes. Independence alone is not enough, since two
    independent shots, one that always gives +1 and one that always gives
    -1, have a sample mean of 0 with variance 0 while V = 1. Independent
    repeats of a setting pool as
    ``sum_a w_a**2 V_a`` with ``w_a = N_a/sum_b N_b``
    (`SampledPairVariance.overlap`).

    The diagonal of S is algebraic one, and each entry above it also fills
    its conjugate entry below, which gives the factor 2 in

        E||S_est - S||_F**2 = 2 sum_(i<j) (Var Re S_ij + Var Im S_ij) + ||Bias||_F**2

    That identity has no cross terms between entries, so it needs no
    independence between pairs.

    Compare the value with `ProjectedPencil.overlap_eigenvalues`. An overlap
    direction whose eigenvalue lies below the value may be dominated by
    noise.

    The square root of an estimated variance is not an unbiased RMS. The
    value is also not a bound on the perturbation of this realization, a
    confidence interval for the energy or an accuracy statement. The default
    cutoff does not use it, and it changes no energy, kept rank, stopping
    decision or assessment. Cutting at this value is a tradeoff and not a
    repair, because discarding a real direction adds bias.

    `status`. A missing value is never replaced by 0. The variances that
    exist stay in the [Result](../../glossary.md#result):

    - the variance of each measurement in `group_moments[*].overlap_variance`
    - once every planned setting has data, the pooled variances in
      `sampled_pair_variances`

    A measurement's variance is not a pooled entry, and repeats of a setting
    pool with the weights w_a rather than by a plain sum.

    `population`. The values are:

    - `"fixed_design"`: measurements of a basis fixed in advance, where the
      variance estimate is unbiased for independent shots that share one
      expected value.
    - `"main_after_pilot"`: main-stage measurements of `PencilSampling`,
      without the pilot, and for `ADAPT` conditional on the basis that other
      measurements selected.
    - `"adaptive_reuse"`: `ADAPT` measurements that also selected the basis
      or stopped its growth, so selection bias is possible and the
      fixed-basis reading does not apply.

    Attributes:
        status: `"available"` when `frobenius_rms` is computed. `"algebraic"` for a
            one-dimensional pencil, whose overlap has no measured entry, with value
            0. `"unavailable"` when a measured entry has no variance estimate or
            the data are incomplete, with `reason`. `"not_applicable"` when no
            overlap was sampled, as for exact readout or classical execution.
            See `status` above.
        frobenius_rms: The value above in the overlap's dimensionless units when
            the status is `"available"`, 0 for `"algebraic"` and None otherwise.
        reason: Why the value is unavailable or not applicable, otherwise None.
        population: Which measurements the variances describe, or None without
            sampled data. See `population` above.
        measured_quadratures: Off-diagonal quadratures that were measured, decided
            by the settings rather than by the mean, so a measured mean of exactly
            0 counts.
        structural_zero_quadratures: Imaginary quadratures of measured pairs that a
            real-only Plan does not measure and that contribute nothing. It is 0
            on a [Plan](../../glossary.md#plan) that measures both parts, where an
            imaginary setting with no data yet is pending rather than structural.
        observed_zero_quadratures: Measured quadratures whose estimated variance is
            0, for example every shot giving m = +1 or -1, also before the pencil
            is complete. A quadrature with no variance estimate does not count.
            An estimated variance of 0 does not show that the true variance is 0,
            so a small value at few shots can understate the noise.
        minimum_shots: Fewest pooled shots of a measured quadrature, or None.
        maximum_shots: Most pooled shots of a measured quadrature, or None.
    """

    status: Literal["available", "algebraic", "unavailable", "not_applicable"]
    frobenius_rms: Nonnegative | None = None
    reason: Text | None = None
    population: Literal["fixed_design", "main_after_pilot", "adaptive_reuse"] | None = None
    measured_quadratures: Count = 0
    structural_zero_quadratures: Count = 0
    observed_zero_quadratures: Count = 0
    minimum_shots: Count | None = None
    maximum_shots: Count | None = None

    def _summary(self):
        """Return the lines of a Result's text that state this estimate and what it supports."""
        if self.status == "not_applicable":
            return []
        if self.status == "algebraic":
            return ["Overlap sampling noise: 0, because a one-dimensional pencil has an algebraic overlap."]
        if self.status == "unavailable":
            return [f"Overlap sampling noise: unavailable ({self.reason}). The variance of each measurement, where it "
                    "has one, is in group_moments[*].overlap_variance, and complete pooled entries, when present, are "
                    "in sampled_pair_variances."]
        return [f"Overlap sampling noise (empirical RMS, Frobenius norm): {self.frobenius_rms:.6g}, over "
                f"{self.measured_quadratures} measured quadratures with {self.minimum_shots} to "
                f"{self.maximum_shots} shots, {self.observed_zero_quadratures} of them with an observed variance of "
                f"0. {_NOISE_POPULATION_TEXT[self.population]} Compare it with overlap_eigenvalues. It is a "
                "diagnostic, not a perturbation bound or an accuracy statement."]


_NOISE_POPULATION_TEXT = {
    "fixed_design": "Its variances describe measurements of a basis fixed in advance.",
    "main_after_pilot": ("Its variances describe the main-stage measurements without the pilot, and for ADAPT are "
                         "conditional on the basis that other measurements selected."),
    "adaptive_reuse": ("Its variances describe the same ADAPT measurements that selected the basis, so selection "
                       "bias is possible."),
}


class PairEstimate(Record):
    """The reported ``H0_ij`` and ``S_ij`` of one pair under exact readout and the reductions they were pooled from.

    Exact readout means without shot sampling, subject to numerical
    rounding. Each contribution is one exact reduction
    (``block_matrix_elements``) of the pair's joint state, which keeps the
    phases of both preparations, or of its diagonal system state. The
    reduction gives two raw complex scalars, the offset-free Hamiltonian
    entry and the overlap entry in the requested ``(left, right)``
    orientation. Each contribution counts once in the pooling.

    A diagonal pair's overlap is its raw squared norm, kept as evidence
    while assembly uses unit diagonal overlap.

    The individual Pauli-term transitions are not recorded and cannot be
    recovered from the weighted sum. Changing the Hamiltonian truncation
    requires a new pair evaluation, with fresh observations when the
    matrix elements are sampled.

    `hamiltonian_bound`. The allowance combines the state-error model of the
    preparation records with bounds for applying H0 to the right state,
    taking its complex inner product with the left state, and forming the
    weighted average of repeated computations of the same pair.

    `hamiltonian_bound` and `overlap_bound`. When a supplied matrix is
    synthesized under control, each allowance also assumes the
    exact-to-rounding convention of
    [exact dense synthesis](../../development/dense_synthesis.md) and does
    not add an independently certified synthesis residual.

    Attributes:
        experiment: The pair's experiment name.
        pair: ``(left, right)`` with ``left <= right``.
        hamiltonian: Pooled offset-free ``H0_ij``.
        overlap: Pooled ``S_ij``.
        contribution_ids: Content hashes of the contributing exact reductions.
        weights: Share of each contribution in the pooled `hamiltonian` and
            `overlap`.
        hamiltonian_bound: Outward error allowance for the reported offset-free
            Hamiltonian entry ``H0_ij`` under the state-error model of the
            preparation records. None when a
            [preparation record](../../glossary.md#preparation-record) has an
            unresolved [roundoff exclusion](../../glossary.md#roundoff-exclusion)
            or no applicable [state budget](../../glossary.md#state-budget).
            See `hamiltonian_bound` above.
        overlap_bound: The corresponding outward error allowance for the
            reported overlap, with state, contraction and pooling terms. The
            solved diagonal is algebraic one and contributes zero to the Gram
            allowance. See `overlap_bound` above.
    """

    experiment: Text
    pair: tuple[Count, Count]
    hamiltonian: Complex128
    overlap: Complex128
    contribution_ids: tuple[ContentID, ...]
    weights: tuple[Real, ...]
    hamiltonian_bound: Nonnegative | None
    overlap_bound: Nonnegative | None


class ProjectedPencil(Record):
    """Projected matrices H and S of one trial basis and the diagnostics of their solve.

    `FixedGCIMResult.pencil` and `ADAPTResult.pencil` hold it. The fields
    below are read-only.

    The matrices hold the obtained upper-triangle entries, completed by
    complex conjugation, except that quantum execution sets every diagonal
    overlap entry to one under the normalized-basis convention. Classical
    FixedGCIM computes both triangles and averages them before recording
    the upper triangle. No diagonal jitter or positive-semidefinite repair
    is applied.

    The solve keeps the overlap eigenvectors whose eigenvalues exceed
    `overlap_cutoff` and diagonalizes H in that subspace (canonical
    orthogonalization, Epperly et al. (2022), Algorithm 1.1, and
    Zheng et al. (2024), Appendix F, Eqs. (F1)-(F3)). No full-space state
    residual is computed.

    `offset_free_eigenvalues`. The first one or two `eigenvalues` are these
    values plus ``c_I``, rounded once each. They are therefore equal for
    ``c_I = 0``, and two Ritz values that round to the same physical value
    stay distinct in `offset_free_eigenvalues`. The pilot allocation of
    `PencilSampling` uses these energies for its per-setting variance
    estimates v_s (`ShotAllocation.variances`) and its exact-tie test.
    `ShotAllocation.gap` is their rounded difference `e1 - e0`.

    `projected_backward_error`. Rescaling the energy unit leaves the value
    unchanged, but adding an identity term to the operator changes
    `normF(H)` and `abs(E)` and therefore the value. Lanczos states its
    value on the normalized pencil instead.

    Attributes:
        hamiltonian: Projected Hamiltonian ``H = H0 + c_I S`` of shape (m, m)
            in the problem's energy unit, from ``H0`` without the identity
            term ``c_I I`` and from ``S``, completed from its upper triangle
            by conjugation. The solve used ``H0`` and added
            ``c_I`` to its Ritz values.
        overlap: Gram matrix ``S`` of shape (m, m), completed the same way.
        overlap_eigenvalues: Full ascending spectrum of ``S``, before the cutoff.
        eigenvalues: Ascending Ritz values of the kept subspace.
        offset_free_eigenvalues: The lowest one or two Ritz values that the
            solve computed from ``(H0, S)``, before ``c_I`` is added, in
            ascending order, one at `kept_rank` 1 and two at a larger rank.
            Empty when the solve failed. See `offset_free_eigenvalues`
            above.
        coordinate_vectors: Rows index the m basis states and columns the Ritz
            pairs. Each column is an S-normalized coefficient vector.
        kept_rank: Number of overlap directions above ``overlap_cutoff``.
        overlap_cutoff: Absolute overlap-eigenvalue threshold used by this solve.
        overlap_filter: `"deterministic_gram"` rejects a negative overlap mode
            beyond roundoff. `"sampled_positive_subspace"` keeps only positive
            modes above the cutoff of a sampled, possibly indefinite S.
        overlap_condition_number: Largest over smallest kept overlap eigenvalue.
        projected_residual: `norm2(Hc - ESc)` for the lowest Ritz pair.
        projected_backward_error: Dimensionless residual scaled by
            `(normF(H) + abs(E) normF(S)) norm2(c)`, on the physical pencil
            (H, S) in the Problem's energy unit, with `H = H0 + c_I S` when
            the solve removed an identity coefficient c_I. See
            `projected_backward_error` above.
        overlap_normalization_error: `abs(c^dagger S c - 1)` for the lowest Ritz pair.
        failure_reason: Code of the solver's rejection, or None when the solve completed.
        sampled_enclosure: For sampled quantum data, the outward-rounded
            interval `[c - sum_k |c_k|, c + sum_k |c_k|]` that contains the
            spectrum of the processed operator `c I + sum_k c_k P_k`, or None.
        sampled_enclosure_violation: Distance of the lowest Ritz value outside the
            interval `sampled_enclosure`, zero inside it, or None when
            unavailable.
        sampled_enclosure_passed: Whether the violation lies within
            `sampled_enclosure_rtol` times the largest enclosure endpoint
            magnitude.
        sampled_enclosure_rtol: Relative window used by the comparison that
            `sampled_enclosure_passed` reports.
        sampled_failure: Solver rejection code or `"ritz_outside_operator_enclosure"`.
        processing: Fixed description of the processing applied to the raw pencil.
    """

    hamiltonian: tuple[tuple[Complex128, ...], ...]
    overlap: tuple[tuple[Complex128, ...], ...]
    overlap_eigenvalues: tuple[Real, ...]
    eigenvalues: tuple[Real, ...]
    offset_free_eigenvalues: tuple[Real, ...] = ()
    coordinate_vectors: tuple[tuple[Complex128, ...], ...]
    kept_rank: Count
    overlap_cutoff: Annotated[Real, Field(gt=0)]
    overlap_filter: Literal["deterministic_gram", "sampled_positive_subspace"]
    overlap_condition_number: Annotated[Real, Field(ge=1)] | None
    projected_residual: Nonnegative | None
    projected_backward_error: Nonnegative | None
    overlap_normalization_error: Nonnegative | None
    failure_reason: Text | None
    # A noisy pencil can violate the processed operator enclosure while its
    # own eigensolve is numerically valid. These are not solver failures.
    sampled_enclosure: tuple[Real, Real] | None = None
    sampled_enclosure_violation: Nonnegative | None = None
    sampled_enclosure_passed: StrictBool | None = None
    sampled_enclosure_rtol: Nonnegative | None = None
    sampled_failure: Text | None = None
    processing: Literal["raw Hermitian completion; canonical positive-subspace projection"] = (
        "raw Hermitian completion; canonical positive-subspace projection"
    )

    @model_validator(mode="after")
    def _offset_free_length(self):
        if len(self.offset_free_eigenvalues) != min(2, len(self.eigenvalues)):
            raise ValueError("offset_free_eigenvalues must hold the lowest one or two Ritz values of the solve")
        return self

    @property
    def coefficients(self):
        """Coefficient vector of the lowest Ritz pair, the first column of `coordinate_vectors`.

        It is an empty tuple when no Ritz value exists. In the coordinates of
        all columns, the kept pencil is `(diag(eigenvalues), I)` up to the
        reported solve and normalization errors. Reading it performs no new
        projection or eigensolve.
        """
        return tuple(row[0] for row in self.coordinate_vectors) if self.eigenvalues else ()

    def _cutoff_summary(self):
        """Show the rank when the cutoff was applied, including an empty subspace."""
        if self.failure_reason and self.failure_reason != "no_usable_overlap_subspace":
            return []
        return [f"Overlap cutoff {Result._scalar_text(self.overlap_cutoff)}: kept rank "
                f"{self.kept_rank}/{len(self.overlap_eigenvalues)}"]

    def _sampled_summary(self):
        if self.overlap_filter != "sampled_positive_subspace":
            return []
        status = ("not assessed against" if self.sampled_enclosure_passed is None else
                  "within numerical window of" if self.sampled_enclosure_passed else "outside numerical window of")
        return [f"Sampled Ritz estimate: {status} processed Pauli enclosure {self.sampled_enclosure}; "
                f"violation={self.sampled_enclosure_violation}, relative window={self.sampled_enclosure_rtol}. "
                "Physical accuracy and ground identity not established."]

    def _validate_sampled_enclosure(self, reconstruction, *, sampled):
        """Recompute the sampled enclosure diagnostic from this pencil and require equality.

        A saved or reloaded pencil could otherwise carry diagnostic fields
        that belong to another Ritz value or operator. Deterministic pencils
        must carry no enclosure fields.
        """
        if self.overlap_filter != ("sampled_positive_subspace" if sampled else "deterministic_gram"):
            raise ValueError("pencil overlap filter differs from its selected observations")
        bounds = processed_pauli_enclosure(reconstruction) if sampled else None
        if self.sampled_enclosure != bounds:
            raise ValueError("sampled pencil enclosure differs from its processed operator")
        value = self.eigenvalues[0] if self.eigenvalues else None
        violation = None if bounds is None or value is None else max(bounds[0]-value, value-bounds[1], 0.)
        passed = None if violation is None else violation <= SAMPLED_PENCIL_ENCLOSURE_RTOL*max(map(abs, bounds))
        failure = None if bounds is None else self.failure_reason or (
            "ritz_outside_operator_enclosure" if passed is False else None)
        if (self.sampled_enclosure_rtol != (None if bounds is None else SAMPLED_PENCIL_ENCLOSURE_RTOL)
                or self.sampled_enclosure_violation != (violation if violation is None or isfinite(violation) else None)
                or self.sampled_enclosure_passed != passed or self.sampled_failure != failure):
            raise ValueError("sampled enclosure diagnostic differs from its actual Ritz estimate")


class ShotAllocation(Record):
    """The pilot decision of a `PencilSampling` Run: the two stage budgets, the shots of every setting and the pilot estimates.

    `FixedGCIMResult.shot_allocation`, `QFDResult.shot_allocation` and
    `ADAPTResult.shot_allocation` hold it. It is decided once, after the
    last pilot measurement and before the first main-stage measurement, and
    saved with the [Run](../../glossary.md#run).

    Resuming, loading and `result.analyze(...)` then read it as decided and
    never solve the pilot again or choose other shots, so a new
    `overlap_cutoff` changes the main pencil only. An allocation interrupted
    before its decision was saved is repeated from the pilot measurements
    after `run.resume(reanalyze=True)`, without measuring again.

    `pilot_counts`, `main_counts` and `variances` are in the
    [setting](../../glossary.md#setting) order of the pencil:

    - For `FixedGCIM` and `QFD`, it is the order of the experiments of the
      [Plan](../../glossary.md#plan).
    - For `ADAPT`, it is the order of the grouped settings of the final
      basis, by pair, quadrature and group, in which
      `ADAPTResult.group_moments` lists the records of an analyzed main
      stage.

    The fields below are read-only.

    `effective_fraction`. For `FixedGCIM` and `QFD`, the value is
    `"not_applicable"` when the operator is a multiple of the identity. For
    `ADAPT` it depends on the final basis rather than on the operator,
    because bounded growth on a multiple of the identity measures overlaps
    once its basis has two or more states. The shots that the ADAPT growth
    already spent stay counted when both stages have zero shots.

    `variances`. A negative v_s from rounding is kept as computed and makes
    the main stage uniform.

    `local_variance`. The local variance leaves out the noise of the pilot
    estimates, a change of kept rank at the cutoff, near-degenerate Ritz
    values and device bias.

    Attributes:
        sampling: The requested `PencilSampling`.
        pilot_shots: Shots of the pilot stage, B_p of `PencilSampling`, or 0
            when no setting is measured.
        main_shots: Shots of the main stage, `total_shots - B_p` when
            settings are measured, or 0 when none is.
        effective_fraction: `B_p/total_shots` as an exact ratio in lowest
            terms (a `Rational` record), or `"not_applicable"` when the
            pencil has no setting to measure, so that both stages have zero
            shots and `pilot_counts`, `main_counts` and `variances` are
            empty. See `effective_fraction` above.
        pilot_counts: Shots of each setting in the pilot stage.
        main_counts: Shots of each setting in the main stage, each at least
            2, summing to `main_shots`.
        variances: For each setting, the pilot estimate v_s of the per-shot
            variance of the first-order change that one shot of the setting
            makes in the lowest Ritz value, in squared energy units, or None
            where the pilot moments give no estimate: a setting with one
            pilot shot, a negative variance estimate or an overflow. Empty
            when the pilot solve failed or no setting is measured. See
            `variances` above.
        fallback_reason: Why the main stage takes the uniform split, or None
            when its shots follow `variances`. The codes are:

            - `"pilot_solve_failed"`, with the solver's code in the
              `failure_reason` of the pilot pencil
            - `"pilot_solution_nonfinite"`
            - `"pilot_lowest_ritz_degenerate"`, when the two lowest
              offset-free Ritz values are equal
            - `"pilot_variance_unusable"`
            - `"pilot_variances_all_zero"`. An all-zero estimate does not
              mean zero uncertainty.
        local_variance: `sum_s v_s/N_s` over the main-stage shots N_s, the
            variance of the lowest Ritz value that a linear model at the
            pilot solution predicts for the main stage, or None when a v_s
            is missing or unusable. It is not a confidence bound. See
            `local_variance` above.
        gap: The rounded difference `e1 - e0` of the two lowest offset-free
            Ritz values of the pilot solve
            (`ProjectedPencil.offset_free_eigenvalues`), or None at kept rank
            1, after a failed solve or without a pilot. No tolerance is
            applied to it, and a nonzero gap does not show that the lowest
            value is simple.
        gap_frame: Fixed statement that `gap` belongs to the offset-free
            values, not to the physical `eigenvalues`.
        pilot: The pilot [`ProjectedPencil`][nwqlib.algorithms.gcim.fixed_basis.ProjectedPencil],
            solved at the Method's `overlap_cutoff`, with the physical Ritz
            values and enclosure diagnostic of its own solve. The decision
            used its offset-free values, coefficients and kept rank. None
            when no setting is measured.
    """

    sampling: PencilSampling
    pilot_shots: Count
    main_shots: Count
    effective_fraction: Rational | Literal["not_applicable"]
    pilot_counts: tuple[PositiveInt, ...]
    main_counts: tuple[PositiveInt, ...]
    variances: tuple[Real | None, ...]
    fallback_reason: Text | None
    local_variance: Nonnegative | None
    gap: Nonnegative | None
    gap_frame: Literal["rounded difference of the two lowest offset-free Ritz values of the pilot solve"] = (
        "rounded difference of the two lowest offset-free Ritz values of the pilot solve")
    pilot: ProjectedPencil | None

    def _summary(self, pencil, moments):
        """Return the line that `print(result)` shows for this decision beside the main ``pencil``.

        ``moments`` are the Result's main-stage ``group_moments``, one per
        returned histogram, so their shots add up to the main shots that the
        analysis used. These include selected additional main measurements and
        can differ from the allocated ``main_shots``.
        """
        if self.pilot is None:
            return ("Shot allocation: not applicable, because the operator is a multiple of the identity and needs "
                    "no shots")
        rule = "pilot allocation" if self.fallback_reason is None else f"uniform main stage ({self.fallback_reason})"
        main = "no" if pencil is None else pencil.kept_rank
        used = sum(moment.shots for moment in moments)
        return (f"Shot allocation: {rule}; {self.pilot_shots} pilot and {self.main_shots} main shots allocated, "
                f"{used} returned main shots analyzed; kept rank {self.pilot.kept_rank} in the pilot and {main} in "
                "the main pencil. The local variance comes from a linear model at the pilot solution and the "
                "allocated main shots and is not a confidence bound")


def _check_shot_allocation(allocation, missing, plan, label):
    """Require a Result's ``ShotAllocation`` exactly on a ``PencilSampling`` Plan, once main-stage data exist.

    The decision must name the Plan's ``PencilSampling`` and one main count
    per experiment. Without it the Result predates the decision, so it holds
    no main-stage data and lists every experiment in ``missing``.
    """
    sampling = plan.method.sampling
    if allocation is not None and (sampling is None or allocation.sampling != sampling
                                   or len(allocation.main_counts) != len(plan.experiments)):
        raise ValueError(f"{label} shot allocation belongs to another Plan's PencilSampling")
    if sampling is not None and allocation is None and set(missing) != {e.name for e in plan.experiments}:
        raise ValueError(f"{label} main-stage data need the shot allocation decided after the pilot stage")


def sampled_pencil_fields(diagnostics):
    """Return the ``sampled_*`` ProjectedPencil fields of a sampled enclosure diagnostic, or an empty dict when there is none.

    A nonfinite violation is stored as None.
    """
    if diagnostics is None:
        return {}
    violation = diagnostics["enclosure_violation"]
    return dict(sampled_enclosure=tuple(diagnostics["enclosure_bounds"]),
        sampled_enclosure_violation=violation if violation is None or isfinite(violation) else None,
        sampled_enclosure_passed=diagnostics["enclosure_passed"],
        sampled_enclosure_rtol=diagnostics["enclosure_relative_tolerance"],
        sampled_failure=diagnostics["failure_reason"])


def processed_pauli_enclosure(reconstruction):
    """Return an outward-rounded interval that contains the processed operator's spectrum.

    For ``A = cI + sum_k c_k P_k`` each Pauli string has unit operator norm, so
    the spectrum lies in ``[c - sum_k |c_k|, c + sum_k |c_k|]`` by the triangle
    inequality. Every Ritz value of an exact pencil lies inside this interval,
    because a Rayleigh quotient of ``A`` cannot leave ``[lambda_min, lambda_max]``.
    Each rounding step moves outward so binary64 evaluation cannot shrink
    it. ``fsum`` rounds to nearest, so the radius is moved up one more unit
    in the last place after the sum. No full-space action is needed.
    Returns None when an endpoint is not finite.
    """
    try:
        with np.errstate(over="ignore"):
            radius = fsum(np.nextafter(np.abs(reconstruction._nonidentity_coefficient_array()), np.inf))
            if radius:
                radius = float(np.nextafter(radius, np.inf))
            center = reconstruction.identity_shift
            bounds = (float(np.nextafter(center-radius, -np.inf)), float(np.nextafter(center+radius, np.inf)))
    except OverflowError:
        return None
    return bounds if all(map(isfinite, bounds)) else None


# Shown with ``negative_deterministic_overlap_eigenvalue`` when an
# off-diagonal pair has no overlap bound. The solve then receives zero input
# allowance and refuses when min_k s_hat_k < -tau_ro, with
# tau_ro = B*eps*max_k |s_hat_k| the eigensolver roundoff allowance. The
# negative-mode check precedes rank filtering, so overlap_cutoff cannot
# change it.
UNQUALIFIED_GRAM_REFUSAL = (
    "The computed Gram matrix has a negative eigenvalue beyond the solver's roundoff allowance, "
    "and an off-diagonal preparation has no qualified state-error bound. Retry with sampled "
    "acquisition using shots, use an ADAPT construction whose native preparations have qualified "
    "receipts, or remove redundant trial states from the fixed basis. Increasing overlap_cutoff "
    "does not change this negative-eigenvalue check."
)


def _exact_overlap_allowance(basis_size, pair_bounds):
    """Return the Gram-error allowance of an overlap obtained by exact pair reductions, or None.

    ``pair_bounds[(i, j)]`` is the outward entry bound ``E^S_ij`` of each
    obtained off-diagonal overlap (``pair_reducer.entry_bounds``, pooled by
    ``pooled_bound`` over repeated computations), from the preparation
    record of each pair. With solved diagonal S fixed to one, ``E^S_ii = 0``.
    Then

        ||S_hat - S||_2 <= max_i sum_(j != i) E^S_ij <= (B - 1) max_(i<j) E^S_ij,

    where B is the full basis size. The bound needs no statistical
    independence assumption or union factor. It covers only the error of
    obtaining and assembling the overlap, leaving trial-space, truncation,
    eigensolve and ground-identification sources separate. An unresolved
    state-error bound in the preparation record of any off-diagonal pair
    makes the allowance unavailable (None), not zero.
    """
    errors = np.zeros((basis_size, basis_size))
    for (left, right), bound in pair_bounds.items():
        if left == right:
            continue
        if bound is None:
            return None
        errors[left, right] = errors[right, left] = bound
    return entrywise_gram_allowance(errors)


def _offset_free_requirements(operator, count, shift):
    """Return the (bytes, work) that ``_offset_free_actions`` adds to ``count`` plain actions.

    Zero shift, Pauli input and other representations add nothing. Dense
    input copies every row of A once in blocks, d**2 entry copies, and
    subtracts c from d diagonal entries. Its one refilled row block and the
    block product are d-by-b arrays of ``_classical_projection_requirements``.

    A Run creates its shifted canonical CSR/CSC matrix once, shares its
    original pattern only when every diagonal is present, and counts that
    matrix's bytes for all later actions. Setup work is counted once and each
    action visits the shifted pattern, including inserted diagonals. With h
    missing diagonals the extra work is ``W_setup + count*h`` on the first
    computation and ``count*h`` on a cache hit, relative to the
    ``count*(z + d)`` of the plain actions. The bytes are
    ``_shifted_sparse_requirements``. This count includes the setup, so it
    overestimates the cost for a caller that reuses a Run's shifted operator.
    Before the scan, h is bounded by d
    from counts alone.
    """
    if not shift:
        return 0, 0
    representation = operator.reference.representation
    d = operator.basis.dimension
    if representation == "dense":
        return 0, d * d + d
    if representation in ("csr", "csc"):
        size, setup, h = _shifted_sparse_requirements(operator)
        return size, setup + count * h
    return 0, 0


def _nonidentity_table(operator):
    """Return the packed nonidentity rows of a Pauli operator, whose sum is ``A - c_I I``.

    The identity row has zero flip and phase words. The kept rows stay in
    stored order with their coefficients, and no label string is formed.
    """
    from nwqlib.operators._pauli import PauliTerms

    table = operator.pauli_terms()
    keep = table.x.any(axis=1) | table.z.any(axis=1)
    return PauliTerms._snapshot(table.num_qubits, table.x[keep], table.z[keep], table.coefficients[keep])


def _shifted_sparse(operator, shift, *, max_bytes):
    """Return ``A - shift*I`` of a canonical CSR/CSC operator as one read-only sparse matrix, built once.

    Apply the operator after subtracting its identity shift from the stored
    diagonal. A Run may reuse one shifted CSR/CSC value array. Stored
    diagonal entries receive one binary64 subtraction, and missing diagonal
    entries become the exactly represented negative shift. The sparse
    pattern is shared only when it already contains every diagonal position.
    Multiplication order can differ from a blockwise application even though
    the shifted entries are identical.

    A first scan finds the diagonal positions and counts the h missing
    diagonals, the output size is checked against ``max_bytes``, then a
    second pass fills it. With z stored entries, d lines and index itemsize I
    the persistent storage is ``B_shifted = 16z`` when h = 0 and the
    immutable indices and pointers are shared, and
    ``(16 + I)(z + h) + I(d + 1)`` when h > 0. The scan is array-vectorized,
    so its line-index and mask arrays, ``(I + 1)z`` bytes, and for h > 0 the
    union's concatenated values, indices, lines and sort order join the
    setup scratch (``_shifted_sparse_requirements``).
    """
    from scipy import sparse

    matrix = operator._data
    representation = operator.reference.representation
    d = operator.basis.dimension
    indptr, indices = matrix.indptr, matrix.indices
    lines = np.repeat(np.arange(d, dtype=indices.dtype), np.diff(indptr))
    on_diagonal = indices == lines
    present = np.zeros(d, dtype=bool)
    present[lines[on_diagonal]] = True
    missing = np.flatnonzero(~present).astype(indices.dtype)
    _check_bytes(_shifted_sparse_requirements(operator, len(missing))[0], max_bytes, "shifted sparse operator")
    values = matrix.data.astype(np.complex128, copy=True)
    values[on_diagonal] -= shift
    kind = sparse.csr_matrix if representation == "csr" else sparse.csc_matrix
    if not len(missing):
        values.flags.writeable = False
        shifted = kind((values, indices, indptr), shape=matrix.shape, copy=False)
        # The constructor may downcast the index arrays. Assigning the
        # originals shares the immutable pattern without a copy.
        shifted.indices, shifted.indptr = indices, indptr
        return shifted
    all_lines = np.concatenate((lines, missing))
    all_indices = np.concatenate((indices, missing))
    all_values = np.concatenate((values, np.full(len(missing), -shift, dtype=np.complex128)))
    del lines, values
    order = np.lexsort((all_indices, all_lines))
    counts = np.bincount(all_lines, minlength=d)
    pointers = np.zeros(d + 1, dtype=indices.dtype)
    np.cumsum(counts, out=pointers[1:])
    result_values = all_values[order]
    result_values.flags.writeable = False
    result_indices = all_indices[order]
    shifted = kind((result_values, result_indices, pointers), shape=matrix.shape, copy=False)
    shifted.indices, shifted.indptr = result_indices, pointers
    return shifted


def _shifted_sparse_requirements(operator, missing=None):
    """Return ``(bytes, setup work, missing diagonals)`` of ``_shifted_sparse``.

    ``missing`` is the counted h, or None for the count-only bound h <= d.
    Bytes are the persistent storage ``B_shifted`` plus the setup scratch of
    the vectorized scan and, for h > 0, of the union. One sufficient count of
    element visits for the two-pass scan is ``W_setup = 4z + 6d + 3h``.
    """
    matrix = operator._data
    d = operator.basis.dimension
    z = matrix.nnz
    itemsize = matrix.indices.dtype.itemsize
    h = d if missing is None else missing
    persistent = 16 * z if not h else (16 + itemsize) * (z + h) + itemsize * (d + 1)
    scratch = (itemsize + 1) * z + d + itemsize * h
    if h:
        scratch += (16 + 16 + 2 * itemsize + 8) * (z + h) + 8 * (d + 1)
    return persistent + scratch + 65536, 4 * z + 6 * d + 3 * h, h


def _offset_free_actions(operator, columns, shift, out, *, max_bytes, max_products, shifted=None,
                         limit_name="max_products"):
    """Fill ``out`` with ``(A - shift*I) V`` for the columns of V, with the shift removed from A first.

    ``columns`` and ``out`` are complex128 arrays of shape ``(d, k)`` that do
    not overlap. Forming ``A v`` and subtracting ``shift*v`` afterwards would
    leave the rounding of the diagonal term, about u*|shift|*|v_i| in entry
    i, which the ill-conditioned projected solve then amplifies. Removing the
    shift from the stored operator rounds only ``A_ii - shift``, with
    relative error u of the smaller difference.

    - Pauli: one grouped ``apply_terms`` call of the nonidentity terms, whose
      sum is ``A - shift*I`` exactly, on the whole block, writing into
      ``out``. Each group's diagonal is computed once per coordinate tile
      and shared by all k columns.
    - Zero shift, or a representation ``_mean_diagonal`` does not shift:
      ``operator.matvec`` of each column.
    - Dense: blocks of at most k rows are copied, their diagonal entries
      shifted and multiplied by all columns at once, so A is copied once and
      a block never exceeds one d-by-k array.
    - CSR/CSC: one product with the shifted sparse operator of
      ``_shifted_sparse``, built here or passed as ``shifted`` by a Run that
      reuses it, and no dense copy of A is made
      (``_offset_free_requirements``).
    """
    representation = operator.reference.representation
    d = operator.basis.dimension
    if representation == "pauli":
        from nwqlib.operators._pauli import apply_terms

        return apply_terms(_nonidentity_table(operator), columns, num_qubits=d.bit_length() - 1, out=out)
    if not shift or representation not in ("dense", "csr", "csc"):
        for index in range(columns.shape[1]):
            out[:, index] = operator.matvec(columns[:, index], max_bytes=max_bytes, max_products=max_products,
                                            limit_name=limit_name)
        return out
    count = columns.shape[1]
    matrix = operator._data
    if representation == "dense":
        # One row-block buffer is refilled, so a single block is live.
        block = np.empty((count, d), dtype=complex)
        for start in range(0, d, count):
            stop = min(d, start + count)
            rows = block[: stop - start]
            rows[...] = matrix[start:stop]
            rows[np.arange(stop - start), np.arange(start, stop)] -= shift
            out[start:stop] = rows @ columns
        return out
    if shifted is None:
        shifted = _shifted_sparse(operator, shift, max_bytes=max_bytes)
    out[...] = shifted @ columns
    return out


def _classical_projection_requirements(operator, columns, shift, preparation_bytes, basis_size):
    """Return the ``(bytes, work)`` of one classical projection over ``columns`` distinct states.

    Classical GCiM fills normalized trial columns V and shifted actions
    W=(A−cI)V in two preallocated complex arrays. Together they hold 32bN
    bytes for b columns of length N. Conjugating inner products form H₀=V†W
    and S=V†V without an additional state block. The byte count of the
    projection adds the b-by-b matrices and the preparation, operator and
    action workspace. The stored physical Hamiltonian is H=H₀+cS.

    With ``k = columns`` distinct states of length N and ``m = basis_size``,
    the stages are sequential and the peak is their maximum,
    ``max{16kN + B_preparation, B_action stage, 32kN + 512m² + B_dot}``
    (``B_Gram = 32kN + 512m² + B_dot``, with ``B_dot = 0`` for
    ``np.vdot`` of contiguous columns, which conjugates inside the
    reduction). ``B_preparation`` is the largest known preparation of one
    column. The action stage of Pauli input is the shared block-action
    formula ``pauli_action_requirements`` at k columns with an input known
    to be complex (its input and output are V and W) and the count-only flip
    bound ``g = min(L, N)``, plus ``64L`` bytes for the routine's packed
    nonidentity table (``_nonidentity_table``, the masked row copies and
    their read-only copy, 32 bytes per row each). Other input holds V
    and W plus ``32kN`` bytes for two further d-by-k arrays: the refilled
    dense row block and its product, or SciPy's C-ordered copy of the
    column block and the sparse block product, or the per-column route's
    action. The operator action's own workspace and the sparse blocks of
    ``_offset_free_requirements`` are added. ``512m²`` is
    ``_projected_solve_bytes``, which covers the small matrices and their
    temporary Hermitian parts. Work is the block action (Pauli) or k plain
    actions plus the shift removal, and ``2 m² N`` scalar products for the
    two Gram matrices of m² conjugating dots each.
    """
    from nwqlib.operators._pauli import pauli_action_requirements
    from nwqlib.operators.inputs import _matvec_requirements

    d = operator.basis.dimension
    k = columns
    if operator.reference.representation == "pauli":
        table = operator.pauli_terms()
        terms = int(np.count_nonzero(table.x.any(axis=1) | table.z.any(axis=1)))
        action_bytes, action_work = pauli_action_requirements(
            d, terms, min(terms, d), columns=k, complex_input=True)
        action_bytes += 64 * terms
    else:
        _, matvec_bytes, matvec_work = _matvec_requirements(operator)
        shift_bytes, shift_work = _offset_free_requirements(operator, k, shift)
        action_bytes = 64 * k * d + matvec_bytes + shift_bytes
        action_work = k * matvec_work + shift_work
    stage_bytes = max(
        16 * k * d + preparation_bytes,
        action_bytes,
        32 * k * d + _projected_solve_bytes(basis_size),
    )
    return stage_bytes, action_work + 2 * basis_size * basis_size * d


def _coefficient_mass(coefficients):
    """Return an outward upper bound on ``C1 = sum |c_t|`` of the given coefficients, as a float.

    Each rounding step moves upward, so binary64 evaluation cannot shrink it.
    """
    with np.errstate(over="ignore"):
        mass = fsum(float(np.nextafter(abs(complex(c)), np.inf)) for c in coefficients)
    return float(np.nextafter(mass, np.inf)) if mass else 0.0


def pair_reduction_point(identity, coefficients, q, *, diagonal, ancilla=True, point="pair"):
    """Return the ``block_matrix_elements`` reduction point of one exact pair query.

    ``identity`` is the content hash of the processed Pauli operator
    whose nonidentity ``coefficients`` (in stored order) form H0, and ``q``
    the system width. ``diagonal`` selects the diagonal system-state layout,
    with the ancilla at bit 0 or, without ``ancilla``, the system register
    alone. ``point`` is the point identity.
    """
    from nwqlib.core.planning import ObservationPoint
    from .pair_reducer import REDUCER, pair_parameters

    terms = len(coefficients)
    parameters = pair_parameters(left=0, right=0 if diagonal else 1, qubits=q, identity=identity, terms=terms,
                                 flips=min(terms, 1 << q), c1=_coefficient_mass(coefficients).hex(),
                                 ancilla=ancilla)
    return ObservationPoint(id=point, kind="reduction", reducer=REDUCER, parameters=parameters)


def _pair_table(operator):
    """Bind the operator's packed nonidentity table for the Plan's pair reductions."""
    from .pair_reducer import bind_table

    return bind_table(operator.reference.identity, lambda: _nonidentity_table(operator))


def _pair_work_total(plan):
    """Return the summed registered work of the Plan's pair reductions.

    The sum depends only on the Plan's immutable experiments, so it is parsed
    once per Plan object and kept in the Plan's derived-value cache. Later
    calls, such as one ``reduction_allowance`` call per point, read it
    without decoding the M pair parameters again.
    """
    import json
    from .pair_reducer import pair_work

    if "gcim_pair_work_total" not in plan._cache:
        plan._cache["gcim_pair_work_total"] = sum(
            pair_work(json.loads(point.parameters))
            for experiment in plan.experiments if experiment.readout is not None
            for point in experiment.readout.positions if point.kind == "reduction")
    return plan._cache["gcim_pair_work_total"]


def fixed_pair_preparations(basis, rule):
    """Return the ``PairPreparation`` of every off-diagonal pair of a FixedGCIM basis under ``rule``.

    Each supplied state is one opaque preparation block, so under
    ``"prefix"`` a pair shares a prefix only when its two preparations are
    the same block: equal preparation records and, for a supplied circuit,
    the same stored circuit. A supplied circuit's preparation record names a
    declared identifier, which does not show that two circuits apply the
    same gates and global phase. Equal records of every other preparation
    name equal stored data, from which the circuit is built
    deterministically. No algebraic equivalence is searched.
    """
    pairs = []
    for i in range(len(basis)):
        for j in range(i + 1, len(basis)):
            left, right = basis[i], basis[j]
            same = (rule == "prefix" and left.preparation == right.preparation
                    and (left.preparation.implementation != "qiskit.supplied" or left._native is right._native))
            pairs.append(PairPreparation(pair=(i, j), route="prefix" if same else "controlled",
                                         shared_blocks=int(same)))
    return tuple(pairs)


def _fixed_pair_recipes(basis, pairs):
    """Return the system preparation blocks of a FixedGCIM basis and the ``_joint_state_blocks`` recipe of every pair.

    State i is the one block ``basis_i``. ``pairs`` are the off-diagonal
    ``PairPreparation`` records (``fixed_pair_preparations``). A prefix pair
    joins two identical preparations, so their one block is the common
    prefix and both controlled remainders are empty. A controlled pair has
    an empty prefix, block i on the ancilla's zero branch and block j on its
    one branch. A diagonal pair runs its block alone.
    """
    prepared = [select_preparation(f"basis_{i}", state) for i, state in enumerate(basis)]
    recipes = {(i, i): ((i,), (), ()) for i in range(len(basis))}
    for item in pairs:
        i, j = item.pair
        recipes[i, j] = ((i,), (), ()) if item.route == "prefix" else ((), (i,), (j,))
    return prepared, recipes


def _joint_state_blocks(prepared, recipes, controlled=None):
    """Return the blocks, their definitions and each pair's preparation children, built from per-pair recipes.

    The block-IR producer of the joint states of FixedGCIM and QFD, exact
    and sampled. ``prepared`` lists the uncontrolled system blocks, and
    ``recipes[i, j]`` for ``i <= j`` is ``(common, left, right)``: positions
    in ``prepared`` of the blocks that run once without control, of those
    controlled on the ancilla's zero branch and of those controlled on its
    one branch, each list in execution order. With C, L and R the products
    of the three lists, an off-diagonal pair runs C on the system, H on the
    ancilla, then, when L is nonempty, X, the controlled blocks of L and X
    again, and then the controlled blocks of R. This prepares
    ``chi_ij = (|0> L C|0> + |1> R C|0>)/sqrt(2)``, so ``phi_i = L C|0>`` and
    ``phi_j = R C|0>``. The global phase of C multiplies both branches and
    cancels in every ``<phi_i|P|phi_j>``. The controlled form of block k is
    ``controlled[k]`` when the caller supplies it, a block with a first
    one-qubit port ``control`` and the system port, and otherwise the
    selected composite definition ``forward_k`` of block k. Either way the
    controlled block's global phase becomes the relative phase of its
    branch. The recipe generator owns the phases: a common prefix is exact
    only when both complete preparations begin, in execution order, with
    the same blocks, phases included. A diagonal pair ``(i, i)`` runs its
    common blocks alone, with no ancilla gate. The ancilla blocks are the
    selected one-qubit preparations of ``|+>`` and ``|1>``, whose direct
    constructors are exactly H and X. Returns ``(blocks, definitions,
    children)`` with ``children[i, j]`` the definition names in order. The
    ancilla is qubit 0 of each circuit.
    """
    h = select_preparation("ancilla_h", ingest_vector(np.array([2**-0.5, 2**-0.5], dtype=complex)))
    x = select_preparation("ancilla_x", ingest_vector(np.array([0.0, 1.0], dtype=complex)))
    supplied = controlled or {}
    forward = {k: supplied[k] if k in supplied else transform_block(f"forward_{k}", prepared[k], control=True)
               for k in sorted({k for _, left, right in recipes.values() for k in (*left, *right)})}
    names = {k: block.record.signature.name for k, block in forward.items()}
    blocks = [h, x, *forward.values(), *prepared]
    definitions = [
        Definition(id=f"{verb}_{wire}", node=cls(wire=wire))
        for verb, cls in (("allocate", Allocate), ("release", Release))
        for wire in ("ancilla", "system")
    ]
    for block in blocks:
        name = block.record.signature.name
        definitions.append(Definition(id=name, node=BlockCall(signature=name, ports=tuple(
            PortMap(port=p.name, wire="ancilla" if p.name == "control" or block in (h, x) else "system")
            for p in block.record.signature.quantum))))
    children = {}
    for (i, j), (common, left, right) in recipes.items():
        children[i, j] = [prepared[k].record.signature.name for k in common]
        if i != j:
            children[i, j].append("ancilla_h")
            if left:
                children[i, j] += ["ancilla_x", *(names[k] for k in left), "ancilla_x"]
            children[i, j] += [names[k] for k in right]
    return blocks, definitions, children


def _exact_pair_construction(prepared, recipes, b, operator, q, metadata, controlled=None):
    """Return the blocks, definitions and experiments of the exact per-pair computation.

    Each off-diagonal pair ``(i, j)``, ``i < j``, of the b basis states
    prepares its phase-faithful joint state from its recipe
    (``_joint_state_blocks`` with ``prepared``, ``recipes`` and
    ``controlled``), so the ancilla's zero branch holds ``phi_i`` and its
    one branch ``phi_j``. Each diagonal pair prepares its system state once.
    Every experiment is one trajectory whose end point is the registered
    ``block_matrix_elements`` reduction of that pair, returning
    ``(H0_ij, S_ij)``, and its setting carries ``metadata``. Whether the
    preparation record supplies a state-error bound depends on the
    operations and parameters of the resulting Qiskit circuit.
    """
    from nwqlib.core.planning import ObservationPoint
    from .pair_reducer import REDUCER, pair_parameters

    table = _nonidentity_table(operator)
    terms = len(table)
    flips = min(terms, 1 << q)
    c1 = _coefficient_mass(table.coefficients.tolist()).hex()
    blocks, definitions, children = _joint_state_blocks(prepared, recipes, controlled)
    experiments = []
    for left, right in pair_acquisitions(b, terms):
        name = f"pair_{left}_{right}"
        sequence = ["allocate_ancilla", "allocate_system", *children[left, right], "release_ancilla",
                    "release_system"]
        body, batch = f"body_{name}", f"batch_{name}"
        definitions.append(Definition(id=body, node=Sequence(children=tuple(sequence))))
        definitions.append(Definition(id=batch, node=MeasurementBatch(
            body=body, settings=(Setting(label=name, metadata=metadata),), repetitions=1,
            observation_kind="trajectory")))
        parameters = pair_parameters(left=left, right=right, qubits=q, identity=operator.reference.identity,
                                     terms=terms, flips=flips, c1=c1)
        point = ObservationPoint(id="pair", kind="reduction", reducer=REDUCER, parameters=parameters)
        experiments.append(Experiment(name=name, batch=batch, setting_index=0,
                                      readout=ReadoutDetails(positions=(point,))))
    return blocks, definitions, experiments


def _check_projected_solve_work(b, cap, what, owner="FixedGCIM"):
    """Reject a ``b``-by-``b`` projected solve whose work ``_projected_solve_work(b)`` exceeds ``cap``.

    The error message names the needed work and the field of the Method
    class ``owner`` that limits it. A sampled Plan also checks its grouped
    analysis against the same field.
    """
    work = _projected_solve_work(b)
    if exceeds(work, cap):
        raise ResourceLimitError(
            f"{what} needs {work} work units for basis size {b}, exceeding max_analysis_work={cap}. "
            f"Raise {owner}.max_analysis_work to at least {work} or reduce the basis size."
        )


def _pencil_admission(method, q, b, terms, nonidentity, shots, quadratures, label="GCIM", sampling=None):
    """Check the known requirements of a b-state pencil before its settings exist and return ``(groups, e)``.

    ``method`` is the planning FixedGCIM or QFD, whose limit fields the
    checks read and whose class name the messages give, ``terms`` the
    recorded ``PauliArrays`` with ``nonidentity`` nonidentity rows on ``q``
    system qubits and ``quadratures`` the resolved quadratures. ``shots``
    is None for exact pairs, the minimum per setting per stage with
    ``PencilSampling`` and the count per setting otherwise. ``groups`` is
    the recorded QWC partition of a sampled Plan, empty otherwise, and
    ``e`` the number of settings: exact pair reductions or grouped
    measurements. A complete sampled pass needs at least one populated
    bin per setting. read_groups checks the actual bins before decoding.
    """
    owner = type(method).__name__
    # A sampled Plan records its QWC partition before settings expansion.
    # The scalar-identity shortcut acquires no pencil and needs no groups.
    groups = sampled_groups(terms, q, method) if shots and nonidentity else ()
    e = ((sampled_setting_count(b, len(groups), quadratures) if shots else pair_count(b, nonidentity))
         if nonidentity else 0)
    if sampling:
        pilot_split(sampling.total_shots, sampling.pilot_fraction, e)
    if not nonidentity:
        return groups, e
    # Bytes: the projected-solve allowance of the b-by-b pencil plus an
    # untuned 256 bytes per setting for its name, Setting, body/batch
    # Definitions and Experiment record, and for a sampled Plan the
    # G*n + 8L logical basis and index bytes of its group description.
    # 256E is an untuned record allowance, not a derived Python-heap bound.
    _check_bytes(
        _projected_solve_bytes(b) + 256 * e
        + sum(q + 8 * len(group.indices) for group in groups),
        method.max_bytes,
        f"{label} selected pairs and projected workspace",
    )
    _check_projected_solve_work(b, method.max_analysis_work, "projected solve", owner)
    if groups:
        _GroupedPass(q, ((len(g.indices), 1) for g in groups), nonidentity, b,
                     oriented=False, copies=e // len(groups)).check(method, owner, minimum=True)
    return groups, e


def sampled_groups(table, q, method):
    """Return the recorded QWC partition of the nonidentity rows of ``table``.

    The rows are partitioned by the deterministic first-fit grouping
    ``PauliTerms.group(strategy="qwc")``, whose arrays are checked against
    ``max_bytes`` of ``method``, the planning FixedGCIM or QFD, before any
    setting is expanded. Each group's basis carries the single non-I letter of its
    members on every qubit of the union of their supports.
    """
    rows = tuple((p, c) for p, c in table.rows() if p != "I" * q)
    if not rows:
        return ()
    packed = pauli_table(rows, num_qubits=q, max_bytes=method.max_bytes)
    partition = packed.group(strategy="qwc", max_bytes=method.max_bytes)
    # The grouping is qubit-wise commuting, so each column's largest letter is
    # the group's basis letter. FixedGCIMReconstruction._sampled_partition
    # checks that property at every construction and load, so this producer
    # does not check it again. Removing that check needs a check here first.
    letters = _letter_matrix(rows, q)
    return tuple(SampledGroup(basis=letters[list(indices)].max(axis=0).tobytes().decode("ascii"), indices=indices)
                 for indices in partition.groups)


def _letter_matrix(rows, q):
    """Return the ASCII letters of the labels of ``rows``, one row of ``q`` bytes per Pauli row."""
    return np.frombuffer("".join(label for label, _ in rows).encode("ascii"), dtype=np.uint8).reshape(len(rows), q)


def pencil_pairs(b):
    """Yield the upper-triangle pairs ``(i, j)``, ``i <= j``, of a complete b-state pencil, row by row."""
    for i in range(b):
        for j in range(i, b):
            yield i, j


def sampled_settings(pairs, group_count, quadratures="complex"):
    """Enumerate ``(name, i, j, quadrature, group)`` of the grouped settings of the requested pairs.

    An off-diagonal pair ``i < j`` has one setting per measured quadrature
    and system group, ``max(1, G)`` groups each. Group zero supplies the
    overlap. Under ``quadratures="real"`` an off-diagonal pair measures only
    its real part, because a structurally real pencil has
    ``Im H_ij = Im S_ij = 0`` exactly. A diagonal pair has one
    real setting per group, since ``S_ii = 1`` and ``H_ii`` is real. For M
    pairs with D diagonal ones and Q measured quadratures the count is
    ``Q(M - D) max(1, G) + DG``, which for the complete b-state pencil is
    ``b**2 G`` with Q = 2 and ``b(b+1)G/2`` with Q = 1.
    """
    parts = ("real",) if quadratures == "real" else ("real", "imag")
    for i, j in pairs:
        for quad in ("real",) if i == j else parts:
            for g in range(group_count if i == j else max(1, group_count)):
                yield f"group_{i}_{j}_{quad}_{g}", i, j, quad, g


def sampled_setting_count(b, group_count, quadratures="complex"):
    """Return the number of ``sampled_settings`` of the complete b-state pencil without enumerating them.

    ``bG + Q b(b-1)/2 max(1, G)`` with Q measured off-diagonal quadratures,
    which for ``G >= 1`` is ``b**2 G`` (Q = 2) and ``b(b+1)G/2`` (Q = 1).
    """
    return b * group_count + (1 if quadratures == "real" else 2) * (b * (b - 1) // 2) * max(1, group_count)


def _sampled_construction(prepared, recipes, q, metadata, groups, shots, settings, controlled=None, sampling=None):
    """Return the blocks, definitions, experiments and stage Program fields of the grouped sampled measurements.

    An off-diagonal pair ``(i, j)`` prepares the exact-pair joint state
    ``chi_ij = (|0> phi_i + |1> phi_j)/sqrt(2)`` from its recipe
    (``_joint_state_blocks`` with ``prepared``, ``recipes`` and
    ``controlled``). For ``z_k = <phi_i|P_k|phi_j>``, direct multiplication of the two ancilla
    blocks gives ``<X_a P_k> = Re z_k`` and ``<Y_a P_k> = Im z_k``, with a
    positive Y sign. The X readout applies H and the Y readout S^dagger then
    H to the ancilla. A diagonal pair prepares ``phi_i`` directly and
    measures the system group only. Each group's system readout rotates X
    positions by H, Y positions by S^dagger then H, and leaves I and Z.
    Every readout is the exact primitive basis change of
    ``select_pauli_group_basis`` on the one port ``system`` of its register,
    for the one-letter ancilla label X or Y or the group's basis word (qubit
    0 rightmost). With V = H and V = H S^dagger, ``V^dagger Z V`` is X and Y
    without a scalar phase, so measuring Z after V measures the label.

    The ancilla is qubit 0 and classical bit 0. System qubit k is
    classical bit k + 1, so a displayed key reads ``system_bits phase``. Two
    shared classical declarations of common width ``n + 1`` keep every
    setting's layout equal. A diagonal setting leaves the ancilla classical
    bit at its initial zero and measures the full system register.
    Off-diagonal settings measure both registers. Every measurement starts
    fresh with ``shots`` repetitions, and each setting carries ``metadata``.
    ``settings`` are the planned ``sampled_settings``.

    Under a ``PencilSampling`` ``sampling`` every batch repeats instead
    ``shot_count``, the open Program parameter ``shots`` (at least the
    two-shot stage minimum), and the open parameter ``stage`` (0 pilot, 1
    main) marks the stage of a point, so ``Plan.resolve`` binds both for
    each measurement of each stage and the two stages of one setting are
    distinct points with the same batch, counts readout and repetitions
    expression. The last item returned holds these declarations as Program
    fields, and is empty for fixed ``shots``.
    """
    fields = {}
    if sampling is not None:
        shots = ExprRef(expression="shot_count")
        fields = dict(parameters=(Parameter(name="stage", domain="integer", lower=0, upper=1),
                                  Parameter(name="shots", domain="integer", lower=2, upper=sampling.total_shots)),
                      expressions=(Expression(id="shot_count", value=ParameterRef(parameter="shots")),))
    reads = [select_pauli_group_basis(f"read_{axis}", axis, basis=_basis(2)) for axis in ("X", "Y")]
    tails = [select_pauli_group_basis(f"system_read_{g}", group.basis, basis=_basis(1 << q))
             for g, group in enumerate(groups)]
    blocks, definitions, children = _joint_state_blocks(prepared, recipes, controlled)
    for block in (*reads, *tails):
        name = block.record.signature.name
        definitions.append(Definition(id=name, node=BlockCall(signature=name, ports=tuple(
            PortMap(port=p.name, wire="ancilla" if block in reads else "system")
            for p in block.record.signature.quantum))))
    blocks += [*reads, *tails]
    definitions += [
        Definition(id="measure_phase", node=Measure(wire="ancilla", result="phase")),
        Definition(id="measure_system", node=Measure(wire="system", result="system_bits")),
    ]
    experiments = []
    for name, i, j, quad, g in settings:
        sequence = ["allocate_ancilla", "allocate_system", *children[i, j]]
        if groups:
            sequence.append(f"system_read_{g}")
        if i != j:
            sequence += ["read_X" if quad == "real" else "read_Y", "measure_phase"]
        sequence += ["measure_system", "release_ancilla", "release_system"]
        body, batch = f"body_{name}", f"batch_{name}"
        definitions += [
            Definition(id=body, node=Sequence(children=tuple(sequence))),
            Definition(id=batch, node=MeasurementBatch(
                body=body, settings=(Setting(label=name, metadata=metadata),), repetitions=shots,
                observation_kind="counts")),
        ]
        experiments.append(Experiment(name=name, batch=batch, setting_index=0, readout=ReadoutDetails()))
    return blocks, definitions, experiments, fields


def group_requirements(c, terms, entries):
    """Return the logical ``(bytes, work)`` of reducing one count table of ``entries`` stored bins.

    With c shared classical bits, ``w = ceil(c/64)`` packed words, m stored
    entries (explicit zero-count bins included) and ``L_g`` group terms,

        B_g = 8(w + 15)m + 8L_g,
        W_g = m{c + 44 + (4w + 4)L_g} + L_g{(c - 1)w + 1}.

    The first ``8(w + 1)m`` bytes are the decoded arrays. An additional 80m
    covers floating weights, X, Y, parity conversions and moment products,
    which occur in successive phases, 32m the four centered vectors
    ``dY``, ``dX``, ``w dY`` and ``w dX`` of the variance evaluation
    (``reduce_group``), and 8L_g holds the label means. Work covers key
    decoding, shot-count checks, wordwise AND/popcount/parity passes, the
    coefficient accumulation, label dots and moment dots, and 16m of it
    bounds the 10m + 6 operations of the two residual subtractions, the two
    weight products and the three centered dots with their divisions. The
    last term is the mask construction scanning each label once per word.
    These are conservative counts of routine calls and array passes. Python
    integer, list and record headers, decoder object temporaries, opaque
    NumPy workspace and RSS are outside this logical model, and the bytes
    set aside for the saved CountBin JSON are counted by a separate model.
    """
    w = (c + 63) // 64
    return 8 * (w + 15) * entries + 8 * terms, entries * (c + 44 + (4 * w + 4) * terms) + terms * ((c - 1) * w + 1)


class _GroupedPass:
    """Logical bytes and work of one grouped analysis pass over count chunks.

    ``chunks`` lists ``(L_a, m_a)`` descriptors of the chunks of the pass:
    the term count of a chunk's group and its stored bins, explicit
    zero-count bins included. At planning each group occurs once per
    measured pair and quadrature, so ``copies`` multiplies the sums while
    all reductions reuse the largest workspace. ``oriented`` says whether the pass builds a
    second, oriented ``GroupMoment`` for every chunk. With c = n + 1,
    w = ceil(c/64), L nonidentity terms and T = sum_a L_a over the C chunks,

        B = sum_a 8(w + 1)m_a + max_a(112m_a + 8L_a) + 8T + (n + 16)L
            + 512b**2 + o 8T,
        W = sum_a W_a + L(n + 1) + 32b**2 + 16b**3 + oT,

    with o = 1 for an oriented view. The terms come from
    ``group_requirements``: decoded arrays summed over the chunks, the
    largest workspace of one reduction (zero without chunks), the label
    means of each canonical contribution, the once-decoded labels and
    coefficients, and the b-state projected solve. The oriented view holds
    each contribution's L_a label means again, and orienting an imaginary
    row negates at most L_a of them. The law counts these dominant arrays
    and operations. The small Python records that pooling and pair assembly
    keep for each chunk, setting and pair are not counted. They are small
    beside the count arrays, and they approach those arrays only when each
    setting has so few bins that the pass is small.
    """
    def __init__(self, num_qubits, chunks, terms, basis_size, *, oriented, copies=1):
        self.c = num_qubits + 1
        self.decoded = 8 * ((self.c + 63) // 64 + 1)
        self.size = (num_qubits + 16) * terms + _projected_solve_bytes(basis_size)
        self.work = terms * self.c + _projected_solve_work(basis_size)
        self.workspace = 0
        self.oriented = oriented
        for labels, bins in chunks:
            size, cost = group_requirements(self.c, labels, bins)
            self.workspace = max(self.workspace, size - self.decoded * bins)
            self.size += copies * (self.decoded * bins + 8 * labels * (1 + oriented))
            self.work += copies * (cost + oriented * labels)

    def observe(self, labels, bins, copies=1):
        """Replace a missing setting's one bin with its actual bins, once per occurrence.

        Each additional bin adds decoded storage and the difference of the
        two group costs. Only the largest reduction workspace is live.
        """
        if bins <= 1:
            return
        size, cost = group_requirements(self.c, labels, bins)
        self.workspace = max(self.workspace, size - self.decoded * bins)
        self.size += copies * self.decoded * (bins - 1)
        self.work += copies * (cost - group_requirements(self.c, labels, 1)[1])

    def check(self, method, label, *, minimum=False):
        _check_bytes(self.size + self.workspace, method.max_bytes, f"{label} grouped count arrays and scalar payload")
        name, unit = ("max_products", "scalar products") if self.oriented else ("max_analysis_work", "work units")
        limit = getattr(method, name)
        if exceeds(self.work, limit):
            prefix = "at least " if minimum else ""
            raise ResourceLimitError(f"{label} grouped analysis needs {prefix}{self.work} {unit}, exceeding "
                                     f"{name}={limit}. Raising this Method limit requires a new Plan and new "
                                     "measurements. You can still read any counts already collected in the Run.")


def admit_grouped_work(run, rec, *, stage=None, basis_size=None, minimum=True):
    """Update one pencil from newly completed, assigned measurements before starting more work.

    An attempt enters the analysis when both its result and its assignment
    to a workflow row exist. A manual measurement may acquire that assignment
    later. Both indexes grow in insertion order. Reading the union of their
    new keys counts either ordering once, including after a fresh load.
    Pilot and main each start with one bin per setting and use only their
    own rows. ADAPT growth uses its current chains separately.
    """
    from nwqlib._prepared_execution import _tail

    state = run._state
    assigned, completed = state["row_attempts"], state["by_attempt"]
    saved = state.get("grouped_pass")
    if saved is None or saved[0] != stage:
        adapt = basis_size is not None
        groups = rec.energy_groups if adapt else tuple(g.indices for g in rec.groups)
        b = basis_size if adapt else rec.basis_size
        sizes = tuple(map(len, groups)) or (0,)
        count = sampled_setting_count(b, len(groups), rec.acquisition.quadratures)
        budget = _GroupedPass(rec.num_qubits, ((n, 1) for n in sizes), sum(sizes), b,
                              oriented=adapt, copies=count // len(sizes))
        # Static rows use the experiment name. Stage rows have the index
        # of sampled_settings, in which the group varies fastest.
        names = {} if stage else {s[0]: s[-1] for s in rec.settings()}
        a = c = 0
    else:
        _, budget, sizes, names, a, c = saved
    attempts = {key for key, _ in _tail(assigned, a)}
    attempts.update(key for key, _ in _tail(completed, c))
    for attempt in attempts:
        row = assigned.get(attempt)
        chunk = completed.get(attempt)
        if row is None or chunk is None:
            continue
        if stage is None:
            group = names[chunk.experiment]
        else:
            owner, _, index = row.rpartition(":")
            if owner != stage:
                continue
            group = int(index) % len(sizes)
        budget.observe(sizes[group], len(chunk.values))
    state["grouped_pass"] = stage, budget, sizes, names, len(assigned), len(completed)
    budget.check(run.plan.method, type(run.plan.method).__name__, minimum=minimum)


def reduce_group(chunk, setting, *, rows, members, num_qubits):
    """Return the ``GroupMoment`` of one count chunk, or None when it holds no shots.

    ``setting`` is ``(experiment, i, j, quadrature, group)``, ``rows`` the
    nonidentity ``(label, coefficient)`` Pauli rows and ``members`` the row
    indices of the setting's group, empty for the overlap-only setting of
    an operator without nonidentity terms. With ``a = (-1)**phase`` and
    ``p_k`` the system parity of the non-I positions of label k after the
    group's basis rotation, one shot contributes ``Z_k = a p_k`` off
    diagonal and ``Z_k = p_k`` on the diagonal, and
    ``Y_g = sum_(k in g) c_k Z_k``. All counts are
    unconditional, without postselection, so the kept shots equal the
    returned shots. The common width ``num_qubits + 1``, the diagonal's
    unused phase bit and the exact count total against ``returned_shots``
    are checked, and packed masks cover every word of the key. The label
    means satisfy ``mean(Y_g) = sum_(k in g) c_k mean(Z_k)`` mathematically,
    with ordinary reduction rounding in its evaluation. Each H0 quadrature
    is formed by summing the pooled weighted group means ``mean(Y_g)``.
    FixedGCIM, QFD and ADAPT share this reduction and its layout: ancilla
    at classical bit 0, system qubit k at bit k + 1.
    """
    name, i, j, quad, g = setting
    histogram = chunk.histogram()
    if histogram.width != num_qubits + 1:
        raise ValueError("GCIM counts must match the shared phase/system classical layout")
    words = histogram.packed_indices()
    counts = histogram.weights
    total = sum(map(int, counts))
    if total != chunk.returned_shots:
        raise ValueError("GCIM count population differs from returned_shots")
    if total == 0:
        return None
    if i == j and np.any(words[:, 0] & np.uint64(1)):
        raise ValueError("GCIM diagonal setting has a nonzero unused phase bit")
    weights = counts.astype(float) / total
    x = 1.0 - 2.0 * (words[:, 0] & np.uint64(1)).astype(float)
    y = np.zeros(len(counts), float)
    means = []
    for index in members:
        label, coefficient = rows[index]
        parity = np.zeros(len(counts), np.uint8)
        # System qubit k is classical bit k + 1. The ancilla sign follows.
        for word in range(words.shape[1]):
            mask = 0
            for bit, letter in enumerate(reversed(label)):
                physical = bit + 1
                if letter != "I" and physical // 64 == word:
                    mask |= 1 << (physical % 64)
            parity ^= (np.bitwise_count(words[:, word] & np.uint64(mask)) & 1).astype(np.uint8)
        z = 1.0 - 2.0 * parity.astype(float)
        if i != j:
            z *= x
        means.append(float(np.dot(weights, z)))
        y += coefficient * z
    mean = float(np.dot(weights, y))
    second = float(np.dot(weights, y * y))
    supplies = i != j and g == 0
    xm = float(np.dot(weights, x)) if supplies else None
    xy = float(np.dot(weights, x * y)) if supplies else None
    variance = vx = cov = None
    if total > 1:
        # Weighting each residual before the dot keeps every variance term
        # nonnegative and avoids squaring a large residual first.
        dy = y - mean
        wy = weights * dy
        variance = float(np.dot(wy, dy)) / (total - 1)
        if supplies:
            dx = x - xm
            wx = weights * dx
            vx = float(np.dot(wx, dx)) / (total - 1)
            cov = float(np.dot(wy, dx)) / (total - 1)
    return GroupMoment(
        experiment=name, contribution_id=chunk.content_id, pair=(i, j), quadrature=quad, group=g,
        shots=total, label_means=tuple(means), mean=mean, second=second, mean_variance=variance,
        overlap_mean=xm, overlap_cross=xy, overlap_variance=vx, mean_covariance=cov,
    )


def pooled_statistics(settings, moments, identity_shift, *, pools=None):
    """Pool the group moments per setting and reconstruct the pair entries and their variances.

    ``settings`` are the planned ``(name, i, j, quadrature, group)`` of the
    pairs to reconstruct (``sampled_settings``), and each moment joins the
    setting with its ``(pair, quadrature, group)``. Repeated measurements a
    of one setting are pooled with ``w_a = N_a/sum_b N_b``: the mean is
    ``sum_a w_a mean_a``, the variance ``sum_a w_a**2 V_a`` and the
    covariance ``sum_a w_a**2 C_a``, because overlap and H0 use the same
    weights here. The quadratures are
    ``H0_ij,q = sum_g mean(Y_ij,q,g)`` and ``S_ij,q = mean(X_ij,q,0)``, with
    ``S_ii = 1``. A quadrature without settings, the imaginary part of a
    diagonal pair or of an off-diagonal pair measured real-only, is an exact
    zero with zero variance. The variances follow ``SampledPairVariance``
    with identity coefficient ``identity_shift``. Pooling uncertainty is
    conditional on an independent-measurement model. Shared deterministic
    simulator seeds do not prove independence. Returns
    ``(estimates, missing, pairs, variances)`` in setting and pair order,
    with empty pairs and variances when a setting is missing.

    A dict ``pools`` receives, for each setting with data, its key
    ``(i, j, quadrature, group)`` and the pooled ``(N, V_Y, V_X, C_XY)``:
    the total shots N and the pooled variances and covariance above, V_X
    and C_XY None outside the overlap role. The pilot shot allocation reads
    them (``pencil_sampling.influence_variances``) instead of pooling the
    moments again.
    """
    names = {(i, j, quad, g): name for name, i, j, quad, g in settings}
    by_key = {key: [] for key in names}
    for row in moments:
        by_key[(*row.pair, row.quadrature, row.group)].append(row)
    estimates, pooled = [], {}
    for key, rows in by_key.items():
        if not rows:
            continue
        n = sum(r.shots for r in rows)
        weights = tuple(r.shots / n for r in rows)

        def average(field, squared=False, rows=rows, weights=weights):
            values = [getattr(r, field) for r in rows]
            if any(v is None for v in values):
                return None
            return fsum((w * w if squared else w) * v for w, v in zip(weights, values, strict=True))

        pooled[key] = tuple(average(field, squared=k >= 2) for k, field in enumerate(
            ("mean", "overlap_mean", "mean_variance", "overlap_variance", "mean_covariance")))
        if pools is not None:
            pools[key] = (n, *pooled[key][2:])
        estimates.append(ScalarEstimate(
            experiment=names[key], value=pooled[key][0], contribution_ids=tuple(r.contribution_id for r in rows),
            weights=weights, chunk_mean_variances=tuple(r.mean_variance for r in rows), sampled_shots=n))
    missing = tuple(name for key, name in names.items() if key not in pooled)
    if missing:
        return tuple(estimates), missing, {}, ()
    measured = {}
    for i, j, quad, g in names:
        measured.setdefault((i, j), {}).setdefault(quad, []).append(g)
    pairs, variances, c = {}, [], identity_shift

    def vsum(values):
        return None if any(v is None for v in values) else fsum(values)

    for (i, j), parts in measured.items():
        h, s, vh, vs, cov, physical = [], [], [], [], [], []
        for quad in ("real", "imag"):
            if quad not in parts:
                for column in (h, s, vh, vs, cov, physical):
                    column.append(0.0)
                continue
            values = [pooled[i, j, quad, g] for g in parts[quad]]
            h.append(fsum(v[0] for v in values))
            s.append(1.0 if i == j else values[0][1])
            vh.append(vsum([v[2] for v in values]))
            vs.append(0.0 if i == j else values[0][3])
            cov.append(0.0 if i == j else values[0][4])
            # A zero V_S or C term adds exactly 0 for every c_I, so it is
            # skipped before c_I * c_I, which can overflow, multiplies it.
            physical.append(None if vh[-1] is None or (c != 0 and (vs[-1] is None or cov[-1] is None))
                            else vh[-1] + ((c * c * vs[-1] if vs[-1] else 0.0) + (2 * c * cov[-1] if cov[-1] else 0.0)
                                           if c else 0.0))
        pairs[i, j] = (complex(*h), complex(*s))
        variances.append(SampledPairVariance(
            pair=(i, j), h0=tuple(vh), overlap=tuple(vs), covariance=tuple(cov), physical_h=tuple(physical),
            variance_negative=any(v is not None and v < 0 for v in (*vh, *vs, *physical))))
    return tuple(estimates), missing, pairs, tuple(variances)


def overlap_noise_estimate(moments, variances, *, basis_size, population, quadratures, missing=0):
    """Return the ``OverlapNoiseEstimate`` of a sampled pencil from its saved moments and pooled variances.

    The measured quadratures are the off-diagonal group-zero settings present
    in ``moments``, which ``reduce_group`` gives the overlap role.
    ``quadratures`` is the Plan's resolved choice. Under ``"real"`` the Plan has
    no imaginary row, so each measured pair counts one structural zero. Under
    ``"complex"`` an imaginary setting absent from ``moments`` is pending, so
    absence alone never makes a structural zero. Each ``V_a`` is nonnegative and
    each ``w_a`` positive, so a setting's pooled variance ``sum_a w_a**2 V_a`` is
    0 exactly when every ``V_a`` is 0. The observed zeros therefore come from
    ``moments`` and need no pooled record, which a partly collected pencil
    lacks. The pooled variance is
    ``SampledPairVariance.overlap``, the same weights as the S estimate
    (``pooled_statistics``), and its sum over those quadratures enters
    ``sqrt(2 sum)``. Pooling assumes independent chunks, so a contribution listed
    twice for one setting leaves the value unavailable, and a one-shot chunk
    leaves its variance None. ``missing`` counts the planned settings with no
    data. This is O(pairs) arithmetic on saved records.
    """
    if basis_size == 1:
        return OverlapNoiseEstimate(status="algebraic", frobenius_rms=0.0, population=population)
    settings = {}
    for row in moments:
        if row.pair[0] != row.pair[1] and row.group == 0:
            settings.setdefault((row.pair, row.quadrature), []).append(row)
    shots = [sum(row.shots for row in rows) for rows in settings.values()]
    pairs = {pair for pair, _ in settings}
    counts = dict(
        population=population,
        measured_quadratures=len(settings),
        structural_zero_quadratures=len(pairs) if quadratures == "real" else 0,
        observed_zero_quadratures=sum(all(row.overlap_variance == 0 for row in rows) for rows in settings.values()),
        minimum_shots=min(shots, default=None),
        maximum_shots=max(shots, default=None),
    )
    overlap = {row.pair: row.overlap for row in variances}
    values = [overlap[pair][("real", "imag").index(quadrature)] if pair in overlap else None
              for pair, quadrature in settings]

    def unavailable(reason):
        return OverlapNoiseEstimate(status="unavailable", reason=reason, **counts)

    if missing:
        return unavailable(f"{missing} planned settings have no data")
    if len(pairs) != basis_size * (basis_size - 1) // 2:
        return unavailable("the group moments do not cover every off-diagonal overlap entry")
    if any(len({row.contribution_id for row in rows}) != len(rows) for rows in settings.values()):
        return unavailable("one observation is listed twice for a setting, so it is not an independent repeat")
    if None in values:
        return unavailable(f"{values.count(None)} of {len(values)} measured overlap quadratures have no variance "
                           "estimate, which needs more than one shot in each measurement")
    return OverlapNoiseEstimate(status="available", frobenius_rms=sqrt(2 * fsum(values)), **counts)


def fixed_pencil_noise(result, reconstruction):
    """Return the ``OverlapNoiseEstimate`` of a FixedGCIM or QFD Result, whose basis no measurement selects."""
    plan = result.plan
    if not sampled_counts(plan):
        return OverlapNoiseEstimate(status="not_applicable", reason="exact readout or classical execution samples "
                                                                    "no overlap")
    if not reconstruction._nonidentity_count():
        return OverlapNoiseEstimate(status="not_applicable", reason="a multiple of the identity has no overlap to "
                                                                    "measure")
    return overlap_noise_estimate(
        result.group_moments, result.sampled_pair_variances, basis_size=reconstruction.basis_size,
        population="fixed_design" if plan.method.sampling is None else "main_after_pilot",
        quadratures=reconstruction.acquisition.quadratures or "complex", missing=len(result.missing))


def read_groups(chunks, settings, *, members, rows, num_qubits, basis_size, method,
                label="GCIM"):
    """Check one complete grouped analysis pass against the limits, then reduce every count chunk.

    ``chunks`` are the count chunks of the pass, each already checked
    against its Plan (``matched_chunks``) and named by the experiment of
    one of ``settings``, the planned ``(name, i, j, quadrature, group)``
    settings of the pencil (``sampled_settings``). ``members[g]`` lists the
    indices into ``rows``, the nonidentity ``(label, coefficient)`` rows,
    of group g's terms, and ``num_qubits`` is the system width n. The pass
    is checked before the first histogram decode, from the stored bin
    count ``len(chunk.values)`` of each chunk (explicit zero-count bins
    included), by the per-chunk law of ``_GroupedPass`` for
    L = ``len(rows)`` terms and the
    ``basis_size`` solve: bytes against ``max_bytes`` and work against
    ``max_analysis_work``. Repeated measurements enter its sums separately.
    The moments are returned in chunk order as reduced, without a second
    oriented view, for ``pooled_statistics``. ``label`` starts the messages
    of the two checks.
    """
    expected = {s[0]: s for s in settings}
    budget = _GroupedPass(
        num_qubits, ((len(members[expected[chunk.experiment][-1]]), len(chunk.values)) for chunk in chunks),
        len(rows), basis_size, oriented=False)
    budget.check(method, label)
    moments = []
    for chunk in chunks:
        setting = expected[chunk.experiment]
        row = reduce_group(chunk, setting, rows=rows, members=members[setting[-1]], num_qubits=num_qubits)
        if row is not None:
            moments.append(row)
    return tuple(moments)


def analysis_cutoff(method, settings, label):
    """Return the overlap cutoff of a FixedGCIM or QFD analysis, after rejecting any other setting."""
    from nwqlib._validation import overlap_cutoff

    reanalysis_settings(settings, ("overlap_cutoff",), label)
    return overlap_cutoff(settings.get("overlap_cutoff", method.overlap_cutoff))


def _grouped(plan, rec):
    """Return whether ``plan`` measures the groups of ``rec`` with shots, so its Result holds group moments."""
    return sampled_counts(plan) and rec._nonidentity_count() > 0


def _pass_chunks(plan, data):
    """Return the checked count chunks of a grouped pass, the main stage only under PencilSampling."""
    chunks = tuple(chunk for chunk, _ in matched_chunks(plan, data))
    if plan.method.sampling is None:
        return chunks
    from .pencil_workflow import stage_chunks

    return stage_chunks(chunks, 1)


def _reduce_pass(plan, rec, chunks, label):
    """Return the moments of ``chunks`` by ``read_groups`` with the Method's limits."""
    return read_groups(
        chunks, rec.settings(), members=[group.indices for group in rec.groups], rows=rec.nonidentity_terms,
        num_qubits=rec.num_qubits, basis_size=rec.basis_size, method=plan.method, label=label)


def _same_headers(moments, chunks, rec):
    """Return whether ``moments`` name the chunks with returned shots, one each, in order.

    For each such chunk the moment must give its content hash, its
    experiment and that experiment's pair, quadrature and group, its
    returned shots and one label mean per term of the group. Only chunk
    headers are read, so this shows that ``moments`` cover the same counts
    as a new reduction, not that their values are that reduction.
    """
    expected = {setting[0]: setting for setting in rec.settings()}
    returned = [chunk for chunk in chunks if chunk.returned_shots != 0]
    if len(returned) != len(moments):
        return False
    for chunk, row in zip(returned, moments):
        name, i, j, quad, g = expected[chunk.experiment]
        if (row.experiment, row.contribution_id, row.pair, row.quadrature, row.group, row.shots,
                len(row.label_means)) != (name, chunk.content_id, (i, j), quad, g, chunk.returned_shots,
                                          len(rec.groups[g].indices)):
            return False
    return True


def grouped_pencil(plan, data, rec, cutoff, *, label, moments=None):
    """Return ``(moments, estimates, missing, variances, pencil)`` of a sampled grouped analysis.

    The analysis reduces each count chunk to a ``GroupMoment``
    (``read_groups``), pools the moments per setting
    (``pooled_statistics``), assembles the offset-free ``H0`` and ``S``
    and solves them at ``cutoff`` with the identity shift ``c_I`` of
    ``rec`` added once (``solve_pencil``). Only the solve reads the cutoff.
    ``moments`` that an earlier analysis of this Plan and data reduced, and
    whose headers still match the chunks (``_same_headers``), replace the
    reduction, so no histogram is decoded. The projected solve is then
    checked against ``max_bytes`` and ``max_analysis_work`` on its own.
    Under PencilSampling only the main-stage chunks enter.
    """
    chunks = _pass_chunks(plan, data)
    reused = moments is not None and _same_headers(moments, chunks, rec)
    if not reused:
        moments = _reduce_pass(plan, rec, chunks, label)
    estimates, missing, pairs, variances = pooled_statistics(rec.settings(), moments, rec.identity_shift)
    pencil = None
    if not missing:
        b = rec.basis_size
        if reused:
            _check_bytes(_projected_solve_bytes(b), plan.method.max_bytes, f"{label} projected analysis")
            _check_projected_solve_work(b, plan.method.max_analysis_work, f"{label} projected analysis",
                                        type(plan.method).__name__)
        h, s = assemble_pair_pencil(b, pairs)
        pencil = solve_pencil(h, s, cutoff=cutoff, sampled=True, enclosure=processed_pauli_enclosure(rec),
                              identity_shift=rec.identity_shift)
    return moments, estimates, missing, variances, pencil


def reused_moments(result):
    """Return the group moments of ``result`` when they are confirmed as the reduction of its data, else None.

    Its own analysis, a load of its saved archive (``_restored``) or a save
    that reduced the data again (``confirm_moments``) confirms the tuple it
    holds. A copy that ``revise``, ``model_copy`` or ``model_validate`` built has no
    confirmation, and changed moments are a different tuple. A Result class
    of a Method author's own that does not derive from ``FixedGCIMResult``
    or ``QFDResult`` holds no confirmation.
    """
    held = getattr(result, "_reduction", None)
    return held if held is not None and held is result.group_moments else None


def reanalysis_moments(result, method_type):
    """Return the moments that a reanalysis of ``result`` solves again without reading the counts, else None.

    The moments must be confirmed (``reused_moments``), and the Plan's
    Method must analyze as ``method_type`` does, the FixedGCIM or QFD class
    whose analysis the shortcut runs. A subclass that overrides ``analyze``
    would otherwise be skipped, for example one that sets another default
    cutoff, so its reanalysis calls that ``analyze``, which reduces the
    counts. Saving reads the confirmation alone (``confirm_moments``),
    because it chooses no analysis.
    """
    moments = reused_moments(result)
    if moments is None or type(result.plan.method).analyze is not method_type.analyze:
        return None
    return moments


def confirm_moments(result, data, rec, label):
    """Confirm the group moments of an attached grouped Result before it is saved.

    Unconfirmed moments are reduced again from ``data`` and must equal the
    saved ones, so a loaded archive never holds moments that differ from
    the reduction of its own counts.

    Raises:
        ValueError: If the moments differ from that reduction.
    """
    if not _grouped(result.plan, rec) or reused_moments(result) is not None:
        return
    if _reduce_pass(result.plan, rec, _pass_chunks(result.plan, data), label) != result.group_moments:
        raise ValueError(f"{label} group moments differ from the reduction of the Result's count data; "
                         "analyze the Result again to recompute them")
    result._reduction = result.group_moments


class FixedGCIMResult(Result):
    """Smallest projected eigenvalue from a `FixedGCIM` run, with its projected matrices.

    [`solve`][nwqlib.scientist.solve] returns it for a `FixedGCIM` method,
    and `load_result` reopens a saved one. The fields of
    [`Result`][nwqlib.core.analysis.Result] are present too. The fields
    below are read-only.

    The answer is `eigenvalue`, the lowest kept Ritz value of the projected
    pencil, in the unit of the `Eigenproblem`. It is None when data are
    missing or the solver rejected the pencil. It is a projected estimate,
    not a certified full-space ground energy.

    `pencil` holds the projected matrices H and S and the solve
    diagnostics. `print(result)` shows the value and its scope, and
    `result.analyze(overlap_cutoff=...)` solves the same matrix elements at
    another cutoff without new measurement.

    Whenever a Result is attached to its [Plan](../../glossary.md#plan) and
    data, as after loading or reanalysis, NWQLib rejects a value that
    differs from its own pencil, a pencil built under another measurement
    policy, and any estimate formed from incomplete data.

    Attributes:
        eigenvalue: Lowest kept Ritz value in the problem's energy unit, or
            None when data are missing or the solver rejected the pencil. It is not a
            certified full-space ground energy.
        missing: Names of planned measurements with no returned data. A
            nonempty tuple means no pencil was solved.
        pairs: Pair entries from exact readout, the pooled `H0_ij` and
            `S_ij` with their reductions and entry error bounds. Empty for
            sampled and classical Plans.
        estimates: For a sampled Plan, the pooled weighted group means
            ([`ScalarEstimate`][nwqlib.algorithms.gcim.fixed_basis.ScalarEstimate])
            with their contributing count data, weights and the estimated
            variance of each contribution's mean.
        group_moments: For a sampled Plan, the moments of every count
            measurement, in measurement order.
        sampled_pair_variances: For a complete sampled pencil, the pooled
            sample-mean variances and overlap–H0 covariance of each pair.
            The `overlap_noise` property summarizes the overlap part as an
            [`OverlapNoiseEstimate`][nwqlib.algorithms.gcim.fixed_basis.OverlapNoiseEstimate].
        pencil: The [`ProjectedPencil`][nwqlib.algorithms.gcim.fixed_basis.ProjectedPencil]
            with the projected matrices and solve diagnostics, or None for
            partial data or for a target operator that is a multiple of the
            identity. Under `PencilSampling` it is formed from the main-stage
            measurements only.
        analysis_cutoff: Overlap-eigenvalue cutoff used by this analysis.
        target_identification: Fixed statement of what the value does not establish.
        shot_allocation: Under `PencilSampling`, the pilot decision
            ([`ShotAllocation`][nwqlib.algorithms.gcim.fixed_basis.ShotAllocation])
            as it was decided, or None before it. None without
            `PencilSampling`. Under `PencilSampling`, `estimates`,
            `group_moments`, `sampled_pair_variances`, `pencil`, `missing` and
            `contribution_ids` concern the main stage only, and a Result from
            before the decision lists every setting in `missing`. The pilot
            measurements stay in the observations of the
            [Run](../../glossary.md#run).
    """

    eigenvalue: Real | None
    missing: tuple[Text, ...]
    schema_version: Literal[4] = 4
    estimates: tuple[ScalarEstimate, ...]
    pairs: tuple[PairEstimate, ...] = ()
    group_moments: tuple[GroupMoment, ...] = ()
    sampled_pair_variances: tuple[SampledPairVariance, ...] = ()
    pencil: ProjectedPencil | None
    analysis_cutoff: Annotated[Real, Field(gt=0)]
    target_identification: Text = (
        "projected estimate; smallest full-space eigenvalue not established"
    )
    shot_allocation: ShotAllocation | None = None
    _reduction: object = PrivateAttr(default=None)

    def analyze(self, **settings):
        """Solve the same run data again at another overlap cutoff.

        The new Result keeps the Plan, the data and, under `PencilSampling`,
        the shot allocation. For a Plan with shots, the cutoff enters only
        the final solve, so `group_moments` are pooled and solved again
        without reading any count histogram when this Result's own
        analysis, `run.wait()`, `load_result` or `load_run` produced them.
        For a Method that subclasses `FixedGCIM`, which can return moments
        of its own, the moments of a loaded Result, of a reopened Run's
        Result and of a Result whose moments the subclass changed are
        computed again from the counts on its first reanalysis. When a
        subclass overrides `analyze`, every reanalysis calls it and computes
        the moments again from the counts, so its own settings, such as
        another default cutoff, always apply. A copy made with `revise` carries no Plan or data, so
        call this method on the Result that `solve`, `run.wait()` or
        `load_result` returned, or on `run.result` of a reopened Run.
        Nothing is measured, and this Result is unchanged.

        Args:
            **settings (object): `overlap_cutoff`, a finite positive cutoff
                on the overlap eigenvalues, a Python or NumPy real number.
                A boolean is refused. When it is omitted, the Method's
                `overlap_cutoff` applies.

        Returns:
            result (FixedGCIMResult): The new Result, attached to the same
                Plan and data.

        Raises:
            ValueError: If no Plan or run data is attached, a setting other
                than `overlap_cutoff` is given, the cutoff is not finite and
                positive, or the analysis needs more than the Method's
                `max_bytes` or `max_analysis_work`.
        """
        moments = reanalysis_moments(self, FixedGCIM)
        if moments is None:
            return super().analyze(**settings)
        method = self.plan.method
        return method._analyze_groups(self.plan, self.data, analysis_cutoff(method, settings, "FixedGCIM"),
                                      moments=moments)

    def validate_data(self, data):
        """Check, before the Result is saved, that `group_moments` are the reduction of the count data.

        Moments produced by this Result's own analysis or by a load pass
        without reading the counts. Other moments are computed again from
        `data` and must be equal.

        Args:
            data (RunData): The attached run data.

        Raises:
            ValueError: If the moments differ from those of the counts.
        """
        confirm_moments(self, data, self.plan.reconstruction, "GCIM")

    def _restored(self):
        # A saved Result had its moments confirmed when it was saved
        # (validate_data), and the Run of a FixedGCIM Plan saves the Result
        # of FixedGCIM's own analysis. A subclass can return other moments
        # from execute, so its Results reduce the counts again when they are
        # first reanalyzed.
        if (type(self.plan.method) is FixedGCIM and self.origin is not None and self.origin.analyzer == METHOD
                and _grouped(self.plan, self.plan.reconstruction)):
            self._reduction = self.group_moments
        return self

    def _has_estimate(self):
        return self.eigenvalue is not None

    def _summary_lines(self):
        lines = [
            f"Ritz eigenvalue: {self._scalar_text(self.eigenvalue)}{self._unit_text()}",
            self.target_identification,
        ]
        if self.missing:
            lines.append(f"Partial data: {len(self.missing)} missing transition measurements")
        elif self.pencil is not None and self.pencil.failure_reason:
            lines.append("Analysis unavailable: " + self.pencil.failure_reason)
            if (self.pencil.failure_reason == "negative_deterministic_overlap_eigenvalue"
                    and any(p.overlap_bound is None for p in self.pairs if p.pair[0] != p.pair[1])):
                lines.append(UNQUALIFIED_GRAM_REFUSAL)
        if self.pencil is not None:
            lines.extend(self.pencil._cutoff_summary() + self.pencil._sampled_summary())
        if self.shot_allocation is not None:
            lines.append(self.shot_allocation._summary(self.pencil, self.group_moments))
        if self._plan is not None:
            lines.extend(self.overlap_noise._summary())
        return lines

    @property
    def overlap_noise(self):
        """The empirical overlap noise of this Result, an [`OverlapNoiseEstimate`][nwqlib.algorithms.gcim.fixed_basis.OverlapNoiseEstimate].

        It reads the saved moments and variances, so it measures nothing and does
        not change with `analyze(overlap_cutoff=...)`.
        """
        return fixed_pencil_noise(self, self.plan.reconstruction)

    def validate_plan(self, plan: Plan) -> None:
        """Reject this Result unless its value and pencil follow from ``plan``.

        The checks, in order: the same Plan and construction, no value from
        partial observations, the settings of a sampled Plan with nonidentity
        terms equal to those of its recorded group partition and resolved
        quadratures, group statistics only on such a Plan, no exact pair
        reductions on such a Plan, the identity coefficient as the value of a
        quantum Plan whose operator is a multiple of the identity, a pencil of
        the Plan's basis size and analysis cutoff, a value equal to the
        pencil's lowest Ritz value, the overlap filter of the Plan's
        measurements (``sampled_positive_subspace`` exactly when shots were
        taken), sampled enclosure fields recomputed from the pencil, and a
        `shot_allocation` exactly on a `PencilSampling` Plan, naming its
        sampling and one main count per experiment, required once any
        setting has main-stage data. No measurement or eigensolve is
        repeated.

        Args:
            plan: The Plan this Result claims to analyze.

        Raises:
            ValueError: If any check fails.
        """
        self._validate_common_plan(plan, Plan)
        if self.construction_id != plan.construction.content_id:
            raise ValueError("GCIM result differs from its actual selected construction")
        if self.missing and (self.eigenvalue is not None or self.pencil is not None):
            raise ValueError("partial observations cannot produce a projected estimate")
        rec = plan.reconstruction
        sampled = sampled_counts(plan)
        # A sampled Plan with nonidentity terms acquires exactly the settings
        # of its recorded group partition and resolved quadratures.
        if sampled and rec._nonidentity_count() and (
            not rec.groups
            or tuple(e.name for e in plan.experiments) != tuple(s[0] for s in rec.settings())
        ):
            raise ValueError("GCIM sampled Plan differs from its declared group settings")
        grouped = sampled and rec._nonidentity_count() > 0
        if not grouped and (rec.groups or self.group_moments or self.sampled_pair_variances):
            raise ValueError("GCIM group statistics belong only to a sampled Plan with nonidentity terms")
        if grouped and self.pairs:
            raise ValueError("a sampled GCIM Result holds no exact pair reductions")
        # Empty quantum Pauli remainder is the selected algebraic cI branch.
        # Classical reconstruction has no Pauli table, so emptiness there is
        # not evidence of a scalar operator.
        if (
            plan.execution == "quantum"
            and not plan.reconstruction._nonidentity_count()
            and self.eigenvalue != plan.reconstruction.identity_shift
        ):
            raise ValueError("GCIM identity eigenvalue differs from its exact constant")
        if self.pencil is not None:
            p = self.pencil
            m = plan.reconstruction.basis_size
            if (
                len(p.hamiltonian) != m
                or len(p.overlap) != m
                or p.overlap_cutoff != self.analysis_cutoff
            ):
                raise ValueError("GCIM pencil differs from its basis or analysis settings")
            if self.eigenvalue != (p.eigenvalues[0] if p.eigenvalues else None):
                raise ValueError("GCIM eigenvalue differs from its projected spectrum")
            p._validate_sampled_enclosure(plan.reconstruction, sampled=sampled)
        _check_shot_allocation(self.shot_allocation, self.missing, plan, "GCIM")

    def energy_endpoint(self):
        """Return this Result's ``EnergyEndpoint`` for energy-shift verification.

        The endpoint carries the projected value, the data of the original
        operator (Pauli terms, or matrix entries in its own dimension, also
        when quantum execution measured a padded Pauli form of a matrix) and
        the content hashes of the normalized basis preparations. The
        ``H -> H + cI`` check of ``nwqlib.evidence.energy_shift`` compares two
        such endpoints without new measurements.
        """
        from nwqlib.evidence.energy_shift import EnergyEndpoint, _operator_table

        plan = self.plan
        operator = plan.problem.A
        return EnergyEndpoint(
            plan_id=self.plan_id,
            result_id=self.content_id,
            construction_id=self.construction_id,
            operator_id=plan.problem.A.reference.identity,
            basis=plan.problem.basis,
            unit=plan.output.frame(plan.problem).unit,
            preparations=tuple(state.preparation.content_id for state in plan.method.basis),
            subspace_rule="fixed_preparations",
            order=plan.reconstruction.basis_size,
            sector=plan.problem.sector,
            frame=plan.output.frame(plan.problem),
            **_operator_table(operator, max_bytes=plan.method.max_bytes),
            value=self.eigenvalue,
            analyzer=None if self.origin is None else self.origin.analyzer,
        )

    def projected_diagnostics(self):
        """Return the stored Gram matrix and solve diagnostics for projected checks.

        It reads the stored `pencil` and runs no new solve.
        `result.verify(checks=ProjectedVerificationOptions(...))` uses it.

        Returns:
            diagnostics (ProjectedDiagnostics): Its `overlap` is the pencil's
                `overlap`, its `spectrum` the pencil's `overlap_eigenvalues`,
                its `normalization` the pencil's `overlap_normalization_error`
                and its `backward_error` the pencil's
                `projected_backward_error`, the last on the physical pencil
                (H, S). All four are None when there is no pencil.
        """
        from nwqlib.evidence.verification import ProjectedDiagnostics

        p = self.pencil
        return (
            ProjectedDiagnostics(None, None, None, None)
            if p is None
            else ProjectedDiagnostics(
                p.overlap,
                p.overlap_eigenvalues,
                p.overlap_normalization_error,
                p.projected_backward_error,
            )
        )


def solve_pencil(hamiltonian, overlap, *, cutoff, sampled, enclosure=None, identity_shift=0.0,
                 overlap_input_tolerance=0.0, symmetrize_matrices=False):
    """Solve one obtained GCiM pencil and return it as a ``ProjectedPencil``.

    ``hamiltonian`` is ``H0``, the obtained projection without the identity
    term ``identity_shift*I``. The solve uses ``(H0, S)`` and adds the shift
    to the Ritz values afterwards (``_solve_projected_pencil``), and the
    record stores ``H = H0 + identity_shift*S`` in the problem's energy
    unit, with the lowest one or two Ritz values from before the shift in
    ``offset_free_eigenvalues``. The overlap is the Gram matrix of
    normalized columns and is used as obtained. Lanczos instead solves its
    moment pencil in the normalized frame
    ``K = (H - center I)/alpha`` and restores the Ritz values afterwards. The
    stored matrices are always the obtained ones. ``symmetrize_matrices``
    asks the solver to solve the Hermitian parts after its Hermitian check,
    the choice that a Method option such as ADAPT's ``symmetrize_matrices``
    makes. FixedGCIM keeps the default False, because its pencil arrives
    Hermitian by conjugate completion.
    ``sampled`` selects the indefinite-overlap policy of
    ``_solve_projected_pencil``, and ``overlap_input_tolerance`` is the
    derived error of a deterministic Gram matrix that its negative-mode test
    allows. ``enclosure``, the ``processed_pauli_enclosure`` of the measured
    operator, enables the sampled plausibility diagnostic, whose comparison
    the ``sampled_*`` fields record. ``overlap_condition_number`` is the
    ratio of the largest to the smallest kept overlap eigenvalue, or None
    when no direction is kept or the ratio is not finite.
    """
    result, spectrum, failure, _ = _solve_projected_pencil(
        hamiltonian,
        overlap,
        overlap_eigenvalue_cutoff=cutoff,
        symmetrize_matrices=symmetrize_matrices,
        overlap_input_tolerance=overlap_input_tolerance,
        identity_shift=identity_shift,
        _sampled_overlap=sampled,
    )
    kept = [] if spectrum is None else [float(x) for x in spectrum if x > cutoff]
    condition = max(kept) / min(kept) if kept else None
    if condition is not None and not isfinite(condition):
        condition = None

    def matrix_record(matrix):
        return tuple(
            tuple(Complex128(real=float(z.real), imag=float(z.imag)) for z in row) for row in matrix
        )

    diagnostics = None if not sampled or enclosure is None else _sampled_pencil_diagnostics(
        eigensolver=result, solver_failure_reason=failure,
        enclosure=enclosure, relative_tolerance=SAMPLED_PENCIL_ENCLOSURE_RTOL)
    pencil = ProjectedPencil(
        hamiltonian=matrix_record(physical_hamiltonian(hamiltonian, overlap, identity_shift)),
        overlap=matrix_record(overlap),
        overlap_eigenvalues=() if spectrum is None else tuple(float(x) for x in spectrum),
        eigenvalues=() if result is None else tuple(float(x) for x in result.eigenvalues),
        offset_free_eigenvalues=() if result is None else result.offset_free_eigenvalues,
        coordinate_vectors=() if result is None else matrix_record(result.eigenvectors),
        kept_rank=0 if result is None else result.kept_overlap_rank,
        overlap_cutoff=cutoff,
        overlap_filter="sampled_positive_subspace" if sampled else "deterministic_gram",
        overlap_condition_number=condition,
        projected_residual=None if result is None else result.residual_norm,
        projected_backward_error=None
        if result is None
        else result.generalized_eigenpair_backward_error,
        overlap_normalization_error=None if result is None else result.overlap_normalization_error,
        failure_reason=failure,
        **sampled_pencil_fields(diagnostics),
    )
    return pencil


def pair_reduction_allowance(method, plan, observation, label="GCIM"):
    """Check one point's pair workspace and return the point's remaining work allowance, or None for no limit.

    The exact pair route of FixedGCIM and QFD calls it from the Method
    ``method``'s ``reduction_allowance``, and the limits are its
    ``max_products`` and ``max_bytes``. The workspace check
    rejects a point whose ``pair_bytes`` exceeds ``max_bytes``. Without
    ``max_products`` it returns None, and no pair work is
    computed. With it, the summed registered work of all the Plan's pair
    reductions, computed once per Plan object and cached, is checked
    against the limit first. A Plan whose sum exceeds the limit is rejected
    here, before the point's preparation work is counted and before any
    circuit runs. The allowance returned for one point is the limit less
    the registered work of every other pair reduction of the Plan. Each
    preparation is checked separately against this value, and the
    cumulative limit holds because the work of all pairs was checked
    together, when each pair is computed once. A repeated computation of a
    pair registers its work again, which this Plan-level total does not
    count. The total is read from the Plan's cache, never changed, so the
    check may run several times for one point without recomputing the
    sum. ``label`` starts the messages.
    """
    import json
    from .pair_reducer import pair_bytes, pair_work

    limit = method.max_products
    pair_work_total = None if limit is None else _pair_work_total(plan)
    if limit is not None and pair_work_total > limit:
        raise ValueError(
            f"{label} pair reductions exceed max_products: registered work {pair_work_total}, "
            f"max_products={limit}. "
            f"Raise {type(method).__name__}.max_products to at least {pair_work_total}."
        )
    own = 0
    for item in observation.positions:
        if item.kind == "reduction":
            parameters = json.loads(item.parameters)
            _check_bytes(pair_bytes(parameters), method.max_bytes, f"{label} pair reduction workspace")
            if limit is not None:
                own += pair_work(parameters)
    return None if limit is None else int(max(0, limit - (pair_work_total - own)))


def exact_pair_pencil(method, plan, data, rec, cutoff, label="GCIM"):
    """Pool each exact pair's reductions, assemble the unit-diagonal pencil and solve it.

    ``rec`` is the Plan's ``FixedGCIMReconstruction``, its own for
    FixedGCIM and ``QFDReconstruction.pencil`` for QFD, and the limits are
    the ``max_bytes`` and ``max_analysis_work`` of ``method``. Every
    chunk is one ``block_matrix_elements`` reduction returning
    ``(H0_ij, S_ij)``. Its entry bounds come from the saved-state error of
    the preparation record that produced it
    (``PreparedArtifact.saved_state_error``) through
    ``pair_reducer.entry_bounds`` with the ordered-action error bound, and
    repeated computations of one pair are pooled with the weights
    ``n_a/sum n_a`` of ``pooled_bound``, separately for H0 and S. The
    deterministic Gram filter allows the maximum row sum of the
    off-diagonal overlap bounds (``_exact_overlap_allowance``). When that
    allowance is unavailable it allows no input error beyond the solver's
    own roundoff. Returns ``(estimates, missing, ids, pencil)``: the
    ``PairEstimate`` of every obtained pair, the names of the pairs without
    data, the content hashes of the chunks and the solved pencil, which is
    None when a pair is missing. ``label`` starts the messages.
    """
    import json
    from .pair_reducer import entry_bounds, pooled_bound

    b = rec.basis_size
    terms = rec._nonidentity_count()
    pairs = {(left, right): [] for left, right in pair_acquisitions(b, terms)}
    receipts = {receipt.content_id: receipt for receipt in data.receipts}
    ids = []
    for chunk, _ in matched_chunks(plan, data):
        (point,) = chunk.observation.positions
        parameters = json.loads(point.parameters)
        pair = (parameters["left"], parameters["right"])
        reduced = [value for value in chunk.values if value.kind == "reduced" and value.component == 0]
        if pair not in pairs or len(reduced) != 1 or len(reduced[0].real) != 2:
            raise ValueError(f"{label} needs its pair reduction's two complex scalars")
        (value,) = reduced
        h0 = complex(value.real[0], value.imaginary[0])
        overlap = complex(value.real[1], value.imaginary[1])
        receipt = receipts.get(chunk.prepared_id)
        # The reducer's entry bounds cover the host contraction of the saved
        # state, so only its amplitude-readout exclusion is resolved here.
        # The exact pair entries cancel the common global phase, but the
        # input array can still carry a shared host phase correction, so
        # the entry law uses the saved-state budget.
        delta = None if receipt is None else receipt.saved_state_error(("amplitude-derived masses",))[0]
        bounds = entry_bounds(delta, float.fromhex(parameters["c1"]), 1 << parameters["qubits"], terms,
                              diagonal=pair[0] == pair[1])
        pairs[pair].append((chunk.content_id, h0, overlap, bounds))
        ids.append(chunk.content_id)
    estimates, values, overlap_bounds = [], {}, {}
    for (left, right), rows in pairs.items():
        if not rows:
            continue
        count = len(rows)
        weights = tuple(1 / count for _ in rows)
        if count == 1:
            h0, overlap = rows[0][1], rows[0][2]
        else:
            h0 = complex(fsum(w * r[1].real for w, r in zip(weights, rows)),
                         fsum(w * r[1].imag for w, r in zip(weights, rows)))
            overlap = complex(fsum(w * r[2].real for w, r in zip(weights, rows)),
                              fsum(w * r[2].imag for w, r in zip(weights, rows)))
        populations = [1] * count
        h_bound = pooled_bound([r[1] for r in rows], [None if r[3] is None else r[3][1] for r in rows],
                               populations)
        s_bound = pooled_bound([r[2] for r in rows], [None if r[3] is None else r[3][0] for r in rows],
                               populations)
        values[(left, right)] = (h0, overlap)
        overlap_bounds[(left, right)] = s_bound
        estimates.append(PairEstimate(
            experiment=f"pair_{left}_{right}", pair=(left, right),
            hamiltonian=Complex128(real=h0.real, imag=h0.imag),
            overlap=Complex128(real=overlap.real, imag=overlap.imag),
            contribution_ids=tuple(r[0] for r in rows), weights=weights,
            hamiltonian_bound=h_bound, overlap_bound=s_bound,
        ))
    missing = tuple(f"pair_{left}_{right}" for (left, right), rows in pairs.items() if not rows)
    pencil = None
    if not missing:
        _check_bytes(_projected_solve_bytes(b), method.max_bytes, f"{label} projected analysis")
        _check_projected_solve_work(b, method.max_analysis_work, f"{label} projected analysis",
                                    type(method).__name__)
        h0, s = assemble_pair_pencil(b, values)
        allowance = _exact_overlap_allowance(b, overlap_bounds)
        pencil = solve_pencil(h0, s, cutoff=cutoff, sampled=False, identity_shift=rec.identity_shift,
                              overlap_input_tolerance=0.0 if allowance is None else allowance)
    return tuple(estimates), missing, tuple(ids), pencil


class FixedGCIM(Method):
    """Generator-coordinate (GCiM) method for the smallest eigenvalue in a fixed trial basis.

    The result is a
    [`FixedGCIMResult`][nwqlib.algorithms.gcim.fixed_basis.FixedGCIMResult].
    Its `eigenvalue` is the lowest Ritz value of the projected problem
    `H f = E S f`, with `H_ij = <phi_i|A|phi_j>` and `S_ij = <phi_i|phi_j>`
    for the normalized trial states phi_i.

    Build it with keyword arguments and pass it as `method=`, for example
    `solve(Eigenproblem(A=matrix), method=FixedGCIM(basis=(phi_1, phi_2)))`.
    `basis` is the only required argument.

    The call chooses how H and S are obtained, for M basis pairs of which D
    are diagonal:

    - Default, quantum execution with `shots=None` and `sampling=None`: one joint state per
      off-diagonal pair, which keeps the phases of both preparations, and
      one system state per diagonal pair. Each is reduced to the
      offset-free `H0_ij` and `S_ij` as soon as it is prepared, by exact
      readout, that is, without shot sampling, subject to numerical
      rounding. This gives `(M - D) + D` reductions.
    - `shots=n`: the same joint state per off-diagonal pair, with its
      ancilla measured in X and Y together with each qubit-wise commuting
      group of system terms, and each diagonal pair's system state per
      group. This gives `Q(M - D) max(1, G) + DG`
      [settings](../../glossary.md#setting) for G groups, n shots each.

        - Q is 2, or 1 when `acquisition` resolves real-only quadratures,
          which the default `"auto"` does exactly when A and every basis
          state are proved real.
        - Each count table supplies its group's weighted Hamiltonian mean
          and, for the first group, the overlap and its covariance with
          that mean.

    - `sampling=PencilSampling(...)` instead of `shots=`: the same
      settings, measured in a uniform pilot stage and again in a main
      stage. The pilot pencil decides the shots per setting of the main
      stage, and only the main-stage measurements form H and S.
    - `execution="classical"`: `V^dagger (A - cI) V` and `V^dagger V`
      computed directly, with `c = trace(A)/d`.

    In every case, the solve leaves out the identity term and adds c to the
    Ritz values afterwards. Sampled Ritz values are raw estimates, and the
    enclosure diagnostic in `result.pencil` does not certify their physical
    accuracy. A projected Ritz value does not certify the full-space ground
    energy.

    `overlap_cutoff` can be changed after the run with
    `result.analyze(overlap_cutoff=...)`, which reuses the same matrix
    elements. See [matrix elements](../../algorithms/gcim_measurements.md)
    for the measurements and [the projected solve](../../algorithms/gcim_guide.md#inspect-numerical-diagnostics-and-error-bounds)
    for the energy and its error bounds.

    The projected problem is the discretized Hill-Wheeler problem of
    Zheng et al. (2023), Eq. (13), with matrix elements Eqs. (14)-(15). The
    trial states are the supplied states, normalized, instead of the
    paper's states `exp(Gamma(Z_p))|Phi>` at discretized generator
    coordinates `Z_p` (Eq. (10), discretized in Eq. (17)).

    `acquisition`. Each basis state is one supplied preparation, with no
    generator chain whose action on the all-zero state is known, so quantum
    planning raises `ApplicabilityError` for
    `pair_preparation="vacuum_reference"` and `"vacuum_restore"`. Classical
    execution and a scalar operator, which prepare no joint state, keep the
    request without effect.

    `max_2q_depth`. The depth is that of the circuit the backend prepared
    for execution, with the basis-state preparations, their controlled
    forms, the measurement basis changes and the backend's qubit routing,
    computed once when the circuit is prepared
    ([`PreparedArtifact.native_depth`][nwqlib.execution.PreparedArtifact]).
    No value suits every device, so choose the limit D for the device and
    the circuits, for example from the depth recorded for a setting prepared
    by `nwqlib.prepare` (`prepared.run.prepared_artifacts`).

    With `with_batching`, all circuits prepared together are checked before
    the first job, including those with different shot counts.
    Each circuit is checked just before its submission. One whose depth
    exceeds D or is unavailable is not submitted, and the run raises
    `nwqlib.backends.inspection.NativeDepthCapRefusal`, which names the
    setting, the limit and the depth or why it is unavailable.

    Of the current backends only IBM Runtime computes this depth, for its
    compiled circuits, and only when its options keep the provider's
    dynamical decoupling and twirling off
    (`nwqlib.backends.IBMRuntimeBackend`). Otherwise the depth is
    unavailable, and with an integer limit the run raises
    `NativeDepthCapRefusal` at the first circuit, as it does on every other
    backend, Aer included.

    With an integer limit, the run also raises `NativeDepthCapRefusal` for a
    circuit whose preparation recorded a version of nwqlib, Qiskit or
    qiskit-ibm-runtime other than the installed one, as in a
    [Run](../../glossary.md#run) reopened in another environment. The
    exception then has its `provenance` set.

    Such a Run stays resumable. When it is resumed where the recorded
    versions are installed, it checks the same circuit's depth against D
    again and submits the circuit when the depth meets the limit. In the
    installed environment, a new Run prepares its circuits again, and their
    preparation records then decide the limit. Execution without the limit
    is another option.

    Settings submitted earlier keep their counts and shots in the Run.
    `plan.method.analyze(plan, run.data, settings={})` returns a
    [Result](../../glossary.md#result) that lists the settings without data
    in `missing` and has no pencil. The limit changes no circuit, setting or
    Hamiltonian term. Under `sampling` the limit applies to every pilot and
    main circuit in the same way, and the settings without main-stage data
    are the `missing` ones.

    `sampling`. When it is set, `nwqlib.estimate(plan)` reports the totals
    of the whole [Plan](../../glossary.md#plan), such as its settings and
    shots, as unavailable, because each setting is measured in a pilot stage
    and again in a main stage, and the pilot decides the shots of the main
    stage. One prepared setting, whose stage and shots are fixed, is
    estimated normally from its
    [preparation record](../../glossary.md#preparation-record).

    Attributes:
        basis: Required. Trial states phi_i, a nonempty tuple of states in a
            form that `StateData` accepts. Each is normalized.
        overlap_cutoff: Default `1e-12`. A finite positive Python or NumPy
            real number, and a boolean is refused. Overlap eigenvectors with
            eigenvalues above it are kept for the solve.
        max_basis_size: Default `64`. Largest accepted number of trial
            states, checked before pairs are formed.
        max_bytes: Default `None`, the physical memory of this computer.
            Limit on the known bytes of conversion, the pair table, the
            grouped count analysis and the projected solve, and on each
            exact pair reduction's workspace, checked when that pair is
            prepared.
        max_analysis_work: Default `None`, no limit. Optional limit on the
            work of the projected matrices and eigensolve and of each pass
            of the grouped count analysis. The analysis checks the number
            of bins in the measured counts before decoding them.
        max_products: Default `None`, no limit. Optional limit on
            the counted classical work of basis preparation and projection,
            and on the summed classical work of the exact pair reductions.
        input_conversion: Default `"auto"`, which keeps Pauli input as it
            is and, for quantum execution, converts an explicit dense matrix
            of original dimension at most 16 to Pauli form. Classical
            execution uses the supplied matrix representation. `"dense_pauli"`
            also permits the conversion of sparse matrices and of larger dense
            matrices, within `max_bytes`.
        acquisition: Default `PencilAcquisition()`. How quantum execution
            measures H and S
            ([`PencilAcquisition`][nwqlib.algorithms.gcim.fixed_basis.PencilAcquisition]).
            FixedGCIM measures grouped joint states only, so
            `matrix_measurement="termwise"` raises `ValueError`. The Plan
            records the resolved choices in `plan.reconstruction.acquisition`.
            See `acquisition` above.
        max_2q_depth: Default `None`, which requests no depth
            limit. `None` is neither a depth of 0 nor evidence that the
            circuits suit a device. A nonnegative integer D requires each
            submitted quantum circuit, every grouped count setting and every
            exact pair reduction, to have a native two-qubit depth of at most
            D, with D itself allowed. See `max_2q_depth` above.
        sampling: Default `None`. In quantum execution this uses exact
            readout when `shots` is omitted and otherwise takes `shots`
            per setting. A
            [`PencilSampling`][nwqlib.algorithms.gcim.fixed_basis.PencilSampling]
            replaces `shots=` with a pilot stage that decides the shots per
            setting of a main stage, and needs quantum execution. The
            `shot_allocation` of the Result records that decision. The shot
            budget of a Run is `PencilSampling.total_shots`. See `sampling`
            above.

    Raises:
        ValueError: If `acquisition` requests termwise measurement.

    Examples:
        `H = ZZ + 0.5*(XI + IX)` on two qubits has lowest eigenvalue
        `-sqrt(2) = -1.4142135623...`, which this three-state basis
        recovers on Aer with exact readout (`shots=None`, in which the
        simulator computes the matrix elements from its statevector without
        shot sampling, subject to numerical rounding):

        >>> from qiskit.quantum_info import SparsePauliOp
        >>> from nwqlib import Eigenproblem, solve
        >>> from nwqlib.algorithms import FixedGCIM
        >>> H = SparsePauliOp.from_list([("ZZ", 1), ("XI", 0.5), ("IX", 0.5)])
        >>> basis = ([1, 0, 0, 0], [0, 0, 0, 1], [0, 1, 1, 0])
        >>> result = solve(Eigenproblem(A=H), method=FixedGCIM(basis=basis), seed=7)
        >>> print(round(result.eigenvalue, 10))
        -1.4142135624
    """

    schema_version: Literal[4] = 4
    basis: Annotated[tuple[StateData, ...], Field(min_length=1)]
    overlap_cutoff: Annotated[AnalysisReal, Field(gt=0)] = 1e-12
    # max_basis_size is an untuned ceiling on the basis, checked before pairs
    # are formed (docs/ENGINEERING_CONSTANTS.md). The optional work and
    # count limits set none by default (nwqlib._limits.exceeds), and
    # max_bytes=None means the physical memory (nwqlib._limits.memory_limit).
    max_basis_size: PositiveInt = 64
    max_bytes: PositiveInt | None = None
    max_analysis_work: PositiveInt | None = None
    max_products: PositiveInt | None = None
    input_conversion: Literal["auto", "dense_pauli"] = "auto"
    acquisition: PencilAcquisition = PencilAcquisition()
    max_2q_depth: Count | None = None
    sampling: PencilSampling | None = None
    result_type: ClassVar[type] = FixedGCIMResult
    _independent_points: ClassVar[bool] = True
    _additional_counts: ClassVar[bool] = True
    # before_submit checks max_2q_depth, so a batch checks each circuit before
    # preparing the next (_prepared_execution._check_depth_before_batch).
    _checks_native_depth: ClassVar[bool] = True

    descriptor: ClassVar[AlgorithmDescriptor] = DESCRIPTOR

    @model_validator(mode="after")
    def _grouped_only(self):
        """FixedGCIM has only the grouped joint-state construction."""
        if self.acquisition.matrix_measurement != "grouped":
            raise ValueError("FixedGCIM measures grouped joint states; matrix_measurement='termwise' is "
                             "ADAPT's comparison construction")
        return self

    def plan(self, problem, *, output, execution, shots, rng):
        """Choose normalized trial columns and the computation of their complex H/S matrix elements."""
        if self.sampling is not None:
            if shots is not None:
                raise ValueError("FixedGCIM.sampling sets the shots of every setting and stage; omit shots=")
            if execution != "quantum":
                raise ValueError("FixedGCIM.sampling measures counts on a quantum register; "
                                 "use execution='quantum'")
            # The construction below takes the counts route with the
            # two-shot stage minimum, the least that a stage binds. The Plan
            # records no shots, because the stages bind each setting's shots
            # (pencil_workflow) and Plan.measurements states their budget.
            shots = 2
        if execution == "classical":
            if shots is not None:
                raise ValueError("classical projected matrices do not use shots")
            return self._plan_classical(problem, output, rng)
        # Bound both pair expansion and projected solve before selecting circuit blocks.
        # The byte and work laws below are the "Fixed GCIM projected size law"
        # of docs/ENGINEERING_CONSTANTS.md.
        b = len(self.basis)
        if b > self.max_basis_size:
            raise ResourceLimitError(f"basis has {b} states, more than FixedGCIM.max_basis_size={self.max_basis_size}, before pair expansion")
        operator = eigen_operator(
            problem,
            output,
            max_bytes=self.max_bytes,
            input_conversion=self.input_conversion,
        )
        basis = tuple(eigen_state(state, problem, max_bytes=self.max_bytes) for state in self.basis)
        basis_record = FixedGCIMBasis(preparations=tuple(state.preparation for state in self.basis))
        if problem.subspace is not None and problem.subspace != basis_record.reference:
            raise ApplicabilityError("requested subspace differs from this fixed normalized basis")
        q = operator.basis.dimension.bit_length() - 1
        from .adapt_inputs import _packed_to_pauli_arrays, pauli_array_conversion_requirements

        table = operator.pauli_terms()
        # The conversion to the recorded letter-code table is admitted before it
        # allocates, with the 64L bytes of the packed nonidentity table that the
        # exact pair reductions later hold (_nonidentity_table).
        _check_bytes(pauli_array_conversion_requirements(len(table), q)[1] + 64 * len(table), self.max_bytes,
                     "GCIM Pauli term table")
        input_terms = _packed_to_pauli_arrays(table.x, table.z, table.coefficients.real, q)
        nonidentity = len(input_terms.coefficients.array) - int((~input_terms.labels.array.any(axis=1)).any())
        # The measurement choices are resolved once, before any count or
        # construction depends on them. The real proof scans the recorded
        # Pauli rows and every basis state's stored data.
        acquisition = resolve_acquisition(
            self.acquisition, execution=execution, shots=shots, acquires=bool(nonidentity),
            real_reason=lambda: real_hamiltonian_reason(input_terms.rows()) or next(
                filter(None, map(real_state_reason, basis)), None),
            scope=f"recorded Hamiltonian Pauli terms and all {b} basis states",
            pairs=fixed_pair_preparations(basis, self.acquisition.pair_preparation) if nonidentity else ())
        quadratures = acquisition.quadratures or "complex"
        groups, e = _pencil_admission(self, q, b, input_terms, nonidentity, shots, quadratures,
                                      sampling=self.sampling)
        blocks, definitions, experiments, staged = [], [], [], {}
        metadata = MetadataRef(format=METHOD, data=basis_record.reference)
        if e and shots:
            settings = tuple(sampled_settings(pencil_pairs(b), len(groups), quadratures))
            blocks, definitions, experiments, staged = _sampled_construction(
                *_fixed_pair_recipes(basis, acquisition.pairs), q, metadata, groups, shots, settings,
                sampling=self.sampling)
            registers = (
                Register(name="ancilla", width=1, role="clean_ancilla"),
                Register(name="system", width=q),
            )
            classical = (
                ClassicalValue(name="phase", dtype="bits", width=1),
                ClassicalValue(name="system_bits", dtype="bits", width=q),
            )
        elif e:
            blocks, definitions, experiments = _exact_pair_construction(
                *_fixed_pair_recipes(basis, acquisition.pairs), b, operator, q, metadata)
            registers = (
                Register(name="ancilla", width=1, role="clean_ancilla"),
                Register(name="system", width=q),
            )
            classical = ()
        else:
            registers, classical = (), ()
        definitions.append(
            Definition(
                id="root",
                node=Sequence(children=tuple(exp.batch for exp in experiments)),
            )
        )
        program = Program(
            root="root",
            definitions=tuple(definitions),
            registers=registers,
            classical=classical,
            signatures=tuple(block.record.signature for block in blocks),
            **staged,
        )
        construction = SelectedConstruction(
            program=program,
            selections=tuple(block.record for block in blocks),
        )
        # Keep identity terms for H_identity = c S rather than acquiring them again.
        reconstruction = FixedGCIMReconstruction(terms=input_terms, basis_size=b, num_qubits=q, groups=groups,
                                                 acquisition=acquisition)
        from types import SimpleNamespace
        from nwqlib.algorithms._eigen_support import eigen_error_model

        # eigen_error_model reads only the output, problem and construction,
        # so the Plan is validated once with its error model.
        components = SimpleNamespace(output=output, problem=problem, construction=construction)
        plan = Plan(
            problem=problem,
            method=self,
            output=output,
            execution=execution,
            shots=None if self.sampling is not None else shots,
            randomness=rng.snapshot(),
            construction=construction,
            experiments=tuple(experiments),
            reconstruction=reconstruction,
            assumptions=(
                "normalized preparation columns",
                "H_identity=c*S uses the same overlap observations",
                "projected estimate does not establish smallest full-space eigenvalue",
            ),
            error_model=eigen_error_model(components, METHOD),
        )
        if e and not shots:
            # Under an explicit max_products, the Method's host-work
            # limit, the summed registered work of the pair reductions is
            # recorded once in the Plan's cache. reduction_allowance admits it
            # when a pair is prepared and funds each point from this ledger.
            if self.max_products is not None:
                _pair_work_total(plan)
            return plan._bind(blocks=blocks, operator=operator, basis=basis,
                              pair_table=_pair_table(operator))
        return plan._bind(blocks=blocks, operator=operator, basis=basis)

    def before_submit(self, plan, prepared, *, run):
        """Refuse a circuit whose native two-qubit depth exceeds `max_2q_depth` or is unavailable, or whose fixed sampling stream the Run already uses, before the Run records its submission.

        The pencil noise estimate pools the shots of a setting as independent
        draws. A fixed-seed sampler restarts at the same draws. Reuse can change
        the pilot allocation and understate the main variance even when two
        settings return different histograms.
        """
        from nwqlib.backends.inspection import check_native_depth_cap

        check_native_depth_cap(prepared, self.max_2q_depth, run=run)
        run.admit_count_preparations(prepared, likelihood=False)

    def reduction_allowance(self, plan, point, *, observation, width, run):
        """Check a point's workspace and, under ``max_products``, the summed pair work, and return the remaining allowance or None (``pair_reduction_allowance``)."""
        return pair_reduction_allowance(self, plan, observation)

    def prepare_all_refusal(self):
        """PencilSampling rejects ``settings="all"``, because the main stage takes its shots from the pilot."""
        if self.sampling is not None:
            from .pencil_workflow import prepare_all_refusal

            return prepare_all_refusal("FixedGCIM")
        return super().prepare_all_refusal()

    def query_catalog_reason(self):
        """Under PencilSampling, why the Plan's experiments are templates of the pilot and main points (``pencil_workflow.CATALOG_REASON``), else None.

        Every point that the stages measure is ``Plan.resolve`` of one
        experiment with ``stage`` and ``shots`` bound, and its construction
        keeps the experiment's batch, counts readout and repetitions
        expression ``shot_count``.
        """
        if self.sampling is None:
            return None
        from .pencil_workflow import CATALOG_REASON

        return CATALOG_REASON

    def measurements(self, plan):
        """Under PencilSampling, a pilot and a main stage over the m settings that spend ``total_shots`` exactly, else the default.

        The stages measure each of the Plan's m experiments once, with the
        pilot budget of ``pencil_sampling.pilot_split``, as
        ``pencil_workflow`` runs them (``_eigen_support.two_stage_measurements``).
        """
        if self.sampling is None:
            return super().measurements(plan)
        from nwqlib.algorithms._eigen_support import two_stage_measurements
        from .pencil_sampling import pilot_split

        m = len(plan.experiments)
        return two_stage_measurements(m, lambda: pilot_split(self.sampling.total_shots, self.sampling.pilot_fraction, m))

    def prepare(self, plan, *, run, settings="first"):
        """Prepare the next pilot or main setting under PencilSampling (``pencil_workflow``), else the static path.

        Under PencilSampling ``settings`` is always ``"first"``, because
        ``prepare_all_refusal`` rejects ``"all"`` before a Run exists.
        """
        if self.sampling is None:
            return super().prepare(plan, run=run, settings=settings)
        from .pencil_workflow import prepare_stages

        return prepare_stages(plan, run=run, rec=plan.reconstruction, label="GCIM")

    def execute(self, plan, *, run):
        """Run the pilot and main stages of ``pencil_workflow`` under PencilSampling, else the static path."""
        if self.sampling is None:
            if plan.reconstruction.groups:
                from nwqlib._prepared_execution import execute_static
                return execute_static(plan, run=run, before_work=lambda: admit_grouped_work(run, plan.reconstruction))
            return super().execute(plan, run=run)
        from .pencil_workflow import execute_stages

        return execute_stages(plan, run=run, rec=plan.reconstruction, label="GCIM", execute=FixedGCIM.execute)

    def recover_analysis(self, plan, *, run):
        """Clear an interrupted PencilSampling allocation or final analysis for an explicit retry (``pencil_workflow``)."""
        if self.sampling is None:
            return super().recover_analysis(plan, run=run)
        from .pencil_workflow import recover_stages

        return recover_stages(plan, run=run)

    def _plan_classical(self, problem, output, rng):
        """Declare bounded classical work for H0 = V-dagger (A - cI) V and S = V-dagger V.

        ``c = trace(A)/d`` (``_mean_diagonal``) is removed from A before the
        product (``_offset_free_actions``) and added back after the solve. The
        work formula is ``_classical_projection_requirements``, which counts
        one block action of the distinct state columns (Pauli input) or one
        operator action per distinct column with the extra work of removing c
        (other input), ``2 b**2`` inner products of length d for the two Gram
        matrices, counted as ``2 b**2 d`` scalar work units, and any known
        preparation work. States are distinct by object identity, so a
        repeated input shares its column and action. Custom preparation work
        that cannot be counted stays declared as unknown instead of being
        guessed.
        """
        b = len(self.basis)
        if b > self.max_basis_size:
            raise ResourceLimitError(f"basis has {b} states, more than FixedGCIM.max_basis_size={self.max_basis_size}, before projected acquisition")
        operator = eigen_operator(problem, output, max_bytes=self.max_bytes, as_pauli=False)
        basis = tuple(
            eigen_state(s, problem, max_bytes=self.max_bytes, pad=False) for s in self.basis
        )
        basis_record = FixedGCIMBasis(preparations=tuple(s.preparation for s in basis))
        if problem.subspace is not None and problem.subspace != basis_record.reference:
            raise ApplicabilityError("requested subspace differs from this fixed normalized basis")
        d = operator.basis.dimension
        unique = tuple({id(s): s for s in basis}.values())
        preparation = tuple(preparation_requirements(s) for s in unique)
        shift = _mean_diagonal(operator, max_bytes=self.max_bytes)
        known_bytes, work = _classical_projection_requirements(
            operator, len(unique), shift, max(size for size, _ in preparation), b)
        work += sum(w for _, w in preparation if w is not None)
        _check_bytes(known_bytes, self.max_bytes, "classical projected matrices")
        _check_projected_solve_work(b, self.max_analysis_work, "projected solve")
        if exceeds(work, self.max_products):
            raise ResourceLimitError(f"classical projected matrices exceed max_products: they need {work}, "
                                     f"max_products={self.max_products}")
        labels = tuple(
            f"{matrix}_{i}_{j}_{part}"
            for matrix in ("h", "s")
            for i in range(b)
            for j in range(i, b)
            for part in ("real", "imag")
        )
        construction, experiments = host_construction(
            METHOD,
            (operator.reference, *(s.reference for s in basis)),
            labels,
            work=work,
            frames=tuple("physical" if name.startswith("h_") else "unit" for name in labels),
            description="classical H0=V†(A-cI)V with c=trace(A)/d and S=V†V on normalized "
            "preparation columns; "
            + (
                "custom preparation work unknown"
                if any(w is None for _, w in preparation)
                else "known preparation work included"
            ),
        )
        rec = FixedGCIMReconstruction(
            terms=PauliArrays.from_rows((), max(1, (d - 1).bit_length())), basis_size=b,
            num_qubits=max(1, (d - 1).bit_length()),
            host_identity_shift=shift,
            acquisition=ResolvedAcquisition(requested=self.acquisition),
        )
        from types import SimpleNamespace
        from nwqlib.algorithms._eigen_support import eigen_error_model

        # eigen_error_model reads only the output, problem and construction,
        # so the Plan is validated once with its error model.
        components = SimpleNamespace(output=output, problem=problem, construction=construction)
        plan = Plan(
            problem=problem,
            method=self,
            output=output,
            execution="classical",
            shots=None,
            randomness=rng.snapshot(),
            construction=construction,
            experiments=experiments,
            reconstruction=rec,
            assumptions=("normalized preparation columns; projected estimate only",),
            error_model=eigen_error_model(components, METHOD),
        )
        return plan._bind(
            blocks=self._host_blocks(plan, operator, basis),
            operator=operator,
            basis=basis,
        )

    def _host_blocks(self, plan, operator, basis):
        """Bind the classical projected-matrix routine without computing its trial vectors yet."""
        from nwqlib.blocks.kernels import BoundKernel, KernelOutput
        from nwqlib.execution import ScalarValue

        (kernel,) = plan.construction.kernels
        rec = plan.reconstruction

        def invoke():
            """Apply A - cI once to the block of normalized columns and return the upper-triangular H0/S scalars."""
            from nwqlib._projected_eigensolver import _hermitian_part

            b = rec.basis_size
            d = operator.basis.dimension
            positions = {}
            for state in basis:
                positions.setdefault(id(state), (len(positions), state))
            # The byte law is _classical_projection_requirements. Its
            # preparation stage is checked by state_direction itself when it
            # runs, as is each plain operator action of the per-column route.
            _check_bytes(
                _classical_projection_requirements(operator, len(positions), rec.identity_shift, 0, b)[0],
                self.max_bytes,
                "classical GCIM projections",
            )
            if exceeds(kernel.invocation_work, self.max_products):
                raise ValueError("classical GCIM projections exceed max_products")
            # Contiguous columns let np.vdot conjugate inside the reduction,
            # so no conjugate copy of V is formed.
            v = np.empty((d, len(positions)), dtype=np.complex128, order="F")
            for column, state in positions.values():
                v[:, column] = state_direction(state, max_bytes=self.max_bytes)
            w = np.empty_like(v, order="F")
            _offset_free_actions(operator, v, rec.identity_shift, w,
                                 max_bytes=self.max_bytes, max_products=self.max_products,
                                 limit_name="FixedGCIM.max_products")
            index = [positions[id(s)][0] for s in basis]
            # Full H0 and S are formed before their Hermitian parts, so both
            # independently rounded triangles are averaged.
            h = np.empty((b, b), dtype=np.complex128)
            s = np.empty((b, b), dtype=np.complex128)
            for i, left in enumerate(index):
                for j, right in enumerate(index):
                    h[i, j] = np.vdot(v[:, left], w[:, right])
                    s[i, j] = np.vdot(v[:, left], v[:, right])
            del v, w
            h = _hermitian_part(h)
            s = _hermitian_part(s)
            scalars = []
            for label, frame in zip(kernel.scalars, kernel.scalar_frames, strict=True):
                matrix, i, j, part = label.split("_")
                value = (h if matrix == "h" else s)[int(i), int(j)]
                scalars.append(
                    ScalarValue(
                        label=label,
                        value=float(value.real if part == "real" else value.imag),
                        frame=frame,
                    )
                )
            return KernelOutput(
                plan_id=plan.content_id,
                selected_kernel_id=kernel.content_id,
                scalars=tuple(scalars),
                physical_scale=None,
                physical_scale_unavailable="no recovery applies: the pencil uses normalized basis columns "
                "and H is already in the Problem's energy unit",
            )

        return (BoundKernel._bind(plan, kernel, invoke),)

    def analyze(self, plan, data, *, settings):
        """Reconstruct the obtained Hermitian pencil and solve its usable overlap subspace."""
        cutoff = analysis_cutoff(self, settings, "FixedGCIM")
        rec = plan.reconstruction
        if plan.execution == "classical":
            chunks = tuple(chunk for chunk, _ in matched_chunks(plan, data))
            if len(chunks) != 1:
                raise ValueError("classical projection requires its one complete H/S acquisition")
            scalars = {item.label: item.value for item in chunks[0].values}
            b = rec.basis_size
            _check_bytes(_projected_solve_bytes(b), self.max_bytes, "GCIM projected analysis")
            _check_projected_solve_work(b, self.max_analysis_work, "GCIM projected analysis")
            # Recover the lower triangle by conjugation from the acquired upper triangle.
            matrices = {}
            for name in ("h", "s"):
                matrix = np.empty((b, b), dtype=complex)
                for i in range(b):
                    for j in range(i, b):
                        value = complex(
                            scalars[f"{name}_{i}_{j}_real"], scalars[f"{name}_{i}_{j}_imag"]
                        )
                        matrix[i, j], matrix[j, i] = value, value.conjugate()
                matrices[name] = matrix
            # The host kernel forms S from inner products of length d, so its
            # eigenvalues can lie below zero by the Gram formation error.
            trace = fsum(float(matrices["s"][i, i].real) for i in range(b))
            pencil = solve_pencil(
                matrices["h"], matrices["s"], cutoff=cutoff, sampled=False,
                identity_shift=rec.identity_shift,
                overlap_input_tolerance=gram_formation_allowance(plan.problem.dimension, trace),
            )
            return FixedGCIMResult(
                plan_id=plan.content_id,
                construction_id=plan.construction.content_id,
                observation_id=data.observations.content_id,
                contribution_ids=(chunks[0].content_id,),
                eigenvalue=pencil.eigenvalues[0] if pencil.eigenvalues else None,
                missing=(),
                estimates=(),
                pencil=pencil,
                analysis_cutoff=cutoff,
                origin=capture_analysis_origin(
                    analyzer=METHOD, method_id=self.content_id, dependencies=("numpy", "scipy")
                ),
                facts=exact_readout_sampling(plan, data.observations, available=bool(pencil.eigenvalues),
                                             random_draws=False),
            )._attach(plan, data)
        if not sampled_counts(plan) and rec._nonidentity_count():
            return self._analyze_pairs(plan, data, cutoff)
        if rec._nonidentity_count():
            return self._analyze_groups(plan, data, cutoff)
        # A scalar identity target has no acquisition, so its value is the
        # identity coefficient and no overlap is calculated.
        tuple(matched_chunks(plan, data))
        allocation = None
        if self.sampling is not None:
            from .pencil_workflow import frozen_allocation

            allocation = frozen_allocation(plan, data)
        return FixedGCIMResult(
            plan_id=plan.content_id,
            construction_id=plan.construction.content_id,
            observation_id=data.observations.content_id,
            contribution_ids=(),
            eigenvalue=rec.identity_shift,
            origin=capture_analysis_origin(
                analyzer=METHOD, method_id=self.content_id, dependencies=("numpy", "scipy")
            ),
            missing=(),
            estimates=(),
            pencil=None,
            analysis_cutoff=cutoff,
            facts=exact_readout_sampling(plan, data.observations, available=True,
                                         random_draws=False),
            shot_allocation=allocation,
        )._attach(plan, data)

    def _analyze_groups(self, plan, data, cutoff, moments=None):
        """Reduce the counts of every group measurement, pool the settings and solve the sampled pencil.

        ``grouped_pencil`` reduces each matched chunk, or reuses ``moments``
        confirmed for this Plan and data, pools repeated measurements,
        reconstructs ``(H0_ij, S_ij)`` with their variances and solves a
        complete pencil with the positive-subspace policy,
        ``identity_shift = c_I``, and the processed-operator enclosure as a
        numerical diagnostic of the sampled Ritz estimate. The recorded ``H``
        is ``H0 + c_I S``. Under PencilSampling the pass reads the main-stage
        chunks only, and the Result carries the frozen ``ShotAllocation`` of
        the saved iteration state, so neither the pilot solve nor the
        allocation is repeated.
        """
        rec = plan.reconstruction
        allocation = None
        if self.sampling is not None:
            from .pencil_workflow import frozen_allocation

            allocation = frozen_allocation(plan, data)
        moments, estimates, missing, variances, pencil = grouped_pencil(
            plan, data, rec, cutoff, label="GCIM", moments=moments)
        result = FixedGCIMResult(
            plan_id=plan.content_id,
            construction_id=plan.construction.content_id,
            observation_id=data.observations.content_id,
            contribution_ids=tuple(row.contribution_id for row in moments),
            eigenvalue=pencil.eigenvalues[0] if pencil and pencil.eigenvalues else None,
            missing=missing,
            estimates=estimates,
            pencil=pencil,
            analysis_cutoff=cutoff,
            group_moments=moments,
            sampled_pair_variances=variances,
            origin=capture_analysis_origin(
                analyzer=METHOD, method_id=self.content_id, dependencies=("numpy", "scipy")
            ),
            facts=exact_readout_sampling(plan, data.observations, available=pencil is not None and bool(pencil.eigenvalues),
                                         random_draws=False),
            shot_allocation=allocation,
        )._attach(plan, data)
        result._reduction = result.group_moments
        return result

    def _analyze_pairs(self, plan, data, cutoff):
        """Pool each exact pair's reductions, assemble the unit-diagonal pencil and solve it (``exact_pair_pencil``)."""
        estimates, missing, ids, pencil = exact_pair_pencil(self, plan, data, plan.reconstruction, cutoff)
        value = pencil.eigenvalues[0] if pencil and pencil.eigenvalues else None
        return FixedGCIMResult(
            plan_id=plan.content_id,
            construction_id=plan.construction.content_id,
            observation_id=data.observations.content_id,
            contribution_ids=tuple(ids),
            eigenvalue=value,
            origin=capture_analysis_origin(
                analyzer=METHOD, method_id=self.content_id, dependencies=("numpy", "scipy")
            ),
            missing=missing,
            estimates=(),
            pairs=tuple(estimates),
            pencil=pencil,
            analysis_cutoff=cutoff,
            facts=exact_readout_sampling(plan, data.observations, available=value is not None,
                                         random_draws=False),
        )._attach(plan, data)

    def save_archive(self, plan, files):
        """Save the chosen inputs so loading can rebind them without planning again.

        The configured basis and the selected basis are stored separately.
        ``selected_basis_indices`` records which positions shared one state
        object, because the classical computation builds a repeated input once
        and a reload must reproduce that binding. Quantum plans also store their
        selected circuit blocks. See docs/saved_evidence.md.
        """
        from nwqlib.blocks._archive import write_blocks

        selected = plan._native["basis"]
        positions, unique, indices = {}, [], []
        for state in selected:
            key = id(state)
            if key not in positions:
                positions[key] = len(unique)
                unique.append(files.write_state(f"selected_basis_{len(unique)}", state))
            indices.append(positions[key])
        return dict(
            format="fixed_gcim/7",
            plan=plan.to_record(),
            problem=files.write_problem(plan.problem),
            output=files.write_output(plan.output),
            method=self.model_dump(mode="json", exclude_computed_fields=True),
            basis=[files.write_state(f"basis_{i}", state) for i, state in enumerate(self.basis)],
            selected_basis=unique,
            selected_basis_indices=indices,
            operator=files.write_operator("selected_operator", plan._native["operator"]),
            blocks=write_blocks(plan.blocks, files) if plan.execution == "quantum" else None,
        )

    def verify(self, plan, result, *, checks):
        from nwqlib.evidence.energy_shift import EnergyShiftOptions, verify_energy_shift
        from nwqlib.evidence.verification import verify_projected

        if type(checks) is EnergyShiftOptions:
            return verify_energy_shift(result, options=checks)
        return verify_projected(result, options=checks)

    @classmethod
    def load_archive(cls, saved, files):
        """Rebind the saved Plan, operator, basis and blocks without choosing them again or running circuits.

        Loading reads the stored construction instead of calling ``plan``, so a
        reopened result keeps its original selected blocks even if planning
        rules change. A classical plan rebinds its classical routine to the restored
        states, with no new operator action at load time.
        """
        from nwqlib._choice_archive import unsupported_archive_format
        from nwqlib.blocks._archive import read_blocks

        if saved.get("format") != "fixed_gcim/7":
            raise unsupported_archive_format("FixedGCIM archive", saved.get("format"), "fixed_gcim/7")
        fields = dict(saved["method"])
        fields["basis"] = tuple(files.read_state(s) for s in saved["basis"])
        method = cls(**fields)
        plan = files.read_plan(
            saved["plan"],
            problem=files.read_problem(saved["problem"]),
            method=method,
            output=files.read_output(saved["output"]),
            reconstruction=FixedGCIMReconstruction.model_validate(saved["plan"]["reconstruction"]),
        )
        unique = tuple(files.read_state(s) for s in saved["selected_basis"])
        basis = tuple(unique[i] for i in saved["selected_basis_indices"])
        operator = files.read_operator(saved["operator"])
        blocks = (
            read_blocks(saved["blocks"], plan.construction.selections, files)
            if plan.execution == "quantum"
            else method._host_blocks(plan, operator, basis)
            if plan.experiments
            else ()
        )
        return plan._bind(
            blocks=blocks,
            operator=operator,
            basis=basis,
            **({"pair_table": _pair_table(operator)}
               if plan.execution == "quantum" and not sampled_counts(plan) and plan.experiments else {}),
        )
