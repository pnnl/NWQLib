"""QLS Method: input checks, planning, the classical polynomial model and analysis on the original A and b.

References:
    Equation, theorem, section and page numbers in this module refer to the version that
    each entry names first, unless the text names another version.

    Dalzell, A. M. (2024). A shortcut to an optimal quantum linear system solver.
    arXiv:2406.12086v2

    Ehlich, H., & Zeller, K. (1964). Schwankung von Polynomen zwischen Gitterpunkten.
    Mathematische Zeitschrift, 86, 41–44. doi:10.1007/BF01111276

    Gilyén, A., Su, Y., Low, G. H., & Wiebe, N. (2019). Quantum singular value
    transformation and beyond: exponential improvements for quantum matrix arithmetics.
    STOC 2019. arXiv:1806.01838v1

    Martyn, J. M., Rossi, Z. M., Tan, A. K., & Chuang, I. L. (2021). Grand unification
    of quantum algorithms. PRX Quantum, 2, 040203. arXiv:2105.02859v5
"""

from nwqlib._limits import ResourceLimitError, byte_allowance, exceeds, memory_limit

from math import isfinite
from typing import Annotated, Any, ClassVar, Literal
import numpy as np
from pydantic import Field, field_serializer, field_validator, model_validator
from nwqlib.algorithms.protocol import Method, ApplicabilityError, AlgorithmDescriptor
from nwqlib.artifacts import ArrayOutput, UnavailableOutput
from nwqlib.blocks.kernels import BoundKernel, KernelOutput
from nwqlib.blocks.records import SelectedConstruction, SelectedKernel
from nwqlib.blocks.selection import SelectedBlock
from nwqlib._validation import NUMERICAL_RELATION_RTOL, reanalysis_settings, validate_normalized_mass
from nwqlib.core.analysis import capture_analysis_origin
from nwqlib.core.planning import Plan, Experiment, ObservationSpec
from nwqlib.core.records import Float64, PositiveInt, Real, Source
from nwqlib.evidence import Evidence, Fact
from nwqlib.evidence.error_model import ErrorModel, ErrorTerm, FramedFact
from nwqlib.execution import KernelApplication, ScalarValue
from nwqlib.ir import ClassicalStage, ClassicalValue, Definition, Program
from nwqlib.problems.inputs import compose_recovery
from nwqlib.problems.records import (
    LinearSystem,
    Solution,
    StateVector,
    NormSquared,
    QuadraticForm,
    NormalizedExpectation,
    Samples,
)
from nwqlib.problems.scalars import physical_scalar, physical_vector_statistics, _observable_moment
from nwqlib.resources.records import ResourceLaw, Workspace
from .host_planning import (
    application_arguments, conditioning_note, input_access_refusal, original_factor_laws, select_inputs,
    select_polynomial, selected_work,
)
from .primary_records import METHOD, DESCRIPTOR, QLSAnalysis, QLSReconstruction, validate_selection

HOST = Source(
    name="qls.classical_model",
    version="2",
    domain="selected original-input polynomial model",
    reference="inverse polynomial eigenvalue calculus or Dalzell arXiv:2406.12086v2 singular-value/dilation model; no quantum execution",
)
_ANALYSIS_SOURCE = Source(
    name="qls.analysis",
    version="2",
    domain="actual original-coordinate acquisitions",
    reference="nwqlib.algorithms.qls.method",
)
UNKNOWN_SCALE = (
    "shortcut unit direction has no physical magnitude or physical global-phase reconstruction"
)


def _unknown(name, frame, reason):
    return FramedFact(
        frame=frame,
        bindings=(),
        fact=Fact(
            quantity=name, unit=frame.unit, scope=frame.scope, availability="unknown", reason=reason
        ),
    )


def _error_model(problem, output, execution, shots, construction):
    """Declare every error source of the chosen route as unknown.

    QLS reports no bound on the total propagated error. The polynomial
    certificate, the spectral assumptions, execution on the backend and
    sampling remain separate component facts, and an explicit
    ``QLSVerification`` supplies comparisons with a stated scope. Listing
    the required sources as unknown prevents code that reads the error model
    from treating a missing term as zero.
    """
    frame = output.frame(problem)
    required = ("algorithmic_approximation", "floating_point")
    if execution == "quantum":
        required += ("native_execution",) + (("sampling",) if shots is not None else ())
    terms = tuple(
        ErrorTerm(
            name=name,
            stage="analysis",
            source=METHOD,
            formula="complete propagated physical-output error is not established",
            coverage=name,
            fact=_unknown(name, frame, "selected component evidence does not establish " + name),
        )
        for name in required
    )
    return ErrorModel(
        output_id=output.content_id,
        subject_id=problem.content_id,
        construction_id=construction.content_id,
        frame=frame,
        required_sources=required,
        terms=terms,
        source=METHOD,
    )


def _array_output(problem, output):
    """Return the ``ArrayOutput`` of a vector output, or ``None`` for scalar and sample outputs.

    ``Solution`` gives the physical ``x`` with its physical global phase.
    ``StateVector`` gives the vector in its requested normalization and
    phase convention. Classical and quantum planning and
    ``QLSAnalysis.validate_plan`` call this one function, so the declared
    frame and the frame of the returned array agree.
    """
    if isinstance(output, Solution):
        return ArrayOutput(
            name="solution",
            kind="vector",
            basis=problem.basis,
            frame="physical",
            global_phase="physical",
        )
    if isinstance(output, StateVector):
        return ArrayOutput(
            name="solution",
            kind="vector",
            basis=problem.basis,
            frame=output.normalization,
            global_phase=output.global_phase,
        )
    return None


def _admit(problem, method, output, execution, shots):
    """Reject output and input-access combinations whose requested physical quantity the chosen QLS route cannot recover.
    """
    if not isinstance(problem, LinearSystem) or not isinstance(
        output, (Solution, StateVector, NormSquared, QuadraticForm, NormalizedExpectation, Samples)
    ):
        raise ApplicabilityError(
            "QLS requires LinearSystem and a solution/state/scalar/sample output"
        )
    observable = isinstance(output, (QuadraticForm, NormalizedExpectation))
    if observable and output.observable.basis != problem.basis:
        raise ValueError("QLS observable must use the original A,b coordinates")
    if (
        execution == "quantum"
        and observable
        and output.observable.reference.representation != "dense"
        and "pauli_terms" not in output.observable.manifest.access
    ):
        raise ApplicabilityError("quantum QLS observable requires dense or finite Pauli access")
    if isinstance(output, (Solution, StateVector)) and shots is not None:
        raise ValueError("QLS simulator vector requires exact amplitude acquisition")
    if isinstance(output, Samples) and shots is None:
        raise ValueError("QLS Samples requires an explicit positive shot count")
    if execution == "classical":
        if shots is not None:
            raise ApplicabilityError(
                "classical QLS evaluates its numerical polynomial model without sampled circuit acquisition"
            )
        if (
            problem.A.reference.representation != "dense"
            or problem.b.reference.representation not in {"vector", "product", "occupation"}
        ):
            raise ApplicabilityError(
                input_access_refusal(problem.A, "classical")
                or "classical QLS requires original dense A and explicit numerical RHS access"
            )
        if observable and output.observable.reference.representation != "dense":
            raise ApplicabilityError(
                "classical QLS observable acquisition requires explicit dense observable access"
            )
    # Shortcut routes provide a direction without recovering the physical
    # solution norm, so unnormalized outputs cannot be admitted.
    if method.solver != "qsvt_inverse":
        if method.norm_estimate is None:
            raise ApplicabilityError(
                "shortcut requires an explicit numeric t or named classical norm model"
            )
        if (
            isinstance(output, (Solution, NormSquared, QuadraticForm))
            or isinstance(output, StateVector)
            and (output.normalization != "unit" or output.global_phase != "modulo_global_phase")
        ):
            raise ApplicabilityError(
                "shortcut has no physical x scale; select unit StateVector modulo global phase, NormalizedExpectation or Samples"
            )
        if execution == "quantum" and isinstance(method.norm_estimate, str):
            raise ApplicabilityError(
                "named norm-search probability models require explicit classical execution; quantum shortcut needs numeric t"
            )


class QLS(Method):
    """Quantum linear-system (QLS) method for `A x = b` given by `LinearSystem`.

    Build it with keyword arguments and pass it as `method=`, for example
    `solve(LinearSystem(A=A, b=b), method=QLS())`. Every argument is
    optional. The result is a
    [`QLSAnalysis`][nwqlib.algorithms.qls.primary_records.QLSAnalysis]
    whose `x`, for the default `Solution` output, is the physical solution
    in the original coordinates, including scale and phase, in the
    problem's `unit`.

    The default `solver="qsvt_inverse"` applies an odd Chebyshev polynomial
    P to `A/alpha`, through a Hermitian dilation when A is not Hermitian, by
    the quantum singular value transformation (QSVT) of Gilyén et al. (2019),
    Theorem 17, in the conventions of Martyn et al. (2021).

    Here alpha is the normalization of the block encoding of A. The
    polynomial domain parameter `polynomial_kappa` is at least 1.01 and at
    least the encoded inverse-gap parameter `kappa_be`, which is
    `max(1, alpha/sigma_min(A))` or the supplied `kappa`. All three are
    recorded in `plan.reconstruction`.

    P approximates `1/(polynomial_kappa x)` with
    `|polynomial_kappa x P(x) - 1| <= epsilon_inv` for
    `1/polynomial_kappa <= |x| <= 1`. P is the relative minimax polynomial
    of the smallest odd degree that meets `epsilon_inv`, built in closed
    form from a Chebyshev polynomial. NWQLib bounds the residual of its
    stored coefficients in binary64 at Chebyshev zeros
    (Ehlich and Zeller (1964), Satz 2) and takes one degree refinement when
    rounding leaves too little room below `epsilon_inv`
    ([QLS guide](../../algorithms/qls.md)).

    Physical recovery multiplies the success branch of the circuit, or of
    the classical model, by `||b|| polynomial_kappa s / alpha`, with s the
    polynomial's rescale, the positive factor that keeps `|P(z)/s| <= 1` for
    z in [-1, 1].

    The two shortcut solvers implement the Dalzell kernel shortcut
    (Dalzell (2024), Algorithm 1) and return only the unit direction of x,
    modulo global phase. The
    [QLS guide](../../algorithms/qls.md#methods-and-outputs) defines their
    augmented matrix `G_t`.

    `epsilon_inv` sets the accuracy of the polynomial approximation. It does
    not bound the total error of x, which also depends on the spectral
    assumptions, the phase synthesis, the circuit execution and sampling.
    The phase synthesis has its own target, `phase_tol`.

    Outputs and execution have these requirements:

    - Vector outputs (`Solution`, `StateVector`) need exact readout, in
      which the amplitudes are computed without shot sampling, subject to
      numerical rounding, so they take no `shots`.
    - `Samples` needs positive `shots` with quantum execution.
    - `execution="classical"` evaluates the chosen polynomial model
      classically, without circuits. It needs a dense A, a b given as a
      vector, a product state or an occupation-number state and, for an
      observable output, a dense observable, and it takes no `shots`.

    `result.analyze()` takes no settings, so another polynomial needs a new
    [Plan](../../glossary.md#plan). `result.verify(checks=...)` takes a
    [`QLSVerification`][nwqlib.algorithms.qls.verification.QLSVerification].
    The [QLS guide](../../algorithms/qls.md) explains physical outputs,
    normalization, spectral assumptions and the shortcut restrictions, and
    its source map gives every equation and its code.

    `epsilon_inv`. For `"qsvt_inverse"`, when every eigenvalue of a
    Hermitian `A/alpha`, or every singular value through the dilation, lies
    in the polynomial domain, the vector y after the polynomial step
    satisfies

        ||y - (polynomial_kappa A/alpha)^-1 b|| <= epsilon_inv ||(polynomial_kappa A/alpha)^-1 b||

    `phase_tol`. A number is used as given and can be above or below the
    default, which also lowers or raises the phase-solve memory and time.
    With `None`, `"qsvt_inverse"` takes
    `max(1e-12, 0.1 * epsilon_inv / (polynomial_kappa * s))` once the
    polynomial is chosen, and a shortcut solver takes `1e-12`.

    When the second argument of that maximum decides, the phase term
    `polynomial_kappa * s * delta / ||y||` of the relative inverse error,
    with delta the actual coefficient residual of the QSP phases, is at most
    `0.1 * epsilon_inv`, because `||y|| >= 1` for
    `y = (A/alpha)^-1 b/||b||` under the spectral assumptions.

    The statement on the phase term is nominal, because delta has no
    arithmetic enclosure. The statement is not a bound on the total error.
    When `1e-12` decides, the statement does not hold, and `print(result)`
    gives the actual values. For a shortcut solver, `print(result)` gives
    the effect of delta on the unit direction instead.

    Planning, estimates and `compare` fix the phase target without computing
    phases. The first circuit preparation of a [Run](../../glossary.md#run)
    computes the phases, before anything is submitted, and the Run reuses
    them for its other circuits, also after it is reopened. A residual above
    the target raises `ValueError` at that preparation, with the attempted
    transform lengths.

    `alpha`. Supplied `alpha` and `kappa` do not force an extra spectral
    computation. When planning or a classical evaluation computes the
    original singular endpoints anyway, an assumption that misses them by
    more than a relative window of `1e-12` is rejected with
    `ApplicabilityError`.

    `kappa`. Pauli A, and a non-dense A with a supplied `encoding`, need a
    number at least `alpha/sigma_min(A)`, because QLS computes no singular
    values for them. The polynomial domain parameter `polynomial_kappa` is
    at least `kappa_be` and at least 1.01.

    `dense_control_route`. `"gatewise"` synthesizes the dilation and lets
    Qiskit control each synthesized gate, `"whole_matrix"` synthesizes the
    controlled dilation, and `"auto"` takes `"whole_matrix"` for one control
    and `"gatewise"` for more. With the default limits, `"auto"` accepts a
    controlled dense dilation of at most 64 padded coordinates. A supplied
    encoding and a supplied circuit that prepares b are controlled gate-wise
    with every value of `dense_control_route`.

    `max_work`. The limit includes the exact synthesis of a dense dilation,
    or of the dense unitaries in a supplied encoding or in a supplied
    circuit that prepares b, that a controlled query needs, and Qiskit's
    control of the synthesized gates.
    [Work units](../../glossary.md#work-units) count quantities such as
    matrix-size products and circuit-construction steps. Their relation
    to elapsed time depends on the operation and the implementation.

    `max_bytes`. `prepare` also compares this limit with a coarse estimate
    of the circuit's memory before building the circuit. That estimate is
    not a bound on memory. A rejection names any calls the estimate could
    not count, such as a controlled query of a banded or Pauli encoding.

    Examples:
        The exact solution of this system is `(25/28, 5/28)`, about
        `(0.8929, 0.1786)`. `epsilon_inv=0.01` sets the inverse polynomial,
        not a bound on the difference.

        >>> import numpy as np
        >>> from nwqlib import LinearSystem, solve
        >>> from nwqlib.algorithms.qls import QLS
        >>> problem = LinearSystem(A=[[1.1, .1], [.1, .9]], b=[1., .25])
        >>> result = solve(problem, method=QLS(), seed=7)
        >>> print(np.round(result.x.real, 4))
        [0.8973 0.1815]

    Attributes:
        solver: Default `"qsvt_inverse"`, which recovers the physical
            solution. `"shortcut_native_svp"` (the Dalzell kernel shortcut
            on the right singular vectors of the augmented matrix `G_t`,
            Dalzell (2024), Eqs. (8)-(11)) and `"shortcut_dilation"` (an
            even polynomial on the Hermitian dilation of `G_t`) give only a
            unit `StateVector` modulo global phase, a
            `NormalizedExpectation` or `Samples`, and need `norm_estimate`.
        epsilon_inv: Default `0.01`, strictly between 0 and 1. Accuracy
            target of the polynomial. For `"qsvt_inverse"` it bounds
            `|polynomial_kappa x P(x) - 1|` on the polynomial domain
            `1/polynomial_kappa <= |x| <= 1`. For the shortcuts it is
            `sqrt(2)` times the kernel-reflection parameter `eta`. It does
            not bound the total error of the physical output. See
            `epsilon_inv` above.
        phase_tol: Default `None`. Positive limit on the
            actual coefficient residual delta of the QSP phases of quantum
            execution, measured as the absolute coefficient one-norm residual
            for the rescaled polynomial `P/s`. Classical execution has no phase
            synthesis, so the value has no effect on it. See `phase_tol` above.
        alpha: Default `"auto"`, which takes the normalization of the chosen
            block encoding, for Pauli input the coefficient 1-norm. A
            positive number is the caller's assumption. See `alpha` above.
        kappa: Default `"auto"`, which uses `kappa_be = alpha/sigma_min(A)`
            from the original singular endpoints, at least 1. A number at
            least 1 is the caller's bound on `kappa_be`, the encoded
            inverse-gap parameter, which is not the condition number
            `sigma_max/sigma_min`. See `kappa` and `alpha` above.
        block_encoding: Default `"auto"`, which chooses among
            the banded, Pauli and dense encodings that apply to the input.
            `"pauli_lcu"`, `"multiplexed_pauli"`, `"banded"` and
            `"dense_dilation"` request one family, which the input must
            support.
        encoding: Default `None`. A `SelectedBlock` block encoding of the
            original A, with its declared operator. For example, it can be one
            composed as [Compose blocks](../../blocks.md) shows. For its projected
            block B, the relation `||A - alpha B|| <= epsilon`, with epsilon
            the encoding's error bound in the units of A, is the caller's
            assumption, which QLS does not test against a dense matrix.
        dense_control_route: Default `"auto"`. How a controlled query
            controls a dense-dilation encoding, `"gatewise"`,
            `"whole_matrix"` or `"auto"`. See `dense_control_route` above.
        norm_estimate: Default `None`. The norm parameter t of a shortcut
            (Dalzell (2024)), a number with `1 <= t <= polynomial_kappa`,
            which quantum shortcuts require. Classical shortcuts also accept
            `"grid"`, `"noisy_binary_search"` or `"linear_kappa_sequence"`
            (Dalzell (2024), Secs. 5.1-5.3), which evaluate the classical
            probability model of that search. t is not the recovered
            physical norm. `"qsvt_inverse"` rejects any value with
            `ValueError`.
        max_work: Default `None`, no limit. Optional upper limit on the
            counted classical work, applied separately to each planning
            phase, for example spectral selection (computing the extreme
            singular values of A), dense completion (completing `A/alpha` to
            the unitary of the dense dilation), encoding construction and
            the grouping of sampled Pauli terms. See `max_work` above.
        max_bytes: Default `None`, the physical memory of this computer.
            Upper limit on the known bytes of numerical arrays, including the
            exact syntheses that a controlled query needs. It excludes the
            undocumented internal workspace of external libraries. See
            `max_bytes` above.

    Raises:
        ValueError: If `norm_estimate` is set with
            `"qsvt_inverse"`.
        TypeError: If `encoding` is not a `SelectedBlock`.
    """

    schema_version: Literal[2] = 2
    result_type: ClassVar[type] = QLSAnalysis
    descriptor: ClassVar[AlgorithmDescriptor] = DESCRIPTOR
    # Each experiment has exactly one collected acquisition (`quantum._acquisitions`, `_analyze_classical`).
    _one_acquisition_per_point: ClassVar[bool] = True
    solver: Literal["qsvt_inverse", "shortcut_native_svp", "shortcut_dilation"] = "qsvt_inverse"
    epsilon_inv: Annotated[Real, Field(gt=0, lt=1)] = 0.01
    phase_tol: Annotated[Real, Field(gt=0)] | None = None
    alpha: Annotated[Real, Field(gt=0)] | Literal["auto"] = "auto"
    kappa: Annotated[Real, Field(ge=1)] | Literal["auto"] = "auto"
    block_encoding: Literal[
        "auto", "pauli_lcu", "multiplexed_pauli", "banded", "dense_dilation"
    ] = "auto"
    encoding: Any = None
    dense_control_route: Literal["gatewise", "whole_matrix", "auto"] = "auto"
    norm_estimate: (
        Annotated[Real, Field(ge=1)]
        | Literal["grid", "noisy_binary_search", "linear_kappa_sequence"]
        | None
    ) = None
    max_work: PositiveInt | None = None
    max_bytes: PositiveInt | None = None

    @field_validator("encoding")
    @classmethod
    def _encoding(cls, value):
        if value is not None and not isinstance(value, SelectedBlock):
            raise TypeError("encoding requires an actual selected block encoding")
        return value

    @field_serializer("encoding")
    def _describe_encoding(self, value, info):
        # Inside the Method's content hash computation, the block record's reference.
        if value is None:
            return None
        return value.record._identity_reference(info) or value.record.model_dump(
            mode="json", exclude_computed_fields=True)

    @model_validator(mode="after")
    def _choices(self):
        if self.solver == "qsvt_inverse" and self.norm_estimate is not None:
            raise ValueError("numeric t and norm models belong to shortcut solvers")
        return self

    def plan(self, problem, *, output, execution, shots, rng):
        """Choose the encoding, the inverse or reflection polynomial and the physical recovery before declaring execution.
        """
        _admit(problem, self, output, execution, shots)
        encoding, encoded_operator, rhs, svd, spectrum = select_inputs(
            problem, self, execution=execution
        )
        try:
            return self._plan_from_inputs(problem, output, execution, shots, rng, encoding, encoded_operator,
                                          rhs, svd, spectrum)
        except ResourceLimitError as error:
            # The polynomial depends on polynomial_kappa, so a singular or
            # nearly singular A can first show up here as a limit. compare's row keeps
            # str(error), so the context goes into the message and not into a note.
            note = conditioning_note(spectrum["polynomial_kappa"], spectrum["sigma_min"], spectrum["sigma_max"],
                                     problem.dimension)
            raise ResourceLimitError(f"{error}. {note}") from error

    def _plan_from_inputs(self, problem, output, execution, shots, rng, encoding, encoded_operator, rhs, svd, spectrum):
        """Build the Plan from the selected encoding and spectrum."""
        polynomial = select_polynomial(self, spectrum["polynomial_kappa"])
        # A non-Hermitian inverse uses Hermitian dilation. Its auxiliary coordinate
        # is distinct from power-of-two padding of the original input.
        embedding = (
            "hermitian_dilation"
            if self.solver == "qsvt_inverse" and problem.A.structure != "hermitian"
            else "none"
        )
        t = self.norm_estimate
        if isinstance(t, float) and t > spectrum["polynomial_kappa"]:
            raise ApplicabilityError("numeric shortcut t exceeds the selected polynomial domain")
        source = (
            "not_applicable"
            if self.solver == "qsvt_inverse"
            else t
            if isinstance(t, str)
            else "user"
        )
        array = _array_output(problem, output)
        held = 0
        if execution == "classical":
            hermitian = problem.A.structure == "hermitian"
            work = selected_work(
                problem.A.dense_array(),
                alpha=spectrum["alpha"],
                embedded=embedding != "none",
                method=self.solver,
                polynomial=polynomial,
                kappa=spectrum["polynomial_kappa"],
                t_source=source,
                output=output,
                outputs=() if array is None else (array,),
                hermitian=hermitian,
                factors_held=svd is not None,
            )
            # The admission limit counts all known resident arrays: original
            # factors already owned by the Plan add their persistent bytes to
            # the evaluation's workspace, and are not charged again as work.
            if svd is not None:
                held = original_factor_laws(problem.dimension, hermitian)[1]
        else:
            from .primary_records import QLSWork

            work = QLSWork(
                original_dimension=problem.dimension,
                system_dimension=problem.dimension * (2 if embedding != "none" else 1),
            )
        if exceeds(work.size_units, self.max_work) or exceeds(work.workspace_bytes + held, memory_limit(self.max_bytes)):
            raise ResourceLimitError(
                f"selected QLS classical action exceeds max_work={self.max_work} or {byte_allowance(self.max_bytes)}: "
                f"it needs {work.size_units} work units and {work.workspace_bytes + held} bytes")
        # Compose the RHS norm, encoding normalization and polynomial rescaling
        # once, so readout can recover the physical x rather than only its direction.
        recovery = (
            compose_recovery(
                problem.b.preparation.physical_scale,
                (spectrum["polynomial_kappa"], spectrum["alpha"]),
                polynomial.rescale,
            )
            if self.solver == "qsvt_inverse"
            else None
        )
        rec = QLSReconstruction(
            original_operator=problem.A.reference,
            original_rhs=problem.b.reference,
            original_dimension=problem.dimension,
            padded_dimension=encoded_operator.basis.dimension,
            system_dimension=encoded_operator.basis.dimension * (2 if embedding != "none" else 1),
            embedding=embedding,
            rhs_scale=problem.b.preparation.physical_scale,
            polynomial=polynomial,
            t=t if isinstance(t, float) else None,
            t_source=source,
            encoding_family=encoding.record.implementation.domain,
            encoding_ancillas=encoding.record.semantics.index_qubits,
            encoding_error=encoding.record.semantics.epsilon,
            recovery=recovery,
            work=work,
            **spectrum,
        )
        if execution == "quantum":
            from .quantum import plan_quantum

            return plan_quantum(
                self,
                problem,
                output=output,
                shots=shots,
                rng=rng,
                reconstruction=rec,
                encoding=encoding,
                encoded_operator=encoded_operator,
                rhs=rhs,
                svd=svd,
            )
        return _classical_plan(self, problem, output=output, rng=rng, rec=rec, svd=svd)

    def analyze(self, plan, data, *, settings):
        reanalysis_settings(settings, (), "QLS")
        validate_selection(plan)
        if plan.execution == "quantum":
            from .quantum import analyze_quantum

            return analyze_quantum(plan, data)
        return _analyze_classical(plan, data)

    def validate_point(self, plan, experiment, values):
        if not plan._bound:
            raise ValueError("QLS requires its actual selected native input bindings")
        validate_selection(plan)

    def save_archive(self, plan, files):
        from .archive import save

        return save(self, plan, files)

    @classmethod
    def load_archive(cls, data, files):
        from .archive import load

        return load(data, files)

    def verify(self, plan, result, *, checks):
        from .verification import verify

        return verify(plan, result, checks=checks)

    def save_run_context(self, context, files):
        """Save the Run's phase records and built base-query gates.

        ``quantum._phase_record`` keeps one `QLSPhaseRecord` per recipe under
        ``qls_phases``. Its phases are written once as an NPY array and its
        other fields as JSON, so a reopened Run or a saved Result has the
        phases that its circuits used without a new synthesis.
        ``quantum._query_circuit`` caches one built gate per chosen encoding or
        RHS preparation, and its inverse, under ``qls_base_gates``, saved as
        QPY instructions, so a loaded Run reuses them instead of synthesizing
        the encodings again. A Result's context holds the phase records only
        (``snapshot_result_context``).
        """
        return dict(
            phases=tuple(
                dict(identity=record.identity, recipe_id=record.recipe_id,
                     phases=files.write_array(f"qls-phases-{i}.npy", record.phases),
                     residual=record.residual, fft_lengths=list(record.fft_lengths),
                     residuals=list(record.residuals), solver=record.solver.model_dump(mode="json"),
                     environment=[source.model_dump(mode="json") for source in record.environment])
                for i, record in enumerate(context.get("qls_phases", {}).values())
            ),
            gates=tuple(
                (key, files.write_instruction(f"qls-query-{i}.qpy", gate))
                for i, (key, gate) in enumerate(context.get("qls_base_gates", {}).items())
            ),
        )

    def load_run_context(self, data, files):
        """Restore the ``qls_phases`` records and the ``qls_base_gates`` cache written by ``save_run_context``.

        The phases are read by ``quantum._saved_phase_records``, which a
        live Run also uses to read a committed record again. JSON stores an
        adjoint key ``(base_id, "adjoint", native_ucg)`` as a list, so it is
        turned back into a tuple.
        """
        from .quantum import _saved_phase_records

        return dict(
            qls_phases=_saved_phase_records(data["phases"], files),
            qls_base_gates={
                tuple(key) if isinstance(key, list) else key: files.read_instruction(name)
                for key, name in data["gates"]
            },
        )

    @staticmethod
    def snapshot_result_context(context):
        """Return the context that a Result keeps: the Run's phase records, read-only, without the gate cache.

        Analysis binds the residual of these records to the observations
        whose preparation records name them (``quantum._phase_evidence``),
        and a saved Result keeps them, so its verification needs no Run.
        """
        from types import MappingProxyType

        return MappingProxyType(dict(qls_phases=MappingProxyType(dict(context.get("qls_phases", {})))))


def _classical_plan(method, problem, *, output, rng, rec, svd):
    """Declare the selected polynomial action and its physical or encoded-branch scalar outputs."""
    array = _array_output(problem, output)
    observable = (
        output.observable if isinstance(output, (NormalizedExpectation, QuadraticForm)) else None
    )
    scalars = ("norm_squared", "algorithm_success_mass", "physical_slice_mass") + (
        ("numerator",) if observable is not None else ()
    )
    frames = ("physical", "encoded_branch", "encoded_branch") + (
        ("unit" if isinstance(output, NormalizedExpectation) else "physical",)
        if observable is not None
        else ()
    )
    inputs = (problem.A.reference, problem.b.reference) + (
        () if observable is None else (observable.reference,)
    )
    inputs = tuple(dict.fromkeys(inputs))
    # Declare bounded work and workspace without invoking the numerical model.
    # Scalar frames distinguish physical norm from encoded success populations.
    kernel = SelectedKernel(
        name="polynomial_action",
        implementation=HOST,
        inputs=inputs,
        scalars=scalars,
        scalar_frames=frames,
        outputs=() if array is None else (array,),
        resource_laws=(
            ResourceLaw(
                metric="classical_work",
                basis="selected_logical",
                value=rec.work.size_units,
                interpretation="upper_bound",
                evidence=Evidence(kind="proved_relation", source=HOST),
                assumptions=(
                    "known numerical size units; vendor workspace and elapsed time unknown",
                ),
            ),
        ),
        workspace=(
            Workspace(
                location="host", purpose="workspace", bytes=rec.work.workspace_bytes, source=HOST
            ),
        ),
        construction_work=len(inputs) + len(scalars),
        invocation_work=rec.work.size_units,
        dependencies=("numpy", "scipy"),
    )
    stage = ClassicalStage(
        implementation=HOST, boundary="host", outputs=scalars, kernel=kernel.name
    )
    program = Program(
        root="solution",
        definitions=(Definition(id="solution", node=stage),),
        classical=tuple(ClassicalValue(name=name, dtype="real") for name in scalars),
    )
    construction = SelectedConstruction(program=program, selections=(), kernels=(kernel,))
    plan = Plan(
        problem=problem,
        method=method,
        output=output,
        execution="classical",
        randomness=rng.snapshot(),
        construction=construction,
        reconstruction=rec,
        experiments=(
            Experiment(
                name="solution",
                setting="solution",
                observation=ObservationSpec(kind="host_scalars", labels=scalars),
            ),
        ),
        error_model=_error_model(problem, output, "classical", None, construction),
        assumptions=(
            "explicit classical selected polynomial model; native phase/synthesis error is not simulated",
        ),
    )
    # The classical kernel reads the original A and b only. The Plan keeps
    # the selected encoding's alpha, family, ancilla count and error bound in
    # its reconstruction, not the encoding payload, and binds the original
    # factors when planning acquired them for the selected consumers.
    plan._bind(blocks=(_bind_host(plan),), svd=svd)
    validate_selection(plan)
    return plan


def _bind_host(plan):
    """Bind the Plan's single classical routine to a deferred call of ``_execute``.

    The callable reads the original dense ``A``, the unit RHS direction
    and the observable of a scalar output only when the kernel runs.
    Planning and archive loading both bind through this function, so a
    loaded classical Plan runs the same model as a fresh one.
    """
    from .numerical import _rhs_direction

    kernel = plan.construction.kernels[0]
    observable = (
        plan.output.observable
        if isinstance(plan.output, (NormalizedExpectation, QuadraticForm))
        else None
    )
    return BoundKernel._bind(
        plan,
        kernel,
        lambda: _execute(
            plan,
            kernel,
            matrix=plan.problem.A.dense_array(),
            rhs_direction=_rhs_direction(plan.problem.b),
            observable=observable,
        ),
    )


def _classical_publication(plan, chunk):
    """Return the result fields of a classical Result, formed from the observation ``chunk`` of its classical evaluation.

    The keys are the ``QLSAnalysis`` fields ``scalar_value``,
    ``unavailable``, ``norm_squared``, ``physical_scale``,
    ``physical_scale_unavailable``, ``numerator``, ``numerator_frame`` and
    ``artifact``. A scalar output gives ``physical_scalar`` of the chunk's
    norm squared, physical scale and numerator. The Result contains the
    chunk's first saved array, or without one the chunk's first reason for
    unavailability, if any. ``_analyze_classical`` calls this.
    """
    values = {value.label: value for value in chunk.values}
    scale = chunk.physical_scale
    norm = values["norm_squared"].value
    numerator = values.get("numerator")
    scalar, unavailable = None, None
    if isinstance(plan.output, (NormSquared, QuadraticForm, NormalizedExpectation)):
        scalar, unavailable = physical_scalar(
            plan.output.kind,
            norm_squared=norm,
            scale=scale,
            numerator=None if numerator is None else numerator.value,
            numerator_frame="physical" if numerator is None else numerator.frame,
            numerator_unavailable=None if numerator is None else numerator.unavailable,
            norm_unavailable=values["norm_squared"].unavailable,
        )
    artifact = chunk.artifacts[0] if chunk.artifacts else None
    if artifact is None and chunk.unavailable:
        unavailable = chunk.unavailable[0].reason
    return dict(
        scalar_value=scalar,
        unavailable=unavailable,
        norm_squared=norm,
        physical_scale=scale,
        physical_scale_unavailable=chunk.physical_scale_unavailable,
        numerator=None if numerator is None else numerator.value,
        numerator_frame=None if numerator is None else numerator.frame,
        artifact=artifact,
    )


def _analyze_classical(plan, data):
    """Read the one classical evaluation of the Plan and reconstruct its requested physical scalar or saved vector.
    """
    if len(data.observations.chunks) != 1:
        raise ValueError("classical QLS requires one completed model acquisition")
    chunk = data.observations.chunks[0]
    data.trace.validate_observation(chunk)
    realization = plan.resolve("solution")
    kernel = plan.construction.kernels[0]
    if (
        chunk.plan_id != plan.content_id
        or chunk.run_id != data.trace.run_id
        or chunk.realization_id != realization.content_id
        or chunk.execution != "host_kernel"
        or chunk.selected_kernel_id != kernel.content_id
        or chunk.source != HOST
        or tuple(value.label for value in chunk.values) != kernel.scalars
        or tuple(value.frame for value in chunk.values) != kernel.scalar_frames
    ):
        raise ValueError("QLS classical observation differs from the selected original-input model")
    _validate_application(plan, chunk.applications)
    values = {value.label: value for value in chunk.values}
    published = _classical_publication(plan, chunk)
    if published["artifact"] is not None:
        data.artifact(published["artifact"])
    result = QLSAnalysis(
        plan_id=plan.content_id,
        construction_id=plan._construction_id,
        observation_id=data.observations.content_id,
        contribution_ids=(chunk.content_id,),
        execution="classical",
        origin=capture_analysis_origin(
            analyzer=_ANALYSIS_SOURCE,
            method_id=plan.method.content_id,
            dependencies=("numpy", "scipy"),
        ),
        **published,
        algorithm_success_mass=values["algorithm_success_mass"].value,
        physical_slice_mass=values["physical_slice_mass"].value,
        applications=chunk.applications,
        mass_contribution_id=chunk.content_id,
    )
    # A host kernel's roundoff window is the fixed floor.
    for name in ("algorithm_success_mass", "physical_slice_mass"):
        validate_normalized_mass(values[name].value, NUMERICAL_RELATION_RTOL)
    result.validate_plan(plan)
    return result


def _validate_application(plan, applications):
    """Check that a classical evaluation reports the planned workload.

    Every recorded argument must equal its planned value, except that the
    rows, trials and queries of a named norm-search model may fall below
    their planned upper bounds, its ``t`` may be any value in the
    polynomial domain, and its recorded encoded reference norm may be any
    finite positive value. This prevents a saved observation from being
    analyzed under a Plan whose workload it did not execute.
    """
    if (
        len(applications) != 1
        or applications[0].name != plan.construction.kernels[0].name
        or applications[0].implementation != plan.construction.kernels[0].implementation
    ):
        raise ValueError("QLS requires one actual selected application")
    expected = {b.parameter: b.value for b in application_arguments(plan.reconstruction)}
    actual = {b.parameter: b.value for b in applications[0].arguments}
    if actual.keys() != expected.keys():
        raise ValueError("QLS application parameters differ from selected workload")
    for name, value in actual.items():
        raw = value.value if isinstance(value, Float64) else value
        bound = expected[name].value if isinstance(expected[name], Float64) else expected[name]
        if name == "t_value":
            source = plan.reconstruction.t_source
            if source == "not_applicable":
                if raw != 1.0:
                    raise ValueError("inverse QLS requires its non-applicable t=1 placeholder")
            elif source == "user":
                if raw != plan.method.norm_estimate:
                    raise ValueError("QLS observed t differs from the selected fixed numeric value")
            elif not 1 <= raw <= plan.reconstruction.polynomial_kappa:
                raise ValueError("QLS observed model t lies outside selected domain")
        elif name == "encoded_reference_norm":
            if not (isfinite(raw) and raw > 0):
                raise ValueError("QLS recorded encoded reference norm must be finite and positive")
        elif name in {"search_rows", "planned_trials", "planned_queries"}:
            if not 0 <= raw <= bound:
                raise ValueError("QLS realized model accounting exceeds selected envelope")
        elif value != expected[name]:
            raise ValueError("QLS observed work differs from selected reconstruction")


def _realize(plan, *, matrix, rhs_direction):
    """Return the physical slice and the separate positive binary recovery factor.

    The inverse and the linear norm model reuse the original factors that
    planning computed (``plan._native["svd"]``), or compute them once here
    when supplied ``alpha`` and ``kappa`` deferred the factorization
    (``host_planning._original_factors``, counted in ``QLSWork``). Factors
    computed here are compared with the supplied premises before their first
    use, with the refusal of quantum planning (``host_planning.covered_kappa``),
    which costs no further decomposition. The
    inverse applies its odd polynomial on the d original coordinates and
    returns the d-entry branch ``y = V P(Sigma/alpha) U† b_hat`` directly,
    so its algorithm-branch mass and physical-slice mass both equal
    ``||y||**2`` (``numerical.inverse_polynomial_action``). For the inverse,
    ``x = ||b|| (kappa_poly s / alpha) (P/s)(A/alpha) b_hat``, and the
    returned recovery composes that scale in binary form. A shortcut
    normalizes the original A once. The grid and noisy-search norm models
    make one encoded reference solve to evaluate their success-probability
    model. That solve never supplies the output, and its norm is recorded as
    the ``encoded_reference_norm`` argument of the application. The physical
    array is formed only when an output requests it.
    """
    from nwqlib._numerics import stable_vector_norm, normalized_matrix
    from .host_planning import _original_factors, classical_factor_consumer, covered_kappa
    from .numerical import (
        inverse_polynomial_action,
        shortcut_matrix,
        shortcut_polynomial_action,
    )
    from .norm_search import _resolve_shortcut_norm

    r = plan.reconstruction
    factors = plan._native.get("svd")
    if factors is not None:
        factors.require_source(plan.problem.A)
    elif classical_factor_consumer(plan.method):
        factors = _original_factors(plan.problem.A, plan.method)
        covered_kappa(*factors.endpoints(), r.alpha, r.kappa_be)
    coefficients = np.asarray(r.polynomial.coefficients) / r.polynomial.rescale
    t_value, source, metadata, reference_norm = 1.0, "not_applicable", {}, None
    if plan.method.solver == "qsvt_inverse":
        left, values, right_h = factors.frames()
        selected, mass = inverse_polynomial_action(
            left, values, rhs_direction, alpha=r.alpha, coefficients=coefficients, right_h=right_h)
        slice_mass = mass
        recovery = compose_recovery(
            r.rhs_scale, (r.polynomial_kappa, r.alpha), r.polynomial.rescale
        )
    else:
        encoded = normalized_matrix(matrix, r.alpha)
        if r.work.target_solves:
            # y=(A/alpha)^-1*b_hat is already in the t model's encoded frame.
            # This is the selected classical norm-search model's only solve.
            try:
                reference_norm = stable_vector_norm(np.linalg.solve(encoded, rhs_direction))
            except np.linalg.LinAlgError as error:
                raise ApplicabilityError("QLS requires an invertible original matrix") from error
        t_value, source, metadata = _resolve_shortcut_norm(
            plan.method.norm_estimate,
            kappa_be=r.polynomial_kappa,
            encoded_norm=reference_norm,
            factors=factors,
            alpha=r.alpha,
            rhs=rhs_direction,
        )
        g_t = shortcut_matrix(encoded, rhs_direction, t_value=t_value)
        del encoded
        selected, mass = shortcut_polynomial_action(
            g_t, coefficients, system_dimension=r.work.system_dimension, method=plan.method.solver
        )
        slice_mass, recovery = mass, None
    rows = (
        len(metadata.get("rows", ()))
        + len(metadata.get("rounds", ()))
        + sum(len(s["rows"]) for s in metadata.get("steps", ()))
    )
    trials = metadata.get("planned_trials_total", metadata.get("total_trials", 0))
    queries = metadata.get("planned_queries_total", 0)
    if source != r.t_source:
        raise ValueError("realized t source differs from selected route")
    arguments = application_arguments(r, t_value=t_value, rows=rows, trials=trials, queries=queries,
                                      reference_norm=reference_norm)
    return selected, recovery, mass, slice_mass, arguments


def _execute(plan, kernel, *, matrix, rhs_direction, observable):
    """Evaluate the chosen polynomial model and return its recoverable physical statistics and arrays.
    """
    selected, recovery, mass, slice_mass, arguments = _realize(
        plan, matrix=matrix, rhs_direction=rhs_direction
    )
    if not isfinite(mass) or not isfinite(slice_mass) or mass < 0 or slice_mass < 0:
        raise ValueError("QLS branch masses must be finite nonnegative numerical values")
    # Inverse reconstruction has a physical recovery factor. The shortcut
    # branch instead reports a unit direction and explicit unknown physical norm.
    if recovery is not None:
        scale, direction, statistics = physical_vector_statistics(
            selected,
            recovery=recovery,
            observable=observable,
            numerator_frame=kernel.scalar_frames[-1] if observable is not None else "physical",
            need_direction=any(o.frame == "unit" for o in kernel.outputs),
        )
        unavailable_scale = None
    else:
        from nwqlib._numerics import stable_vector_norm, normalized_vector

        norm = stable_vector_norm(selected)
        direction = normalized_vector(selected, norm) if norm > 0 else None
        scale, unavailable_scale = None, UNKNOWN_SCALE
        statistics = (ScalarValue(label="norm_squared", value=None, unavailable=UNKNOWN_SCALE),)
        if observable is not None:
            moment, reason = (None, "unit observable moment is unavailable for zero direction")
            if direction is not None:
                moment, reason = _observable_moment(direction, observable)
            statistics += (
                ScalarValue(
                    label="numerator",
                    frame="unit",
                    value=moment,
                    unavailable=reason,
                ),
            )
    by_name = {v.label: v for v in statistics}
    by_name["algorithm_success_mass"] = ScalarValue(
        label="algorithm_success_mass", frame="encoded_branch", value=mass
    )
    by_name["physical_slice_mass"] = ScalarValue(
        label="physical_slice_mass", frame="encoded_branch", value=slice_mass
    )
    # Materialize only declared outputs. A zero direction or unrepresentable
    # physical vector becomes explicit unavailability, not a substituted state.
    arrays, unavailable = [], []
    for output in kernel.outputs:
        array = recovery.apply_vector(selected) if output.frame == "physical" else direction
        if array is None:
            unavailable.append(
                UnavailableOutput(
                    output=output,
                    reason="selected physical vector is not representable in complex128"
                    if output.frame == "physical"
                    else "unit vector is undefined for zero selected physical slice",
                )
            )
        else:
            arrays.append((output.name, np.asarray(array, dtype=np.complex128)))
    return KernelOutput(
        plan_id=plan.content_id,
        selected_kernel_id=kernel.content_id,
        scalars=tuple(by_name[n] for n in kernel.scalars),
        physical_scale=scale,
        physical_scale_unavailable=unavailable_scale,
        arrays=tuple(arrays),
        unavailable=tuple(unavailable),
        applications=(
            KernelApplication(
                name="polynomial_action", implementation=kernel.implementation, arguments=arguments
            ),
        ),
    )
