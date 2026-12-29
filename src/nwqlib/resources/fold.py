"""Resource totals of a selected construction, from one bounded walk over its Program.

The walk, called the fold, combines the costs of the Program's nodes into
totals and peaks. It reads no input data, imports no quantum SDK and chooses
no recipe. Planning must report what a selected construction costs without
building, transpiling or simulating it (docs/FRAMEWORK.md, "Resource
estimation before execution"). This module walks the same Program from which
the logical circuit is built and combines the costs declared on its
selected definitions into quantities, each with its location,
interpretation and original evidence. docs/resources.md states the meaning
of each quantity, and docs/development/resource_estimates.md ("Resource estimate
bookkeeping") describes how the fold combines these costs.
"""

from dataclasses import dataclass, replace
from types import MappingProxyType

from nwqlib.core.records import STORABLE_INTEGER_BOUND, Float64, Rational, Scope, Source, Symbol, Unit, storable_power
from nwqlib.evidence import Evidence, Fact
from nwqlib.blocks.records import SelectedConstruction
from nwqlib.ir import (
    AdaptiveLoop, Allocate, BlockCall, Branch, ClassicalStage, CoherentRegion,
    Measure, MeasurementBatch, Parallel, Release, Repeat, Reset, Sequence,
)
from nwqlib.ir.expressions import Binary, Constant, ExprRef, Expression, ParameterRef, number
from nwqlib.ir.validation import UNSTORABLE_INTEGER, _Admission, children
from .records import (CLIFFORD_ANGLES, COUNTS, DEPTHS, GATES, T_ANGLES,
                      TYPICAL_ROTATION_SYNTHESIS, ResourceContext, ResourceQuantity, WorkloadEstimate)

FOLD_SOURCE = Source(name="selected_resource_fold", version="2", domain="selected logical construction",
                     reference="nwqlib.resources.fold; serial sum, explicit parallel max, lifetime peaks")
# Population of a width or byte peak under ``estimate(catalog=...)``: the peak
# of the declared query templates at their supplied or symbolic parameter
# values, not a peak over the queries of a Run, whose bound register widths
# can differ.
_CATALOG_FOOTPRINT = "declared footprint of the query templates at supplied or symbolic parameter values"
# Node kinds that perform a quantum operation or acquisition. A catalog whose
# Program declares none of them contributes nothing to any quantum count.
_QUANTUM_NODES = frozenset(("block_call", "measure", "reset", "measurement_batch"))
# Quantum counts, each zero for every query of a catalog whose Program declares
# no quantum node. Classical work, construction work, adaptive rounds and
# expected operations are not among them.
_QUANTUM_COUNTS = GATES + ("calls", "measurements", "resets", "settings", "unique_settings",
                           "preparation_components", "shots", "exact_evaluations")


@dataclass(frozen=True)
class _Value:
    """One partial cost with its meaning and provenance.

    ``value`` is a concrete number, a string naming an entry of the fold's
    local expression table (an unresolved symbolic cost), or None for an
    unknown cost. Unknown is kept distinct from zero because a missing cost
    rule, workspace or observation kind says nothing about the cost. Treating it as
    zero would make an incomplete estimate look cheaper and complete.

    ``interpretation`` orders as exact < upper_bound < conditional < estimate.
    A combination takes the weakest meaning among its operands. ``sources``
    are all evidence identities attached to the value. ``derivation_sources``
    are the ones that determined it, which excludes evidence used only to
    check a known gate decomposition against a declared cost rule.
    ``requires_serial`` marks a peak that holds only when the independent
    circuit executions of a measurement batch run one after another.
    """

    value: int | float | str | None = 0
    interpretation: str = "exact"
    sources: frozenset = frozenset()
    assumptions: frozenset = frozenset()
    reasons: frozenset = frozenset()
    derivation_sources: frozenset | None = None
    requires_serial: bool = False

    @property
    def derived_from(self):
        return self.sources if self.derivation_sources is None else self.derivation_sources


def _unknown(reason):
    return _Value(None, reasons=frozenset((reason,)))


def _same_footprint(a, b):
    """Whether two footprints state one number: equal values, with neither only a ceiling or a conditional value.

    Declared sizes are estimates (``Workspace``), and the same declared bytes on
    both sides are one footprint just as equal exact ones are.
    """
    return a.value == b.value and not {a.interpretation, b.interpretation} & {"upper_bound", "conditional"}


def typical_rotation_t(epsilon):
    """``ceil(3*log2(1/epsilon))`` and at least 0, the T count of one rotation under ``TYPICAL_ROTATION_SYNTHESIS``.

    It is the smallest integer m with ``2**m * epsilon**3 >= 1``, found in
    exact rational arithmetic from the binary64 ``epsilon``, so no rounded
    logarithm can move it across an integer. ``m`` is at most 3222, for the
    smallest subnormal ``2**-1074``.
    """
    from fractions import Fraction

    cube = Fraction(epsilon) ** 3
    if cube >= 1:
        return 0
    # With k the difference of the bit lengths, 2**(k - 1) < 1/cube < 2**(k + 1),
    # so the search starts at k - 1 and takes at most two steps.
    m = max(cube.denominator.bit_length() - cube.numerator.bit_length() - 1, 0)
    while cube.numerator << m < cube.denominator:
        m += 1
    return m


# The exact, source-free zero. It is the only additive identity. An unknown,
# estimated or evidence-bearing zero still participates in combination.
_EMPTY = _Value()


class _Fold:
    """Fold one SelectedConstruction into a WorkloadEstimate without building circuits.

    The fold is an interpretation of the accepted Program in which every node
    returns a cost per count metric and a peak per (metric, location)
    footprint. Its rules are:

    - Composition. Sequence and ordered gate decompositions add work and
      depth. Parallel adds work and takes the maximum depth. Repeat
      multiplies the body cost by its count without unrolling. A Branch
      takes the per-metric maximum of its arms as an upper bound, with no
      probability model, except that a metric with the same exact value on
      both arms stays exact. An adaptive body without a declared per-round upper
      bound has unknown costs.
    - Block costs. A BlockCall costs what its SelectedDefinition declares: an
      exact gate decomposition, applicable ResourceLaw summaries, or one of
      the registered CX slot bounds of the library's own blocks. A call with
      none of these has unknown gate metrics, never zero. When a gate
      decomposition and a cost rule describe the same metric, the
      decomposition must agree with the rule. A composite block
      (``SelectedDefinition.calls``) costs the sum of its children's calls,
      each costed by these rules and multiplied by its count, and its peaks
      are the largest of its children's.
    - Footprints. Allocate and Release move a running quantum width per
      (role, location). Workspace declarations add bytes per location. Peaks
      are maxima over the traversal, and a batch peak that assumes one job at
      a time is marked as requiring a serial schedule.
    - Measurement. Terminal MeasurementBatch settings contribute shots or
      exact evaluations according to their declared observation kind.
      Unknown kinds or repetitions stay unknown.

    The fold first runs Program admission, the full structural check that
    accepts or rejects the Program, in its own admission instance and then
    continues on that instance, reusing its node tables, exact integer and
    depth limits and work counter. Node visits are cached per
    (node, binding, live footprint, classical availability), except the
    visit of a definition that the traversal reaches at most once
    (``single_visits``), and cost-rule lookups per (selection content hash,
    cost parameters).

    Attributes:
        construction: The SelectedConstruction being folded.
        context: Its ResourceContext.
        admission: The Program's admission instance, reused for tables, limits and the work counter.
        readiness: Readiness returned by that admission. Its blockers become assumptions of the estimate.
        program: The folded Program.
        selected: Signature name to SelectedDefinition.
        kernels: Name of each classical routine to its SelectedKernel.
        identities: Signature name to the content hash of its selection.
        evidence: Output source table, evidence content hash to Evidence.
        expr: Output expression table, local ID to Expression.
        expr_keys: Structural key to local ID, so equal expressions are stored once.
        contexts: Program expression values per distinct binding.
        memo: Cache of the ``visit`` result per distinct node context, for
            definitions outside ``once``.
        once: Definitions that the traversal visits at most once, from ``single_visits``.
        evaluated: Number of node contexts that ``visit`` has evaluated rather than read from ``memo``.
        leaves: ``leaf`` result per (selection content hash, cost parameters).
        quantum_footprints: Cache from a running width aggregate of ``update_live`` to its width quantities per (role, location) and total logical width per location, filled by ``quantum_snapshot``.
        zero_costs: Shared exact-zero cost map, the additive identity element of ``merge_cost``.
        defined: Content hashes of the selections and classical routines
            that the run may reach.
        terminal_points: Distinct terminal batch points and their axis cardinalities.
        unique_unavailable: Reasons that make the distinct-point count unknown.
        unique_conditional: Whether unresolved control flow makes that count an upper bound.
        root_populations: Root batch declaration and repetition totals.
        fold_evidence: The fold's own proved-relation Evidence record.
        fold_id: Content hash of ``fold_evidence``, attached to counts taken
            from gate decompositions.
        rotation_t: T count of one arbitrary single-qubit phase when the
            context selects ``TYPICAL_ROTATION_SYNTHESIS`` with a precision
            in the clifford_t basis (``typical_rotation_t``), otherwise None.
        catalog: The reason that the Program is a catalog of query templates
            (``estimate``), or None.
    """

    def __init__(self, construction, context, catalog=None):
        """Check the Program and create empty tables.

        The full Program admission runs first, and the fold continues its work
        count. The selected definitions, classical routines and
        context are then walked under the same rule, which counts work before
        copying, and every integer in them is checked to be one that a saved
        record can hold, before their content hashes are computed or the
        fold traverses them.
        """
        self.construction = construction
        self.context = context
        self.catalog = catalog
        self.admission = _Admission(construction.program)
        self.readiness = self.admission.admitted()
        self.program = construction.program
        self.selected = {item.signature.name: item for item in construction.selections}
        self.kernels = {item.name: item for item in construction.kernels}
        self.identities = {}
        self.evidence = {}
        self.expr = {}
        self.expr_keys = {}
        self.contexts = {}
        self.memo = {}
        self.once = self.single_visits()
        self.evaluated = 0
        self.leaves = {}
        self.quantum_footprints = {}
        self.zero_costs = MappingProxyType(dict.fromkeys(COUNTS, _EMPTY))
        self.defined = set()
        self.terminal_points = {}
        self.unique_unavailable = set()
        self.unique_conditional = False
        self.root_populations = {}
        # Charge selected declarations before hashing or traversing them.
        from nwqlib.ir.expressions import walk_kept
        for item in walk_kept((construction.selections, construction.kernels, context), self.admission.tick):
            if type(item) is int:
                self.admission.bounded(item)
        for item in construction.selections:
            self.identities[item.signature.name] = item.content_id
        self.fold_evidence = Evidence(kind="proved_relation", source=FOLD_SOURCE)
        self.fold_id = self.source(self.fold_evidence)
        self.rotation_t = (typical_rotation_t(context.precision.value)
                           if context.basis == "clifford_t" and context.precision is not None
                           and context.synthesis == TYPICAL_ROTATION_SYNTHESIS else None)

    def single_visits(self):
        """Return the definitions that the one traversal from the root visits at most once.

        ``run`` visits the root once. A child is then visited at most once
        when its only reference among all declared definitions comes from a
        definition in the set that visits it once per own visit. A
        MeasurementBatch visits its body once per setting, so each setting
        counts as one reference. Repeat and AdaptiveLoop visit their body
        once per own visit, whatever their count, because ``visit`` scales
        the body's costs instead of unrolling it. Other nodes visit each child
        once per listing. Counting the references of unreached definitions
        too can only leave a definition out of the set, and a definition left
        out keeps its cached result.
        """
        nodes = self.admission.nodes
        references = {}
        for node in nodes.values():
            refs = children(node)
            self.admission.tick(1 + len(refs))
            weight = len(node.settings) if isinstance(node, MeasurementBatch) else 1
            for ref in refs:
                references[ref] = references.get(ref, 0) + weight
        once, pending = {self.program.root}, [self.program.root]
        while pending:
            node = nodes[pending.pop()]
            refs = children(node)
            self.admission.tick(1 + len(refs))
            if isinstance(node, MeasurementBatch) and len(node.settings) != 1:
                continue
            for ref in refs:
                if references[ref] == 1 and ref not in once:
                    once.add(ref)
                    pending.append(ref)
        return once

    def source(self, evidence):
        """Add one evidence record to the shared source table and return its content hash."""
        self.admission.tick(1 + len(evidence.work))
        identity = evidence.content_id
        self.evidence[identity] = evidence
        return identity

    def expression(self, node):
        """Add a symbolic cost node to the output expression table once per structure and return its local ID.

        Structurally equal nodes share one entry, so a symbolic cost reused
        across the graph is stored once and JSON never expands it.
        """
        self.admission.tick()
        if isinstance(node, Constant):
            key = ("constant", number(node.value))
        elif isinstance(node, ParameterRef):
            key = ("parameter", node.parameter)
        else:
            key = (node.op, node.left, node.right)
        if key not in self.expr_keys:
            self.admission.tick(3)
            name = f"r{len(self.expr)}"
            self.expr_keys[key] = name
            self.expr[name] = Expression(id=name, value=node)
        return self.expr_keys[key]

    def operand(self, value):
        """Return the expression ID of a symbolic value, adding a number as a Constant."""
        return value if isinstance(value, str) else self.expression(Constant(value=Float64(value=value) if type(value) is float else value))

    def arithmetic(self, op, left, right):
        """Apply one arithmetic operation to numerical costs, or build a symbolic node if either operand is symbolic.

        Integer operations are exact, and operations on binary64 values can
        round. Identities with 0 and 1 are applied before a node is built, so
        combining a symbolic cost with 0 or 1 creates no node. As in Program
        admission, an integer product is rejected before it is formed when the
        operand bit lengths prove that a saved record cannot hold it. Any other
        sum or product is formed and then checked by ``bounded``.
        """
        self.admission.tick()
        if op == "multiply" and (left == 0 or right == 0):
            return 0
        if op == "multiply" and (left == 1 or right == 1):
            return right if left == 1 else left
        if op == "add" and (left == 0 or right == 0):
            return right if left == 0 else left
        if op in {"min", "max"} and left == right:
            return left
        if isinstance(left, str) or isinstance(right, str):
            return self.expression(Binary(op=op, left=self.operand(left), right=self.operand(right)))
        if op == "multiply":
            if (type(left) is int and type(right) is int and left and right
                    and left.bit_length() + right.bit_length() - 1 > STORABLE_INTEGER_BOUND.bit_length()):
                raise ValueError("resource " + UNSTORABLE_INTEGER)
            value = left * right
        elif op == "add":
            value = left + right
        elif op == "ceildiv":
            if right <= 0:
                raise ValueError("resource ceildiv denominator must be positive")
            value = -(-left // right)
        elif op == "min":
            value = min(left, right)
        elif op == "max":
            value = max(left, right)
        elif op == "eq":
            value = int(left == right)
        elif op == "lt":
            value = int(left < right)
        else:
            value = int(left <= right)
        return self.admission.bounded(value)

    def combine(self, left, right, op="add", *, bound=False):
        """Combine two partial costs, keeping unknowns, weakest meaning and all evidence.

        An unknown operand makes the result unknown, with the union of reasons.
        The one exception is multiplication by an exact zero. A Repeat or
        repetition count that is exactly zero removes the body's work even when
        that work is unknown. ``bound=True`` marks a maximum taken over
        exclusive alternatives, so the result is at best an upper bound.
        """
        if op == "add" and not bound:
            # Only the exact source-free identity can disappear. In particular
            # an unknown, estimated or source-bearing zero is kept below.
            if right == _EMPTY:
                self.admission.tick()
                return left
            if left == _EMPTY:
                self.admission.tick()
                return right
        self.admission.tick(1 + len(left.sources) + len(right.sources) + len(left.assumptions)
                    + len(right.assumptions) + len(left.reasons) + len(right.reasons)
                    + len(left.derived_from) + len(right.derived_from))
        if op == "max" and not bound and left == right:
            return left
        sources = left.sources | right.sources
        assumptions = left.assumptions | right.assumptions
        derivation = left.derived_from | right.derived_from
        serial = left.requires_serial or right.requires_serial
        if op == "multiply":
            zero = next((operand for operand in (left, right)
                         if operand.value == 0 and operand.interpretation == "exact"), None)
            if zero is not None:
                return _Value(0, sources=sources, assumptions=zero.assumptions,
                              derivation_sources=zero.derived_from, requires_serial=zero.requires_serial)
        reasons = left.reasons | right.reasons
        if left.value is None or right.value is None:
            return _Value(None, sources=sources, assumptions=assumptions, reasons=reasons,
                          derivation_sources=derivation, requires_serial=serial)
        kinds = {left.interpretation, right.interpretation}
        kind = ("estimate" if "estimate" in kinds else "conditional" if "conditional" in kinds
                else "upper_bound" if bound or "upper_bound" in kinds else "exact")
        return _Value(self.arithmetic(op, left.value, right.value), kind, sources=sources, assumptions=assumptions,
                      derivation_sources=derivation, requires_serial=serial)

    def values(self, bindings):
        """Evaluate Program expressions for one binding, keeping unbound parameters symbolic.

        This differs from admission, where an unbound parameter is unknown.
        Here it becomes a local ParameterRef so the reported cost can still
        be evaluated when the caller later supplies a value.
        """
        key = tuple(sorted(bindings.items()))
        self.admission.tick(1 + len(bindings))
        if key not in self.contexts:
            result = {}
            # Reuse the admitted expression order, and keep unresolved references unexpanded.
            for name in self.admission.order:
                self.admission.tick()
                node = self.admission.expr[name]
                if isinstance(node, Constant):
                    value = number(node.value)
                elif isinstance(node, ParameterRef):
                    value = bindings.get(node.parameter)
                    if value is None:
                        value = self.expression(node)
                else:
                    value = self.arithmetic(node.op, result[node.left], result[node.right])
                result[name] = value
            self.contexts[key] = result
        return self.contexts[key]

    def scalar(self, value, bindings):
        return self.values(bindings)[value.expression] if isinstance(value, ExprRef) else value

    def primitive(self, selected):
        """Count an exact ordered gate decomposition in the context's metric basis.

        A selected outer control adds one wire to every primitive, including
        the global phase, which becomes an observable one-qubit phase. A phase
        is Clifford only at a stored multiple of pi/2 in [-2pi, 2pi] and a T
        gate only at exactly +-pi/4, with no tolerance, so a nearby angle is
        never renamed. Any other non-Clifford operation leaves the T count
        unknown until a precision and a synthesis rule are selected. In the
        ``cx`` and ``clifford_t`` bases a gate of the decomposition outside
        the basis makes the gate metrics unknown (the arbitrary-rotation
        count is kept), because no synthesis is invented here. Without a gate
        decomposition every gate metric is unknown.

        The one registered synthesis rule is ``TYPICAL_ROTATION_SYNTHESIS``
        in the ``clifford_t`` basis with a precision (``rotation_t``). It
        applies only to an arbitrary phase on one qubit, the controlled
        global phase, which is a Z rotation up to global phase. When the
        decomposition has no other gate outside the basis, the T count is
        the exact T gates plus ``rotation_t`` per such phase, an
        ``estimate``. The arbitrary-rotation count is kept, and every other
        gate metric is unknown, because the synthesized Clifford gates are
        not counted. A phase on more qubits stays outside the basis.
        """
        if selected.decomposition is None:
            return {metric: _unknown(f"{selected.signature.name}: no selected {metric} law/decomposition") for metric in GATES}
        result = dict.fromkeys(GATES, _Value())
        counts = dict.fromkeys(GATES, 0)
        unknown_t = False
        basis_supported = True
        synthesized = 0
        for operation in selected.decomposition:
            self.admission.tick()
            gate, width = operation.gate, len(operation.qubits)
            phase = gate == "phase"
            if phase and not selected.controlled:
                counts["global_phases"] += 1
                continue
            width += int(selected.controlled)
            counts["operations"] += 1
            counts["logical_depth"] += 1
            counts["single_qubit"] += width == 1
            counts["two_qubit"] += width == 2
            counts["controlled"] += selected.controlled or gate in {"mc_z", "cx"} and width > 1
            # Exact stored conventional values only (records.CLIFFORD_ANGLES):
            # no modulo rounding or tolerance snapping can turn a nearby
            # rotation into a named gate.
            clifford_phase = phase and operation.angle in CLIFFORD_ANGLES
            t_phase = phase and operation.angle in T_ANGLES
            clifford = (gate in {"x", "z", "mc_z"} and width <= 2 or gate == "h" and width == 1
                        or gate == "sdg" and width == 1 or gate == "cx" and width == 2
                        or clifford_phase)
            counts["clifford"] += clifford
            counts["cx"] += gate in {"x", "cx"} and width == 2
            counts["toffoli"] += gate == "cx" and width == 3
            counts["ccz"] += gate == "mc_z" and width == 3
            counts["arbitrary_rotations"] += phase and not (clifford or t_phase)
            counts["t"] += t_phase
            counts["t_depth"] += t_phase
            if not clifford:
                counts["non_clifford_depth"] += 1
                unknown_t |= not t_phase
            if self.context.basis == "clifford_t" and not (clifford or t_phase):
                if self.rotation_t is not None and phase and width == 1:
                    synthesized += 1
                else:
                    basis_supported = False
            if self.context.basis == "cx" and not (width == 1 or gate in {"x", "cx"} and width == 2):
                basis_supported = False
        if self.context.basis in {"clifford_t", "cx"}:
            # No implicit synthesis of controlled H, CCZ, or other nonbasis gates.
            if not basis_supported or synthesized:
                reason = ("selected recipe needs a {} synthesis law" if not basis_supported else
                          "the rotation synthesis estimate counts only T gates")
                result = {metric: _unknown(f"{selected.signature.name}: " + reason.format(self.context.basis))
                          for metric in GATES}
                if counts["arbitrary_rotations"]:
                    result["arbitrary_rotations"] = _Value(counts["arbitrary_rotations"], sources=frozenset((self.fold_id,)))
                if basis_supported:
                    rule = self.source(Evidence(kind="empirical_prediction", source=TYPICAL_ROTATION_SYNTHESIS))
                    result["t"] = _Value(counts["t"] + synthesized * self.rotation_t, "estimate",
                                         sources=frozenset((self.fold_id, rule)), assumptions=frozenset((
                                             f"ceil(3 log2(1/eps)) = {self.rotation_t} T per arbitrary single-qubit "
                                             "rotation, the typical Ross-Selinger leading term, not an upper bound",)))
                return result
        for metric, value in counts.items():
            result[metric] = _Value(value, sources=frozenset((self.fold_id,)))
        if unknown_t:
            for metric in ("t", "t_depth"):
                result[metric] = _unknown("rotation precision/selected synthesis law unavailable")
        return result

    def native_cx(self, selected, bindings):
        """Evaluate a registered CX slot bound of a library block for one call, or return None.

        Only the four CX bound functions defined in ``_preparation_laws`` and
        ``blocks.selection`` are recognized, and only when both the
        ``cost_law`` Source and the implementation Source equal their
        registered values. A record that merely reuses a function name therefore cannot
        borrow a bound derived for another construction. The result is an
        upper bound on CX slots before cancellation and routing.
        """
        from nwqlib.blocks.selection import _source, pauli_readout_cx_bound, signed_pauli_cx_bound
        from nwqlib._preparation_laws import direct_preparation_cx_bound, direct_preparation_controlled_cx_bound
        if selected.cost_law is None or self.context.basis != "cx":
            return None
        names = {"direct_preparation_cx_bound", "direct_preparation_controlled_cx_bound",
                 "signed_pauli_cx_bound", "pauli_readout_cx_bound"}
        name = selected.cost_law.name
        if name not in names or selected.cost_law != _source(name):
            return None
        implementation = ("preparation.native" if name.startswith("direct") else
                          "pauli.signed_select" if name == "signed_pauli_cx_bound" else "pauli.readout_basis")
        if selected.implementation != _source(implementation):
            return None
        expected = {"num_qubits", "multiplicity"} if name.startswith("direct") else {"index_qubits", "system_qubits"}
        if set(bindings) != expected or any(type(value) is not int or value < 0 for value in bindings.values()):
            return None
        if name.startswith("direct") and selected.controlled != (name == "direct_preparation_controlled_cx_bound"):
            return None
        exponent = bindings.get("num_qubits", bindings.get("index_qubits", 0))
        factor = bindings.get("multiplicity", bindings.get("system_qubits", 0))
        # A zero multiplicity, or a Pauli readout without system qubits, has
        # zero CX whatever the exponent, so its law is not evaluated.
        zero = factor == 0 and name != "signed_pauli_cx_bound"
        # For an exponent e >= 2 each registered law, when nonzero, lies in
        # [max(1, f) * 2**(e-1), 32 * max(1, f) * 2**e) for the factor f, the
        # widest being controlled SELECT, 24*q*L - 20*q + 8*L - 14 with L = 2**e.
        # When the lower end reaches 2**bit_length(STORABLE_INTEGER_BOUND),
        # no saved record can hold the count, and it is refused before any
        # power is formed. Otherwise the count has at most six bits more than
        # the bound, and the exact check below decides.
        if (not zero and exponent >= 2
                and max(1, factor).bit_length() + exponent - 2 >= STORABLE_INTEGER_BOUND.bit_length()):
            raise ValueError("CX law " + UNSTORABLE_INTEGER)
        if zero:
            value = 0
        elif name.startswith("direct"):
            law = direct_preparation_controlled_cx_bound if selected.controlled else direct_preparation_cx_bound
            value = self.arithmetic("multiply", bindings["multiplicity"], law(bindings["num_qubits"]))
        else:
            law = signed_pauli_cx_bound if name == "signed_pauli_cx_bound" else pauli_readout_cx_bound
            value = self.admission.bounded(law(bindings["index_qubits"], bindings["system_qubits"], controlled=selected.controlled))
        evidence = Evidence(kind="certified_bound", source=selected.cost_law)
        return _Value(value, "upper_bound", sources=frozenset((self.source(evidence),)),
                      assumptions=frozenset((selected.cost_context, "native CX slot envelope before cancellation/routing")))

    def leaf(self, call, bindings):
        """Cost one BlockCall from its cost rules, gate decomposition and registered CX slot bound.

        A ResourceLaw applies only when its basis, control, adjoint,
        precision and synthesis equal this context and selection, and its
        fixed bindings equal the call's cost parameters (names listed in
        ``unbound_parameters`` may take any accepted value). Two applicable
        rules for one metric are ambiguous and raise ValueError. An
        applicable rule supplies the value of its metric. When an exact gate
        decomposition also fixes that metric, the decomposition's value is
        kept and must equal an exact rule or stay within an upper bound, so a
        declared summary cannot silently contradict the decomposition it
        describes. Rules backed by observed, empirically predicted or
        numerically estimated evidence are reported as estimates whatever
        interpretation they declare.
        """
        selected = self.selected[call.signature]
        actual = self.actual(selected, ((argument.parameter, self.scalar(argument.value, bindings))
                                        for argument in call.arguments))
        # Operation-local context fixes basis, precision and synthesis. Selected identity
        # fixes control, adjoint, base choice, laws and workspace declarations.
        key = (self.identities[call.signature], tuple(sorted(actual.items())))
        self.admission.tick(1 + len(actual))
        if key in self.leaves:
            return self.leaves[key]
        if selected.calls:
            result = self.composite(selected)
        else:
            result = self.selection_cost(selected, actual)
        self.leaves[key] = result
        return result

    def actual(self, selected, arguments):
        """Return the parameter values of one call of ``selected``: its cost parameters and ``arguments``."""
        actual = {item.parameter: number(item.value) for item in selected.cost_parameters}
        if len(actual) != len(selected.cost_parameters):
            raise ValueError("duplicate selected cost parameter")
        for parameter, value in arguments:
            if parameter in actual and actual[parameter] != value:
                raise ValueError("call argument conflicts with selected cost parameter")
            actual[parameter] = value
        return actual

    def composite(self, selected):
        """Cost one call of a composite block as the sum of its children's calls (``SelectedDefinition.calls``).

        Each child is costed by ``selection_cost`` with the parameter values
        that the composite's record fixes. A parameter that it leaves open,
        such as a rotation angle that only circuit building fixes, admits
        only the child's cost rules that list it in ``unbound_parameters``.
        The child's per-call cost is multiplied by its number of calls, so
        the composite's ``calls`` count is the number of child calls, its
        depths add serially and an unknown child cost stays unknown.
        """
        total = self.zero_costs
        for call in selected.calls:
            child = call.definition
            actual = self.actual(child, ((item.parameter, number(item.value)) for item in call.arguments))
            free = frozenset(parameter.name for parameter in child.signature.parameters
                             if parameter.name not in actual)
            key = (child.content_id, tuple(sorted(actual.items())), free)
            self.admission.tick(1 + len(actual) + len(free))
            if key not in self.leaves:
                self.leaves[key] = self.selection_cost(child, actual, free)
            total = self.merge_cost(total, self.scale_cost(self.leaves[key], call.count))
        return total

    def selection_cost(self, selected, actual, free=frozenset()):
        """Cost one call of a block that is not composite at the parameter values ``actual``.

        ``free`` names parameters without a value at this call (``composite``).
        A cost rule applies when every parameter it does not list in
        ``unbound_parameters`` has the value that the rule fixes, so a rule
        that fixes a free parameter does not apply.
        """
        summaries, conformance = {}, {}
        for law in selected.resource_laws:
            self.admission.tick(1 + len(law.bindings) + len(law.unbound_parameters) + len(actual))
            fixed = {b.parameter: number(b.value) for b in law.bindings}
            covered = set(law.unbound_parameters)
            if (law.basis != self.context.basis or law.controlled != selected.controlled
                    or law.adjoint != selected.adjoint or law.precision != self.context.precision
                    or law.synthesis != self.context.synthesis
                    or not covered <= actual.keys() | free
                    or fixed != {key: value for key, value in actual.items() if key not in covered}):
                continue
            if law.metric not in GATES and law.metric != "classical_work":
                raise ValueError("selected per-call summary law must describe gates/depth or classical_work")
            if law.metric in summaries:
                raise ValueError("ambiguous applicable selected resource laws")
            conformance[law.metric] = law.interpretation
            interpretation = ("estimate" if law.evidence.kind in {"observed", "empirical_prediction", "numerical_estimate"}
                              else law.interpretation)
            summaries[law.metric] = _Value(number(law.value), interpretation,
                sources=frozenset((self.source(law.evidence),)), assumptions=frozenset(law.assumptions + (selected.cost_context,)))
        # Applicable summaries own their metrics. Kept literal facts are
        # checked once in this bounded context even when every metric has a law:
        # adding an unrelated law cannot disable conformance for a known recipe.
        result = self.primitive(selected)
        native = self.native_cx(selected, actual)
        if native is not None:
            summaries.setdefault("cx", native)
        for metric, value in summaries.items():
            recipe = result.get(metric)
            if recipe is not None and recipe.value is not None and recipe.interpretation == "exact":
                relation = conformance.get(metric, value.interpretation)
                if relation == "exact" and recipe.value != value.value:
                    raise ValueError("selected summary conflicts with exact primitive inventory")
                if relation == "upper_bound" and recipe.value > value.value:
                    raise ValueError("selected summary bound is below exact primitive inventory")
                result[metric] = _Value(recipe.value, "exact", sources=recipe.sources | value.sources,
                                       assumptions=recipe.assumptions | value.assumptions, derivation_sources=recipe.derived_from)
            else:
                result[metric] = value
        result["calls"] = _Value(1)
        from nwqlib.blocks.selection import _source
        if (selected.cost_law in (_source("direct_preparation_cx_bound"), _source("direct_preparation_controlled_cx_bound"))
                and set(actual) == {"num_qubits", "multiplicity"}
                and all(type(value) is int and value >= 0 for value in actual.values())):
            result["preparation_components"] = _Value(actual["multiplicity"], sources=frozenset((
                self.source(Evidence(kind="external_specification", source=selected.cost_law)),)),
                assumptions=frozenset((selected.cost_context, "selected native preparation component invocations, not synthesized gate count")))
        for metric in COUNTS:
            result.setdefault(metric, _Value())
        rotations = result["arbitrary_rotations"].value
        if (self.context.basis == "clifford_t" and type(rotations) in {int, float} and rotations > 0
                and (self.context.precision is None or self.context.synthesis is None)):
            for metric in ("t", "t_depth"):
                result[metric] = _unknown("arbitrary rotations require explicit precision and selected synthesis law")
        self.admission.tick(len(result))
        return result

    def merge_cost(self, left, right, *, parallel=False, branch=False):
        """Compose two per-metric cost maps: serial sum, parallel depth maximum or branch maximum."""
        # Exact empty work is the additive identity. Allocation/release changes
        # lifetimes, so its zero gate work need not rebuild every cost/evidence
        # union. Unknown costs, source-bearing zeros and branch bounds do not
        # enter this identity path.
        if not branch:
            if right is self.zero_costs:
                return left
            if left is self.zero_costs:
                return right
        result = {}
        for metric in COUNTS:
            op = "max" if branch or parallel and metric in DEPTHS else "add"
            a, b = left[metric], right[metric]
            # As for peaks, a count equal and exact on both arms of a branch stays exact.
            invariant = branch and a.value == b.value and a.interpretation == b.interpretation == "exact"
            result[metric] = self.combine(a, b, op, bound=branch and not invariant)
        return result

    def scale_cost(self, costs, multiplicity, *, bound=False, assumption=None):
        """Multiply every metric by a count without unrolling the body it repeats."""
        factor = _Value(multiplicity, "upper_bound" if bound else "exact",
                        assumptions=frozenset((assumption,)) if assumption else frozenset())
        return {metric: self.combine(value, factor, "multiply") for metric, value in costs.items()}

    def update_live(self, live, wire, bindings, direction):
        """Update a width aggregate without copying the wire state that Program admission checked.

        Program admission already verifies exact wire membership and branch lifetimes.
        Numeric widths add/remove directly. An unresolved width is a formal
        expression with a multiplicity, so release needs no symbolic subtraction
        or cancellation of evidence. Register widths carry no external sources.
        """
        register = self.admission.registers[wire]
        width = self.scalar(register.width, bindings)
        groups = dict(live)
        key = (register.role, register.location)
        numeric, terms = groups.get(key, (0, ()))
        symbols = dict(terms)
        self.admission.tick(1 + len(groups) + len(symbols))
        if isinstance(width, str):
            multiplicity = self.admission.bounded(symbols.get(width, 0) + direction)
            if multiplicity < 0:
                raise ValueError("admitted release has no matching symbolic width")
            if multiplicity:
                symbols[width] = multiplicity
            else:
                symbols.pop(width)
        else:
            numeric = self.admission.bounded(numeric + direction * width)
            if numeric < 0:
                raise ValueError("admitted release exceeds the live width")
        if numeric or symbols:
            groups[key] = (numeric, tuple(sorted(symbols.items())))
        else:
            groups.pop(key, None)
        return tuple(sorted(groups.items()))

    def live_required(self, live):
        """Return the resolved live width per location.

        A register of unresolved width holds a nonnegative number of qubits,
        so the sum of the resolved widths is a lower bound on the width that
        is live at once.
        """
        held = {}
        for (_, location), (numeric, _) in live:
            self.admission.tick()
            if numeric:
                held[location] = held.get(location, 0) + numeric
        return held

    def raise_required(self, required, other):
        """Return the per-location larger of two required widths.

        Both hold on every path when both come from parts that every path runs.
        """
        if not other:
            return required
        result = dict(required)
        for location, item in other.items():
            self.admission.tick()
            result[location] = max(item, result.get(location, 0))
        return result

    def quantum_snapshot(self, live):
        """Expand a live-width aggregate into located width quantities, cached per aggregate."""
        if live not in self.quantum_footprints:
            result = {}
            for (role, location), (numeric, terms) in live:
                self.admission.tick(1 + len(terms))
                width = _Value(numeric)
                for expression, multiplicity in terms:
                    width = self.combine(width, self.combine(_Value(expression), _Value(multiplicity), "multiply"))
                key = ("logical_width", location)
                result[key] = self.combine(result.get(key, _Value()), width)
                result[(role, location)] = width
                for quantum_role in ("system", "clean_ancilla", "dirty_ancilla"):
                    result.setdefault((quantum_role, location), _Value())
            self.quantum_footprints[live] = result
        return self.quantum_footprints[live]

    def snapshot(self, live, classical, bindings, workspace=()):
        """Return the current live footprint per (metric, location).

        Logical quantum width is never converted to bytes.
        """
        result = dict(self.quantum_snapshot(live))
        def add(key, value):
            result[key] = self.combine(result.get(key, _Value()), value)
        # Symbolic sums name new expressions in the order they are formed, so
        # the set of classical values is read in a fixed order.
        for name, certain in sorted(classical):
            self.admission.tick()
            value = self.admission.classical[name]
            kind = "exact" if certain else "upper_bound"
            add(("classical_registers", "host"), _Value(1, kind))
            if value.width is not None:
                add(("classical_bits", "host"), _Value(self.scalar(value.width, bindings), kind))
        for item in self.context.resident + tuple(workspace):
            self.admission.tick()
            # A declared size is not an observed allocation, so it and every peak it
            # enters are estimates (Workspace).
            purpose = "" if item.purpose == "workspace" else f"{item.purpose} "
            value = _unknown(f"{item.location}: unknown {purpose}workspace "
                f"({item.source.name}: {item.source.domain})") if item.bytes is None else _Value(
                item.bytes, "estimate", sources=frozenset((self.source(Evidence(kind="external_specification", source=item.source)),)))
            add(("memory", item.location), value)
            if item.bytes is not None:
                add(("known_memory", item.location), value)
                metric = {"input": "input_bytes", "analysis": "analysis_bytes", "io": "io_bytes",
                          "materialization": "materialization_bytes", "stored": "stored_bytes"}.get(item.purpose)
                if metric:
                    add((metric, item.location), value)
        return result

    def peaks(self, left, right, *, bound=False, assumption=None):
        """Take the per-location maximum of two footprints.

        With ``bound=True`` (exclusive branch paths) a differing entry becomes
        an upper bound. The same footprint on both sides keeps its meaning and
        takes no assumption about the paths.
        """
        self.admission.tick(len(left) + len(right))
        result = {}
        # A fixed order names the new symbolic maxima the same way in every
        # process, whatever its string hash seed.
        for key in sorted(left.keys() | right.keys()):
            a, b = left.get(key, _Value()), right.get(key, _Value())
            invariant = _same_footprint(a, b)
            value = self.combine(a, b, "max", bound=bound and not invariant)
            if assumption and not invariant:
                value = replace(value, assumptions=value.assumptions | {assumption})
            result[key] = value
        return result

    def batch_peaks(self, peaks, bindings):
        """Mark each peak that differs from the resident footprint as requiring a serial schedule.

        Per-job reuse of space holds only under a serial schedule. A peak
        that is the resident footprint stays unmarked.
        """
        resident = self.snapshot((), frozenset(), bindings)
        result = {}
        for key, value in peaks.items():
            self.admission.tick()
            result[key] = value if _same_footprint(value, resident.get(key, _Value())) else replace(value, requires_serial=True)
        return result

    def call_workspace(self, call, selected=None):
        """Return a call's declared per-invocation workspace, or one unknown entry if none is declared.

        ``selected`` is the definition called, the call's own selection by
        default or a child of a composite block. A child without quantum
        ports, such as a global phase, is placed like a call without ports.
        """
        selected = self.selected[call.signature] if selected is None else selected
        from .records import Workspace
        workspace = selected.workspace
        # Absence of a memory declaration cannot certify zero native workspace.
        if not workspace:
            location = (self.admission.registers[call.ports[0].wire].location
                        if call.ports and selected.signature.quantum else "host")
            workspace = (Workspace(location=location, purpose="workspace", bytes=None, source=selected.implementation),)
        return workspace

    def define_classical(self, classical, outputs):
        """Return the (name, certain) pair set with ``outputs`` added as certainly defined."""
        self.admission.tick(len(classical) + len(outputs))
        values = dict(classical)
        values.update(dict.fromkeys(outputs, True))
        return frozenset(values.items())

    def join_classical(self, left, right):
        """Join the classical values of two paths, keeping possibly live and certainly defined values.

        A value defined on either path stays in the set, so its storage
        counts in the peak. It is certain only when both paths define it
        with certainty.
        """
        self.admission.tick(len(left) + len(right))
        a, b = dict(left), dict(right)
        return frozenset((name, a.get(name, False) and b.get(name, False)) for name in a.keys() | b.keys())

    def visit(self, name, bindings, live=(), classical=frozenset()):
        """Fold one node in one context.

        Args:
            name: Definition ID of the node.
            bindings: Parameter values in effect. Unbound parameters stay symbolic.
            live: Running quantum width per (role, location), as kept by update_live.
            classical: Pairs (name, certain) of defined classical values. ``certain``
                is False for a value that exists on only some paths, which
                still occupies storage in the peak.

        Returns:
            ``(costs, peaks, live, classical, required)``: per-metric work of
            the node, per-(metric, location) maximum footprint while it runs,
            the footprint and classical values it leaves behind, and the
            required width per location.

        Each MeasurementBatch setting starts with fresh wires and classical
        scope. This says nothing about statistical independence. Summed
        depth bounds the serial workload, and a peak that reuses space
        across settings requires a serial schedule. ``counts`` adds shots.
        ``pauli_expectation``, ``probabilities`` and ``trajectory`` add exact
        evaluations. ``estimated_observable`` leaves shots unknown because
        the provider chooses them. A known kind proves the other count
        zero even when repetitions are unknown.

        The required width of a location is a number L of qubits such
        that every execution path of the node runs a circuit
        that holds at least L qubits at that location at once. Peaks are
        maxima over all paths and settings and may need a serial schedule.
        L is a lower bound over paths and holds under any schedule,
        because it describes one circuit. Its rules:

        - The resolved widths of the live registers count at entry and exit,
          and a block call adds its known extra workspace to them.
        - Sequence and Parallel take the largest requirement of their
          children, since every path runs every child. Parallel children
          need not hold their extra workspace at the same time, so it is
          not added.
        - A Branch whose condition is decided at run time takes the
          smaller requirement of its two arms, and nothing at a location
          that one arm leaves out.
        - Repeat passes its body's requirement only for a count that is
          positive by value or by a parameter's lower bound. AdaptiveLoop
          may stop before a round, so it passes none.
        - MeasurementBatch passes the largest requirement of the settings
          whose repetitions are positive by value or by a parameter's lower
          bound and whose axes have points.

        No requirement at a location does not mean that the location needs
        no qubits.
        """
        self.admission.tick(1 + len(bindings) + len(live) + len(classical))
        key = (name, tuple(sorted(bindings.items())), live, classical)
        if key in self.memo:
            return self.memo[key]
        self.evaluated += 1
        node = self.admission.nodes[name]
        costs = self.zero_costs
        peaks = self.snapshot(live, classical, bindings)
        required = self.live_required(live)
        if isinstance(node, Sequence):
            for child in node.children:
                part, child_peaks, live, classical, child_required = self.visit(child, bindings, live, classical)
                costs = self.merge_cost(costs, part)
                peaks = self.peaks(peaks, child_peaks)
                required = self.raise_required(required, child_required)
        elif isinstance(node, Parallel):
            workspace = []
            extra_qubits = {}
            for child in node.children:
                part, child_peaks, _, _, child_required = self.visit(child, bindings, live, classical)
                costs = self.merge_cost(costs, part, parallel=True)
                peaks = self.peaks(peaks, child_peaks)
                required = self.raise_required(required, child_required)
                workspace.extend(self.call_workspace(self.admission.nodes[child]))
                call = self.admission.nodes[child]
                extra = self.selected[call.signature].semantics.workspace
                if extra != 0:
                    location = self.admission.registers[call.ports[0].wire].location if call.ports else "logical_device"
                    value = _Value(extra) if extra is not None else _unknown("unknown concurrent quantum workspace")
                    extra_qubits[location] = self.combine(extra_qubits.get(location, _Value()), value)
            peaks = self.peaks(peaks, self.snapshot(live, classical, bindings, workspace))
            baseline = self.snapshot(live, classical, bindings)
            for location, value in extra_qubits.items():
                peaks[("logical_width", location)] = self.combine(baseline.get(("logical_width", location), _Value()), value)
        elif isinstance(node, Allocate):
            live = self.update_live(live, node.wire, bindings, 1)
        elif isinstance(node, Release):
            live = self.update_live(live, node.wire, bindings, -1)
        elif isinstance(node, BlockCall):
            costs = self.leaf(node, bindings)
            selected = self.selected[node.signature]
            # A composite call reaches its children's definitions too.
            self.defined.update((self.identities[node.signature], *(call.definition.content_id
                                                                    for call in selected.calls)))
            # A composite's children run one after another, so its peak is the
            # largest of theirs. Every child runs at least once (StructuredCall.count >= 1).
            entry = required
            for definition in tuple(call.definition for call in selected.calls) or (selected,):
                call_peaks = self.snapshot(live, classical, bindings, self.call_workspace(node, definition))
                extra = definition.semantics.workspace
                if extra != 0:
                    location = self.admission.registers[node.ports[0].wire].location if node.ports else "logical_device"
                    value = _Value(extra) if extra is not None else _unknown("unknown extra quantum workspace")
                    for metric in ("logical_width", "clean_ancilla", "dirty_ancilla"):
                        key_peak = (metric, location)
                        # An unclassified known workspace cannot be called clean or dirty.
                        if metric != "logical_width":
                            value = _unknown("extra workspace clean/dirty role not declared")
                        call_peaks[key_peak] = self.combine(call_peaks.get(key_peak, _Value()), value)
                    if extra is not None:
                        width = self.admission.bounded(entry.get(location, 0) + extra)
                        required = self.raise_required(required, {location: width})
                peaks = self.peaks(peaks, call_peaks)
        elif isinstance(node, (Measure, Reset)):
            costs = dict(self.zero_costs)
            width = self.scalar(self.admission.registers[node.wire].width, bindings)
            costs["measurements" if isinstance(node, Measure) else "resets"] = _Value(width)
            depth = 1
            if isinstance(node, Reset) and not self.admission.positive_parameter_count(self.admission.registers[node.wire].width):
                depth = self.arithmetic("min", 1, width)
            costs["logical_depth"] = _Value(depth)
            if isinstance(node, Measure):
                classical = self.define_classical(classical, (node.result,))
        elif isinstance(node, ClassicalStage):
            costs = dict(self.zero_costs)
            classical = self.define_classical(classical, node.outputs)
            kernel = self.kernels.get(node.kernel)
            if kernel is None:
                costs["classical_work"] = _unknown(f"{node.implementation.name}: classical work law unavailable")
                peaks[("memory", "host")] = _unknown("classical stage extra workspace is not declared")
            else:
                self.defined.add(kernel.content_id)
                applicable = tuple(law for law in kernel.resource_laws
                    if law.basis == self.context.basis and law.precision == self.context.precision
                    and law.synthesis == self.context.synthesis)
                if len(applicable) > 1:
                    raise ValueError("ambiguous applicable selected host work laws")
                if applicable:
                    law = applicable[0]
                    interpretation = ("estimate" if law.evidence.kind in {"observed", "empirical_prediction", "numerical_estimate"}
                                      else law.interpretation)
                    costs["classical_work"] = _Value(number(law.value), interpretation,
                        sources=frozenset((self.source(law.evidence),)), assumptions=frozenset(law.assumptions))
                else:
                    costs["classical_work"] = _unknown("selected host work law is unavailable in this resource context "
                        f"({kernel.implementation.name}: {kernel.implementation.domain})")
                if kernel.workspace:
                    peaks = self.peaks(peaks, self.snapshot(live, classical, bindings, kernel.workspace))
                else:
                    peaks[("memory", "host")] = _unknown("selected host native workspace is unavailable")
        elif isinstance(node, CoherentRegion):
            costs, peaks, live, classical, body_required = self.visit(node.body, bindings, live, classical)
            required = self.raise_required(required, body_required)
        elif isinstance(node, Branch):
            self.unique_conditional = True
            ca, pa, la, va, ra = self.visit(node.when_true, bindings, live, classical)
            cb, pb, lb, vb, rb = self.visit(node.when_false, bindings, live, classical)
            costs = self.merge_cost(ca, cb, branch=True)
            # Scaling by an exact one keeps every value and attaches the branch
            # assumption to each metric.
            costs = self.scale_cost(costs, 1, assumption=f"branch {node.condition}: maximum over both paths; no probability model")
            peaks = self.peaks(pa, pb, bound=True,
                               assumption=f"branch {node.condition}: maximum over exclusive paths; no probability model")
            if la != lb:
                raise ValueError("admitted branch paths disagree on live footprint")
            live, classical = la, self.join_classical(va, vb)
            # Every path runs one arm, so only the smaller requirement of the two holds on every path.
            arms = {}
            for location in ra.keys() & rb.keys():
                self.admission.tick()
                arms[location] = min(ra[location], rb[location])
            required = self.raise_required(required, arms)
        elif isinstance(node, (Repeat, AdaptiveLoop)):
            count = self.scalar(node.count if isinstance(node, Repeat) else node.max_rounds, bindings)
            if isinstance(node, AdaptiveLoop) or isinstance(count, str):
                self.unique_conditional = True
            if count != 0:
                part, child_peaks, end_live, end_classical, body_required = self.visit(node.body, bindings, live, classical)
                if isinstance(node, AdaptiveLoop):
                    end_classical = self.define_classical(end_classical, node.policy.outputs)
                    classical = self.join_classical(classical, end_classical)
                    if node.resource_envelope is None:
                        costs = {metric: _unknown("history-dependent adaptive costs require a per-round envelope") for metric in COUNTS}
                    else:
                        costs = self.scale_cost(part, count, bound=True, assumption=node.resource_envelope)
                    costs["adaptive_rounds"] = _Value(count, "upper_bound")
                    costs["classical_work"] = _unknown("adaptive policy work is not covered by the body envelope")
                    # Multiplying by one with bound=True keeps each peak value
                    # and marks it an upper bound, because a round may not run.
                    child_peaks = {key: self.combine(value, _Value(1), "multiply", bound=True)
                                   if node.resource_envelope is not None else _unknown("adaptive peak requires a history envelope")
                                   for key, value in child_peaks.items()}
                else:
                    costs = self.scale_cost(part, count)
                    positive = type(count) is int and count > 0 or self.admission.positive_parameter_count(node.count)
                    classical = end_classical if positive else self.join_classical(classical, end_classical)
                    live = end_live
                    if positive:
                        required = self.raise_required(required, body_required)
                    else:
                        child_peaks = {key: self.combine(value, _Value(1), "multiply", bound=True)
                                       for key, value in child_peaks.items()}
                peaks = self.peaks(peaks, child_peaks)
                if isinstance(node, AdaptiveLoop):
                    peaks[("memory", "host")] = _unknown("adaptive policy extra workspace is not declared")
        elif isinstance(node, MeasurementBatch):
            costs = dict(self.zero_costs)
            # costs and peaks are local, memoized workload facts, and independent
            # bodies export no lifetime. The terminal-point union, reachability
            # flags and root populations below are operation-wide inventories,
            # recorded on the first visit to this admitted context, not copied into
            # each value.
            terminal = not self.admission.contains_batch[node.body]
            if not terminal and node.axes:
                self.unique_unavailable.add("distinct terminal-point union across a nonterminal compact axis is unsupported")
            # Grid points per setting: the product over axes of
            # ceil((stop - start) / step), the size of range(start, stop, step).
            axis_count = 1
            for axis in node.axes:
                axis_count = self.arithmetic("multiply", axis_count, -(-(axis.stop - axis.start) // axis.step))
            for setting in node.settings:
                point = dict(bindings)
                point.update({item.parameter: number(item.value) for item in setting.bindings})
                for axis in node.axes:
                    point.pop(axis.parameter, None)
                repetitions = None if node.repetitions is None else self.scalar(node.repetitions, point)
                factor = (_unknown("axis-dependent repetition sum is outside the supported scalar-law subset")
                          if node.axes and isinstance(repetitions, str) else
                          _unknown("repetitions per setting unavailable") if repetitions is None else _Value(repetitions))
                if name == self.program.root:
                    self.root_populations["root_setting_declarations"] = self.combine(
                        self.root_populations.get("root_setting_declarations", _Value()), _Value(axis_count))
                    self.root_populations["root_repetitions"] = self.combine(
                        self.root_populations.get("root_repetitions", _Value()), self.combine(factor, _Value(axis_count), "multiply"))
                if terminal:
                    self.admission.tick(1 + len(point))
                    point_key = (name, setting.content_id, tuple(sorted(point.items())))
                    self.terminal_points[point_key] = axis_count
                elif repetitions is None or isinstance(repetitions, str):
                    self.unique_conditional = True
                if repetitions == 0:
                    if terminal:
                        costs["settings"] = self.combine(costs["settings"], _Value(axis_count))
                    continue
                part, child_peaks, _, _, body_required = self.visit(node.body, point)
                if node.axes:
                    # Parameter-dependent range sums are not n*f(one selected point).
                    part = {metric: (_unknown("axis-dependent aggregate is outside the supported scalar-law subset")
                                     if isinstance(value.value, str) else value) for metric, value in part.items()}
                    child_peaks = {key: (_unknown("axis-dependent peak is outside the supported scalar-law subset")
                                        if isinstance(value.value, str) else value) for key, value in child_peaks.items()}
                positive_repetitions = (type(repetitions) is int and repetitions > 0
                                  or node.repetitions is not None and self.admission.positive_parameter_count(node.repetitions))
                if not positive_repetitions:
                    child_peaks = {key: self.combine(value, _Value(1), "multiply", bound=True)
                                       for key, value in child_peaks.items()}
                elif axis_count > 0:
                    # The resolved widths of the body hold at every axis point, before the
                    # serial condition below, which concerns reuse across executions.
                    required = self.raise_required(required, body_required)
                if not (len(node.settings) == 1 and axis_count == 1 and repetitions == 1):
                    child_peaks = self.batch_peaks(child_peaks, point)
                scaled = {metric: self.combine(value, factor, "multiply") for metric, value in part.items()}
                scaled = self.scale_cost(scaled, axis_count)
                for metric in DEPTHS:
                    scaled[metric] = self.combine(scaled[metric], _Value(1, "upper_bound",
                        assumptions=frozenset(("serial envelope across independent repetitions/settings; cross-job concurrency unspecified",))), "multiply")
                if terminal:
                    scaled["settings"] = _Value(axis_count)
                    acquisitions = self.combine(factor, _Value(axis_count), "multiply")
                    if node.observation_kind is None:
                        allocation = _unknown("terminal observation_kind unavailable")
                        acquisitions = self.combine(acquisitions, allocation, "multiply")
                        scaled["shots"] = scaled["exact_evaluations"] = acquisitions
                    else:
                        scaled["shots"] = scaled["exact_evaluations"] = _Value()
                        if node.observation_kind == "estimated_observable":
                            scaled["shots"] = self.combine(acquisitions,
                                _unknown("provider-managed sampling cost is unavailable"), "multiply")
                        else:
                            # A nonempty trajectory uses one exact evaluation.
                            # An empty observation request declares no experiment.
                            metric = "shots" if node.observation_kind == "counts" else "exact_evaluations"
                            scaled[metric] = acquisitions
                        # The kind excludes the opposite population independently
                        # of body-cost uncertainty and outer repetitions.
                costs = self.merge_cost(costs, scaled)
                peaks = self.peaks(peaks, child_peaks)
        else:
            raise ValueError(f"unsupported resource node: {node.kind}")
        peaks = self.peaks(peaks, self.snapshot(live, classical, bindings))
        required = self.raise_required(required, self.live_required(live))
        # The result holds five existing values that are not changed later.
        # Arithmetic, footprint updates and dictionary construction are counted
        # where they happen, and holding their references copies no child field
        # again. A definition that the traversal visits at most once is never
        # looked up again, so its result is not kept.
        self.admission.tick(5)
        result = (costs, peaks, live, frozenset(classical), required)
        if name not in self.once:
            self.memo[key] = result
        return result

    def quantity(self, metric, value, *, location=None, population="dynamic workload"):
        """Return one partial cost as a ResourceQuantity with its derived evidence kind.

        The evidence kind is the weakest among the sources that determined the
        value: any observed or empirically predicted input makes the result an
        empirical prediction, then numerical estimate, user assertion, external
        specification and certified bound follow in that order, and a value
        derived only from exact gate decompositions is a proved relation. An unknown value
        becomes an unavailable Fact carrying its reasons. A peak that needs a
        serial schedule is conditional unless the context declares one, and
        outside a query catalog it is a peak of the whole workload. A catalog
        peak keeps the catalog population, because the catalog's templates
        are not the whole workload of a run.
        """
        self.admission.tick(1 + len(value.sources) + len(value.derived_from) + len(value.assumptions) + len(value.reasons))
        unit = Unit(symbol="byte", dimension="bytes") if metric.endswith("bytes") or metric in {"memory", "known_memory"} else Unit(symbol="count", dimension="count")
        required_schedule = "serial_acquisitions" if value.requires_serial else None
        assumptions = value.assumptions
        if required_schedule is not None:
            if self.catalog is None:
                population = "whole-workload peak under serial independent acquisitions"
            assumptions = assumptions | {"independent acquisitions share workspace only under the required serial schedule"}
        args = dict(quantity=metric, unit=unit, scope=Scope(domain=population),
                    assumptions=tuple(sorted(assumptions)))
        if value.value is None:
            fact = Fact(**args, availability="unknown",
                               reason="; ".join(sorted(value.reasons)) or "unavailable cost law")
            interpretation = "unavailable"
        else:
            interpretation = value.interpretation
            # An estimate is already the weakest meaning. Its schedule stays in required_schedule.
            if (required_schedule is not None and self.context.batch_schedule == "unspecified"
                    and interpretation != "estimate"):
                interpretation = "conditional"
            # Only authoritative inputs determine the derived evidence kind.
            # Observed data used in the value keep it a prediction even when
            # another summand is asserted. Ancillary conformance is kept in
            # sources but cannot downgrade an independently known literal.
            kinds = {self.evidence[identity].kind for identity in value.derived_from}
            if kinds & {"observed", "empirical_prediction"}:
                kind = "empirical_prediction"
            elif "numerical_estimate" in kinds:
                kind = "numerical_estimate"
            else:
                kind = next((kind for kind in ("user_assertion", "external_specification", "certified_bound")
                             if kind in kinds), "proved_relation")
            evidence = Evidence(kind=kind, source=FOLD_SOURCE)
            if isinstance(value.value, str):
                fact = Fact(**args, availability="symbolic", symbol=Symbol(name=value.value, reference=FOLD_SOURCE), evidence=evidence)
            else:
                scalar = Rational(numerator=value.value, denominator=1) if type(value.value) is int else Float64(value=value.value)
                fact = Fact(**args, availability="concrete", value=scalar, evidence=evidence)
        return ResourceQuantity(metric=metric, fact=fact, population=population,
            basis=self.context.basis, interpretation=interpretation, location=location,
            sources=tuple(sorted(value.sources)),
            derivation_sources=tuple(sorted(value.derived_from)), required_schedule=required_schedule)

    def catalog_zeros(self):
        """Return, as exact zeros, the counts to which no query of a query catalog can contribute.

        The proof reads the declared definitions (``admission.nodes``), not
        the nodes that the walk from the root reaches. A batch query selects
        a subset of the declared IDs (``ir.selection.select_experiment``).
        Its root batch is a copy with restricted settings, cleared axes and
        a reset ``parent_id``, and every selected ID keeps its kind,
        children, observation kind and repetitions, so each selected batch
        keeps its terminal status (``admission.contains_batch``). A direct
        classical host query keeps the declared definitions unchanged except
        for its bindings. A batch under a zero-count ``Repeat`` or
        ``AdaptiveLoop`` that the root never runs therefore stays in the
        proof.

        A count is zero for every query bound from the catalog's templates,
        and so for any run, only when each declared contribution to it is
        identically zero. With no declared block call, measurement, reset or
        measurement batch, every quantum count of ``_QUANTUM_COUNTS`` is
        zero, and classical work is not among them. When the declared
        terminal batches are nonempty and all have exact-statistic kinds,
        shots are zero. When they are nonempty and all have ``counts``,
        exact evaluations are zero. An undeclared kind, provider-managed
        sampling (``estimated_observable``), a mix of sampled and exact
        kinds, or quantum nodes without a declared terminal batch give no
        zero. A declaration that no experiment selects may prevent a zero
        proof but never produces a false zero. A folded zero of a template
        is never kept, because a count such as the Clifford count can change
        with the angles that a query binds. The one pass over the declared
        definitions is charged before it runs.
        """
        nodes = self.admission.nodes
        self.admission.tick(len(nodes))
        quantum, kinds = False, set()
        for node in nodes.values():
            quantum = quantum or node.kind in _QUANTUM_NODES
            if isinstance(node, MeasurementBatch) and not self.admission.contains_batch[node.body]:
                kinds.add(node.observation_kind)
        if not quantum:
            zero = _Value(0, assumptions=frozenset((
                "the Program declares no quantum operation or measurement batch",)))
            return dict.fromkeys(_QUANTUM_COUNTS, zero)
        if kinds and not kinds & {"counts", "estimated_observable", None}:
            return {"shots": _Value(0, assumptions=frozenset((
                "every terminal measurement batch that the Program declares returns exact statistics",)))}
        if kinds == {"counts"}:
            return {"exact_evaluations": _Value(0, assumptions=frozenset((
                "every terminal measurement batch that the Program declares samples counts",)))}
        return {}

    def run(self):
        """Fold the root once and return the WorkloadEstimate.

        It holds the workload totals, the live-memory peaks and the
        construction work of the reached definitions. For a query catalog
        (``catalog``) the totals of the templates are not the totals of the
        queries a run binds from them. Each count is then the zero of
        ``catalog_zeros``, the literal root declaration of a root batch, or
        unavailable with the catalog's reason, and the construction work is
        unavailable with that reason. Each peak keeps its value, evidence and
        schedule condition as a declared footprint of the catalog.
        """
        bindings = {item.parameter: number(item.value) for item in self.program.bindings}
        costs, peaks, _, _, required = self.visit(self.program.root, bindings)
        costs = dict(costs)
        costs["expected_operations"] = _unknown("expected cost requires a probability/history model; no model was supplied")
        # Distinct terminal points and dynamic visits are different populations.
        # Unresolved control flow yields an envelope rather than an expected cost.
        unique = _Value()
        for cardinality in self.terminal_points.values():
            unique = self.combine(unique, _Value(cardinality))
        if self.unique_unavailable and self.terminal_points:
            unique = _Value(None, reasons=frozenset(self.unique_unavailable))
        elif self.unique_conditional and unique.value != 0:
            unique = replace(unique, interpretation="upper_bound",
                             assumptions=frozenset(("potential terminal point union over unresolved control/repetition",)))
        costs["unique_settings"] = unique
        costs.update(self.root_populations)
        # Depths add along a Sequence, even for operations on disjoint wires that can
        # run together (two H on two qubits: 2, circuit depth 1), so a nonzero depth is
        # an upper bound on the circuit's depth. A zero is exact, since depth cannot be
        # negative. Gate counts do not depend on the schedule.
        for metric in DEPTHS:
            value = costs[metric]
            if value.interpretation == "exact" and value.value not in (None, 0):
                costs[metric] = replace(value, interpretation="upper_bound", assumptions=value.assumptions | {
                    "serial schedule of the Program order; a dependency schedule can be shallower"})
        if self.catalog is not None:
            zeros = self.catalog_zeros()
            self.admission.tick(len(costs))
            costs = {metric: zeros[metric] if metric in zeros
                     else value if metric in self.root_populations else _unknown(self.catalog)
                     for metric, value in costs.items()}
        populations = {
            "shots": "terminal MeasurementBatch sampled shots",
            "exact_evaluations": "terminal MeasurementBatch exact-statistic evaluations",
            "settings": "dynamic terminal MeasurementBatch setting visits",
            "unique_settings": "distinct potentially reached terminal setting points",
            "root_setting_declarations": "Program-root MeasurementBatch setting declarations",
            "root_repetitions": "Program-root MeasurementBatch body repetitions",
            # Both count what the Program declares. A Method's controller and analysis
            # outside the Program, such as the Gaussian update of quantum RWPE between
            # its circuits, are in neither total.
            "adaptive_rounds": "declared Program AdaptiveLoop rounds; excludes a Method's controller outside the Program",
            "classical_work": "declared Program classical stages and kernels; excludes a Method's controller and analysis outside the Program",
        }
        quantities = [self.quantity(metric, value,
                       population=populations.get(metric, "workload schedule envelope" if metric in DEPTHS and value.interpretation == "upper_bound" else "dynamic workload"))
                      for metric, value in costs.items()]
        footprint = "simultaneous live footprint" if self.catalog is None else _CATALOG_FOOTPRINT
        for (metric, location), value in sorted(peaks.items()):
            quantities.append(self.quantity(metric, value, location=location, population=footprint))
            if metric != "logical_width":
                continue
            # Each path reaches at least q simultaneous qubits in one circuit (visit).
            # A dense complex128 vector has 2**q amplitudes of 16 bytes each.
            # A query catalog can skip all of its templates.
            q = required.get(location) if self.catalog is None else None
            if q is None:
                body = _unknown("no positive circuit width established on every path")
            else:
                size = storable_power(16, q)
                body = (_Value(size, "lower_bound") if size is not None else
                        _unknown(f"16 * 2**{q} bytes exceeds the integer range of a saved record"))
            quantities.append(self.quantity("statevector_bytes", body, location=location,
                              population="one dense complex128 state vector, excluding workspace"))
        if self.catalog is not None:
            work = _unknown(self.catalog)
        else:
            work, counted = _Value(), set()
            for selected in self.construction.selections:
                if self.identities[selected.signature.name] in self.defined:
                    # A composite's children are definitions of their own, each
                    # counted once with the construction's other definitions.
                    for definition in (selected, *(call.definition for call in selected.calls)):
                        if definition.content_id in counted:
                            continue
                        counted.add(definition.content_id)
                        work = self.combine(work, _Value(definition.construction_work, "upper_bound")
                                            if definition.construction_work is not None
                                            else _unknown("selected native definition construction work unavailable"))
            for kernel in self.construction.kernels:
                if kernel.content_id in self.defined:
                    work = self.combine(work, _Value(kernel.construction_work, "upper_bound"))
        quantities.append(self.quantity("construction_work", work, population="potential unique selected definitions and host bindings; excludes dynamic replay and numerical host execution"))
        self.admission.tick(len(self.expr) + len(self.evidence) + len(quantities) + len(self.defined))
        return WorkloadEstimate(construction_id=self.construction.content_id, context=self.context,
            quantities=quantities, expressions=tuple(self.expr.values()), parameters=self.program.parameters,
            sources=tuple(self.evidence.values()), defined_selections=tuple(sorted(self.defined)),
            work_units=self.admission.steps, evaluated_contexts=self.evaluated + len(self.leaves), limits=self.program.limits,
            assumptions=self.program.premises + self.readiness.blockers + ("serial schedule of the Program order; no physical QEC/routing/factory projection",)
            + (() if self.catalog is None else (self.catalog,)))


def estimate(construction: SelectedConstruction, *, context: ResourceContext | None = None,
             memo: dict | None = None, catalog: str | None = None) -> WorkloadEstimate:
    """Estimate the resources of a planned circuit description without building or running it.

    Most callers use [`nwqlib.estimate(plan)`][nwqlib.scientist.estimate],
    which calls this function on `plan.construction`.

    The estimate walks the circuit description once per distinct context and
    keeps symbolic costs in a compact expression table. It reads no
    numerical input data, synthesizes no gates and does not unroll repeated
    parts. Its bookkeeping work is reported in
    [work units](../glossary.md#work-units) as `WorkloadEstimate.work_units`.

    The totals count what the circuit description declares. `adaptive_rounds`
    counts the rounds of its `AdaptiveLoop` nodes. `classical_work` counts its
    classical stages and kernels. A Method's iteration code and analysis
    outside the description are not counted, so a zero in either does not
    mean that the Method uses no feedback or classical computation.

    For example, quantum RWPE (random-walk phase estimation) updates its
    Gaussian state between circuits outside its description, so both
    `adaptive_rounds` and `classical_work` are exact zeros beside its
    counted circuits and shots.

    The result depends only on the construction, the context and `catalog`.
    A caller that estimates several points of one Plan can pass one `memo`
    dictionary for the duration of its operation. An equal construction,
    context and `catalog` then return the estimate already computed. The
    `memo` dictionary belongs to that caller. There is no process-wide
    cache.

    `catalog`. When `catalog` is given, the counts of the templates are not
    the totals of a Run. A count is exactly zero only when no query bound
    from the templates can contribute to it. The conditions for a zero read
    every definition that the Program declares, including one that the root
    never runs, because a query can select it. A declaration that no
    experiment selects may prevent a zero but never produces a false one.

    These counts are zero:

    - When no block call, measurement, reset or measurement batch is
      declared, the gate, depth, call, measurement, reset, setting,
      unique-setting, preparation-component, shot and exact-evaluation
      counts are zero.
    - `shots` is zero when the Program declares at least one terminal
      measurement batch and all of them return exact statistics.
    - `exact_evaluations` is zero when the Program declares at least one
      terminal measurement batch and all of them sample counts.

    Every other count and the construction work are unavailable with the
    reason that `catalog` gives, except the setting and repetition
    declarations of a root measurement batch, which keep their values.

    Each width and byte peak keeps its value, evidence and schedule
    condition. Its `population` and `fact.scope` name it a declared
    footprint of the templates at their supplied or symbolic parameter
    values, not a peak over a Run. The reason is added to `assumptions`.

    Args:
        construction (SelectedConstruction): The planned circuit description,
            `plan.construction`.
        context (ResourceContext | None): Gate basis, rotation precision,
            synthesis, resident data and batch schedule. `None`, the
            default, means `ResourceContext()`: the `"selected_logical"`
            basis, no resident data and an unspecified schedule.
        memo (dict | None): Optional dictionary owned by the caller, mapping
            `(construction.content_id, context.content_id, catalog)` to the
            estimate already computed for that triple.
        catalog (str | None): Default `None`, which estimates `construction`
            as the workload it describes. Otherwise the reason that the
            experiments of `construction` are templates of queries whose
            parameter values a Run chooses one query at a time, as
            [`Method.query_catalog_reason`][nwqlib.algorithms.protocol.Method.query_catalog_reason]
            returns it for `nwqlib.estimate(plan)`. See `catalog` above.

    Returns:
        workload (WorkloadEstimate): One quantity per metric and location.
            Every quantity has `lifecycle="planned"` and keeps its label,
            location and original evidence. A metric whose value cannot be
            determined is present as unavailable, not as zero. An example is
            a gate count that no exact gate list, registered CX bound or cost
            rule (`ResourceLaw`) of the blocks gives.

    Raises:
        ValueError: If an exact count is an integer that a saved record
            cannot hold, outside `-10**4299 < value < 10**4300`, two
            applicable cost rules of a block conflict, a block's declared
            cost rule contradicts its exact gate list, or its bookkeeping work
            would exceed the limit stated above.
    """
    context = ResourceContext() if context is None else context
    if memo is None:
        return _Fold(construction, context, catalog).run()
    key = (construction.content_id, context.content_id, catalog)
    if key not in memo:
        memo[key] = _Fold(construction, context, catalog).run()
    return memo[key]
