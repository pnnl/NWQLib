"""State inputs with their physical norm, and the Qiskit circuits that prepare them.

Each input is converted within a byte limit.
"""

from dataclasses import dataclass, field
from math import frexp, ldexp
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, model_validator

from nwqlib._numerics import _occupation_bits, normalize_state_vector_with_scale, normalize_physical_vector_with_scale
from nwqlib.core.records import StrictInteger, Basis, InputRef, Record, Real, Source, Text
from nwqlib._validation import finite_real
from nwqlib.operators.access import Count, InputManifest, _check_bytes
from nwqlib.operators.inputs import _array_input, _basis, _digest, _freeze_array, _freeze_numbers, _manifest


class PhysicalScale(Record):
    """A nonnegative norm stored as `mantissa * 2**exponent`, so that it can lie outside the float64 range.

    It holds the norm itself, not its square. Input states keep their norm
    in `StateInput.preparation.physical_scale`, and
    [Method](../glossary.md#method) records keep scale factors in it. A
    product of factors stays representable even when its float64 value
    would overflow or underflow. The fields below are read-only.

    Each scale has one representation:

    - a nonzero scale has `0.5 <= mantissa < 1`, as `math.frexp` returns
    - zero is `(0, 0)`
    - the unit norm is `(0.5, 1)`

    The values are floating-point results, not certified exact arithmetic.

    Attributes:
        mantissa: Binary mantissa, 0 or in `[0.5, 1)`.
        exponent: Power of two, 0 for a zero scale.
        evidence: Default `"floating_point_norm"`, a computed norm.
            `"composed_floating_point_recovery"` is a product of a Method's
            factors, `"supplied_unitary_contract"` is the unit norm that a
            supplied preparation circuit promises, and
            `"supplied_norm_assertion"` is a nonzero norm declared for a
            supplied preparation circuit. The last two are assumptions, not
            measured norms.

    Raises:
        ValueError: If the mantissa and exponent are not in the form above,
            `"supplied_unitary_contract"` has a scale other than `(0.5, 1)`,
            or `"supplied_norm_assertion"` has a zero scale.
    """

    mantissa: Annotated[Real, Field(ge=0, lt=1)]
    exponent: StrictInteger
    evidence: Literal["floating_point_norm", "composed_floating_point_recovery", "supplied_unitary_contract",
                      "supplied_norm_assertion"] = "floating_point_norm"

    @model_validator(mode="after")
    def _normalized(self):
        if self.evidence == "supplied_unitary_contract" and (self.mantissa, self.exponent) != (0.5, 1):
            raise ValueError("supplied unitary evidence requires the canonical unit norm")
        if self.evidence == "supplied_norm_assertion" and self.mantissa == 0:
            raise ValueError("a supplied norm assertion requires a nonzero norm")
        if self.mantissa == 0:
            if self.exponent != 0:
                raise ValueError("zero scale has exponent zero")
        elif self.mantissa < 0.5:
            raise ValueError("nonzero scale requires 0.5 <= mantissa < 1")
        return self

    def as_float(self) -> float | None:
        """Return the norm as a float, or `None` when it overflows or a nonzero norm underflows to zero."""
        try:
            value = ldexp(self.mantissa, self.exponent)
        except OverflowError:
            return None
        return None if value == 0 and self.mantissa != 0 else value

    def squared_as_float(self) -> float | None:
        """Return the squared norm as a float, or `None` when it overflows or a nonzero value underflows to zero."""
        try:
            value = ldexp(self.mantissa * self.mantissa, 2 * self.exponent)
        except OverflowError:
            return None
        return None if value == 0 and self.mantissa != 0 else value

    def apply_vector(self, vector):
        """Scale finite complex128 components, or return None if any is lost.

        When the scale is a normal binary64 number, each real and imaginary
        part is multiplied by it once, the correctly rounded exact product.
        Only a scale above one can then overflow, and only a scale below one
        can round a nonzero part to zero. Another scale uses a per-component
        binary decomposition, which avoids an underflowing mantissa product
        before the exponent can recover a representable value, with real
        mantissa/exponent scratch linear in the vector. A result at or below
        the smallest normal is rounded once from the exact product
        (`_subnormal_products`). Both routes allocate one complex output and
        neither normalizes or changes phase.
        """
        if type(vector) is not np.ndarray or vector.dtype != np.dtype("complex128") or vector.ndim != 1:
            raise ValueError("physical scaling requires a complex128 vector")
        if not np.isfinite(vector).all():
            raise ValueError("physical scaling requires finite components")
        return self._scale_finite(vector)

    def _scale_finite(self, vector):
        """Return ``apply_vector(vector)`` for a complex128 vector already checked to be finite."""
        result = np.empty_like(vector)
        if self.mantissa == 0:
            result.fill(0)
            return result
        limits = np.finfo(float)
        # mantissa * 2**exponent with mantissa in [0.5, 1) is normal exactly here.
        if limits.minexp < self.exponent <= limits.maxexp:
            factor = ldexp(self.mantissa, self.exponent)
            with np.errstate(over="ignore", under="ignore"):
                np.multiply(vector.real, factor, out=result.real)
                np.multiply(vector.imag, factor, out=result.imag)
            if self.exponent > 0:
                return result if np.isfinite(result).all() else None
            lost = np.any((result.real == 0) & (vector.real != 0)) or np.any((result.imag == 0) & (vector.imag != 0))
            return None if lost else result
        # Outside the entire binary64 exponent span no nonzero binary64 input
        # can produce a representable nonzero product. Returning early avoids
        # huge integer casts.
        if abs(self.exponent) > limits.maxexp - limits.minexp + limits.nmant + 2:
            if np.any(vector != 0):
                return None
            result.fill(0)
            return result
        for values, output in ((vector.real, result.real), (vector.imag, result.imag)):
            mantissas, exponents = np.frexp(values)
            products = mantissas * self.mantissa
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                np.ldexp(products, exponents + self.exponent, out=output)
            # ldexp rounds only a result at or below the smallest normal, the
            # second rounding of an already rounded product.
            small = np.flatnonzero((np.abs(output) <= limits.tiny) & (values != 0))
            if small.size:
                output[small] = _subnormal_products(mantissas[small], self.mantissa, products[small],
                                                    exponents[small] + self.exponent)
            if not np.isfinite(output).all() or np.any((output == 0) & (values != 0)):
                return None
        return result


def _subnormal_products(mantissas, factor, products, shifts):
    """Return the correctly rounded ``mantissas * factor * 2**shifts`` for results at most the smallest normal.

    ``products`` is ``mantissas * factor`` rounded to binary64, with both
    factors in [0.5, 1). In units of the smallest subnormal 2**-1074 the
    result is ``q = products * 2**(shifts + 1074)``, an exact binary64 value
    whose rounding to an integer is the correct one unless q is halfway
    between two integers. There the sign of the exact rounding error of
    ``products``, found by Dekker's product splitting, decides the direction.
    A q below 1/2 in magnitude rounds to zero whatever that error is.
    """
    split = 134217729.0  # 2**27 + 1
    high = split * mantissas - (split * mantissas - mantissas)
    low = mantissas - high
    factor_high = split * factor - (split * factor - factor)
    factor_low = factor - factor_high
    error = ((high * factor_high - products) + high * factor_low + low * factor_high) + low * factor_low
    units = np.ldexp(products, np.maximum(shifts + 1074, -2))
    rounded = np.rint(units)
    tie = np.abs(units - np.trunc(units)) == 0.5
    rounded[tie & (error > 0)] = np.ceil(units[tie & (error > 0)])
    rounded[tie & (error < 0)] = np.floor(units[tie & (error < 0)])
    return np.ldexp(rounded, -1074)


def compose_recovery(*factors):
    """Multiply positive recovery factors as a binary mantissa and exponent, without forming a full reciprocal or quotient.

    Each factor is a PhysicalScale, a positive finite real scalar, or a pair
    (numerator, denominator) whose operands must each be positive and finite.
    A binary mantissa/exponent pair is represented only by PhysicalScale.
    Callers pass a short list. This is scalar arithmetic, not a saved
    expression evaluator or a certified error bound.
    """
    # (0.5, 1) is the empty product 1. Each factor multiplies the mantissas
    # and adds the exponents, and frexp returns the mantissa to [0.5, 1). The
    # exponent is a Python integer, so no intermediate product overflows or
    # underflows binary64.
    mantissa, exponent = 0.5, 1
    for factor in factors:
        if isinstance(factor, PhysicalScale):
            m, e = factor.mantissa, factor.exponent
            if m == 0:
                raise ValueError("recovery factors must be strictly positive")
        else:
            numerator, denominator = factor if isinstance(factor, tuple) else (factor, 1.0)
            numerator = finite_real(numerator, "recovery numerator")
            denominator = finite_real(denominator, "recovery denominator")
            if numerator <= 0 or denominator <= 0:
                raise ValueError("recovery ratio operands must each be strictly positive")
            mn, en = frexp(numerator)
            md, ed = frexp(denominator)
            m, e = mn / md, en - ed
        mantissa, adjustment = frexp(mantissa * m)
        exponent += e + adjustment
    return PhysicalScale(mantissa=mantissa, exponent=exponent,
                         evidence="composed_floating_point_recovery")


class StatePreparationSpec(Record):
    """How a state can be prepared on qubits, recorded without building a circuit.

    `StateInput.preparation` holds it, and
    [`prepare_qiskit`][nwqlib.problems.inputs.prepare_qiskit] builds the
    circuit it describes. The circuit prepares the input divided by its
    positive norm, so a negative or complex global phase is kept. Inverse and
    control availability refer to that unitary construction. The fields
    below are read-only.

    Attributes:
        input: Reference of the state input.
        basis: The computational basis and coordinate order of the state
            input.
        physical_scale: Norm of the input as a
            [`PhysicalScale`][nwqlib.problems.inputs.PhysicalScale], or `None`
            when unknown.
        normalization: The fixed convention that the circuit prepares the
            input divided by its positive norm.
        required_ancillas: Extra qubits the construction needs, 0 for every
            built-in construction, `None` (the default) when unknown.
        inverse_available: Whether the circuit may be inverted.
        control_available: Whether the circuit may be controlled.
        implementation: The construction, or `None` when no quantum
            preparation exists: `"qiskit.direct"` (magnitude and phase
            synthesis of a vector), `"qiskit.product"` (one single-qubit
            preparation per qubit), `"qiskit.occupation"` (X gates),
            `"qiskit.supplied"` (a supplied circuit) or `"qiskit.mps_circuit"`
            (a layered matrix-product-state circuit).
        approximation: Statement of the algorithmic approximation, or `None`
            (the default) when unknown. The preparations of vector, product
            and occupation inputs make none and do not bound their
            floating-point synthesis error. A `"qiskit.mps_circuit"`
            preparation is an approximation whose circuit fidelity is not
            evaluated.
        work_law: Text form of the construction's cost.
        items: Stored items the construction reads: amplitudes, qubit
            factors, occupation bits or circuit instructions.
        payload_bytes: Logical bytes of the construction: the item bytes of
            the input, which `prepare_qiskit` checks, or the layered
            construction bound for `"qiskit.mps_circuit"`.
        work: Construction size: `q*2**q` for a direct vector, q for product
            or occupation input, the instruction count of a supplied circuit,
            or the layered construction bound for `"qiskit.mps_circuit"`.
        blocker: Why no preparation exists, or `None`.

    Raises:
        ValueError: If a specification without `implementation` lacks a
            `blocker` or claims inverse or control, or a specification with
            one has a `blocker`, a zero or missing norm, ancillas other than
            0, or unknown size fields.
    """

    input: InputRef
    basis: Basis
    physical_scale: PhysicalScale | None
    normalization: Literal["physical input; prepare input divided by positive norm"] = "physical input; prepare input divided by positive norm"
    required_ancillas: Count | None = None
    inverse_available: bool
    control_available: bool
    implementation: Literal["qiskit.direct", "qiskit.product", "qiskit.occupation", "qiskit.supplied", "qiskit.mps_circuit"] | None
    approximation: Text | None = None
    work_law: Text
    items: Count | None
    payload_bytes: Count | None
    work: Count | None
    blocker: Text | None = None

    @model_validator(mode="after")
    def _availability(self):
        if self.implementation is None:
            if self.blocker is None or self.inverse_available or self.control_available:
                raise ValueError("unavailable preparation requires a blocker and no inverse/control claim")
        elif (self.blocker is not None or self.physical_scale is None
              or self.physical_scale.mantissa == 0 or self.required_ancillas != 0
              or any(value is None for value in (self.items, self.payload_bytes, self.work))):
            raise ValueError("selected preparation requires nonzero scale and known construction limits")
        return self


@dataclass(frozen=True, eq=False, init=False, slots=True)
class StateInput:
    """A state ready to use in a Problem: its physical data, norm and preparation.

    [`state_input`][nwqlib.problems.inputs.state_input] and the `ingest_*`
    functions of `nwqlib.problems` return it. Pass it wherever a state is
    accepted, for example `LinearSystem(b=state)`.

    It keeps the physical amplitudes, unnormalized, or a compact form
    (product factors, occupation bits or a supplied circuit), together with
    the normalized direction that a preparation uses. Constructing it
    directly raises `TypeError`, and its fields cannot be replaced.

    The data methods raise `ValueError` for an object rebuilt by
    `from_record`, which holds metadata only. The fields below are
    read-only.

    Attributes:
        manifest: The [`InputManifest`][nwqlib.operators.access.InputManifest]:
            content hash, representation, dimension and checks.
        preparation: The [`StatePreparationSpec`][nwqlib.problems.inputs.StatePreparationSpec]:
            norm and how the state can be prepared on qubits.
    """

    manifest: InputManifest
    preparation: StatePreparationSpec
    _physical: object = field(repr=False)
    _direction: object = field(repr=False)
    _native: object = field(repr=False)

    def __init__(self, *args, **kwargs):
        raise TypeError("native inputs require an ingestion/declaration factory; field replacement is unsupported")

    @classmethod
    def _from_admitted(cls, manifest, preparation, physical, direction, native=None):
        instance = object.__new__(cls)
        object.__setattr__(instance, "manifest", manifest)
        object.__setattr__(instance, "preparation", preparation)
        object.__setattr__(instance, "_physical", physical)
        object.__setattr__(instance, "_direction", direction)
        object.__setattr__(instance, "_native", native)
        return instance

    @property
    def basis(self):
        """The computational [`Basis`][nwqlib.core.records.Basis]: dimension and coordinate order, qubit 0 rightmost."""
        return self.manifest.basis

    @property
    def reference(self):
        """The input's reference: content hash or declared identifier, representation and source."""
        return self.manifest.reference

    def to_record(self):
        """Return a JSON-ready description of this input object without its numerical data.

        Returns:
            record (dict): The keys `format`, `manifest` and `preparation`.
                Building it copies and normalizes no numerical data.
        """
        return dict(format="nwqlib.state_input/2",
                    manifest=self.manifest.model_dump(mode="json", exclude_computed_fields=True),
                    preparation=self.preparation.model_dump(mode="json", exclude_computed_fields=True))

    @classmethod
    def from_record(cls, record):
        """Rebuild, from a `to_record()` description, an input object that holds metadata only.

        Its data methods raise `ValueError`, and no circuit can be prepared
        from it. Saved [Results](../glossary.md#result) and
        [Runs](../glossary.md#run) restore their numerical inputs separately.

        Args:
            record (dict): A description returned by `to_record()`.

        Returns:
            handle (StateInput): The rebuilt input object, named `handle`
                here, which holds no numerical data.

        Raises:
            ValueError: If `record` is not such a description, or its
                preparation names another input or basis.
        """
        if (type(record) is not dict or set(record) != {"format", "manifest", "preparation"}
                or record["format"] != "nwqlib.state_input/2"):
            raise ValueError("unsupported state input record")
        manifest = InputManifest.model_validate(record["manifest"])
        preparation = StatePreparationSpec.model_validate(record["preparation"])
        if preparation.input != manifest.reference or preparation.basis != manifest.basis:
            raise ValueError("state preparation metadata differs from its input identity or basis")
        return cls._from_admitted(manifest, preparation, None, None)

    def _require_data(self):
        if self._physical is None and self._native is None:
            raise ValueError("state native data is unavailable; a descriptive record does not restore data access")

    def entry(self, index: int):
        """Return one physical amplitude of a vector input.

        Args:
            index (int): Coordinate index, `0 <= index < D`, where D is the
                state dimension.

        Returns:
            amplitude (complex): The stored, unnormalized amplitude.

        Raises:
            ValueError: If the input is not a vector, for example a product
                or occupation state, which is never expanded, or the index is
                outside the dimension.
        """
        self._require_data()
        if self.manifest.reference.representation != "vector" or "entries" not in self.manifest.access:
            raise ValueError("physical vector entries require an ingested vector")
        if type(index) is not int or not 0 <= index < self.manifest.basis.dimension:
            raise ValueError("entry index must lie in the state dimension")
        return complex(self._physical[index])

    def physical_vector(self):
        """Return the stored physical amplitudes of a vector input, unnormalized and read-only.

        Returns:
            vector (numpy.ndarray): The float64 or complex128 amplitudes.

        Raises:
            ValueError: If the input is not a vector. A product or
                occupation state is never expanded.
        """
        self._require_data()
        if self.manifest.reference.representation != "vector" or "entries" not in self.manifest.access:
            raise ValueError("physical vector access requires an ingested vector")
        return self._physical


def _spec(manifest, scale, implementation, *, items, payload_bytes, work, law, blocker=None):
    zero = scale.mantissa == 0
    blocker = "zero physical input is not quantum-preparable" if zero else blocker
    unavailable = blocker is not None
    return StatePreparationSpec(
        input=manifest.reference, basis=manifest.basis, physical_scale=scale,
        inverse_available=not unavailable, control_available=not unavailable,
        implementation=None if unavailable else implementation,
        required_ancillas=None if unavailable else 0,
        approximation=None if unavailable else "no algorithmic approximation; floating synthesis roundoff not bounded",
        work_law=law, items=items, payload_bytes=payload_bytes, work=work,
        blocker=blocker,
    )


def ingest_vector(vector, *, max_bytes=None) -> StateInput:
    """Return a StateInput for a physical state vector, kept unnormalized.

    Integer and real data become float64 and complex data complex128. A
    nonzero vector is normalized once, by a numerically stable BLAS norm, and
    both the physical amplitudes and the normalized direction are kept
    (O(D) storage for a vector of length D). The norm is
    `preparation.physical_scale`. Saving the metadata and preparing a
    circuit normalize nothing again.

    A zero vector is accepted but has no quantum preparation. A quantum
    preparation needs a power-of-two dimension of at least 2. A vector of
    another length keeps its length, and a
    [Method](../glossary.md#method) that supports it handles any padding.

    Args:
        vector (numpy.ndarray | list | tuple): One-dimensional real or
            complex numbers, finite and nonempty.
        max_bytes (int | None): Limit on the bytes of the stored amplitudes and
            direction. Default `None`, the physical memory of this computer.

    Returns:
        state (StateInput): Its `preparation.implementation` is
            `"qiskit.direct"`, or `None` for a zero vector or an unsupported
            dimension, with the reason in `preparation.blocker`.

    Raises:
        TypeError: If `vector` is another type or holds booleans, objects
            or strings.
        ValueError: If `vector` is empty, not one-dimensional or not finite,
            or exceeds `max_bytes`.
    """
    vector = _array_input(vector, ndim=1, max_bytes=max_bytes, extra_bytes_per_item=16)
    dimension = vector.size
    if dimension < 1:
        raise ValueError("physical state dimension must be positive")
    physical = _freeze_numbers(vector, max_bytes)
    if not np.isfinite(physical).all():
        raise ValueError("state amplitudes must be finite")
    if np.any(physical != 0):
        direction, _, norm_scale = normalize_physical_vector_with_scale(physical)
        direction = _freeze_array(direction)
    else:
        direction, norm_scale = None, (0.0, 0)
    scale = PhysicalScale(mantissa=norm_scale[0], exponent=norm_scale[1])
    manifest = _manifest("vector", dimension, physical.shape, str(physical.dtype),
                         physical.nbytes + (0 if direction is None else direction.nbytes),
                         _digest("vector", physical.shape, (physical,)),
                         ("entries",),
                         ("finite", "physical norm computed"), "O(D) admission; two O(D) native payloads")
    spec = _spec(manifest, scale, "qiskit.direct", items=dimension, payload_bytes=dimension * 16,
                 blocker=("no selected zero-qubit quantum preparation" if dimension == 1 else
                          "dimension is not a power of two; no selected quantum preparation"
                          if dimension & (dimension - 1) else None),
                 work=(dimension.bit_length() - 1) * dimension,
                 law="direct magnitude/phase synthesis O(q*2**q) work, O(2**q) live numerical storage")
    return StateInput._from_admitted(manifest, spec, physical, direction)


def ingest_product(amplitudes, *, max_bytes=None) -> StateInput:
    """Return a StateInput for a product state given as one pair of amplitudes per qubit.

    Row j of the `(q, 2)` array belongs to qubit j, so the state is
    `row_{q-1} ⊗ ... ⊗ row_0`. Factors need not have unit norm, and their
    complex and global phases are kept.

    Each row is normalized separately, and the norm is the product of the
    row norms. No `2**q` vector is formed. A row of zeros gives a zero
    state, which has no quantum preparation.

    Args:
        amplitudes (numpy.ndarray | list | tuple): Real or complex array of
            shape `(q, 2)` with `q >= 1`.
        max_bytes (int | None): Byte limit. Default `None`, the physical
            memory of this computer.

    Returns:
        state (StateInput): Its preparation is `"qiskit.product"`, one
            single-qubit preparation per qubit.

    Raises:
        TypeError: If `amplitudes` is another type or holds non-numbers.
        ValueError: If the shape is not `(q, 2)`, a value is not finite, or
            the data exceed `max_bytes`.
    """
    amplitudes = _array_input(amplitudes, ndim=2, max_bytes=max_bytes, extra_bytes_per_item=16)
    if amplitudes.shape[0] < 1 or amplitudes.shape[1] != 2:
        raise ValueError("product amplitudes must have shape (positive qubits, 2)")
    physical = _freeze_numbers(amplitudes, max_bytes)
    if not np.isfinite(physical).all():
        raise ValueError("product amplitudes must be finite")
    if np.any(np.all(physical == 0, axis=1)):
        direction, mantissa, exponent = None, 0.0, 0
    else:
        direction = np.empty(physical.shape, dtype=complex)
        mantissa, exponent = 0.5, 1
        for qubit, pair in enumerate(physical):
            direction[qubit], _, (local_mantissa, local_exponent) = normalize_state_vector_with_scale(pair)
            mantissa, adjustment = frexp(mantissa * local_mantissa)
            exponent += local_exponent + adjustment
        direction = _freeze_array(direction)
    scale = PhysicalScale(mantissa=mantissa, exponent=exponent)
    qubits = physical.shape[0]
    manifest = _manifest("product", 1 << qubits, physical.shape, str(physical.dtype),
                         physical.nbytes + (0 if direction is None else direction.nbytes),
                         _digest("product", physical.shape, (physical,)),
                         (),
                         ("finite", "physical norm computed"), "O(q) ingestion, storage and single-qubit synthesis")
    spec = _spec(manifest, scale, "qiskit.product", items=qubits, payload_bytes=qubits * 32,
                 work=qubits, law="q single-qubit preparations; O(q) work/storage; no full state")
    return StateInput._from_admitted(manifest, spec, physical, direction)


def ingest_occupation(occupations, *, num_qubits: int, max_bytes=None) -> StateInput:
    """Return a StateInput for a computational basis state given as one bit per qubit, qubit 0 first.

    The string `"10"` means qubit 0 is 1 and qubit 1 is 0: computational
    index 1, printed as the ket `|01>`. The width and the exact 0 or 1 values
    are checked before any circuit is built. No electron number, spin or
    symmetry sector is inferred from the bits.

    Args:
        occupations (str | list | tuple): Exactly `num_qubits` bits, 0 or 1.
        num_qubits (int): Positive number of qubits q.
        max_bytes (int | None): Byte limit. Default `None`, the physical
            memory of this computer.

    Returns:
        state (StateInput): Its preparation is `"qiskit.occupation"`, at
            most q X gates.

    Raises:
        ValueError: If `num_qubits` is not a positive integer, the length
            differs, a value is not 0 or 1, or the bits exceed `max_bytes`.
    """
    if type(num_qubits) is not int or num_qubits < 1:
        raise ValueError("num_qubits must be a positive integer")
    # One uint8 per occupation bit, plus two dimension-integer slots as in
    # ingest_periodic_stencil. The dimension 2**q has q + 1 bits, that is
    # (q + 8) // 8 bytes. The factor two has no recorded derivation.
    _check_bytes(num_qubits + 2 * ((num_qubits + 8) // 8), max_bytes, "occupation input")
    if type(occupations) not in (str, tuple, list) or len(occupations) != num_qubits:
        raise ValueError("occupation input must be a sized bit sequence matching num_qubits")
    bits = _occupation_bits(occupations, "occupations")
    physical = _freeze_array(np.asarray(bits, dtype=np.uint8))
    manifest = _manifest("occupation", 1 << num_qubits, physical.shape, "uint8", physical.nbytes,
                         _digest("occupation", physical.shape, (physical,)), (),
                         ("exact bits and width",), "O(q) ingestion and X-gate synthesis; no full state")
    spec = _spec(manifest, PhysicalScale(mantissa=0.5, exponent=1), "qiskit.occupation",
                 items=num_qubits, payload_bytes=num_qubits, work=num_qubits,
                 law="at most q X gates; O(q) work/storage; no full state")
    return StateInput._from_admitted(manifest, spec, physical, None)


def bind_preparation_circuit(circuit, *, reference: InputRef, basis: Basis, norm=None, phase=0.0,
                             max_bytes=None) -> StateInput:
    """Return a StateInput for the physical state `norm * exp(i*phase) * U|0...0>` of a Qiskit circuit, under an identifier you choose.

    NWQLib computes no content hash of circuit data, so `reference` is a
    declared identifier. Pass one reference only for inputs you know are the
    same physical state, including its norm and phase.

    The call copies the circuit data, adds `phase` to the global phase of
    the copy, and checks that it has a supported unitary structure. It does
    not simulate or synthesize the circuit, measure a norm or expose
    amplitudes.

    The magnitude goes into the preparation's `physical_scale` and the phase
    into the circuit, so a controlled preparation turns the phase into the
    correct relative phase between branches. Without `norm`, the unit norm
    rests on the unitarity of the circuit, an assumption rather than a
    measurement. A given `norm` is likewise a declared value, and a
    [`PhysicalScale`][nwqlib.problems.inputs.PhysicalScale] norm may lie
    outside the float64 range.

    The byte check uses a coarse estimate of the copy, 256 bytes for each
    instruction and each qubit of the circuit and of every stored gate
    definition, plus 16 bytes per scalar parameter and the array bytes of
    gates other than Qiskit's standard gates, such as unitary matrices and
    amplitude lists. Qiskit synthesis is not counted.

    Args:
        circuit (qiskit.QuantumCircuit): Unitary circuit without classical
            bits or free parameters.
        reference (InputRef): An [`InputRef`][nwqlib.core.records.InputRef]
            with `representation="circuit"`.
        basis (Basis): Basis of dimension `2**circuit.num_qubits`.
        norm (PhysicalScale | float | None): Physical magnitude of the state,
            a positive finite float or a nonzero `PhysicalScale`. Default
            `None`, the unit norm.
        phase (float): Finite global phase in radians added to the circuit.
            Default `0.0`.
        max_bytes (int | None): Byte limit of the copy. Default `None`, the physical
            memory of this computer.

    Returns:
        state (StateInput): Its preparation is `"qiskit.supplied"`.

    Raises:
        TypeError: If `circuit` is not a `QuantumCircuit`.
        ValueError: If `reference` or `basis` does not fit the circuit, the
            circuit has classical bits, free parameters or an unsupported
            operation, `norm` is zero, negative or not finite, `phase` is not
            finite, or the copy exceeds `max_bytes`.
    """
    from nwqlib._optional import optional_import
    optional_import("qiskit", extra="qiskit")
    from qiskit import QuantumCircuit
    from nwqlib.blocks._qiskit_intake import snapshot_circuit

    if type(circuit) is not QuantumCircuit:
        raise TypeError("supplied preparation requires an ordinary QuantumCircuit")
    if not isinstance(reference, InputRef) or reference.representation != "circuit":
        raise ValueError("supplied preparation requires a circuit reference")
    if (not isinstance(basis, Basis) or basis.dimension & (basis.dimension - 1)
            or basis.dimension.bit_length() - 1 != circuit.num_qubits):
        raise ValueError("supplied preparation width must match its power-of-two basis")
    if circuit.num_clbits or circuit.num_parameters:
        raise ValueError("supplied preparation requires no classical bits or free parameters")
    if norm is None:
        scale = PhysicalScale(mantissa=.5, exponent=1, evidence="supplied_unitary_contract")
    elif isinstance(norm, PhysicalScale):
        if norm.mantissa == 0:
            raise ValueError("a supplied preparation norm must be nonzero; use a zero vector for a zero state")
        scale = PhysicalScale(mantissa=norm.mantissa, exponent=norm.exponent, evidence="supplied_norm_assertion")
    else:
        value = finite_real(norm, "norm")
        if value <= 0:
            raise ValueError("a supplied preparation norm must be positive; use a zero vector for a zero state")
        mantissa, exponent = frexp(value)
        scale = PhysicalScale(mantissa=mantissa, exponent=exponent, evidence="supplied_norm_assertion")
    phase = finite_real(phase, "phase")
    native, data_bytes = snapshot_circuit(circuit, max_bytes=max_bytes)
    if phase:
        native.global_phase += phase
    manifest = InputManifest(reference=reference, basis=basis, identity_status="declared",
        dtype=None, shape=None, byte_order=None, payload_bytes=data_bytes, access=(),
        checked=("width matches power-of-two basis", "no classical bits or free parameters",
                 "finite bound native parameters", "top-level gates or gate-based annotations",
                 "stored definitions only; barriers omitted"),
        work_law="supplied native circuit; coarse snapshot byte estimate in preparation spec")
    spec = StatePreparationSpec(input=reference, basis=basis,
        physical_scale=scale,
        required_ancillas=0, inverse_available=True, control_available=True,
        implementation="qiskit.supplied", approximation=None,
        work_law="memo-preserving stored-data copy with a coarse byte estimate; supplied unitary premise; numerical/synthesis error unknown",
        items=len(native.data), payload_bytes=data_bytes, work=len(native.data))
    return StateInput._from_admitted(manifest, spec, None, None, native)


@dataclass(frozen=True, eq=False)
class QiskitPreparation:
    """What [`prepare_qiskit`][nwqlib.problems.inputs.prepare_qiskit] returns: the preparation circuit and its specification.

    The circuit has not been run. The fields below are read-only.

    Attributes:
        spec: The [`StatePreparationSpec`][nwqlib.problems.inputs.StatePreparationSpec]
            the circuit was built from.
        circuit: The Qiskit `QuantumCircuit`, a unitary that may be inverted
            or controlled. It is a new copy, which the caller may extend.
    """

    spec: StatePreparationSpec
    circuit: object


def prepare_qiskit(state: StateInput, *, max_bytes=None) -> QiskitPreparation:
    """Build the Qiskit circuit that prepares a StateInput, without running it.

    The circuit prepares the normalized direction stored with the input, so
    its global phase is kept. It may be composed, inverted or made into a
    controlled gate. Nothing is submitted, transpiled or simulated.

    For a supplied circuit the call returns a new copy of the stored circuit
    on every call, so extending the returned circuit in place leaves the
    stored one unchanged.

    A vector's direct preparation is one gate. Its definition, the direct
    magnitude/phase tree, is built when first read. That tree has about
    `4 * 2**q` gates on `q` qubits. Inside a [Run](../glossary.md#run), the
    direct preparations of each circuit are checked against the physical
    memory before that circuit is prepared. The gate checks its tree again
    when it is built.

    Args:
        state (StateInput): A state with an available preparation.
        max_bytes (int | None): Limit on the bytes of the preparation data. Default `None`,
            the physical memory of this computer.

    Returns:
        preparation (QiskitPreparation): The circuit and its specification.

    Raises:
        ValueError: If the state has no preparation (the error gives the
            `blocker`, for example a zero vector), holds metadata only, or
            exceeds `max_bytes`.
    """
    state._require_data()
    spec = state.preparation
    if spec.blocker is not None or spec.implementation is None:
        raise ValueError(spec.blocker or "executable state preparation unavailable")
    _check_bytes(spec.payload_bytes, max_bytes, "state preparation data")
    if spec.implementation == "qiskit.supplied":
        from nwqlib.blocks._qiskit_intake import snapshot_circuit
        circuit, _ = snapshot_circuit(state._native, max_bytes=max_bytes)
        return QiskitPreparation(spec, circuit)
    from nwqlib._optional import optional_import
    optional_import("qiskit", extra="qiskit")
    from qiskit import QuantumCircuit
    from nwqlib.subroutines.state_preparation.direct import (
        _build_normalized_state_preparation, direct_preparation_circuit)

    if spec.implementation == "qiskit.direct":
        circuit = direct_preparation_circuit(state._direction, register_name="system")
    else:
        qubits = spec.basis.dimension.bit_length() - 1
        circuit = QuantumCircuit(qubits, name="state_preparation")
        if spec.implementation == "qiskit.occupation":
            for qubit, bit in enumerate(state._physical):
                if bit:
                    circuit.x(qubit)
        else:
            for qubit, pair in enumerate(state._direction):
                local = _build_normalized_state_preparation(pair, input_norm=1.0, register_name="system")
                circuit.compose(local.circuit, qubits=[qubit], inplace=True)
    return QiskitPreparation(spec, circuit)


def state_input(value, *, max_bytes=None) -> StateInput:
    """Return a StateInput for a state vector, a Qiskit `Statevector` or a preparation circuit.

    The call dispatches on the type of `value`:

    - a NumPy array, or a list or tuple of numbers, and a Qiskit
      `Statevector`: [`ingest_vector`][nwqlib.problems.inputs.ingest_vector]
    - a Qiskit `QuantumCircuit`: its unitary action on the all-zero state,
      as in [`bind_preparation_circuit`][nwqlib.problems.inputs.bind_preparation_circuit]
    - a `StateInput`: returned unchanged, with its identifier

    A circuit's data is copied without simulation or synthesis and gets a
    new random identifier on every call. NWQLib computes no content hash of
    circuit data, so it never asserts that two circuits prepare the same
    input. If you know they do, pass one `reference` to
    `bind_preparation_circuit`, or reuse one `StateInput`.

    Args:
        value (object): The state or circuit.
        max_bytes (int | None): Byte limit of the dispatched function. Default `None`,
            the physical memory of this computer.

    Returns:
        state (StateInput): The state, ready to use in a Problem.

    Raises:
        TypeError: If `value` has none of the types above, is a subclass of
            `QuantumCircuit`, or a dispatched function rejects its contents.
            `QuantumCircuit(circuit.num_qubits).compose(circuit)` makes an
            ordinary circuit from a subclass.
        ValueError: If the dispatched function rejects `value`, for example a
            circuit with a gate that it cannot copy. The error names the gate,
            and [Run your own circuit](../own_circuit.md#gates-to-expand-first)
            shows how to expand it.

    Examples:
        The vector `[3, 4j]` has norm 5 and is prepared from the direction
        `[0.6, 0.8j]`. The stored amplitudes stay unnormalized:

        >>> from nwqlib.problems import state_input
        >>> b = state_input([3, 4j])
        >>> b.preparation.physical_scale.as_float()
        5.0
        >>> b.physical_vector()
        array([3.+0.j, 0.+4.j])
        >>> b.preparation.implementation
        'qiskit.direct'
    """
    _check_bytes(0, max_bytes)
    if isinstance(value, StateInput):
        return value
    if type(value) in (np.ndarray, list, tuple):
        return ingest_vector(value, max_bytes=max_bytes)
    module, name = type(value).__module__, type(value).__name__
    if module == "qiskit.quantum_info.states.statevector" and name == "Statevector":
        from qiskit.quantum_info import Statevector
        if type(value) is Statevector:
            return ingest_vector(value.data, max_bytes=max_bytes)
    # Compare class names, so that an input unrelated to Qiskit does not import it.
    if any(base.__module__ == "qiskit.circuit.quantumcircuit" and base.__name__ == "QuantumCircuit"
           for base in type(value).__mro__):
        from qiskit import QuantumCircuit
        from uuid import uuid4
        if type(value) is QuantumCircuit:
            from nwqlib.blocks._qiskit_intake import SLOT_BYTES
            # The qubit term of the snapshot estimate, SLOT_BYTES per qubit,
            # plus the dimension integer 2**q of (q + 8) // 8 bytes, checked
            # before the basis record is built.
            _check_bytes(SLOT_BYTES * value.num_qubits + (value.num_qubits + 8) // 8, max_bytes,
                         "circuit width metadata")
            reference = InputRef(identity="circuit:" + str(uuid4()), representation="circuit",
                source=Source(name="supplied QuantumCircuit", version="1",
                    domain="declared unitary preparation on the all-zero input",
                    reference="immutable stored-data snapshot; no numerical action or native content hash"))
            return bind_preparation_circuit(value, reference=reference,
                basis=_basis(1 << value.num_qubits), max_bytes=max_bytes)
        raise TypeError(f"state input requires an ordinary QuantumCircuit, and {name} is a subclass of it. "
                        "QuantumCircuit(circuit.num_qubits).compose(circuit) copies its gates and global phase "
                        "into an ordinary circuit")
    raise TypeError("state input requires numerical vector data, Statevector, QuantumCircuit or StateInput")
