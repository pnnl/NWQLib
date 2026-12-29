"""Passive networks of masses, springs, Maxwell arms and dashpots, posed as `LinearDynamics` Problems.

Describe the network with [`OscillatorNetwork`][nwqlib.problems.oscillators.OscillatorNetwork].
Its method `dynamics` returns the
[`LinearDynamics`][nwqlib.problems.records.LinearDynamics] Problem of the
motion after release, and `energy` returns the energy stored in chosen
masses and bodies as a
[`QuadraticForm`][nwqlib.problems.records.QuadraticForm] output in joules.
Solve them with LCHS (linear combination of Hamiltonian simulation), as for
any other `LinearDynamics` Problem.

Give every input in SI units: kg, N/m, N s/m, m/s, N and s. NWQLib converts
no units. The Problem labels its amplitudes `sqrt(J)` and its time `s`, and
the energy output is labelled `J`.

**The model.** Each mass m_p moves along one line with velocity v_p. A
connector e joins its head mass to its tail mass, or to the fixed ground
when it has no tail. Its incidence row t_e has +1 at the head, -1 at the
tail and 0 elsewhere, so t_e·v = v_head - v_tail is the rate at which the
connector lengthens. A connector holds bodies in parallel, none when it
has only a dashpot, and every body of the connector lengthens at that rate.
Body j carries the force
f_j, positive in tension, with

    df_j/dt = k_j (t_e·v + b_j) - lambda_j f_j,

where k_j > 0 is its stiffness and b_j a constant elongation-rate source.
For a `MaxwellArm`, a spring k_j in series with a dashpot of viscosity
eta_j, lambda_j = k_j / eta_j. For a `Spring`, lambda_j = 0. A connector can
also hold one instantaneous dashpot of viscosity c_e, whose force
c_e t_e·v has no state of its own and is counted once per connector,
whatever the number of its bodies. With constant applied forces F, Newton's
law reads

    M dv/dt = F - T^T f - T_0^T diag(c) T_0 v,

with M = diag(m), T_0 the rows t_e of the connectors and T the rows of the
bodies, each the row of its connector. A tension f_j pulls the head toward
the tail. On a grounded connector the ground is on the tail side, so a
positive velocity of the mass lengthens the connector.

**Energy coordinates.** With u = (sqrt(m_p) v_p for every mass, then
f_j / sqrt(k_j) for every body), in sqrt(J), the equations become
du/dt = -C u + chi with

    C = [[D, Q^T], [-Q, Lambda]],
    Q = K^(1/2) T M^(-1/2),  D = M^(-1/2) T_0^T diag(c) T_0 M^(-1/2),
    Lambda = diag(lambda_j),  chi = (F / sqrt(m), sqrt(k) b),

and K = diag(k). The stored energy is E = |u|^2 / 2, the kinetic energies
m_p v_p^2 / 2 plus the elastic energies f_j^2 / (2 k_j). The Hermitian parts
of C are L = diag(D, Lambda), which is positive semidefinite, and
H = [[0, -i Q^T], [i Q, 0]], so dE/dt = -u^T L u + u^T chi. Without a
source the energy can only decrease: the instantaneous dashpots dissipate
c_e (t_e·v)^2 and each Maxwell arm f_j^2 / eta_j. This is the Markovian
embedding of Schade et al. (2026), Eqs. (13)-(16) and (25)-(38), with their
memory forces as the body forces, written with one incidence row for each
body that is present.
`LinearDynamics` solves du/dt = -A u + source, so A = C and source = chi
with no change of sign or scale.

**Initial data at release.** The release is at t = 0, and the Problem
evolves to `time`. Displacements are not coordinates. A body's force is
measured from its own zero-force length, so a spring's force is its
stiffness times its elongation from its rest length. Preloads of parallel
springs therefore need not correspond to one common elongation. Such
preloads describe springs with different rest lengths, which no history
starting from a common unstressed geometry produces. Three inputs fix the
state at release:

- `velocities`, the mass velocities at t = 0. They need not equal the last
  velocities of `history`.
- `preload` of `Spring` bodies and `memory` of `MaxwellArm` bodies, each a
  mapping from body index to force: the forces at the start of `history`,
  or at release without a history. A spring's force follows from its
  current elongation, so an omitted preload means a spring at its rest
  length. A Maxwell arm's force depends on the past motion and cannot be
  inferred from the current displacement and velocity. Without a history,
  a network with Maxwell arms therefore needs an explicit `memory`:
  `memory={}` states that every arm is relaxed, and a mapping gives the
  forces of the listed arms with the others relaxed. With a history,
  `memory=None` starts every arm relaxed at the beginning of the first
  interval. A dashpot has no force of its own to give.
- `history`, piecewise-constant mass velocities before release, oldest
  first. Over an interval of duration h with constant connector rate
  w = t_e·v, each body force changes exactly to
  exp(-lambda h) f + k w h (1 - exp(-lambda h)) / (lambda h), which is
  f + k w h for a spring. An interval with every velocity zero is waiting
  time, during which the Maxwell arms relax. The history assumes no
  elongation-rate source and needs no applied force, since the velocities
  are prescribed.

The memory changes the physical answer. For the release in the example of
`OscillatorNetwork`, an arm that was relaxed at the same displacement and
velocity would give 0.0587 J of kinetic energy at 1.2 s instead of
0.0470 J. Schade et al. (2026) write the memory forces as integrals from
minus infinity and state no initial-value convention. These rules are
NWQLib's convention for an initial-value problem. A history that starts
from zero forces reproduces those integrals for a network at rest at its
zero-force configuration before the first interval. Forces given at the
start of a history stand for the effect of all earlier motion.

**Representations.** The default `representation="dense"` gives A as a
real matrix of the physical dimension, and LCHS pads it itself when the
dimension is not a power of two. `representation="pauli"` gives A through
[`ingest_cartesian`][nwqlib.operators.inputs.ingest_cartesian] from Pauli
sums of L and H on n qubits, with 2**n the smallest power of two not below
the physical dimension and n at least one, so a single mass with only a
dashpot uses one qubit. The coordinates beyond the physical dimension are
padding: the initial state and source are zero there, and every energy
output is zero there, including the total energy, so padding never adds
energy. LCHS plans such a compact A on its `qsp_block_encoding` backend by
default, and its sampled branch-pair estimator also takes it. The
[LCHS guide](../algorithms/lchs_guide.md) describes both routes and their limits.
`OscillatorNetwork.dynamics` says which LCHS options suit each
representation.

References:
    Equation and page numbers refer to the version named here.

    Schade, M., Simon, S., Wiebe, N., Keating, S., Bösch, C., & Fichtner, A.
    (2026). Quantum Simulation of Dissipative Non-Markovian Coupled
    Classical Oscillators.
    [arXiv:2609.20721v2](https://arxiv.org/abs/2609.20721v2), pp. 4-6,
    Eqs. (13)-(38).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import numpy as np

from nwqlib._validation import finite_real, integer
from nwqlib.problems.records import LinearDynamics, QuadraticForm


def _positive(value, name):
    value = finite_real(value, name)
    if value <= 0.0:
        raise ValueError(f"{name} must be positive, the premise of a passive network")
    return value


@dataclass(frozen=True)
class Spring:
    """An elastic spring of stiffness `k`, a body whose force is `k` times its elongation and never relaxes.

    Place it in the `bodies` of a
    [`Connector`][nwqlib.problems.oscillators.Connector]. Its force obeys
    `df/dt = k (t_e·v + b)`, the Maxwell law with relaxation rate zero.

    Attributes:
        stiffness: Required. Stiffness `k` in N/m, finite and positive.

    Raises:
        ValueError: If `stiffness` is not a finite positive number.
    """

    stiffness: float

    def __post_init__(self):
        object.__setattr__(self, "stiffness", _positive(self.stiffness, "Spring stiffness"))


@dataclass(frozen=True)
class MaxwellArm:
    """A Maxwell arm, a spring of stiffness `k` in series with a dashpot of viscosity `eta`.

    Place it in the `bodies` of a
    [`Connector`][nwqlib.problems.oscillators.Connector]. Its force obeys
    `df/dt = k (t_e·v + b) - (k / eta) f`, so a constant elongation rate w
    drives it toward `eta w` and a held elongation lets it relax with rate
    `k / eta`. Its force at release is a memory of the past motion, given
    as `memory` or computed from `history` in
    [`OscillatorNetwork.dynamics`][nwqlib.problems.oscillators.OscillatorNetwork.dynamics].

    Attributes:
        stiffness: Required. Stiffness `k` of the spring in N/m, finite and
            positive.
        viscosity: Required. Viscosity `eta` of the dashpot in N s/m, finite
            and positive. An arm with infinite viscosity is a `Spring`.

    Raises:
        ValueError: If `stiffness` or `viscosity` is not a finite positive
            number.
    """

    stiffness: float
    viscosity: float

    def __post_init__(self):
        object.__setattr__(self, "stiffness", _positive(self.stiffness, "MaxwellArm stiffness"))
        object.__setattr__(self, "viscosity", _positive(self.viscosity, "MaxwellArm viscosity"))

    @property
    def relaxation_rate(self):
        """Relaxation rate `k / eta` in 1/s, the decay rate of the force at a held elongation."""
        return self.stiffness / self.viscosity


@dataclass(frozen=True)
class Connector:
    """A connection of a mass to the ground or to another mass, holding bodies in parallel and an optional dashpot.

    Build it with the index of its head mass, for example
    `Connector(head=0, bodies=[Spring(8.0), MaxwellArm(6.0, 4.0)])` for a
    mass on a standard linear solid mount. The connector lengthens at the
    rate `v[head] - v[tail]`, or `v[head]` when it is grounded, and every
    body feels that rate. A tension force pulls the head toward the tail.

    Attributes:
        head: Required. Index of the head mass in `OscillatorNetwork.masses`,
            the end with incidence +1.
        tail: Default `None`, the fixed ground. Index of the tail mass, the
            end with incidence -1. It differs from `head`.
        bodies: Default `()`. The `Spring` and `MaxwellArm` bodies of the
            connector, in parallel. Each has one force coordinate.
        dashpot: Default `0.0`. Viscosity `c` in N s/m of an instantaneous
            dashpot in parallel with the bodies, finite and non-negative.
            Its force `c (v[head] - v[tail])` acts at once and has no
            coordinate or initial value. It is counted once for the
            connector, whatever the number of bodies.

    Raises:
        ValueError: If `head` or `tail` is not a non-negative integer, if
            `tail` equals `head`, if a body is neither a `Spring` nor a
            `MaxwellArm`, if `dashpot` is negative or not finite, or if the
            connector has neither a body nor a positive dashpot. A mass index
            beyond the network is refused by `OscillatorNetwork`.
    """

    head: int
    tail: int | None = None
    bodies: tuple[Spring | MaxwellArm, ...] = ()
    dashpot: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "head", integer(self.head, "Connector head", 0))
        if self.tail is not None:
            object.__setattr__(self, "tail", integer(self.tail, "Connector tail", 0))
            if self.tail == self.head:
                raise ValueError("a Connector joins two different masses, or one mass and the ground (tail=None)")
        bodies = tuple(self.bodies)
        if not all(isinstance(body, (Spring, MaxwellArm)) for body in bodies):
            raise ValueError("Connector bodies must be Spring or MaxwellArm instances")
        object.__setattr__(self, "bodies", bodies)
        dashpot = finite_real(self.dashpot, "Connector dashpot")
        if dashpot < 0.0:
            raise ValueError("Connector dashpot must be non-negative, the premise of a passive network")
        object.__setattr__(self, "dashpot", dashpot + 0.0)
        if not bodies and dashpot == 0.0:
            raise ValueError("a Connector needs at least one body or a positive dashpot")


@dataclass(frozen=True)
class OscillatorNetwork:
    """A passive network of masses joined by connectors, which builds `LinearDynamics` Problems and energy outputs.

    For one mass of 2 kg on an equilibrium spring of 8 N/m in parallel with
    a Maxwell arm of 6 N/m and 4 N s/m, pulled at 0.25 m/s for 0.4 s from
    rest and released while moving, the kinetic energy 1.2 s after release
    is 0.0469996 J. LCHS evaluates its finite approximation classically:

    >>> from nwqlib import solve
    >>> from nwqlib.algorithms import LCHS
    >>> from nwqlib.problems.oscillators import (
    ...     Connector, MaxwellArm, OscillatorNetwork, Spring)
    >>> network = OscillatorNetwork(masses=[2.0], connectors=[
    ...     Connector(head=0, bodies=[Spring(8.0), MaxwellArm(6.0, 4.0)])])
    >>> problem = network.dynamics(1.2, velocities=[0.25],
    ...                            history=[(0.4, [0.25])])
    >>> kinetic = network.energy(masses=[0])
    >>> result = solve(problem, method=LCHS(make_l_psd=False, approx_tol=1e-6),
    ...                output=kinetic, execution="classical")
    >>> print(round(result.value, 6))
    0.047

    The module documentation states the equations, the coordinates, the
    convention for initial forces and history, and the two representations.

    Attributes:
        masses: Required. The masses in kg, finite and positive. Mass `p` is
            index `p` of this sequence.
        connectors: Required. At least one `Connector`. Body coordinates
            follow the order of the connectors and, within a connector, the
            order of its bodies.
        representation: Default `"dense"`. `"dense"` gives `A` as a real
            matrix of the physical dimension. `"pauli"` gives `A` as Pauli
            sums of its Hermitian parts on the smallest power-of-two
            dimension, at least two, that holds the physical coordinates,
            and its energy outputs as Pauli sums that are zero on the
            padding coordinates.

    Raises:
        ValueError: If a mass is not a finite positive number, if there is no
            connector, if a connector names a mass beyond `masses`, or if
            `representation` is neither `"dense"` nor `"pauli"`.
    """

    masses: tuple[float, ...]
    connectors: tuple[Connector, ...]
    representation: Literal["dense", "pauli"] = "dense"

    def __post_init__(self):
        masses = tuple(_positive(mass, "mass") for mass in self.masses)
        if not masses:
            raise ValueError("an OscillatorNetwork needs at least one mass")
        connectors = tuple(self.connectors)
        if not connectors:
            raise ValueError("an OscillatorNetwork needs at least one Connector")
        for index, connector in enumerate(connectors):
            if not isinstance(connector, Connector):
                raise ValueError("OscillatorNetwork connectors must be Connector instances")
            for end in (connector.head, connector.tail):
                if end is not None and end >= len(masses):
                    raise ValueError(f"connector {index} names mass {end}, but the network has {len(masses)} masses")
        if self.representation not in ("dense", "pauli"):
            raise ValueError('representation must be "dense" or "pauli"')
        object.__setattr__(self, "masses", masses)
        object.__setattr__(self, "connectors", connectors)

    @property
    def bodies(self):
        """The bodies as `(connector index, body)` pairs, in the order of their force coordinates.

        Body `j` of `preload`, `memory`, `elongation_rate` and `energy` is
        entry `j` of this tuple.
        """
        return tuple((index, body) for index, connector in enumerate(self.connectors) for body in connector.bodies)

    @property
    def coordinates(self):
        """Labels of the physical coordinates, the masses' `sqrt(m) v` first, then the bodies' `f / sqrt(k)`."""
        kinds = {Spring: "spring", MaxwellArm: "Maxwell arm"}
        return (*(f"mass {p}: sqrt(m) v" for p in range(len(self.masses))),
                *(f"body {j} ({kinds[type(body)]} of connector {index}): f / sqrt(k)"
                  for j, (index, body) in enumerate(self.bodies)))

    def _per_mass(self, values, name):
        if values is None:
            return np.zeros(len(self.masses))
        values = tuple(values)
        if len(values) != len(self.masses):
            raise ValueError(f"{name} needs one value per mass, {len(self.masses)} in all")
        return np.array([finite_real(value, name) for value in values])

    def _per_body(self, values, name, kind=None):
        bodies = self.bodies
        result = np.zeros(len(bodies))
        for key, value in (values or {}).items():
            j = integer(key, f"{name} body index", 0)
            if j >= len(bodies):
                raise ValueError(f"{name} names body {j}, but the network has {len(bodies)} bodies")
            if kind is not None and not isinstance(bodies[j][1], kind):
                other = "memory" if kind is Spring else "preload"
                raise ValueError(f"{name} applies to {kind.__name__} bodies only, and body {j} is a "
                                 f"{type(bodies[j][1]).__name__}; give its initial force as {other}")
            result[j] = finite_real(value, name)
        return result

    def _rates(self, velocities):
        """Return t_e·v for every body, the elongation rate of its connector."""
        return np.array([velocities[self.connectors[index].head]
                         - (0.0 if self.connectors[index].tail is None else velocities[self.connectors[index].tail])
                         for index, _ in self.bodies])

    def release_forces(self, *, preload=None, memory=None, history=()):
        """Return the body forces at release, in N, from the forces at the start of a history and that history.

        Each step of `history` changes body force `f_j` exactly by the
        solution of `df/dt = k_j w - lambda_j f` at the constant connector
        rate `w = t_e·v`:
        `f -> exp(-lambda_j h) f + k_j w h (1 - exp(-lambda_j h)) / (lambda_j h)`,
        which is `f + k_j w h` for a `Spring`. The history assumes no
        elongation-rate source. The module documentation states the
        convention, including when `memory` is required.

        Args:
            preload (dict[int, float] | None): Default `None`, all zero.
                Force in N of each listed `Spring` body at the start of
                `history`, keyed by body index. An omitted spring is at its
                rest length.
            memory (dict[int, float] | None): Force in N of each listed
                `MaxwellArm` body at the start of `history`, keyed by body
                index, with the unlisted arms relaxed. `{}` relaxes every
                arm. Default `None`, allowed only with a nonempty `history`,
                where it relaxes every arm at the start of the first
                interval, or for a network without Maxwell arms.
            history (Sequence[tuple[float, Sequence[float]]]): Default `()`,
                no history. Pairs of a positive duration in s and the
                velocity in m/s of every mass during it, oldest first. The
                last interval ends at release. Zero velocities give waiting
                time.

        Returns:
            forces (numpy.ndarray): One force in N per body, in the order of
                `bodies`.

        Raises:
            ValueError: If the network has a Maxwell arm and neither
                `memory` nor a nonempty `history` is given, if `preload`
                names a body that is not a `Spring` or `memory` one that is
                not a `MaxwellArm`, if a body index is outside the network,
                a value is not finite, a duration is not positive, or a
                history step does not give one velocity per mass.
        """
        history = tuple(history)
        if memory is None and not history and any(isinstance(body, MaxwellArm) for _, body in self.bodies):
            raise ValueError("the force of a Maxwell arm at release depends on the past motion, so give it: "
                             "memory={} for relaxed arms, memory={body index: force in N} for the arms that carry "
                             "a force, or a loading history")
        forces = self._per_body(preload, "preload", Spring) + self._per_body(memory, "memory", MaxwellArm)
        stiffness = np.array([body.stiffness for _, body in self.bodies])
        rates = np.array([body.relaxation_rate if isinstance(body, MaxwellArm) else 0.0 for _, body in self.bodies])
        for step in history:
            duration, velocities = step
            duration = _positive(duration, "history duration")
            change = self._rates(self._per_mass(velocities, "history velocities"))
            z = rates * duration
            # (1 - exp(-z)) / z stays accurate for small z and is one at z = 0.
            gain = duration * np.divide(-np.expm1(-z), z, out=np.ones_like(z), where=z != 0.0)
            forces = np.exp(-z) * forces + stiffness * change * gain
        return forces

    def dynamics(self, time, *, velocities=None, preload=None, memory=None, history=(), applied_force=None,
                 elongation_rate=None):
        """Return the `LinearDynamics` Problem of the network from release at t = 0 to `time`.

        The Problem solves `du/dt = -C u + chi` in the energy coordinates
        `u = (sqrt(m) v, f / sqrt(k))` of the module documentation. Its
        `unit` is `sqrt(J)`, its `time_unit` is `s`, and its `coordinates`
        label every coordinate, including padding for
        `representation="pauli"`.

        For the default dense representation, solve it with
        `LCHS(make_l_psd=False)`. L is positive semidefinite by
        construction, and this setting makes planning refuse, rather than
        shift, an L whose spectral check finds a negative eigenvalue beyond
        its rounding window.

        For `representation="pauli"`, LCHS receives L as Pauli coefficients
        in binary64, and their rounding can leave the matrix they define
        with eigenvalues slightly below zero where L is zero. The network
        computes a lower bound on the smallest eigenvalue of that matrix
        exactly from the coefficients, with no eigensolve, and records it as
        `computed_lower_bound` of `problem.A.cartesian_parts()`. The bound is
        the smallest Gershgorin row bound of the matrix after the
        coordinate of each mass is scaled by `sqrt(m)`. For an L without
        off-diagonal entries this is its smallest eigenvalue. The bound is
        0.0 when that value is non-negative and otherwise the value rounded
        down, for example about -3.66e-17 1/s for masses of 2 and 6 kg
        joined by a spring of 1.5 N/m and a dashpot of 3 N s/m. It takes at
        most O(D^2 log D) exact integer additions for padded dimension D,
        once for each call.

        LCHS plans with the larger of this bound and the structural bound of
        the same coefficients, the identity coefficient minus the sum of the
        magnitudes of the others. It reports a shift that rests on either as
        `"certified_bound"` in `plan.reconstruction.psd_premise`. When the
        larger bound is negative, however small, `LCHS(make_l_psd=False)`
        refuses the Plan, and the default `make_l_psd=True` shifts L by its
        magnitude and records the shift in `plan.reconstruction.psd_shift`.
        When the larger bound is zero or positive, either setting plans
        without a shift, and a positive structural bound is known decay,
        recorded in `plan.reconstruction.scalar_decay`. The shift multiplies
        the recovery factor by `exp(shift * time)` and so scales the sampling
        cost. It does not bound the error of the evolution route.

        Args:
            time (float): Time after release in s, finite and non-negative.
            velocities (Sequence[float] | None): Default `None`, all zero.
                Velocity in m/s of every mass at release.
            preload (dict[int, float] | None): Default `None`. See
                `release_forces`.
            memory (dict[int, float] | None): Default `None`. See
                `release_forces`.
            history (Sequence[tuple[float, Sequence[float]]]): Default `()`.
                See `release_forces`.
            applied_force (Sequence[float] | None): Default `None`, all zero.
                Constant force in N on every mass for t >= 0.
            elongation_rate (dict[int, float] | None): Default `None`, all
                zero. Constant elongation-rate source `b_j` in m/s of each
                listed body for t >= 0, keyed by body index.

        Returns:
            problem (LinearDynamics): `A = C`, `initial_state` the energy
                coordinates at release and `source` the vector `chi`, or
                `None` when every applied force and elongation rate is zero.

        Raises:
            ValueError: If `time` is not a finite non-negative number, if
                `velocities` or `applied_force` does not give one finite
                value per mass, for an invalid `elongation_rate` entry, or
                for the reasons of `release_forces`.
        """
        time = finite_real(time, "time")
        if time < 0.0:
            raise ValueError("time must be non-negative; the release is at t = 0")
        masses = np.array(self.masses)
        stiffness = np.array([body.stiffness for _, body in self.bodies])
        forces = self.release_forces(preload=preload, memory=memory, history=history)
        state = np.concatenate([np.sqrt(masses) * self._per_mass(velocities, "velocities"), forces / np.sqrt(stiffness)])
        source = np.concatenate([self._per_mass(applied_force, "applied_force") / np.sqrt(masses),
                                 np.sqrt(stiffness) * self._per_body(elongation_rate, "elongation_rate")])
        source = source if source.any() else None
        dissipation, coupling = self._parts()
        labels = self.coordinates
        if self.representation == "dense":
            generator = dissipation.copy()
            for p, row, value in coupling:
                generator[p, row], generator[row, p] = value, -value
            return LinearDynamics(A=generator, initial_state=state, source=source, time=time, unit="sqrt(J)",
                                  time_unit="s", coordinates=labels)
        dimension = self._padded_dimension()
        hamiltonian = np.zeros((dimension, dimension), dtype=complex)
        for p, row, value in coupling:
            hamiltonian[p, row], hamiltonian[row, p] = -1j * value, 1j * value
        padded = np.zeros((dimension, dimension))
        padded[:len(labels), :len(labels)] = dissipation
        weights = np.ones(dimension)
        weights[:len(masses)] = np.sqrt(masses)
        generator = _pauli_cartesian(padded, hamiltonian, weights)
        labels = (*labels, *(f"padding {i}" for i in range(len(labels), dimension)))
        return LinearDynamics(A=generator, initial_state=self._pad(state), time=time, unit="sqrt(J)", time_unit="s",
                              source=None if source is None else self._pad(source), coordinates=labels)

    def energy(self, *, masses=(), bodies=()):
        """Return the stored energy of the chosen masses and bodies as a `QuadraticForm` output in J.

        The output is `u^T P u / 2` with `P` the projector onto the chosen
        coordinates, so a mass contributes its kinetic energy `m v^2 / 2`
        and a body its elastic energy `f^2 / (2 k)`. Pass it as `output=`
        with the Problem of `dynamics`. It keeps the physical magnitude of
        `u`, so it is an energy in J, not a fraction.
        A `NormalizedExpectation` of the projector `P` gives the selected
        energy divided by `|u|^2 / 2` of the whole computed state. This is
        its share of physical energy when the padding stays empty. For
        `representation="pauli"` the observable is a Pauli sum that is zero
        on every padding coordinate.

        Args:
            masses (Sequence[int] | str): Default `()`. Indices of the masses
                whose kinetic energy is included, or `"all"`.
            bodies (Sequence[int] | str): Default `()`. Indices of the bodies
                whose elastic energy is included, or `"all"`. Body `j` is
                entry `j` of `bodies`.

        Returns:
            output (QuadraticForm): The energy output, with `unit="J"`.

        Raises:
            ValueError: If nothing is chosen, an index is outside the
                network, or a string other than `"all"` is given.
        """
        chosen = set()
        for name, selection, count, offset in (("masses", masses, len(self.masses), 0),
                                               ("bodies", bodies, len(self.bodies), len(self.masses))):
            if isinstance(selection, str):
                if selection != "all":
                    raise ValueError(f'{name} must be "all" or a sequence of indices')
                indices = range(count)
            else:
                indices = tuple(integer(i, name, 0) for i in selection)
            for i in indices:
                if i >= count:
                    raise ValueError(f"{name} index {i} is outside the network's {count} {name}")
                chosen.add(offset + i)
        if not chosen:
            raise ValueError("choose at least one mass or body for the energy")
        dimension = len(self.coordinates) if self.representation == "dense" else self._padded_dimension()
        weights = np.zeros(dimension)
        weights[sorted(chosen)] = 0.5
        observable = np.diag(weights)
        if self.representation == "pauli":
            observable = _pauli_sum(observable)
        return QuadraticForm(observable=observable, unit="J")

    def _parts(self):
        """Return the real symmetric L of the physical coordinates and the coupling entries of Q.

        Coupling entries are `(mass p, body coordinate, Q[j, p])`, each value
        computed once and used for both skew entries. Every dashpot adds the
        same value at `(p, q)` and `(q, p)`, so L is exactly symmetric.
        """
        size = len(self.coordinates)
        roots = np.sqrt(np.array(self.masses))
        dissipation = np.zeros((size, size))
        coupling = []
        row = len(self.masses)
        for connector in self.connectors:
            ends = ((connector.head, 1.0),) + (() if connector.tail is None else ((connector.tail, -1.0),))
            for p, sign_p in ends:
                for q, sign_q in ends:
                    dissipation[p, q] += connector.dashpot * sign_p * sign_q / (roots[p] * roots[q])
            for body in connector.bodies:
                if isinstance(body, MaxwellArm):
                    dissipation[row, row] = body.relaxation_rate
                coupling.extend((p, row, sign * math.sqrt(body.stiffness) / roots[p]) for p, sign in ends)
                row += 1
        return dissipation, coupling

    def _padded_dimension(self):
        return 1 << max(1, (len(self.coordinates) - 1).bit_length())

    def _pad(self, vector):
        padded = np.zeros(self._padded_dimension())
        padded[:len(vector)] = vector
        return padded


def _pauli_sum(matrix):
    """Return the Pauli sum of a power-of-two matrix, keeping every computed nonzero coefficient, or None if it is zero.

    The I/X/Y/Z block transform of `decompose_matrix_to_pauli` omits only
    exact zeros and prunes nothing here (its default cutoff is zero). For a
    real symmetric matrix and for i times a real antisymmetric one it
    produces exactly real coefficients, which `ingest_pauli` then records as
    exactly Hermitian. The matrices here are small; the transform costs
    `O(q D**2)` for dimension D on q qubits.
    """
    from nwqlib.operators import ingest_pauli
    from nwqlib.subroutines.pauli_decomposition import decompose_matrix_to_pauli

    # shortcut: dense assembly and an O(q D**2) transform suit small networks; a larger network would need the
    # Pauli terms of each connector built directly.
    decomposition = decompose_matrix_to_pauli(matrix)
    if not decomposition.terms:
        return None
    return ingest_pauli(tuple((term.label, term.coefficient) for term in decomposition.terms),
                        num_qubits=decomposition.num_qubits)


def _pauli_cartesian(dissipation, hamiltonian, weights):
    """Build `A = L + iH` from Pauli sums of L and H, with the exact weighted lower bound of the stored L."""
    from nwqlib.operators.inputs import _cartesian_input

    parts = [_pauli_sum(dissipation), _pauli_sum(hamiltonian)]
    computed = None if parts[0] is None else _stored_lower_bound(parts[0], weights)
    return _cartesian_input(parts, computed=computed)


def _stored_lower_bound(part, weights):
    """Return a lower bound of the smallest eigenvalue of the operator that a real Pauli sum represents.

    The bound holds for the matrix that the stored binary64 coefficients
    define, which LCHS uses, rather than for the matrix they were computed
    from, whose rounding can leave a slightly negative eigenvalue where L
    is zero.

    **Stored matrix.** A word with X mask x, Z mask z and `y = popcount(x & z)`
    Y factors is `i**y X**x Z**z`, so it sends basis vector j to
    `i**y (-1)**popcount(z & j)` times basis vector `j ^ x`. A real
    coefficient on a word with even y gives a real symmetric matrix, with
    `i**y = (-1)**(y/2)`. For each x, the entries `L[j ^ x, j]` over all j
    are therefore the unnormalized Walsh-Hadamard transform, over z, of the
    coefficients times `(-1)**(y/2)`. The matrix is exactly symmetric, so
    `L[j ^ x, j]` is also the entry of row j in column `j ^ x`. A word with
    odd y has an imaginary matrix, outside this construction, and gives
    None, which leaves LCHS its structural bound.

    **Bound.** For positive weights w, `W^-1 L W` with `W = diag(w)` has the
    eigenvalues of L, and its Gershgorin discs give
    `lambda_min(L) >= min_i (L[i, i] - sum_{k != i} |L[i, k]| w_k / w_i)`.
    With the weights `sqrt(m)` on mass coordinates and 1 elsewhere, the
    diagonal entries of a dashpot between two masses cancel its
    off-diagonal ones in the weighted rows of the matrix before rounding. The
    rounding of the dense entries and then of the Pauli coefficients can
    leave such a row slightly negative, and the bound keeps that value. The
    inequality holds for any positive binary64 weights, so their rounding
    costs nothing. For L with only I and Z words, the rows have no
    off-diagonal entries, and their smallest bound is the smallest
    eigenvalue of the stored matrix. The function still returns 0.0 when
    that eigenvalue is positive, as below.

    **Arithmetic.** Every binary64 number is `n / 2**k` exactly. The
    coefficients over their common denominator and the weights over theirs
    become integers. The words are grouped by X mask, and each group fills
    one integer vector of length D that is transformed in `O(D log D)` exact
    additions, added to the row bounds and dropped before the next group.
    For W words and F distinct X masks this takes `O(W + F D log D)` work
    and `O(W + D)` scratch memory. The row bounds are compared as exact
    fractions. A non-negative minimum gives 0.0, so no decay is claimed
    beyond the PSD premise. A negative one is rounded down once, so the
    result stays a lower bound.

    Args:
        part (OperatorInput): The Pauli sum of L, with real coefficients.
        weights (Sequence[float]): Positive weights, one per coordinate of
            the padded dimension.

    Returns:
        bound (float | None): 0.0 or a negative lower bound, or None for a
            word with an odd number of Y factors.
    """
    from nwqlib.operators.cartesian import _outward

    table = part.pauli_terms()
    dimension = 1 << table.num_qubits
    ratios = [float(c).as_integer_ratio() for c in table.coefficients.real]
    denominator = max(den for _, den in ratios)
    # The (z, integer coefficient) pairs of each X mask.
    groups = {}
    for x, z, (num, den) in zip(table.x[:, 0], table.z[:, 0], ratios, strict=True):
        x, z = int(x), int(z)
        y = (x & z).bit_count()
        if y % 2:
            return None
        groups.setdefault(x, []).append((z, (-1) ** (y // 2) * num * (denominator // den)))
    weight_ratios = [float(w).as_integer_ratio() for w in weights]
    weight_denominator = max(den for _, den in weight_ratios)
    scaled = [num * (weight_denominator // den) for num, den in weight_ratios]
    # margins[j] / (denominator * scaled[j]) is the weighted Gershgorin bound of row j.
    margins = [0] * dimension
    for x, terms in groups.items():
        # One dense vector at a time, so scratch memory stays O(W + D) for W words.
        entries = [0] * dimension
        for z, value in terms:
            entries[z] = value
        half = 1
        while half < dimension:
            for start in range(0, dimension, 2 * half):
                for i in range(start, start + half):
                    entries[i], entries[i + half] = entries[i] + entries[i + half], entries[i] - entries[i + half]
            half *= 2
        for j, entry in enumerate(entries):
            margins[j] += entry * scaled[j] if x == 0 else -abs(entry) * scaled[j ^ x]
    lowest = min(Fraction(margin, denominator * weight) for margin, weight in zip(margins, scaled, strict=True))
    return 0.0 if lowest >= 0 else _outward(lowest, upward=False)


__all__ = ["Connector", "MaxwellArm", "OscillatorNetwork", "Spring"]
