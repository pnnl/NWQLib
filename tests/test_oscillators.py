"""Passive oscillator networks posed as LinearDynamics, checked against closed forms of their motion.

Expected motions come from the physical equations, not from the builder: reduced-mass and Laplace-transform
solutions of small networks, and an independent Laplace inversion of the hereditary equation of motion for the
pulled standard linear solid of Schade et al. (2026), arXiv:2609.20721v2, p. 3, Eqs. (11)-(12).
"""

from dataclasses import replace
from fractions import Fraction
import math

import numpy as np
import pytest
from qiskit.quantum_info import SparsePauliOp

from nwqlib import plan, solve
from nwqlib.algorithms import LCHS
from nwqlib.algorithms.lchs import LCHSRefinement, SampledPairs, Trotter
from nwqlib.problems.oscillators import Connector, MaxwellArm, OscillatorNetwork, Spring

EPS = np.finfo(float).eps
# One mass of 2 kg on a spring of 8 N/m in parallel with a Maxwell arm of 6 N/m and 4 N s/m.
PULLED = OscillatorNetwork(masses=[2.0], connectors=[Connector(head=0, bodies=[Spring(8.0), MaxwellArm(6.0, 4.0)])])
# Masses 2 and 6 kg joined head 0 to tail 1 by a spring of 1.5 N/m and a dashpot of 3 N s/m.
TWO_MASSES = OscillatorNetwork(masses=[2.0, 6.0], connectors=[Connector(head=0, tail=1, bodies=[Spring(1.5)], dashpot=3.0)])


def _bounds(selected, *stages):
    """Sum of the named physical L2 error bounds of a Plan or verification, in sqrt(J)."""
    values = {item.fact.quantity: item.fact.value for item in selected}
    return sum(values[stage].value for stage in stages)


def _classical(problem, output=None):
    """Plan and solve the default kernel and quadrature at approx_tol 1e-6 classically, returning (Result, delta)."""
    selected = plan(problem, method=LCHS(make_l_psd=False, approx_tol=1e-6), output=output, execution="classical")
    return solve(selected), _bounds(selected.facts, "kernel_approximation", "k_quadrature")


@pytest.mark.parametrize("bodies, dashpot, preload, memory, motion", [
    # mu y'' + 3 y' + 1.5 y = 0 with mu = 3/2 is critically damped at rate 1.
    ([Spring(1.5)], 3.0, {0: 0.375}, None,
     lambda t: ((0.25 + 0.75*t)*math.exp(-t), (0.5 - 0.75*t)*math.exp(-t), [1.5*(0.25 + 0.75*t)*math.exp(-t)])),
    # Eliminating the arm force from mu w' = -1.5 w - 0.75 y - f_1 and f_1' = 0.75 w - 2 f_1 gives (d/dt + 1)^3 y = 0.
    # One dashpot shared by two bodies counts once; a dashpot repeated per body changes this motion.
    ([Spring(0.75), MaxwellArm(0.75, 0.375)], 1.5, {0: 0.1875}, {1: -0.1875},
     lambda t: ((0.25 + 0.75*t + 0.375*t*t)*math.exp(-t), (0.5 - 0.375*t*t)*math.exp(-t),
                [0.75*(0.25 + 0.75*t + 0.375*t*t)*math.exp(-t), (-3/16 + 9*t/16 - 9*t*t/32)*math.exp(-t)])),
], ids=["spring", "spring_and_arm"])
def test_signed_two_mass_connector_follows_its_reduced_mass_motion(bodies, dashpot, preload, memory, motion):
    # Elongation y = x_0 - x_1 with rate w; the centre of mass moves at V = 1/8 m/s, so v_0 = V + 3w/4 and
    # v_1 = V - w/4. At release y = 1/4 m and w = 1/2 m/s. A reversed sign of the incidence row, a wrong mass
    # factor or a dashpot counted per body moves a signed velocity or force by far more than delta.
    network = replace(TWO_MASSES, connectors=[Connector(head=0, tail=1, bodies=bodies, dashpot=dashpot)])
    problem = network.dynamics(1.3, velocities=[0.5, 0.0], preload=preload, memory=memory)
    result, delta = _classical(problem)
    _, w, forces = motion(1.3)
    stiffness = np.array([body.stiffness for body in bodies])
    expected = np.concatenate([np.sqrt([2.0, 6.0])*[0.125 + 0.75*w, 0.125 - 0.25*w], np.array(forces)/np.sqrt(stiffness)])
    # delta bounds the finite LCHS sum against the exact solution; 1e-12 ||u0|| is a binary64 window for evaluating
    # a few thousand branch terms, far below delta.
    window = delta + 1e-12*np.linalg.norm(problem.initial_state.physical_vector())
    assert np.linalg.norm(result.solution - expected) <= window


def test_step_force_on_resting_standard_linear_solid_and_its_stationary_body_source():
    # m = 3 kg, equilibrium spring 1 N/m and Maxwell arm 8 N/m, 8/3 N s/m (rate 3/s), at rest with relaxed
    # forces. A step force F gives V(s) = F (s + 3)/(3 (s + 1)^3), so v = F (t + t^2) e^-t / 3,
    # x = F [1 - (1 + t + t^2/3) e^-t] and f_1 = 4 F t^2 e^-t / 3.
    network = OscillatorNetwork(masses=[3.0], connectors=[Connector(head=0, bodies=[Spring(1.0), MaxwellArm(8.0, 8/3)])])
    force, t = 0.7, 1.5
    problem = network.dynamics(t, memory={}, applied_force=[force])
    selected = plan(problem, method=LCHS(make_l_psd=False, approx_tol=1e-6), execution="classical")
    result = solve(selected)
    # The Duhamel stage of a constant source is unknown at planning; refinement evaluates it.
    _, refined = result.verify(checks=LCHSRefinement(components=("duhamel",)))
    delta = _bounds(selected.facts, "kernel_approximation", "k_quadrature") + _bounds(refined, "duhamel_quadrature")
    v = force*(t + t*t)*math.exp(-t)/3
    x = force*(1 - (1 + t + t*t/3)*math.exp(-t))
    arm = 4*force*t*t*math.exp(-t)/3
    expected = np.array([math.sqrt(3.0)*v, x, arm/math.sqrt(8.0)])
    window = delta + 1e-12*math.hypot(force, 1.0)*t  # ||u(T)|| <= T ||chi|| for a passive start at rest
    assert np.linalg.norm(result.solution - expected) <= window

    # With v = 0, f_inf = 1 N, f_1 = 2 N, F = 3 N and arm source b_1 = f_1/eta_1 = 3/4 m/s, Newton's law and both
    # force laws have zero rate, so C u0 = chi. Each row is a two-term product of rounded square roots.
    steady = network.dynamics(t, preload={0: 1.0}, memory={1: 2.0}, applied_force=[3.0], elongation_rate={1: 0.75})
    generator, state = steady.A.dense_array(), steady.initial_state.physical_vector()
    np.testing.assert_allclose(generator @ state, steady.source.physical_vector(), rtol=0,
                               atol=16*EPS*np.abs(generator*state).max())


def test_pulled_standard_linear_solid_kinetic_energy_matches_the_hereditary_reference():
    # Pulled at 0.25 m/s for 0.4 s from rest and released moving. The hereditary equation, solved by Laplace
    # inversion at 55 digits without any memory variable, gives 0.0469995898803013 J at 1.2 s.
    problem = PULLED.dynamics(1.2, velocities=[0.25], history=[(0.4, [0.25])])
    result, delta = _classical(problem, output=PULLED.energy(masses=[0]))
    norm = np.linalg.norm(problem.initial_state.physical_vector())
    # Passivity keeps ||u(T)|| <= ||u0||, so |u'Ou' - uOu| <= ||O|| (2 ||u0|| delta + delta^2) with ||O|| = 1/2.
    bound = 0.5*(2*norm*delta + delta**2) + 1e-12*0.5*norm**2
    assert abs(result.value - 0.0469995898803013) <= bound


def test_maxwell_memory_relaxes_through_relative_motion_and_rest():
    # Arm k = 4 N/m, eta = 2 N s/m (rate 2/s) from head 1 to tail 0, starting at 1 N. The connector lengthens at
    # v_1 - v_0 = -0.5 m/s for 0.25 s, giving 2 exp(-0.5) - 1 N, then relaxes for 0.75 s at rest. A reversed tail
    # sign or a memory that does not relax while the masses rest changes the result.
    network = OscillatorNetwork(masses=[1.0, 2.0], connectors=[Connector(head=1, tail=0, bodies=[MaxwellArm(4.0, 2.0)])])
    forces = network.release_forces(memory={0: 1.0}, history=[(0.25, [1.0, 0.5]), (0.75, [0.0, 0.0])])
    # A few correctly rounded exp/expm1 calls and products, amplified about sixfold by the cancellation in
    # 2 exp(-0.5) - 1, stay far below 1e-13 relative.
    assert forces[0] == pytest.approx(math.exp(-1.5)*(2*math.exp(-0.5) - 1), rel=1e-13, abs=0)


@pytest.mark.parametrize("build, message", [
    (lambda: Spring(0.0), "positive"),
    (lambda: Connector(head=0, bodies=[Spring(1.0)], dashpot=-0.5), "non-negative"),
    (lambda: OscillatorNetwork(masses=[1.0], connectors=[Connector(head=0, tail=1, bodies=[Spring(1.0)])]),
     "names mass 1"),
    (lambda: PULLED.dynamics(1.0, memory={}, preload={1: 0.4}), "give its initial force as memory"),
    (lambda: PULLED.dynamics(1.0, velocities=[0.25]), "depends on the past motion"),
], ids=["zero_stiffness", "negative_dashpot", "missing_mass", "arm_force_as_preload", "arm_without_memory"])
def test_invalid_physical_data_is_refused(build, message):
    with pytest.raises(ValueError, match=message):
        build()


def test_pauli_representation_holds_the_dense_generator_and_zero_padding():
    # Three coordinates pad to four. Each coefficient carries at most q = 2 half-sum roundings and each
    # reconstructed entry sums D = 4 words, so 4 (q + D) unit roundoffs of the largest entry cover the rounding.
    arguments = dict(velocities=[0.5, -0.2], preload={0: 0.375}, applied_force=[0.3, -0.1], elongation_rate={0: 0.2})
    dense = TWO_MASSES.dynamics(0.8, **arguments)
    compact = replace(TWO_MASSES, representation="pauli").dynamics(0.8, **arguments)
    parts = compact.A.cartesian_parts()
    represented = sum(scale*SparsePauliOp.from_list(part.pauli_terms().labels()).to_matrix()
                      for scale, part in ((1, parts.dissipative), (1j, parts.hamiltonian)))
    expected = np.zeros((4, 4))
    expected[:3, :3] = dense.A.dense_array()
    np.testing.assert_allclose(represented, expected, rtol=0, atol=4*(2 + 4)*EPS*np.abs(expected).max())
    # Padding the vectors copies the same computed values and appends an exact zero.
    for name in ("initial_state", "source"):
        np.testing.assert_array_equal(getattr(compact, name).physical_vector(),
                                      np.append(getattr(dense, name).physical_vector(), 0.0))


@pytest.mark.parametrize("masses, bodies, diagonal", [
    ("all", "all", [0.5, 0.5, 0.5, 0.0]),
    ([1], (), [0.0, 0.5, 0.0, 0.0]),
    ((), [0], [0.0, 0.0, 0.5, 0.0]),
])
def test_pauli_energy_outputs_vanish_on_padding(masses, bodies, diagonal):
    # Energy projectors halved have dyadic Pauli coefficients, so the represented matrix is exact. The total energy
    # must not be I/2, which would give the empty padding coordinate half a joule per unit amplitude.
    output = replace(TWO_MASSES, representation="pauli").energy(masses=masses, bodies=bodies)
    matrix = SparsePauliOp.from_list(output.observable.pauli_terms().labels()).to_matrix()
    np.testing.assert_array_equal(matrix, np.diag(diagonal))
    assert output.unit.symbol == "J"


# Three masses in a chain with springs, Maxwell arms and dashpots between them, so L has X words.
CHAIN = OscillatorNetwork(masses=[1.0, 2.0, 1.5], connectors=[
    Connector(head=0, bodies=[Spring(4.0), MaxwellArm(3.0, 2.0)]),
    Connector(head=1, tail=0, bodies=[Spring(2.0)], dashpot=0.5),
    Connector(head=2, tail=1, bodies=[MaxwellArm(5.0, 1.0)], dashpot=0.3),
    Connector(head=2, dashpot=0.4)])


def _weighted_row_bound(part, masses):
    """Weighted Gershgorin bound of the matrix a real Pauli sum stores, from each word's action on each basis vector.

    Word (x, z) with y = popcount(x & z) sends basis vector j to i**y (-1)**popcount(z & j) times basis vector j ^ x.
    The matrix is filled in rational arithmetic, and row i gives L[i, i] - sum_k |L[i, k]| w_k / w_i with weights
    sqrt(m) on masses and 1 elsewhere. This direct action is independent of the builder's grouped transforms.
    """
    table = part.pauli_terms()
    size = 1 << table.num_qubits
    stored = [[Fraction(0)] * size for _ in range(size)]
    for x, z, c in zip(map(int, table.x[:, 0]), map(int, table.z[:, 0]), table.coefficients, strict=True):
        y = (x & z).bit_count()
        assert y % 2 == 0 and c.imag == 0
        for j in range(size):
            stored[x ^ j][j] += (-1)**(y//2 + (z & j).bit_count())*Fraction(float(c.real))
    weights = [Fraction(math.sqrt(m)) for m in masses] + [Fraction(1)]*(size - len(masses))
    return min(stored[i][i] - sum(abs(stored[i][k])*weights[k] for k in range(size) if k != i)/weights[i]
               for i in range(size))


@pytest.mark.parametrize("network, dynamics, bound", [
    # L = 1.5 |10><10| on two qubits, a scaled projector whose smallest eigenvalue is exactly 0.
    (PULLED, dict(velocities=[0.25], history=[(0.4, [0.25])]), 0.0),
    # Relaxation rates 1/3, 1/7, 1/11 and 1/13 1/s: rounding of the Pauli coefficients leaves -2**-57 on the
    # mass coordinate. The structural bound of the same coefficients would shift L by 0.172 1/s.
    (OscillatorNetwork(masses=[2.0], connectors=[Connector(head=0, bodies=[MaxwellArm(1.0, eta) for eta in (3, 7, 11, 13)])]),
     dict(velocities=[0.25], memory={}), -2.0**-57),
    # A dashpot between unequal masses. The structural bound is -1.37 1/s; rounding leaves this tiny negative row.
    (TWO_MASSES, dict(velocities=[0.5, 0.0], preload={0: 0.375}), -3.6586115887087514e-17),
    # The stored rows of the chain have zero weighted margin exactly; its structural bound is -3.56 1/s.
    (CHAIN, dict(velocities=[0.1, 0.0, -0.3], memory={}), 0.0),
    # Masses 9, 4, 1 kg: L = diag(1/4, 1/4, 1) with -1/2 joining coordinates 1 and 2, stored as dyadic words with
    # c_XX = c_YY = -1/4. The phase of YY cancels them on 0<->3 and adds them on 1<->2, and weights (3, 2, 1, 1) give
    # rows of margin 1/4, 0, 0, 0. A wrong YY phase leaves -1/2 on 0<->3 and a row of margin -3/2.
    (OscillatorNetwork(masses=[9.0, 4.0, 1.0], connectors=[Connector(head=1, tail=2, dashpot=1.0),
                                                           Connector(head=0, dashpot=2.25)]),
     dict(velocities=[0.1, 0.0, -0.2]), 0.0),
    # Six 1 kg masses, each grounded by a 1 N s/m dashpot, with dashpots of 0.1, 0.3, 0.2 and 0.4 N s/m joining
    # masses 0-1, 2-3, 4-5 and 1-2. Every physical row has margin about 1 1/s. Rounding couples the padding
    # coordinates (L[6, 6] = 2**-54, L[7, 7] = 0, L[6, 7] = -2**-57), so only padding row 7 is negative, at -2**-57,
    # and a bound over the physical rows alone would report 0.
    (OscillatorNetwork(masses=[1.0]*6, connectors=[
        *(Connector(head=p, dashpot=1.0) for p in range(6)),
        Connector(head=0, tail=1, dashpot=0.1), Connector(head=2, tail=3, dashpot=0.3),
        Connector(head=4, tail=5, dashpot=0.2), Connector(head=1, tail=2, dashpot=0.4)]),
     dict(velocities=[0.1]*6), -2.0**-57),
], ids=["projector", "rounded_four_arms", "two_masses", "chain", "dyadic_phase", "padding_row"])
def test_pauli_dissipator_carries_the_exact_lower_bound_of_its_stored_matrix(network, dynamics, bound):
    compact = replace(network, representation="pauli")
    problem = compact.dynamics(1.0, **dynamics)
    parts = problem.A.cartesian_parts()
    assert (parts.computed_lower_bound, parts.dissipative_lower_bound) == (bound, None)
    exact = _weighted_row_bound(parts.dissipative, network.masses)
    if bound < 0:
        # Rounded down once: a lower bound whose next binary64 number up is no longer one.
        assert Fraction(bound) <= exact < Fraction(math.nextafter(bound, math.inf))
    else:
        assert exact >= 0
    # make_l_psd=False plans with a zero bound; a negative one needs the default shift, here of its magnitude only.
    method = LCHS(make_l_psd=bound < 0, estimator=SampledPairs(), ham_evo=Trotter(steps=4, order=2))
    selected = plan(problem, method=method, output=compact.energy(masses=[0]), shots=100, seed=1)
    assert (selected.reconstruction.psd_shift, selected.reconstruction.psd_premise) == (-bound, "certified_bound")


def test_computed_lower_bound_stays_certified_through_save_and_load(tmp_path):
    from nwqlib._choice_archive import ArchiveFiles, load_plan, save_plan
    from nwqlib.algorithms.lchs.primary_records import ASSERTED_L_BOUNDS
    from nwqlib.operators import ingest_cartesian
    compact = replace(CHAIN, representation="pauli")
    problem = compact.dynamics(1.0, velocities=[0.1, 0.0, -0.3], memory={})
    method = LCHS(make_l_psd=False, estimator=SampledPairs(), ham_evo=Trotter(steps=4, order=2))
    settings = dict(method=method, output=compact.energy(masses="all", bodies="all"), shots=100, seed=1)
    chosen = plan(problem, **settings)
    files = ArchiveFiles(tmp_path, 8_000_000)
    restored = load_plan(save_plan(chosen, files), files)
    parts = restored.problem.A.cartesian_parts()
    assert (parts.computed_lower_bound, parts.dissipative_lower_bound) == (0.0, None)
    replanned = plan(restored.problem, **settings)
    assert replanned == chosen and replanned.reconstruction.psd_premise == "certified_bound"
    assert ASSERTED_L_BOUNDS not in replanned.assumptions and ASSERTED_L_BOUNDS not in str(replanned)
    # The same value stated by a caller is an assertion, so it is a different input with its own identifier.
    stated = ingest_cartesian(parts.dissipative, parts.hamiltonian, dissipative_lower_bound=0.0)
    assert stated.reference.identity != restored.problem.A.reference.identity
