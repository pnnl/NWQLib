# Energy of a damped oscillator network

How much kinetic energy does a mass have after it is released from a viscoelastic mount? A Maxwell arm, a spring in series with a dashpot, can still exert force after the pulling stops. Its force at release depends on how the mass was loaded. An `OscillatorNetwork` uses that history to build a [linear dynamics problem](problems.md) for [LCHS](algorithms/lchs.md).

## Compute the kinetic energy after release

The mount below connects a 2 kg mass to a fixed wall. A spring of stiffness 8 N/m acts in parallel with a Maxwell arm of stiffness 6 N/m and viscosity 4 N s/m. Both start relaxed. Pull the mass at 0.25 m/s for 0.4 s and release it at that velocity. The requested energy is the kinetic energy of the mass 1.2 s after release.

```python
from nwqlib import solve
from nwqlib.algorithms import LCHS
from nwqlib.problems.oscillators import Connector, MaxwellArm, OscillatorNetwork, Spring

## Define the material and its connection to ground
mount = Connector(head=0, bodies=(Spring(stiffness=8.0), MaxwellArm(stiffness=6.0, viscosity=4.0)))
network = OscillatorNetwork(masses=(2.0,), connectors=(mount,))

## Specify the loading history and velocity at release
pull = [(0.4, (0.25,))]
problem = network.dynamics(time=1.2, velocities=(0.25,), history=pull)
kinetic = network.energy(masses=(0,))

## Evaluate the LCHS sum and report energy in joules
method = LCHS(approx_tol=1e-6, make_l_psd=False)
result = solve(problem, method=method, output=kinetic, execution="classical")
print(f"{result.value:.8f} J")
```

The example gives **0.04699958 J**. The equation of motion for the same loading history gives 0.04699959 J. Here `execution="classical"` evaluates the finite LCHS sum on the host. For a circuit run, choose the tolerance and backend using the [LCHS guide](algorithms/lchs_guide.md#solve-a-linear-ode). The circuit costs below use the default tolerance.

## Specify forces and choose an energy

A `Spring` exerts a force equal to its stiffness times its extension. The force of a Maxwell arm decays while its ends are held fixed. In this example the displacement at release is 0.1 m, so the parallel spring exerts 0.8 N. Integrating the Maxwell response over the pull gives 0.45118836 N in the arm. If those forces are already known, the equivalent initialization is

```python
import math

arm_force = 4.0 * 0.25 * -math.expm1(-(6.0 / 4.0) * 0.4)
problem = network.dynamics(
    time=1.2, velocities=(0.25,), preload={0: 0.8}, memory={1: arm_force}
)
```

The history determines forces. The separate `velocities` argument gives the mass velocities at release and defaults to zero. In the example, passing 0.25 m/s there means the mass is still moving when released. To start with all Maxwell arms relaxed and no loading history, pass `memory={}`.

If you supply both a memory and a history, the memory gives the forces at the **start** of the first interval. To include a waiting period, add an interval with zero velocity. The Maxwell force continues to decay during that interval.

Body indices follow connector order and then the order of the bodies on each connector. For this mount, `network.energy(bodies=(0,))` selects the energy in the parallel spring and `network.energy(bodies=(1,))` selects the energy in the Maxwell spring. Use `network.energy(masses="all", bodies="all")` for the total energy still stored in the masses and springs. Energy converted to heat in a dashpot leaves that total.

For a connector between two moving masses, its signed extension rate is the velocity of its `head` minus the velocity of its `tail`. A grounded connector has a stationary tail. A connector's `dashpot` sets the viscosity of an instantaneous damper across those same endpoints. To apply a constant force after release, pass `applied_force` to `dynamics` with one value in newtons per mass.

The energy coordinates of [Schade et al. (2026)](https://arxiv.org/pdf/2609.20721v2#page=6) are $\sqrt{m_p}v_p$ for mass $p$ and $f_j/\sqrt{k_j}$ for each spring or Maxwell arm of stiffness $k_j$ carrying force $f_j$ (p. 6, Eqs. 33–38). Half the sum of squared magnitudes over the selected coordinates gives their energy in joules (p. 8, Eqs. 54–55).

For the fraction of the stored energy in a subsystem, divide its energy by the total physical energy when that total is positive. This also works with the Pauli representation, where an approximate evolution can move amplitude into a padding coordinate. Both physical energy outputs exclude padding.

## Circuit cost for this example

For a network with $M$ masses and $B$ spring or Maxwell bodies, the model has $M+B$ physical coordinates. `OscillatorNetwork.dynamics` assembles a dense matrix in these coordinates. Selecting `representation="pauli"` converts its parts to Pauli sums on a power-of-two space, so the classical construction still needs memory proportional to $(M+B)^2$.

At the default LCHS tolerance, the dense representation gives a 10-qubit circuit with a pre-routing estimate of 1,006,902 CX gates. Its exact statevector expectation on Aer gives 0.04708746 J. The difference from the physical reference, 0.00008787 J, comes from the finite LCHS approximation.

For this passive, undriven example the norm of the physical state cannot exceed its initial value $\lVert u_0\rVert$. If the finite sum approximates the state to within $\delta$ in that norm, the error in any selected energy is at most $\lVert u_0\rVert\delta+\delta^2/2$. Using the sum of the physical kernel and quadrature bounds for $\delta$ gives 0.00229 J at the default tolerance and $2.38\times10^{-7}$ J at `approx_tol=1e-6`. These bounds cover the finite-sum approximation with exact branch evolutions.

With `representation="pauli"` the same network can use [sampled branch pairs](algorithms/lchs_evolution.md#sampled-branch-pairs). Each sampled row uses a three-qubit circuit with four second-order product-formula steps. The example takes one shot for each of 16 independent rows on the local simulator.

```python
from nwqlib.algorithms.lchs import SampledPairs, Trotter

## Use the same mount and loading history with Pauli operators
compact = OscillatorNetwork(masses=(2.0,), connectors=(mount,), representation="pauli")
moving = compact.dynamics(time=1.2, velocities=(0.25,), history=pull)
sampled = LCHS(estimator=SampledPairs(), ham_evo=Trotter(steps=4, order=2))

## Sample the kinetic energy with one shot per circuit
estimate = solve(moving, method=sampled, output=compact.energy(masses=(0,)), shots=16, seed=1)
print(estimate.value, estimate.pair_estimate.sampling_radius_q)  # joules
```

For this input, the pre-routing upper bound is 148 CX gates per sampled row. The first circuit in the 16-row run used 146 CX gates. The mean over all branch pairs for these four steps is **0.04746912 J**. The difference between that mean and the physical reference is **0.00047 J**.

The 16-shot run gave **0.02942 J** with a 95% sampling radius of **0.15984 J**. Under independent one-shot sampling, 20,000 rows would give a sampling radius of **0.00452 J** about the four-step mean. The result also reports a conservative deterministic bias bound, `pair_estimate.bias_q`, of 0.86304 J. Adding that bound to the sampling radius gives `pair_estimate.radius_q`, or 1.02288 J for 16 rows. Increasing the number of rows at fixed evolution settings reduces only the sampling contribution.

## Damping between masses in the Pauli representation

With `representation="pauli"`, LCHS receives the damping part $L$ of the generator as binary64 Pauli coefficients. Rounding can leave the matrix they define with an eigenvalue slightly below zero. From those coefficients, `dynamics` reconstructs the matrix entries in exact arithmetic and obtains a weighted Gershgorin lower bound on the smallest eigenvalue. For the mount above the bound is zero. A dashpot between two masses couples their coordinates in $L$, as in the following network.

```python
pair = OscillatorNetwork(masses=(2.0, 6.0), representation="pauli", connectors=(
    Connector(head=0, tail=1, bodies=(Spring(stiffness=1.5),), dashpot=3.0),))
pair_problem = pair.dynamics(time=1.0, velocities=(0.5, 0.0), preload={0: 0.375})
print(pair_problem.A.cartesian_parts().computed_lower_bound)
```

```text
-3.6586115887087514e-17
```

Planning uses the larger of this bound and the [structural bound](algorithms/lchs_guide.md#declared-lower-bound) of the same coefficients, $-1.37\,\mathrm{s}^{-1}$. At $T=1$ s the resulting shift of $3.7\times10^{-17}\,\mathrm{s}^{-1}$ leaves the recovery factor unchanged at binary64 precision, while a shift by the structural bound would multiply the sampling radius at that time by $e^{2.73}\approx15$. `plan.reconstruction.psd_premise` reads `"certified_bound"`, because NWQLib computed the bound. Both bounds are negative here, so `LCHS(make_l_psd=False)` refuses the Plan, however small the shift, and the default `make_l_psd=True` is needed. When the larger bound is zero or positive, either setting plans without a shift.

The reference total energy of the two masses and the spring at $T=1$ s is 0.170 J. With 200 rows, four product-formula steps and seed 5, the sampled Result reported a sampling radius of 0.169 J and a deterministic bias bound of 4.25 J (CPython 3.14.10, Qiskit 2.6.2 and Aer 0.18.4 on macOS arm64). Passing the same Pauli parts to `ingest_cartesian` without a lower bound uses the structural bound alone. It gave a sampling radius of 2.59 J and a bias bound of 65.4 J. For a smaller error bound on this example, use the dense representation within its [size limits](algorithms/lchs_guide.md#what-fits-the-default-limits).

See the [oscillator API](api/inputs.md#oscillator-networks) for the full input and output conventions.

## References

Schade, Malte, Sophia Simon, Nathan Wiebe, Scott Keating, Cyrill Bösch, and Andreas Fichtner (2026). *Quantum Simulation of Dissipative Non-Markovian Coupled Classical Oscillators*. [arXiv:2609.20721v2](https://arxiv.org/abs/2609.20721v2).
