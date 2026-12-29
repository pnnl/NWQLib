# QPE

Quantum phase estimation (QPE) probes the spectrum through a state you prepare. For a Hamiltonian $H$, the energy components present in that state contribute to the signal $\langle\psi|e^{-ip\tau H}|\psi\rangle$ at power $p$, where $\tau$ is the time step in inverse energy units. In the ideal evolution a state with zero ground-state overlap carries no ground-energy signal.

[Choose an estimator](#choose-an-estimator-and-budget) · [Check aliasing](#check-the-energy-range) · <span class="section-links"><a id="quantum-phase-and-energy-estimation"></a><a id="choose-an-estimator"></a><a id="inputs"></a><a id="meaning-of-the-result"></a><a id="intervals-and-verification"></a><a id="scientific-choices-and-actual-cost"></a><a id="classical-execution"></a><a id="inspect-the-circuits-and-their-resources"></a><a id="time-step-and-energy-range"></a><a id="how-the-signal-is-measured"></a><a id="product-formula-powers"></a><a id="step-counts-of-rwpe-and-sampled-settings"></a><a id="qcels"></a><a id="qcels-fit"></a><a id="qcels-validity"></a><a id="qcels-schedule"></a><a id="qcels-aliasing"></a><a id="qcels-zero-signal"></a><a id="qcels-reanalysis"></a><a id="spe"></a><a id="overlap-bound-and-filter-domain"></a><a id="grid-scan-and-the-search-guarantee"></a><a id="rfe"></a><a id="default-workload-and-the-sample-bound"></a><a id="rwpe"></a><a id="feedback-sign"></a><a id="verify-a-result"></a><a id="clustering-tolerance"></a><a id="reference-data-and-work-limits"></a><a id="continuation-and-saved-evidence"></a><a id="measured-evidence"></a><a id="limits"></a><a id="implementation-map"></a><a id="source-and-code-map"></a><a id="references"></a></span>[Full QPE guide](qpe_guide.md) · [API](../api/algorithms/qpe.md)

## Estimate one energy

This [local Aer example](../quickstart.md#install) uses quantum complex exponential least squares (`QCELS`) to fit one frequency. The initial state is an eigenvector, so the signal contains one frequency.

```python
from nwqlib import Eigenproblem, plan, solve
from nwqlib.algorithms.qpe import QCELS

problem = Eigenproblem(A=[[0.2, 0.0], [0.0, 0.7]])
method = QCELS(initial_state=[1, 0])
result = solve(problem, method=method, seed=7)
print(round(result.eigenvalue, 6), round(result.phase, 6))
```

```text
0.2 0.871429
```

The energy is in the units of `A`. The phase is in turns. For this input the automatic step is about 4.039 in inverse energy units. For $U=e^{-i\tau H}$, energy $E$ gives phase $(-\tau E/(2\pi))\bmod 1$. Replacing the initial state with `[0, 1]` selects the other eigenvalue, 0.7, although the smallest energy of the matrix remains 0.2.

## Choose an estimator and budget

Import from `nwqlib.algorithms.qpe`. The table uses default schedules and `shots=N` for QCELS, SPE and RFE.

| Method | What it estimates for a Hamiltonian | Requested shots |
| --- | --- | --- |
| [QCELS](qpe_guide.md#qcels) | One fitted frequency. Check the [overlap assumptions](qpe_guide.md#qcels-validity) before using the accuracy results. | $22N$ |
| [SPE](qpe_guide.md#spe), statistical phase estimation | Lowest populated energy from a threshold crossing. Supply `overlap_lower_bound` on the target probability. | $64N$ |
| [RFE](qpe_guide.md#rfe), randomized Fourier estimation | Grid frequency with the largest sampled Fourier magnitude. Multiple peaks can tie. | $194N$ |
| [RWPE](qpe_guide.md#rwpe), random-walk phase estimation | Mean of an updated Gaussian model. The reported interval describes that model. | One per feedback step, 14 steps by default |

Without `shots` the first three methods use exact readout on a compatible simulator, without shot sampling and subject to numerical rounding. SPE and RFE still draw powers. Repeated draws combine into a larger request at the same setting. [Inspect the schedule](qpe_guide.md#scientific-choices-and-actual-cost) before submitting it.

## Check the planned sampling cost

Compare 100 shots per QCELS setting with 100 per RFE quadrature draw. Planning submits no jobs.

```python
from nwqlib.algorithms.qpe import RFE

for choice in (method, RFE(initial_state=[1, 0])):
    selected = plan(problem, method=choice, shots=100, seed=7)
    print(selected.measurements.requested_shots)
```

QCELS uses 11 powers, with one real and one imaginary measurement per power. At 100 shots per setting it requests 2,200 shots. RFE requests 19,400 shots because each of 97 draws uses two quadratures. Drawing a power three times requests 300 shots per quadrature at that power. Check this combined request against the backend limit.

The largest controlled power affects circuit cost independently of the shot count. With dense input, a [CX count](qpe_guide.md#inspect-the-circuits-and-their-resources) can be unavailable even when the number of shots is known.

## Check the energy range

For the integer powers used by QCELS, SPE and RFE, energies separated by $2\pi/\tau$ give the same phase. Increasing the number of shots cannot distinguish these energies. Check [the time step and energy range](qpe_guide.md#time-step-and-energy-range) before interpreting a fitted value. For a completed QCELS calculation you can refine the fit on the same observations. Inspect the search size and the answer together.

```python
refined = result.analyze(grid_size=8192)
print(result.fit.effective_grid, refined.fit.effective_grid)
print(result.eigenvalue, refined.eigenvalue)
```

This fit stays near 0.2 on both grids. That agreement checks sensitivity to the grid. It gives no independent evidence that the state overlaps the ground state. For a superposition, inspect the [conditions for a single-frequency fit](qpe_guide.md#qcels-validity).

For a supplied unitary, use [`SpectralEstimation`](qpe_guide.md#inputs) and read `result.phase`. Recovering an energy also requires a choice of logarithm branch. RWPE needs a Hamiltonian. For SPE with $\tau>0$ and $\tau \lvert E\rvert<\pi/2$ for every populated energy, the signed eigenangle is $-\tau E$. The lowest angle of $e^{-i\tau H}$ then corresponds to the **highest** populated energy. Check the [filter domain](qpe_guide.md#overlap-bound-and-filter-domain). Pass $H$ directly to target the low-energy edge.

## Interpret a difficult spectrum

| Task | Where to start |
| --- | --- |
| Choose a longer evolution window | [QCELS powers and time controls](qpe_guide.md#qcels-schedule) |
| Several energies fit the observations | [Aliasing diagnostics](qpe_guide.md#qcels-aliasing) |
| Interpret a reported interval | [Phase wrapping and sampling uncertainty](qpe_guide.md#intervals-and-verification) |
| Check the result against the spectrum | [Reference data and verification cost](qpe_guide.md#reference-data-and-work-limits) |
| Estimate the cost of high powers | <span class="section-links"><a id="numerical-scope-and-planning-limits"></a><a id="work-count-of-the-qcels-analysis"></a><a id="memory-during-planning-and-preparation"></a><a id="commutator-count-and-common-step"></a><a id="dense-powers"></a></span>[Work and memory limits](qpe_limits.md) |
| Resume feedback after an interruption | [RWPE continuation and saved data](qpe_guide.md#continuation-and-saved-evidence) |
| Trace a formula to its implementation | [Sources and code](qpe_guide.md#source-and-code-map) |
