# Chebyshev Lanczos guide {#chebyshev-lanczos}

[Estimate an energy from one state](lanczos.md) · [API](../api/algorithms/lanczos.md)

`Lanczos` estimates the lowest eigenvalue of a Hermitian matrix $H$ projected onto a Chebyshev–Krylov trial space. It writes $H=cI+\alpha K$ with the spectrum of $K$ in $[-1,1]$. It obtains the Chebyshev moments $\mu_k=\langle\psi|T_k(K)|\psi\rangle$ of an initial state $\psi$. It forms the Gram matrix $S$ and the projected Hamiltonian on the trial vectors $T_i(K)\psi$, $0\le i<m$, where $m$ is `krylov_dimension`. It returns the lowest eigenvalue of the thresholded pencil $H_{\mathrm{proj}}f=ESf$, where $H_{\mathrm{proj}}$ is the projected Hamiltonian and $f$ is its coefficient vector.

The trial space and the projected matrices follow [Kirby et al. (2023)](https://arxiv.org/abs/2208.00567v4), Sec. 3.1, Eqs. (13)–(19). The shift and rescaling follow [Oumarou et al. (2026)](https://arxiv.org/abs/2603.15552v1), Sec. 2, Eqs. (1) and (4), and the thresholded solve follows [Epperly et al. (2022)](https://arxiv.org/abs/2110.07492v2), Algorithm 1.1.

The result is a projected estimate, without a claim that it identifies the ground state. A full requested dimension does not imply full trial rank or overlap with the ground state.

Use Lanczos when you can prepare one initial state and want the lowest eigenvalue in the Krylov space it generates. Use the [generator-coordinate-inspired method (GCiM)](gcim.md) when you supply the trial states yourself or grow them from a pool of generators, and [quantum phase estimation (QPE)](qpe.md) when you want an eigenphase or energy estimated from controlled time evolution of a prepared state.

```python
from nwqlib import Eigenproblem, solve
from nwqlib.algorithms.lanczos import Lanczos

problem = Eigenproblem(A=[[1.5, -1], [-1, .5]])
method = Lanczos(initial_state=[1, 0], krylov_dimension=2)
result = solve(problem, method=method, seed=7)
print(result.eigenvalue, result.kept_rank)
```

```text
-0.11803398874989468 2
```

The eigenvalues of this matrix are $1\pm\sqrt5/2$. With two kept trial directions the trial space is the whole two-dimensional space, so the projected value equals the lowest eigenvalue $1-\sqrt5/2\approx-0.1180$.

A trial space need not reach the ground state. For example, for $\operatorname{diag}(0,1)$ with initial state $|1\rangle$, the method returns 1 even if the requested Krylov dimension is 2.

Replace `A` and `initial_state` to treat your own operator. The eigenvalue notebook (`examples/gcim_lanczos_qpe_eigenvalue_intro.ipynb`) applies Lanczos, ADAPT-GCiM and quantum complex exponential least-squares (QCELS) to a stretched H4 chain. The [method API](../api/algorithms/lanczos.md) lists every option.

## Execution and readout

By default the moments come from a quantum circuit built from a coefficient preparation (PREP), a signed SELECT of the Pauli terms, a reflection and parity readout. `shots=N` means N shots per elementary setting.

Omitting both `shots` and [`sampling`](#allocate-shots-by-sensitivity) selects exact readout for quantum execution on a compatible backend. The simulator computes the outcome probabilities without shot sampling, subject to numerical rounding. An exact marginal on $q$ measured qubits returns $2^q$ probabilities. These count against the `max_data_bytes` limit of the [Run](../glossary.md#run) (the execution that records the observations and can be saved and reopened) before its circuit is prepared. The simulated state counts against the simulator's memory allowance.

With exact probabilities on a backend that can read several points of one simulated circuit (a trajectory readout), Lanczos prepares the initial walk state once and records the requested moments while it advances the walk, so all degrees through $2m-1$ take $m-1$ walk steps ([Proposition 58](../mathematics.md#r58)). A readout view is a basis change applied to save the probabilities of one moment and undone before the walk continues. In ideal unitary arithmetic, applying and undoing the view preserves the state from which the walk continues. Because the basis-change matrices have binary64 entries, the forward-and-adjoint pair can add the restoration error described under [Compare trajectory and separately prepared moments](#comparing-trajectory-and-separately-prepared-moments).

Sampled execution prepares each moment setting independently. A setting for degree $k$ prepares the reference and the coefficient state and applies $\lfloor k/2\rfloor$ walk steps. For even $k$ it then applies `PREP^dagger` and reads the index register. For odd $k$ it applies the coherent SELECT readout and reads the index and system registers. When the backend returns counts, there is one measurement batch for each degree parity, and it holds one setting per degree.

`execution="classical"` evaluates the Chebyshev recurrence through the same Run and the same analysis. The classical recurrence computes the same ideal Chebyshev moments by a different numerical procedure and runs only when requested explicitly. No execution mode substitutes a reference eigensolve.

A [`Plan`](../glossary.md#plan) is the construction and its costs, computed before any circuit exists. A Lanczos `Plan` for exact probabilities needs a target that declares the `trajectory` readout with the `multi_position` and `views` features. Qiskit Aer's statevector target and the local NWQ-Sim adapter with the CPU backend and the SV simulation method declare them and run such a `Plan`. Targets without them reject the `Plan` before any work. Examples are Aer's counts target, the other NWQ-Sim backend and simulation method pairs (counts only) and the IBM Runtime, IonQ and Nexus targets.

## Inputs and their cost {#choose-input-access-and-understand-its-cost}

`Eigenproblem` holds the Hermitian matrix, and `Lanczos` holds the initial state and the trial space. The inputs follow these rules:

- `krylov_dimension` defaults to `min(8, original_dimension)` and must not exceed `original_dimension`.
- If `initial_state` is omitted, a domain whose dimension is a power of two uses the recorded random product state. A small domain whose dimension is not a power of two uses a normalized complex Gaussian vector in the original coordinates.
- A [Problem](../glossary.md#problem) with an explicit `sector` requires a compatible supplied `initial_state`.
- Planning rejects, with `ApplicabilityError`, a Problem whose `subspace` differs from the Chebyshev trial subspace that planning chooses.
- For original matrix dimension $d$, dense padding uses `trace(A)/d` on dummy coordinates and zeros in the supplied initial state.
- The input state is normalized for the trial space, and its original norm is recorded.
- Moments that are known algebraically are not recorded as measurements.

For a scalar operator $cI$, including $c=0$, the method returns the algebraic value without measurements or circuit stages, even with positive requested shots. The `shots` argument must be `None` or positive, and `shots=0` is not an accepted request.

Classical Lanczos uses dense, CSR, CSC and Pauli input in the supplied representation and in the original dimension, including a three-dimensional problem. It does not convert sparse matrices to dense or pad classical trial vectors. Automatic quantum conversion accepts explicit dense matrices of original dimension at most 16, and compact Pauli inputs keep their supported widths. Quantum conversion of sparse matrices and of explicit dense matrices of larger dimension requires the method option `input_conversion="dense_pauli"`:

```python
from scipy.sparse import csr_matrix
from nwqlib import Eigenproblem, solve
from nwqlib.algorithms.lanczos import Lanczos

problem = Eigenproblem(A=csr_matrix([[1., .2], [.2, -1.]]))
classical = solve(
    problem,
    method=Lanczos(initial_state=[1, 0], krylov_dimension=2),
    execution="classical", seed=7,
)
quantum = solve(
    problem,
    method=Lanczos(initial_state=[1, 0], krylov_dimension=2,
                   input_conversion="dense_pauli"),
    seed=7,
)
print(classical.eigenvalue, quantum.eigenvalue)
```

```text
-1.019803902718558 -1.0198039027185546
```

Both values approximate the lowest eigenvalue $-\sqrt{1.04}$.

`dense_pauli` converts the original input with a block transform of $qD^2$ work, whose arrays are checked against `max_bytes`. Here $q=\max(1,\lceil\log_2 d\rceil)$ is the number of system qubits for original dimension $d$, and $D=2^q$ includes the padding of the quantum embedding. This option does not change the original Problem. Only exact-zero Pauli branches are omitted.

## Read the result

| Field | Meaning |
| --- | --- |
| `eigenvalue` | Lowest physical Ritz value $c+\alpha x$ of the kept pencil, or `None` when unavailable. Here $x$ is the lowest Ritz value of the normalized pencil for $K$, with $c$, $\alpha$ and $K$ defined in the opening paragraph. |
| `eigenvalues` | Physical Ritz values of the kept pencil in ascending order. |
| `kept_rank` | Number of Gram (overlap) eigenvalues above the cutoff. |
| `overlap_spectrum` | Eigenvalues of the Gram matrix $S$ before thresholding. |
| `cutoff`, `cutoff_source` | The overlap-eigenvalue cutoff and the rule that produced it, for example `deterministic_default` for exact moments, `empirical_gram_rms` for the default sampled policy or `hoeffding_gram_bound` for the confidence policy. |
| `gram_sampling_bound` | Conditional Hoeffding bound on the Gram perturbation, independent of the cutoff policy ([Gram noise and the confidence cutoff](#gram-noise-and-the-confidence-cutoff)). |
| `empirical_gram_noise_frobenius_rms` | Sample-variance estimate of the Gram noise scale, without a coverage claim. |
| `projected_backward_error` | Dimensionless backward error of the normalized pencil that the solve uses. A zero computed residual gives zero. For a nonzero residual the value is `None` if the denominator or quotient is outside the positive finite binary64 range. |
| `moments`, `moment_variances` | The moments $\mu_0,\ldots,\mu_{2m-1}$ used by the analysis, `None` where missing, and their empirical sample-mean variances. |
| `failure`, `missing` | The reason no Ritz value is available, and the moment degrees without data. |
| `target_identification` | The statement that the value is a projected estimate, not an identified ground state. |

The `eigenvalue` is a projected estimate, not an identified ground state. The `projected_backward_error` is not the residual of a state in the full Hilbert space, and it is not comparable with the GCiM value, which is stated on the physical pencil ([Projected quantities](../verification.md#projected-quantities)).

The raw Gram matrix is

```math
S_{ij}=(\mu_{i+j}+\mu_{\lvert i-j\rvert})/2
```

Its diagonal generally differs from one. The projected Hamiltonian follows the Chebyshev product identity. Physical Ritz values are restored as $c+\alpha x$, where $x$ is a Ritz value of the normalized pencil for $K$ defined in the opening paragraph. Identity terms therefore shift the projected matrix by $cS$, not by an identity matrix in the trial coordinates ([Result 8](../mathematics.md#r8)).

## Reanalyze with another cutoff {#continue-from-the-same-observations}

```python
revised = result.analyze(overlap_cutoff=1e-9)
result.save("lanczos-result")
```

`result.save` writes the [Result](../glossary.md#result) with its moments and observations. `nwqlib.load_result("lanczos-result")` reopens it for further reanalysis without new measurements.

Reanalysis can change `overlap_cutoff`, `cutoff_policy`, `noise_multiplier` and `overlap_fail_prob`, using the same moments and observations. It refuses a keyword argument of any other name with a message that lists these four. `overlap_cutoff` takes a finite positive Python or NumPy real number, or `None` for the cutoff that `cutoff_policy` chooses, and a boolean is refused before any data is read. An operator that is a multiple of the identity needs no cutoff (`cutoff_source="scalar_operator"`), and missing moments leave it unevaluated (`"not_evaluated"`), whatever the settings. Otherwise a finite `overlap_cutoff`, set on the Method or passed to `analyze`, is used as given (`"user_fixed"`). Without one, `cutoff_policy` decides only for sampled moments, and exact moments, such as those of the `result` above, keep the numerical floor under either policy (`"deterministic_default"`). To apply the confidence policy to a Result of sampled moments whose Method fixes `overlap_cutoff`, clear it with `analyze(overlap_cutoff=None, cutoff_policy="confidence")`.

Exact moments use the numerical floor `1e-12`. Sampled moments use the default regularization `max(1e-12, noise_multiplier*RMS)`, where RMS is the empirical estimate of the Gram Frobenius noise. The multiplier 1 is a tunable exploratory choice. It has no sampling-coverage or Ritz-energy guarantee. Zero empirical variance does not prove zero noise. The Result reports this policy and the independent conditional sampling bound separately.

Even with exact readout, the moments and the projected solve are evaluated in finite precision, and the numerical Gram cutoff can remove nonzero directions of the algebraic Krylov space. Reaching its mathematical dimension therefore need not reproduce the exact ground energy. Exact Rayleigh–Ritz is monotone on nested spaces and recovers the lowest reachable eigenvalue at Krylov exhaustion when the full space is used. Increasing `krylov_dimension` can also increase the reported energy, because thresholding each Gram matrix can produce trial spaces that are not nested. Inspect `kept_rank`, `overlap_spectrum`, `cutoff` and `cutoff_source` alongside the energy.

## If the energy looks wrong

Each row points to one possible source of error. A comparison isolates that source only when the compared solves use the same trial state, the same affine frame (the shift `center` and scale `alpha` that map $H$ to $K$) and the same backend assumptions. Pass `initial_state` explicitly to every solve you compare, because an omitted state is drawn from the planning random generator. Compare `center` and `alpha` in `result.plan.reconstruction`, because classical and quantum planning can select different frames. A Method with `sampling` measures `sampling.total_shots` even when `shots` is omitted and conflicts with `execution="classical"`, so the first two checks solve with `method.revise(sampling=None)`, which keeps every other field of the Method.

| Check | What a difference shows |
| --- | --- |
| Solve again with `method.revise(sampling=None)` and without `shots`, on the default backend | Exact readout has zero sampling error ([sampling error by method](../verification.md#sampling-error-by-method)). A change from the sampled value comes from sampling and from the sampled cutoff, which can keep fewer directions ([Reanalyze with another cutoff](#continue-from-the-same-observations)). If the sampled run used a noisy simulator or hardware, the difference also contains that backend's error. |
| Solve with `method.revise(sampling=None)` and `execution="classical"`, without `shots` | The classical recurrence computes ideal Chebyshev moments without a circuit, in the frame that classical planning selects ([Execution and readout](#execution-and-readout)). When `center` and `alpha` match those of the circuit run, a difference from the exact-readout circuit value comes from the circuit construction or from roundoff, not from sampling. |
| For a small input, compare the classical value with the smallest eigenvalue from `numpy.linalg.eigvalsh` | The value is a projected estimate. A difference larger than floating-point roundoff means the trial space of `initial_state` and `krylov_dimension` does not reach the ground state, or the Gram cutoff removed directions. |
| Read `kept_rank`, `overlap_spectrum`, `cutoff` and `cutoff_source` | A `kept_rank` below `krylov_dimension` means the cutoff removed trial directions. `result.analyze` can apply another cutoff to the same moments without new measurements. |
| Compare `gram_sampling_bound` with `overlap_spectrum` | The confidence policy keeps a direction only when its Gram eigenvalue exceeds `max(1e-12, 2*m*e)`, at least twice the bound, where $m$ is `krylov_dimension` and $e$ is the per-moment error bound in [Gram noise and the confidence cutoff](#gram-noise-and-the-confidence-cutoff). For a Result of sampled moments, `analyze(cutoff_policy="confidence")` applies it without new measurements, with `overlap_cutoff=None` added when the Method sets `overlap_cutoff`. |
| Raise `krylov_dimension` or change `initial_state` | This changes the trial space. A larger dimension can also raise the reported energy, because thresholded trial spaces need not be nested. |

The `gram_sampling_bound` covers Gram sampling noise only and excludes circuit bias, lost subspace information and Ritz-energy error ([Gram noise and the confidence cutoff](#gram-noise-and-the-confidence-cutoff)).

## Gram noise and the confidence cutoff

The RMS estimates the square root of

```math
\mathbb E\lVert\Delta S\rVert_F^2=\sum_{ij}\operatorname{Var}(S_{ij})
```

where $\Delta S$ is the sampled Gram matrix minus its population counterpart. The estimate uses the sample-mean variances $\sigma_k^2$ of independent moment estimates, each a per-shot variance divided by its shot count. Collecting entries by degree gives $\mathrm{RMS}^2=\sum_{k<2m-1}w_k\sigma_k^2$, with the weights $w_k$ of [Proposition 12](../mathematics.md#r12).

For $r$ sampled moments entering the Gram matrix, assume independent, unbiased shots in $[-1,1]$. Conditional on the pilot, if any, the choice of tables and the shot counts must be independent of the outcomes used to estimate the moments. With tail allocation $\delta$ (`overlap_fail_prob`), the simultaneous per-moment error bound is

```math
e=\sqrt{2\log(2r/\delta)/n_{\min}}
```

where $n_{\min}$ is the smallest returned shot count among those moments. The bound follows from [Hoeffding (1963)](https://doi.org/10.1080/01621459.1963.10500830), Theorem 2, Eq. (2.6), p. 16, with a two-sided union bound.

By [Proposition 12](../mathematics.md#r12), the identity $S_{ij}=(\mu_{i+j}+\mu_{\lvert i-j\rvert})/2$ then gives

```math
\lVert\Delta S\rVert_2\le\lVert\Delta S\rVert_F\le me
```

where $m$ is `krylov_dimension`. NWQLib evaluates this bound and the empirical RMS in $O(m)$ scalar work from the returned shots, without constructing a matrix to validate them. Reading the bound as a bound on the ideal Gram matrix also requires unbiased measurements. The bound is evaluated in binary64 and excludes circuit bias, lost subspace information and Ritz-energy error.

The explicit `cutoff_policy="confidence"` uses `max(1e-12, 2*m*e)`. Weyl's inequality then places the corresponding eigenvalue of the noise-free Gram matrix above $me$ for each kept direction. For a Result of sampled moments, `analyze(cutoff_policy="confidence", overlap_fail_prob=.01)` makes this choice explicitly, without measurement, and `overlap_cutoff=None` clears a cutoff that the Method fixes. Without the shot counts of the sampled moments the confidence cutoff is unavailable (`"unavailable_sampling_population"`).

The confidence cutoff can remove useful trial directions at modest shot budgets. Keeping a Gram eigenvalue $\lambda$ requires $n_{\min}>8m^2\log(2r/\delta)/\lambda^2$. At $m=8$, $r=14$ and $\delta=0.05$, this requirement is about $3240/\lambda^2$ shots per setting. The printed Result shows the cutoff and the kept rank of a completed solve, and reports an unavailable estimate if every direction is removed. The default exploratory policy supports smaller budgets, such as the one in [Allocate shots by sensitivity](#allocate-shots-by-sensitivity). Neither policy establishes the additional hypotheses of the energy-error theorems of [Kirby et al. (2023)](https://arxiv.org/abs/2208.00567v4) or [Epperly et al. (2022)](https://arxiv.org/abs/2110.07492v2).

For example, in a noise-free illustration, take 32 eigenvalues $\lambda_j=-.95+1.9j/31$ with uniform weights $p_j=1/32$, define $\mu_k=\sum_jp_jT_k(\lambda_j)$ and form $S_{ij}=(\mu_{i+j}+\mu_{|i-j|})/2$ for $m=8$. With the identity moment known, $r=14$ and $\delta=.05$, an assumed 1000 shots per setting gives cutoff `1.79997` and removes every direction. An assumed 10,000 shots per setting gives cutoff `.569202` and keeps four directions. These ranks come from the exact noiseless Gram matrix subjected to hypothetical shot cutoffs. They are not results of sampled measurements or coverage measurements.

## Allocate shots by sensitivity

A pilot stage followed by a main stage is selected explicitly with `Lanczos(sampling=SensitivitySampling(total_shots=1400, pilot_fraction=.2))`. Both fields are required, and a scalar `shots` or `execution="classical"` conflicts with this choice. Every setting needs at least two shots per stage, so `plan` refuses a `total_shots` below $4k$ for $k$ measured moment settings and names that minimum. The pilot pencil needs every moment of degree 0 to $2m-1$, known or measured, so a `degrees` choice that leaves one of them unmeasured gives a Plan without requested shots. Running that Plan raises an error that lists the missing degrees. One setting can request at most $2^{63}-1$ shots, the most that a counts readout holds, so a stage of $k$ settings above $k(2^{63}-1)$ shots is refused before the pilot, and each main setting is checked once its shots are decided.

The energy derivative includes the rotation of the kept Gram subspace ([Proposition 10](../mathematics.md#r10)). If an assumption of the allocation fails, the method falls back to uniform allocation without another pilot.

With `SensitivitySampling`, every setting is measured in the pilot stage and again in the main stage, so the counts of the planned circuit description in `nwqlib.estimate(plan)`, such as its settings, shots, CX gates and depth, are unavailable with the reason that `plan.method.query_catalog_reason()` returns. Only counts that are exactly zero and the qubit and register widths keep a value. The [requested shots](../resources.md#requested-shots-of-a-plan) of a complete run, which `print(plan)` shows, are `total_shots` over $2k$ measurement visits for $k$ measured moment settings. The pilot stage takes `int(total_shots*pilot_fraction)` shots, the floating-point product truncated, raised to at least $2k$ and lowered to at most `total_shots` $-2k$, so `total_shots=100` and `pilot_fraction=0.3` give a pilot of 30 for three settings. The Run records the work actually performed.

To count one setting without preparing it, bind its stage, 0 for the pilot and 1 for the main stage, and its shots. Each measured moment of degree $d$ is the setting `moment_d`. With `total_shots=1400` and `pilot_fraction=0.2`, the pilot stage of three settings takes 280 shots, split 94, 93 and 93, as the pilot stage line of `print(plan)` says:

```python
import nwqlib
from nwqlib import Eigenproblem, plan
from nwqlib.algorithms import Lanczos
from nwqlib.algorithms.lanczos import SensitivitySampling
from nwqlib.ir import Binding
from nwqlib.operators import ingest_pauli

problem = Eigenproblem(A=ingest_pauli([("Z", 1.0), ("X", 0.1)], num_qubits=1))
method = Lanczos(initial_state=[2**-.5, 2**-.5], krylov_dimension=2,
                 sampling=SensitivitySampling(total_shots=1400, pilot_fraction=0.2))
two_stage = plan(problem, method=method, seed=7)
print([experiment.name for experiment in two_stage.experiments])
pilot = two_stage.resolve("moment_1", bindings=(Binding(parameter="stage", value=0),
                                                 Binding(parameter="shots", value=94)))
setting = nwqlib.resources.estimate(pilot.selected_construction(two_stage))
print(setting.quantity("settings").fact.value.numerator,
      setting.quantity("shots").fact.value.numerator)
```

```text
['moment_1', 'moment_2', 'moment_3']
1 94
```

The same call with `value=1` for the stage counts a main-stage setting at the shots that the pilot gives it. Gate counts without a counting formula stay unavailable, as for any construction ([Estimate resources](../resources.md)).

### Allocation rule and its limits

For independent moment estimates with per-shot variances $v_k$, local energy derivatives $g_k$ and shot counts $n_k$, the linearized energy variance at fixed total shots $N$ satisfies

```math
\sum_k\frac{g_k^2v_k}{n_k}\ge\frac{\left(\sum_k\lvert g_k\rvert\sqrt{v_k}\right)^2}{N},
```

with equality when $n_k$ is proportional to $\lvert g_k\rvert\sqrt{v_k}$ ([Proposition 11](../mathematics.md#r11), by Cauchy–Schwarz). NWQLib uses pilot estimates of these weights. [Oumarou et al. (2026)](https://arxiv.org/abs/2603.15552v1), Eqs. (59)–(60), instead allocate by $\lvert g_k\rvert$. The variance-weighted rule solves the continuous local allocation problem. Estimated derivatives, integer allocations, pilot floors and nonlinear energy error prevent a claim of optimal final accuracy or optimal circuit-time cost.

The main stage starts from the shares that the weights give its budget M. Each of the k settings has a floor, its pilot return r, at least 2, capped at $C=2+\lfloor (U-2)/2\rfloor$, where U is the setting's share of the uniform split of M. A setting whose weighted share falls below its floor receives the floor, and the shots left follow the other settings' shares above their floors. The cap is the largest floor that leaves the weights at least as much of the uniform share as the floor adds above two shots, so the floors leave at least $\lceil (M-2k)/2\rceil$ of the M shots to the weights. For `total_shots=1200` and `pilot_fraction=0.5` with three settings that return all 200 pilot shots, U is 200 and the floor 101, so weights on the first setting alone give the main stage (398, 101, 101) and weights on the second alone (101, 398, 101). For `total_shots=1200` and `pilot_fraction=0.2`, U is 320 and the floor is the pilot return of 80, so weights on the first setting give (800, 80, 80). A short pilot return lowers that setting's floor. The floor keeps a setting whose pilot weight is near zero, perhaps from sampling noise alone, from being left with almost no main-stage shots, and it is not a variance optimum.

`result.shot_allocation` gives the shots that `SensitivitySampling` requested and received for each degree in each stage. It also gives the floors, the number of floors that changed the weighted shares (`binding`) and the pilot weights or the reason for a uniform main stage. Reanalysis at another cutoff, `load_result` and a reopened Run use the saved decision.

To [add shots](../run_archives.md#additional-measurements) for one degree, choose its main-stage measurement from `result.data.observations.chunks` after `result = run.wait()`. With that measurement as `source`, `extra = run.measure_extra(source, shots=100)` requests 100 more shots. They count against the Run limits in addition to `total_shots`. `combined = run.analyze(additional=[extra])` pools the main-stage tables and lists the extra totals in `combined.shot_allocation.additional` as `("main", degree, requested, returned)` for each degree with extra measurements. The original Result, the pilot and the allocation stay unchanged.

For example, if degree 1 receives 100 allocated shots and 100 extra shots, both its mean and its second moment use the 200 observations. A partial return of 80 extra shots gives the two tables weights $100/180$ and $80/180$. The Run rejects reuse of a known fixed sampling stream before submission, because a sampler that restarts at the same seed can repeat its draws even for settings with different histograms.

Only main-stage moments enter the final estimate. The pilot determines the requested shots for each main setting. For fixed-sample moment analysis, draw fresh independent main observations and decide which tables and how many shots to include before looking at the main outcomes. Selecting an extra table because of the values observed can bias the mean and invalidate the Gram bound. If fewer shots arrive than requested, that analysis also requires that the shortfall be independent of the measured outcomes. Combining the pilot with the data-dependent main observations would require a statistical treatment of those adaptive weights. The pilot stays available with its allocation record. This separation does not make the nonlinear Ritz estimate unbiased or provide a physical-error bound.

When comparing sampling strategies, match total shots including the pilot, and inspect the pilot and main allocation, the fallback status and the resulting Gram rank. A pilot can reduce the main-stage budget enough to change the trial-space rank, so improved allocation at fixed main shots does not establish improved eigenvalue accuracy at fixed total shots. Report such a comparison for its workload, and distinguish its projected eigenvalue from independently established ground-state evidence.

### Saved state and resume

The pilot and main observations and the analysis attempts are saved with the Run's iteration state. After an interrupted allocation, `run.resume(reanalyze=True)` uses the pilot data to decide the allocation and submits any missing main measurements. After an interrupted final analysis, the same call measures nothing. The retry reads only the saved measurements of the interrupted stage, so a measurement you submitted separately whose outcome is uncertain does not stop it and stays among the Run's costs. For completed results, use `result.analyze(...)`.

## Check a result

To check the projected quantities saved with the Result, pass `ProjectedVerificationOptions` to `result.verify(checks=...)`. These checks do not identify the full-space ground state.

Use `EnergyShiftOptions.for_result` to select the baseline for the [energy-shift check](../verification.md#two-result-energy-shift). With a table comparison, `verify_energy_shift` verifies the complete complex relation `A_target-A_baseline=shift*I`, including implicit diagonal zeros, before comparing physical Ritz values. Different affine normalizations do not change this relation between the original inputs. Compare `cutoff` and `kept_rank` as well, since the two solves can use different subspaces.

From the input you gave, `EnergyShiftOptions.for_result` chooses an exact relation, either between Pauli tables or between original matrix entries. The check compares a matrix's own entries in its own dimension also under quantum execution, whose circuits measure a Pauli form of the matrix padded to a power-of-two dimension. For a dense input the check records every entry when at least half of them are nonzero and otherwise the nonzero entries, and for CSR and CSC inputs the stored nonzero entries. It records them only when explicitly requested and within the method byte limit, and ordinary solves and reanalysis neither create nor cache this table. Relations across Pauli and matrix formats are not proven automatically, and an explicitly asserted relation remains an unresolved assumption.

### Compare trajectory and separately prepared moments {#comparing-trajectory-and-separately-prepared-moments}

On the exact trajectory, a readout view temporarily changes basis to save the probabilities for one moment, then applies its inverse before the walk continues.

For an odd-degree view, the basis-change table holds a one-qubit matrix for each system target and SELECT address:

- the Hadamard matrix for X,
- the product of the Hadamard matrix with $\operatorname{diag}(1,-i)$ on the right, for Y,
- the identity for Z, I and unused addresses.

The inverse uses the adjoint of each matrix of the table, as a controlled multiplexer or as a matrix unitary when there are no controls.

Let $B$ be the full odd-view operator assembled from these binary64 matrices. Its Gram defect is $B^\dagger B-I$, where $I$ is the identity on the index and system registers. The operator norm of the Gram defect measures the restoration error of this forward-and-adjoint pair, as represented by binary64 matrices, before backend execution errors are added.

These restoration errors enter the state-error bounds $\Delta$ below, while the scalar bounds $a$ cover probability evaluation and signed summation. A comparison of a trajectory moment with a separately prepared moment needs bounds for the state and scalar readout errors of both constructions, including the accumulated restoration residuals of earlier views. For degree $k$,

```math
\lvert\mu_{k,\mathrm{traj}}-\mu_{k,\mathrm{prefix}}\rvert\le D(\Delta_{\mathrm{traj},k})+D(\Delta_{\mathrm{prefix},k})+a_{\mathrm{traj},k}+a_{\mathrm{prefix},k},\qquad D(x)=2x+x^2,
```

where the $\Delta$ are the state-error bounds of the two constructions to the same ideal readout and the $a$ are their scalar readout-error bounds ([Scalar readout error of one moment](#scalar-readout-error-of-one-moment)).

The triangle inequality through the common ideal value gives this sum separately for each degree. The sum therefore needs no probabilistic union factor, and it does not permit a root-sum-square of the coherent residuals.

A [preparation record](../glossary.md#preparation-record) is the saved record of a circuit as it was built. When the preparation record of a construction lists an operation or condition that the roundoff derivation does not cover (an unresolved [roundoff exclusion](../glossary.md#roundoff-exclusion)), such as Aer's `multiplexer` instruction, that construction has no state bound. The relation then gives no numerical tolerance for accepting the comparison.

### Scalar readout error of one moment {#scalar-readout-error-of-one-moment}

With exact probabilities, a moment is decoded as $\widehat m=\sum_js_j\widehat p_j$ over the $M$ returned entries, with exact signs $s_j\in\{-1,0,1\}$, zero on unused SELECT addresses, and denominator one. Let $p_j$ be the exact bin probabilities of the computed state $\tilde\psi$ that enters probability formation, and let

```math
R^2=\lVert\tilde\psi\rVert_2^2=\sum_jp_j
```

The allowance $a_{\rm moment}$ is an upper bound on $\lvert\widehat m-\sum_js_jp_j\rvert$. It is the $a$ of the comparison in [Compare trajectory and separately prepared moments](#comparing-trajectory-and-separately-prepared-moments). $a_{\rm moment}$ is notation for this derivation, and no Result field or preparation record returns it.

The derivation assumes a total probability-formation error of the form

```math
\sum_j\lvert\widehat p_j-p_j\rvert\le e_pR^2+U_p,
```

with a relative part $e_p$ and an absolute part $U_p$. The signed sum uses binary64 additions rounded to nearest, without overflow or excess precision. NumPy may add the terms in any order. Any addition tree has at most $M-1$ rounding factors along a path, so expanding those factors bounds the error of the sum by $\gamma_{M-1}\sum_j\lvert\widehat p_j\rvert$, with $\gamma_k=ku/(1-ku)$, $u=2^{-53}$ and $ku<1$ ([Higham (2002)](https://doi.org/10.1137/1.9780898718027), Eq. (4.4)). Under gradual underflow, an addition of two binary64 numbers is exact when its exact result is subnormal, so the sum adds no absolute term. With $\lvert s_j\rvert\le1$ and $\sum_j\lvert\widehat p_j\rvert\le(1+e_p)R^2+U_p$,

```math
a_{\rm moment}\le\left[e_p+\gamma_{M-1}(1+e_p)\right]R^2+(1+\gamma_{M-1})U_p.
```

One sufficient model of probability formation is component squares and additions in binary64, rounded to nearest with gradual underflow, without overflow, truncation or renormalization. Let $w$ be the full width, in qubits, of the state that the backend simulates, with $N=2^w$, $M\le N$, $2Nu\le1/2$ and $\eta=2^{-1074}$. The model then gives $U_p=4N\eta$ and

```math
e_p=\max(\texttt{exact\_readout\_roundoff}(w)\,u,\gamma_{2N})
```

The term $\gamma_{2N}$ comes from at most $2N$ rounding factors along a path. $U_p$ covers the underflow of the component products and may be zero under an established normal-range or exact-underflow assumption.

This model follows Qiskit Aer 0.18.0, `QubitVector::probability` and `probabilities` ([source](https://github.com/Qiskit/qiskit-aer/blob/0.18.0/src/simulators/statevector/qubitvector.hpp#L2089-L2143)). NWQLib has not checked a backend as a whole against it. The model excludes flush-to-zero and any other routine that computes the probabilities. `exact_readout_roundoff` is a first-order screening contribution, so its name does not make it a certificate for a backend.

The allowance covers only the arithmetic on the probabilities of $\tilde\psi$. The distance of $\tilde\psi$ from the ideal state is a separate contribution. For a state-distance bound $\Delta$ from a unit ideal state, an observable of norm one changes by at most $D(\Delta)=2\Delta+\Delta^2$. With such a bound, $(1+\Delta)^2$ can stand for the upper bound on $R^2$. Without such a bound that substitution is unavailable. Restoration residuals of earlier views enter $\Delta$, not $a_{\rm moment}$.

A missing execution or restoration allowance stays missing, so the comparison then has no total tolerance. None of the following provides the allowance: a known restoration residual, a nearly unit norm, a smaller operation count or the `1e-12` probability-window floor.

With counts, NWQLib sums the signed counts and the second moment as exact integers and divides once, so each moment is the correctly rounded quotient of exact integers. The sums use Python integers when an `int64` sum might overflow. The rounding statement concerns these final quotients. Finite-shot uncertainty is a separate quantity, which the sample variances of [Gram noise and the confidence cutoff](#gram-noise-and-the-confidence-cutoff) address.

For sampled counts, the signed sums are divided by the total number of returned shots, including shots on padding. For exact probabilities the denominator is one. Any missing probability, negative roundoff and padding leakage therefore stay in the exact-readout moments. Algebraically supplied moments bypass this readout and have no $a_{\rm moment}$.

## Limits

- The value is a projected Ritz estimate without a claim that it identifies the ground state, and a full requested dimension does not imply full trial rank or ground-state overlap.
- Exact readout runs on Aer's statevector target and on NWQ-Sim with the CPU backend and the SV simulation method, and the Run's `max_data_bytes` bounds its marginals ([Execution and readout](#execution-and-readout)).
- The default sampled cutoff is exploratory, and neither cutoff policy establishes the hypotheses of the energy-error theorems ([Gram noise and the confidence cutoff](#gram-noise-and-the-confidence-cutoff)).
- The Gram sampling bound excludes circuit bias, lost subspace information and Ritz-energy error.
- A larger `krylov_dimension` can raise the reported energy, because thresholded trial spaces need not be nested.
- Sensitivity allocation gives no optimal-accuracy, unbiasedness or physical-error claim ([Allocate shots by sensitivity](#allocate-shots-by-sensitivity)).

[Limitations and open work](../ROADMAP.md#chebyshev-lanczos) lists the open items for this method.

## Numerical scope and planning limits

### Spectral enclosure and affine frame

Classical matrix input uses Gershgorin row intervals, or the equal column intervals for Hermitian CSC storage (`enclosure_source="gershgorin"`), to choose the affine frame $K=(H-cI)/\alpha$ for $\alpha>0$. Each radius excludes the diagonal before summation.

A conservative binary64 roundoff budget covers the reduction independently of its sequential or pairwise order. It holds under round-to-nearest binary64 arithmetic, gradual underflow and the assumption that hypot is accurate to one ulp. The final half-width covers both outward-rounded endpoints about the binary64 center. The roundoff budget is not a formally proven interval bound.

Pauli inputs use their centered coefficient L1 enclosure (`"pauli_l1"`), which gives $K$ the unit L1 norm of the encoding of [Kirby et al. (2023)](https://arxiv.org/abs/2208.00567v4), Section 2.1, after the identity term is removed. For Pauli input, Lanczos uses the checked packed Pauli table to define its centered operator and SELECT address order. `result.plan.reconstruction` records the scalar frame and the identifier of the table. Readout signs, support masks and normalized coefficients are derived from that same table, so the classical action and the quantum decoder use a common term order.

`result.plan.reconstruction` also records `spectral_lower`, `spectral_upper`, `center`, `alpha`, `enclosure_source` and `operator`, the identifier of the operator whose moments are read. The frame determines every moment, so later analysis never changes it. A different valid frame can change finite-order moments and the overlap rank kept by a cutoff. A wide enclosure can compress the effective spectrum and change the rank kept at a finite Gram cutoff. Equal full-rank trial spans recover the same Ritz spectrum. No full spectrum is computed to describe enclosure quality.

### Product and byte limits

Two `Lanczos` options set the limits:

- `max_bytes` bounds the bytes known in advance of the input, the classical preparation and recurrence, and the projected analysis. Its default is the physical memory of the computer.
- `max_products` bounds the counted products of the classical preparation and recurrence. It sets no limit unless given.

The `max_products` limit is checked before the initial vector is computed and counts all recurrence actions, reductions and known preparation work. Product-state expansion and supported standard circuit gates have formulas for their amplitude work. Custom circuit simulation work is explicitly unknown, not zero. The recorded limit on known work does not bound the total CPU time or memory of Qiskit. Building the state of a supplied circuit runs synchronously, and `Run.wait(timeout=...)` does not interrupt an active Qiskit call.

The projected analysis runs after the moments are obtained, but its arrays depend only on `krylov_dimension`, so planning checks them against `max_bytes` before any moment is obtained. Under `SensitivitySampling` the same arrays hold the pilot's solve and derivative. Counted products are not measured CPU time, and byte counts are not measured process memory.

## Source and code map

The method follows [Kirby et al. (2023)](https://arxiv.org/abs/2208.00567v4), Eqs. (24)–(27) in the numbering of arXiv version 4. Equation numbers in the table refer to the arXiv versions that the citations link: version 4 of [Kirby et al. (2023)](https://arxiv.org/abs/2208.00567v4), version 1 of [Oumarou et al. (2026)](https://arxiv.org/abs/2603.15552v1) and version 2 of [Epperly et al. (2022)](https://arxiv.org/abs/2110.07492v2). Page numbers are those of these arXiv PDFs. The HTML version of [Oumarou et al. (2026)](https://arxiv.org/abs/2603.15552v1) uses the same equation numbers. A bare file name in the Code column is in `src/nwqlib/algorithms/lanczos/`, and other paths are relative to `src/nwqlib/`.

| Step | Source | Location | Code |
| --- | --- | --- | --- |
| Chebyshev trial space, equal to the power Krylov space of $H$ | [Kirby et al. (2023)](https://arxiv.org/abs/2208.00567v4) | Sec. 3.1, Eqs. (13)–(14), p. 5 | `method.py::Lanczos.plan` |
| Shift and rescaling $H=cI+\alpha K$ with the spectrum of $K$ in $[-1,1]$, and physical eigenvalues $c+\alpha x$ | [Oumarou et al. (2026)](https://arxiv.org/abs/2603.15552v1) | Sec. 2, Eqs. (1) and (4), pp. 8–9 | `method.py::Lanczos.plan`, `numerical.py::restore_ritz_values` |
| Signed Pauli encoding of $K$ with unit L1 norm, after the identity term is removed | [Kirby et al. (2023)](https://arxiv.org/abs/2208.00567v4) | Sec. 2.1, Eqs. (2)–(4), p. 3 | `readout.py::packed_lanczos_census`, `blocks/selection.py::select_signed_pauli` |
| Walk `RU`, whose powers block-encode $T_k(K)$ | [Kirby et al. (2023)](https://arxiv.org/abs/2208.00567v4) | Lemma 1, Eqs. (6)–(7), p. 4 | `method.py::_selected_blocks`, `method.py::_moment_program` |
| Moment $\mu_k$ after $\lfloor k/2\rfloor$ walk steps, reading `R` for even $k$ and `U` for odd $k$ | [Kirby et al. (2023)](https://arxiv.org/abs/2208.00567v4), restated by [Oumarou et al. (2026)](https://arxiv.org/abs/2603.15552v1) | [Kirby et al. (2023)](https://arxiv.org/abs/2208.00567v4), Eqs. (24)–(25), p. 5, Eq. (26) and Sec. 3.1, steps 1–2, p. 6. [Oumarou et al. (2026)](https://arxiv.org/abs/2603.15552v1), Eqs. (16)–(18), p. 11 | `method.py::_trajectory_program` (exact, one walk with a reversible view per moment), `method.py::_moment_program` (sampled), `readout.py::signed_outcomes`, `readout.py::outcome` |
| Coherent SELECT-basis readout, one sampled setting or one exact trajectory point per odd degree | NWQLib choice. It estimates the same `<U>` ([Kirby et al. (2023)](https://arxiv.org/abs/2208.00567v4), Eq. (27)) as the per-term step 3 of that paper | Sec. 3.1, step 3, p. 6 | `blocks/selection.py::select_pauli_readout`, `readout.py::LanczosReadout`, `readout.py::signed_outcomes` |
| Gram $S$ and projected $K$ from moments, with weights 1/2 and 1/4 | [Kirby et al. (2023)](https://arxiv.org/abs/2208.00567v4), restated by [Oumarou et al. (2026)](https://arxiv.org/abs/2603.15552v1) | [Kirby et al. (2023)](https://arxiv.org/abs/2208.00567v4), Eqs. (16), (17), (19), p. 5. [Oumarou et al. (2026)](https://arxiv.org/abs/2603.15552v1), Eqs. (12), (14), (15), pp. 10–11 | `numerical.py::_projected_matrices` |
| Physical pencil $cS+\alpha K$ | Same shift and rescaling applied to the projected matrix | [Oumarou et al. (2026)](https://arxiv.org/abs/2603.15552v1), Sec. 2, Eq. (1), p. 8 | `numerical.py::reconstruct` |
| All $2m$ classical moments from $m$ operator applications | Chebyshev product identity | [Kirby et al. (2023)](https://arxiv.org/abs/2208.00567v4), Eq. (16), p. 5 | `numerical.py::chebyshev_moments` |
| Scalar readout allowance of one moment, for arbitrary addition order | [Higham (2002)](https://doi.org/10.1137/1.9780898718027) for the signed sum, and NWQLib for its combination with the assumption on probability formation | Eq. (4.4). [Scalar readout error of one moment](#scalar-readout-error-of-one-moment) and the `reduce_moments` docstring | `readout.py::reduce_moments` |
| Thresholded solve of the pencil `H c = E S c` | [Epperly et al. (2022)](https://arxiv.org/abs/2110.07492v2), also [Kirby et al. (2023)](https://arxiv.org/abs/2208.00567v4), Sec. 4 | [Epperly et al. (2022)](https://arxiv.org/abs/2110.07492v2), Algorithm 1.1, p. 5. [Kirby et al. (2023)](https://arxiv.org/abs/2208.00567v4), Eq. (10), p. 4 | `_solve_projected_pencil` in `src/nwqlib/_projected_eigensolver.py` |
| Exact numerical floor, exploratory Gram RMS and explicit confidence cutoff | Empirical noise filtering and the independent Hoeffding bound, stated in [Gram noise and the confidence cutoff](#gram-noise-and-the-confidence-cutoff) and in [Proposition 12](../mathematics.md#r12) | [Hoeffding (1963)](https://doi.org/10.1080/01621459.1963.10500830), Theorem 2, Eq. (2.6), p. 16, and Eq. (1.4), p. 13 | `numerical.py::_resolve_overlap_cutoff` |
| Shot allocation from energy sensitivity to each moment | [Oumarou et al. (2026)](https://arxiv.org/abs/2603.15552v1) | Sec. 3.3.2, Eqs. (59)–(60), p. 29 | `numerical.py::_sensitivity_weights`, `numerical.py::_allocate` |
| Allocation from measured pilot moments, weights $\lvert g_k\rvert\sqrt{v_k}$, analytic derivative with kept-subspace rotation, pilot floor and main-stage-only estimate | NWQLib choices, and a first-order perturbation derivation for the derivative ([Propositions 10 and 11](../mathematics.md#r10)) | The notes below the table and the docstrings of `_sensitivity_weights`, `_moment_energy_derivatives` and `_apply_pilot_floor` | `numerical.py::_moment_energy_derivatives`, `numerical.py::_apply_pilot_floor`, `workflow.py` |

The NWQLib rows differ from the papers as follows.

- The coherent readout needs one sampled setting, or one exact trajectory point, per odd degree, and each shot returns one signed outcome for `<U>`. Step 3 of [Kirby et al. (2023)](https://arxiv.org/abs/2208.00567v4) needs one setting per term or per compatible Pauli-basis group. The price is a label-controlled basis change, whose table-size limit is in [Engineering constants](../ENGINEERING_CONSTANTS.md#chebyshev-lanczos-defaults). Decoding works as follows:
    - A Lanczos count outcome holds the SELECT index in its least significant bits. Its used row supplies a sign and the system-support mask.
    - The signed value is the sign times the support parity, with zero for an unused address.
    - Reflection readout returns +1 only for index zero.
    - Vectorized decoding uses the same first and second moments and the returned shot counts.
    - Exact probability reduction preserves the total of the supplied probabilities without renormalization.
- [Oumarou et al. (2026)](https://arxiv.org/abs/2603.15552v1) allocate by $\lvert g_k\rvert$ alone. Their simulation evaluates $g_k$ by automatic differentiation at noiseless moments. For hardware they suggest spending part of the shot budget on preliminary moment estimates (Sec. 3.3.2, p. 29, after Eq. 60). In NWQLib, $g_k$ is the analytic derivative at measured pilot moments. The continuous allocation proof and its limits are given in [Allocation rule and its limits](#allocation-rule-and-its-limits). Their rule coincides with the variance-weighted rule when every per-shot variance is equal.
- Only main-stage moments enter the estimate. The pilot chooses the main-stage requests. The [conditions for fixed-sample analysis](#allocate-shots-by-sensitivity) also apply to extra measurements and incomplete returns.
- The separately reported Gram sampling bound controls sampling perturbations under the stated bounded-shot model. The default empirical cutoff is exploratory. It does not establish the additional conditions for energy error of [Epperly et al. (2022)](https://arxiv.org/abs/2110.07492v2), Theorem 2.7, or [Kirby et al. (2023)](https://arxiv.org/abs/2208.00567v4), Theorem 1. Those also concern the projected Hamiltonian, trial-space overlap and spectral structure. No default reference solve is performed to test them.

## References

Equation, theorem, section and page numbers in the text refer to the version that each citation links to. Where an entry gives two identifiers, the first one names that version.

- Epperly, E. N., Lin, L., & Nakatsukasa, Y. (2022). A theory of quantum subspace diagonalization. SIAM Journal on Matrix Analysis and Applications, 43(3), 1263–1290. [arXiv:2110.07492v2](https://arxiv.org/abs/2110.07492v2)
- Higham, N. J. (2002). Accuracy and Stability of Numerical Algorithms (2nd ed.). SIAM. [doi:10.1137/1.9780898718027](https://doi.org/10.1137/1.9780898718027)
- Hoeffding, W. (1963). Probability Inequalities for Sums of Bounded Random Variables. Journal of the American Statistical Association, 58(301), 13–30. [doi:10.1080/01621459.1963.10500830](https://doi.org/10.1080/01621459.1963.10500830)
- Kirby, W., Motta, M., & Mezzacapo, A. (2023). Exact and efficient Lanczos method on a quantum computer. Quantum, 7, 1018. [arXiv:2208.00567v4](https://arxiv.org/abs/2208.00567v4) [doi:10.22331/q-2023-05-23-1018](https://doi.org/10.22331/q-2023-05-23-1018)
- Oumarou, O., Ollitrault, P. J., Polla, S., & Gogolin, C. (2026). Optimizing and Comparing Quantum Resources of Statistical Phase Estimation and Krylov Subspace Diagonalization. [arXiv:2603.15552v1](https://arxiv.org/abs/2603.15552v1)
