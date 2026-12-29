# QHD grids, time evolution and encoding

In [quantum Hamiltonian descent (QHD)](qhd.md), the grid determines which points you can observe. The objective $V$, kinetic operator $T_{\rm kin}$, schedule weights $a(t)$ and $b(t)$ define the Hamiltonian $H(t)=a(t)T_{\rm kin}+b(t)V$ that evolves the initial state. For $d$ variables with $K$ points each, one-hot encoding uses $dK$ qubits. [Binary encoding](#binary-encoding) uses $d\log_2 K$ and requires a periodic grid with $K$ a power of two. See [QHD terms](qhd_guide.md#terms) for support tables and the conventions for kept states.

## Scientific model and ordering

The Hamiltonian follows [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1), Eq. (1), with the finite-difference stencil and diagonal potential of Eqs. (F.7)/(F.9). [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Sec. IV.A, Eqs. (9)–(10), describe the one-hot map. NWQLib combines it with the schedule and coefficient rule described in [Schedules and coefficient rule](#schedules-and-coefficient-rule).

Algorithm 1 of [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1) uses radix-2 registers, Fourier kinetic evolution and left-endpoint weights, while their Eq. (F.36) uses symmetric Hamming-weight states. Those encoding-specific resource bounds do not describe the one-hot $dK$-qubit register or NWQLib's binary circuit, whose costs [Binary encoding](#binary-encoding) derives. The module docstring of `src/nwqlib/algorithms/qhd/method.py` lists each departure from their Algorithm 1 with its reason.

### Grids

`boundary` and `boundary_points` select one of three grids. Each has $K$ points per variable, with the local index $i = 0..K-1$ increasing with the coordinate. Every QHD computation uses these coordinates, spacing and links.

| Grid | Points `x_i` | Spacing $h$ | Links per variable |
| --- | --- | --- | --- |
| Dirichlet interior, the default | `lower + (i+1) h` | `(upper-lower)/(K+1)` | $K-1$, a chain |
| Dirichlet endpoints, `boundary_points=True` | `lower + i h`, so `x_0 = lower` and `x_(K-1) = upper` | `(upper-lower)/(K-1)` | $K-1$, a chain |
| Periodic, `boundary="periodic"` | `lower + i h`, with `upper` excluded | `(upper-lower)/K` | $K$, a cycle |

The table gives the coordinates in exact arithmetic. The library evaluates them in binary64 (`grid.OneHotGrid.grid_value`), so on the endpoint grid the last coordinate `lower + (K-1) h` can differ from `upper` by rounding in either direction.

For example, the last endpoint coordinate is 0.9999999999999998 on [-1, 1] with $K = 50$ and 0.7000000000000001 on [0.1, 0.7] with $K = 38$.

Planning requires these conditions on the computed coordinates:

- The coordinates of every grid are finite and strictly increasing.
- The first interior coordinate lies above `lower`.
- The first periodic or endpoint coordinate equals `lower`.
- The last periodic or interior coordinate lies below `upper`.

Planning checks only that the last endpoint coordinate is finite, because rounding moves it off `upper` for many ordinary boxes.

Each variable contributes kinetic diagonal $1/h^2$ and hopping $-1/(2h^2)$ on each of its links. The one-hot register and the arrays use these orders:

- Variable $j$ occupies qubits $jK$ through $(j+1)K-1$.
- In Qiskit bit strings qubit 0 is the rightmost character.
- Arrays restricted to the grid points are ordered lexicographically by grid-index tuple.
- The order of the variables and bounds in the Problem fixes the order of the original coordinates.

Use the interior convention when zero amplitude at the box endpoints is the intended boundary condition. Interior points represent the free amplitudes of a homogeneous Dirichlet problem, since the two endpoint amplitudes are fixed at zero. The centered stencil approximates $-\psi''/2$ with local error $O(h^2)$ for smooth data. This spatial choice is independent of the time discretization of the schedule.

The endpoint grid reproduces the endpoint mesh $j/r$, $j=0..r$, of [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1), Eqs. (F.5) and (F.9), with $K=r+1$. The paper states the vanishing boundary condition with Eq. (F.4) but keeps the endpoint amplitudes in the $(r+1)$-square matrices of Eq. (F.9). On the endpoint grid the endpoint amplitudes evolve as part of the truncated chain, and the missing neighbors lie outside the box of the Problem. Only the interior grid therefore imposes the vanishing boundary condition, by keeping the zero endpoint values outside the register.

The periodic grid treats the box as one period of length `L = upper - lower`. The point `upper` is the same point as `lower`, so the grid excludes it, and a wrap link joins $x_{K-1}$ to $x_0$. The kinetic matrix is circulant. For distinct neighbors it has $1/h^2$ on the diagonal and $-1/(2h^2)$ between neighbors. On a one-hot link, both $XX$ and $YY$ take $|10\rangle$ to $|01\rangle$ with amplitude 1. Multiplying their sum by $-1/(4h^2)$ therefore gives the required matrix element on each link, including the wrap link. The periodic one-hot kinetic term is that of [Liu et al. (2026)](https://arxiv.org/abs/2607.16996v1), Eq. (12).

For variable $j$ the wrap-link gate acts on qubits $jK$ and $jK+K-1$, which are neighbors only on hardware with ring connectivity. The `Plan`'s CX count includes it before routing.

The stencil approximates $-\psi''/2$ with local error $O(h^2)$ at every point for a smooth $L$-periodic function. For an objective that is not periodic on the box, the wrap link still moves probability directly between `x_0 = lower` and `x_(K-1) = upper - h`. Every row of the circulant matrix sums to zero, so the uniform initial state is its eigenvector with kinetic energy zero.

The periodic grid rejects `boundary_points=True`. With the one-hot encoding it requires an even $K$ of at least 4. The second-order one-hot product splits each variable's links into two layers of disjoint links. The wrap link has index $K-1$, which falls in the odd layer without meeting another odd link only when $K$ is even. This evenness requirement is a limit of the current circuit construction of the one-hot kinetic step, not of the periodic Laplacian ([Limitations and open work](../ROADMAP.md#qhd-core-models)).

$K = 2$ is excluded as a degenerate cycle, whose wrap link would repeat the link between points 0 and 1. The rule also holds for first order and for classical execution, so a one-hot Method accepts the same periodic grids for its quantum circuit and for its classical reference. The binary encoding uses no links and accepts $K = 2$ ([Binary encoding](#binary-encoding)).

### Tabulating the objective

Planning expands the objective in monomials and groups them by the variables they contain, one support table per group plus a constant. It expands about the point of each box nearest the origin, which is the origin itself whenever the box contains it.

For example, expanded about the origin, `(x - 1e7)**2` on a box of width 2 near 1e7 would store a table and a constant near 1e14 each, and their binary64 sum would keep the objective only to about 0.016. About the box point, the terms of that example stay below the squared box width.

A box away from the origin can therefore produce support groups that the plain expansion does not have, such as single-variable tables from a product term.

The expansion multiplies out the algebra around each exponential and holds every `exp(...)` whole, with its exponent as written. SymPy still combines powers and like products of an exponential, as in `exp(x)**2 = exp(2*x)`. Each term joins the support group of all its variables, those inside an exponential included.

The expanded form of `exp(-a (x - b)**2)`, `exp(-a b**2) exp(-a x**2 + 2 a b x)`, is equal on the reals. In binary64, however, its factors can underflow and overflow at a grid point where the Gaussian is finite. With a `Float` b, SymPy also pulls out `exp(-a b**2)` as a number. A product of such numbers, `exp(-900.0)` for `exp(-50*(x - 3.0)**2)*exp(-50*(y + 3.0)**2)`, lies below the binary64 range. Holding the exponentials whole removes only these intermediate range problems and does not make an arbitrary expression stable.

Any other power keeps one power (`power_exp=False`) and has its exponent expanded. Its base stays whole when it is a positive non-integer `Rational`, because expansion would write `(p/q)**g` as `p**g*q**(-g)`, and evaluating the parts separately introduces cancellation. When $p/q$ is near 1, the logarithm of the power is $g\log(p/q)$, while the split form subtracts $g\log q$ from $g\log p$. Rounding those two larger values can erase significant digits of their difference.

SymPy can separate an exponential from other factors of a logarithm or a power when the symbol assumptions establish that the exponential is positive. For real `x` and `y > 0`, `log(y*exp(-50*(x - 3.0)**2))` has the tables `-50*(x - 3.0)**2` and `log(y)`, with no exponential to underflow. Explicit grid verification and the augmented-Lagrangian checks evaluate the expression as written, so they refuse such an objective where its exponential underflows.

Because an exponent is evaluated as written, an exponent in monomials on a box far from the origin keeps its cancellation. For example, write `-x**2 + 2000*x - 1000000` near `x = 1000` as a square, `-(x - 1000)**2`.

An exponent written out with a `Float` constant is already split when SymPy builds it, so `-exp(-50*x**2 + 300.0*x - 450.0)*exp(-50*y**2 - 300.0*y - 450.0)` holds a constant of about `-1.36e-391` beside two exponentials. Binary64 reads that constant as zero although the term is an ordinary number, and a constant above the range reads as infinity. Separate factors lose range the same way with no such constant. In `exp(-800*x)*exp(400*y)*exp(400*z)` at `(1, 1, 1)`, the first factor reads as zero before the other two compensate it, and the value is 1.

QHD therefore regroups multiplicative groups of exponential factors, including powers of positive finite numerical bases, before numerical exponentiation. It applies this to groups with at least two such factors and to a single factor when a constant factor, constant subproduct or base leaves the normal binary64 range `[2**-1022, sys.float_info.max]`. A regrouped group is evaluated as

```text
T(x) = v(x) s exp(q(x)),   q(x) = sum_k log|c_k| + sum_j g_j(x) + sum_l h_l(x) log(b_l),
```

where:

- the `c_k` are its constants and `s` is the product of their signs,
- the `g_j` are the exponents of its `exp` factors,
- the `b_l**h_l` are its powers of positive finite numerical bases,
- `v` is the product of its other factors.

A group is the factors of one product, nested products included. A number such as `exp(10)` or `sqrt(2)` is one of its constants. A sum, a power of a product or a function is one factor of `v`, whatever it holds, and the products inside it form their own groups. Each logarithm is computed from the value received, before any binary64 conversion.

Each exponent keeps its numerical meaning and branch, and `v` stays outside the combined exponential. The identity holds for finite complex as well as real exponents, so a factor with a variable exponent falls under the rule whatever that exponent is. Each exponent is evaluated as the expression states it and the values are then added. The regrouping therefore preserves original domain restrictions and does not continue an expression across a pole. An unevaluated `exp(1/x)*exp(-1/x)` gives NaN at `x = 0` where it is evaluated as supplied, as `grid_minimum` does.

At a pole that the expansion cancels, write the extension you intend explicitly, or choose a box or grid inside the domain. Planning expands the objective before it tabulates, and the expansion can cancel a pole. The table then holds the continuous extension at that point without saying so. For example, `x*(1/x + 1)` and `(3/2)**(x*(1/x + 1))` on a grid containing `x = 0` plan with 1 and 1.5 there, although the supplied expressions are undefined at 0. A later `grid_minimum` refusal at that point does not change the executed Plan.

When a constant base is sufficiently close to 1 at the working precision, its logarithm comes from its distance from 1. When SymPy cannot resolve that distance, planning raises `ValueError`. Supplying the base as a `Float` with enough digits lets planning proceed.

For a normal finite exponential, the binary64 evaluation of `exp(q)` has relative error at most `expm1(eps_q) + eps_exp*exp(eps_q)`. Here `eps_q` is the absolute error of the computed exponent, phase included, and `eps_exp` the relative error of the exponential. A subnormal result has absolute accuracy only.

The regrouping changes rounding and can change table values and Plan ids. A product that was already accurate can lose a little accuracy. For example, for `2**(-1030)*exp(10)*exp(x)` at `x = 700`, the relative error goes from about `2.2e-16` to about `1.3e-14`. Cancellation, large phase sums, overflow in exponent arithmetic, final underflow and surrounding operations can still produce inaccurate finite results or a nonfinite evaluation. A finite-real check on each computed value rejects nonfinite values and nonzero imaginary parts. A finite zero or a zero `grid_minimum` gap is not a certificate against those errors, however.

A product outside this rule is evaluated as written. A constant with no exponential in its product stays a literal, so `x + 1e-310*y + 2*x*y` keeps its subnormal `y` table. A lone power with a normal base, such as `0.5**(x - 3.0)` or `10**(-20*(x - 3.0)**2)`, also stays as written, and so does a lone exponential with a normal constant. When `C*exp(g)` is the whole term, with `|C|` at most `sys.float_info.max` and `exp` correctly rounded at an exact `g`, a zero result means that `|C*exp(g)|` is at most about `4.4e-16`. That bound covers neither a further factor nor an enclosing function.

Silent errors at ordinary values remain outside the rule:

- `exp(-800*x)*sinh(400*y)*sinh(400*z)` gives 0 against 0.25 at `(1, 1, 1)`, because its exponential reads as zero, which the finite `sinh` factors cannot restore.
- `Float("1e-400")*cosh(x)*cosh(y)` has an all-zero table on `[440, 460]**2` with 16 points per variable, against values up to about `8.5e-3`.
- A `sqrt` around a regrouped product can lose its value before the square root, as in `sqrt(exp(-800*x)*exp(400*y)*exp(-400*z))*exp(400*w)` with symbols whose assumptions leave their reality unknown, which gives 0 at `(1, 1, 1, 1)` where its value is 1.
- A lone power of a base very near 1 keeps only the binary64 digits of its base, so `Rational(10**15 + 1, 10**15)**(10**15*x)` is wrong by about 10% on `(-1, 1)`. A binary64 `Float` base this near 1 prints as 1 and gives a flat table. Beside another exponential factor, the logarithm of such a base comes from the value received.

Applying `.rewrite(sp.exp)` gives a correct table for both the `sinh` and the `cosh` objective, because planning distributes the rewritten product into groups that it regroups. Evaluating the undistributed rewrite directly, as `grid_minimum` does, still gives NaN for the `sinh` objective near `(1, 1, 1)` and zeros for the `cosh` objective on that box.

Planning evaluates expanded support expressions, while `grid_minimum` evaluates the objective in its supplied form. These forms can evaluate to a finite number at different grid points. When verification completes, its gap is a consistency check using the same numerical evaluator, not an independent certificate against conversion or intermediate-range errors.

For example, planning can evaluate `pi*c*(exp(g) + y)` after distributing the product. In the original form the sum is one factor beside `c`, so `grid_minimum` refuses a point where `c` reads as zero and `exp(g)` overflows. Such a refusal leaves verification incomplete and does not by itself show that the planned table is wrong. For this example, supplying the explicitly distributed expression can make the groups available to both planning and `grid_minimum`.

Planning evaluates each support group into a finite float64 array. These values define the grid objective, and the objective values of read-out grid points and the refinement scores are computed from their entries. The augmented-Lagrangian layer also checks the original supplied functions at every point it compares, and explicit grid verification evaluates the original objective again. These checks use the original functions and can differ from the tables by numerical evaluation error. They go through the same generated binary64 evaluation as the tables, so they check consistency and can agree on an error common to both.

### Special functions

An objective can use the functions that NumPy evaluates and the special functions in this table, which SciPy evaluates on the grid. The table gives the order or branch and the real arguments on which each keeps SymPy's real value. The test suite compares each with mpmath at sixteen finite grid points of one box within its range. This comparison is evidence at those points and not a statement for every order, branch or singular point. Another order of a listed function goes to the same SciPy function without this comparison.

| Function | Order or branch, and real arguments |
| --- | --- |
| `besselj` | order 0 at real $x$, order 1/2 at $x > 0$ |
| `bessely` | order 1 at $x > 0$ |
| `besseli` | order 2 at real $x$ |
| `besselk` | order 0 at $x > 0$ |
| `airyai`, `airyaiprime`, `airybi`, `airybiprime` | real $x$ |
| `LambertW` | principal branch at $x \ge -1/e$, and `LambertW(x, -1)` at $-1/e \le x \lt 0$, compared away from $-1/e$ |
| `Si`, `erfi` | real $x$ |
| `Ci`, `loggamma` | $x > 0$ |
| `Ei` | real $x$ other than 0, so a grid that holds 0 is refused |
| `erfinv` | $-1 \lt x \lt 1$ |
| `erfcinv` | $0 \lt x \lt 2$ |
| `digamma` | real $x$ other than a nonpositive integer |
| `trigamma`, `polygamma(n, x)` | nonnegative integer order $n$, compared at $n = 1$, at $x > 0$ |

Python's `math` module evaluates `erf`, `erfc` and `gamma` one grid point at a time, and `beta` is a ratio of `gamma` values. Planning refuses an objective at a grid point where one of these functions is not a finite real number, such as a negative argument of `bessely` or `besselk`, or `LambertW` below `-1/e`. Any other special function that stays in the objective is refused, as `factorial` and the spherical Bessel functions `jn` and `yn` are.

`Ci` and `loggamma` refuse every nonpositive argument. This refusal restricts the two functions and does not show that the objective is nonreal, so `re(loggamma(x))` at `x = -0.5`, a real number, is refused too.

Rewrite a refused objective in one of these forms:

- Write `log(Abs(gamma(x)))` for `log|gamma(x)|`.
- Write the factorial of a real argument as `gamma(x + 1)`.
- `sympy.expand_func(sympy.jn(1, x))` writes a spherical Bessel function of integer order in sines and cosines.

### Time stepping

Step $k$ of `num_steps` covers `[k dt, (k+1) dt]` with `dt = total_time/num_steps` and applies the kinetic and potential weights that the [coefficient rule](#schedules-and-coefficient-rule) selects. The one-hot product orders each step as follows:

- First order applies the potential, then forward hopping.
- Second order applies potential halves around three kinetic steps: odd links with half weight, even links with full weight and odd links with half weight.

Disjoint links in a parity commute. The fused XX+YY gate keeps the coefficient sign. Compact number projectors implement `exp[-i angle*(product(n)-I/2**support)]`. The omitted physical identity phase is restored once.

`step_blocks(plan, k)` returns the blocks of step $k$ of a one-hot `Plan` with a circuit or the `ir_product` reference, in the order the circuit applies them. Each block comes with its qubits, angle, construction and CX count. The `Plan` keeps the support tables and step weights from which these blocks follow, so a block is formed when a step is listed, built or evaluated. The step does not support an arbitrary external control or an adjoint.

The second-order product had the higher fidelity to `theory_flavor="schrodinger"` with the same weights at every step count from 8 to 64 in both encodings, for example 0.99996 against 0.911 for the one-hot encoding at 64 steps. This comparison used an 8-by-8 periodic grid of a two-variable quadratic with a cosine term, the quadratic schedule, midpoint weights and $T = 1$ ([measured evidence](qhd_guide.md#measured-evidence)).

The one-hot first-order fidelity did not rise monotonically over that range. It was 0.72 at 8 steps, 0.32 at 16, 0.59 at 32 and 0.91 at 64, so check step refinement on the chosen model. A comparison at equal step count does not compare equal gate costs.

### Rotation threshold

`rotation_threshold` defaults to zero, preserving every computed nonzero angle. An explicit positive value drops rotations strictly below that angle in radians:

- On the one-hot encoding it drops every compiled hopping or projector block below the threshold.
- On the binary encoding it drops only the Walsh-string `Rz` rotations. The QFT controlled phases and dense diagonals stay, and `aqft_cutoff` truncates the QFT instead ([circuit synthesis](#circuit-synthesis)).

The `Plan`'s reconstruction record, `QHDReconstruction`, holds the following:

- the number of dropped rotations,
- the raw sum of their absolute angles,
- the sources of the physical phase,
- `pruning_error_bound`, an operator-norm bound on how far pruning moves the product in the circuit.

A dropped one-hot block differs from the identity by at most its angle, so for one-hot the bound is the exact angle sum, rounded upward once. The bound also includes the contributions that planning omits below the normal binary64 range ([normal binary64 range](qhd_limits.md#normal-binary64-range)). None of these recorded quantities is an objective-gap bound.

Planning rejects nonfinite and non-real objective values, including small nonzero imaginary parts, before pruning. Zero objective values are accepted.

### Classical evaluation of the model

`execution="classical"` explicitly evaluates the restricted Schrodinger model. `QHD(theory_flavor="ir_product")` evaluates the [numerical product reference](#binary-encoding), and `QHD(theory_flavor="split_step")` the symmetric split-step product of the [split-step evaluation](#split-step-classical-flavor). These classical evaluations use $K^d$ amplitudes, whereas exact circuit readout has $2^{dK}$ one-hot probabilities, or the same $K^d$ for the binary encoding. A classical evaluation of the model is not quantum execution, and by itself it is not an independent baseline.

`theory_flavor="schrodinger"` numerically evaluates the exponential of each step's Hamiltonian with the step weights of the coefficient rule. For the midpoint rule this is the exponential midpoint rule. It has no splitting error. For a time-dependent schedule it keeps the time-discretization error of the coefficient rule and is not the exact time-ordered evolution. For `QuadraticSchedule(gamma=0.0)` the Hamiltonian is constant, so there is no time-ordering or coefficient-quadrature error, but the numerical evaluation keeps its floating-point and solver error.

`theory_flavor="schrodinger"` applies SciPy's `expm_multiply`, whose roundoff lets the total probability of the unitary evolution differ from one by an amount that grows with each step's generator norm. On the one-hot encoding, `theory_flavor="ir_product"` applies each stored block's analytic action at its stored angle, a phase on the projector's grid slice or a rotation of the two slices that a hopping link joins (`theory._run_ir_product`). On the binary encoding it has a budget for the state operations on the computed phase arrays and the stored angles of the circuit's QFT operations.

Each classical evaluation therefore records its mass window, the allowed deviation of its computed total probability from one, and the reported probability masses must lie within it. The window is recorded as the argument `probability_window` of the `KernelApplication` record of the evaluation's numerical call. It is derived from those norms or that budget as the [engineering constants](../ENGINEERING_CONSTANTS.md#numerical-guards-and-tolerances) describe.

For `theory_flavor="schrodinger"`, the window is a first-order bound under two assumptions stated in [the error-budget derivation](../mathematics.md#expm-multiply-error-budget), not a measured error:

- SciPy's backward-error control must keep each substep's scaled generator 2-norm at or below its theta-table threshold, with norm estimates that do not underestimate the spectral radius of the trace-shifted generator.
- Its two-term stopping test, computed in the infinity norm, must bound the omitted Taylor tail by $2^{-53}$ times the substep result's 2-norm.

The split-step evaluation derives its window from its own state budget. [Numerical guarantees](qhd_limits.md#state-budgets) states the binary and split-step budgets and the budget that each classical evaluation uses.

### Objective constant

`theory_flavor="schrodinger"` and `theory_flavor="split_step"` evolve the potential of the support tables alone. The objective constant $c$ adds $b(t) c I$ to the Hamiltonian, which commutes with every operator and so contributes only the global phase `exp(-i c sum_k dt b_k)` over the step weights. The classical evaluation computes the probabilities before it multiplies the kept state by that phase. A constant such as 1e16, near which adjacent binary64 numbers are 2 apart, therefore cannot round the objective's variation away.

With `keep_state=True` planning rejects a constant in two cases. It rejects a constant whose phase `c sum_k dt b_k` exceeds the binary64 range, such as $c$ = 1e308 over two unit steps. It also rejects a constant whose phase-error budget ([Numerical guarantees](qhd_limits.md#objective-constant-and-running-phase-total)), evaluated upward, reaches $\pi$, because the budget then gives no guarantee on the kept state's phase. Without `keep_state` the same objective is accepted.

The quantum circuit and the `ir_product` reference apply the compiled identity phase before every readout. This phase is the one-hot sum of the kinetic diagonal, the projector identities and the constant, or the constant alone for the binary encoding. For the circuit and the `ir_product` reference, planning therefore rejects a phase beyond the binary64 range for every readout. The probabilities are accepted for any finite phase. The candidate, the objective values and the records include the constant. [Numerical guarantees](qhd_limits.md#objective-constant-and-running-phase-total) gives the budgets behind these phase rules.

### Schedules and coefficient rule

The Hamiltonian at time $t$ is $H(t) = a(t) T_{\rm kin} + b(t) V$, with $T_{\rm kin}$ the kinetic operator $-\Delta/2$ and $V$ the objective. `QHD.schedule` selects the weights $a$ and $b$ as one of three records. Each record holds only its own parameter. Its `kind` field names the formula and is part of the Method's content hash and of the saved Method.

| Record (`kind`) | $a(t)$ | $b(t)$ | Parameter | Source |
| --- | --- | --- | --- | --- |
| `QuadraticSchedule` (`"quadratic"`), the default | $1/(1+\gamma t^2)$ | $1+\gamma t^2$ | `gamma >= 0`, default 0.3 | [Kushnir et al. (2025)](https://arxiv.org/abs/2409.03121v1), Sec. 2.1 |
| `CubicSchedule` (`"cubic"`) | $2/(s+t^3)$ | $2t^3$ | `s > 0`, no default | [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1), Eq. (C.4) |
| `ShiftedCubicSchedule` (`"shifted_cubic"`) | $(2/(s+t))^3$ | $2t^3$ | `s > 0`, no default | [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Eq. (15), a replication option |

[Liu et al. (2026)](https://arxiv.org/abs/2607.16996v1), Eq. (92), write the cubic form with $s = 1$ as their QHD-C schedule, but the authors' code runs the shifted cubic form under that name, as `qhd-c`. With $s = 1$ only the shifted form reproduces the Rz counts of their Table II ([circuit synthesis](#circuit-synthesis)).

For $\gamma > 0$ the quadratic ratio $a/b = (1+\gamma t^2)^{-2}$ tends to zero as $t$ increases, satisfying the ratio condition after Eq. (1) of [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1). The value 0.3 is an illustrative working point also used in the optimization notebook. `QuadraticSchedule(gamma=0.0)` selects the undamped, time-independent model.

The cubic schedule follows the ODE model of Nesterov's accelerated gradient method, with $s$ removing the singularity of $2/t^3$ at $t = 0$ ([Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1)). Eliminating the momentum from the classical Hamiltonian $a|p|^2/2 + b f(x)$ gives $x'' - (a'/a) x' + a b \nabla f = 0$. The cubic schedule has damping $3t^2/(s+t^3)$ and gradient factor $4t^3/(s+t^3)$, which tends to 4. The shifted cubic schedule has damping $3/(s+t)$ and gradient factor $16t^3/(s+t)^3$, which tends to 16.

[Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1) present their Eq. (15) as the QHD-C schedule of [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1), but it defines different dynamics from that schedule, Eq. (C.4), so a result for one schedule does not carry over to the other.

The parameter $s$ belongs to the model, not to the time step. Refining `num_steps` keeps $s$ fixed, because changing $s$ changes the Hamiltonian. No schedule name carries a convergence guarantee for a finite grid or evolution time.

[Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1) set $s$ to their time step 0.001. The authors' code behind the published results of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1) counts $N_t$ time points, so its time step is `T/(N_t - 1) = 10/49999`, and it sets `s = T/N_t = 10/50000 = 2e-4`, close to that step. A reproduction therefore passes that value of $s$ explicitly.

#### Coefficient rule

`coefficient_rule` selects each step's weights:

- `"midpoint"`, the default, uses the point values $a(t_k)$ and $b(t_k)$ at the step midpoint `t_k = (k+1/2) dt`.
- `"integrated"` uses the step averages `A_k/dt` and `B_k/dt` of the interval integrals $A_k$ of $a$ and $B_k$ of $b$ over the step. The step's kinetic and potential exponents then equal $A_k$ and $B_k$, the first Magnus term of $H(t)$. Second order applies $B_k/2$ in each potential half and $A_k/2$, $A_k$ and $A_k/2$ to the odd, even and odd link layers.

Exact coefficient integrals remove the quadrature error of the coefficients but not the time-ordering error, which is nonzero when $T_{\rm kin}$ and $V$ do not commute and $a/b$ varies in time. The [error model](../glossary.md#error-model) therefore lists `midpoint_time` for the midpoint rule and `time_ordering` for the integrated rule.

The two rules differ most where $a$ varies quickly. For example, on the first interval $[0, s]$ of the shifted cubic schedule the kinetic integral is $3/s^2$, while the midpoint value $s a(s/2)$ is $64/(27 s^2)$, about 21% lower. This example compares coefficients, not final states.

The left-endpoint weights of Algorithm 1 of [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1) would leave the circuit and every classical evaluation first order in the step, even with symmetric placement, so no left-endpoint rule is offered. The [split-step evaluation](#split-step-classical-flavor) gives the Magnus term that such weights miss.

The [time-ordering error budget](qhd_resources.md#fault-tolerant-resources) takes the per-step minimum of the available derivative and integral bounds.

Both rules were second order in the convergence check of the [split-step evaluation](#split-step-classical-flavor), and their errors differed by less than 1%. The check used the quadratic schedule and both cubic schedules at $s = 1$ ([measured evidence](qhd_guide.md#measured-evidence)). The midpoint rule, which needs no interval integrals, is therefore the default. The check does not cover a small $s$, where the coefficients differ most and where the midpoint sum of $a$ depends strongly on the step count ([initial states](#initial-states-and-preparation)).

The interval integrals avoid the cancellation of their closed forms when a step is short compared with its start time. The docstrings of the `schedules` module derive their relative error bounds, at most 48 units of roundoff on the documented parameter range.

#### Work of the classical evaluations

The classical evaluation `theory_flavor="schrodinger"` makes one `expm_multiply` call per step. Planning counts the work of each call from the norm of its generator, so the work of one evolution grows with `sum dt a` and `sum dt b`. Both cubic forms raise it, because their kinetic weight is largest near $t = 0$ when $s$ is small and $b = 2t^3$ grows with the total time. Planning checks the total against `max_work` before any evolution. `theory_flavor="split_step"` counts a fixed amount per step instead, independent of $a$, $b$ and the objective's range. [Planning limits](qhd_limits.md#classical-kernel-work-and-bytes) gives both counts.

The Schrodinger limit check depends on the generator norm, including the kinetic scale and the relative-potential range. A smaller time step can reduce a finite step norm, but it cannot repair an earlier overflow while forming the weighted kinetic or potential terms. A coarser grid or wider box can reduce the kinetic scale. For the shifted cubic schedule, increasing `s` lowers the kinetic weight. These changes affect the model.

For a fixed grid, tables, initial state and step count, the work that planning counts for the split-step evaluation does not increase with the potential's amplitude or the schedule weights. Its numerical error budget can still change. Switching `theory_flavor` therefore changes both the computational procedure and its approximation.

### Split-step classical evaluation {#split-step-classical-flavor}

`QHD(theory_flavor="split_step")` with `execution="classical"` evolves the $K^d$ grid amplitudes with one symmetric (Strang) product per step:

```text
exp(-i dt b_k V/2) exp(-i dt a_k T_kin) exp(-i dt b_k V/2)
```

Here $(a_k, b_k)$ are the step weights of the [coefficient rule](#schedules-and-coefficient-rule). Under `"integrated"` the kinetic exponent is the step integral $A_k$ and the two potential halves are equal, $B_k/2$ each, which needs only the whole-step integrals. The evaluation starts from the Method's `initial_state`, as the other `theory_flavor` values do.

The kinetic factor is applied exactly in the eigenbasis of the kinetic operator, one transform pair per variable along that variable's axis of the lexicographic array. This product is the symmetric second-order form of the pseudo-spectral step of [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1), Eq. (C.3), which applies the potential and then the kinetic factor with left-endpoint weights and is first order.

#### Kinetic operators

`kinetic_model` selects the kinetic operator $T_{\rm kin}$. `"finite_difference"`, the default, is the stencil that the circuit and every classical evaluation apply. On both Dirichlet grids its eigenvectors are the sine vectors $\sqrt{2/(K+1)} \sin(\pi (j+1) r/(K+1))$ of orthonormal DST-I, with eigenvalues $(2/h^2) \sin^2(\pi r/(2(K+1)))$ for $r = 1..K$. Each grid uses its own spacing $h$, and the endpoint grid keeps its endpoint amplitudes dynamical. On the periodic grid the Fourier modes diagonalize the circulant stencil with eigenvalues $(2/h^2) \sin^2(\pi k/K)$ ([Result 37](../mathematics.md#r37)).

`"spectral"`, available on the periodic grid only, is the Fourier operator of $-\Delta/2$ with eigenvalue $2 \pi^2 q^2/L^2$ for period $L = K h$. The signed index is $q = k$ for `k < ceil(K/2)` and $k - K$ otherwise, the order of SciPy's `fftfreq`. For example, for $K = 8$ the modes carry $q = 0, 1, 2, 3, -4, -3, -2, -1$.

The split-step evaluation calls `scipy.fft.dst(type=1, norm="ortho")`, which is its own inverse, and `scipy.fft.fft` and `ifft` with `norm="ortho"`. The spectral model is rejected in two cases:

- The Dirichlet boundary rejects it, because its Fourier modes do not vanish at the box ends.
- The one-hot circuit, the one-hot `theory_flavor="ir_product"` and `theory_flavor="schrodinger"` reject it, because they apply the finite-difference stencil, while the binary circuit and the binary `theory_flavor="ir_product"` apply the same eigenvalues between a QFT and its inverse ([Binary encoding](#binary-encoding)).

The two kinetic models are different operators on the same grid. For $|q| \le K/2$ their energies $E_{\rm sp}$ and $E_{\rm FD}$ satisfy, by [Proposition 43](../mathematics.md#r43),

```math
 0 \le E_{\rm sp} - E_{\rm FD} \le 2 \pi^4 q^4 h^2/(3 L^4).
```

At a fixed physical momentum the two energies therefore agree to $O(h^2)$, while at the Nyquist mode their ratio is $\pi^2/4$ and the norm of their difference grows as $1/h^2$.

Write `T_kin_FD` and `T_kin_sp` for the finite-difference and spectral kinetic operators. For the same initial state, Duhamel's formula gives the following inequality:

```text
||psi_FD(T) - psi_sp(T)|| <= ∫ |a(t)| ||(T_kin_FD - T_kin_sp) psi_sp(t)|| dt
```

The difference between the two models therefore depends on the momentum content along the whole trajectory, not only on the initial or final positions. The error model of a spectral `Plan` lists the source `kinetic_model`.

#### Time discretization error

The time error has three separate parts, for a fixed grid, objective and schedule parameter and weights $a$ and $b$ with four bounded derivatives in time.

**Coefficient quadrature.** The midpoint rule's frozen point values miss the first Magnus correction `-i (dt³/24)(a'' T_kin + b'' V)` at the step midpoint, which the integrated rule's exact integrals remove. A left-endpoint rule would miss `-i (dt²/2)(a' T_kin + b' V)` and be first order even with symmetric placement, so it is not offered.

**Time ordering.** The Magnus term `Omega_2 = (dt³/12)(a b' - a' b)[T_kin, V] + O(dt⁵)` remains under both rules, so exact coefficient integrals do not make a noncommuting problem exact in time.

**Splitting.** Write `A = dt a_k` and `B = dt b_k` for the full-step kinetic and potential exponents of the [coefficient rule](#schedules-and-coefficient-rule), equal to the step integrals $A_k$ and $B_k$ under `"integrated"`. The symmetric product adds the Baker-Campbell-Hausdorff terms of the splitting,

```math
 (i A^2 B/12)[T_{\rm kin}, [T_{\rm kin}, V]] + (i A B^2/24)[V, [T_{\rm kin}, V]],
```

which `theory_flavor="schrodinger"` does not have.

Each step therefore has local error O(dt³), and the global error at fixed total time is O(dt²) under both rules.

The constants depend on commutators and schedule derivatives, so they are not uniform as $s$ tends to zero, the grid is refined or a penalty grows. A nonsmooth objective, such as a Powell–Hestenes–Rockafellar (PHR) penalty or Ackley's cusp, does not change the order in dt of this finite model, but error estimates that assume a smooth potential do not apply to it. Refining `num_steps` keeps the schedule parameter $s$ fixed, which a convergence check of one Hamiltonian requires. For $[T_{\rm kin}, V] = 0$, which on a grid means an objective that is constant on the grid points, the integrated rule is exact at any step count.

In a convergence check, the split-step error against an independent adaptive ODE solution fell by a factor of about 4.0 from 128 to 256 steps for all three schedules under both rules, and the errors of the two rules differed by less than 1% at each step count. The check used the one-dimensional two-mode cosine of [Liu et al. (2026)](https://arxiv.org/abs/2607.16996v1) on an eight-point periodic grid with the kinetic ground state, $T = 1$ and $s = 1$ for both cubic forms ([measured evidence](qhd_guide.md#measured-evidence)). The time-ordering and splitting terms that the integrated rule keeps have the same local order dt³ as the quadrature error it removes.

On a Dirichlet grid the uniform state has probability in excited kinetic modes, which pick up phases of about `E_k ∫ a dt` while $a(t)$ is large, as [Initial states and preparation](#initial-states-and-preparation) explains. The midpoint rule approximates that integral by `sum dt a(t_k)`, whose value changes strongly with the step count under a cubic schedule with small $s$, whereas the integrated rule uses the exact integral. On the periodic grid the uniform state is the zero-momentum eigenstate, whose kinetic energy is zero in both kinetic models.

#### Work and step counts

Compare `theory_flavor="schrodinger"` and `theory_flavor="split_step"` at a common final-state error, because they need different step counts. `theory_flavor="schrodinger"` has no splitting error. `theory_flavor="split_step"` applies its kinetic factor through transforms whose work per step does not depend on the penalty or the schedule weights, but its commutator terms can require more steps as a penalty grows. [Planning limits](qhd_limits.md#classical-kernel-work-and-bytes) gives the work and byte counts of the split-step evaluation.

A larger penalty can increase the range of the augmented objective and, with `theory_flavor="schrodinger"`, the planning work counted from its generator norm. The range need not grow monotonically, because the objective, linear multiplier term and quadratic penalty can cancel.

Planning counts 19 times as many units of work for `theory_flavor="schrodinger"` as for split-step under the quadratic schedule and 1.9 million times as many under `ShiftedCubicSchedule(s=2e-4)`, while the split-step count stays at 4.7e7. These counts are for the two-dimensional Ackley function on [-5, 5]² mapped to the unit square, with $K = 32$ on the default Dirichlet interior grid, 1000 midpoint steps and total time 10 ([measured evidence](qhd_guide.md#measured-evidence)). They are ratios of nominal units of planning work, which the `Plan` records as estimates with SciPy's internal work unknown, not measured runtimes or operation counts.

In one comparison, split-step reached each target with less counted planning work and less wall time than `theory_flavor="schrodinger"` in every case, although `theory_flavor="schrodinger"` often reached a target with fewer steps. The comparison used these settings ([measured evidence](qhd_guide.md#measured-evidence)):

- the two-dimensional Dirichlet interior grid with $K = 32$ or 64,
- the potential $(x-1)^2 + (y-1)^2 + (\rho/2) \max(0, x^2 + y^2 - 1)^2$ on [-1, 1]² with $\rho$ from 1 to 512,
- $T = 1$ and the kinetic ground state,
- integrated coefficients of the quadratic schedule ($\gamma$ 0.3) or of either cubic schedule with $s = 1$,
- step counts from 16 to 2048,
- `max_work` and `max_bytes` raised to 1e10,
- targets of phase-aligned state errors of 1e-3 and 1e-4.

At 1e-3 the ratio of Schrodinger to split-step wall time was 2.0 to 9.0 at $K = 32$ and 4.3 to 34 at $K = 64$. It was at least ten in 10 of the 12 $K = 64$ cases at 1e-3, in 5 of 12 at 1e-4 and in none at $K = 32$. A larger penalty could lower the ratio, because split-step then needed more steps. These were single timings on one machine.

With `ShiftedCubicSchedule(s=2e-4)` and the same raised limits ([measured evidence](qhd_guide.md#measured-evidence)), the limit check rejected `theory_flavor="schrodinger"` before evolution at every tested step count from 32 to 2048, while split-step at $K = 64$ and $\rho$ 512 needed about 16,384 steps to reach an error near 1e-4. These measurements give no general crossover rule. Check step refinement on the chosen problem, particularly before reusing a Schrodinger step count with split-step.

For example, an [augmented-Lagrangian run](qhd_constrained.md#constrained-problems) with 200 split steps stopped after one round at objective 33.2. With 3,200 split steps it reached objective 7.97, the point that `theory_flavor="schrodinger"` reaches with 200 steps, and 6,400 steps changed neither the point nor the number of rounds and levels. The run used the constrained Rastrigin problem of [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1) with $K = 32$ on the Dirichlet interior grid of [-5, 5]², $T = 10$, the quadratic schedule with midpoint coefficients, the kinetic ground state and three levels of [refinement](qhd_refinement.md#box-refinement) in each round ([measured evidence](qhd_guide.md#measured-evidence)).

#### Mass and tie windows

The mass window of the split-step evaluation and the upper limit of its tie window, recorded as `tie_window_ceiling`, come from the `Plan`'s state budget. The evaluation selects its most probable point with the smaller budget observed on the state's own trajectory. [Numerical guarantees](qhd_limits.md#state-budgets) derives both.

### Initial states and preparation

`QHD.initial_state` selects the state that the circuit and every classical evaluation start from, and `QHD.init_prep` selects how quantum execution prepares it. Each state is a product of nonnegative per-variable amplitude vectors on the grid points of that variable. Planning evaluates the vectors and the error bound of the classical start vector once and records both in the `Plan`, as `QHDReconstruction.initial_amplitudes` and `initial_state_error`. Solving and analysis therefore do not evaluate them again.

Quantum execution prepares each recorded vector in its variable's register. The classical evaluations start from the tensor product of the recorded vectors in lexicographic grid order for a general product state. For the uniform state and the kinetic ground state on the periodic grid they fill $1/\sqrt{K^d}$ directly. The construction error of that vector, $2u$ with $u = 2^{-53}$, is then the start term of its [state budget](qhd_limits.md#state-budgets).

| Record (`kind`) | Amplitude at grid point $i$ of variable $j$, before normalization | Source |
| --- | --- | --- |
| `UniformState()` (`"uniform"`) | 1 | [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1), Algorithm 1 step 3 |
| `KineticGroundState()` (`"kinetic_ground"`), the default | $\sin(\pi (i+1)/(K+1))$ on the Dirichlet grids, 1 on the periodic grid | Ground state of the finite-difference kinetic operator, derived in the record's docstring |
| `GaussianState(center=c, widths=sigma)` (`"gaussian"`) | $\exp(-(x_{ji} - c_j)^2/(2 \sigma_j^2))$ at the grid coordinate $x_{ji}$ | Warm start. See the note below the table on [Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1). |

[Wu et al. (2026)](https://arxiv.org/abs/2605.12066v1), Sec. VI, state a uniform start, while the authors' code behind their published refinement results starts every refinement level after the first from the Gaussian state, centered at the best point found so far. `BoxRefinement(level_initial_state="best_point_gaussian")` offers this start.

#### Kinetic ground state

On both Dirichlet grids the kinetic operator of one variable is $T_{\rm chain}/h^2$, where $T_{\rm chain}$ is the $K$-by-$K$ tridiagonal matrix with diagonal 1 and off-diagonals -1/2. The interior grid and the grid with boundary points therefore share the ground-state vector, whose energy is $2 \sin^2(\pi/(2(K+1)))/h^2$. On the grid with boundary points it does not vanish at the box endpoints.

On the periodic grid the one-variable operator is the circulant $C/h^2$ with $C = I - (S + S^T)/2$ for the cyclic shift $S$. Its Fourier eigenvalues $2 \sin^2(\pi r/K)/h^2$ vanish only for $r = 0$, whose eigenvector is constant, so there `KineticGroundState()` is the uniform state with kinetic energy zero. For several variables the ground state is the product of the per-variable vectors. [Result 37](../mathematics.md#r37) gives these spectra.

#### Gaussian state

The center of a Gaussian is a point in the coordinates of the solved problem, and it may lie outside the box. The coordinates of the solved problem are the original coordinates for `solve` and the unit coordinates of each level box in a search-model [box refinement](qhd_refinement.md#box-refinement). The widths of the Gaussian are in the same coordinates. The amplitude, not the probability, has width $\sigma_j$. The continuous probability density, proportional to $\exp(-(x_j - c_j)^2/\sigma_j^2)$, therefore has standard deviation $\sigma_j/\sqrt{2}$ along variable $j$. Any finite center and any finite positive widths are accepted.

On the periodic grid the Gaussian uses the chart distance $|x_{ji} - c_j|$ between coordinates of the solved problem's box `[lower, upper)`, not the distance on the circle. For a center near one end of the period, the points near the other end, its neighbors through the wrap link, therefore get the small amplitudes of their chart distance ([Limitations and open work](../ROADMAP.md#qhd-core-models)).

Each variable's exponents $(x_{ji} - c_j)^2/(2 \sigma_j^2)$ are shifted by their minimum before exponentiation. The largest amplitude is therefore exactly 1 before normalization, and the state never underflows to zero, however far the center lies from the box. If every exponent of a variable exceeds the binary64 range, the grid point at the smallest distance from the center gets the whole amplitude of that variable, and points at equal rounded distances share it.

The construction error bound of the start vector is finite for every input. It grows with the exponents, about $10u$ times the exponent per entry. For a center far outside the box with steeply decaying amplitudes, the error is measured against the largest entry, which stays exact, and the bound stays near $7u$ per variable. When the rounding of the exponents cannot be bounded, or when rounded distances tie, the bound becomes the distance of two nonnegative vectors of norm about one, about $\sqrt{2}$. The tie window of the classical evaluation then covers every point.

#### Choosing the initial state

The choice of initial state matters most when the kinetic weight $a(t)$ is large at early times, as for the cubic schedules with small $s$. On a Dirichlet grid the uniform state is not an eigenstate of the kinetic operator. For one variable its probability outside the kinetic ground state is as follows:

```text
1 - 2 cot²(pi/(2(K+1)))/(K(K+1))
```

This probability is 0.165 for $K = 32$ and 0.177 for $K = 64$, with limit $1 - 8/\pi^2 \approx 0.189$. For two variables it is 0.303 for $K = 32$ and 0.323 for $K = 64$.

While $a(t)$ is large, each kinetic eigencomponent of energy $E$ picks up a phase of about `E ∫a dt`. Under the midpoint rule the discrete value of this integral depends strongly on the step count. For example, for the shifted cubic schedule with $s$ = 2e-4 and total time 10, the midpoint sum `sum dt a` is about 6.0e5 with 1000 steps and 2.6e7 with 10000 steps, while the integral is about 1.0e8. A result from the uniform state then depends on the time discretization through this component.

The kinetic ground state is an eigenstate of the kinetic operator, so on a Dirichlet grid it has no such component. On the periodic grid the uniform state is itself the kinetic ground state, so either record starts there without this dependence. A Gaussian contains several kinetic eigencomponents and does not share this property. It concentrates the initial probability near a chosen point, which suits a warm start such as a later level of a box refinement.

`KineticGroundState()` is the default. It is the ground state of the kinetic term, whose weight relative to the potential, $a(t)/b(t)$, is largest at $t = 0$, and it has no excited kinetic component whose phase depends on the step count. Under the quadratic schedule both terms are present at $t = 0$, so it is not an eigenstate of $H(0)$, and the choice carries no adiabatic or global-optimization guarantee. On the periodic grid it is the uniform state. On the Dirichlet grids its structured one-hot preparation has the same $3(K - 1)$ CX per variable as the uniform state's.

In a comparison with the uniform state, the kinetic ground state gave the smallest best-point distance in all six standalone [refinement runs](qhd_refinement.md#box-refinement) with the most probable point, on a double well, an anisotropic quadratic and the Ackley function. For the [constrained Rastrigin problem](qhd_constrained.md#constrained-problems), the final distance with the most probable point was 0.0013 for the kinetic ground state and 0.034 for the uniform state. The comparison used two-variable Dirichlet grids, the classical Schrodinger model, the quadratic schedule and exact readout without shot sampling, subject to numerical rounding ([measured evidence](qhd_guide.md#measured-evidence)).

The kinetic ground state is not better everywhere:

- The refined run with the most probable point on a mixed-scale problem took 5 rounds instead of 3.
- The unrefined `mode_or_mean` run on the unit disk ended farther from the optimum, distance 0.023 against 0.00079.

`theory_flavor="split_step"` with 3,200 steps gave the same refined constrained Rastrigin distances, 0.0013 against 0.034, so `theory_flavor="schrodinger"` and `theory_flavor="split_step"` share this default. `UniformState()` is available for the uniform start of [Leng et al. (2023)](https://arxiv.org/abs/2303.01471v1).

#### Preparation circuits

`init_prep="structured"`, the default, prepares the initial state with the library's structured circuit for the Method's encoding and initial state, and the `Plan` records its CX count. Each encoding supplies its own construction. On the one-hot encoding it is a linear chain in each register. With amplitudes $\alpha_i$ and remaining norms $r_m = \sqrt{\sum_{i \ge m} \alpha_i^2}$, an X gate excites the register's first qubit. Link $m$ then applies a controlled RY with `cos(theta_m/2) = alpha_(m-1)/r_(m-1)`, followed by a CX that moves the excitation to qubit $m$. For the uniform state this is the standard linear W-state construction.

The chain stops after the register's last positive amplitude, because every later link would act as the identity. It also stops before the first link whose rotation parameter $\theta_m/2$ would fall below the normal binary64 range, and the omitted links are counted in the `state_preparation` error source ([fault-tolerant resources](qhd_resources.md#fault-tolerant-resources)). Each link applies a controlled RY followed by a CX. The controlled RY decomposes into two CX and two single-qubit rotations, giving three CX per built link, at most $3d(K-1)$ in total, and the `Plan`'s CX count covers exactly the links in the built circuit ([Proposition 53](../mathematics.md#r53)).

The other two options are:

- `"qiskit_state_preparation"` appends one Qiskit `StatePreparation` per register with the one-hot embedding of that register's amplitudes, a vector of $2^K$ entries. The `Plan` then records no CX count.
- `"none"` estimates the resources of the evolution alone. You can inspect its gate counts and register widths with `nwqlib.estimate(plan)`. Without initial-state preparation there is no complete run, so `plan.measurements` leaves the shot and visit counts unavailable. Both `prepare` and `solve` raise `ApplicabilityError` before creating a Run folder. To run QHD, plan again with a preparation supported by your encoding and initial state. Classical execution rejects `"none"`.

## Binary encoding

`QHD(encoding="binary", boundary="periodic", num_grid_points=2**b)` stores grid index $n_j = \sum_l 2^l n_{j,l}$ of variable $j$ in the $b$ qubits $jb$ to $jb+b-1$, bit $l$ on qubit $jb+l$. The register has $2^{db} = K^d$ states and each of them is a grid point, so `invalid_mass` is zero and `valid_mass` is one up to roundoff.

The encoding requires the periodic grid, whose kinetic operator the quantum Fourier transform (QFT) diagonalizes, and $K$ a power of two, the number of states of a $b$-qubit register. Any $b \ge 1$ is accepted. At $K = 2$ each point's two neighbors are the other point, so the finite-difference stencil is $(I - X)/h^2$ with energies 0 and $2/h^2$, and one H conjugation applies it. A Dirichlet kinetic term would need a sine-transform circuit, which the binary encoding does not have.

Qiskit's statevector index of a grid tuple is $z = \sum_j n_j K^j$, with variable 0 in the low-order qubits, while the classical evaluations use the lexicographic index $i = \sum_j n_j K^{d-1-j}$. The permutation $P|i\rangle = |z\rangle$ reverses the order of the variable axes and keeps the bits within each variable. Analysis, the classical product and verification convert between the two orders with it.

The binary encoding changes the circuit and not the finite model. Let $A=\Delta t\,a_k$ and $B=\Delta t\,b_k$ be the kinetic and potential step exponents, respectively. Writing $U_{\rm kin}$ for the kinetic factor, each step applies the potential and kinetic factors in the same order as the one-hot circuit, first order $U_{\rm kin} \exp(-i B V)$ and second order $\exp(-i B V/2) U_{\rm kin} \exp(-i B V/2)$. Under the integrated coefficient rule both potential halves apply $B_k/2$.

For variable $j$ with kinetic eigenvalues $E_k$, the kinetic factor on its register is $F^\dagger\operatorname{diag}(e^{-i A E_k})F$, where $F$ is Qiskit's QFT $|n\rangle \to K^{-1/2} \sum_k \exp(2 \pi i k n/K) |k\rangle$. Qiskit's sign is opposite to that of the forward discrete Fourier transform. Both [kinetic models](#kinetic-models) depend on $k$ only through $\min(k, K - k)$, however, so `E_(-k mod K) = E_k`, and this conjugation is the same operator as the classical Fourier-space evolution.

With exact QFTs and no pruned rotation the factor applies each variable's periodic kinetic operator exactly. The one-hot product instead splits the kinetic term over overlapping links, so the two encodings give different circuits at a finite step count, and each is compared with its own product formula.

Both encodings have $K^d$ valid grid states. The full one-hot Hilbert space also contains invalid states, whereas binary encoding uses every basis state for a grid point. Changing boundary conditions or grid size changes the finite problem.

A local quantum simulation on Aer checks the memory of the encoded state, $16 \cdot 2^w$ bytes for $w$ qubits plus its readout, against `ExecutionLimits.simulator_memory_mb` before it counts the circuit against its limits or builds it. When the one-hot state does not fit, the error gives the qubit count of `encoding="binary"` for a periodic grid with a power-of-two `num_grid_points`.

### Kinetic models

The kinetic factor applies the periodic eigenvalues $E_k$ of `kinetic_model` in Fourier-index order, the same values as the [split-step evaluation](#split-step-classical-flavor):

- `"finite_difference"` applies $E_k = 2 \sin^2(\pi k/K)/h^2$, the eigenvalues of the circulant stencil, so the binary circuit and the one-hot circuit approximate the same model.
- `"spectral"` applies $E_k = 2 \pi^2 q_k^2/L^2$ of the signed index $q_k$.

The [split-step evaluation](#split-step-classical-flavor) bounds the difference between the two models. The spectral model runs on the binary circuit, under the binary `theory_flavor="ir_product"` and under `theory_flavor="split_step"`.

[Liu et al. (2026)](https://arxiv.org/abs/2607.16996v1), Sec. IV E, introduce the quadratic kinetic phase to replace the dense kinetic diagonal by one- and two-bit terms, and study it numerically in Sec. V C. Their Eq. (89) approximates the finite-difference eigenvalue by the continuum form, and their Eqs. (90)–(91) expand $k^2$ with the unsigned index $k = \sum_l 2^l k_l$. The unsigned square assigns $(K - 1)^2$ to the index $K - 1$, which is momentum -1, for example 49 instead of 1 at $K = 8$. It breaks the symmetry $E_{-k} = E_k$ that makes the QFT conjugation equal to the Fourier-space evolution. The low-momentum form of Eq. (89) is the signed one, so NWQLib implements only the signed index.

The weights of the signed index, $w_l = 2^l$ for $l \lt b - 1$ and $w_{b-1} = -2^{b-1}$, give

```math
 q^2 = (1 + \sum_l w_l^2)/4 + (1/2) \sum_l w_l Z_l + (1/2) \sum_{l\lt m} w_l w_m Z_l Z_m,
```

still $b$ single-Z and $b(b-1)/2$ two-Z strings ([Proposition 43](../mathematics.md#r43)).

### Circuit synthesis

`BinarySynthesis` holds the circuit choices. `qft_bit_reversal="relabel"`, the default, omits the swap layers of both QFTs. The swap-free QFT is $W = R F$, with $R$ the bit reversal of the register, and for any diagonal $D$, $W^\dagger (R D R) W = F^\dagger D F$. Applying the phase table `v[rev_b(k)]` between the swap-free QFT and its exact inverse therefore gives the same kinetic factor with `6 floor(b/2)` fewer CX. It leaves no permutation on the position register ([Proposition 44](../mathematics.md#r44)). `"swap"` keeps Qiskit's swap layers.

`aqft_cutoff=m` keeps the controlled phases between wires at distance $r \le m$, whose angles are $\pi/2^r$, and drops the rest, the approximate QFT of [Coppersmith (2002)](https://arxiv.org/abs/quant-ph/0201067v1). This is Qiskit's `approximation_degree = max(0, b - 1 - m)`, and `None`, the default, keeps the exact QFT.

One truncated QFT differs from the exact one in operator norm by at most

```math
 e_F = \min(2, \sum_{r=m+1}^{b-1} (b - r)\, 2 \sin(\pi/2^{r+1})).
```

A matched pair around an exact diagonal differs in operator norm by at most $2 e_F$, and the product of $N_s$ steps with one conjugation per variable by at most $\min(2, 2 N_s d e_F)$ ([Proposition 44](../mathematics.md#r44)). The reconstruction records that total as `aqft_error_bound`, and the error model lists `aqft_truncation`. At $b = 6$ the bound $2 e_F$ of one conjugation is 0.196 for $m = 4$, 0.980 for $m = 3$ and the cap 2 for $m \le 2$.

Each support table $S$ becomes a real diagonal on $|S| b$ qubits, addressed by $z_S = \sum_t n_{j_t} K^t$ over its variables in increasing order. `potential` and `kinetic_phase` select how each diagonal is synthesized:

- `"dense_diagonal"` passes the phases `-x v[z]` of exponent $x$ to the exact phase-diagonal construction of [Shende et al. (2006)](https://arxiv.org/abs/quant-ph/0406176v5), Theorem 7, p. 10. In that construction a multiplexed Rz with $k$ select bits costs $2^k$ CX, by the count after their Theorem 8, p. 11. The diagonal costs $2^n - 2$ CX on $n$ qubits whatever the values, and none for an all-zero table.
- `"walsh_rotations"` expands the table in Pauli-Z strings with the Walsh coefficients `c_m = 2**(-n) sum_z (-1)**popcount(m & z) v[z]`, as [Liu et al. (2026)](https://arxiv.org/abs/2607.16996v1) do in their Sec. IV A (Eqs. (53)–(54)). It applies one parity-ladder `Rz(2 x c_m)` per string, with $2(w - 1)$ CX for weight $w$, the rotation of their Eqs. (57)–(58) and the CX count of the sentence after them. The identity coefficient becomes a global phase. The kinetic tables use their exact Pauli expansions, $(b - 1) 2^{b-1}$ CX for finite difference, whose nonzero strings all contain the top bit, and $b(b - 1)$ for the signed spectral square.
- `"min_cx"`, the default, compares the two counts for each table at the exponent of each block and takes the smaller, Walsh rotations on a tie. For the kinetic phase this selects Walsh rotations for the spectral model at every $b$ and for finite difference at $b = 2$, and the dense diagonal for finite difference from $b = 3$. It minimizes the CX count of each table separately. It does not minimize Rz or T counts, depth, routed CX on limited connectivity, or the CX of a jointly synthesized potential whose strings share parity networks.

| $b$ | QFT, relabel | QFT, swap | Dense kinetic phase | Finite-difference Walsh | Spectral Walsh |
| --- | --- | --- | --- | --- | --- |
| 1 | 0 | 0 | 0 | 0 | 0 |
| 2 | 2 | 5 | 2 | 2 | 2 |
| 3 | 6 | 9 | 6 | 8 | 6 |
| 4 | 12 | 18 | 14 | 24 | 12 |
| 5 | 20 | 26 | 30 | 64 | 20 |
| 6 | 30 | 39 | 62 | 160 | 30 |

The table gives CX counts at Qiskit optimization level 0. One kinetic factor costs two QFTs plus its phase diagonal. An AQFT cutoff $m$ replaces the controlled-phase part of a QFT by $2 \sum_{r \le m} (b - r)$.

`rotation_threshold` drops the Walsh rotations whose angle magnitude is strictly below it, and records their number and absolute angle sum. It also records `pruning_error_bound`, half that sum, because `||Rz(theta) - I|| <= |theta|/2`. The bound sums the dropped binary64 angles exactly, halves the sum exactly, adds the exact error bounds of the rotations and dense phase entries omitted below the normal binary64 range, and rounds the result upward once. It is therefore never below the exact value and is exactly zero when nothing is removed. The threshold never prunes the dense diagonal.

A two-variable objective whose one coupled table has all 1023 Walsh strings needs 8194 CX per potential factor with Walsh rotations and 1022 with the dense diagonal. The normalized Ackley function of [Liu et al. (2026)](https://arxiv.org/abs/2607.16996v1) at $K = 32$ is such an objective. At $K = 64$, with all 4095 strings, Walsh rotations need 40962 CX and the dense diagonal 4094.

Because `min_cx` takes the cheaper of the two counts for each table, its CX count never exceeds that of Walsh rotations with the same computed coefficients and pruning. Fewer CX gates do not imply fewer T gates or a lower physical cost, which also depend on the rotation angles and the allocation of the synthesis error ([fault-tolerant resources](qhd_resources.md#fault-tolerant-resources)). Kinetic factors and preparation add their own costs, and a second-order step applies the potential twice.

A support table's Walsh coefficients come from a fast Walsh–Hadamard transform of its rounded values, so a coefficient that is zero for the exact polynomial can come out as a rounding residue of order $u$ times the table's scale. Such a coefficient is not a proved zero, and its rotation stays in the circuit unless `rotation_threshold` removes it. A polynomial table has few nonzero strings in exact arithmetic but rounding residues on the others, so Walsh rotations pay off there only with a threshold that removes the residues.

The CX count of a binary `Plan` is the sum of its recorded block counts, the count of the circuit transpiled to CX and single-qubit gates at optimization level 0 before routing. Its rotation count includes three phase gates per controlled phase, one Rz per Walsh string and the $2^n - 1$ multiplexor angles of a nonzero dense diagonal. Both counts are upper bounds for later optimization, and angle-specific Clifford or T replacement can only lower the rotation count.

On the binary encoding the structured preparation, `init_prep="structured"`, is one H per qubit, which prepares the uniform grid state exactly and with no CX. On the periodic grid the default kinetic ground state is the same state. A Gaussian initial state needs `init_prep="qiskit_state_preparation"`, one Qiskit `StatePreparation` of $K$ amplitudes per register, and the `Plan` then records no CX count.

#### Reproducing published counts

The counts of Table II of [Liu et al. (2026)](https://arxiv.org/abs/2607.16996v1) use Walsh-rotation potentials, dense kinetic phases, swap layers and first-order steps. These options reproduce the per-step binary CNOT and Rz counts of their Table II for the four two-dimensional problems at N = 32 and 64. The reproduction uses `rotation_threshold=1e-12`, `ShiftedCubicSchedule(s=1)`, `total_time=10` and 100 steps on the periodic box [0, 1]² ([measured evidence](qhd_guide.md#measured-evidence)).

The Rz count is the number of rotations in the built circuit farther than 1e-12 from a multiple of $\pi/2$, averaged over the 100 steps. Table II of [Liu et al. (2026)](https://arxiv.org/abs/2607.16996v1) prints the integer part of that average. For example, it gives 1,189 for their Ackley function at N = 32, where the average is 1189.72, the authors' 100-step total of 118972 in their analysis notebook (`experiments/res_ana/20260613_nisq_res_ana.ipynb` of their repository) divided by 100.

Sec. VI A of [Liu et al. (2026)](https://arxiv.org/abs/2607.16996v1) and the caption of their Table II name the QHD-C schedule, which their Eq. (92) defines as the cubic schedule, while the authors' code applies the shifted cubic form under the name `qhd-c`. With `CubicSchedule(s=1)`, the form of Eq. (92), the CX counts are the same, but the Rz average is 4.02 per step lower for each N = 32 row and 7.52 lower for each N = 64 row, because the kinetic weight decides which dense kinetic-phase angles lie within 1e-12 of a multiple of $\pi/2$.

With the same settings, the defaults `"relabel"` and `"min_cx"` give the same Rz counts as these options under either schedule and need fewer CX per step for all four problems ([measured evidence](qhd_guide.md#measured-evidence)). For example, they need 1162 instead of 8358 for the Ackley function of [Liu et al. (2026)](https://arxiv.org/abs/2607.16996v1) and 230 instead of 254 for their coupled quadratic at N = 32. Without the threshold, rounding residues in the two-variable table of the coupled quadratic make `"min_cx"` choose the dense diagonal for that table, 1222 CX per step at N = 32 ([measured evidence](qhd_guide.md#measured-evidence)). A comparison with a published count must therefore state its pruning rule.

### Classical reference of the binary circuit

The classical evaluations `theory_flavor="schrodinger"` and `theory_flavor="split_step"` evolve the same finite model for either encoding.

Binary `ir_product` applies the QFT operations of the circuit and the computed phase arrays as a numerical reference for the product that the circuit applies. For a Walsh diagonal, reconstructing the phase array from stored rotation angles introduces floating-point error. The first-order floating-point budget bounds the subsequent state operations relative to the computed arrays and stored QFT angles, under the arithmetic assumptions stated in [Numerical guarantees](qhd_limits.md#state-budgets). It does not include every error from forming those arrays or the Walsh reconstruction discrepancy from the exact rotations of the circuit.

`ir_product_fidelity` verification compares against this numerical reference. The current tie window and the fidelity decision of verification do not propagate the Walsh reconstruction bound `R_W` into an uncertainty interval ([Limitations and open work](../ROADMAP.md#qhd-core-models)). A small reported discrepancy therefore does not, by itself, prove fidelity to the exact circuit that the library builds.

The binary reference acts on the $K^d$ lexicographic state, reading qubit $jb+l$ as bit $l$ of the variable-$j$ axis. The `schrodinger` reference evolves the finite-difference stencil, so `schrodinger_fidelity` of a spectral `Plan` compares two kinetic models, and the comparison's error frame names both models.
